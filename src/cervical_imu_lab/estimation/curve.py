"""Open sagittal external sensor-curve reconstruction.

The estimator integrates orientation-derived tangents over measured external
sensor spacing.  It never double-integrates acceleration, closes the endpoint,
clips angles, or treats the result as a vertebral centreline.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from cervical_imu_lab.domain import (
    CurveEstimate,
    OrientationEstimate,
    SagittalCalibration,
    SensorGeometry,
)
from cervical_imu_lab.estimation.rotations import relative_quaternion

BODY_RELATIVE = "base_body_relative"
GRAVITY_ALIGNED = "base_translated_gravity_aligned"


@dataclass(frozen=True, slots=True)
class CurveConfig:
    spline_smoothing: float = 0.2
    robust_huber_deg: float = 3.0
    reference_frame_mode: str = BODY_RELATIVE
    compute_uncertainty: bool = True
    reference_sample: str = "start"
    uncertainty_stride: int = 1
    reference_time_s: float | None = None
    geometry_source_kind: str = "workbook"

    def __post_init__(self) -> None:
        if self.spline_smoothing < 0 or self.robust_huber_deg <= 0:
            raise ValueError("invalid curve smoothing configuration")
        if self.reference_frame_mode not in {BODY_RELATIVE, GRAVITY_ALIGNED}:
            raise ValueError("unsupported curve reference frame")
        if self.reference_sample not in {"start", "end", "mapped_time"}:
            raise ValueError("reference_sample must be start, end or mapped_time")
        if self.reference_sample == "mapped_time" and (
            self.reference_time_s is None or not np.isfinite(self.reference_time_s)
            or self.reference_time_s < 0
        ):
            raise ValueError("mapped geometry requires a finite trial-relative reference time")
        if self.uncertainty_stride <= 0:
            raise ValueError("uncertainty_stride must be positive")


def estimate_external_curves(
    geometry: SensorGeometry,
    orientation: OrientationEstimate,
    sagittal: SagittalCalibration,
    config: CurveConfig | None = None,
) -> tuple[CurveEstimate, CurveEstimate]:
    """Return an exact-link discrete baseline and robust tangent-spline model."""

    config = config or CurveConfig()
    ordered = geometry.base_to_tip()
    sensor_ids = tuple(item.sensor_id for item in ordered)
    if set(sensor_ids) != set(orientation.sensor_ids) or set(sensor_ids) != set(
        sagittal.sensor_ids
    ):
        raise ValueError("orientation, sagittal calibration, and geometry sensors differ")
    orientation_indexes = [orientation.sensor_ids.index(sensor_id) for sensor_id in sensor_ids]
    sagittal_indexes = [sagittal.sensor_ids.index(sensor_id) for sensor_id in sensor_ids]
    points_reference = np.asarray([(item.x_mm, item.y_mm) for item in ordered], dtype=float)
    points_reference -= points_reference[0]
    links = np.linalg.norm(np.diff(points_reference, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(links)))
    segment_reference = np.unwrap(
        np.arctan2(np.diff(points_reference[:, 1]), np.diff(points_reference[:, 0]))
    )
    tangent_reference = _node_tangents(points_reference, arc)

    quaternions = orientation.quaternion_wxyz[:, orientation_indexes]
    axes = sagittal.axes_sensor_frame[sagittal_indexes]
    reference_index = 0 if config.reference_sample == "start" else len(orientation.time_s) - 1
    reference_time = float(orientation.time_s[reference_index])
    reference_variance = orientation.orientation_std_rad[reference_index, orientation_indexes] ** 2
    interpolated = False
    if config.reference_sample == "mapped_time":
        from scipy.spatial.transform import Rotation, Slerp

        times = orientation.time_s - orientation.time_s[0]
        target = float(config.reference_time_s)
        if not times[0] <= target <= times[-1]:
            raise ValueError("Mapped video frame/time lies outside this trial's IMU interval")
        reference_time = float(orientation.time_s[0] + target)
        right = int(np.searchsorted(times, target))
        reference_index = min(right, len(times) - 1)
        if times[reference_index] == target:
            change = _functional_angle_change(quaternions, axes, reference_index)
            reference_variance = orientation.orientation_std_rad[reference_index, orientation_indexes] ** 2
        else:
            left = right - 1
            fraction = (target - times[left]) / (times[right] - times[left])
            reference_q = []
            for sensor in range(len(sensor_ids)):
                rotations = Rotation.from_quat(quaternions[left:right + 1, sensor][:, [1, 2, 3, 0]])
                quaternion = Slerp(times[left:right + 1], rotations)([target]).as_quat()[0]
                reference_q.append(quaternion[[3, 0, 1, 2]])
            extended = np.insert(quaternions, right, np.asarray(reference_q), axis=0)
            change = np.delete(_functional_angle_change(extended, axes, right), right, axis=0)
            variance = orientation.orientation_std_rad[:, orientation_indexes] ** 2
            reference_variance = (1 - fraction) * variance[left] + fraction * variance[right]
            interpolated = True
    else:
        change = _functional_angle_change(quaternions, axes, reference_index)
    base_subtracted = config.reference_frame_mode == BODY_RELATIVE
    if base_subtracted:
        change = change - change[:, :1]
    # Each sensor's change has already been unwrapped in time.  Do not unwrap
    # across sensors here: doing so would silently rewrite a real >180 degree
    # local reversal into a modulo-equivalent but scientifically misleading
    # smaller value.
    tangent = tangent_reference[None, :] + change
    discrete_segment = segment_reference[None, :] + 0.5 * (
        change[:, :-1] + change[:, 1:]
    )
    discrete_points, spline_points, smoothed_change = integrate_holder_changes(
        points_reference, change, smoothing=config.spline_smoothing,
        huber_deg=config.robust_huber_deg,
    )
    discrete_curvature = _spatial_gradient(tangent, arc)
    smoothed_tangent = tangent_reference[None, :] + smoothed_change
    spline_curvature = _spatial_gradient(smoothed_tangent, arc)

    orientation_std = orientation.orientation_std_rad[:, orientation_indexes]
    relative_orientation_std = np.sqrt(
        np.abs(orientation_std**2 - reference_variance[None, :])
    )
    tangent_std = _functional_tangent_std(
        relative_orientation_std, axes, base_subtracted
    )
    if config.compute_uncertainty:
        discrete_std = _strided_position_std(
            links,
            discrete_segment,
            tangent_std,
            orientation.time_s,
            config.uncertainty_stride,
        )
        spline_segment = 0.5 * (smoothed_tangent[:, :-1] + smoothed_tangent[:, 1:])
        spline_std = _strided_position_std(
            links,
            spline_segment,
            tangent_std,
            orientation.time_s,
            config.uncertainty_stride,
        )
    else:
        discrete_std = np.zeros_like(discrete_points)
        spline_std = np.zeros_like(spline_points)

    frame_label = _reference_frame_label(geometry.base_sensor_id, config.reference_frame_mode)
    assumptions = (
        "external sensor-centre curve; no skin-to-bone or vertebral inference",
        "each initial sensor-centre chord length is adopted as a fixed modeled inter-sensor arc length",
        "sagittal two-dimensional projection of full three-dimensional orientation",
        "relative orientation cancels constant holder mounting offsets",
        f"{config.geometry_source_kind} placement geometry is assumed to describe the declared "
        f"{config.reference_sample} reference sample",
        "accelerometer heading and absolute translation are unobservable",
        "uncertainty is first-order independent-noise propagation, not a validated confidence interval",
    )
    common_diagnostics = {
        "reference_frame": frame_label,
        "reference_frame_mode": config.reference_frame_mode,
        "base_position_mm": [0.0, 0.0],
        "base_rotation_subtracted": base_subtracted,
        "curve_reference_sample": config.reference_sample,
        "curve_reference_index": reference_index,
        "curve_reference_time_s": reference_time,
        "curve_reference_trial_time_s": reference_time - float(orientation.time_s[0]),
        "curve_reference_interpolated": interpolated,
        "curve_reference_interpolation": "quaternion SLERP" if interpolated else "native sample",
        "geometry_source_kind": config.geometry_source_kind,
        "reference_geometry_points_mm": points_reference.tolist(),
        "workbook_geometry_reproduced_only_at_declared_reference": True,
        "link_lengths_mm": links.tolist(),
        "arc_coordinates_mm": arc.tolist(),
        "workbook_reference_tangent_deg": np.rad2deg(tangent_reference).tolist(),
        "maximum_absolute_relative_change_deg": float(np.rad2deg(np.max(np.abs(change)))),
        "endpoint_closure_applied": False,
        "angle_caps_applied": False,
        "uncertainty_stride": config.uncertainty_stride,
        "uncertainty_computed": config.compute_uncertainty,
        "uncertainty_limitations": (
            "First-order independent-noise propagation; not a validated confidence interval."),
    }
    discrete = CurveEstimate(
        time_s=orientation.time_s,
        sensor_ids=sensor_ids,
        points_mm=discrete_points,
        tangent_rad=tangent,
        curvature_rad_per_mm=discrete_curvature,
        position_std_mm=discrete_std,
        method="orientation_driven_discrete_open_chain",
        base_sensor_id=geometry.base_sensor_id,
        assumptions=assumptions,
        diagnostics={
            **common_diagnostics,
            "workbook_geometry_reproduced_at_reference_sample": True,
        },
    )
    spline = CurveEstimate(
        time_s=orientation.time_s,
        sensor_ids=sensor_ids,
        points_mm=spline_points,
        tangent_rad=smoothed_tangent,
        curvature_rad_per_mm=spline_curvature,
        position_std_mm=spline_std,
        method="robust_penalized_tangent_spline_open_curve",
        base_sensor_id=geometry.base_sensor_id,
        assumptions=assumptions,
        diagnostics={
            **common_diagnostics,
            "spline_smoothing": config.spline_smoothing,
            "robust_huber_deg": config.robust_huber_deg,
            "quadrature_points_per_link": 8,
            "workbook_geometry_reproduced_at_reference_sample": True,
            "smoothing_applied_to": "orientation-derived tangent change only",
        },
    )
    return discrete, spline


def integrate_holder_changes(points_reference, change, *, smoothing=0.2, huber_deg=3.0,
                             checkpoint=None):
    """Shared discrete/robust kernel for supplied holder-angle changes (radians).

    Coordinates and signed angles must use the same frame. No reference reset,
    fitting, scale adjustment, angle clipping or missing-data filling occurs.
    A missing holder invalidates the full dependent chain for that frame.
    """
    points = np.asarray(points_reference, dtype=float)
    change = np.asarray(change, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all() or change.ndim != 2
            or change.shape[1] != len(points)):
        raise ValueError("Finite reference points and matching holder-angle columns required")
    if not np.isfinite([smoothing, huber_deg]).all() or smoothing < 0 or huber_deg <= 0:
        raise ValueError("Invalid holder-change integration settings")
    links = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(links <= 1e-9):
        raise ValueError("Reference contains a zero-length link")
    arc = np.concatenate(([0.0], np.cumsum(links)))
    segment = np.unwrap(np.arctan2(np.diff(points[:, 1]), np.diff(points[:, 0])))
    discrete = _integrate_segments(links, segment[None, :] + .5 * (change[:, :-1] + change[:, 1:]))
    robust = np.full_like(discrete, np.nan)
    smoothed = np.full_like(change, np.nan)
    for frame in range(len(change)):
        if checkpoint is not None:
            checkpoint()
        if not np.isfinite(change[frame]).all():
            discrete[frame] = np.nan
            continue
        smoothed[frame] = _robust_smooth_tangent(change[frame], smoothing, np.deg2rad(huber_deg))
        robust[frame] = _integrate_change_spline(arc, segment, smoothed[frame])
    return discrete, robust, smoothed


def _functional_angle_change(
    quaternions: np.ndarray, axes: np.ndarray, reference_index: int
) -> np.ndarray:
    output = np.empty(quaternions.shape[:2], dtype=np.float64)
    for sensor_index, axis in enumerate(axes):
        reference = quaternions[reference_index, sensor_index]
        relative = relative_quaternion(reference[None, :], quaternions[:, sensor_index])
        # Swing-twist projection is preferable to one raw Euler component and
        # remains tied to each sensor's independently estimated functional axis.
        numerator = relative[:, 1:] @ axis
        output[:, sensor_index] = np.unwrap(
            2.0 * np.arctan2(numerator, relative[:, 0])
        )
    output -= output[reference_index : reference_index + 1]
    return output


def _node_tangents(points: np.ndarray, arc: np.ndarray) -> np.ndarray:
    dx = np.gradient(points[:, 0], arc, edge_order=1)
    dy = np.gradient(points[:, 1], arc, edge_order=1)
    return np.unwrap(np.arctan2(dy, dx))


def _integrate_segments(links: np.ndarray, angle: np.ndarray) -> np.ndarray:
    increments = links[None, :, None] * np.stack((np.cos(angle), np.sin(angle)), axis=2)
    points = np.zeros((angle.shape[0], len(links) + 1, 2), dtype=np.float64)
    points[:, 1:] = np.cumsum(increments, axis=1)
    return points


def _spatial_gradient(tangent: np.ndarray, arc: np.ndarray) -> np.ndarray:
    return np.gradient(tangent, arc, axis=1, edge_order=1)


@lru_cache(maxsize=16)
def _smoothing_penalty(sensor_count: int) -> np.ndarray:
    second_difference = np.diff(np.eye(sensor_count), n=2, axis=0)
    penalty = second_difference.T @ second_difference
    penalty.setflags(write=False)
    return penalty


@lru_cache(maxsize=1)
def _quadrature_rule():
    roots, weights = np.polynomial.legendre.leggauss(8)
    roots.setflags(write=False)
    weights.setflags(write=False)
    return roots, weights


def _robust_smooth_tangent(
    tangent: np.ndarray, smoothing: float, huber_threshold: float
) -> np.ndarray:
    if smoothing == 0 or len(tangent) < 3:
        return tangent.copy()
    penalty = _smoothing_penalty(len(tangent))
    weights = np.ones(len(tangent), dtype=np.float64)
    estimate = tangent.copy()
    for _ in range(8):
        system = np.diag(weights) + smoothing * penalty
        estimate = np.linalg.solve(system, weights * tangent)
        residual = tangent - estimate
        weights = np.minimum(1.0, huber_threshold / np.maximum(np.abs(residual), 1e-12))
    return estimate


def _integrate_change_spline(
    arc: np.ndarray, reference_segment: np.ndarray, tangent_change: np.ndarray
) -> np.ndarray:
    try:
        from scipy.interpolate import CubicSpline
    except ImportError:  # pragma: no cover - SciPy is a declared app dependency
        def evaluator(value: np.ndarray) -> np.ndarray:
            return np.interp(value, arc, tangent_change)
    else:
        spline = CubicSpline(arc, tangent_change, bc_type="natural", extrapolate=False)
        evaluator = spline

    roots, weights = _quadrature_rule()
    increments = np.empty((len(arc) - 1, 2), dtype=np.float64)
    for index, (start, stop) in enumerate(zip(arc[:-1], arc[1:], strict=True)):
        samples = 0.5 * (stop - start) * roots + 0.5 * (start + stop)
        # The reference geometry is a piecewise-linear open curve.  Only the
        # motion-derived change is interpolated, so change==0 integrates to the
        # exact measured link vector at any smoothing strength.
        angles = reference_segment[index] + evaluator(samples)
        scale = 0.5 * (stop - start)
        increments[index, 0] = scale * np.dot(weights, np.cos(angles))
        increments[index, 1] = scale * np.dot(weights, np.sin(angles))
    points = np.zeros((len(arc), 2), dtype=np.float64)
    points[1:] = np.cumsum(increments, axis=0)
    return points


def _functional_tangent_std(
    orientation_std: np.ndarray, axes: np.ndarray, base_subtracted: bool
) -> np.ndarray:
    variance = np.sum((orientation_std * axes[None, :, :]) ** 2, axis=2)
    if base_subtracted:
        base_variance = variance[:, :1]
        variance = variance + base_variance
        variance[:, 0] = 0.0
    return np.sqrt(np.maximum(variance, 0.0))


def _first_order_position_std(
    links: np.ndarray, segment_angle: np.ndarray, tangent_std: np.ndarray
) -> np.ndarray:
    segment_variance = 0.25 * (
        tangent_std[:, :-1] ** 2 + tangent_std[:, 1:] ** 2
    )
    x_increment_variance = (
        links[None, :] * np.sin(segment_angle)
    ) ** 2 * segment_variance
    y_increment_variance = (
        links[None, :] * np.cos(segment_angle)
    ) ** 2 * segment_variance
    output = np.zeros((len(segment_angle), len(links) + 1, 2), dtype=np.float64)
    output[:, 1:, 0] = np.sqrt(np.cumsum(x_increment_variance, axis=1))
    output[:, 1:, 1] = np.sqrt(np.cumsum(y_increment_variance, axis=1))
    return output


def _strided_position_std(
    links: np.ndarray,
    segment_angle: np.ndarray,
    tangent_std: np.ndarray,
    time_s: np.ndarray,
    stride: int,
) -> np.ndarray:
    if stride == 1:
        return _first_order_position_std(links, segment_angle, tangent_std)
    indexes = np.unique(np.append(np.arange(0, len(time_s), stride), len(time_s) - 1))
    sparse = _first_order_position_std(
        links, segment_angle[indexes], tangent_std[indexes]
    )
    flat = sparse.reshape(len(indexes), -1)
    full = np.stack(
        [np.interp(time_s, time_s[indexes], flat[:, column]) for column in range(flat.shape[1])],
        axis=1,
    )
    return full.reshape((len(time_s), len(links) + 1, 2))


def _reference_frame_label(base_sensor_id: str, mode: str) -> str:
    if mode == BODY_RELATIVE:
        return (
            f"{base_sensor_id}/C7 body-relative: base position anchored and base "
            "sagittal rotation subtracted"
        )
    return (
        f"{base_sensor_id}/C7 translated / gravity-aligned diagnostic: base position "
        "anchored, base sagittal rotation retained"
    )


__all__ = [
    "BODY_RELATIVE",
    "GRAVITY_ALIGNED",
    "CurveConfig",
    "estimate_external_curves",
]
