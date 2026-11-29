"""Trial-level IMU/video agreement metrics without independent-accuracy claims."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .synchronization import SynchronizationModel, interpolate_visible


@dataclass(frozen=True, slots=True)
class AgreementSummary:
    sample_count: int
    observed_fraction: float
    bias: float
    mae: float
    rmse: float
    median_absolute_difference: float
    iqr_absolute_difference: float
    lower_limit_of_agreement: float
    upper_limit_of_agreement: float
    units: str
    independent_accuracy: bool = False


@dataclass(frozen=True, slots=True, eq=False)
class AngleAgreement:
    imu_time_s: NDArray[np.float64]
    video_time_s: NDArray[np.float64]
    imu_angle_deg: NDArray[np.float64]
    video_angle_deg: NDArray[np.float64]
    signed_difference_deg: NDArray[np.float64]
    valid: NDArray[np.bool_]
    summary: AgreementSummary
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class SensorTrajectoryAgreement:
    sensor_ids: tuple[str, ...]
    imu_time_s: NDArray[np.float64]
    video_time_s: NDArray[np.float64]
    imu_positions_mm: NDArray[np.float64]
    video_positions_mm: NDArray[np.float64]
    vector_difference_mm: NDArray[np.float64]
    euclidean_difference_mm: NDArray[np.float64]
    valid: NDArray[np.bool_]
    per_sensor: dict[str, AgreementSummary]
    per_sensor_components: dict[str, dict[str, AgreementSummary]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class SensorOrientationAgreement:
    """Registered holder-rotation proxy disagreement, not equivalent estimands."""

    sensor_ids: tuple[str, ...]
    imu_time_s: NDArray[np.float64]
    video_time_s: NDArray[np.float64]
    imu_orientation_deg: NDArray[np.float64]
    video_orientation_deg: NDArray[np.float64]
    signed_difference_deg: NDArray[np.float64]
    valid: NDArray[np.bool_]
    per_sensor: dict[str, AgreementSummary]
    metadata: dict[str, Any] = field(default_factory=dict)


def summarize_signed_difference(
    differences: ArrayLike,
    *,
    units: str,
    total_count: int | None = None,
) -> AgreementSummary:
    values = np.asarray(differences, dtype=np.float64).reshape(-1)
    observed = values[np.isfinite(values)]
    denominator = values.size if total_count is None else int(total_count)
    if observed.size == 0:
        nan = float("nan")
        return AgreementSummary(0, 0.0, nan, nan, nan, nan, nan, nan, nan, units)
    bias = float(np.mean(observed))
    standard_deviation = float(np.std(observed, ddof=1)) if observed.size > 1 else 0.0
    absolute = np.abs(observed)
    return AgreementSummary(
        sample_count=int(observed.size),
        observed_fraction=float(observed.size / max(denominator, 1)),
        bias=bias,
        mae=float(np.mean(absolute)),
        rmse=float(np.sqrt(np.mean(np.square(observed)))),
        median_absolute_difference=float(np.median(absolute)),
        iqr_absolute_difference=float(np.quantile(absolute, 0.75) - np.quantile(absolute, 0.25)),
        lower_limit_of_agreement=bias - 1.96 * standard_deviation,
        upper_limit_of_agreement=bias + 1.96 * standard_deviation,
        units=units,
        independent_accuracy=False,
    )


def summarize_vector_magnitude(
    magnitudes: ArrayLike,
    *,
    units: str,
) -> AgreementSummary:
    """Summarize unsigned vector norms without inventing signed bias or LoA."""

    summary = summarize_signed_difference(magnitudes, units=units)
    return AgreementSummary(
        sample_count=summary.sample_count,
        observed_fraction=summary.observed_fraction,
        bias=float("nan"),
        mae=summary.mae,
        rmse=summary.rmse,
        median_absolute_difference=summary.median_absolute_difference,
        iqr_absolute_difference=summary.iqr_absolute_difference,
        lower_limit_of_agreement=float("nan"),
        upper_limit_of_agreement=float("nan"),
        units=units,
        independent_accuracy=False,
    )


def wrap_angle_difference_deg(values: ArrayLike) -> NDArray[np.float64]:
    difference = np.asarray(values, dtype=np.float64)
    return np.asarray((difference + 180.0) % 360.0 - 180.0, dtype=np.float64)


def compare_angle_series(
    imu_times_s: ArrayLike,
    imu_angle_deg: ArrayLike,
    video_times_s: ArrayLike,
    video_angle_deg: ArrayLike,
    *,
    synchronization: SynchronizationModel | None = None,
    video_visible: ArrayLike | None = None,
    max_interpolation_gap_s: float | None = None,
    wrap_signed: bool = False,
    label: str = "external_angle",
    video_representation: str = "unreported",
) -> AngleAgreement:
    imu_times = np.asarray(imu_times_s, dtype=np.float64)
    imu_values = np.asarray(imu_angle_deg, dtype=np.float64)
    video_times = np.asarray(video_times_s, dtype=np.float64)
    if imu_times.ndim != 1 or imu_values.shape != imu_times.shape:
        raise ValueError("IMU angle and timeline must be equally sized one-dimensional arrays")
    mapping = synchronization or SynchronizationModel()
    mapped_video_time = mapping.imu_to_video(imu_times)
    video_values = interpolate_visible(
        video_times,
        video_angle_deg,
        mapped_video_time,
        visible=video_visible,
        max_gap_s=max_interpolation_gap_s,
    )
    differences = imu_values - video_values
    if wrap_signed:
        differences = wrap_angle_difference_deg(differences)
    valid = np.isfinite(imu_values) & np.isfinite(video_values)
    differences[~valid] = np.nan
    return AngleAgreement(
        imu_time_s=imu_times,
        video_time_s=mapped_video_time,
        imu_angle_deg=imu_values,
        video_angle_deg=video_values,
        signed_difference_deg=differences,
        valid=valid,
        summary=summarize_signed_difference(differences, units="deg"),
        metadata={
            "metric": label,
            "quantity": "registered_imu_video_disagreement",
            "independent_ground_truth": False,
            "phase_samples_are_not_independent_replicates": True,
            "synchronization_method": mapping.method,
            "video_representation": str(video_representation),
            "start_to_end": {
                "imu_times_s": [float(imu_times[0]), float(imu_times[-1])],
                "video_times_s": [float(mapped_video_time[0]), float(mapped_video_time[-1])],
                "available": bool(valid[0] and valid[-1]),
                "imu_change_deg": float(imu_values[-1] - imu_values[0])
                if valid[0] and valid[-1] else None,
                "video_change_deg": float(video_values[-1] - video_values[0])
                if valid[0] and valid[-1] else None,
                "missing_endpoint_policy": "unavailable; no interior sample substitution",
            },
        },
    )


def compare_sensor_trajectories(
    imu_times_s: ArrayLike,
    imu_positions_mm: ArrayLike,
    video_times_s: ArrayLike,
    video_positions_mm: ArrayLike,
    sensor_ids: tuple[str, ...] | list[str],
    *,
    synchronization: SynchronizationModel | None = None,
    video_visible: ArrayLike | None = None,
    max_interpolation_gap_s: float | None = None,
    base_sensor_id: str = "S8",
    video_representation: str = "unreported",
) -> SensorTrajectoryAgreement:
    ids = tuple(sensor_ids)
    imu_times = np.asarray(imu_times_s, dtype=np.float64)
    imu_points = np.asarray(imu_positions_mm, dtype=np.float64)
    source_video_times = np.asarray(video_times_s, dtype=np.float64)
    video_points = np.asarray(video_positions_mm, dtype=np.float64)
    expected_imu = (imu_times.size, len(ids), 2)
    expected_video = (source_video_times.size, len(ids), 2)
    if imu_points.shape != expected_imu or video_points.shape != expected_video:
        raise ValueError(
            "IMU/video positions must contain explicit 2-D millimetre points with shape "
            f"{expected_imu} and {expected_video}"
        )
    if base_sensor_id not in ids:
        raise ValueError("base sensor must be present in the compared identity mapping")
    mapping = synchronization or SynchronizationModel()
    mapped_video_time = mapping.imu_to_video(imu_times)
    visibility = (
        np.ones((source_video_times.size, len(ids)), dtype=bool)
        if video_visible is None
        else np.asarray(video_visible, dtype=bool)
    )
    if visibility.shape != (source_video_times.size, len(ids)):
        raise ValueError("video visibility must have shape (frames, sensors)")
    matched = np.full(expected_imu, np.nan, dtype=np.float64)
    for column in range(len(ids)):
        matched[:, column] = interpolate_visible(
            source_video_times,
            video_points[:, column],
            mapped_video_time,
            visible=visibility[:, column],
            max_gap_s=max_interpolation_gap_s,
        )
    differences = imu_points - matched
    valid = np.all(np.isfinite(differences), axis=2)
    euclidean = np.linalg.norm(differences, axis=2)
    euclidean[~valid] = np.nan
    per_sensor = {
        sensor: summarize_vector_magnitude(euclidean[:, column], units="mm")
        for column, sensor in enumerate(ids)
    }
    per_sensor_components = {
        sensor: {
            "x_anterior": summarize_signed_difference(differences[:, column, 0], units="mm"),
            "y_cranial": summarize_signed_difference(differences[:, column, 1], units="mm"),
        }
        for column, sensor in enumerate(ids)
    }
    return SensorTrajectoryAgreement(
        sensor_ids=ids,
        imu_time_s=imu_times,
        video_time_s=mapped_video_time,
        imu_positions_mm=imu_points,
        video_positions_mm=matched,
        vector_difference_mm=differences,
        euclidean_difference_mm=euclidean,
        valid=valid,
        per_sensor=per_sensor,
        per_sensor_components=per_sensor_components,
        metadata={
            "quantity": "registered_sensor_center_vector_disagreement",
            "frame": "S8_relative_physiological_sagittal",
            "independent_ground_truth": False,
            "phase_samples_are_not_independent_replicates": True,
            "base_sensor_id": base_sensor_id,
            "base_zero_is_structural": True,
            "vector_magnitude_is_unsigned": True,
            "signed_bias_and_limits_use_xy_components": True,
            "synchronization_method": mapping.method,
            "video_representation": str(video_representation),
        },
    )


def holder_relative_orientation_changes_deg(
    tracking_result: Any,
    *,
    base_sensor_id: str = "S8",
    reference_index: int = 0,
    x_anterior_sign: int = 1,
    subtract_base_rotation: bool = True,
) -> NDArray[np.float64]:
    """Visible rear-edge rotation changes in the declared physiological frame.

    Holder pose is an observed rear-edge proxy, not the curve tangent. A holder
    absent at the reference frame remains unidentified throughout this output;
    missing base observations are never silently bridged or reconstructed.
    """

    ids = tuple(tracking_result.sensor_ids)
    if base_sensor_id not in ids:
        raise ValueError("base sensor is absent from tracked holder identities")
    if x_anterior_sign not in {-1, 1}:
        raise ValueError("anterior camera-facing sign must be +1 or -1")
    raw = np.asarray(tracking_result.orientation_rad, dtype=np.float64)
    visible = np.asarray(tracking_result.valid, dtype=bool)
    if raw.ndim != 2 or raw.shape != visible.shape or raw.shape[1] != len(ids):
        raise ValueError("holder angles and visibility must have shape (frames, sensors)")
    if not 0 <= reference_index < raw.shape[0]:
        raise ValueError("orientation reference frame is outside the tracked trajectory")
    base = ids.index(base_sensor_id)
    if not visible[reference_index, base]:
        raise ValueError("the S8/C7 base must be visible at the orientation reference")

    physiological = np.rad2deg(np.arctan2(-np.sin(raw), x_anterior_sign * np.cos(raw)))
    changes = wrap_angle_difference_deg(physiological - physiological[reference_index][None, :])
    observed = visible & visible[reference_index][None, :] & np.isfinite(physiological)
    if subtract_base_rotation:
        base_change = wrap_angle_difference_deg(
            physiological[:, base] - physiological[reference_index, base]
        )
        changes = wrap_angle_difference_deg(changes - base_change[:, None])
        observed &= visible[:, base, None]
    changes[~observed] = np.nan
    if subtract_base_rotation:
        changes[observed[:, base], base] = 0.0
    return changes


def compare_holder_orientation_series(
    imu_times_s: ArrayLike,
    imu_orientation_deg: ArrayLike,
    video_times_s: ArrayLike,
    video_orientation_deg: ArrayLike,
    sensor_ids: tuple[str, ...] | list[str],
    *,
    synchronization: SynchronizationModel | None = None,
    video_visible: ArrayLike | None = None,
    max_interpolation_gap_s: float | None = None,
    base_sensor_id: str = "S8",
    video_representation: str = "unreported",
) -> SensorOrientationAgreement:
    """Compare distinct IMU-tangent and video holder-edge rotation proxies.

    The IMU values are smoothed local chain tangent changes; the video values
    are rear-edge holder rotation changes. They can illuminate disagreement,
    but their physical estimands are distinct even with perfect measurements.
    """

    ids = tuple(sensor_ids)
    imu_times = np.asarray(imu_times_s, dtype=np.float64)
    imu_values = np.asarray(imu_orientation_deg, dtype=np.float64)
    video_times = np.asarray(video_times_s, dtype=np.float64)
    video_values = np.asarray(video_orientation_deg, dtype=np.float64)
    if imu_times.ndim != 1 or video_times.ndim != 1:
        raise ValueError("holder orientation timelines must be one-dimensional")
    if imu_values.shape != (imu_times.size, len(ids)):
        raise ValueError("IMU orientation must have shape (imu frames, identified sensors)")
    if video_values.shape != (video_times.size, len(ids)):
        raise ValueError("video orientation must have shape (video frames, identified sensors)")
    if base_sensor_id not in ids:
        raise ValueError("base sensor must be present in the compared identity mapping")
    visibility = (
        np.isfinite(video_values)
        if video_visible is None
        else np.asarray(video_visible, dtype=bool) & np.isfinite(video_values)
    )
    if visibility.shape != video_values.shape:
        raise ValueError("video holder visibility must match its orientation samples")
    mapping = synchronization or SynchronizationModel()
    mapped_video_time = mapping.imu_to_video(imu_times)
    matched = np.full_like(imu_values, np.nan)
    for column in range(len(ids)):
        matched[:, column] = interpolate_visible(
            video_times,
            video_values[:, column],
            mapped_video_time,
            visible=visibility[:, column],
            max_gap_s=max_interpolation_gap_s,
        )
    differences = wrap_angle_difference_deg(imu_values - matched)
    valid = np.isfinite(imu_values) & np.isfinite(matched)
    differences[~valid] = np.nan
    return SensorOrientationAgreement(
        sensor_ids=ids,
        imu_time_s=imu_times,
        video_time_s=mapped_video_time,
        imu_orientation_deg=imu_values,
        video_orientation_deg=matched,
        signed_difference_deg=differences,
        valid=valid,
        per_sensor={
            sensor: summarize_signed_difference(differences[:, column], units="deg")
            for column, sensor in enumerate(ids)
        },
        metadata={
            "quantity": "registered_holder_rotation_proxy_disagreement",
            "imu_estimand": "smoothed_model_local_chain_tangent_change",
            "video_estimand": "observed_holder_rear_edge_rotation_change",
            "estimands_are_identical": False,
            "physical_estimands_are_identical": False,
            "independent_ground_truth": False,
            "phase_samples_are_not_independent_replicates": True,
            "base_sensor_id": base_sensor_id,
            "base_zero_is_structural": True,
            "synchronization_method": mapping.method,
            "video_representation": str(video_representation),
        },
    )


def chain_tangent_angles_deg(
    points_xy: ArrayLike,
    *,
    sensor_axis: int = -2,
) -> NDArray[np.float64]:
    """Node-wise geometric tangents, distinct from individual holder pose."""

    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim < 2 or points.shape[-1] != 2 or points.shape[sensor_axis] < 2:
        raise ValueError("a curve requires at least two explicit planar sensor positions")
    moved = np.moveaxis(points, sensor_axis, -2)
    tangent = np.empty_like(moved)
    tangent[..., 0, :] = moved[..., 1, :] - moved[..., 0, :]
    tangent[..., -1, :] = moved[..., -1, :] - moved[..., -2, :]
    if moved.shape[-2] > 2:
        tangent[..., 1:-1, :] = moved[..., 2:, :] - moved[..., :-2, :]
    angle = np.rad2deg(np.arctan2(tangent[..., :, 1], tangent[..., :, 0]))
    return np.moveaxis(angle, -1, sensor_axis if sensor_axis >= 0 else sensor_axis + 1)


def external_angle_from_chain(
    points_xy: ArrayLike,
    *,
    base_sensor_index: int = -1,
    reference_index: int = 0,
) -> NDArray[np.float64]:
    """Endpoint tangent-difference change, not a head angle or chord angle."""

    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim != 3 or points.shape[-1] != 2 or points.shape[1] < 2:
        raise ValueError("external angle needs positions shaped (frames, sensors, 2)")
    tangent = chain_tangent_angles_deg(points)
    base = base_sensor_index % points.shape[1]
    if base not in {0, points.shape[1] - 1}:
        raise ValueError("base sensor must be an endpoint of the chain")
    tip = points.shape[1] - 1 if base == 0 else 0
    relative = wrap_angle_difference_deg(tangent[:, tip] - tangent[:, base])
    return wrap_angle_difference_deg(relative - relative[int(reference_index)])


def external_angle_from_positions(
    points_xy: ArrayLike,
    sensor_ids: tuple[str, ...] | list[str] = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"),
    *,
    base_sensor_id: str = "S8",
    reference_index: int = 0,
) -> NDArray[np.float64]:
    ids = tuple(sensor_ids)
    if base_sensor_id not in ids:
        raise ValueError("base sensor is absent from the curve identity mapping")
    points = np.asarray(points_xy, dtype=np.float64)
    if points.ndim != 3 or points.shape[1] != len(ids):
        raise ValueError("curve sensor axis must match the declared sensor identities")
    return external_angle_from_chain(
        points,
        base_sensor_index=ids.index(base_sensor_id),
        reference_index=reference_index,
    )


def holder_relative_positions(
    tracking_result: Any,
    profile: Any | None = None,
    *,
    base_sensor_id: str = "S8",
    reference_index: int = 0,
    subtract_base_rotation: bool = True,
    x_anterior_sign: int = 1,
) -> NDArray[np.float64]:
    """Produce S8-relative physiological holder-centre positions in millimetres.

    A robust edge-derived scale is estimated once at the reference frame.  It
    is not silently refit at every frame; changing apparent holder length is
    a perspective/tracking diagnostic rather than a license to hide drift.
    """

    resolved_profile = profile if profile is not None else getattr(tracking_result, "profile", None)
    edge_height_mm = getattr(resolved_profile, "edge_height_mm", None)
    if edge_height_mm is None or not np.isfinite(edge_height_mm) or edge_height_mm <= 0:
        raise ValueError("metric holder trajectories require an investigator-documented edge height")
    if x_anterior_sign not in {-1, 1}:
        raise ValueError("anterior camera-facing sign must be +1 or -1")
    if (
        profile is not None
        and hasattr(tracking_result, "profile")
        and profile != tracking_result.profile
    ):
        raise ValueError("requested holder profile differs from the profile that produced the tracks")
    if (
        hasattr(tracking_result, "sensor_index")
        and hasattr(tracking_result, "edges_at")
        and reference_index == 0
    ):
        from .rigid_holder import tracking_sensor_positions_mm

        return tracking_sensor_positions_mm(
            tracking_result,
            base_sensor_id=base_sensor_id,
            body_relative=subtract_base_rotation,
            x_sign=x_anterior_sign,
        )
    sensor_ids = tuple(tracking_result.sensor_ids)
    if base_sensor_id not in sensor_ids:
        raise ValueError("base sensor is absent from the tracked identity mapping")
    centers = np.asarray(tracking_result.centers_xy, dtype=np.float64)
    edges = np.asarray(tracking_result.endpoints_xy, dtype=np.float64)
    orientation = np.asarray(tracking_result.orientation_rad, dtype=np.float64)
    valid = np.asarray(tracking_result.valid, dtype=bool)
    if centers.ndim != 3 or centers.shape[1:] != (len(sensor_ids), 2):
        raise ValueError("tracked holder centres must have shape (frames, sensors, 2)")
    if edges.shape != (centers.shape[0], len(sensor_ids), 2, 2):
        raise ValueError("tracked holder edges must retain lower and upper endpoints")
    if orientation.shape != centers.shape[:2] or valid.shape != centers.shape[:2]:
        raise ValueError("holder orientation and validity must match tracked frames and sensors")
    if not 0 <= reference_index < centers.shape[0]:
        raise ValueError("reference frame is outside the tracked trajectory")
    base = sensor_ids.index(base_sensor_id)
    if not valid[reference_index, base]:
        raise ValueError("the S8/C7 base must be visible at the reference frame")
    reference_lengths = np.linalg.norm(
        edges[reference_index, :, 1] - edges[reference_index, :, 0], axis=1
    )
    scale_mask = valid[reference_index] & np.isfinite(reference_lengths) & (reference_lengths > 0)
    if not np.any(scale_mask):
        raise ValueError("no visible holder edge identifies the reference-frame physical scale")
    scale_candidates = edge_height_mm / resolved_profile.centre_scale_length(reference_lengths[scale_mask])
    preliminary_scale = float(np.median(scale_candidates))
    scale_deviation = np.abs(scale_candidates - preliminary_scale)
    scale_mad = float(np.median(scale_deviation))
    if scale_mad > np.finfo(np.float64).eps:
        scale_inliers = 0.6744897501960817 * scale_deviation / scale_mad <= 3.5
    else:
        scale_inliers = scale_deviation <= max(
            np.finfo(np.float64).eps * 16.0,
            abs(preliminary_scale) * 1e-6,
        )
    if not np.any(scale_inliers):
        scale_inliers[np.argmin(scale_deviation)] = True
    scale_mm_per_px = float(np.median(scale_candidates[scale_inliers]))
    relative = centers - centers[:, base : base + 1]
    relative[..., 0] *= x_anterior_sign * scale_mm_per_px
    relative[..., 1] *= -scale_mm_per_px
    if subtract_base_rotation:
        # Raster +Y is down, so the holder orientation sign changes in the
        # published physiological frame before base-rotation subtraction.
        physiological_base_orientation = np.arctan2(
            -np.sin(orientation[:, base]),
            x_anterior_sign * np.cos(orientation[:, base]),
        )
        change = physiological_base_orientation - physiological_base_orientation[reference_index]
        cosine = np.cos(change)
        sine = np.sin(change)
        x = relative[..., 0].copy()
        y = relative[..., 1].copy()
        relative[..., 0] = cosine[:, None] * x + sine[:, None] * y
        relative[..., 1] = -sine[:, None] * x + cosine[:, None] * y
    observed = valid & valid[:, base, None]
    relative[~observed] = np.nan
    relative[valid[:, base], base] = 0.0
    return relative


def per_sensor_displacement_series(
    tracking_result: Any,
    profile: Any | None = None,
    *,
    base_sensor_id: str = "S8",
    body_reference_index: int = 0,
    displacement_reference_index: int = 0,
) -> dict[str, NDArray[np.float64]]:
    positions = holder_relative_positions(
        tracking_result,
        profile,
        base_sensor_id=base_sensor_id,
        reference_index=body_reference_index,
    )
    if not 0 <= displacement_reference_index < positions.shape[0]:
        raise ValueError("displacement reference must be an observed tracked frame")
    displacement = np.linalg.norm(
        positions - positions[displacement_reference_index][None, :, :],
        axis=2,
    )
    valid = np.asarray(tracking_result.valid, dtype=bool)
    displacement[~valid] = np.nan
    return {
        sensor: displacement[:, index]
        for index, sensor in enumerate(tracking_result.sensor_ids)
    }


def bland_altman_pairs(first: ArrayLike, second: ArrayLike) -> dict[str, Any]:
    lhs = np.asarray(first, dtype=np.float64).reshape(-1)
    rhs = np.asarray(second, dtype=np.float64).reshape(-1)
    if lhs.shape != rhs.shape:
        raise ValueError("Bland-Altman inputs must contain matched observations")
    observed = np.isfinite(lhs) & np.isfinite(rhs)
    means = 0.5 * (lhs[observed] + rhs[observed])
    differences = lhs[observed] - rhs[observed]
    summary = summarize_signed_difference(differences, units="matched_observation")
    return {
        "means": means,
        "differences": differences,
        "bias": summary.bias,
        "lower_limit": summary.lower_limit_of_agreement,
        "upper_limit": summary.upper_limit_of_agreement,
        "observation_count": summary.sample_count,
        "independent_accuracy": False,
    }
