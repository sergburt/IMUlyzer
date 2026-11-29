"""Between-trial difference and repeatability statistics.

These functions deliberately call differences "differences", not errors, unless
the caller supplies an independent reference with known uncertainty.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from cervical_imu_lab.domain import CurveEstimate, DifferenceMetrics, RepeatabilitySummary


def compare_curves(
    left: CurveEstimate,
    right: CurveEstimate,
    *,
    comparison_label: str | None = None,
    phase_samples: int = 201,
) -> DifferenceMetrics:
    _check_compatible(left, right)
    left_values = resample_curve(left, phase_samples)
    right_values = resample_curve(right, phase_samples)
    point_difference = left_values["points_mm"] - right_values["points_mm"]
    position_distance = np.linalg.norm(point_difference, axis=2)
    tangent_difference = _wrap_angle(
        left_values["tangent_rad"] - right_values["tangent_rad"]
    )
    curvature_difference = (
        left_values["curvature_rad_per_mm"] - right_values["curvature_rad_per_mm"]
    )
    return DifferenceMetrics(
        comparison_label=comparison_label or f"{left.method} versus {right.method}",
        position_rmse_mm=float(np.sqrt(np.mean(position_distance**2))),
        endpoint_distance_rmse_mm=float(
            np.sqrt(np.mean(position_distance[:, -1] ** 2))
        ),
        tangent_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(tangent_difference**2)))),
        curvature_rmse_rad_per_mm=float(np.sqrt(np.mean(curvature_difference**2))),
        per_sensor_position_rmse_mm=tuple(
            float(value) for value in np.sqrt(np.mean(position_distance**2, axis=0))
        ),
    )


def summarize_repeatability(
    curves: Sequence[CurveEstimate], *, phase_samples: int = 201
) -> RepeatabilitySummary:
    if len(curves) < 2:
        raise ValueError("repeatability requires at least two trials")
    reference = curves[0]
    for curve in curves[1:]:
        _check_compatible(reference, curve)
    stack = np.stack(
        [resample_curve(curve, phase_samples)["points_mm"] for curve in curves], axis=0
    )
    pairwise: list[float] = []
    for left in range(len(curves)):
        for right in range(left + 1, len(curves)):
            distance = np.linalg.norm(stack[left] - stack[right], axis=2)
            pairwise.append(float(np.sqrt(np.mean(distance**2))))
    return RepeatabilitySummary(
        trial_count=len(curves),
        sensor_ids=reference.sensor_ids,
        median_points_mm=np.median(stack, axis=0),
        lower_quartile_points_mm=np.quantile(stack, 0.25, axis=0),
        upper_quartile_points_mm=np.quantile(stack, 0.75, axis=0),
        pairwise_position_rmse_mm=tuple(pairwise),
        median_pairwise_rmse_mm=float(np.median(pairwise)),
    )


def resample_curve(curve: CurveEstimate, phase_samples: int = 201) -> dict[str, np.ndarray]:
    if phase_samples < 2:
        raise ValueError("phase_samples must be at least two")
    source_phase = (curve.time_s - curve.time_s[0]) / (
        curve.time_s[-1] - curve.time_s[0]
    )
    target_phase = np.linspace(0.0, 1.0, phase_samples)
    points = _interpolate_last_dimensions(source_phase, curve.points_mm, target_phase)
    tangent_unwrapped = np.unwrap(curve.tangent_rad, axis=0)
    tangent = _interpolate_last_dimensions(source_phase, tangent_unwrapped, target_phase)
    curvature = _interpolate_last_dimensions(
        source_phase, curve.curvature_rad_per_mm, target_phase
    )
    std = _interpolate_last_dimensions(source_phase, curve.position_std_mm, target_phase)
    return {
        "phase": target_phase,
        "points_mm": points,
        "tangent_rad": tangent,
        "curvature_rad_per_mm": curvature,
        "position_std_mm": std,
    }


def _interpolate_last_dimensions(
    source_x: np.ndarray, values: np.ndarray, target_x: np.ndarray
) -> np.ndarray:
    flat = values.reshape(len(source_x), -1)
    interpolated = np.stack(
        [np.interp(target_x, source_x, flat[:, column]) for column in range(flat.shape[1])],
        axis=1,
    )
    return interpolated.reshape((len(target_x),) + values.shape[1:])


def _check_compatible(left: CurveEstimate, right: CurveEstimate) -> None:
    if left.sensor_ids != right.sensor_ids:
        raise ValueError("curve sensor orders differ")
    left_frame = left.diagnostics.get("reference_frame_mode")
    right_frame = right.diagnostics.get("reference_frame_mode")
    if left_frame != right_frame:
        raise ValueError("curve reference frames differ")


def _wrap_angle(value: np.ndarray) -> np.ndarray:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


__all__ = ["compare_curves", "resample_curve", "summarize_repeatability"]
