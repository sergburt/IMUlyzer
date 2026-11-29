"""Explicit retrospective video/IMU synchronization with observable uncertainty."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares


@dataclass(frozen=True, slots=True)
class SynchronizationAnchor:
    imu_time_s: float
    video_time_s: float
    source: str = "manual_visible_event"
    uncertainty_s: float = 0.05

    def __post_init__(self) -> None:
        if not all(np.isfinite(value) for value in (self.imu_time_s, self.video_time_s)):
            raise ValueError("synchronization anchors must contain finite observation times")
        if not np.isfinite(self.uncertainty_s) or self.uncertainty_s <= 0:
            raise ValueError("anchor uncertainty must be finite and positive")


@dataclass(frozen=True, slots=True)
class SynchronizationModel:
    """Map an IMU timestamp to video time as ``scale * time + offset_s``."""

    scale: float = 1.0
    offset_s: float = 0.0
    confidence: float = 0.0
    residual_s: float = float("nan")
    method: str = "manual_offset"
    anchors: tuple[SynchronizationAnchor, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("synchronization scale must be positive")
        if not np.isfinite(self.offset_s):
            raise ValueError("synchronization offset must be finite")
        if not np.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("synchronization confidence must be between zero and one")

    def imu_to_video(self, time_s: ArrayLike) -> NDArray[np.float64]:
        return np.asarray(time_s, dtype=np.float64) * self.scale + self.offset_s

    def video_to_imu(self, time_s: ArrayLike) -> NDArray[np.float64]:
        return (np.asarray(time_s, dtype=np.float64) - self.offset_s) / self.scale


def fit_anchor_alignment(
    anchors: Iterable[SynchronizationAnchor],
    *,
    allow_clock_scale: bool = True,
    max_scale_deviation: float = 0.03,
) -> SynchronizationModel:
    observations = tuple(anchors)
    if not observations:
        raise ValueError("at least one explicit synchronization anchor is required")
    imu = np.asarray([item.imu_time_s for item in observations], dtype=np.float64)
    video = np.asarray([item.video_time_s for item in observations], dtype=np.float64)
    weights = 1.0 / np.square([item.uncertainty_s for item in observations])
    identifiable_scale = allow_clock_scale and len(observations) >= 2 and np.ptp(imu) > 0
    if identifiable_scale:
        design = np.column_stack((imu, np.ones_like(imu)))
        weighted = np.sqrt(weights)[:, None]
        fit, *_ = np.linalg.lstsq(design * weighted, video * weighted[:, 0], rcond=None)
        scale = float(fit[0])
        if abs(scale - 1.0) > max_scale_deviation:
            raise ValueError(
                "anchor-implied clock scale exceeds the allowed deviation; "
                "review trial/event assignment before comparison"
            )
        offset = float(fit[1])
    else:
        scale = 1.0
        offset = float(np.average(video - imu, weights=weights))
    residuals = video - (scale * imu + offset)
    residual = float(np.sqrt(np.average(np.square(residuals), weights=weights)))
    typical_uncertainty = float(np.average([item.uncertainty_s for item in observations]))
    parameter_count = 2 if identifiable_scale else 1
    residual_degrees_of_freedom = max(0, len(observations) - parameter_count)
    residual_is_structural = residual_degrees_of_freedom == 0
    confidence = float(np.clip(1.0 / (1.0 + residual / typical_uncertainty), 0.0, 1.0))
    if residual_is_structural:
        # An exactly determined zero residual is imposed, not validated.
        confidence = min(confidence, 0.5)
    return SynchronizationModel(
        scale=scale,
        offset_s=offset,
        confidence=confidence,
        residual_s=residual,
        method="weighted_manual_anchors",
        anchors=observations,
        diagnostics={
            "anchor_count": len(observations),
            "clock_scale_identifiable": identifiable_scale,
            "fitted_parameter_count": parameter_count,
            "residual_degrees_of_freedom": residual_degrees_of_freedom,
            "residual_is_structural": residual_is_structural,
            "anchor_time_uncertainty_s": typical_uncertainty,
            "hardware_synchronized": False,
            "independent_timing_validation": False,
        },
    )


def _validated_series(times: ArrayLike, values: ArrayLike) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    time = np.asarray(times, dtype=np.float64)
    signal = np.asarray(values, dtype=np.float64)
    if time.ndim != 1 or signal.ndim != 1 or time.size != signal.size or time.size < 4:
        raise ValueError("time and synchronization signals must be equally sized one-dimensional arrays")
    if np.any(~np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise ValueError("signal timestamps must be finite and strictly increasing")
    valid = np.isfinite(signal)
    if np.count_nonzero(valid) < 4:
        raise ValueError("synchronization needs at least four finite observed samples")
    # Preserve missing samples and their original positions.  Dropping them
    # here would make a later interpolator fabricate data across occlusion.
    return time, signal


def estimate_affine_alignment(
    imu_times_s: ArrayLike,
    imu_signal: ArrayLike,
    video_times_s: ArrayLike,
    video_signal: ArrayLike,
    *,
    initial_offset_s: float | None = None,
    max_offset_adjustment_s: float = 1.0,
    allow_clock_scale: bool = False,
    max_scale_deviation: float = 0.015,
    use_derivative: bool = False,
) -> SynchronizationModel:
    """Refine a nominated trial window; never match across the entire corpus.

    Signals used for registration cannot simultaneously provide independent
    timing validation, a boundary recorded explicitly in the diagnostics.
    """

    imu_time, imu_value = _validated_series(imu_times_s, imu_signal)
    video_time, video_value = _validated_series(video_times_s, video_signal)
    imu_observed = np.isfinite(imu_value)
    imu_time = imu_time[imu_observed]
    imu_value = imu_value[imu_observed]
    if initial_offset_s is None:
        initial_offset_s = float(video_time[0] - imu_time[0])
    if max_offset_adjustment_s <= 0:
        raise ValueError("maximum offset adjustment must be positive")
    if use_derivative:
        imu_value = np.gradient(imu_value, imu_time)
        video_value = np.gradient(video_value, video_time)
    video_observed = np.isfinite(video_value)
    imu_std = float(np.nanstd(imu_value))
    video_std = float(np.nanstd(video_value))
    if imu_std < 1e-12 or video_std < 1e-12:
        raise ValueError("constant signals cannot identify a video/IMU synchronization offset")
    normalized_imu = (imu_value - np.nanmedian(imu_value)) / imu_std
    normalized_video = (video_value - np.nanmedian(video_value)) / video_std
    video_observed &= np.isfinite(normalized_video)
    maximum_video_gap_s = float(np.median(np.diff(video_time)) * 3.0)

    def residual(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        scale = float(parameters[0]) if allow_clock_scale else 1.0
        offset = float(parameters[-1])
        mapped = scale * imu_time + offset
        interpolated = interpolate_visible(
            video_time,
            normalized_video,
            mapped,
            visible=video_observed,
            max_gap_s=maximum_video_gap_s,
        )
        overlap = np.isfinite(interpolated)
        result = np.full(imu_time.shape, 2.0, dtype=np.float64)
        result[overlap] = normalized_imu[overlap] - interpolated[overlap]
        return result

    lower_offset = float(initial_offset_s - max_offset_adjustment_s)
    upper_offset = float(initial_offset_s + max_offset_adjustment_s)
    if allow_clock_scale:
        initial = np.asarray([1.0, initial_offset_s], dtype=np.float64)
        bounds = ([1.0 - max_scale_deviation, lower_offset], [1.0 + max_scale_deviation, upper_offset])
    else:
        initial = np.asarray([initial_offset_s], dtype=np.float64)
        bounds = ([lower_offset], [upper_offset])
    fitted = least_squares(residual, initial, bounds=bounds, loss="soft_l1", f_scale=0.7)
    scale = float(fitted.x[0]) if allow_clock_scale else 1.0
    offset = float(fitted.x[-1])
    mapped = scale * imu_time + offset
    interpolated = interpolate_visible(
        video_time,
        normalized_video,
        mapped,
        visible=video_observed,
        max_gap_s=maximum_video_gap_s,
    )
    overlap = np.isfinite(interpolated)
    if np.count_nonzero(overlap) < 4:
        raise ValueError("candidate trial window has insufficient overlap after synchronization")
    correlation = float(np.corrcoef(normalized_imu[overlap], interpolated[overlap])[0, 1])
    coverage = float(np.mean(overlap))
    confidence = float(np.clip(max(correlation, 0.0) * coverage, 0.0, 1.0))
    native_video_interval = float(np.median(np.diff(video_time)))
    normalized_signal_rmse = float(
        np.sqrt(np.mean(np.square(normalized_imu[overlap] - interpolated[overlap])))
    )
    return SynchronizationModel(
        scale=scale,
        offset_s=offset,
        confidence=confidence,
        # Dimensionless waveform mismatch does not identify an independent
        # timing residual in seconds without another timing observation.
        residual_s=float("nan"),
        method="bounded_signal_correlation",
        diagnostics={
            "signal_correlation": correlation,
            "normalized_signal_rmse": normalized_signal_rmse,
            "timing_residual_identifiable": False,
            "median_video_frame_interval_s": native_video_interval,
            "maximum_video_interpolation_gap_s": maximum_video_gap_s,
            "missing_video_samples_are_not_bridged": True,
            "overlap_fraction": coverage,
            "max_offset_adjustment_s": max_offset_adjustment_s,
            "used_derivative": use_derivative,
            "clock_scale_fitted": allow_clock_scale,
            "hardware_synchronized": False,
            "independent_timing_validation": False,
            "circular_registration_warning": (
                "The signal used for alignment cannot independently validate that alignment."
            ),
        },
    )


def apply_time_alignment(time_s: ArrayLike, model: SynchronizationModel) -> NDArray[np.float64]:
    return model.imu_to_video(time_s)


def interpolate_visible(
    source_times_s: ArrayLike,
    source_values: ArrayLike,
    target_times_s: ArrayLike,
    *,
    visible: ArrayLike | None = None,
    max_gap_s: float | None = None,
) -> NDArray[np.float64]:
    """Interpolate only observed contiguous runs, never across hidden gaps."""

    times = np.asarray(source_times_s, dtype=np.float64)
    values = np.asarray(source_values, dtype=np.float64)
    target = np.asarray(target_times_s, dtype=np.float64)
    if times.ndim != 1 or values.shape[0] != times.size or target.ndim != 1:
        raise ValueError("interpolation requires a one-dimensional source timeline and target timeline")
    if np.any(np.diff(times) <= 0):
        raise ValueError("source timestamps must be strictly increasing")
    valid = np.all(np.isfinite(values.reshape(times.size, -1)), axis=1)
    if visible is not None:
        mask = np.asarray(visible, dtype=bool)
        if mask.shape != times.shape:
            raise ValueError("visibility mask must match source timestamps")
        valid &= mask
    if max_gap_s is not None and max_gap_s <= 0:
        raise ValueError("maximum interpolation gap must be positive")
    flat_values = values.reshape(times.size, -1)
    output = np.full((target.size, flat_values.shape[1]), np.nan, dtype=np.float64)
    valid_indices = np.flatnonzero(valid)
    if not valid_indices.size:
        return output.reshape((target.size,) + values.shape[1:])
    breaks = np.flatnonzero(np.diff(valid_indices) != 1)
    groups = np.split(valid_indices, breaks + 1)
    if max_gap_s is not None:
        groups = [
            segment
            for group in groups
            for segment in np.split(group, np.flatnonzero(np.diff(times[group]) > max_gap_s) + 1)
        ]
    for group in groups:
        if group.size == 1:
            equal = np.isclose(target, times[group[0]], atol=1e-10, rtol=0.0)
            output[equal] = flat_values[group[0]]
            continue
        inside = (target >= times[group[0]]) & (target <= times[group[-1]])
        if not np.any(inside):
            continue
        for column in range(flat_values.shape[1]):
            output[inside, column] = np.interp(target[inside], times[group], flat_values[group, column])
    return output.reshape((target.size,) + values.shape[1:])
