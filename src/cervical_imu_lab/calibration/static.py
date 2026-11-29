"""Padding-safe static-window calibration for six-axis IMU trials."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cervical_imu_lab.calibration_thresholds import CalibrationThresholds
from cervical_imu_lab.domain import AlignedImuData, CalibrationResult
from cervical_imu_lab.estimation.rotations import quaternion_from_two_vectors
from cervical_imu_lab.io.alignment import STANDARD_GRAVITY_M_S2


@dataclass(frozen=True, slots=True)
class StaticCalibrationConfig:
    window_s: float = 0.5
    start_s: float | None = None
    end_s: float | None = None
    minimum_acc_norm_g: float = 0.75
    maximum_acc_norm_g: float = 1.25
    maximum_corrected_gyro_rms_deg_s: float = 5.0

    def __post_init__(self) -> None:
        if self.window_s <= 0:
            raise ValueError("static calibration window must be positive")
        if (self.start_s is None) != (self.end_s is None):
            raise ValueError("static calibration start and end must be supplied together")
        if self.start_s is not None and self.end_s is not None and self.end_s <= self.start_s:
            raise ValueError("static calibration end must be greater than start")
        CalibrationThresholds(self.minimum_acc_norm_g, self.maximum_acc_norm_g,
                              self.maximum_corrected_gyro_rms_deg_s)


def calibrate_static_window(
    data: AlignedImuData,
    config: StaticCalibrationConfig | None = None,
) -> CalibrationResult:
    """Choose a quiet, near-1g valid interval and estimate per-sensor bias.

    Low raw angular-rate magnitude is intentionally not required before bias
    estimation because exported sensors may carry a substantial constant offset.
    The post-bias residual is checked instead.
    """

    config = config or StaticCalibrationConfig()
    acc_norm_g = np.linalg.norm(data.acceleration_m_s2, axis=2) / STANDARD_GRAVITY_M_S2
    forced_window = config.start_s is not None
    if forced_window:
        assert config.start_s is not None and config.end_s is not None
        if config.start_s < data.time_s[0] or config.end_s > data.time_s[-1]:
            raise ValueError("reviewed static calibration window is outside synchronized data")
        start = int(np.searchsorted(data.time_s, config.start_s, side="left"))
        stop = int(np.searchsorted(data.time_s, config.end_s, side="right"))
        if stop - start < 3:
            raise ValueError("reviewed static calibration window contains fewer than three samples")
        candidate_ranges = ((start, stop),)
    else:
        window = max(3, int(round(config.window_s * data.sampling_hz)))
        if window >= len(data.time_s):
            raise ValueError("trial is shorter than the static calibration window")
        candidate_ranges = (
            (start, start + window)
            for start in range(0, len(data.time_s) - window + 1)
        )
    scores: list[tuple[float, int]] = []
    candidate_stops: dict[int, int] = {}
    rejection_reason = ""
    for start, stop in candidate_ranges:
        if not data.valid_mask[start:stop].all():
            rejection_reason = "contains invalid synchronized samples"
            continue
        local_norm = acc_norm_g[start:stop]
        medians = np.median(local_norm, axis=0)
        if np.any(medians < config.minimum_acc_norm_g) or np.any(
            medians > config.maximum_acc_norm_g
        ):
            rejection_reason = "is not a near-1g interval for every sensor"
            continue
        gyro = data.angular_velocity_rad_s[start:stop]
        gyro_variance = float(np.median(np.sum(np.var(gyro, axis=0), axis=1)))
        acc_variance = float(np.median(np.var(local_norm, axis=0)))
        norm_error = float(np.median(np.abs(local_norm - 1.0)))
        score = gyro_variance + 4.0 * acc_variance + 0.25 * norm_error**2
        scores.append((score, start))
        candidate_stops[start] = stop
    if not scores:
        if forced_window:
            raise ValueError(f"reviewed static calibration window {rejection_reason}")
        raise ValueError("no valid, near-1g static calibration interval was found")

    _, start = min(scores, key=lambda item: (item[0], item[1]))
    stop = candidate_stops[start]
    window = stop - start
    gyro_window = data.angular_velocity_rad_s[start:stop]
    acc_window = data.acceleration_m_s2[start:stop]
    gyro_bias = np.median(gyro_window, axis=0)
    gyro_residual = gyro_window - gyro_bias[None, :, :]
    gyro_noise = _robust_std(gyro_residual, axis=0)
    corrected_rms = np.sqrt(np.mean(np.sum(gyro_residual**2, axis=2), axis=0))
    maximum_rms = np.deg2rad(config.maximum_corrected_gyro_rms_deg_s)
    if np.any(corrected_rms > maximum_rms):
        sensor = data.sensor_ids[int(np.argmax(corrected_rms))]
        raise ValueError(f"quiet-window gyro residual is too large for {sensor}")

    initial_q = np.empty((len(data.sensor_ids), 4), dtype=np.float64)
    tilt_noise = np.empty(len(data.sensor_ids), dtype=np.float64)
    world_specific_force = np.array([0.0, 0.0, 1.0])
    for sensor_index in range(len(data.sensor_ids)):
        median_acc = np.median(acc_window[:, sensor_index], axis=0)
        measured_up = median_acc / np.linalg.norm(median_acc)
        initial_q[sensor_index] = quaternion_from_two_vectors(measured_up, world_specific_force)
        directions = acc_window[:, sensor_index] / np.linalg.norm(
            acc_window[:, sensor_index], axis=1, keepdims=True
        )
        angular_deviation = np.arccos(np.clip(directions @ measured_up, -1.0, 1.0))
        tilt_noise[sensor_index] = max(float(_robust_std(angular_deviation, axis=0)), 1e-6)

    return CalibrationResult(
        sensor_ids=data.sensor_ids,
        static_start_index=start,
        static_stop_index=stop,
        gyro_bias_rad_s=gyro_bias,
        gyro_noise_std_rad_s=gyro_noise,
        initial_quaternion_wxyz=initial_q,
        tilt_noise_std_rad=tilt_noise,
        diagnostics={
            "window_start_s": float(data.time_s[start]),
            "window_stop_s": float(data.time_s[stop - 1]),
            "window_samples": window,
            "selection_mode": "reviewed_explicit" if forced_window else "automatic_quietest",
            "requested_window_start_s": config.start_s,
            "requested_window_end_s": config.end_s,
            "median_acc_norm_g": np.median(acc_norm_g[start:stop], axis=0).tolist(),
            "corrected_gyro_rms_deg_s": np.rad2deg(corrected_rms).tolist(),
            "acceptance_thresholds": CalibrationThresholds(
                config.minimum_acc_norm_g, config.maximum_acc_norm_g,
                config.maximum_corrected_gyro_rms_deg_s,
            ).to_dict(),
            "accelerometer_bias_estimated": False,
            "note": "single-pose calibration cannot identify full accelerometer bias/scale",
        },
    )


def _robust_std(values: np.ndarray, axis: int | tuple[int, ...]) -> np.ndarray:
    median = np.median(values, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(values - median), axis=axis)
