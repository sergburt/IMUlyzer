"""Per-sensor functional sagittal axes from full three-axis gyroscope data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cervical_imu_lab.domain import AlignedImuData, CalibrationResult, SagittalCalibration


@dataclass(frozen=True, slots=True)
class FunctionalAxisConfig:
    nominal_axis: str = "Y"
    minimum_explained_variance: float = 0.80
    minimum_reference_correlation: float = 0.25
    huber_iterations: int = 4
    reference_sensor_id: str | None = None

    def __post_init__(self) -> None:
        if self.nominal_axis not in {"X", "Y", "Z"}:
            raise ValueError("nominal axis must be X, Y, or Z")
        if not 0 < self.minimum_explained_variance <= 1:
            raise ValueError("minimum_explained_variance must be in (0, 1]")


def estimate_functional_sagittal_axes(
    data: AlignedImuData,
    calibration: CalibrationResult,
    config: FunctionalAxisConfig | None = None,
) -> SagittalCalibration:
    """Estimate one local functional flexion axis per sensor.

    A robust weighted scatter eigenvector supplies the unsigned axis.  The base
    sensor is signed toward the declared nominal local axis; other sensors are
    signed to maximize projected-rate correlation with the base, falling back
    to their nominal-axis sign when correlation is weak.  This makes sign
    continuity explicit rather than assuming every raw Y axis is equivalent.
    """

    config = config or FunctionalAxisConfig()
    if data.sensor_ids != calibration.sensor_ids:
        raise ValueError("calibration sensor order does not match aligned data")
    nominal = np.eye(3)["XYZ".index(config.nominal_axis)]
    corrected = data.angular_velocity_rad_s - calibration.gyro_bias_rad_s[None, :, :]
    axes = np.empty((len(data.sensor_ids), 3), dtype=np.float64)
    explained = np.empty(len(data.sensor_ids), dtype=np.float64)
    sign_sources: list[str] = []
    projected_rates: list[np.ndarray] = []

    for sensor_index in range(len(data.sensor_ids)):
        values = corrected[data.valid_mask[:, sensor_index], sensor_index]
        centre = np.median(values, axis=0)
        centred = values - centre
        weights = np.ones(len(centred), dtype=np.float64)
        axis = nominal.copy()
        eigenvalues = np.zeros(3)
        for _ in range(config.huber_iterations):
            scatter = (centred * weights[:, None]).T @ centred / max(weights.sum(), 1.0)
            eigenvalues, eigenvectors = np.linalg.eigh(scatter)
            axis = eigenvectors[:, int(np.argmax(eigenvalues))]
            perpendicular = centred - np.outer(centred @ axis, axis)
            residual = np.linalg.norm(perpendicular, axis=1)
            scale = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-12
            threshold = 2.5 * scale
            weights = np.minimum(1.0, threshold / np.maximum(residual, 1e-12))
        if np.dot(axis, nominal) < 0:
            axis = -axis
        axes[sensor_index] = axis / np.linalg.norm(axis)
        total = float(np.maximum(eigenvalues, 0).sum())
        explained[sensor_index] = float(np.max(eigenvalues) / total) if total > 0 else 0.0
        projected_rates.append(corrected[:, sensor_index] @ axes[sensor_index])

    reference_index = (
        data.sensor_ids.index(config.reference_sensor_id)
        if config.reference_sensor_id is not None
        else len(data.sensor_ids) - 1
    )
    sign_sources = ["" for _ in data.sensor_ids]
    sign_sources[reference_index] = "nominal_axis_reference"
    reference_rate = projected_rates[reference_index]
    correlations = [0.0 for _ in data.sensor_ids]
    correlations[reference_index] = 1.0
    for sensor_index in range(len(data.sensor_ids)):
        if sensor_index == reference_index:
            continue
        valid = data.valid_mask[:, reference_index] & data.valid_mask[:, sensor_index]
        correlation = _safe_correlation(reference_rate[valid], projected_rates[sensor_index][valid])
        if abs(correlation) >= config.minimum_reference_correlation:
            if correlation < 0:
                axes[sensor_index] *= -1.0
                projected_rates[sensor_index] *= -1.0
                correlation = -correlation
            sign_sources[sensor_index] = "base_rate_correlation"
        else:
            sign_sources[sensor_index] = "nominal_axis_weak_correlation"
        correlations[sensor_index] = float(correlation)

    return SagittalCalibration(
        sensor_ids=data.sensor_ids,
        axes_sensor_frame=axes,
        explained_variance=explained,
        nominal_axis=config.nominal_axis,
        diagnostics={
            "estimation_source": "automatic_from_this_trial",
            "valid_motion_samples_by_sensor": {
                sensor_id: int(data.valid_mask[:, index].sum())
                for index, sensor_id in enumerate(data.sensor_ids)
            },
            "corrected_gyro_variation_rad_s_by_sensor": {
                sensor_id: float(np.linalg.norm(np.std(corrected[data.valid_mask[:, index], index], axis=0)))
                for index, sensor_id in enumerate(data.sensor_ids)
            },
            "sign_source_by_sensor": dict(zip(data.sensor_ids, sign_sources, strict=True)),
            "base_projected_rate_correlation": dict(zip(data.sensor_ids, correlations, strict=True)),
            "reference_sensor_id": data.sensor_ids[reference_index],
            "planarity_warning_sensors": [
                sensor_id
                for sensor_id, variance in zip(data.sensor_ids, explained, strict=True)
                if variance < config.minimum_explained_variance
            ],
            "interpretation": "variance is gyro energy captured by each sensor-local functional axis",
        },
    )


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 3 or np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])
