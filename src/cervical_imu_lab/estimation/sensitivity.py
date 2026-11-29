"""Deterministic one-at-a-time model sensitivity checks."""

from __future__ import annotations

import numpy as np

from cervical_imu_lab.domain import (
    CurveEstimate,
    OrientationEstimate,
    SagittalCalibration,
    SensitivitySummary,
    SensorCoordinate,
    SensorGeometry,
)
from cervical_imu_lab.estimation.curve import CurveConfig, estimate_external_curves


def analyze_curve_sensitivity(
    geometry: SensorGeometry,
    orientation: OrientationEstimate,
    sagittal: SagittalCalibration,
    baseline: CurveEstimate,
    config: CurveConfig,
    *,
    length_fraction: float = 0.02,
    axis_perturbation_deg: float = 2.0,
) -> SensitivitySummary:
    """Perturb link scale, functional axes, and smoothing independently."""

    effects: dict[str, float] = {}
    no_uncertainty = CurveConfig(
        spline_smoothing=config.spline_smoothing,
        robust_huber_deg=config.robust_huber_deg,
        reference_frame_mode=config.reference_frame_mode,
        compute_uncertainty=False,
        reference_sample=config.reference_sample,
        reference_time_s=config.reference_time_s,
        geometry_source_kind=config.geometry_source_kind,
        uncertainty_stride=config.uncertainty_stride,
    )
    for sign, label in ((1.0, "link_lengths_plus"), (-1.0, "link_lengths_minus")):
        perturbed_geometry = _scaled_geometry(geometry, 1.0 + sign * length_fraction)
        _, estimate = estimate_external_curves(
            perturbed_geometry, orientation, sagittal, no_uncertainty
        )
        effects[label] = _point_rmse(baseline, estimate)

    perturbed_axes = _tilted_axes(sagittal, np.deg2rad(axis_perturbation_deg))
    _, estimate = estimate_external_curves(
        geometry, orientation, perturbed_axes, no_uncertainty
    )
    effects["functional_axes_plus"] = _point_rmse(baseline, estimate)

    smoothing_value = max(config.spline_smoothing * 2.0, 0.05)
    smoothing_config = CurveConfig(
        spline_smoothing=smoothing_value,
        robust_huber_deg=config.robust_huber_deg,
        reference_frame_mode=config.reference_frame_mode,
        compute_uncertainty=False,
        reference_sample=config.reference_sample,
        reference_time_s=config.reference_time_s,
        geometry_source_kind=config.geometry_source_kind,
        uncertainty_stride=config.uncertainty_stride,
    )
    _, estimate = estimate_external_curves(
        geometry, orientation, sagittal, smoothing_config
    )
    effects["spline_smoothing_double"] = _point_rmse(baseline, estimate)

    return SensitivitySummary(
        rms_effect_mm=effects,
        perturbations={
            "link_length_fraction": length_fraction,
            "functional_axis_deg": axis_perturbation_deg,
            "baseline_spline_smoothing": config.spline_smoothing,
            "tested_spline_smoothing": smoothing_value,
        },
    )


def _scaled_geometry(geometry: SensorGeometry, scale: float) -> SensorGeometry:
    ordered = geometry.coordinates
    base = next(item for item in ordered if item.sensor_id == geometry.base_sensor_id)
    coordinates = tuple(
        SensorCoordinate(
            sensor_number=item.sensor_number,
            sensor_id=item.sensor_id,
            vertebrae_placement=item.vertebrae_placement,
            x_mm=base.x_mm + scale * (item.x_mm - base.x_mm),
            y_mm=base.y_mm + scale * (item.y_mm - base.y_mm),
            description=item.description,
        )
        for item in ordered
    )
    return SensorGeometry(
        coordinates=coordinates,
        base_sensor_id=geometry.base_sensor_id,
        source_path=geometry.source_path,
        source_sha256=geometry.source_sha256,
    )


def _tilted_axes(sagittal: SagittalCalibration, angle: float) -> SagittalCalibration:
    output = np.empty_like(sagittal.axes_sensor_frame)
    for index, axis in enumerate(sagittal.axes_sensor_frame):
        basis = np.eye(3)[int(np.argmin(np.abs(axis)))]
        perpendicular = basis - axis * float(np.dot(axis, basis))
        perpendicular /= np.linalg.norm(perpendicular)
        output[index] = np.cos(angle) * axis + np.sin(angle) * perpendicular
    return SagittalCalibration(
        sensor_ids=sagittal.sensor_ids,
        axes_sensor_frame=output,
        explained_variance=sagittal.explained_variance,
        nominal_axis=sagittal.nominal_axis,
        diagnostics={
            **dict(sagittal.diagnostics),
            "sensitivity_axis_perturbation_deg": float(np.rad2deg(angle)),
        },
    )


def _point_rmse(left: CurveEstimate, right: CurveEstimate) -> float:
    return float(np.sqrt(np.mean((left.points_mm - right.points_mm) ** 2)))


__all__ = ["analyze_curve_sensitivity"]
