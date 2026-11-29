"""Stable end-to-end entry points for the UI, CLI, and tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from cervical_imu_lab.calibration import (
    FunctionalAxisConfig,
    StaticCalibrationConfig,
    calibrate_static_window,
    estimate_functional_sagittal_axes,
)
from cervical_imu_lab.domain import (
    AnalysisConfig,
    ProjectSpec,
    SensorGeometry,
    TrialAnalysis,
)
from cervical_imu_lab.estimation.curve import CurveConfig, estimate_external_curves
from cervical_imu_lab.estimation.orientation import OrientationConfig, estimate_orientation
from cervical_imu_lab.estimation.sensitivity import analyze_curve_sensitivity
from cervical_imu_lab.io import (
    align_inertial_channels,
    assign_sensor_streams_to_geometry,
    load_delsys_csv,
    load_sensor_geometry,
)
from cervical_imu_lab.persistence.project import load_project
from cervical_imu_lab.persistence.provenance import build_provenance
from cervical_imu_lab.validation import assess_imu_quality


def analyze_trial(
    trial_path: str | Path,
    geometry: str | Path | SensorGeometry,
    config: AnalysisConfig | None = None,
    *,
    deterministic: bool = False,
) -> TrialAnalysis:
    """Load, calibrate, estimate, validate, and document one trial.

    The input workbook/current placement metadata determines geometry ordering;
    by default its endpoint S8/C7 is the body-relative base.  Recorded streams
    can be assigned to those nodes either label-for-label or in explicitly
    reversed workbook order.  This metadata is not promoted to imaging-verified
    anatomy.
    """

    config = config or AnalysisConfig()
    if isinstance(geometry, SensorGeometry):
        sensor_geometry = geometry
        if config.base_sensor_id and config.base_sensor_id != geometry.base_sensor_id:
            sensor_geometry = SensorGeometry(
                coordinates=geometry.coordinates,
                base_sensor_id=config.base_sensor_id,
                source_path=geometry.source_path,
                source_sha256=geometry.source_sha256,
            )
    else:
        sensor_geometry = load_sensor_geometry(geometry, base_sensor_id=config.base_sensor_id)
    recording = load_delsys_csv(trial_path)
    aligned = align_inertial_channels(recording)
    aligned = assign_sensor_streams_to_geometry(
        aligned,
        sensor_geometry,
        reverse=config.reverse_sensor_assignment,
    )
    qc = assess_imu_quality(aligned, sensor_geometry)
    if not qc.accepted:
        errors = "; ".join(flag.message for flag in qc.flags if flag.severity.value == "error")
        raise ValueError(f"trial failed inertial QC: {errors}")
    calibration = calibrate_static_window(
        aligned,
        StaticCalibrationConfig(
            window_s=config.static_window_s,
            start_s=config.static_window_start_s,
            end_s=config.static_window_end_s,
            **config.calibration_thresholds.to_dict(),
        ),
    )
    orientation = estimate_orientation(
        aligned,
        calibration,
        OrientationConfig(method=config.orientation_method, tau_acc_s=config.tau_acc_s),
    )
    sagittal = estimate_functional_sagittal_axes(
        aligned,
        calibration,
        FunctionalAxisConfig(
            nominal_axis=config.nominal_sagittal_axis,
            reference_sensor_id=sensor_geometry.base_sensor_id,
        ),
    )
    curve_config = CurveConfig(
        spline_smoothing=config.spline_smoothing,
        robust_huber_deg=config.robust_huber_deg,
        reference_frame_mode=config.reference_frame_mode,
        compute_uncertainty=config.compute_uncertainty,
        reference_sample=config.curve_reference_sample,
        reference_time_s=config.curve_reference_time_s,
        geometry_source_kind=config.geometry_source_kind,
        uncertainty_stride=config.uncertainty_stride,
    )
    discrete, spline = estimate_external_curves(sensor_geometry, orientation, sagittal, curve_config)
    sensitivity = analyze_curve_sensitivity(sensor_geometry, orientation, sagittal, spline, curve_config)
    provenance = build_provenance(
        recording,
        sensor_geometry,
        config,
        calibration,
        deterministic=deterministic,
    )
    return TrialAnalysis(
        recording=recording,
        geometry=sensor_geometry,
        aligned_imu=aligned,
        qc=qc,
        calibration=calibration,
        sagittal_calibration=sagittal,
        orientation=orientation,
        discrete_curve=discrete,
        spline_curve=spline,
        provenance=provenance,
        sensitivity=sensitivity,
    )


def analyze_estimator_from_shared(reference: TrialAnalysis, config: AnalysisConfig) -> TrialAnalysis:
    """Execute another estimator using the exact same calibrated trial and axes.

    Only orientation and its downstream discrete/robust reconstructions change.
    The caller verifies source and all non-estimator configuration identity.
    """
    orientation = estimate_orientation(
        reference.aligned_imu,
        reference.calibration,
        OrientationConfig(method=config.orientation_method, tau_acc_s=config.tau_acc_s),
    )
    curve_config = CurveConfig(
        spline_smoothing=config.spline_smoothing,
        robust_huber_deg=config.robust_huber_deg,
        reference_frame_mode=config.reference_frame_mode,
        compute_uncertainty=config.compute_uncertainty,
        reference_sample=config.curve_reference_sample,
        reference_time_s=config.curve_reference_time_s,
        geometry_source_kind=config.geometry_source_kind,
        uncertainty_stride=config.uncertainty_stride,
    )
    discrete, spline = estimate_external_curves(
        reference.geometry,
        orientation,
        reference.sagittal_calibration,
        curve_config,
    )
    return replace(
        reference,
        orientation=orientation,
        discrete_curve=discrete,
        spline_curve=spline,
        provenance=build_provenance(reference.recording, reference.geometry, config, reference.calibration),
        sensitivity=analyze_curve_sensitivity(
            reference.geometry,
            orientation,
            reference.sagittal_calibration,
            spline,
            curve_config,
        ),
    )


def analyze_corpus(
    trials_or_project: Sequence[str | Path] | ProjectSpec | str | Path,
    geometry: str | Path | SensorGeometry | None = None,
    config: AnalysisConfig | None = None,
    *,
    deterministic: bool = False,
) -> tuple[TrialAnalysis, ...]:
    """Analyze a deterministically sorted corpus or a saved project spec."""

    if isinstance(trials_or_project, ProjectSpec):
        project = trials_or_project
        trials = project.trial_files
        geometry_value: str | Path | SensorGeometry = project.geometry_file
        selected_config = config or project.analysis_config
        if config is None and project.base_sensor_id and selected_config.base_sensor_id is None:
            selected_config = replace(selected_config, base_sensor_id=project.base_sensor_id)
    elif isinstance(trials_or_project, (str, Path)) and Path(trials_or_project).suffix.lower() == ".json":
        project = load_project(trials_or_project)
        trials = project.trial_files
        geometry_value = project.geometry_file
        selected_config = config or project.analysis_config
        if config is None and project.base_sensor_id and selected_config.base_sensor_id is None:
            selected_config = replace(selected_config, base_sensor_id=project.base_sensor_id)
    else:
        if isinstance(trials_or_project, (str, Path)):
            trials = (trials_or_project,)
        else:
            trials = tuple(trials_or_project)
        if geometry is None:
            raise ValueError("geometry is required when no project specification is supplied")
        geometry_value = geometry
        selected_config = config or AnalysisConfig()
    ordered_trials = sorted((Path(item).resolve() for item in trials), key=lambda path: str(path).casefold())
    return tuple(
        analyze_trial(
            trial,
            geometry_value,
            selected_config,
            deterministic=deterministic,
        )
        for trial in ordered_trials
    )


__all__ = ["analyze_corpus", "analyze_trial"]
