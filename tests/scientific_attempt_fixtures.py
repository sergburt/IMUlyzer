"""Shared Methods attempt fixtures, independent of removed workspace adapters."""

from __future__ import annotations

import numpy as np

from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    AttemptRecord,
    AttemptStatus,
    ComparisonRunResult,
    RunState,
    build_attempts,
)
from cervical_imu_lab.estimation.comparison_specs import (
    AlgorithmConfiguration,
    AnalysisScope,
    ComparisonFamily,
    ComparisonManifest,
    ComparisonMode,
    EvidenceDigest,
    FunctionalAxisSource,
    FunctionalAxisSpec,
    GyroscopeBiasPolicy,
    OrientationEstimator,
    ReconstructionMode,
    ReconstructionSpec,
    ScopeKind,
    StaticCalibrationSource,
    StaticCalibrationSpec,
)
from cervical_imu_lab.estimation.corpus_comparison import COMPARISON_PHASE_PERCENT, OUTPUT_SCHEMA


def _configuration(orientation: OrientationEstimator) -> AlgorithmConfiguration:
    return AlgorithmConfiguration(
        orientation=orientation,
        bias_policy=GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS,
        static_calibration=StaticCalibrationSpec(StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW),
        functional_axis=FunctionalAxisSpec(FunctionalAxisSource.SAME_TRIAL),
        reconstruction=ReconstructionSpec(ReconstructionMode.ROBUST_SPATIAL, 0.2, 3.0),
        tau_acc_s=3.0,
    )


def _manifest(trial_ids: tuple[str, ...] = ("E1_1", "E1_2")) -> ComparisonManifest:
    return ComparisonManifest(
        family=ComparisonFamily.MATCHED_ORIENTATION,
        mode=ComparisonMode.SCIENTIFIC_COMPARABLE,
        scope=AnalysisScope(ScopeKind.EXPLICIT_TRIALS, trial_ids),
        reference=_configuration(OrientationEstimator.CAUSAL_VQF_6D),
        comparators=(_configuration(OrientationEstimator.COMPLEMENTARY_6D),),
        sources=tuple(
            EvidenceDigest(f"trial:{trial_id}", f"{index + 1:x}" * 64)
            for index, trial_id in enumerate(trial_ids)
        ),
        code_identity=EvidenceDigest("source_tree", "f" * 64),
    )


def _output(
    manifest: ComparisonManifest,
    attempt,
    *,
    direction: str = "extension_to_flexion",
    gap: bool = False,
    schema: str = OUTPUT_SCHEMA,
    source_sha256_override: str | None = None,
    common_pipeline_sha256_override: str | None = None,
) -> AttemptOutput:
    samples = len(COMPARISON_PHASE_PERCENT)
    sensor_ids = tuple(f"S{index}" for index in range(8, 0, -1))
    time = np.linspace(0.0, 0.4, samples)
    phase = COMPARISON_PHASE_PERCENT.copy()
    offset = 10.0 if attempt.configuration.orientation is OrientationEstimator.COMPLEMENTARY_6D else 0.0
    external = offset + np.linspace(0.0, 4.0, samples)
    tangent = np.stack([factor * external for factor in np.linspace(0.0, 1.0, 8)], axis=1)
    positions = np.zeros((samples, len(sensor_ids), 3), dtype=float)
    for index in range(1, len(sensor_ids)):
        positions[:, index, 0] = 10.0 * index + external
        positions[:, index, 1] = 20.0 * index + 2.0 * external
    quaternions = np.zeros((samples, len(sensor_ids), 4), dtype=float)
    quaternions[..., 0] = 1.0
    bias = np.zeros((samples, len(sensor_ids), 3), dtype=float)
    sigma = np.full((samples, len(sensor_ids)), 0.01, dtype=float)
    valid = np.ones((samples, len(sensor_ids)), dtype=np.bool_)
    if gap:
        gap_slice = slice(30, 71)
        valid[gap_slice] = False
        external[gap_slice] = np.nan
        tangent[gap_slice] = np.nan
        positions[gap_slice] = np.nan
        quaternions[gap_slice] = np.nan
        bias[gap_slice] = np.nan
        sigma[gap_slice] = np.nan
    rest = np.zeros_like(valid)
    source_sha256 = {item.name: item.sha256 for item in manifest.sources}[f"trial:{attempt.trial_id}"]
    arrays: dict[str, np.ndarray] = {
        "time_s": time,
        "phase_percent": phase,
        "valid_mask": valid,
        "external_angle_deg": external,
        "functional_orientation_deg": tangent,
        "sensing_centre_position_mm": positions,
        "orientation_quaternion_wxyz": quaternions,
        "gyro_bias_rad_s": bias,
    }
    if schema == OUTPUT_SCHEMA:
        arrays["reconstructed_tangent_change_deg"] = tangent.copy()
    if attempt.configuration.orientation is OrientationEstimator.CAUSAL_VQF_6D:
        arrays["gyro_bias_sigma_rad_s"] = sigma
        arrays["rest_detected"] = rest
    return AttemptOutput(
        arrays=arrays,
        metadata={
            "schema": schema,
            "trial_id": attempt.trial_id,
            "series_id": "E1",
            "direction": direction,
            "sensor_ids": list(sensor_ids),
            "anchor_sensor_id": "S8",
            "anchor_is_constructed_zero": True,
            "coordinate_frame": ("S8/C7-relative physiological sagittal (+X anterior, +Y cranial)"),
            "estimand_id": "external_s8_c7_relative_planar_sensor_centre_chain",
            "geometry_sha256": "d" * 64,
            "phase_normalization": manifest.common_pipeline.phase_normalization,
            "native_sample_count": 501,
            "comparison_phase_sample_count": samples,
            "missingness_policy": manifest.common_pipeline.missingness_policy,
            "units": {
                "time_s": "s",
                "phase_percent": "%",
                "external_angle_deg": "deg",
                "functional_orientation_deg": "deg",
                "sensing_centre_position_mm": "mm",
                **({"reconstructed_tangent_change_deg": "deg"} if schema == OUTPUT_SCHEMA else {}),
            },
            "configuration_sha256": attempt.configuration.configuration_sha256,
            "common_pipeline_sha256": common_pipeline_sha256_override
            or manifest.common_pipeline.common_pipeline_sha256,
            "curve": {
                "curve_reference_sample": ("start" if direction == "extension_to_flexion" else "end"),
                "curve_reference_time_s": 0.0 if direction == "extension_to_flexion" else 0.4,
            },
            "source_sha256": source_sha256_override or source_sha256,
            "geometry_source_kind": "workbook",
            "geometry_cache_identity": "workbook:test",
            "scientific_interpretation": ("algorithm_or_configuration_dependence_not_accuracy"),
        },
        valid_observation_count=int(valid.sum()),
        missing_observation_count=int(valid.size - valid.sum()),
    )


def _result(
    *,
    directions: dict[str, str] | None = None,
    gaps: set[str] | None = None,
    statuses: dict[tuple[str, str], AttemptStatus] | None = None,
    invalid_schema: tuple[str, str] | None = None,
    invalid_source: tuple[str, str] | None = None,
    invalid_common_pipeline: tuple[str, str] | None = None,
) -> ComparisonRunResult:
    manifest = _manifest()
    records: list[AttemptRecord] = []
    for attempt in build_attempts(manifest):
        status = (statuses or {}).get((attempt.trial_id, attempt.role), AttemptStatus.COMPLETED)
        output = None
        if status in {AttemptStatus.COMPLETED, AttemptStatus.CACHED}:
            output = _output(
                manifest,
                attempt,
                direction=(directions or {}).get(attempt.trial_id, "extension_to_flexion"),
                gap=attempt.trial_id in (gaps or set()),
                schema=(
                    "wrong.schema" if invalid_schema == (attempt.trial_id, attempt.role) else OUTPUT_SCHEMA
                ),
                source_sha256_override=(
                    "a" * 64 if invalid_source == (attempt.trial_id, attempt.role) else None
                ),
                common_pipeline_sha256_override=(
                    "b" * 64 if invalid_common_pipeline == (attempt.trial_id, attempt.role) else None
                ),
            )
        records.append(
            AttemptRecord(
                attempt=attempt,
                status=status,
                runtime_seconds=0.1,
                output=output,
                message="required branch failed" if status is AttemptStatus.FAILED else "",
                exception_type="RuntimeError" if status is AttemptStatus.FAILED else "",
            )
        )
    state = (
        RunState.COMPLETE
        if all(record.status in {AttemptStatus.COMPLETED, AttemptStatus.CACHED} for record in records)
        else RunState.COMPLETE_WITH_FAILURES
    )
    return ComparisonRunResult(manifest, state, tuple(records), 0.4)
