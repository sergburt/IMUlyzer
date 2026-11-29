from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from cervical_imu_lab.video.backends.klt import KLTTracker
from cervical_imu_lab.video.models import TrackingResult
from cervical_imu_lab.video.synthetic_matrix import (
    SyntheticCaseStatus,
    SyntheticExperimentMatrix,
    SyntheticMatrixFactor,
    SyntheticMatrixIncompleteError,
    SyntheticRecoveryCriteria,
    assemble_synthetic_matrix_result,
    build_stage_k1_synthetic_matrix,
    evaluate_synthetic_tracking_recovery,
    export_synthetic_matrix_result,
    run_synthetic_recovery_matrix,
    synthetic_profile,
    synthetic_tracking_to_evaluation_observations,
)
from cervical_imu_lab.video.synthetic_validation import (
    SyntheticMotionKeyframe,
    SyntheticValidationConfig,
)


def _matrix():
    return build_stage_k1_synthetic_matrix(
        protocol_sha256="a" * 64,
        acceptance_criteria_sha256="b" * 64,
    )


def _truth_tracking(case, sequence, *, force_valid: bool = False) -> TrackingResult:
    manifest = sequence.manifest
    frame_count = len(manifest.frame_indices)
    sensor_count = len(manifest.sensor_ids)
    endpoints = np.empty((frame_count, sensor_count, 2, 2), dtype=np.float64)
    centers = np.empty((frame_count, sensor_count, 2), dtype=np.float64)
    angles = np.empty((frame_count, sensor_count), dtype=np.float64)
    valid = np.empty((frame_count, sensor_count), dtype=np.bool_)
    for frame_position, frame_index in enumerate(manifest.frame_indices):
        for sensor_position, sensor_id in enumerate(manifest.sensor_ids):
            truth = manifest.record(frame_index, sensor_id)
            endpoints[frame_position, sensor_position] = (
                truth.ordered_lower_xy,
                truth.ordered_upper_xy,
            )
            centers[frame_position, sensor_position] = truth.sensor_center_xy
            angles[frame_position, sensor_position] = truth.angle_rad
            valid[frame_position, sensor_position] = force_valid or (
                truth.visibility.value != "fully_occluded" and not truth.identity_ambiguous
            )
    endpoints[~valid] = np.nan
    centers[~valid] = np.nan
    angles[~valid] = np.nan
    return TrackingResult(
        backend_id="synthetic-truth-oracle",
        sensor_ids=manifest.sensor_ids,
        frame_indices=np.asarray(manifest.frame_indices, dtype=np.int64),
        timestamps_s=np.asarray(manifest.presentation_times_s, dtype=np.float64),
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=angles,
        confidence=valid.astype(np.float64),
        valid=valid,
        profile=synthetic_profile(case),
        metadata={"synthetic_manifest_sha256": manifest.manifest_sha256},
    )


def _criteria(*, acceptance_hash: str = "b" * 64) -> SyntheticRecoveryCriteria:
    return SyntheticRecoveryCriteria(
        criteria_id="stage-k1-prelocked-test-limits",
        criteria_document_sha256=acceptance_hash,
        locked_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
        max_endpoint_p95_px=1e-8,
        max_center_p95_px=1e-8,
        max_angle_rmse_deg=1e-8,
        max_scale_p95_mm_per_px=1e-8,
        max_relative_position_p95_mm=1e-8,
        max_relative_displacement_p95_mm=1e-8,
        min_measured_coverage_fraction=1.0,
        max_false_continuity_fraction=0.0,
        max_identity_swap_fraction=0.0,
        max_reacquisition_delay_frames=100.0,
        max_reacquisition_center_p95_px=1e-8,
    )


def _single_case_matrix(
    matrix: SyntheticExperimentMatrix,
    *,
    factor: SyntheticMatrixFactor = SyntheticMatrixFactor.BASELINE,
) -> SyntheticExperimentMatrix:
    case = next(row for row in matrix.cases if row.factor is factor)
    return SyntheticExperimentMatrix(
        matrix_id=f"{matrix.matrix_id}-{case.case_id}-only",
        protocol_sha256=matrix.protocol_sha256,
        acceptance_criteria_sha256=matrix.acceptance_criteria_sha256,
        cases=(case,),
    )


def test_stage_k1_matrix_is_locked_deterministic_and_systematic() -> None:
    first = _matrix()
    second = _matrix()

    assert first.matrix_sha256 == second.matrix_sha256
    assert len(first.cases) == 13
    assert len({case.configuration.configuration_sha256 for case in first.cases}) == 13
    assert {case.factor for case in first.cases} == set(SyntheticMatrixFactor)
    assert all(case.case_sha256 for case in first.cases)
    with pytest.raises(ValueError, match="SHA-256"):
        build_stage_k1_synthetic_matrix(
            protocol_sha256="not-a-hash",
            acceptance_criteria_sha256="b" * 64,
        )


def test_synthetic_truth_oracle_recovers_all_declared_quantities() -> None:
    matrix = _matrix()
    case, sequence = next(matrix.iter_sequences())
    report = evaluate_synthetic_tracking_recovery(
        case,
        sequence,
        _truth_tracking(case, sequence),
    )

    assert report.truth_manifest_sha256 == sequence.manifest.manifest_sha256
    for metric in (
        "ordered_endpoint_disagreement_px",
        "holder_midpoint_disagreement_px",
        "sensor_center_disagreement_px",
        "holder_angle_disagreement_deg",
        "local_scale_disagreement_mm_per_px",
        "s8_relative_position_disagreement_mm",
        "s8_relative_displacement_disagreement_mm",
    ):
        assert report.metrics[metric]["p95"] == pytest.approx(0.0, abs=1e-10)
    assert report.metrics["measured_coverage_fraction"] == pytest.approx(1.0)
    assert report.metrics["false_continuity_holder_frames"] == 0


def test_occlusion_continuity_is_flagged_and_configuration_mismatch_rejected() -> None:
    matrix = _matrix()
    case = next(row for row in matrix.cases if row.factor is SyntheticMatrixFactor.FULL_OCCLUSION_AND_GAP)
    sequence = next(
        generated for row, generated in matrix.iter_sequences() if row.case_id == case.case_id
    )
    report = evaluate_synthetic_tracking_recovery(
        case,
        sequence,
        _truth_tracking(case, sequence, force_valid=True),
    )
    assert report.metrics["declared_missing_holder_frames"] > 0
    assert report.metrics["false_continuity_holder_frames"] == report.metrics[
        "declared_missing_holder_frames"
    ]

    other_case = replace(matrix.cases[0], case_id="mismatched")
    with pytest.raises(ValueError, match="configurations differ"):
        evaluate_synthetic_tracking_recovery(
            other_case,
            sequence,
            _truth_tracking(case, sequence),
        )


def test_oracle_runs_complete_matrix_exports_hash_and_adapts_exact_k3_axes(tmp_path) -> None:
    matrix = _matrix()
    started = datetime(2026, 8, 27, tzinfo=UTC)

    result = run_synthetic_recovery_matrix(
        matrix,
        _criteria(),
        lambda case, sequence, _profile: _truth_tracking(case, sequence),
        execution_started_at_utc=started,
    )

    assert result.complete_case_coverage
    assert result.passed
    assert len(result.case_results) == len(matrix.cases)
    assert all(row.status is SyntheticCaseStatus.PASSED for row in result.case_results)
    exported = export_synthetic_matrix_result(result, tmp_path)
    payload = json.loads(exported.read_text(encoding="utf-8"))
    assert payload["result_sha256"] == result.result_sha256
    assert payload["scientific_scope"]["selection_uses_imu"] is False
    assert len(payload["scenario_reports"]) == len(matrix.cases)

    case, sequence = next(matrix.iter_sequences())
    tracking = _truth_tracking(case, sequence)
    observations = synthetic_tracking_to_evaluation_observations(case, sequence, tracking)
    assert len(observations) == len(sequence.manifest.records)
    assert {row.pts for row in observations} == set(sequence.manifest.pts)
    assert all(row.frame_key.source_video_sha256 == sequence.manifest.source_sha256 for row in observations)

    wrong_time = replace(
        tracking,
        timestamps_s=np.asarray(tracking.timestamps_s) + 1e-3,
    )
    with pytest.raises(ValueError, match="timestamps"):
        synthetic_tracking_to_evaluation_observations(case, sequence, wrong_time)


def test_broken_backend_fails_locked_criteria_and_result_hash_ignores_order_and_runtime() -> None:
    matrix = _single_case_matrix(_matrix())
    criteria = _criteria()
    started = datetime(2026, 8, 27, tzinfo=UTC)

    def broken(case, sequence, _profile):
        truth = _truth_tracking(case, sequence)
        endpoints = np.asarray(truth.endpoints_xy).copy()
        centers = np.asarray(truth.centers_xy).copy()
        endpoints[truth.valid] += 10.0
        centers[truth.valid] += 10.0
        return replace(truth, endpoints_xy=endpoints, centers_xy=centers)

    result = run_synthetic_recovery_matrix(
        matrix,
        criteria,
        broken,
        execution_started_at_utc=started,
    )
    assert not result.passed
    assert result.case_results[0].status is SyntheticCaseStatus.FAILED_CRITERIA
    assert not result.case_results[0].criteria_checks["ordered_endpoint_p95_px"]["passed"]

    oracle = run_synthetic_recovery_matrix(
        _matrix(),
        criteria,
        lambda case, sequence, _profile: _truth_tracking(case, sequence),
        execution_started_at_utc=started,
    )
    reordered = assemble_synthetic_matrix_result(
        _matrix(),
        criteria,
        tuple(reversed(oracle.case_results)),
        execution_started_at_utc=started + timedelta(minutes=10),
    )
    assert reordered.result_sha256 == oracle.result_sha256


def test_missing_and_failed_scenarios_are_explicit_and_omission_is_rejected() -> None:
    matrix = _single_case_matrix(_matrix())
    criteria = _criteria()
    started = datetime(2026, 8, 27, tzinfo=UTC)

    missing = run_synthetic_recovery_matrix(
        matrix,
        criteria,
        lambda _case, _sequence, _profile: None,
        execution_started_at_utc=started,
    )
    assert not missing.passed
    assert missing.missing_case_ids == (matrix.cases[0].case_id,)
    assert missing.case_results[0].status is SyntheticCaseStatus.MISSING

    def failed(_case, _sequence, _profile):
        raise RuntimeError("deliberate offline backend failure")

    execution_failed = run_synthetic_recovery_matrix(
        matrix,
        criteria,
        failed,
        execution_started_at_utc=started,
    )
    assert execution_failed.case_results[0].status is SyntheticCaseStatus.EXECUTION_FAILED
    assert execution_failed.case_results[0].error_type == "RuntimeError"

    with pytest.raises(SyntheticMatrixIncompleteError, match="missing"):
        assemble_synthetic_matrix_result(
            matrix,
            criteria,
            (),
            execution_started_at_utc=started,
        )
    with pytest.raises(ValueError, match="locked before"):
        run_synthetic_recovery_matrix(
            matrix,
            replace(criteria, locked_at_utc=started),
            lambda case, sequence, _profile: _truth_tracking(case, sequence),
            execution_started_at_utc=started,
        )


def test_matrix_seed_is_deterministic_and_changes_canonical_hash() -> None:
    base = SyntheticValidationConfig(frame_count=12, seed=11)
    first = build_stage_k1_synthetic_matrix(
        protocol_sha256="a" * 64,
        acceptance_criteria_sha256="b" * 64,
        base_configuration=base,
    )
    same = build_stage_k1_synthetic_matrix(
        protocol_sha256="a" * 64,
        acceptance_criteria_sha256="b" * 64,
        base_configuration=replace(base),
    )
    changed = build_stage_k1_synthetic_matrix(
        protocol_sha256="a" * 64,
        acceptance_criteria_sha256="b" * 64,
        base_configuration=replace(base, seed=12),
    )
    assert first.matrix_sha256 == same.matrix_sha256
    assert first.matrix_sha256 != changed.matrix_sha256


def test_actual_enhanced_klt_offline_baseline_smoke() -> None:
    base = SyntheticValidationConfig(
        width_px=480,
        height_px=360,
        frame_count=12,
        sensor_ids=("S1", "S2", "S8"),
        base_sensor_id="S8",
        holder_spacing_px=48.0,
        motion_keyframes=(
            SyntheticMotionKeyframe(0),
            SyntheticMotionKeyframe(
                11,
                translation_xy=(6.0, -3.0),
                rotation_deg=4.0,
                scale=1.02,
            ),
        ),
    )
    matrix = _single_case_matrix(
        build_stage_k1_synthetic_matrix(
            protocol_sha256="a" * 64,
            acceptance_criteria_sha256="b" * 64,
            base_configuration=base,
        )
    )
    criteria = replace(
        _criteria(),
        max_endpoint_p95_px=3.0,
        max_center_p95_px=3.0,
        max_angle_rmse_deg=8.0,
        max_scale_p95_mm_per_px=0.25,
        max_relative_position_p95_mm=6.0,
        max_relative_displacement_p95_mm=6.0,
        min_measured_coverage_fraction=0.8,
        max_identity_swap_fraction=0.05,
    )
    result = run_synthetic_recovery_matrix(
        matrix,
        criteria,
        KLTTracker(),
        execution_started_at_utc=datetime(2026, 8, 27, tzinfo=UTC),
    )

    assert result.complete_case_coverage
    assert result.passed, result.case_results[0].to_dict()
    assert result.case_results[0].recovery_report.metrics[
        "sensor_center_disagreement_px"
    ]["p95"] < 3.0
