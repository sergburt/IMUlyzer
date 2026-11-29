from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cervical_imu_lab.video.comparison import compare_angle_series
from cervical_imu_lab.video.synchronization_validation import (
    MovementEvent,
    NeutralMarkerAlternative,
    SynchronizationEnsemble,
    enumerate_synchronization_candidates,
)
from cervical_imu_lab.video.validation_batch import (
    BatchEvidenceBindings,
    CandidateAgreementOutcome,
    CrossModalAgreementKind,
    CrossModalRecordSpecification,
    MetricRole,
    ObservationRepresentation,
    TrialMetricRecord,
    aggregate_trial_metrics,
    export_batch_report,
    phase_binned_trial_records,
    records_from_agreement,
    records_from_synchronization_ensemble,
)

SOURCE_HASH = "c" * 64
CONFIG_HASH = "d" * 64
SYNC_HASH = "e" * 64
SYNC_IDS = ("manual-anchor-1",)
BINDINGS = BatchEvidenceBindings(
    protocol_sha256="1" * 64,
    partition_manifest_sha256="2" * 64,
    configuration_matrix_sha256="3" * 64,
    annotation_campaign_payload_sha256="4" * 64,
    estimand_ids=("imu-video-external-angle", "phase-angle"),
    campaign_ready_for_analysis=True,
    synchronization_ensemble_sha256=SYNC_HASH,
    expected_synchronization_candidate_ids=SYNC_IDS,
)


def _records(trial_id: str, offset: float) -> tuple[TrialMetricRecord, ...]:
    times = np.asarray([0.0, 1.0, 2.0, 3.0])
    agreement = compare_angle_series(
        times,
        np.asarray([0.0, 1.0, 2.0, 3.0]) + offset,
        times,
        np.asarray([0.0, 1.0, 2.0, 3.0]),
    )
    return records_from_agreement(
        agreement,
        series_id="E1",
        trial_id=trial_id,
        direction="E-to-F",
        source_video_sha256=SOURCE_HASH,
        configuration_sha256=CONFIG_HASH,
        backend_id="advanced_klt",
        preprocessing_id="off_original",
        synchronization_id="manual-anchor-1",
        geometry_source="measured_2d",
        scale_model="pooled_holder_scale",
        representation=ObservationRepresentation.REVIEWED,
        estimand_id="imu-video-external-angle",
        additional_metadata={
            "synchronization_ensemble_sha256": SYNC_HASH,
            "expected_synchronization_candidate_ids": list(SYNC_IDS),
            "synchronization_candidate": {"candidate_id": "manual-anchor-1"},
            "intended_representation": ObservationRepresentation.REVIEWED.value,
        },
    )


def _ensemble_bindings(
    ensemble: SynchronizationEnsemble,
    *,
    estimands: tuple[str, ...] = ("imu-video-external-angle",),
) -> BatchEvidenceBindings:
    return BatchEvidenceBindings(
        protocol_sha256="1" * 64,
        partition_manifest_sha256="2" * 64,
        configuration_matrix_sha256="3" * 64,
        annotation_campaign_payload_sha256="4" * 64,
        estimand_ids=estimands,
        campaign_ready_for_analysis=True,
        synchronization_ensemble_sha256=ensemble.ensemble_sha256,
        expected_synchronization_candidate_ids=ensemble.expected_candidate_ids,
    )


def _two_candidate_ensemble() -> SynchronizationEnsemble:
    return enumerate_synchronization_candidates(
        neutral_marker_alternatives=(
            NeutralMarkerAlternative("reviewer-a", 0.0, 0.0),
            NeutralMarkerAlternative("reviewer-b", 0.0, 0.0),
        ),
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )


def test_agreement_becomes_whole_trial_records_and_aggregates_by_trial() -> None:
    records = _records("E1_1", 1.0) + _records("E1_2", 2.0)
    report = aggregate_trial_metrics(records, evidence_bindings=BINDINGS)

    rmse = [
        item
        for item in report.aggregations
        if item.strata["metric_name"] == "external_angle_rmse"
    ][0]
    assert rmse.n_trials_total == 2
    assert rmse.n_trials_observed == 2
    assert rmse.median == pytest.approx(1.5)
    assert report.scientific_scope["statistical_unit"] == "whole trial"
    assert report.scientific_scope["imu_is_independent_ground_truth"] is False


def test_phase_bins_remain_one_record_per_trial_bin() -> None:
    common = {
        "series_id": "E2",
        "trial_id": "E2_1",
        "direction": "F-to-E",
        "role": MetricRole.IMU_VIDEO_CROSS_MODAL,
        "source_video_sha256": SOURCE_HASH,
        "configuration_sha256": CONFIG_HASH,
        "estimand_id": "phase-angle",
    }
    rows = phase_binned_trial_records(
        np.asarray([0.0, 20.0, 40.0, 60.0, 80.0, 100.0]),
        np.asarray([1.0, 2.0, np.nan, 4.0, 5.0, 6.0]),
        bins=(0.0, 50.0, 100.0),
        metric_name="external_angle_phase_rmse",
        units="deg",
        common=common,
    )

    assert len(rows) == 2
    assert rows[0].metadata["phase_bin_is_descriptive_not_an_independent_replicate"] is True
    assert rows[1].observed_sample_count == 3


def test_batch_rejects_duplicate_trial_records() -> None:
    row = _records("E1_1", 1.0)[0]
    with pytest.raises(ValueError, match="duplicate"):
        aggregate_trial_metrics((row, row), evidence_bindings=BINDINGS)


def test_batch_export_is_numerical_and_auditable(tmp_path) -> None:
    report = aggregate_trial_metrics(_records("E1_1", 1.0), evidence_bindings=BINDINGS)
    paths = export_batch_report(report, tmp_path)

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["report_sha256"] == report.report_sha256
    assert paths["csv"].is_file()
    assert "publication" not in paths["csv"].name


def test_batch_hash_binds_source_counts_and_metadata() -> None:
    original = _records("E1_1", 1.0)[0]
    changed = replace(
        original,
        source_video_sha256="e" * 64,
        observed_sample_count=2,
        possible_sample_count=10,
        metadata={**original.metadata, "campaign_revision": 2},
    )
    first = aggregate_trial_metrics((original,), evidence_bindings=BINDINGS)
    second = aggregate_trial_metrics((changed,), evidence_bindings=BINDINGS)
    assert first.report_sha256 != second.report_sha256


def test_batch_hashed_metadata_is_deeply_immutable() -> None:
    original = _records("E1_1", 1.0)[0]
    metadata = {
        **original.metadata,
        "synchronization_candidate": {
            **original.metadata["synchronization_candidate"],
            "revision": 1,
        },
    }
    row = replace(original, metadata=metadata)
    report = aggregate_trial_metrics((row,), evidence_bindings=BINDINGS)
    digest = report.report_sha256
    metadata["synchronization_candidate"]["revision"] = 2

    assert row.metadata["synchronization_candidate"]["revision"] == 1
    assert report.report_sha256 == digest
    with pytest.raises(TypeError):
        row.metadata["synchronization_candidate"]["revision"] = 3


def test_finite_metric_requires_observed_source_samples() -> None:
    with pytest.raises(ValueError, match="at least one observed"):
        TrialMetricRecord(
            series_id="E1",
            trial_id="E1_1",
            direction="E-to-F",
            metric_name="invalid",
            units="px",
            role=MetricRole.HELD_OUT_VIDEO_REFERENCE,
            source_video_sha256=SOURCE_HASH,
            configuration_sha256=CONFIG_HASH,
            value=1.0,
            estimand_id="phase-angle",
            observed_sample_count=0,
            possible_sample_count=10,
        )


def test_sync_adapter_retains_every_candidate_and_nan_gap_as_separate_k6_strata() -> None:
    ensemble = _two_candidate_ensemble()
    times = np.asarray([0.0, 1.0, 2.0, 3.0])
    imu = np.asarray([0.0, 1.0, 2.0, 3.0])
    video = np.asarray([0.0, 1.0, np.nan, 3.0])
    called: list[str] = []

    def evaluate(candidate):
        called.append(candidate.candidate_id)
        return CandidateAgreementOutcome.observed(
            compare_angle_series(
                times,
                imu,
                times,
                video,
                synchronization=candidate.model,
                max_interpolation_gap_s=1.1,
            )
        )

    records = records_from_synchronization_ensemble(
        ensemble,
        evaluate,
        specification=CrossModalRecordSpecification(
            CrossModalAgreementKind.ANGLE,
            "external_angle",
            "deg",
        ),
        series_id="E1",
        trial_id="E1_1",
        direction="E-to-F",
        source_video_sha256=SOURCE_HASH,
        configuration_sha256=CONFIG_HASH,
        backend_id="advanced_klt",
        preprocessing_id="off_original",
        geometry_source="measured_2d",
        scale_model="pooled_holder_scale",
        representation=ObservationRepresentation.REVIEWED,
        estimand_id="imu-video-external-angle",
        possible_sample_count_when_missing=times.size,
    )

    assert called == list(ensemble.expected_candidate_ids)
    assert len(records) == 10
    assert {row.synchronization_id for row in records} == set(
        ensemble.expected_candidate_ids
    )
    assert all(row.observed_sample_count == 3 for row in records)
    assert all(row.possible_sample_count == 4 for row in records)
    assert all(row.metadata["missing_samples_filled"] is False for row in records)
    assert all(
        row.metadata["synchronization_ensemble_sha256"] == ensemble.ensemble_sha256
        for row in records
    )
    report = aggregate_trial_metrics(
        records,
        evidence_bindings=_ensemble_bindings(ensemble),
    )
    assert report.scientific_scope["method_selected_by_imu_agreement"] is False
    assert report.scientific_scope["expected_synchronization_candidate_ids"] == tuple(
        ensemble.expected_candidate_ids
    )
    assert {item.strata["synchronization_id"] for item in report.aggregations} == set(
        ensemble.expected_candidate_ids
    )


def test_batch_rejects_partial_synchronization_candidate_coverage() -> None:
    ensemble = _two_candidate_ensemble()
    times = np.asarray([0.0, 1.0, 2.0])

    def evaluate(candidate):
        return CandidateAgreementOutcome.observed(
            compare_angle_series(
                times,
                times,
                times,
                times,
                synchronization=candidate.model,
            )
        )

    records = records_from_synchronization_ensemble(
        ensemble,
        evaluate,
        specification=CrossModalRecordSpecification(
            CrossModalAgreementKind.ANGLE,
            "external_angle",
            "deg",
        ),
        series_id="E1",
        trial_id="E1_1",
        direction="E-to-F",
        source_video_sha256=SOURCE_HASH,
        configuration_sha256=CONFIG_HASH,
        backend_id="advanced_klt",
        preprocessing_id="off_original",
        geometry_source="measured_2d",
        scale_model="pooled_holder_scale",
        representation=ObservationRepresentation.REVIEWED,
        estimand_id="imu-video-external-angle",
        possible_sample_count_when_missing=times.size,
    )
    partial = tuple(
        row
        for row in records
        if row.synchronization_id == ensemble.expected_candidate_ids[0]
    )
    with pytest.raises(ValueError, match="partial synchronization candidate coverage"):
        aggregate_trial_metrics(partial, evidence_bindings=_ensemble_bindings(ensemble))


def test_unmatched_movement_becomes_explicit_missing_k6_records() -> None:
    ensemble = enumerate_synchronization_candidates(
        neutral_marker_alternatives=(NeutralMarkerAlternative("neutral", 0.0, 0.0),),
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
        imu_movements=(MovementEvent("imu-e3", 1.0, "flexion"),),
        video_movements=(),
    )
    evaluator_called = False

    def should_not_run(candidate):
        nonlocal evaluator_called
        evaluator_called = True
        raise AssertionError(candidate.candidate_id)

    records = records_from_synchronization_ensemble(
        ensemble,
        should_not_run,
        specification=CrossModalRecordSpecification(
            CrossModalAgreementKind.ANGLE,
            "external_angle",
            "deg",
        ),
        series_id="E3",
        trial_id="E3_1",
        direction="E-to-F",
        source_video_sha256=SOURCE_HASH,
        configuration_sha256=CONFIG_HASH,
        backend_id="advanced_klt",
        preprocessing_id="off_original",
        geometry_source="measured_2d",
        scale_model="pooled_holder_scale",
        representation=ObservationRepresentation.REVIEWED,
        estimand_id="imu-video-external-angle",
        possible_sample_count_when_missing=120,
        imu_movement_event_id="imu-e3",
    )

    assert evaluator_called is False
    assert len(records) == 5
    assert all(row.value is None for row in records)
    assert all(row.representation is ObservationRepresentation.MISSING for row in records)
    assert all(row.observed_sample_count == 0 for row in records)
    assert all(row.possible_sample_count == 120 for row in records)
    assert all(row.missing_reason == "unmatched_imu_movement:imu-e3" for row in records)
    report = aggregate_trial_metrics(
        records,
        evidence_bindings=_ensemble_bindings(ensemble),
    )
    assert all(item.n_trials_total == 1 for item in report.aggregations)
    assert all(item.n_trials_observed == 0 for item in report.aggregations)
