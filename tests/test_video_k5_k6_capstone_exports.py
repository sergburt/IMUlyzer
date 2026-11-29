from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from cervical_imu_lab.video.comparison import compare_angle_series
from cervical_imu_lab.video.synchronization_validation import (
    CapstoneSynchronizationAggregate,
    NeutralMarkerAlternative,
    SynchronizationCapstoneBindings,
    SynchronizationTrialEvidence,
    build_capstone_synchronization_aggregate,
    enumerate_synchronization_candidates,
    export_capstone_synchronization_aggregate,
    synchronization_candidate_id,
)
from cervical_imu_lab.video.validation_batch import (
    BatchEvidenceBindings,
    BatchValidationReport,
    CandidateAgreementOutcome,
    CrossModalAgreementKind,
    CrossModalRecordSpecification,
    ObservationRepresentation,
    aggregate_trial_metrics,
    build_capstone_batch_aggregate,
    export_capstone_batch_aggregate,
    records_from_trial_synchronization_evidence,
)

PROTOCOL_SHA = "1" * 64
PARTITION_SHA = "2" * 64
MATRIX_SHA = "3" * 64
CAMPAIGN_SHA = "4" * 64
SCHEDULE_SHA = "5" * 64
CRITERIA_SHA = "6" * 64
CONFIGURATIONS = ("a" * 64, "b" * 64)
TRIALS = ("E1_1", "E2_1")
EXPECTED_CANDIDATES = (
    synchronization_candidate_id("neutral_marker", "reviewed-neutral"),
    "candidate-unavailable",
)


def _canonical_hash(payload) -> str:
    return sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _trial_evidence(*, series_id: str, trial_id: str, source_digit: str):
    ensemble = enumerate_synchronization_candidates(
        neutral_marker_alternatives=(
            NeutralMarkerAlternative("reviewed-neutral", 0.0, 0.1),
        ),
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )
    assert ensemble.expected_candidate_ids == (EXPECTED_CANDIDATES[0],)
    return SynchronizationTrialEvidence(
        series_id=series_id,
        trial_id=trial_id,
        source_video_sha256=source_digit * 64,
        presentation_pts=(0, 1, 2, 3),
        presentation_timestamps_s=(0.0, 0.1, 0.2, 0.3),
        imu_timestamps_s=(0.0, 0.1, 0.2, 0.3),
        time_base_s=0.1,
        analysis_start_pts=0,
        analysis_stop_pts=3,
        ensemble=ensemble,
        expected_candidate_ids=EXPECTED_CANDIDATES,
        missing_candidate_reasons={
            "candidate-unavailable": "insufficient_anchor_evidence"
        },
        synchronization_settings={
            "processing_mode": "offline",
            "nominal_frame_rate_used": False,
        },
    )


def _synchronization_aggregate() -> CapstoneSynchronizationAggregate:
    bindings = SynchronizationCapstoneBindings(
        protocol_sha256=PROTOCOL_SHA,
        partition_manifest_sha256=PARTITION_SHA,
        configuration_matrix_sha256=MATRIX_SHA,
        annotation_campaign_payload_sha256=CAMPAIGN_SHA,
        annotation_schedule_sha256=SCHEDULE_SHA,
        criteria_document_sha256=CRITERIA_SHA,
    )
    return build_capstone_synchronization_aggregate(
        (
            _trial_evidence(series_id="E1", trial_id="E1_1", source_digit="7"),
            _trial_evidence(series_id="E2", trial_id="E2_1", source_digit="8"),
        ),
        bindings,
        expected_trial_ids=TRIALS,
        expected_candidate_ids=EXPECTED_CANDIDATES,
    )


def _batch_report(
    synchronization: CapstoneSynchronizationAggregate,
) -> BatchValidationReport:
    times = np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    agreement = compare_angle_series(
        times,
        np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
        times,
        np.asarray([0.0, 1.2, 1.8, 3.1], dtype=np.float64),
    )

    def evaluate(_candidate):
        return CandidateAgreementOutcome.observed(agreement)

    specification = CrossModalRecordSpecification(
        kind=CrossModalAgreementKind.ANGLE,
        metric_prefix="external_angle",
        units="deg",
    )
    records = []
    for trial_id in TRIALS:
        for configuration_sha256 in CONFIGURATIONS:
            generated = records_from_trial_synchronization_evidence(
                    synchronization,
                    evaluate,
                    trial_id=trial_id,
                    specification=specification,
                    direction="E-to-F",
                    configuration_sha256=configuration_sha256,
                    backend_id="advanced_klt",
                    preprocessing_id="off_original",
                    geometry_source="measured_2d",
                    scale_model="reviewed_holder_scale",
                    representation=ObservationRepresentation.REVIEWED,
                    estimand_id="imu-video-external-angle",
                    possible_sample_count_when_missing=times.size,
                )
            cell_id = (
                f"external::{trial_id}::{configuration_sha256}::"
                "imu-video-external-angle"
            )
            source_binding = {
                "native_k6_request_cell_id": cell_id,
                "native_k6_request_cell_sha256": _canonical_hash(
                    {"cell_id": cell_id, "kind": "external_k6_test_cell"}
                ),
                "imu_result_artifact_sha256": _canonical_hash(
                    {"kind": "imu_result", "trial_id": trial_id}
                ),
                "video_tracking_artifact_sha256": _canonical_hash(
                    {
                        "kind": "video_tracking",
                        "trial_id": trial_id,
                        "configuration_sha256": configuration_sha256,
                    }
                ),
                "geometry_artifact_sha256": _canonical_hash(
                    {
                        "kind": "geometry",
                        "trial_id": trial_id,
                        "configuration_sha256": configuration_sha256,
                    }
                ),
                "extraction_spec_sha256": _canonical_hash(
                    {
                        "kind": "external_angle_extraction",
                        "estimand_id": "imu-video-external-angle",
                    }
                ),
                "evidence_origin": "investigator_supplied_external_evidence",
            }
            records.extend(
                replace(row, metadata={**row.metadata, **source_binding})
                for row in generated
            )
    bindings = BatchEvidenceBindings(
        protocol_sha256=PROTOCOL_SHA,
        partition_manifest_sha256=PARTITION_SHA,
        configuration_matrix_sha256=MATRIX_SHA,
        annotation_campaign_payload_sha256=CAMPAIGN_SHA,
        estimand_ids=("imu-video-external-angle",),
        campaign_ready_for_analysis=True,
        synchronization_report_sha256=synchronization.report_sha256,
        synchronization_trial_manifest=synchronization.synchronization_trial_manifest(),
        annotation_schedule_sha256=SCHEDULE_SHA,
        criteria_document_sha256=CRITERIA_SHA,
    )
    return aggregate_trial_metrics(records, evidence_bindings=bindings)


def test_k5_exports_one_source_and_timing_bound_native_ensemble_per_trial(tmp_path) -> None:
    synchronization = _synchronization_aggregate()
    payload = synchronization.to_dict()

    assert payload["schema"].endswith("aggregate.v2")
    assert payload["expected_trial_ids"] == list(TRIALS)
    assert payload["observed_trial_ids"] == list(TRIALS)
    assert set(payload["trial_ensemble_manifest"]) == set(TRIALS)
    assert len(set(payload["trial_ensemble_manifest"].values())) == len(TRIALS)
    assert all(row["presentation_pts"] == [0, 1, 2, 3] for row in payload["native_ensembles"])
    assert all(
        row["native_ensemble"]["provenance"]["trial_id"] == row["trial_id"]
        for row in payload["native_ensembles"]
    )
    assert payload["scientific_scope"]["method_selected_by_imu_agreement"] is False
    path = export_capstone_synchronization_aggregate(
        synchronization, tmp_path / "k5_synchronization.json"
    )
    assert json.loads(path.read_text(encoding="utf-8"))["report_sha256"] == (
        synchronization.report_sha256
    )


def test_k5_rejects_missing_trial_and_candidate_manifest_drift() -> None:
    bindings = SynchronizationCapstoneBindings(
        protocol_sha256=PROTOCOL_SHA,
        partition_manifest_sha256=PARTITION_SHA,
        configuration_matrix_sha256=MATRIX_SHA,
        annotation_campaign_payload_sha256=CAMPAIGN_SHA,
        annotation_schedule_sha256=SCHEDULE_SHA,
        criteria_document_sha256=CRITERIA_SHA,
    )
    row = _trial_evidence(series_id="E1", trial_id="E1_1", source_digit="7")
    with pytest.raises(ValueError, match="cover every predeclared trial"):
        build_capstone_synchronization_aggregate(
            (row,),
            bindings,
            expected_trial_ids=TRIALS,
            expected_candidate_ids=EXPECTED_CANDIDATES,
        )
    with pytest.raises(ValueError, match="candidate manifest differs"):
        build_capstone_synchronization_aggregate(
            (row,),
            bindings,
            expected_trial_ids=("E1_1",),
            expected_candidate_ids=(EXPECTED_CANDIDATES[0],),
        )


def test_k6_is_trial_scoped_and_preserves_unavailable_candidates(tmp_path) -> None:
    synchronization = _synchronization_aggregate()
    report = _batch_report(synchronization)
    aggregate = build_capstone_batch_aggregate(
        report,
        expected_trial_ids=TRIALS,
        expected_configuration_sha256=CONFIGURATIONS,
    )
    payload = aggregate.to_dict()

    assert payload["evidence_bindings"]["synchronization_report_sha256"] == (
        synchronization.report_sha256
    )
    assert set(payload["evidence_bindings"]["synchronization_trial_manifest"]) == set(
        TRIALS
    )
    for row in payload["records"]:
        manifest = synchronization.trial(row["trial_id"])
        metadata = row["metadata"]
        assert metadata["synchronization_trial_id"] == row["trial_id"]
        assert metadata["synchronization_series_id"] == row["series_id"]
        assert metadata["synchronization_source_video_sha256"] == row[
            "source_video_sha256"
        ]
        assert metadata["synchronization_ensemble_sha256"] == (
            manifest.native_ensemble_sha256
        )
    unavailable = [
        row for row in payload["records"] if row["synchronization_id"] == "candidate-unavailable"
    ]
    assert unavailable
    assert all(row["value"] is None for row in unavailable)
    assert all(row["representation"] == "missing" for row in unavailable)
    assert all(
        row["missing_reason"]
        == "k5_candidate_unavailable:insufficient_anchor_evidence"
        for row in unavailable
    )
    path = export_capstone_batch_aggregate(aggregate, tmp_path / "k6_batch.json")
    assert json.loads(path.read_text(encoding="utf-8"))["complete"] is True


def test_k6_rejects_cross_trial_ensemble_swap_and_partial_trial_manifest() -> None:
    synchronization = _synchronization_aggregate()
    report = _batch_report(synchronization)
    source_row = next(row for row in report.records if row.trial_id == "E1_1")
    foreign = synchronization.trial("E2_1")
    swapped = replace(
        source_row,
        metadata={
            **source_row.metadata,
            "synchronization_ensemble_sha256": foreign.native_ensemble_sha256,
        },
    )
    with pytest.raises(ValueError, match="same-trial synchronization_ensemble_sha256"):
        aggregate_trial_metrics(
            (swapped, *(row for row in report.records if row is not source_row)),
            evidence_bindings=report.evidence_bindings,
        )

    partial_bindings = replace(
        report.evidence_bindings,
        synchronization_trial_manifest={
            "E1_1": synchronization.trial("E1_1").manifest_payload()
        },
    )
    with pytest.raises(ValueError, match="no same-trial K5 evidence"):
        aggregate_trial_metrics(report.records, evidence_bindings=partial_bindings)


def test_k5_hash_changes_when_trial_source_changes() -> None:
    synchronization = _synchronization_aggregate()
    original = synchronization.trial("E1_1")
    changed = _trial_evidence(
        series_id="E1",
        trial_id="E1_1",
        source_digit="9",
    )
    rebound = build_capstone_synchronization_aggregate(
        (changed, synchronization.trial("E2_1")),
        synchronization.bindings,
        expected_trial_ids=TRIALS,
        expected_candidate_ids=EXPECTED_CANDIDATES,
    )
    assert rebound.report_sha256 != synchronization.report_sha256
    assert rebound.trial("E1_1").timing_input_sha256 != original.timing_input_sha256
