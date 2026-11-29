from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from cervical_imu_lab.video.models import HolderGeometryProfile
from cervical_imu_lab.video.validation_evidence import (
    AnnotationReview,
    CorrectionPhase,
    EvaluationObservation,
    EvidenceLeakageError,
    EvidenceUse,
    FrameEvidenceAssignment,
    FrameKey,
    GoNoGoCriteria,
    ManualCorrectionActivity,
    MethodSelectionPlan,
    MovFrameCandidate,
    OutputEvidenceClass,
    ReferenceVisibility,
    ResourceUsage,
    ValidationStratum,
    build_mov_annotation_schedule,
    compute_validation_metrics,
    enforce_held_out_isolation,
    evaluate_go_no_go,
    reviewer_uncertainty_summary,
    validate_schedule_partition,
)


def _key(series: str, frame: int, *, trial: str | None = None) -> FrameKey:
    digit = {"E1": "1", "E2": "2", "E3": "3"}[series]
    return FrameKey(series, trial or f"{series}_trial_1", digit * 64, frame)


def _schedule_candidates() -> list[MovFrameCandidate]:
    required = {
        ValidationStratum.CLEAN_VISIBLE: 6,
        ValidationStratum.MOTION_BLUR: 5,
        ValidationStratum.HOLDER_OVERLAP: 4,
        ValidationStratum.PARTIAL_OCCLUSION: 4,
        ValidationStratum.MOVEMENT_EXTREME: 5,
    }
    output: list[MovFrameCandidate] = []
    for series_number, series in enumerate(("E1", "E2", "E3"), start=1):
        frame = 1000 * series_number
        for stratum, minimum in required.items():
            for _offset in range(minimum + 3):
                output.append(
                    MovFrameCandidate(
                        frame_key=_key(series, frame),
                        source_video_name=f"{series}.MOV",
                        pts=frame * 1001,
                        presentation_time_s=frame / 30.0,
                        stratum=stratum,
                    )
                )
                frame += 1
    return output


def test_mov_schedule_is_deterministic_stratified_and_held_out() -> None:
    candidates = _schedule_candidates()
    forward = build_mov_annotation_schedule(candidates)
    reverse = build_mov_annotation_schedule(reversed(candidates))

    assert forward.schedule_sha256 == reverse.schedule_sha256
    assert forward.entries == reverse.entries
    assert len(forward.entries) == 3 * 24
    for series in ("E1", "E2", "E3"):
        rows = [row for row in forward.entries if row.frame_key.series_id == series]
        assert len(rows) == 24
        assert Counter(row.stratum for row in rows) == Counter(
            {
                ValidationStratum.CLEAN_VISIBLE: 6,
                ValidationStratum.MOTION_BLUR: 5,
                ValidationStratum.HOLDER_OVERLAP: 4,
                ValidationStratum.PARTIAL_OCCLUSION: 4,
                ValidationStratum.MOVEMENT_EXTREME: 5,
            }
        )
        assert all(row.source_video_name == f"{series}.MOV" for row in rows)
        assert all(row.evidence_use is EvidenceUse.HELD_OUT_VALIDATION for row in rows)

    assignments = [
        FrameEvidenceAssignment(row.frame_key, EvidenceUse.HELD_OUT_VALIDATION) for row in forward.entries
    ]
    audit = validate_schedule_partition(forward, assignments)
    assert audit["held_out_isolated"] is True
    assert audit["counts_by_use"] == {"held_out_validation": 72}


def test_mov_schedule_rejects_non_mov_or_missing_condition_coverage() -> None:
    candidate = _schedule_candidates()[0]
    with pytest.raises(ValueError, match="original .MOV"):
        MovFrameCandidate(
            frame_key=candidate.frame_key,
            source_video_name="E1.mp4",
            pts=candidate.pts,
            presentation_time_s=candidate.presentation_time_s,
            stratum=candidate.stratum,
        )

    incomplete = [
        row
        for row in _schedule_candidates()
        if not (row.frame_key.series_id == "E2" and row.stratum is ValidationStratum.PARTIAL_OCCLUSION)
    ]
    with pytest.raises(ValueError, match="E2.*partial_occlusion"):
        build_mov_annotation_schedule(incomplete)


def _review(
    reviewer: str,
    session: str,
    repeat: int,
    x: float,
) -> AnnotationReview:
    return AnnotationReview(
        frame_key=_key("E1", 42),
        pts=42042,
        presentation_time_s=1.4,
        sensor_id="S1",
        reviewer_id=reviewer,
        review_session_id=session,
        repeat_index=repeat,
        visibility=ReferenceVisibility.VISIBLE,
        lower_xy=(x, 0.0),
        upper_xy=(x, 10.0),
    )


def test_reviewer_schema_quantifies_inter_and_repeated_rater_uncertainty() -> None:
    profile = HolderGeometryProfile(
        name="review-test",
        edge_height_mm=10.0,
        center_offset_normal_mm=2.0,
        sensor_ids=("S1",),
    )
    reviews = (
        _review("reviewer-a", "session-a1", 0, 0.0),
        _review("reviewer-b", "session-b1", 0, 2.0),
        _review("reviewer-a", "session-a2", 1, 1.0),
    )
    summary = reviewer_uncertainty_summary(iter(reviews), holder_profile=profile)

    assert summary["inter_reviewer"]["evaluated_pairs"] == 2
    assert summary["repeated_rater"]["evaluated_pairs"] == 1
    assert summary["inter_reviewer"]["point_disagreement_px"]["median"] == pytest.approx(1.5)
    assert summary["repeated_rater"]["sensing_center_disagreement_px"]["median"] == pytest.approx(1.0)
    assert summary["scientific_scope"]["manual_reviews_are_independent_metrological_ground_truth"] is False

    with pytest.raises(ValueError, match="cannot contain invented endpoints"):
        AnnotationReview(
            frame_key=_key("E1", 44),
            pts=44044,
            presentation_time_s=1.5,
            sensor_id="S1",
            reviewer_id="reviewer-a",
            review_session_id="session-x",
            repeat_index=0,
            visibility=ReferenceVisibility.FULLY_OCCLUDED,
            lower_xy=(0.0, 0.0),
            upper_xy=(0.0, 10.0),
        )


def test_held_out_partition_rejects_initialization_correction_or_tuning_leakage() -> None:
    held_out = FrameEvidenceAssignment(_key("E1", 42), EvidenceUse.HELD_OUT_VALIDATION)
    clean = enforce_held_out_isolation(
        (
            held_out,
            FrameEvidenceAssignment(_key("E1", 43), EvidenceUse.INITIALIZATION),
            FrameEvidenceAssignment(_key("E1", 44), EvidenceUse.REVIEWED_CORRECTION),
            FrameEvidenceAssignment(_key("E1", 45), EvidenceUse.TUNING),
        )
    )
    assert clean["held_out_isolated"] is True
    assert len(clean["partition_sha256"]) == 64

    with pytest.raises(EvidenceLeakageError, match="held-out frame"):
        enforce_held_out_isolation(
            (
                held_out,
                FrameEvidenceAssignment(_key("E1", 42), EvidenceUse.TUNING),
            )
        )


def _visible_observation(
    frame: int,
    error_x: float,
    output_class: OutputEvidenceClass,
    *,
    prediction_valid: bool = True,
    predicted_identity: str | None = "S1",
    missing_run: int = 0,
) -> EvaluationObservation:
    prediction = {
        "predicted_lower_xy": (error_x, 0.0),
        "predicted_upper_xy": (error_x, 10.0),
        "predicted_center_xy": (error_x + 1.0, 5.0),
    }
    if not prediction_valid:
        prediction = {
            "predicted_lower_xy": None,
            "predicted_upper_xy": None,
            "predicted_center_xy": None,
        }
    return EvaluationObservation(
        frame_key=_key("E1", frame),
        pts=frame * 1001,
        presentation_time_s=float(frame),
        sensor_id="S1",
        reference_visibility=ReferenceVisibility.VISIBLE,
        prediction_valid=prediction_valid,
        output_class=output_class,
        reference_lower_xy=(0.0, 0.0),
        reference_upper_xy=(0.0, 10.0),
        reference_center_xy=(1.0, 5.0),
        predicted_identity=predicted_identity,
        missing_run_length_before=missing_run,
        **prediction,
    )


def test_metrics_report_disagreement_failures_resources_and_evidence_coverage() -> None:
    observations = (
        _visible_observation(0, 1.0, OutputEvidenceClass.MEASURED),
        _visible_observation(
            1,
            0.0,
            OutputEvidenceClass.MISSING,
            prediction_valid=False,
            predicted_identity=None,
        ),
        _visible_observation(
            2,
            3.0,
            OutputEvidenceClass.ASSISTED,
            predicted_identity="S2",
            missing_run=1,
        ),
        EvaluationObservation(
            frame_key=_key("E1", 3),
            pts=3003,
            presentation_time_s=3.0,
            sensor_id="S1",
            reference_visibility=ReferenceVisibility.FULLY_OCCLUDED,
            prediction_valid=True,
            output_class=OutputEvidenceClass.MODEL_ONLY,
            predicted_lower_xy=(5.0, 0.0),
            predicted_upper_xy=(5.0, 10.0),
            predicted_center_xy=(6.0, 5.0),
        ),
        _visible_observation(4, 0.0, OutputEvidenceClass.MEASURED),
    )
    report = compute_validation_metrics(
        observations,
        resources=(
            ResourceUsage(
                method_id="advanced-klt",
                series_id="E1",
                trial_id="E1_trial_1",
                processed_frames=50,
                runtime_s=10.0,
                peak_rss_mb=256.0,
                peak_vram_mb=64.0,
            ),
        ),
        reviewer_uncertainty={"inter_reviewer": {"evaluated_pairs": 3}},
    )

    assert report.summary["point_disagreement_px"]["median"] == pytest.approx(1.0)
    assert report.summary["point_disagreement_px"]["p95"] == pytest.approx(3.0)
    assert report.summary["edge_rms_endpoint_disagreement_px"]["median"] == pytest.approx(1.0)
    assert report.summary["missing_data_fraction"] == pytest.approx(0.25)
    assert report.summary["reacquisition_events"] == 1
    assert report.summary["reacquisition_sensing_center_disagreement_px"]["p95"] == pytest.approx(3.0)
    assert report.summary["identity_swap_fraction"] == pytest.approx(1.0 / 3.0)
    assert report.summary["false_continuity_fraction"] == pytest.approx(1.0)
    assert report.summary["center_residual_drift_px"]["median"] == pytest.approx(1.0)
    assert report.summary["coverage"]["measured"]["fraction"] == pytest.approx(0.4)
    assert report.summary["coverage"]["assisted"]["fraction"] == pytest.approx(0.2)
    assert report.summary["coverage"]["model_only"]["fraction"] == pytest.approx(0.2)
    assert report.summary["coverage"]["missing"]["fraction"] == pytest.approx(0.2)
    assert report.summary["runtime_s"]["median"] == pytest.approx(10.0)
    assert report.summary["processing_rate_frames_per_s"]["median"] == pytest.approx(5.0)
    assert report.summary["reviewer_disagreement"]["inter_reviewer"]["evaluated_pairs"] == 3
    assert report.scientific_scope["accuracy_claim_permitted"] is False


def _criteria(*, locked: datetime, point_p95: float = 3.0) -> GoNoGoCriteria:
    return GoNoGoCriteria(
        protocol_id="pre-registered-stage-e-v1",
        locked_at_utc=locked,
        max_point_median_px=1.0,
        max_point_p95_px=point_p95,
        max_center_median_px=1.0,
        max_missing_data_fraction=0.25,
        max_reacquisition_p95_px=3.0,
        max_identity_swap_fraction=1.0 / 3.0,
        max_false_continuity_fraction=1.0,
        min_measured_coverage_fraction=0.4,
        max_runtime_median_s=10.0,
    )


def _small_metrics():
    observations = (
        _visible_observation(0, 1.0, OutputEvidenceClass.MEASURED),
        _visible_observation(
            1,
            0.0,
            OutputEvidenceClass.MISSING,
            prediction_valid=False,
            predicted_identity=None,
        ),
        _visible_observation(
            2,
            3.0,
            OutputEvidenceClass.ASSISTED,
            predicted_identity="S2",
            missing_run=1,
        ),
        EvaluationObservation(
            frame_key=_key("E1", 3),
            pts=3003,
            presentation_time_s=3.0,
            sensor_id="S1",
            reference_visibility=ReferenceVisibility.FULLY_OCCLUDED,
            prediction_valid=True,
            output_class=OutputEvidenceClass.MODEL_ONLY,
            predicted_lower_xy=(5.0, 0.0),
            predicted_upper_xy=(5.0, 10.0),
            predicted_center_xy=(6.0, 5.0),
        ),
        _visible_observation(4, 0.0, OutputEvidenceClass.MEASURED),
    )
    return compute_validation_metrics(
        observations,
        resources=(ResourceUsage("advanced-klt", "E1", "E1_trial_1", 50, 10.0, 256.0),),
    )


def test_go_no_go_is_pre_registered_and_imu_cannot_select_video_method() -> None:
    locked = datetime(2026, 8, 20, tzinfo=UTC)
    criteria = _criteria(locked=locked)
    selection = MethodSelectionPlan(
        plan_id="stage-e-comparison",
        candidate_method_ids=("advanced-klt", "tapnext"),
        criteria_sha256=criteria.criteria_sha256,
        criteria_locked_at_utc=locked,
        tuning_started_at_utc=locked + timedelta(days=1),
    )
    passed = evaluate_go_no_go(_small_metrics(), criteria, selection)
    assert passed.passed is True
    assert all(check["passed"] for check in passed.checks.values())
    assert passed.scientific_scope["imu_agreement_used_for_selection"] is False

    strict = _criteria(locked=locked, point_p95=2.0)
    strict_selection = MethodSelectionPlan(
        plan_id="stage-e-strict-comparison",
        candidate_method_ids=("advanced-klt", "tapnext"),
        criteria_sha256=strict.criteria_sha256,
        criteria_locked_at_utc=locked,
        tuning_started_at_utc=locked + timedelta(days=1),
    )
    failed = evaluate_go_no_go(_small_metrics(), strict, strict_selection)
    assert failed.passed is False
    assert failed.checks["point_p95_px"]["passed"] is False

    with pytest.raises(ValueError, match="IMU agreement cannot select"):
        MethodSelectionPlan(
            plan_id="invalid-imu-selection",
            candidate_method_ids=("advanced-klt", "tapnext"),
            criteria_sha256=criteria.criteria_sha256,
            criteria_locked_at_utc=locked,
            tuning_started_at_utc=locked + timedelta(days=1),
            uses_imu_agreement=True,
        )
    with pytest.raises(ValueError, match="locked before tuning"):
        MethodSelectionPlan(
            plan_id="late-registration",
            candidate_method_ids=("advanced-klt", "tapnext"),
            criteria_sha256=criteria.criteria_sha256,
            criteria_locked_at_utc=locked,
            tuning_started_at_utc=locked,
        )


def _extended_visible(
    frame: int,
    *,
    valid: bool,
    phase: CorrectionPhase,
    center_x: float = 1.0,
    upper_x: float = 0.0,
    confidence: float,
    missing_run: int = 0,
    missing_duration_s: float | None = None,
) -> EvaluationObservation:
    prediction = {}
    if valid:
        prediction = {
            "predicted_lower_xy": (center_x - 1.0, 0.0),
            "predicted_upper_xy": (upper_x, 10.0),
            "predicted_center_xy": (center_x, 5.0),
        }
    return EvaluationObservation(
        frame_key=_key("E1", frame),
        pts=frame * 1001,
        presentation_time_s=float(frame),
        sensor_id="S1",
        reference_visibility=ReferenceVisibility.VISIBLE,
        prediction_valid=valid,
        output_class=(OutputEvidenceClass.MEASURED if valid else OutputEvidenceClass.MISSING),
        reference_lower_xy=(0.0, 0.0),
        reference_upper_xy=(0.0, 10.0),
        reference_center_xy=(1.0, 5.0),
        missing_run_length_before=missing_run,
        missing_run_duration_before_s=missing_duration_s,
        prediction_confidence=confidence,
        correction_phase=phase,
        **prediction,
    )


def _extended_occluded(
    frame: int,
    *,
    valid: bool,
    confidence: float,
) -> EvaluationObservation:
    prediction = {}
    if valid:
        prediction = {
            "predicted_lower_xy": (3.0, 0.0),
            "predicted_upper_xy": (3.0, 10.0),
            "predicted_center_xy": (4.0, 5.0),
        }
    return EvaluationObservation(
        frame_key=_key("E1", frame),
        pts=frame * 1001,
        presentation_time_s=float(frame),
        sensor_id="S1",
        reference_visibility=ReferenceVisibility.FULLY_OCCLUDED,
        prediction_valid=valid,
        output_class=(OutputEvidenceClass.MODEL_ONLY if valid else OutputEvidenceClass.MISSING),
        prediction_confidence=confidence,
        correction_phase=CorrectionPhase.BEFORE_CORRECTION,
        **prediction,
    )


def test_extended_metrics_cover_visibility_runs_correction_confidence_and_resources() -> None:
    observations = (
        _extended_visible(
            0,
            valid=True,
            phase=CorrectionPhase.BEFORE_CORRECTION,
            center_x=4.0,
            upper_x=4.0,
            confidence=0.8,
        ),
        _extended_visible(
            0,
            valid=True,
            phase=CorrectionPhase.AFTER_CORRECTION,
            center_x=2.0,
            upper_x=1.0,
            confidence=0.9,
        ),
        _extended_visible(
            1,
            valid=False,
            phase=CorrectionPhase.BEFORE_CORRECTION,
            confidence=0.1,
        ),
        _extended_visible(
            2,
            valid=False,
            phase=CorrectionPhase.BEFORE_CORRECTION,
            confidence=0.2,
        ),
        _extended_visible(
            3,
            valid=True,
            phase=CorrectionPhase.BEFORE_CORRECTION,
            center_x=2.0,
            upper_x=1.0,
            confidence=0.8,
            missing_run=2,
            missing_duration_s=2.0,
        ),
        _extended_occluded(4, valid=True, confidence=0.8),
        _extended_occluded(5, valid=True, confidence=0.7),
        _extended_occluded(6, valid=False, confidence=0.1),
        EvaluationObservation(
            frame_key=_key("E1", 7),
            pts=7007,
            presentation_time_s=7.0,
            sensor_id="S1",
            reference_visibility=ReferenceVisibility.PARTIALLY_OCCLUDED,
            prediction_valid=False,
            output_class=OutputEvidenceClass.MISSING,
            prediction_confidence=0.5,
            correction_phase=CorrectionPhase.BEFORE_CORRECTION,
        ),
    )
    report = compute_validation_metrics(
        observations,
        resources=(
            ResourceUsage(
                "advanced-klt",
                "E1",
                "E1_trial_1",
                100,
                10.0,
                200.0,
                correction_phase=CorrectionPhase.BEFORE_CORRECTION,
            ),
            ResourceUsage(
                "advanced-klt",
                "E1",
                "E1_trial_1",
                100,
                12.0,
                220.0,
                correction_phase=CorrectionPhase.AFTER_CORRECTION,
            ),
        ),
        manual_corrections=(ManualCorrectionActivity("advanced-klt", "E1", "E1_trial_1", 3, 60.0),),
        confidence_success_threshold_px=1.5,
        confidence_bin_count=5,
    )

    assert report.summary["holder_angle_disagreement_deg"]["rmse"] is not None
    assert report.summary["visibility_sensitivity"] == pytest.approx(3.0 / 5.0)
    assert report.summary["visibility_specificity"] == pytest.approx(1.0 / 3.0)
    assert report.summary["visibility_excluded_partial_or_ambiguous_holder_frames"] == 1
    assert report.summary["longest_missing_run"]["frames"] == 2
    assert report.summary["longest_missing_run"]["sample_span_s"] == pytest.approx(1.0)
    assert report.summary["longest_false_continuity_run"]["frames"] == 2
    assert report.summary["reacquisition_delay_frames"]["median"] == pytest.approx(2.0)
    assert report.summary["reacquisition_delay_s"]["median"] == pytest.approx(2.0)
    assert report.summary["manual_corrections"]["manual_corrections_per_min"] == pytest.approx(3.0)
    calibration = report.summary["confidence_calibration"]
    assert calibration["n"] == 8
    assert calibration["brier_score"] is not None
    assert calibration["expected_calibration_error"] is not None
    assert calibration["excluded_partial_or_ambiguous"] == 1
    paired = report.summary["before_after_correction"]["paired"]
    assert paired["paired_holder_frames"] == 1
    assert paired["sensing_center_error_reduction_px"]["median"] == pytest.approx(2.0)
    resources = report.summary["resource_usage_by_correction_phase"]
    assert resources["before_correction"]["runtime_s"]["median"] == pytest.approx(10.0)
    assert resources["after_correction"]["runtime_s"]["median"] == pytest.approx(12.0)
    assert report.scientific_scope["imu_agreement_used_for_method_selection"] is False


def test_paired_correction_metrics_retain_individual_reviewer_sessions() -> None:
    observations = []
    for reviewer, session, repeat, slot in (
        ("reviewer-a", "session-a", 0, "slot-a"),
        ("reviewer-b", "session-b", 1, "slot-b"),
    ):
        for phase, center_x in (
            (CorrectionPhase.BEFORE_CORRECTION, 4.0),
            (CorrectionPhase.AFTER_CORRECTION, 2.0),
        ):
            observations.append(
                replace(
                    _extended_visible(
                        0,
                        valid=True,
                        phase=phase,
                        center_x=center_x,
                        upper_x=center_x,
                        confidence=0.9,
                    ),
                    reference_slot_id=slot,
                    reference_reviewer_id=reviewer,
                    reference_session_id=session,
                    reference_repeat_index=repeat,
                    reference_observation_sha256=("a" if reviewer.endswith("a") else "b") * 64,
                )
            )

    paired = compute_validation_metrics(observations).summary["before_after_correction"]["paired"]
    assert paired["paired_holder_frames"] == 2
    assert paired["paired_coordinate_holder_frames"] == 2
    assert paired["sensing_center_error_reduction_px"]["n"] == 2


def test_correction_and_confidence_contracts_reject_scientific_leakage() -> None:
    with pytest.raises(EvidenceLeakageError, match="held-out frames"):
        ManualCorrectionActivity(
            "advanced-klt",
            "E1",
            "E1_trial_1",
            1,
            10.0,
            held_out_frames_used_for_correction=True,
        )
    with pytest.raises(ValueError, match="IMU agreement"):
        ManualCorrectionActivity(
            "advanced-klt",
            "E1",
            "E1_trial_1",
            1,
            10.0,
            uses_imu_agreement=True,
        )
    with pytest.raises(ValueError, match="confidence"):
        _extended_visible(
            0,
            valid=True,
            phase=CorrectionPhase.UNSPECIFIED,
            confidence=1.1,
        )
