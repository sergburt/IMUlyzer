from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from PySide6.QtTest import QSignalSpy

from cervical_imu_lab.ui.validation_panel import (
    MovSourceReadiness,
    StageEPanelState,
    StageEValidationPanel,
    build_schedule_template_payload,
    build_validation_manifest_payload,
    export_json_payload,
)
from cervical_imu_lab.video.validation_evidence import (
    AnnotationReview,
    EvidenceUse,
    FrameEvidenceAssignment,
    FrameKey,
    GoNoGoCriteria,
    MethodSelectionPlan,
    MovFrameCandidate,
    ReferenceVisibility,
    ValidationStratum,
    build_mov_annotation_schedule,
    enforce_held_out_isolation,
)


def _sources(*, screened: bool = False) -> tuple[MovSourceReadiness, ...]:
    return tuple(
        MovSourceReadiness(
            series_id=series,
            source_video_name=f"{series}.MOV",
            source_video_sha256=str(index) * 64,
            trial_ids=(f"{series}_1",),
            source_registered=True,
            presentation_timestamps_indexed=True,
            candidate_screening_complete=screened,
        )
        for index, series in enumerate(("E1", "E2", "E3"), start=1)
    )


def _candidates() -> list[MovFrameCandidate]:
    counts = {
        ValidationStratum.CLEAN_VISIBLE: 6,
        ValidationStratum.MOTION_BLUR: 5,
        ValidationStratum.HOLDER_OVERLAP: 4,
        ValidationStratum.PARTIAL_OCCLUSION: 4,
        ValidationStratum.MOVEMENT_EXTREME: 5,
    }
    rows: list[MovFrameCandidate] = []
    for index, series in enumerate(("E1", "E2", "E3"), start=1):
        frame = index * 1000
        for stratum, count in counts.items():
            for _item in range(count):
                rows.append(
                    MovFrameCandidate(
                        frame_key=FrameKey(series, f"{series}_1", str(index) * 64, frame),
                        source_video_name=f"{series}.MOV",
                        pts=frame * 1001,
                        presentation_time_s=frame / 30.0,
                        stratum=stratum,
                    )
                )
                frame += 1
    return rows


def test_empty_panel_is_honest_and_emits_unannotated_schedule_template(qtbot) -> None:
    state = StageEPanelState(sources=_sources())
    panel = StageEValidationPanel(state)
    qtbot.addWidget(panel)
    panel.show()

    assert "held-out manual image disagreement" in panel.findChild(
        type(panel.schedule_status_label), "stageEScientificScope"
    ).text()
    assert "TEMPLATE READY" in panel.schedule_status_label.text()
    assert "NOT COLLECTED" in panel.reviewer_status_label.text()
    assert "NOT VERIFIED" in panel.held_out_status_label.text()
    assert "NOT EVALUATED" in panel.go_no_go_status_label.text()
    assert panel.schedule_template_button.isEnabled()

    spy = QSignalSpy(panel.scheduleTemplateRequested)
    panel.schedule_template_button.click()
    assert spy.count() == 1
    payload = spy.at(0)[0]
    assert payload["template_kind"] == "candidate_screening_and_frame_assignment"
    assert payload["template_contains_manual_annotations"] is False
    assert len(payload["slots"]) == 3 * 24
    assert all(slot["frame_index"] is None for slot in payload["slots"])
    assert all(slot["annotation_status"] == "not_collected" for slot in payload["slots"])
    assert payload["scientific_scope"]["imu_agreement_may_select_video_method"] is False


def test_prespecified_panel_manifest_reports_only_real_readiness(qtbot) -> None:
    schedule = build_mov_annotation_schedule(_candidates())
    assignments = [
        FrameEvidenceAssignment(row.frame_key, EvidenceUse.HELD_OUT_VALIDATION)
        for row in schedule.entries
    ]
    audit = enforce_held_out_isolation(assignments)
    first = schedule.entries[0]
    review = AnnotationReview(
        frame_key=first.frame_key,
        pts=first.pts,
        presentation_time_s=first.presentation_time_s,
        sensor_id="S1",
        reviewer_id="reviewer-a",
        review_session_id="session-a",
        repeat_index=0,
        visibility=ReferenceVisibility.VISIBLE,
        lower_xy=(0.0, 0.0),
        upper_xy=(0.0, 10.0),
    )
    locked = datetime(2026, 8, 20, tzinfo=UTC)
    criteria = GoNoGoCriteria(
        protocol_id="stage-e-v1",
        locked_at_utc=locked,
        max_point_median_px=2.0,
        max_point_p95_px=4.0,
        max_center_median_px=2.0,
        max_missing_data_fraction=0.2,
        max_reacquisition_p95_px=4.0,
        max_identity_swap_fraction=0.01,
        max_false_continuity_fraction=0.01,
        min_measured_coverage_fraction=0.8,
    )
    selection = MethodSelectionPlan(
        plan_id="stage-e-method-selection",
        candidate_method_ids=("advanced-klt", "tapnext"),
        criteria_sha256=criteria.criteria_sha256,
        criteria_locked_at_utc=locked,
        tuning_started_at_utc=locked + timedelta(days=1),
    )
    state = StageEPanelState(
        sources=_sources(screened=True),
        schedule=schedule,
        manual_reviews=(review,),
        held_out_audit=audit,
        go_no_go_criteria=criteria,
        selection_plan=selection,
    )
    panel = StageEValidationPanel(state)
    qtbot.addWidget(panel)

    assert panel.schedule_status_label.text() == "Schedule: PRESPECIFIED"
    assert "1 reviews from 1 reviewer" in panel.reviewer_status_label.text()
    assert panel.held_out_status_label.text() == "Held-out partition: VERIFIED"
    assert "CRITERIA LOCKED; NOT EVALUATED" in panel.go_no_go_status_label.text()

    template = panel.schedule_template_payload()
    assert template["template_kind"] == "prespecified_frame_annotation"
    assert template["prespecified_schedule_sha256"] == schedule.schedule_sha256
    assert len(template["slots"]) == 72
    assert all(slot["frame_index"] is not None for slot in template["slots"])
    assert all(slot["holder_annotations"] is None for slot in template["slots"])

    manifest_spy = QSignalSpy(panel.validationManifestRequested)
    panel.manifest_button.click()
    assert manifest_spy.count() == 1
    manifest = manifest_spy.at(0)[0]
    assert manifest["schedule"]["status"] == "PRESPECIFIED"
    assert manifest["schedule"]["scheduled_frame_count"] == 72
    assert manifest["manual_review"]["review_count"] == 1
    assert manifest["manual_review"]["expected_reviewer_count_met"] is False
    assert manifest["held_out_partition"]["status"] == "VERIFIED"
    assert manifest["go_no_go"]["criteria_status"] == "LOCKED BEFORE TUNING"
    assert manifest["go_no_go"]["evaluation_status"] == "NOT EVALUATED"
    assert manifest["go_no_go"]["imu_agreement_used_for_method_selection"] is False


def test_export_helpers_are_deterministic_and_json_serializable(tmp_path) -> None:
    state = StageEPanelState(sources=_sources())
    first = build_schedule_template_payload(state)
    second = build_schedule_template_payload(state)
    assert first == second
    assert len(first["template_sha256"]) == 64

    manifest = build_validation_manifest_payload(state)
    assert manifest["manual_review"]["status"] == "NOT COLLECTED"
    assert manifest["go_no_go"]["criteria_status"] == "NOT REGISTERED"
    output = export_json_payload(tmp_path / "stage-e-manifest.json", manifest)
    restored = json.loads(output.read_text(encoding="utf-8"))
    assert restored == manifest
    assert restored["scientific_scope"]["accuracy_claim_permitted"] is False
