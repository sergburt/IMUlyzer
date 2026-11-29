from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

import numpy as np
import pytest

from cervical_imu_lab.video.annotation_campaign import (
    AnnotationCampaign,
    CampaignObservationStatus,
)
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.rigid_holder import edge_to_pose
from cervical_imu_lab.video.validation_evidence import (
    AnnotationSchedule,
    AnnotationScheduleEntry,
    EvidenceLeakageError,
    EvidenceUse,
    FrameEvidenceAssignment,
    FrameKey,
    LockedHolderGeometryProfile,
    ObservationSourceRule,
    OutputEvidenceClass,
    ReferenceSelectionMode,
    ReferenceSessionRule,
    ReferenceVisibility,
    ResourceUsage,
    TrackingEvidenceIdentity,
    ValidationStratum,
    build_campaign_evaluation_evidence,
    compute_campaign_validation_metrics,
    export_validation_metrics_report,
)
from cervical_imu_lab.video.validation_protocol import ReviewerDesign, ReviewerSessionSpec

SOURCE_HASH = "a" * 64
PROTOCOL_HASH = "b" * 64
SCHEDULE_HASH = "c" * 64
CONFIGURATION_HASH = "d" * 64
START = datetime(2026, 8, 27, 9, 0, tzinfo=UTC)
SENSORS = ("S1", "S8")


def _profile() -> HolderGeometryProfile:
    return HolderGeometryProfile(
        name="locked-metrology-v1",
        edge_height_mm=10.0,
        center_offset_normal_mm=2.0,
        sensor_ids=SENSORS,
    )


def _schedule() -> AnnotationSchedule:
    return AnnotationSchedule(
        entries=(
            AnnotationScheduleEntry(
                FrameKey("E1", "E1_heldout", SOURCE_HASH, 220),
                "E1_original.MOV",
                880,
                7.4,
                ValidationStratum.CLEAN_VISIBLE,
            ),
            AnnotationScheduleEntry(
                FrameKey("E1", "E1_heldout", SOURCE_HASH, 260),
                "E1_original.MOV",
                1041,
                8.75,
                ValidationStratum.PARTIAL_OCCLUSION,
            ),
        ),
        required_series=("E1",),
        per_trial_stratum_counts=MappingProxyType(
            {
                ValidationStratum.CLEAN_VISIBLE: 1,
                ValidationStratum.PARTIAL_OCCLUSION: 1,
            }
        ),
        schedule_sha256=SCHEDULE_HASH,
    )


def _completed_campaign() -> AnnotationCampaign:
    campaign = AnnotationCampaign.create(
        campaign_id="k2-real-evidence",
        protocol_sha256=PROTOCOL_HASH,
        schedule=_schedule(),
        reviewer_design=ReviewerDesign(
            (
                ReviewerSessionSpec("reviewer-a", "session-a", 0),
                ReviewerSessionSpec("reviewer-b", "session-b", 0),
            )
        ),
        sensor_ids=SENSORS,
        created_at_utc=START,
    )
    current = campaign
    for index, slot in enumerate(campaign.slots):
        occluded = slot.frame_key.frame_index == 260 and slot.sensor_id == "S1"
        kwargs = {}
        status = CampaignObservationStatus.OCCLUDED
        if not occluded:
            status = CampaignObservationStatus.VISIBLE
            x = 10.0 if slot.sensor_id == "S1" else 30.0
            if slot.frame_key.frame_index == 260:
                x += 2.0
            if slot.reviewer_session.reviewer_id == "reviewer-b":
                x += 1.0
            kwargs = {"lower_xy": (x, 20.0), "upper_xy": (x, 10.0)}
        current = current.record_observation(
            slot.slot_id,
            status=status,
            recorded_at_utc=START + timedelta(minutes=index + 1),
            operator_id="operator-1",
            **kwargs,
        )
    assert current.audit().ready_for_analysis
    return current


def _tracking_result(
    *,
    profile: HolderGeometryProfile | None = None,
    swap_visible_holder_tracks: bool = False,
) -> TrackingResult:
    selected_profile = profile or _profile()
    endpoints = np.full((2, 2, 2, 2), np.nan, dtype=np.float64)
    endpoints[0, 0] = ((10.5, 20.0), (10.5, 10.0))
    endpoints[0, 1] = ((30.5, 20.0), (30.5, 10.0))
    if swap_visible_holder_tracks:
        endpoints[0, 0], endpoints[0, 1] = endpoints[0, 1].copy(), endpoints[0, 0].copy()
    endpoints[1, 1] = ((32.5, 20.0), (32.5, 10.0))
    valid = np.asarray(((True, True), (False, True)))
    centers = np.full((2, 2, 2), np.nan, dtype=np.float64)
    orientation = np.full((2, 2), np.nan, dtype=np.float64)
    for row, frame_index in enumerate((220, 260)):
        for column, sensor_id in enumerate(SENSORS):
            if not valid[row, column]:
                continue
            edge = HolderEdge(
                sensor_id,
                tuple(endpoints[row, column, 0]),
                tuple(endpoints[row, column, 1]),
                frame_index,
            )
            pose = edge_to_pose(edge, selected_profile)
            centers[row, column] = pose.center_xy
            orientation[row, column] = pose.orientation_rad
    return TrackingResult(
        backend_id="offline-multipass-klt-ecc",
        sensor_ids=SENSORS,
        frame_indices=np.asarray((220, 260)),
        timestamps_s=np.asarray((7.4, 8.75)),
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=orientation,
        confidence=np.asarray(((0.9, 0.8), (0.0, 0.7))),
        valid=valid,
        profile=selected_profile,
        observation_source=np.asarray(
            (("klt_consensus", "klt_consensus"), ("missing", "tapir_prediction"))
        ),
        metadata={"offline_processing": True},
    )


def _identity(*, pts: tuple[int, ...] = (880, 1041)) -> TrackingEvidenceIdentity:
    return TrackingEvidenceIdentity(
        series_id="E1",
        trial_id="E1_heldout",
        source_video_name="E1_original.MOV",
        source_video_sha256=SOURCE_HASH,
        configuration_sha256=CONFIGURATION_HASH,
        presentation_pts=pts,
    )


def _source_rule() -> ObservationSourceRule:
    return ObservationSourceRule(
        "declared-output-classes-v1",
        {
            "missing": OutputEvidenceClass.MISSING,
            "klt_consensus": OutputEvidenceClass.MEASURED,
            "tapir_prediction": OutputEvidenceClass.MODEL_ONLY,
        },
    )


def _all_reviewer_evidence():
    return build_campaign_evaluation_evidence(
        _tracking_result(),
        _completed_campaign(),
        tracking_identity=_identity(),
        locked_profile=LockedHolderGeometryProfile(_profile()),
        reference_rule=ReferenceSessionRule(
            "retain-each-reviewer-v1",
            ReferenceSelectionMode.ALL_INDIVIDUAL_SESSIONS,
        ),
        observation_source_rule=_source_rule(),
    )


def test_campaign_adapter_retains_reviewers_sources_occlusion_and_missingness() -> None:
    evidence = _all_reviewer_evidence()

    assert len(evidence.observations) == 8
    assert len(evidence.individual_reviews) == 8
    assert evidence.audit["coordinate_averaging_used"] is False
    assert evidence.audit["exact_integer_pts_verified"] is True
    assert len(evidence.evidence_sha256) == 64
    reviewer_x = {
        row.reference_lower_xy[0]
        for row in evidence.observations
        if row.frame_key.frame_index == 220 and row.sensor_id == "S1"
    }
    assert reviewer_x == {10.0, 11.0}
    assert evidence.reviewer_uncertainty["inter_reviewer"][
        "point_disagreement_px"
    ]["median"] == pytest.approx(1.0)

    missing = [
        row
        for row in evidence.observations
        if row.frame_key.frame_index == 260 and row.sensor_id == "S1"
    ]
    assert len(missing) == 2
    assert all(row.reference_visibility is ReferenceVisibility.FULLY_OCCLUDED for row in missing)
    assert all(row.prediction_valid is False for row in missing)
    assert all(row.output_class is OutputEvidenceClass.MISSING for row in missing)
    assert all(row.predicted_center_xy is None for row in missing)
    assert all(row.prediction_observation_source == "missing" for row in missing)
    assert evidence.audit["identity_assignment"]["trajectory_modified"] is False


def test_campaign_identity_swaps_are_measured_from_manual_holder_assignment() -> None:
    evidence = build_campaign_evaluation_evidence(
        _tracking_result(swap_visible_holder_tracks=True),
        _completed_campaign(),
        tracking_identity=_identity(),
        locked_profile=LockedHolderGeometryProfile(_profile()),
        reference_rule=ReferenceSessionRule(
            "retain-each-reviewer-v1",
            ReferenceSelectionMode.ALL_INDIVIDUAL_SESSIONS,
        ),
        observation_source_rule=_source_rule(),
    )
    report = compute_campaign_validation_metrics(evidence)

    # Both holders are visible for two independent reviewer sessions at frame
    # 220, so all four identity-evaluable observations detect the swap.  The
    # partially occluded frame remains unevaluable rather than being forced.
    assert report.summary["identity_evaluable_holder_frames"] == 4
    assert report.summary["identity_swaps"] == 4
    assert report.summary["identity_swap_fraction"] == pytest.approx(1.0)
    unevaluable = [
        row
        for row in evidence.observations
        if row.frame_key.frame_index == 260
    ]
    assert all(row.predicted_identity is None for row in unevaluable)


def test_named_session_is_explicit_and_never_averages_other_reviewers() -> None:
    evidence = build_campaign_evaluation_evidence(
        _tracking_result(),
        _completed_campaign(),
        tracking_identity=_identity(),
        locked_profile=LockedHolderGeometryProfile(_profile()),
        reference_rule=ReferenceSessionRule(
            "named-reviewer-a-v1",
            ReferenceSelectionMode.NAMED_SESSION,
            reviewer_id="reviewer-a",
            session_id="session-a",
            repeat_index=0,
            adjudication_description="Prespecified primary reference session",
        ),
        observation_source_rule=_source_rule(),
    )

    assert len(evidence.observations) == 4
    assert len(evidence.individual_reviews) == 8
    assert {row.reference_reviewer_id for row in evidence.observations} == {"reviewer-a"}
    s1 = next(
        row
        for row in evidence.observations
        if row.frame_key.frame_index == 220 and row.sensor_id == "S1"
    )
    assert s1.reference_lower_xy == (10.0, 20.0)
    assert evidence.audit["coordinate_averaging_used"] is False


def test_campaign_to_k3_report_export_binds_all_inputs(tmp_path) -> None:
    evidence = _all_reviewer_evidence()
    report = compute_campaign_validation_metrics(
        evidence,
        resources=(
            ResourceUsage(
                "offline-multipass-klt-ecc",
                "E1",
                "E1_heldout",
                2,
                0.5,
                128.0,
                32.0,
            ),
        ),
    )
    bindings = report.evidence_bindings

    assert bindings is not None
    assert bindings.protocol_sha256 == PROTOCOL_HASH
    assert bindings.campaign_sha256 == evidence.campaign_sha256
    assert bindings.schedule_sha256 == SCHEDULE_HASH
    assert bindings.configuration_sha256 == CONFIGURATION_HASH
    assert bindings.source_video_sha256 == SOURCE_HASH
    assert bindings.holder_profile_sha256 == evidence.locked_profile.profile_sha256
    assert bindings.reference_rule_sha256 == evidence.reference_rule.rule_sha256
    assert bindings.adapter_evidence_sha256 == evidence.evidence_sha256
    assert len(bindings.resource_usage_sha256) == 64
    assert len(bindings.manual_corrections_sha256) == 64
    assert report.scientific_scope["reviewer_coordinates_averaged"] is False
    assert len(report.evidence_sha256) == 64

    path = export_validation_metrics_report(report, tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == "cervical_imu_lab.validation_metrics_report.v2"
    assert payload["evidence_sha256"] == report.evidence_sha256
    assert payload["evidence_bindings"]["campaign_sha256"] == evidence.campaign_sha256
    json.dumps(payload, allow_nan=False)


def test_adapter_rejects_source_pts_frame_profile_sensor_and_partition_mismatch() -> None:
    common = {
        "campaign": _completed_campaign(),
        "locked_profile": LockedHolderGeometryProfile(_profile()),
        "reference_rule": ReferenceSessionRule(
            "all-reviewers",
            ReferenceSelectionMode.ALL_INDIVIDUAL_SESSIONS,
        ),
        "observation_source_rule": _source_rule(),
    }
    wrong_source = replace(_identity(), source_video_sha256="f" * 64)
    with pytest.raises(ValueError, match="source-video identities differ"):
        build_campaign_evaluation_evidence(
            _tracking_result(),
            common["campaign"],
            tracking_identity=wrong_source,
            locked_profile=common["locked_profile"],
            reference_rule=common["reference_rule"],
            observation_source_rule=common["observation_source_rule"],
        )
    with pytest.raises(ValueError, match="integer PTS mismatch"):
        build_campaign_evaluation_evidence(
            _tracking_result(),
            common["campaign"],
            tracking_identity=_identity(pts=(880, 1042)),
            locked_profile=common["locked_profile"],
            reference_rule=common["reference_rule"],
            observation_source_rule=common["observation_source_rule"],
        )

    missing_frame = replace(_tracking_result(), frame_indices=np.asarray((220, 261)))
    with pytest.raises(ValueError, match="frame 260 is absent"):
        build_campaign_evaluation_evidence(
            missing_frame,
            common["campaign"],
            tracking_identity=_identity(),
            locked_profile=common["locked_profile"],
            reference_rule=common["reference_rule"],
            observation_source_rule=common["observation_source_rule"],
        )

    reordered = replace(_tracking_result(), sensor_ids=("S8", "S1"))
    with pytest.raises(ValueError, match="sensor identity/order"):
        build_campaign_evaluation_evidence(
            reordered,
            common["campaign"],
            tracking_identity=_identity(),
            locked_profile=common["locked_profile"],
            reference_rule=common["reference_rule"],
            observation_source_rule=common["observation_source_rule"],
        )

    other_profile = HolderGeometryProfile(
        name="different-lock",
        edge_height_mm=10.0,
        center_offset_normal_mm=2.0,
        sensor_ids=SENSORS,
    )
    with pytest.raises(ValueError, match="differs from the locked"):
        build_campaign_evaluation_evidence(
            _tracking_result(profile=other_profile),
            common["campaign"],
            tracking_identity=_identity(),
            locked_profile=common["locked_profile"],
            reference_rule=common["reference_rule"],
            observation_source_rule=common["observation_source_rule"],
        )

    leaked = FrameEvidenceAssignment(
        FrameKey("E1", "E1_heldout", SOURCE_HASH, 220),
        EvidenceUse.TUNING,
    )
    with pytest.raises(EvidenceLeakageError, match="held-out frame"):
        build_campaign_evaluation_evidence(
            _tracking_result(),
            common["campaign"],
            tracking_identity=_identity(),
            locked_profile=common["locked_profile"],
            reference_rule=common["reference_rule"],
            observation_source_rule=common["observation_source_rule"],
            development_assignments=(leaked,),
        )


def test_adapter_rejects_tracking_review_leakage_unmapped_sources_and_incomplete_campaign() -> None:
    campaign = _completed_campaign()
    rule = ReferenceSessionRule(
        "all-reviewers",
        ReferenceSelectionMode.ALL_INDIVIDUAL_SESSIONS,
    )
    reviewed_sources = np.asarray(
        (("reviewed_keyframe", "klt_consensus"), ("missing", "tapir_prediction"))
    )
    reviewed_result = replace(_tracking_result(), observation_source=reviewed_sources)
    with pytest.raises(EvidenceLeakageError, match="lack a complete correction-reference"):
        build_campaign_evaluation_evidence(
            reviewed_result,
            campaign,
            tracking_identity=_identity(),
            locked_profile=LockedHolderGeometryProfile(_profile()),
            reference_rule=rule,
            observation_source_rule=ObservationSourceRule(
                "including-reviewed",
                {
                    **dict(_source_rule().source_classes),
                    "reviewed_keyframe": OutputEvidenceClass.MEASURED,
                },
            ),
        )

    retained_hash = next(
        revision.observation_sha256
        for slot in campaign.slots
        for revision in slot.revisions
    )
    leaked_result = replace(
        reviewed_result,
        metadata={
            **dict(reviewed_result.metadata),
            "stage_k_correction_evidence": {
                "reference_observation_hash_list_complete": True,
                "correction_reference_observation_sha256": [retained_hash],
            },
        },
    )
    with pytest.raises(EvidenceLeakageError, match="consumed a retained K2 observation"):
        build_campaign_evaluation_evidence(
            leaked_result,
            campaign,
            tracking_identity=_identity(),
            locked_profile=LockedHolderGeometryProfile(_profile()),
            reference_rule=rule,
            observation_source_rule=ObservationSourceRule(
                "including-reviewed",
                {
                    **dict(_source_rule().source_classes),
                    "reviewed_keyframe": OutputEvidenceClass.MEASURED,
                },
            ),
        )

    with pytest.raises(ValueError, match="not predeclared"):
        build_campaign_evaluation_evidence(
            _tracking_result(),
            campaign,
            tracking_identity=_identity(),
            locked_profile=LockedHolderGeometryProfile(_profile()),
            reference_rule=rule,
            observation_source_rule=ObservationSourceRule(
                "incomplete-source-map",
                {
                    "missing": OutputEvidenceClass.MISSING,
                    "klt_consensus": OutputEvidenceClass.MEASURED,
                },
            ),
        )

    incomplete = AnnotationCampaign.create(
        campaign_id="incomplete",
        protocol_sha256=PROTOCOL_HASH,
        schedule=_schedule(),
        reviewer_design=ReviewerDesign(
            (
                ReviewerSessionSpec("reviewer-a", "session-a", 0),
                ReviewerSessionSpec("reviewer-b", "session-b", 0),
            )
        ),
        sensor_ids=SENSORS,
        created_at_utc=START,
    )
    with pytest.raises(ValueError, match="campaign is incomplete"):
        build_campaign_evaluation_evidence(
            _tracking_result(),
            incomplete,
            tracking_identity=_identity(),
            locked_profile=LockedHolderGeometryProfile(_profile()),
            reference_rule=rule,
            observation_source_rule=_source_rule(),
        )
