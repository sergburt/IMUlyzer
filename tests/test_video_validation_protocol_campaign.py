"""Protocol and manual-evidence campaign contracts without invented data."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

import pytest

from cervical_imu_lab.video.annotation_campaign import (
    AnnotationCampaign,
    CampaignObservation,
    CampaignObservationStatus,
    CoordinateEvidence,
)
from cervical_imu_lab.video.validation_evidence import (
    AnnotationSchedule,
    AnnotationScheduleEntry,
    EvidenceUse,
    FrameKey,
    ReferenceVisibility,
    ValidationStratum,
)
from cervical_imu_lab.video.validation_protocol import (
    ANNOTATION_SELECTION_RULE,
    AnnotationScheduleContract,
    ChronologicalPartitionManifest,
    ConfigurationMatrix,
    CriteriaLifecycle,
    CriteriaState,
    DeclaredConfiguration,
    EstimandEvidenceSource,
    MetricEstimand,
    PartitionRole,
    ReviewerDesign,
    ReviewerSessionSpec,
    ValidationProtocol,
    WholeTrialAssignment,
)

SOURCE_HASH = "a" * 64
PILOT_HASH = "b" * 64
CRITERIA_HASH = "c" * 64
SCHEDULE_HASH = "d" * 64
START = datetime(2026, 8, 27, 9, 0, tzinfo=UTC)


def _trial(
    trial_id: str,
    chronological_index: int,
    role: PartitionRole,
) -> WholeTrialAssignment:
    start = chronological_index * 100
    return WholeTrialAssignment(
        series_id="E1",
        trial_id=trial_id,
        source_video_name="E1_original.MOV",
        source_video_sha256=SOURCE_HASH,
        chronological_index=chronological_index,
        start_frame=start,
        stop_frame=start + 79,
        start_pts=start * 4,
        stop_pts=(start + 79) * 4,
        role=role,
    )


def _partition() -> ChronologicalPartitionManifest:
    return ChronologicalPartitionManifest(
        manifest_id="whole-trial-v1",
        assignments=(
            _trial("E1_3", 2, PartitionRole.HELD_OUT_VALIDATION),
            _trial("E1_1", 0, PartitionRole.PILOT),
            _trial("E1_2", 1, PartitionRole.DEVELOPMENT),
        ),
        created_at_utc=START,
    )


def _configuration(
    configuration_id: str,
    backend_id: str,
    profile_id: str,
) -> DeclaredConfiguration:
    return DeclaredConfiguration(
        configuration_id=configuration_id,
        backend_id=backend_id,
        preprocessing_profile_id=profile_id,
        software_version="0.6.0",
        settings={
            "preprocessing": {"profile": profile_id, "enabled": profile_id != "original"},
            "tracker": {"backend": backend_id, "offline": True},
        },
    )


def _matrix() -> ConfigurationMatrix:
    return ConfigurationMatrix(
        matrix_id="declared-ab-v1",
        configurations=(
            _configuration("advanced-original", "advanced_klt", "original"),
            _configuration("offline-clahe", "offline_multipass_klt_ecc", "clahe-mild"),
        ),
        created_at_utc=START,
    )


def _estimands() -> tuple[MetricEstimand, ...]:
    return (
        MetricEstimand(
            estimand_id="endpoint-p95",
            metric_name="P95 ordered endpoint disagreement",
            unit="source pixels",
            target_population="held-out MOV trial holder frames reviewed as visible",
            observational_unit="one directed holder endpoint in one reviewer session",
            aggregation_rule="trial-level P95 followed by declared trial aggregation",
            missing_data_rule="missing output remains missing and is reported separately",
            evidence_source=EstimandEvidenceSource.MANUAL_VIDEO_DISAGREEMENT,
            used_for_method_selection=True,
            interpretation="repeatable image disagreement, not independent physical accuracy",
        ),
        MetricEstimand(
            estimand_id="imu-supplement",
            metric_name="IMU/video trajectory comparison",
            unit="declared comparison units",
            target_population="completed recorded trials",
            observational_unit="one trial",
            aggregation_rule="reported separately by trial",
            missing_data_rule="no image gap is filled from IMU data",
            evidence_source=EstimandEvidenceSource.IMU_COMPARISON,
            used_for_method_selection=False,
            interpretation="supplementary discrepancy only; not a selection target",
        ),
    )


def _reviewers() -> ReviewerDesign:
    return ReviewerDesign(
        sessions=(
            ReviewerSessionSpec("reviewer-a", "session-a", 0),
            ReviewerSessionSpec("reviewer-b", "session-b", 0),
        )
    )


def _draft_protocol() -> ValidationProtocol:
    return ValidationProtocol(
        protocol_id="cervical-video-validation",
        version="0.1.0",
        created_at_utc=START,
        partition_manifest=_partition(),
        configuration_matrix=_matrix(),
        estimands=_estimands(),
        reviewer_design=_reviewers(),
        criteria_lifecycle=CriteriaLifecycle(CriteriaState.DRAFT, START),
        annotation_schedule_contract=AnnotationScheduleContract(
            schedule_sha256=SCHEDULE_HASH,
            required_series=("E1", "E2", "E3"),
            per_trial_stratum_counts={
                "clean_visible": 1,
                "motion_blur": 1,
                "holder_overlap": 1,
                "partial_occlusion": 1,
                "movement_extreme": 1,
            },
            selection_rule=ANNOTATION_SELECTION_RULE,
            created_at_utc=START,
        ),
    )


def _schedule() -> AnnotationSchedule:
    rows = tuple(
        AnnotationScheduleEntry(
            frame_key=FrameKey("E1", "E1_3", SOURCE_HASH, frame),
            source_video_name="E1_original.MOV",
            pts=pts,
            presentation_time_s=time_s,
            stratum=stratum,
            evidence_use=EvidenceUse.HELD_OUT_VALIDATION,
        )
        for frame, pts, time_s, stratum in (
            (220, 880, 7.40, ValidationStratum.CLEAN_VISIBLE),
            (260, 1041, 8.75, ValidationStratum.PARTIAL_OCCLUSION),
        )
    )
    return AnnotationSchedule(
        entries=rows,
        required_series=("E1",),
        per_trial_stratum_counts=MappingProxyType(
            {
                ValidationStratum.CLEAN_VISIBLE: 1,
                ValidationStratum.PARTIAL_OCCLUSION: 1,
            }
        ),
        schedule_sha256=SCHEDULE_HASH,
    )


def test_whole_trial_manifest_is_deterministic_chronological_and_lockable() -> None:
    manifest = _partition()

    assert [row.trial_id for row in manifest.assignments] == ["E1_1", "E1_2", "E1_3"]
    assert len(manifest.manifest_sha256) == 64
    reverse = ChronologicalPartitionManifest(
        manifest_id=manifest.manifest_id,
        assignments=tuple(reversed(manifest.assignments)),
        created_at_utc=START,
    )
    assert reverse.manifest_sha256 == manifest.manifest_sha256
    locked = manifest.lock(START + timedelta(hours=2))
    assert locked.is_locked
    assert locked.manifest_sha256 == manifest.manifest_sha256
    assert not manifest.is_locked


def test_partition_rejects_split_trials_overlap_and_role_interleaving() -> None:
    duplicated = _trial("E1_1", 0, PartitionRole.PILOT)
    with pytest.raises(ValueError, match="cannot be split"):
        ChronologicalPartitionManifest(
            "duplicate",
            (duplicated, duplicated),
            START,
        )

    overlapping = WholeTrialAssignment(
        "E1",
        "E1_2",
        "E1_original.MOV",
        SOURCE_HASH,
        1,
        50,
        120,
        200,
        480,
        PartitionRole.DEVELOPMENT,
    )
    with pytest.raises(ValueError, match="overlap"):
        ChronologicalPartitionManifest(
            "overlap",
            (_trial("E1_1", 0, PartitionRole.PILOT), overlapping),
            START,
        )

    with pytest.raises(ValueError, match="interleaves"):
        ChronologicalPartitionManifest(
            "interleaved",
            (
                _trial("E1_1", 0, PartitionRole.HELD_OUT_VALIDATION),
                _trial("E1_2", 1, PartitionRole.DEVELOPMENT),
            ),
            START,
        )


def test_configuration_matrix_freezes_declared_settings_and_rejects_duplicates() -> None:
    matrix = _matrix()

    assert len(matrix.matrix_sha256) == 64
    with pytest.raises(TypeError):
        matrix.configurations[0].settings["new"] = True

    duplicate_execution = DeclaredConfiguration(
        configuration_id="different-display-id",
        backend_id="advanced_klt",
        preprocessing_profile_id="original",
        software_version="0.6.0",
        settings={
            "preprocessing": {"profile": "original", "enabled": False},
            "tracker": {"backend": "advanced_klt", "offline": True},
        },
    )
    with pytest.raises(ValueError, match="duplicate numerical"):
        ConfigurationMatrix(
            "duplicates",
            (matrix.configurations[0], duplicate_execution),
            START,
        )


def test_criteria_lifecycle_requires_pilot_then_locks_every_manifest_together() -> None:
    draft = _draft_protocol()
    with pytest.raises(ValueError, match="pilot-informed"):
        draft.lock(at_utc=START + timedelta(hours=2), criteria_document_sha256=CRITERIA_HASH)

    informed = draft.mark_criteria_pilot_informed(
        at_utc=START + timedelta(hours=1),
        pilot_evidence_sha256=PILOT_HASH,
    )
    assert informed.criteria_lifecycle.state is CriteriaState.PILOT_INFORMED
    locked_at = START + timedelta(hours=2)
    locked = informed.lock(
        at_utc=locked_at,
        criteria_document_sha256=CRITERIA_HASH,
    )

    assert locked.is_locked
    assert locked.criteria_lifecycle.state is CriteriaState.LOCKED
    assert locked.partition_manifest.locked_at_utc == locked_at
    assert locked.configuration_matrix.locked_at_utc == locked_at
    assert locked.criteria_lifecycle.criteria_document_sha256 == CRITERIA_HASH
    assert len(locked.protocol_sha256) == 64
    payload = locked.canonical_payload()
    assert payload["schema_version"] == "video_validation_protocol_v1"
    assert payload["protocol"]["uses_imu_for_method_selection"] is False


def test_annotation_schedule_contract_freezes_canonical_strata_rule_and_lock() -> None:
    contract = _draft_protocol().annotation_schedule_contract
    assert contract is not None
    locked = contract.lock(START + timedelta(hours=2))
    assert locked.schedule_sha256 == SCHEDULE_HASH
    assert locked.locked_at_utc == START + timedelta(hours=2)
    assert len(locked.contract_sha256) == 64

    with pytest.raises(ValueError, match="every canonical validation stratum"):
        AnnotationScheduleContract(
            schedule_sha256=SCHEDULE_HASH,
            required_series=("E1", "E2", "E3"),
            per_trial_stratum_counts={"posthoc_clean": 24},
            selection_rule=ANNOTATION_SELECTION_RULE,
            created_at_utc=START,
        )
    with pytest.raises(ValueError, match="non-canonical selection rule"):
        AnnotationScheduleContract(
            schedule_sha256=SCHEDULE_HASH,
            required_series=("E1", "E2", "E3"),
            per_trial_stratum_counts=contract.per_trial_stratum_counts,
            selection_rule="posthoc_after_review",
            created_at_utc=START,
        )


def test_imu_or_interpolation_cannot_be_a_selection_estimand() -> None:
    base = dict(
        estimand_id="forbidden",
        metric_name="forbidden selection target",
        unit="degrees",
        target_population="held-out trials",
        observational_unit="one trial",
        aggregation_rule="median by trial",
        missing_data_rule="missing stays missing",
        evidence_source=EstimandEvidenceSource.IMU_COMPARISON,
        used_for_method_selection=True,
        interpretation="must be rejected",
    )
    with pytest.raises(ValueError, match="IMU comparison"):
        MetricEstimand(**base)

    base["evidence_source"] = EstimandEvidenceSource.MANUAL_VIDEO_DISAGREEMENT
    base["interpolation_counted_as_measurement"] = True
    with pytest.raises(ValueError, match="interpolated"):
        MetricEstimand(**base)

    protocol = _draft_protocol()
    with pytest.raises(ValueError, match="IMU agreement"):
        ValidationProtocol(
            protocol_id=protocol.protocol_id,
            version=protocol.version,
            created_at_utc=protocol.created_at_utc,
            partition_manifest=protocol.partition_manifest,
            configuration_matrix=protocol.configuration_matrix,
            estimands=protocol.estimands,
            reviewer_design=protocol.reviewer_design,
            criteria_lifecycle=protocol.criteria_lifecycle,
            uses_imu_for_method_selection=True,
        )


def test_reviewer_design_accepts_two_reviewers_or_blinded_repeated_sessions() -> None:
    assert _reviewers().design_kind == "independent_reviewers"
    repeated = ReviewerDesign(
        (
            ReviewerSessionSpec("reviewer-a", "repeat-0", 0),
            ReviewerSessionSpec("reviewer-a", "repeat-1", 1),
        )
    )
    assert repeated.design_kind == "blinded_repeated_rater"
    with pytest.raises(ValueError, match="two reviewers"):
        ReviewerDesign((ReviewerSessionSpec("reviewer-a", "only", 0),))
    with pytest.raises(ValueError, match="same repeat index"):
        ReviewerDesign(
            (
                ReviewerSessionSpec("reviewer-a", "duplicate-a", 0),
                ReviewerSessionSpec("reviewer-a", "duplicate-b", 0),
            )
        )
    with pytest.raises(ValueError, match="blinded"):
        ReviewerSessionSpec(
            "reviewer-a",
            "repeat-1",
            1,
            blinded_to_previous_session=False,
        )


def test_campaign_creates_every_frame_reviewer_holder_slot_with_pts_and_hash() -> None:
    protocol = _draft_protocol()
    campaign = AnnotationCampaign.create(
        campaign_id="mov-native-e1",
        protocol_sha256=protocol.protocol_sha256,
        schedule=_schedule(),
        reviewer_design=_reviewers(),
        sensor_ids=("S1", "S8"),
        created_at_utc=START,
    )

    assert len(campaign.slots) == 2 * 2 * 2
    assert campaign.schedule_frame_count == 2
    assert all(slot.status is CampaignObservationStatus.NOT_REVIEWED for slot in campaign.slots)
    assert all(slot.frame_key.source_video_sha256 == SOURCE_HASH for slot in campaign.slots)
    assert all(isinstance(slot.pts, int) for slot in campaign.slots)
    progress = campaign.progress()
    assert progress.total_slots == 8
    assert progress.completed_slots == 0
    audit = campaign.audit()
    assert not audit.ready_for_analysis
    assert "8 scheduled" in audit.blockers[0]


def test_campaign_retains_status_revisions_and_individual_reviewer_disagreement() -> None:
    campaign = AnnotationCampaign.create(
        campaign_id="mov-native-e1",
        protocol_sha256=_draft_protocol().protocol_sha256,
        schedule=_schedule(),
        reviewer_design=_reviewers(),
        sensor_ids=("S1", "S8"),
        created_at_utc=START,
    )
    current = campaign
    for index, slot in enumerate(campaign.slots):
        status = (
            CampaignObservationStatus.VISIBLE
            if index % 3 == 0
            else CampaignObservationStatus.OCCLUDED
            if index % 3 == 1
            else CampaignObservationStatus.AMBIGUOUS
        )
        kwargs = (
            {"lower_xy": (10.0 + index, 20.0), "upper_xy": (10.0 + index, 5.0)}
            if status is CampaignObservationStatus.VISIBLE
            else {}
        )
        current = current.record_observation(
            slot.slot_id,
            status=status,
            recorded_at_utc=START + timedelta(minutes=index + 1),
            operator_id="operator-1",
            **kwargs,
        )

    first = current.slots[0]
    current = current.record_observation(
        first.slot_id,
        status=CampaignObservationStatus.VISIBLE,
        recorded_at_utc=START + timedelta(minutes=20),
        operator_id="operator-1",
        lower_xy=(11.0, 20.0),
        upper_xy=(11.0, 5.0),
        notes="reviewed correction",
    )

    audit = current.audit()
    assert audit.ready_for_analysis
    assert audit.completed_slots == 8
    assert audit.revision_count == 9
    assert audit.individual_disagreements_retained is True
    assert len(current.slot(first.slot_id).revisions) == 2
    reviews = current.to_annotation_reviews()
    assert len(reviews) == 8
    assert {review.reviewer_id for review in reviews} == {"reviewer-a", "reviewer-b"}
    assert ReferenceVisibility.VISIBLE in {review.visibility for review in reviews}
    assert ReferenceVisibility.FULLY_OCCLUDED in {review.visibility for review in reviews}
    assert ReferenceVisibility.AMBIGUOUS in {review.visibility for review in reviews}

    exported = current.export()
    payload = json.loads(exported.json_bytes)
    assert exported.payload_sha256
    assert payload["scientific_contract"]["interpolation_as_measurement"] is False
    assert len(payload["campaign"]["slots"]) == 8
    assert payload["campaign"]["per_trial_stratum_counts"] == {
        "clean_visible": 1,
        "partial_occlusion": 1,
    }
    assert (
        payload["campaign"]["selection_rule"]
        == "chronologically_even_within_investigator_screened_stratum"
    )
    exported_first = next(
        row for row in payload["campaign"]["slots"] if row["slot_id"] == first.slot_id
    )
    assert exported_first["source_video_sha256"] == SOURCE_HASH
    assert exported_first["pts"] == first.pts
    assert exported_first["status"] == "visible"
    assert len(exported_first["revisions"]) == 2


def test_campaign_rejects_schedule_counts_that_do_not_match_each_trial() -> None:
    schedule = replace(
        _schedule(),
        per_trial_stratum_counts=MappingProxyType(
            {
                ValidationStratum.CLEAN_VISIBLE: 2,
                ValidationStratum.PARTIAL_OCCLUSION: 1,
            }
        ),
    )
    with pytest.raises(ValueError, match="differ from predeclared"):
        AnnotationCampaign.create(
            campaign_id="invalid-stratum-counts",
            protocol_sha256="a" * 64,
            schedule=schedule,
            reviewer_design=_reviewers(),
            sensor_ids=("S1", "S2"),
            created_at_utc=START,
        )


def test_campaign_rejects_coordinates_for_occlusion_and_interpolation_as_measurement() -> None:
    campaign = AnnotationCampaign.create(
        campaign_id="mov-native-e1",
        protocol_sha256=_draft_protocol().protocol_sha256,
        schedule=_schedule(),
        reviewer_design=_reviewers(),
        sensor_ids=("S1",),
        created_at_utc=START,
    )
    slot = campaign.slots[0]
    with pytest.raises(ValueError, match="cannot contain invented"):
        campaign.record_observation(
            slot.slot_id,
            status=CampaignObservationStatus.OCCLUDED,
            recorded_at_utc=START + timedelta(minutes=1),
            operator_id="operator-1",
            lower_xy=(1.0, 2.0),
            upper_xy=(1.0, 3.0),
        )
    with pytest.raises(ValueError, match="requires both"):
        campaign.record_observation(
            slot.slot_id,
            status=CampaignObservationStatus.VISIBLE,
            recorded_at_utc=START + timedelta(minutes=1),
            operator_id="operator-1",
        )
    with pytest.raises(ValueError, match="interpolation"):
        CampaignObservation(
            slot_id=slot.slot_id,
            status=CampaignObservationStatus.VISIBLE,
            recorded_at_utc=START + timedelta(minutes=1),
            operator_id="operator-1",
            lower_xy=(1.0, 2.0),
            upper_xy=(1.0, 3.0),
            coordinate_evidence=CoordinateEvidence.DIRECT_MANUAL_IMAGE,
            interpolation_used=True,
        )


def test_incomplete_campaign_cannot_be_exported_as_analysis_reviews() -> None:
    campaign = AnnotationCampaign.create(
        campaign_id="mov-native-e1",
        protocol_sha256=_draft_protocol().protocol_sha256,
        schedule=_schedule(),
        reviewer_design=_reviewers(),
        sensor_ids=("S1",),
        created_at_utc=START,
    )

    with pytest.raises(ValueError, match="incomplete"):
        campaign.to_annotation_reviews()
    assert campaign.to_annotation_reviews(require_complete=False) == ()
