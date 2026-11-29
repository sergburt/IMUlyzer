"""MOV-native manual annotation campaign, progress, audit, and export contracts.

Every scheduled frame/reviewer/holder combination is an explicit slot.  A
completed slot is visible, occluded, or ambiguous; only a directly reviewed
visible image may contain coordinates.  Revisions and individual reviewer
records are retained rather than averaged or replaced by interpolation.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np

from cervical_imu_lab.video.validation_evidence import (
    AnnotationReview,
    AnnotationSchedule,
    EvidenceUse,
    FrameKey,
    ReferenceVisibility,
    ValidationStratum,
)
from cervical_imu_lab.video.validation_protocol import ReviewerDesign, ReviewerSessionSpec

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _aware(value: datetime, *, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must include an explicit timezone")
    return value


def _sha256(value: str, *, label: str) -> str:
    digest = str(value).strip().lower()
    if not _SHA256_PATTERN.fullmatch(digest):
        raise ValueError(f"{label} must contain exactly 64 hexadecimal characters")
    return digest


def _point(value: Sequence[float] | None, *, label: str) -> tuple[float, float] | None:
    if value is None:
        return None
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{label} must contain two finite image coordinates")
    return float(point[0]), float(point[1])


def _jsonable(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {field_.name: _jsonable(getattr(value, field_.name)) for field_ in fields(value)}
    return value


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        _jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


class CampaignObservationStatus(StrEnum):
    NOT_REVIEWED = "not_reviewed"
    VISIBLE = "visible"
    OCCLUDED = "occluded"
    AMBIGUOUS = "ambiguous"


class CoordinateEvidence(StrEnum):
    NOT_COLLECTED = "not_collected"
    DIRECT_MANUAL_IMAGE = "direct_manual_image"
    NO_COORDINATE = "no_coordinate"


@dataclass(frozen=True, slots=True)
class CampaignObservation:
    """One retained slot revision; it is never an interpolated measurement."""

    slot_id: str
    status: CampaignObservationStatus
    recorded_at_utc: datetime
    operator_id: str
    lower_xy: tuple[float, float] | None = None
    upper_xy: tuple[float, float] | None = None
    coordinate_evidence: CoordinateEvidence = CoordinateEvidence.NO_COORDINATE
    notes: str = ""
    interpolation_used: bool = False

    def __post_init__(self) -> None:
        if not self.slot_id.strip() or not self.operator_id.strip():
            raise ValueError("campaign observation requires slot and operator identifiers")
        status = CampaignObservationStatus(self.status)
        if status is CampaignObservationStatus.NOT_REVIEWED:
            raise ValueError("not-reviewed is a slot state, not a collected observation")
        recorded = _aware(self.recorded_at_utc, label="observation recording time")
        lower = _point(self.lower_xy, label="manual lower endpoint")
        upper = _point(self.upper_xy, label="manual upper endpoint")
        evidence = CoordinateEvidence(self.coordinate_evidence)
        if self.interpolation_used:
            raise ValueError("interpolation cannot be recorded as a manual measurement")
        if status is CampaignObservationStatus.VISIBLE:
            if lower is None or upper is None:
                raise ValueError("visible holder review requires both directed edge endpoints")
            if np.linalg.norm(np.subtract(upper, lower)) <= 1e-9:
                raise ValueError("visible holder edge endpoints must be distinct")
            if evidence is not CoordinateEvidence.DIRECT_MANUAL_IMAGE:
                raise ValueError("visible coordinates must come directly from manual image review")
        else:
            if lower is not None or upper is not None:
                raise ValueError("occluded or ambiguous holders cannot contain invented coordinates")
            if evidence is not CoordinateEvidence.NO_COORDINATE:
                raise ValueError("non-visible status must explicitly contain no coordinate")
        object.__setattr__(self, "slot_id", self.slot_id.strip())
        object.__setattr__(self, "operator_id", self.operator_id.strip())
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "recorded_at_utc", recorded)
        object.__setattr__(self, "lower_xy", lower)
        object.__setattr__(self, "upper_xy", upper)
        object.__setattr__(self, "coordinate_evidence", evidence)

    @property
    def observation_sha256(self) -> str:
        return _digest(self)


@dataclass(frozen=True, slots=True)
class CampaignSlot:
    """One required frame x reviewer-session x holder evidence cell."""

    slot_id: str
    frame_key: FrameKey
    source_video_name: str
    pts: int
    presentation_time_s: float
    stratum: ValidationStratum
    evidence_use: EvidenceUse
    sensor_id: str
    reviewer_session: ReviewerSessionSpec
    revisions: tuple[CampaignObservation, ...] = ()

    def __post_init__(self) -> None:
        if not self.slot_id.strip() or not self.sensor_id.strip():
            raise ValueError("campaign slot requires slot and holder identifiers")
        if not self.source_video_name.lower().endswith(".mov"):
            raise ValueError("campaign slots must reference original .MOV sources")
        if not isinstance(self.pts, int):
            raise TypeError("campaign slot PTS must be an integer")
        if not np.isfinite(self.presentation_time_s) or self.presentation_time_s < 0.0:
            raise ValueError("campaign slot presentation time must be finite and non-negative")
        revisions = tuple(self.revisions)
        if any(row.slot_id != self.slot_id for row in revisions):
            raise ValueError("campaign slot contains a revision for another slot")
        times = [row.recorded_at_utc for row in revisions]
        if times != sorted(times):
            raise ValueError("campaign slot revisions must remain chronological")
        object.__setattr__(self, "slot_id", self.slot_id.strip())
        object.__setattr__(self, "source_video_name", self.source_video_name.strip())
        object.__setattr__(self, "sensor_id", self.sensor_id.strip())
        object.__setattr__(self, "stratum", ValidationStratum(self.stratum))
        object.__setattr__(self, "evidence_use", EvidenceUse(self.evidence_use))
        object.__setattr__(self, "revisions", revisions)

    @property
    def status(self) -> CampaignObservationStatus:
        if not self.revisions:
            return CampaignObservationStatus.NOT_REVIEWED
        return self.revisions[-1].status

    @property
    def current_observation(self) -> CampaignObservation | None:
        return self.revisions[-1] if self.revisions else None


@dataclass(frozen=True, slots=True)
class CampaignAuditEvent:
    sequence: int
    slot_id: str
    previous_status: CampaignObservationStatus
    new_status: CampaignObservationStatus
    observation_sha256: str
    recorded_at_utc: datetime
    operator_id: str

    def __post_init__(self) -> None:
        if self.sequence < 1 or not self.slot_id.strip() or not self.operator_id.strip():
            raise ValueError("campaign audit event identity is invalid")
        object.__setattr__(self, "previous_status", CampaignObservationStatus(self.previous_status))
        object.__setattr__(self, "new_status", CampaignObservationStatus(self.new_status))
        object.__setattr__(
            self,
            "observation_sha256",
            _sha256(self.observation_sha256, label="observation SHA-256"),
        )
        object.__setattr__(
            self, "recorded_at_utc", _aware(self.recorded_at_utc, label="audit event time")
        )


@dataclass(frozen=True, slots=True)
class CampaignProgress:
    total_slots: int
    completed_slots: int
    remaining_slots: int
    completion_fraction: float
    counts_by_status: Mapping[str, int]
    completed_by_reviewer_session: Mapping[str, int]


@dataclass(frozen=True, slots=True)
class CampaignAuditReport:
    campaign_sha256: str
    ready_for_analysis: bool
    blockers: tuple[str, ...]
    total_slots: int
    completed_slots: int
    individual_completed_observations: int
    revision_count: int
    source_hash_and_pts_present: bool
    interpolation_as_measurement: bool = False
    individual_disagreements_retained: bool = True


@dataclass(frozen=True, slots=True)
class CampaignExport:
    schema_version: str
    campaign_sha256: str
    payload_sha256: str
    json_bytes: bytes

    def __post_init__(self) -> None:
        _sha256(self.campaign_sha256, label="campaign SHA-256")
        expected = hashlib.sha256(self.json_bytes).hexdigest()
        if expected != _sha256(self.payload_sha256, label="campaign payload SHA-256"):
            raise ValueError("campaign export bytes do not match their payload SHA-256")


@dataclass(frozen=True, slots=True)
class AnnotationCampaign:
    campaign_id: str
    protocol_sha256: str
    schedule_sha256: str
    created_at_utc: datetime
    reviewer_design: ReviewerDesign
    sensor_ids: tuple[str, ...]
    schedule_frame_count: int
    per_trial_stratum_counts: Mapping[ValidationStratum, int]
    selection_rule: str
    slots: tuple[CampaignSlot, ...]
    audit_events: tuple[CampaignAuditEvent, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.campaign_id.strip():
            raise ValueError("annotation campaign identifier is required")
        protocol_hash = _sha256(self.protocol_sha256, label="protocol SHA-256")
        schedule_hash = _sha256(self.schedule_sha256, label="schedule SHA-256")
        created = _aware(self.created_at_utc, label="campaign creation time")
        sensors = tuple(str(sensor).strip() for sensor in self.sensor_ids)
        if not sensors or any(not sensor for sensor in sensors) or len(sensors) != len(set(sensors)):
            raise ValueError("annotation campaign requires unique holder identifiers")
        if self.schedule_frame_count < 1:
            raise ValueError("annotation campaign requires at least one scheduled frame")
        stratum_counts = {
            ValidationStratum(stratum): int(count)
            for stratum, count in self.per_trial_stratum_counts.items()
        }
        if not stratum_counts or any(count < 1 for count in stratum_counts.values()):
            raise ValueError("annotation campaign requires positive predeclared stratum counts")
        selection_rule = self.selection_rule.strip()
        if not selection_rule:
            raise ValueError("annotation campaign requires a predeclared frame-selection rule")
        slots = tuple(sorted(self.slots, key=lambda row: row.slot_id))
        slot_ids = [row.slot_id for row in slots]
        if not slots or len(slot_ids) != len(set(slot_ids)):
            raise ValueError("annotation campaign requires unique scheduled slots")
        expected_sessions = {
            (session.reviewer_id, session.session_id, session.repeat_index)
            for session in self.reviewer_design.sessions
        }
        if any(
            (
                slot.reviewer_session.reviewer_id,
                slot.reviewer_session.session_id,
                slot.reviewer_session.repeat_index,
            )
            not in expected_sessions
            for slot in slots
        ):
            raise ValueError("campaign slot contains an undeclared reviewer session")
        if any(slot.sensor_id not in sensors for slot in slots):
            raise ValueError("campaign slot contains an undeclared holder")
        frame_keys = {slot.frame_key.canonical() for slot in slots}
        if len(frame_keys) != self.schedule_frame_count:
            raise ValueError("campaign slots do not cover every declared schedule frame")
        frame_strata: dict[tuple[str, str, str, int], ValidationStratum] = {}
        for slot in slots:
            key = slot.frame_key.canonical()
            existing = frame_strata.setdefault(key, slot.stratum)
            if existing is not slot.stratum:
                raise ValueError("one scheduled frame is assigned to multiple strata")
        observed_by_trial: dict[tuple[str, str], Counter[ValidationStratum]] = {}
        for frame_key, stratum in frame_strata.items():
            counter = observed_by_trial.setdefault((frame_key[0], frame_key[1]), Counter())
            counter[stratum] += 1
        declared_counts = Counter(stratum_counts)
        if any(counter != declared_counts for counter in observed_by_trial.values()):
            raise ValueError("campaign frame strata differ from predeclared per-trial counts")
        expected_combinations = {
            (session.reviewer_id, session.session_id, session.repeat_index, sensor_id)
            for session in self.reviewer_design.sessions
            for sensor_id in sensors
        }
        for frame_key in frame_keys:
            observed = {
                (
                    slot.reviewer_session.reviewer_id,
                    slot.reviewer_session.session_id,
                    slot.reviewer_session.repeat_index,
                    slot.sensor_id,
                )
                for slot in slots
                if slot.frame_key.canonical() == frame_key
            }
            if observed != expected_combinations:
                raise ValueError("scheduled frame lacks a reviewer-session/holder evidence slot")
        events = tuple(self.audit_events)
        if [event.sequence for event in events] != list(range(1, len(events) + 1)):
            raise ValueError("campaign audit events must be consecutively sequenced")
        if any(event.slot_id not in set(slot_ids) for event in events):
            raise ValueError("campaign audit event references an unknown slot")
        revision_count = sum(len(slot.revisions) for slot in slots)
        if len(events) != revision_count:
            raise ValueError("campaign audit must contain exactly one event per retained revision")
        revision_index_by_slot = {slot_id: 0 for slot_id in slot_ids}
        previous_event_time = created
        slots_by_id = {slot.slot_id: slot for slot in slots}
        for event in events:
            if event.recorded_at_utc < created:
                raise ValueError("campaign audit event cannot predate campaign creation")
            if event.recorded_at_utc < previous_event_time:
                raise ValueError("campaign audit events must remain chronological")
            revision_index = revision_index_by_slot[event.slot_id]
            slot = slots_by_id[event.slot_id]
            if revision_index >= len(slot.revisions):
                raise ValueError("campaign audit event has no corresponding slot revision")
            revision = slot.revisions[revision_index]
            expected_previous_status = (
                CampaignObservationStatus.NOT_REVIEWED
                if revision_index == 0
                else slot.revisions[revision_index - 1].status
            )
            if (
                revision.recorded_at_utc < created
                or event.previous_status is not expected_previous_status
                or event.new_status is not revision.status
                or event.observation_sha256 != revision.observation_sha256
                or event.recorded_at_utc != revision.recorded_at_utc
                or event.operator_id != revision.operator_id
            ):
                raise ValueError("campaign audit event does not exactly bind its slot revision")
            revision_index_by_slot[event.slot_id] = revision_index + 1
            previous_event_time = event.recorded_at_utc
        if any(
            revision_index_by_slot[slot.slot_id] != len(slot.revisions) for slot in slots
        ):
            raise ValueError("one or more campaign revisions are missing from the audit trail")
        object.__setattr__(self, "campaign_id", self.campaign_id.strip())
        object.__setattr__(self, "protocol_sha256", protocol_hash)
        object.__setattr__(self, "schedule_sha256", schedule_hash)
        object.__setattr__(self, "created_at_utc", created)
        object.__setattr__(self, "sensor_ids", sensors)
        object.__setattr__(
            self,
            "per_trial_stratum_counts",
            MappingProxyType(dict(sorted(stratum_counts.items(), key=lambda item: item[0].value))),
        )
        object.__setattr__(self, "selection_rule", selection_rule)
        object.__setattr__(self, "slots", slots)
        object.__setattr__(self, "audit_events", events)

    @classmethod
    def create(
        cls,
        *,
        campaign_id: str,
        protocol_sha256: str,
        schedule: AnnotationSchedule,
        reviewer_design: ReviewerDesign,
        sensor_ids: Sequence[str],
        created_at_utc: datetime,
    ) -> AnnotationCampaign:
        sensors = tuple(str(sensor).strip() for sensor in sensor_ids)
        slots: list[CampaignSlot] = []
        for entry in schedule.entries:
            for reviewer_session in reviewer_design.sessions:
                for sensor_id in sensors:
                    identity = {
                        "frame_key": entry.frame_key.canonical(),
                        "pts": entry.pts,
                        "reviewer_id": reviewer_session.reviewer_id,
                        "session_id": reviewer_session.session_id,
                        "repeat_index": reviewer_session.repeat_index,
                        "sensor_id": sensor_id,
                    }
                    slot_id = f"slot-{_digest(identity)[:24]}"
                    slots.append(
                        CampaignSlot(
                            slot_id=slot_id,
                            frame_key=entry.frame_key,
                            source_video_name=entry.source_video_name,
                            pts=entry.pts,
                            presentation_time_s=entry.presentation_time_s,
                            stratum=entry.stratum,
                            evidence_use=entry.evidence_use,
                            sensor_id=sensor_id,
                            reviewer_session=reviewer_session,
                        )
                    )
        return cls(
            campaign_id=campaign_id,
            protocol_sha256=protocol_sha256,
            schedule_sha256=schedule.schedule_sha256,
            created_at_utc=created_at_utc,
            reviewer_design=reviewer_design,
            sensor_ids=sensors,
            schedule_frame_count=len(schedule.entries),
            per_trial_stratum_counts=schedule.per_trial_stratum_counts,
            selection_rule=schedule.selection_rule,
            slots=tuple(slots),
        )

    @property
    def campaign_sha256(self) -> str:
        return _digest(
            {
                "campaign_id": self.campaign_id,
                "protocol_sha256": self.protocol_sha256,
                "schedule_sha256": self.schedule_sha256,
                "created_at_utc": self.created_at_utc,
                "reviewer_design": self.reviewer_design,
                "sensor_ids": self.sensor_ids,
                "schedule_frame_count": self.schedule_frame_count,
                "per_trial_stratum_counts": self.per_trial_stratum_counts,
                "selection_rule": self.selection_rule,
                "slots": self.slots,
                "audit_events": self.audit_events,
            }
        )

    def slot(self, slot_id: str) -> CampaignSlot:
        for slot in self.slots:
            if slot.slot_id == slot_id:
                return slot
        raise KeyError(f"unknown campaign slot: {slot_id}")

    def record_observation(
        self,
        slot_id: str,
        *,
        status: CampaignObservationStatus | str,
        recorded_at_utc: datetime,
        operator_id: str,
        lower_xy: Sequence[float] | None = None,
        upper_xy: Sequence[float] | None = None,
        notes: str = "",
    ) -> AnnotationCampaign:
        target = self.slot(slot_id)
        status_value = CampaignObservationStatus(status)
        coordinate_evidence = (
            CoordinateEvidence.DIRECT_MANUAL_IMAGE
            if status_value is CampaignObservationStatus.VISIBLE
            else CoordinateEvidence.NO_COORDINATE
        )
        observation = CampaignObservation(
            slot_id=target.slot_id,
            status=status_value,
            recorded_at_utc=recorded_at_utc,
            operator_id=operator_id,
            lower_xy=None if lower_xy is None else tuple(lower_xy),
            upper_xy=None if upper_xy is None else tuple(upper_xy),
            coordinate_evidence=coordinate_evidence,
            notes=notes,
        )
        if observation.recorded_at_utc < self.created_at_utc:
            raise ValueError("campaign observation cannot predate campaign creation")
        if self.audit_events and observation.recorded_at_utc < self.audit_events[-1].recorded_at_utc:
            raise ValueError("campaign audit events must remain chronological")
        if target.revisions and observation.recorded_at_utc < target.revisions[-1].recorded_at_utc:
            raise ValueError("campaign revision cannot predate the previous slot revision")
        updated = replace(target, revisions=(*target.revisions, observation))
        slots = tuple(updated if slot.slot_id == target.slot_id else slot for slot in self.slots)
        event = CampaignAuditEvent(
            sequence=len(self.audit_events) + 1,
            slot_id=target.slot_id,
            previous_status=target.status,
            new_status=updated.status,
            observation_sha256=observation.observation_sha256,
            recorded_at_utc=observation.recorded_at_utc,
            operator_id=observation.operator_id,
        )
        return replace(self, slots=slots, audit_events=(*self.audit_events, event))

    def progress(self) -> CampaignProgress:
        counts = Counter(slot.status.value for slot in self.slots)
        completed = len(self.slots) - counts[CampaignObservationStatus.NOT_REVIEWED.value]
        by_session: Counter[str] = Counter()
        for slot in self.slots:
            if slot.status is CampaignObservationStatus.NOT_REVIEWED:
                continue
            session = slot.reviewer_session
            key = f"{session.reviewer_id}/{session.session_id}/repeat-{session.repeat_index}"
            by_session[key] += 1
        return CampaignProgress(
            total_slots=len(self.slots),
            completed_slots=completed,
            remaining_slots=len(self.slots) - completed,
            completion_fraction=float(completed / len(self.slots)),
            counts_by_status=MappingProxyType(dict(sorted(counts.items()))),
            completed_by_reviewer_session=MappingProxyType(dict(sorted(by_session.items()))),
        )

    def audit(self) -> CampaignAuditReport:
        progress = self.progress()
        blockers: list[str] = []
        if progress.remaining_slots:
            blockers.append(f"{progress.remaining_slots} scheduled reviewer/holder slots remain unreviewed")
        revisions = sum(len(slot.revisions) for slot in self.slots)
        source_complete = all(
            bool(slot.frame_key.source_video_sha256)
            and isinstance(slot.pts, int)
            and slot.source_video_name.lower().endswith(".mov")
            for slot in self.slots
        )
        if not source_complete:
            blockers.append("one or more slots lack MOV source hash or integer PTS")
        return CampaignAuditReport(
            campaign_sha256=self.campaign_sha256,
            ready_for_analysis=not blockers,
            blockers=tuple(blockers),
            total_slots=progress.total_slots,
            completed_slots=progress.completed_slots,
            individual_completed_observations=progress.completed_slots,
            revision_count=revisions,
            source_hash_and_pts_present=source_complete,
        )

    def to_annotation_reviews(self, *, require_complete: bool = True) -> tuple[AnnotationReview, ...]:
        audit = self.audit()
        if require_complete and not audit.ready_for_analysis:
            raise ValueError("annotation campaign is incomplete: " + "; ".join(audit.blockers))
        visibility_map = {
            CampaignObservationStatus.VISIBLE: ReferenceVisibility.VISIBLE,
            CampaignObservationStatus.OCCLUDED: ReferenceVisibility.FULLY_OCCLUDED,
            CampaignObservationStatus.AMBIGUOUS: ReferenceVisibility.AMBIGUOUS,
        }
        output: list[AnnotationReview] = []
        for slot in self.slots:
            observation = slot.current_observation
            if observation is None:
                continue
            session = slot.reviewer_session
            output.append(
                AnnotationReview(
                    frame_key=slot.frame_key,
                    pts=slot.pts,
                    presentation_time_s=slot.presentation_time_s,
                    sensor_id=slot.sensor_id,
                    reviewer_id=session.reviewer_id,
                    review_session_id=session.session_id,
                    repeat_index=session.repeat_index,
                    visibility=visibility_map[observation.status],
                    lower_xy=observation.lower_xy,
                    upper_xy=observation.upper_xy,
                    blinded_to_method_output=session.blinded_to_method_outputs,
                    notes=observation.notes,
                )
            )
        return tuple(output)

    def export(self) -> CampaignExport:
        slot_payloads = []
        for slot in self.slots:
            slot_payloads.append(
                {
                    "slot_id": slot.slot_id,
                    "frame_key": slot.frame_key.canonical(),
                    "source_video_name": slot.source_video_name,
                    "source_video_sha256": slot.frame_key.source_video_sha256,
                    "frame_index": slot.frame_key.frame_index,
                    "pts": slot.pts,
                    "presentation_time_s": slot.presentation_time_s,
                    "stratum": slot.stratum.value,
                    "evidence_use": slot.evidence_use.value,
                    "sensor_id": slot.sensor_id,
                    "reviewer_session": slot.reviewer_session,
                    "status": slot.status.value,
                    "current_observation": slot.current_observation,
                    "revisions": slot.revisions,
                }
            )
        payload = {
            "schema_version": "mov_annotation_campaign_v1",
            "campaign_sha256": self.campaign_sha256,
            "scientific_contract": {
                "individual_reviewer_records_retained": True,
                "interpolation_as_measurement": False,
                "visible_coordinates_are_direct_manual_image_evidence": True,
                "imu_used_for_annotation": False,
            },
            "campaign": {
                "campaign_id": self.campaign_id,
                "protocol_sha256": self.protocol_sha256,
                "schedule_sha256": self.schedule_sha256,
                "created_at_utc": self.created_at_utc,
                "reviewer_design": self.reviewer_design,
                "sensor_ids": self.sensor_ids,
                "schedule_frame_count": self.schedule_frame_count,
                "per_trial_stratum_counts": {
                    stratum.value: count
                    for stratum, count in self.per_trial_stratum_counts.items()
                },
                "selection_rule": self.selection_rule,
                "slots": slot_payloads,
                "audit_events": self.audit_events,
            },
            "audit": self.audit(),
        }
        encoded = _canonical_bytes(payload)
        return CampaignExport(
            schema_version="mov_annotation_campaign_v1",
            campaign_sha256=self.campaign_sha256,
            payload_sha256=hashlib.sha256(encoded).hexdigest(),
            json_bytes=encoded,
        )


__all__ = [
    "AnnotationCampaign",
    "CampaignAuditEvent",
    "CampaignAuditReport",
    "CampaignExport",
    "CampaignObservation",
    "CampaignObservationStatus",
    "CampaignProgress",
    "CampaignSlot",
    "CoordinateEvidence",
]
