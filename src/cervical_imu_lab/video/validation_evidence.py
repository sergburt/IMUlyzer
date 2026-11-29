"""Pre-registered, video-only evidence framework for tracker validation.

This module deliberately separates development observations from held-out
manual video evidence.  It never treats an IMU result as a method-selection
target and never describes investigator-reviewed image points as independent
metrological ground truth.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.rigid_holder import edge_to_pose
from cervical_imu_lab.video.validation_protocol import (
    ANNOTATION_SELECTION_RULE,
    AnnotationScheduleContract,
)

if TYPE_CHECKING:
    from cervical_imu_lab.video.annotation_campaign import AnnotationCampaign

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ValidationStratum(StrEnum):
    """Prespecified image conditions required in each trial schedule."""

    CLEAN_VISIBLE = "clean_visible"
    MOTION_BLUR = "motion_blur"
    HOLDER_OVERLAP = "holder_overlap"
    PARTIAL_OCCLUSION = "partial_occlusion"
    MOVEMENT_EXTREME = "movement_extreme"


class EvidenceUse(StrEnum):
    """Mutually auditable roles for every video frame used by a method."""

    INITIALIZATION = "initialization"
    REVIEWED_CORRECTION = "reviewed_correction"
    TUNING = "tuning"
    HELD_OUT_VALIDATION = "held_out_validation"


class ReferenceVisibility(StrEnum):
    VISIBLE = "visible"
    PARTIALLY_OCCLUDED = "partially_occluded"
    FULLY_OCCLUDED = "fully_occluded"
    OUT_OF_FRAME = "out_of_frame"
    AMBIGUOUS = "ambiguous"


class OutputEvidenceClass(StrEnum):
    """How a reported pose is related to visible image evidence."""

    MEASURED = "measured"
    ASSISTED = "assisted"
    MODEL_ONLY = "model_only"
    MISSING = "missing"


class CorrectionPhase(StrEnum):
    """Whether a held-out prediction came from the raw or reviewed-correction run."""

    UNSPECIFIED = "unspecified"
    BEFORE_CORRECTION = "before_correction"
    AFTER_CORRECTION = "after_correction"


class ReferenceSelectionMode(StrEnum):
    """How completed reviewer sessions become evaluation references."""

    ALL_INDIVIDUAL_SESSIONS = "all_individual_sessions"
    NAMED_SESSION = "named_session"


@dataclass(frozen=True, slots=True)
class ReferenceSessionRule:
    """Explicit reference choice; reviewer coordinates are never averaged."""

    rule_id: str
    mode: ReferenceSelectionMode
    reviewer_id: str | None = None
    session_id: str | None = None
    repeat_index: int | None = None
    adjudication_description: str = ""
    coordinate_averaging_used: bool = False

    def __post_init__(self) -> None:
        if not self.rule_id.strip():
            raise ValueError("reference-session rule requires an identifier")
        mode = ReferenceSelectionMode(self.mode)
        named = (self.reviewer_id, self.session_id, self.repeat_index)
        if mode is ReferenceSelectionMode.NAMED_SESSION:
            if any(value is None for value in named):
                raise ValueError("named-session rule requires reviewer, session, and repeat index")
            if not str(self.reviewer_id).strip() or not str(self.session_id).strip():
                raise ValueError("named reference-session identifiers cannot be empty")
            if int(self.repeat_index) < 0:
                raise ValueError("named reference-session repeat index cannot be negative")
        elif any(value is not None for value in named):
            raise ValueError("all-session rule cannot silently privilege a named reviewer")
        if self.coordinate_averaging_used:
            raise ValueError("reviewer coordinates cannot be averaged implicitly")
        object.__setattr__(self, "rule_id", self.rule_id.strip())
        object.__setattr__(self, "mode", mode)
        if self.reviewer_id is not None:
            object.__setattr__(self, "reviewer_id", self.reviewer_id.strip())
            object.__setattr__(self, "session_id", str(self.session_id).strip())
            object.__setattr__(self, "repeat_index", int(self.repeat_index))

    @property
    def rule_sha256(self) -> str:
        return _canonical_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "mode": self.mode.value,
            "reviewer_id": self.reviewer_id,
            "session_id": self.session_id,
            "repeat_index": self.repeat_index,
            "adjudication_description": self.adjudication_description,
            "coordinate_averaging_used": False,
        }


@dataclass(frozen=True, slots=True)
class LockedHolderGeometryProfile:
    """Immutable hash binding for the exact metrology used by K2/K3."""

    profile: HolderGeometryProfile
    profile_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.profile, HolderGeometryProfile):
            raise TypeError("holder-profile lock requires HolderGeometryProfile")
        object.__setattr__(self, "profile_sha256", _canonical_digest(self.to_dict()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.profile.name,
            **({"reference_edge_length_px": self.profile.reference_edge_length_px}
               if self.profile.reference_edge_length_px is not None else {}),
            "edge_height_mm": self.profile.edge_height_mm,
            "center_offset_parallel_mm": self.profile.center_offset_parallel_mm,
            "center_offset_normal_mm": self.profile.center_offset_normal_mm,
            "holder_pitch_mm": self.profile.holder_pitch_mm,
            "facing_sign": self.profile.facing_sign,
            "sensor_ids": list(self.profile.sensor_ids),
            "description": self.profile.description,
        }


@dataclass(frozen=True, slots=True)
class TrackingEvidenceIdentity:
    """Actual source identity and integer PTS for one tracked trial."""

    series_id: str
    trial_id: str
    source_video_name: str
    source_video_sha256: str
    configuration_sha256: str
    presentation_pts: tuple[int, ...]
    correction_phase: CorrectionPhase = CorrectionPhase.UNSPECIFIED

    def __post_init__(self) -> None:
        series = self.series_id.strip().upper()
        if not series or not self.trial_id.strip():
            raise ValueError("tracking evidence identity requires series and trial identifiers")
        if not self.source_video_name.lower().endswith(".mov"):
            raise ValueError("tracking evidence must bind an original .MOV source")
        source_hash = _sha256(self.source_video_sha256, label="source-video SHA-256")
        configuration_hash = _sha256(
            self.configuration_sha256,
            label="configuration SHA-256",
        )
        pts = tuple(self.presentation_pts)
        if not pts or any(not isinstance(value, int) for value in pts):
            raise TypeError("tracking presentation PTS must be a non-empty integer sequence")
        if len(pts) > 1 and any(current <= previous for previous, current in zip(pts, pts[1:], strict=False)):
            raise ValueError("tracking presentation PTS must be strictly increasing")
        object.__setattr__(self, "series_id", series)
        object.__setattr__(self, "trial_id", self.trial_id.strip())
        object.__setattr__(self, "source_video_name", self.source_video_name.strip())
        object.__setattr__(self, "source_video_sha256", source_hash)
        object.__setattr__(self, "configuration_sha256", configuration_hash)
        object.__setattr__(self, "presentation_pts", pts)
        object.__setattr__(self, "correction_phase", CorrectionPhase(self.correction_phase))


@dataclass(frozen=True, slots=True)
class ObservationSourceRule:
    """Auditable mapping from tracker source labels to evidence classes."""

    rule_id: str
    source_classes: Mapping[str, OutputEvidenceClass]

    def __post_init__(self) -> None:
        if not self.rule_id.strip():
            raise ValueError("observation-source rule requires an identifier")
        prepared = {
            str(source).strip(): OutputEvidenceClass(output_class)
            for source, output_class in self.source_classes.items()
        }
        if not prepared or any(not source for source in prepared):
            raise ValueError("observation-source rule cannot be empty")
        if prepared.get("missing") is not OutputEvidenceClass.MISSING:
            raise ValueError("observation-source rule must explicitly map missing to missing")
        object.__setattr__(self, "rule_id", self.rule_id.strip())
        object.__setattr__(self, "source_classes", MappingProxyType(prepared))

    @property
    def rule_sha256(self) -> str:
        return _canonical_digest(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "source_classes": {
                source: output_class.value for source, output_class in sorted(self.source_classes.items())
            },
        }

    def classify(self, source: str, *, valid: bool) -> OutputEvidenceClass:
        label = str(source).strip()
        if label not in self.source_classes:
            raise ValueError(f"tracker observation source {label!r} is not predeclared")
        output_class = self.source_classes[label]
        if valid == (output_class is OutputEvidenceClass.MISSING):
            raise ValueError("observation-source class conflicts with tracker validity")
        return output_class


DEFAULT_STRATUM_COUNTS: Mapping[ValidationStratum, int] = MappingProxyType(
    {
        ValidationStratum.CLEAN_VISIBLE: 6,
        ValidationStratum.MOTION_BLUR: 5,
        ValidationStratum.HOLDER_OVERLAP: 4,
        ValidationStratum.PARTIAL_OCCLUSION: 4,
        ValidationStratum.MOVEMENT_EXTREME: 5,
    }
)


def _normalise_sha256(value: str) -> str:
    digest = str(value).strip().lower()
    if not _SHA256_PATTERN.fullmatch(digest):
        raise ValueError("source video SHA-256 must contain exactly 64 hexadecimal characters")
    return digest


def _aware_datetime(value: datetime, *, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must include an explicit timezone")
    return value


def _point(value: tuple[float, float] | None, *, label: str) -> tuple[float, float] | None:
    if value is None:
        return None
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (2,) or not np.isfinite(array).all():
        raise ValueError(f"{label} must contain two finite image coordinates")
    return float(array[0]), float(array[1])


def _jsonable(value: Any) -> Any:
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        prepared = [_jsonable(item) for item in value]
        return sorted(
            prepared,
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
        )
    if hasattr(value, "__dataclass_fields__"):
        return {name: _jsonable(getattr(value, name)) for name in value.__dataclass_fields__}
    return value


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        _jsonable(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _canonical_digest(payload: Any) -> str:
    encoded = _canonical_bytes(payload)
    return hashlib.sha256(encoded).hexdigest()


def _sha256(value: str, *, label: str) -> str:
    digest = str(value).strip().lower()
    if not _SHA256_PATTERN.fullmatch(digest):
        raise ValueError(f"{label} must contain exactly 64 hexadecimal characters")
    return digest


@dataclass(frozen=True, slots=True)
class FrameKey:
    series_id: str
    trial_id: str
    source_video_sha256: str
    frame_index: int

    def __post_init__(self) -> None:
        series = self.series_id.strip().upper()
        if not series or not self.trial_id.strip():
            raise ValueError("frame key requires series and trial identifiers")
        if self.frame_index < 0:
            raise ValueError("frame index cannot be negative")
        object.__setattr__(self, "series_id", series)
        object.__setattr__(self, "trial_id", self.trial_id.strip())
        object.__setattr__(self, "source_video_sha256", _normalise_sha256(self.source_video_sha256))

    def canonical(self) -> tuple[str, str, str, int]:
        return self.series_id, self.trial_id, self.source_video_sha256, self.frame_index


@dataclass(frozen=True, slots=True)
class MovFrameCandidate:
    """An investigator-screened, MOV-native candidate for manual review."""

    frame_key: FrameKey
    source_video_name: str
    pts: int
    presentation_time_s: float
    stratum: ValidationStratum

    def __post_init__(self) -> None:
        if not self.source_video_name.lower().endswith(".mov"):
            raise ValueError("validation schedules must reference an original .MOV source")
        if not isinstance(self.pts, int):
            raise TypeError("native presentation timestamp must be stored as an integer PTS")
        if not np.isfinite(self.presentation_time_s) or self.presentation_time_s < 0.0:
            raise ValueError("presentation time must be a non-negative finite value")
        object.__setattr__(self, "source_video_name", self.source_video_name.strip())
        object.__setattr__(self, "stratum", ValidationStratum(self.stratum))


@dataclass(frozen=True, slots=True)
class AnnotationScheduleEntry:
    frame_key: FrameKey
    source_video_name: str
    pts: int
    presentation_time_s: float
    stratum: ValidationStratum
    evidence_use: EvidenceUse = EvidenceUse.HELD_OUT_VALIDATION


@dataclass(frozen=True, slots=True)
class AnnotationSchedule:
    entries: tuple[AnnotationScheduleEntry, ...]
    required_series: tuple[str, ...]
    per_trial_stratum_counts: Mapping[ValidationStratum, int]
    schedule_sha256: str
    selection_rule: str = ANNOTATION_SELECTION_RULE

    @property
    def trial_ids(self) -> tuple[tuple[str, str], ...]:
        return tuple(sorted({(row.frame_key.series_id, row.frame_key.trial_id) for row in self.entries}))


def _evenly_spaced(rows: Sequence[MovFrameCandidate], count: int) -> tuple[MovFrameCandidate, ...]:
    if count < 1:
        return ()
    if len(rows) < count:
        raise ValueError(f"stratum has {len(rows)} candidates but requires {count}")
    ordered = sorted(rows, key=lambda row: (row.presentation_time_s, row.frame_key.frame_index))
    if len(ordered) == count:
        return tuple(ordered)
    indices = np.rint(np.linspace(0, len(ordered) - 1, num=count)).astype(np.int64)
    if len(np.unique(indices)) != count:
        raise RuntimeError("internal schedule selection produced duplicate candidate indices")
    return tuple(ordered[int(index)] for index in indices)


def build_mov_annotation_schedule(
    candidates: Iterable[MovFrameCandidate],
    *,
    required_series: Sequence[str] = ("E1", "E2", "E3"),
    per_trial_stratum_counts: Mapping[ValidationStratum | str, int] = DEFAULT_STRATUM_COUNTS,
) -> AnnotationSchedule:
    """Build a deterministic approximately-24-frame held-out schedule per trial.

    Candidate condition labels come from investigator screening; selection
    within each condition is deterministic and spans the candidate interval.
    Missing condition coverage is an error, never silently backfilled by an
    easier frame.
    """

    prepared = tuple(candidates)
    if not prepared:
        raise ValueError("at least one MOV-native candidate is required")
    required = tuple(str(series).strip().upper() for series in required_series)
    if len(required) != len(set(required)) or any(not series for series in required):
        raise ValueError("required series identifiers must be non-empty and unique")
    counts = {ValidationStratum(stratum): int(count) for stratum, count in per_trial_stratum_counts.items()}
    if set(counts) != set(ValidationStratum) or any(count < 1 for count in counts.values()):
        raise ValueError("schedule requires a positive count for every validation stratum")

    seen_keys: set[tuple[str, str, str, int]] = set()
    grouped: dict[tuple[str, str], list[MovFrameCandidate]] = defaultdict(list)
    sources: dict[tuple[str, str], tuple[str, str]] = {}
    for candidate in prepared:
        key = candidate.frame_key.canonical()
        if key in seen_keys:
            raise ValueError(f"frame {key} is assigned more than one validation condition")
        seen_keys.add(key)
        trial = candidate.frame_key.series_id, candidate.frame_key.trial_id
        source = candidate.source_video_name, candidate.frame_key.source_video_sha256
        if trial in sources and sources[trial] != source:
            raise ValueError(f"trial {trial} mixes source-video identities")
        sources[trial] = source
        grouped[trial].append(candidate)

    observed_series = {series for series, _trial in grouped}
    missing_series = sorted(set(required) - observed_series)
    if missing_series:
        raise ValueError(f"annotation schedule is missing required series: {', '.join(missing_series)}")

    selected: list[AnnotationScheduleEntry] = []
    for trial in sorted(grouped):
        if trial[0] not in required:
            continue
        by_stratum: dict[ValidationStratum, list[MovFrameCandidate]] = defaultdict(list)
        for candidate in grouped[trial]:
            by_stratum[candidate.stratum].append(candidate)
        for stratum in ValidationStratum:
            try:
                rows = _evenly_spaced(by_stratum[stratum], counts[stratum])
            except ValueError as exc:
                raise ValueError(f"trial {trial} does not satisfy {stratum.value}: {exc}") from exc
            selected.extend(
                AnnotationScheduleEntry(
                    frame_key=row.frame_key,
                    source_video_name=row.source_video_name,
                    pts=row.pts,
                    presentation_time_s=row.presentation_time_s,
                    stratum=row.stratum,
                )
                for row in rows
            )
    selected.sort(
        key=lambda row: (
            row.frame_key.series_id,
            row.frame_key.trial_id,
            row.presentation_time_s,
            row.frame_key.frame_index,
        )
    )
    selection_rule = ANNOTATION_SELECTION_RULE
    payload = {
        "entries": [
            {
                "frame_key": row.frame_key.canonical(),
                "source_video_name": row.source_video_name,
                "pts": row.pts,
                "presentation_time_s": row.presentation_time_s,
                "stratum": row.stratum.value,
                "evidence_use": row.evidence_use.value,
            }
            for row in selected
        ],
        "required_series": list(required),
        "per_trial_stratum_counts": {stratum.value: counts[stratum] for stratum in ValidationStratum},
        "selection_rule": selection_rule,
    }
    return AnnotationSchedule(
        entries=tuple(selected),
        required_series=required,
        per_trial_stratum_counts=MappingProxyType(dict(counts)),
        schedule_sha256=_canonical_digest(payload),
        selection_rule=selection_rule,
    )


def make_annotation_schedule_contract(
    schedule: AnnotationSchedule,
    *,
    created_at_utc: datetime,
) -> AnnotationScheduleContract:
    """Freeze the exact schedule design before any annotation campaign begins."""

    return AnnotationScheduleContract(
        schedule_sha256=schedule.schedule_sha256,
        required_series=schedule.required_series,
        per_trial_stratum_counts={
            ValidationStratum(stratum).value: int(count)
            for stratum, count in schedule.per_trial_stratum_counts.items()
        },
        selection_rule=schedule.selection_rule,
        created_at_utc=created_at_utc,
    )


@dataclass(frozen=True, slots=True)
class AnnotationReview:
    """One blinded human edge review, including repeated-rater sessions."""

    frame_key: FrameKey
    pts: int
    presentation_time_s: float
    sensor_id: str
    reviewer_id: str
    review_session_id: str
    repeat_index: int
    visibility: ReferenceVisibility
    lower_xy: tuple[float, float] | None = None
    upper_xy: tuple[float, float] | None = None
    blinded_to_method_output: bool = True
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.sensor_id.strip() or not self.reviewer_id.strip() or not self.review_session_id.strip():
            raise ValueError("review requires sensor, reviewer, and session identifiers")
        if self.repeat_index < 0:
            raise ValueError("repeat index cannot be negative")
        if not isinstance(self.pts, int):
            raise TypeError("review must retain the integer source-video PTS")
        if not np.isfinite(self.presentation_time_s) or self.presentation_time_s < 0.0:
            raise ValueError("review presentation time must be non-negative and finite")
        visibility = ReferenceVisibility(self.visibility)
        lower = _point(self.lower_xy, label="reviewed lower endpoint")
        upper = _point(self.upper_xy, label="reviewed upper endpoint")
        if visibility is ReferenceVisibility.VISIBLE:
            if lower is None or upper is None:
                raise ValueError("visible review requires both ordered holder-edge endpoints")
            if np.linalg.norm(np.subtract(upper, lower)) <= 1e-9:
                raise ValueError("reviewed holder-edge endpoints must be distinct")
        elif lower is not None or upper is not None:
            raise ValueError("non-visible or ambiguous reviews cannot contain invented endpoints")
        object.__setattr__(self, "sensor_id", self.sensor_id.strip())
        object.__setattr__(self, "reviewer_id", self.reviewer_id.strip())
        object.__setattr__(self, "review_session_id", self.review_session_id.strip())
        object.__setattr__(self, "visibility", visibility)
        object.__setattr__(self, "lower_xy", lower)
        object.__setattr__(self, "upper_xy", upper)

    @property
    def review_identity(self) -> tuple[str, str, int]:
        return self.reviewer_id, self.review_session_id, self.repeat_index


def _distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    array = np.asarray(tuple(values), dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"n": 0, "median": None, "p95": None, "rmse": None, "maximum": None}
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95.0)),
        "rmse": float(np.sqrt(np.mean(np.square(array)))),
        "maximum": float(np.max(array)),
    }


def _angle_difference_deg(first: np.ndarray, second: np.ndarray) -> float:
    first_angle = float(np.arctan2(first[1, 1] - first[0, 1], first[1, 0] - first[0, 0]))
    second_angle = float(np.arctan2(second[1, 1] - second[0, 1], second[1, 0] - second[0, 0]))
    return abs(
        float(np.rad2deg(np.arctan2(np.sin(first_angle - second_angle), np.cos(first_angle - second_angle))))
    )


def reviewer_uncertainty_summary(
    reviews: Iterable[AnnotationReview],
    *,
    holder_profile: HolderGeometryProfile,
) -> Mapping[str, Any]:
    """Quantify pairwise inter-reviewer and repeated-rater disagreement."""

    prepared_reviews = tuple(reviews)
    grouped: dict[tuple[tuple[str, str, str, int], str], list[AnnotationReview]] = defaultdict(list)
    for review in prepared_reviews:
        grouped[(review.frame_key.canonical(), review.sensor_id)].append(review)
    metrics: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    visibility_pairs: Counter[str] = Counter()
    evaluated_pairs: Counter[str] = Counter()
    for rows in grouped.values():
        identities = [row.review_identity for row in rows]
        if len(identities) != len(set(identities)):
            raise ValueError("duplicate annotation review identity for one frame and sensor")
        for first_index, first in enumerate(rows):
            for second in rows[first_index + 1 :]:
                pair_type = "inter_reviewer" if first.reviewer_id != second.reviewer_id else "repeated_rater"
                evaluated_pairs[pair_type] += 1
                if first.visibility != second.visibility:
                    visibility_pairs[pair_type] += 1
                if (
                    first.visibility is not ReferenceVisibility.VISIBLE
                    or second.visibility is not ReferenceVisibility.VISIBLE
                ):
                    continue
                first_points = np.asarray((first.lower_xy, first.upper_xy), dtype=np.float64)
                second_points = np.asarray((second.lower_xy, second.upper_xy), dtype=np.float64)
                endpoints = np.linalg.norm(first_points - second_points, axis=1)
                metrics[pair_type]["point_disagreement_px"].extend(endpoints.tolist())
                metrics[pair_type]["edge_rms_endpoint_disagreement_px"].append(
                    float(np.sqrt(np.mean(np.square(endpoints))))
                )
                metrics[pair_type]["midpoint_disagreement_px"].append(
                    float(np.linalg.norm(np.mean(first_points, axis=0) - np.mean(second_points, axis=0)))
                )
                metrics[pair_type]["edge_angle_disagreement_deg"].append(
                    _angle_difference_deg(first_points, second_points)
                )
                first_edge = HolderEdge(
                    first.sensor_id,
                    first.lower_xy,
                    first.upper_xy,
                    first.frame_key.frame_index,
                )
                second_edge = HolderEdge(
                    second.sensor_id,
                    second.lower_xy,
                    second.upper_xy,
                    second.frame_key.frame_index,
                )
                first_center = np.asarray(edge_to_pose(first_edge, holder_profile).center_xy)
                second_center = np.asarray(edge_to_pose(second_edge, holder_profile).center_xy)
                metrics[pair_type]["sensing_center_disagreement_px"].append(
                    float(np.linalg.norm(first_center - second_center))
                )
    summary: dict[str, Any] = {}
    for pair_type in ("inter_reviewer", "repeated_rater"):
        summary[pair_type] = {metric: _distribution(values) for metric, values in metrics[pair_type].items()}
        summary[pair_type]["evaluated_pairs"] = int(evaluated_pairs[pair_type])
        summary[pair_type]["visibility_disagreement_pairs"] = int(visibility_pairs[pair_type])
        summary[pair_type]["visibility_disagreement_fraction"] = (
            float(visibility_pairs[pair_type] / evaluated_pairs[pair_type])
            if evaluated_pairs[pair_type]
            else None
        )
    summary["scientific_scope"] = {
        "manual_reviews_are_independent_metrological_ground_truth": False,
        "manual_reference_uncertainty_reported_separately": True,
        "ordered_endpoints_required": True,
        "blinded_review_fraction": (
            float(np.mean([review.blinded_to_method_output for review in prepared_reviews]))
            if prepared_reviews
            else None
        ),
    }
    return MappingProxyType(summary)


@dataclass(frozen=True, slots=True)
class FrameEvidenceAssignment:
    frame_key: FrameKey
    evidence_use: EvidenceUse

    def __post_init__(self) -> None:
        object.__setattr__(self, "evidence_use", EvidenceUse(self.evidence_use))


class EvidenceLeakageError(ValueError):
    """Raised when held-out evidence influenced tracker development."""


def enforce_held_out_isolation(
    assignments: Iterable[FrameEvidenceAssignment],
) -> Mapping[str, Any]:
    """Reject frames used both for held-out evaluation and method development."""

    grouped: dict[tuple[str, str, str, int], set[EvidenceUse]] = defaultdict(set)
    for assignment in assignments:
        grouped[assignment.frame_key.canonical()].add(assignment.evidence_use)
    leaked = {
        key: sorted(use.value for use in uses)
        for key, uses in grouped.items()
        if EvidenceUse.HELD_OUT_VALIDATION in uses and len(uses) > 1
    }
    if leaked:
        first_key = sorted(leaked)[0]
        raise EvidenceLeakageError(
            f"held-out frame {first_key} also has development use(s): {', '.join(leaked[first_key])}"
        )
    counts = Counter(use.value for uses in grouped.values() for use in uses)
    payload = [
        {"frame_key": key, "uses": sorted(use.value for use in uses)} for key, uses in sorted(grouped.items())
    ]
    return MappingProxyType(
        {
            "unique_frames": len(grouped),
            "counts_by_use": dict(sorted(counts.items())),
            "partition_sha256": _canonical_digest(payload),
            "held_out_isolated": True,
        }
    )


def validate_schedule_partition(
    schedule: AnnotationSchedule,
    assignments: Iterable[FrameEvidenceAssignment],
) -> Mapping[str, Any]:
    prepared = tuple(assignments)
    audit = enforce_held_out_isolation(prepared)
    held_out = {
        row.frame_key.canonical() for row in prepared if row.evidence_use is EvidenceUse.HELD_OUT_VALIDATION
    }
    scheduled = {row.frame_key.canonical() for row in schedule.entries}
    missing = sorted(scheduled - held_out)
    if missing:
        raise EvidenceLeakageError(f"scheduled validation frame is not declared held out: {missing[0]}")
    return audit


@dataclass(frozen=True, slots=True)
class EvaluationObservation:
    """One holder/frame record for operational and coordinate metrics."""

    frame_key: FrameKey
    pts: int
    presentation_time_s: float
    sensor_id: str
    reference_visibility: ReferenceVisibility
    prediction_valid: bool
    output_class: OutputEvidenceClass
    evidence_use: EvidenceUse = EvidenceUse.HELD_OUT_VALIDATION
    reference_lower_xy: tuple[float, float] | None = None
    reference_upper_xy: tuple[float, float] | None = None
    predicted_lower_xy: tuple[float, float] | None = None
    predicted_upper_xy: tuple[float, float] | None = None
    reference_center_xy: tuple[float, float] | None = None
    predicted_center_xy: tuple[float, float] | None = None
    predicted_identity: str | None = None
    missing_run_length_before: int = 0
    missing_run_duration_before_s: float | None = None
    prediction_confidence: float | None = None
    correction_phase: CorrectionPhase = CorrectionPhase.UNSPECIFIED
    reference_slot_id: str = ""
    reference_reviewer_id: str = ""
    reference_session_id: str = ""
    reference_repeat_index: int | None = None
    reference_observation_sha256: str = ""
    reference_coordinate_evidence: str = "unreported"
    reference_stratum: str = "unreported"
    prediction_observation_source: str = "unreported"

    def __post_init__(self) -> None:
        if not self.sensor_id.strip() or self.missing_run_length_before < 0:
            raise ValueError("observation requires a sensor and non-negative missing-run length")
        if not isinstance(self.pts, int):
            raise TypeError("observation must preserve integer PTS")
        if not np.isfinite(self.presentation_time_s) or self.presentation_time_s < 0.0:
            raise ValueError("observation presentation time must be finite and non-negative")
        visibility = ReferenceVisibility(self.reference_visibility)
        output_class = OutputEvidenceClass(self.output_class)
        evidence_use = EvidenceUse(self.evidence_use)
        correction_phase = CorrectionPhase(self.correction_phase)
        reviewer_identity = (
            self.reference_reviewer_id.strip(),
            self.reference_session_id.strip(),
            self.reference_repeat_index,
        )
        if any(value not in {"", None} for value in reviewer_identity) and (
            not reviewer_identity[0]
            or not reviewer_identity[1]
            or reviewer_identity[2] is None
            or int(reviewer_identity[2]) < 0
        ):
            raise ValueError("reference reviewer identity must be complete or entirely omitted")
        if self.reference_observation_sha256:
            _sha256(
                self.reference_observation_sha256,
                label="reference observation SHA-256",
            )
        if not self.prediction_observation_source.strip():
            raise ValueError("prediction observation source cannot be empty")
        if self.missing_run_duration_before_s is not None and (
            not np.isfinite(self.missing_run_duration_before_s) or self.missing_run_duration_before_s < 0.0
        ):
            raise ValueError("missing-run duration must be non-negative and finite")
        if self.missing_run_length_before == 0 and self.missing_run_duration_before_s not in {
            None,
            0.0,
        }:
            raise ValueError("missing-run duration cannot be positive when no missing frames precede output")
        if self.prediction_confidence is not None and (
            not np.isfinite(self.prediction_confidence) or not 0.0 <= self.prediction_confidence <= 1.0
        ):
            raise ValueError("prediction confidence must lie between zero and one")
        reference_lower = _point(self.reference_lower_xy, label="reference lower endpoint")
        reference_upper = _point(self.reference_upper_xy, label="reference upper endpoint")
        predicted_lower = _point(self.predicted_lower_xy, label="predicted lower endpoint")
        predicted_upper = _point(self.predicted_upper_xy, label="predicted upper endpoint")
        reference_center = _point(self.reference_center_xy, label="reference sensing centre")
        predicted_center = _point(self.predicted_center_xy, label="predicted sensing centre")
        if visibility is ReferenceVisibility.VISIBLE and (
            reference_lower is None or reference_upper is None or reference_center is None
        ):
            raise ValueError("visible reference requires edge endpoints and sensing centre")
        if visibility is not ReferenceVisibility.VISIBLE and any(
            value is not None for value in (reference_lower, reference_upper, reference_center)
        ):
            raise ValueError("non-visible reference cannot contain invented coordinates")
        if self.prediction_valid and (
            predicted_lower is None or predicted_upper is None or predicted_center is None
        ):
            raise ValueError("valid prediction requires edge endpoints and sensing centre")
        if not self.prediction_valid and any(
            value is not None for value in (predicted_lower, predicted_upper, predicted_center)
        ):
            raise ValueError("invalid prediction cannot contain invented coordinates")
        if self.prediction_valid == (output_class is OutputEvidenceClass.MISSING):
            raise ValueError("output evidence class must agree with prediction missingness")
        object.__setattr__(self, "sensor_id", self.sensor_id.strip())
        object.__setattr__(self, "reference_visibility", visibility)
        object.__setattr__(self, "output_class", output_class)
        object.__setattr__(self, "evidence_use", evidence_use)
        object.__setattr__(self, "correction_phase", correction_phase)
        if reviewer_identity[2] is not None:
            object.__setattr__(self, "reference_reviewer_id", reviewer_identity[0])
            object.__setattr__(self, "reference_session_id", reviewer_identity[1])
            object.__setattr__(self, "reference_repeat_index", int(reviewer_identity[2]))
        if self.reference_observation_sha256:
            object.__setattr__(
                self,
                "reference_observation_sha256",
                self.reference_observation_sha256.lower(),
            )
        object.__setattr__(
            self,
            "prediction_observation_source",
            self.prediction_observation_source.strip(),
        )
        for name, value in (
            ("reference_lower_xy", reference_lower),
            ("reference_upper_xy", reference_upper),
            ("predicted_lower_xy", predicted_lower),
            ("predicted_upper_xy", predicted_upper),
            ("reference_center_xy", reference_center),
            ("predicted_center_xy", predicted_center),
        ):
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class ManualCorrectionActivity:
    """Operational correction count without exposing held-out frames to correction."""

    method_id: str
    series_id: str
    trial_id: str
    corrections: int
    analyzed_duration_s: float
    held_out_frames_used_for_correction: bool = False
    uses_imu_agreement: bool = False

    def __post_init__(self) -> None:
        if not self.method_id.strip() or not self.series_id.strip() or not self.trial_id.strip():
            raise ValueError("manual-correction activity requires method, series, and trial identifiers")
        if self.corrections < 0:
            raise ValueError("manual-correction count cannot be negative")
        if not np.isfinite(self.analyzed_duration_s) or self.analyzed_duration_s <= 0.0:
            raise ValueError("manual-correction analyzed duration must be positive and finite")
        if self.held_out_frames_used_for_correction:
            raise EvidenceLeakageError("held-out frames cannot be used for reviewed correction")
        if self.uses_imu_agreement:
            raise ValueError("IMU agreement cannot direct manual video corrections")


@dataclass(frozen=True, slots=True)
class ResourceUsage:
    method_id: str
    series_id: str
    trial_id: str
    processed_frames: int
    runtime_s: float
    peak_rss_mb: float
    peak_vram_mb: float | None = None
    correction_phase: CorrectionPhase = CorrectionPhase.UNSPECIFIED

    def __post_init__(self) -> None:
        if not self.method_id.strip() or self.processed_frames < 1:
            raise ValueError("resource record requires a method and at least one processed frame")
        values = [self.runtime_s, self.peak_rss_mb]
        if self.peak_vram_mb is not None:
            values.append(self.peak_vram_mb)
        if not np.isfinite(values).all() or any(value < 0.0 for value in values):
            raise ValueError("resource measurements must be non-negative finite values")
        object.__setattr__(self, "correction_phase", CorrectionPhase(self.correction_phase))


@dataclass(frozen=True, slots=True)
class CampaignEvaluationEvidence:
    """K2 output retaining every chosen reviewer record and all reviewer evidence."""

    observations: tuple[EvaluationObservation, ...]
    individual_reviews: tuple[AnnotationReview, ...]
    reviewer_uncertainty: Mapping[str, Any]
    tracking_identity: TrackingEvidenceIdentity
    locked_profile: LockedHolderGeometryProfile
    reference_rule: ReferenceSessionRule
    observation_source_rule: ObservationSourceRule
    protocol_sha256: str
    campaign_sha256: str
    campaign_payload_sha256: str
    schedule_sha256: str
    partition_sha256: str
    audit: Mapping[str, Any]

    def __post_init__(self) -> None:
        observations = tuple(self.observations)
        reviews = tuple(self.individual_reviews)
        if not observations or not reviews:
            raise ValueError("campaign evaluation evidence requires observations and reviews")
        for name in (
            "protocol_sha256",
            "campaign_sha256",
            "campaign_payload_sha256",
            "schedule_sha256",
            "partition_sha256",
        ):
            object.__setattr__(self, name, _sha256(getattr(self, name), label=name))
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "individual_reviews", reviews)
        object.__setattr__(
            self,
            "reviewer_uncertainty",
            MappingProxyType(dict(self.reviewer_uncertainty)),
        )
        object.__setattr__(self, "audit", MappingProxyType(dict(self.audit)))

    @property
    def evidence_sha256(self) -> str:
        return _canonical_digest(self.canonical_payload())

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.campaign_evaluation_evidence.v1",
            "protocol_sha256": self.protocol_sha256,
            "campaign_sha256": self.campaign_sha256,
            "campaign_payload_sha256": self.campaign_payload_sha256,
            "schedule_sha256": self.schedule_sha256,
            "partition_sha256": self.partition_sha256,
            "configuration_sha256": self.tracking_identity.configuration_sha256,
            "source_video_sha256": self.tracking_identity.source_video_sha256,
            "holder_profile_sha256": self.locked_profile.profile_sha256,
            "reference_rule_sha256": self.reference_rule.rule_sha256,
            "observation_source_rule_sha256": self.observation_source_rule.rule_sha256,
            "tracking_identity": self.tracking_identity,
            "locked_profile": self.locked_profile.to_dict(),
            "reference_rule": self.reference_rule.to_dict(),
            "observation_source_rule": self.observation_source_rule.to_dict(),
            "observations": self.observations,
            "individual_reviews": self.individual_reviews,
            "reviewer_uncertainty": self.reviewer_uncertainty,
            "audit": self.audit,
        }

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            self.canonical_payload()
            | {
                "evidence_sha256": self.evidence_sha256,
            }
        )


@dataclass(frozen=True, slots=True)
class ValidationEvidenceBindings:
    """Immutable K3 bindings to every input capable of changing the report."""

    protocol_sha256: str
    campaign_sha256: str
    campaign_payload_sha256: str
    schedule_sha256: str
    configuration_sha256: str
    source_video_sha256: str
    holder_profile_sha256: str
    reference_rule_sha256: str
    observation_source_rule_sha256: str
    partition_sha256: str
    adapter_evidence_sha256: str
    resource_usage_sha256: str
    manual_corrections_sha256: str
    series_id: str = ""
    trial_id: str = ""

    def __post_init__(self) -> None:
        for name in (
            "protocol_sha256",
            "campaign_sha256",
            "campaign_payload_sha256",
            "schedule_sha256",
            "configuration_sha256",
            "source_video_sha256",
            "holder_profile_sha256",
            "reference_rule_sha256",
            "observation_source_rule_sha256",
            "partition_sha256",
            "adapter_evidence_sha256",
            "resource_usage_sha256",
            "manual_corrections_sha256",
        ):
            object.__setattr__(self, name, _sha256(getattr(self, name), label=name))
        series_id = self.series_id.strip().upper()
        trial_id = self.trial_id.strip()
        if bool(series_id) != bool(trial_id):
            raise ValueError("validation bindings must declare series and trial together")
        object.__setattr__(self, "series_id", series_id)
        object.__setattr__(self, "trial_id", trial_id)

    @classmethod
    def from_campaign_evidence(
        cls,
        evidence: CampaignEvaluationEvidence,
        *,
        resources: Sequence[ResourceUsage],
        manual_corrections: Sequence[ManualCorrectionActivity],
    ) -> ValidationEvidenceBindings:
        return cls(
            protocol_sha256=evidence.protocol_sha256,
            campaign_sha256=evidence.campaign_sha256,
            campaign_payload_sha256=evidence.campaign_payload_sha256,
            schedule_sha256=evidence.schedule_sha256,
            configuration_sha256=evidence.tracking_identity.configuration_sha256,
            source_video_sha256=evidence.tracking_identity.source_video_sha256,
            holder_profile_sha256=evidence.locked_profile.profile_sha256,
            reference_rule_sha256=evidence.reference_rule.rule_sha256,
            observation_source_rule_sha256=evidence.observation_source_rule.rule_sha256,
            partition_sha256=evidence.partition_sha256,
            adapter_evidence_sha256=evidence.evidence_sha256,
            resource_usage_sha256=_canonical_digest(tuple(resources)),
            manual_corrections_sha256=_canonical_digest(tuple(manual_corrections)),
            series_id=evidence.tracking_identity.series_id,
            trial_id=evidence.tracking_identity.trial_id,
        )


@dataclass(frozen=True, slots=True)
class ValidationMetricsReport:
    summary: Mapping[str, Any]
    definitions: Mapping[str, str]
    scientific_scope: Mapping[str, Any]
    evidence_bindings: ValidationEvidenceBindings | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "summary", MappingProxyType(dict(self.summary)))
        object.__setattr__(self, "definitions", MappingProxyType(dict(self.definitions)))
        object.__setattr__(
            self,
            "scientific_scope",
            MappingProxyType(dict(self.scientific_scope)),
        )

    @property
    def evidence_sha256(self) -> str:
        return _canonical_digest(self.canonical_payload())

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.validation_metrics_report.v2",
            "summary": self.summary,
            "definitions": self.definitions,
            "scientific_scope": self.scientific_scope,
            "evidence_bindings": self.evidence_bindings,
        }

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(
            self.canonical_payload()
            | {
                "evidence_sha256": self.evidence_sha256,
            }
        )


def build_campaign_evaluation_evidence(
    result: TrackingResult,
    campaign: AnnotationCampaign,
    *,
    tracking_identity: TrackingEvidenceIdentity,
    locked_profile: LockedHolderGeometryProfile,
    reference_rule: ReferenceSessionRule,
    observation_source_rule: ObservationSourceRule,
    development_assignments: Iterable[FrameEvidenceAssignment] = (),
) -> CampaignEvaluationEvidence:
    """Join a completed manual campaign to raw tracking without hidden adjudication."""

    from cervical_imu_lab.video.annotation_campaign import (
        CampaignObservationStatus,
        CoordinateEvidence,
    )

    audit = campaign.audit()
    if not audit.ready_for_analysis:
        raise ValueError("annotation campaign is incomplete: " + "; ".join(audit.blockers))
    if campaign.protocol_sha256 != _sha256(
        campaign.protocol_sha256,
        label="campaign protocol SHA-256",
    ):
        raise ValueError("campaign protocol binding is invalid")
    if result.profile != locked_profile.profile:
        raise ValueError("tracking result holder profile differs from the locked K2 profile")
    if result.sensor_ids != campaign.sensor_ids or result.sensor_ids != locked_profile.profile.sensor_ids:
        raise ValueError("tracking, campaign, and locked-profile sensor identity/order must match")
    if len(tracking_identity.presentation_pts) != result.frame_count:
        raise ValueError("tracking integer PTS count differs from the tracking result")

    trial_slots = tuple(
        slot
        for slot in campaign.slots
        if slot.frame_key.series_id == tracking_identity.series_id
        and slot.frame_key.trial_id == tracking_identity.trial_id
    )
    if not trial_slots:
        raise ValueError("annotation campaign contains no slots for the tracked trial")
    if any(
        slot.frame_key.source_video_sha256 != tracking_identity.source_video_sha256
        or slot.source_video_name != tracking_identity.source_video_name
        for slot in trial_slots
    ):
        raise ValueError("campaign and tracking source-video identities differ")
    if any(slot.evidence_use is not EvidenceUse.HELD_OUT_VALIDATION for slot in trial_slots):
        raise EvidenceLeakageError("campaign trial contains a non-held-out evaluation slot")

    # A reviewed tracker keyframe at the same image frame is not, by itself,
    # proof that the blinded K2 coordinates were consumed.  Require an exact,
    # complete list of reference-observation identities and reject equality to
    # any retained K2 revision.  This preserves legitimate independently drawn
    # keyframes while making actual reference reuse auditable and fatal.
    sources = (
        np.asarray(result.observation_source, dtype=np.str_)
        if result.observation_source is not None
        else np.asarray((), dtype=np.str_)
    )
    reviewed_sources_present = any(
        _is_reviewed_tracking_source(str(source)) for source in np.unique(sources)
    )
    correction_evidence = result.metadata.get("stage_k_correction_evidence", {})
    if reviewed_sources_present:
        if not isinstance(correction_evidence, Mapping) or (
            correction_evidence.get("reference_observation_hash_list_complete") is not True
        ):
            raise EvidenceLeakageError(
                "reviewed tracking sources lack a complete correction-reference identity list"
            )
        declared_hashes = correction_evidence.get(
            "correction_reference_observation_sha256", ()
        )
        if not isinstance(declared_hashes, list | tuple):
            raise EvidenceLeakageError("correction-reference identity list is invalid")
        try:
            correction_reference_hashes = {
                _sha256(str(value), label="correction reference-observation SHA-256")
                for value in declared_hashes
            }
        except (TypeError, ValueError) as exc:
            raise EvidenceLeakageError("correction-reference identity list is invalid") from exc
        retained_k2_hashes = {
            revision.observation_sha256
            for slot in trial_slots
            for revision in slot.revisions
        }
        if correction_reference_hashes.intersection(retained_k2_hashes):
            raise EvidenceLeakageError(
                "a reviewed tracker correction consumed a retained K2 observation"
            )

    frame_rows = {int(frame): row for row, frame in enumerate(result.frame_indices)}
    unique_frame_assignments = {
        slot.frame_key.canonical(): FrameEvidenceAssignment(
            slot.frame_key,
            EvidenceUse.HELD_OUT_VALIDATION,
        )
        for slot in trial_slots
    }
    partition_audit = enforce_held_out_isolation(
        (*unique_frame_assignments.values(), *tuple(development_assignments))
    )

    all_reviews = tuple(
        review
        for review in campaign.to_annotation_reviews()
        if review.frame_key.series_id == tracking_identity.series_id
        and review.frame_key.trial_id == tracking_identity.trial_id
    )
    if not all_reviews:
        raise ValueError("tracked trial has no completed campaign reviews")
    reviewer_summary = reviewer_uncertainty_summary(
        all_reviews,
        holder_profile=locked_profile.profile,
    )

    def selected(slot: Any) -> bool:
        if reference_rule.mode is ReferenceSelectionMode.ALL_INDIVIDUAL_SESSIONS:
            return True
        session = slot.reviewer_session
        return (
            session.reviewer_id == reference_rule.reviewer_id
            and session.session_id == reference_rule.session_id
            and session.repeat_index == reference_rule.repeat_index
        )

    selected_slots = tuple(slot for slot in trial_slots if selected(slot))
    expected_cells = {(slot.frame_key.canonical(), slot.sensor_id) for slot in trial_slots}
    selected_cells = Counter((slot.frame_key.canonical(), slot.sensor_id) for slot in selected_slots)
    if reference_rule.mode is ReferenceSelectionMode.NAMED_SESSION and (
        set(selected_cells) != expected_cells or any(count != 1 for count in selected_cells.values())
    ):
        raise ValueError("named reference session does not cover every scheduled frame and sensor")

    visibility_map = {
        CampaignObservationStatus.VISIBLE: ReferenceVisibility.VISIBLE,
        CampaignObservationStatus.OCCLUDED: ReferenceVisibility.FULLY_OCCLUDED,
        CampaignObservationStatus.AMBIGUOUS: ReferenceVisibility.AMBIGUOUS,
    }

    # Identity swaps cannot be evaluated by copying the nominal tracker column
    # label: that would make the metric structurally zero.  On frames where all
    # holders are directly visible and all tracker outputs are valid, solve a
    # one-to-one image-space assignment independently for each retained reviewer
    # session.  This assignment is evaluation evidence only; it never changes or
    # repairs the tracked trajectory.  Partially observed frames remain identity-
    # unevaluable instead of forcing a plausible label.
    identity_by_slot: dict[str, str] = {}
    slots_by_review_frame: dict[tuple[Any, ...], list[Any]] = defaultdict(list)
    for slot in selected_slots:
        session = slot.reviewer_session
        key = (
            slot.frame_key.canonical(),
            session.reviewer_id,
            session.session_id,
            session.repeat_index,
        )
        slots_by_review_frame[key].append(slot)
    expected_sensor_set = set(result.sensor_ids)
    for slots_for_frame in slots_by_review_frame.values():
        if not slots_for_frame:
            continue
        frame_index = slots_for_frame[0].frame_key.frame_index
        row = frame_rows.get(frame_index)
        if row is None or not bool(np.all(result.valid[row])):
            continue
        reference_centers: dict[str, tuple[float, float]] = {}
        slots_by_sensor: dict[str, Any] = {}
        for slot in slots_for_frame:
            observation = slot.current_observation
            if (
                observation is None
                or observation.status is not CampaignObservationStatus.VISIBLE
                or observation.coordinate_evidence is not CoordinateEvidence.DIRECT_MANUAL_IMAGE
            ):
                continue
            reference_edge = HolderEdge(
                sensor_id=slot.sensor_id,
                lower_xy=observation.lower_xy,
                upper_xy=observation.upper_xy,
                frame_index=frame_index,
            )
            reference_centers[slot.sensor_id] = edge_to_pose(reference_edge, locked_profile.profile).center_xy
            slots_by_sensor[slot.sensor_id] = slot
        if set(reference_centers) != expected_sensor_set:
            continue
        predicted = np.asarray(result.centers_xy[row], dtype=np.float64)
        if predicted.shape != (len(result.sensor_ids), 2) or not np.isfinite(predicted).all():
            continue
        reference = np.asarray(
            [reference_centers[sensor_id] for sensor_id in result.sensor_ids],
            dtype=np.float64,
        )
        cost = np.linalg.norm(predicted[:, None, :] - reference[None, :, :], axis=2)
        predicted_rows, reference_columns = linear_sum_assignment(cost)
        for predicted_row, reference_column in zip(
            predicted_rows.tolist(), reference_columns.tolist(), strict=True
        ):
            nominal_sensor = result.sensor_ids[predicted_row]
            slot = slots_by_sensor[nominal_sensor]
            identity_by_slot[slot.slot_id] = result.sensor_ids[reference_column]

    output: list[EvaluationObservation] = []
    source_counts: Counter[str] = Counter()
    for slot in selected_slots:
        observation = slot.current_observation
        if observation is None:
            raise ValueError("completed campaign slot unexpectedly lacks an observation")
        frame_index = slot.frame_key.frame_index
        if frame_index not in frame_rows:
            raise ValueError(f"held-out frame {frame_index} is absent from the tracking result")
        row = frame_rows[frame_index]
        if int(tracking_identity.presentation_pts[row]) != slot.pts:
            raise ValueError(f"tracking/campaign integer PTS mismatch at frame {frame_index}")
        if not np.isclose(
            float(result.timestamps_s[row]),
            slot.presentation_time_s,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(f"tracking/campaign presentation-time mismatch at frame {frame_index}")
        column = result.sensor_index(slot.sensor_id)
        valid = bool(result.valid[row, column])
        if result.observation_source is None:
            raise ValueError("K2 tracking result requires explicit observation-source labels")
        prediction_source = str(result.observation_source[row, column]).strip()
        source_counts[prediction_source] += 1
        output_class = observation_source_rule.classify(prediction_source, valid=valid)
        reference_visibility = visibility_map[observation.status]
        reference_lower = observation.lower_xy
        reference_upper = observation.upper_xy
        reference_center = None
        if observation.status is CampaignObservationStatus.VISIBLE:
            if observation.coordinate_evidence is not CoordinateEvidence.DIRECT_MANUAL_IMAGE:
                raise ValueError("visible campaign coordinates are not direct manual image evidence")
            reference_edge = HolderEdge(
                sensor_id=slot.sensor_id,
                lower_xy=observation.lower_xy,
                upper_xy=observation.upper_xy,
                frame_index=frame_index,
            )
            reference_center = edge_to_pose(reference_edge, locked_profile.profile).center_xy
        predicted_lower = predicted_upper = predicted_center = None
        if valid:
            predicted_lower = tuple(float(value) for value in result.endpoints_xy[row, column, 0])
            predicted_upper = tuple(float(value) for value in result.endpoints_xy[row, column, 1])
            predicted_center = tuple(float(value) for value in result.centers_xy[row, column])
        missing_frames, missing_duration = _preceding_missing_run(result, row, column)
        session = slot.reviewer_session
        output.append(
            EvaluationObservation(
                frame_key=slot.frame_key,
                pts=slot.pts,
                presentation_time_s=slot.presentation_time_s,
                sensor_id=slot.sensor_id,
                reference_visibility=reference_visibility,
                prediction_valid=valid,
                output_class=output_class,
                evidence_use=slot.evidence_use,
                reference_lower_xy=reference_lower,
                reference_upper_xy=reference_upper,
                predicted_lower_xy=predicted_lower,
                predicted_upper_xy=predicted_upper,
                reference_center_xy=reference_center,
                predicted_center_xy=predicted_center,
                predicted_identity=identity_by_slot.get(slot.slot_id) if valid else None,
                missing_run_length_before=missing_frames,
                missing_run_duration_before_s=missing_duration,
                prediction_confidence=float(result.confidence[row, column]),
                correction_phase=tracking_identity.correction_phase,
                reference_slot_id=slot.slot_id,
                reference_reviewer_id=session.reviewer_id,
                reference_session_id=session.session_id,
                reference_repeat_index=session.repeat_index,
                reference_observation_sha256=observation.observation_sha256,
                reference_coordinate_evidence=observation.coordinate_evidence.value,
                reference_stratum=slot.stratum.value,
                prediction_observation_source=prediction_source,
            )
        )

    campaign_export = campaign.export()
    evidence_audit = {
        "campaign_ready_for_analysis": True,
        "exact_source_hash_verified": True,
        "exact_frame_index_verified": True,
        "exact_integer_pts_verified": True,
        "exact_presentation_time_verified": True,
        "exact_sensor_identity_and_order_verified": True,
        "held_out_isolation": partition_audit,
        "individual_reviewer_observations_retained": len(all_reviews),
        "selected_reference_observations": len(output),
        "coordinate_averaging_used": False,
        "observation_source_counts": dict(sorted(source_counts.items())),
        "identity_assignment": {
            "method": "full-visibility one-to-one minimum-distance assignment",
            "trajectory_modified": False,
            "partially_observed_frames_forced": False,
            "evaluable_observations": len(identity_by_slot),
        },
        "missing_coordinates_filled": False,
        "imu_used_for_reference_or_adjudication": False,
    }
    return CampaignEvaluationEvidence(
        observations=tuple(output),
        individual_reviews=all_reviews,
        reviewer_uncertainty=reviewer_summary,
        tracking_identity=tracking_identity,
        locked_profile=locked_profile,
        reference_rule=reference_rule,
        observation_source_rule=observation_source_rule,
        protocol_sha256=campaign.protocol_sha256,
        campaign_sha256=campaign.campaign_sha256,
        campaign_payload_sha256=campaign_export.payload_sha256,
        schedule_sha256=campaign.schedule_sha256,
        partition_sha256=str(partition_audit["partition_sha256"]),
        audit=evidence_audit,
    )


def _is_reviewed_tracking_source(source: str) -> bool:
    prepared = source.strip().lower().replace("-", "_")
    return any(
        token in prepared
        for token in (
            "reviewed_keyframe",
            "investigator_reviewed",
            "initial_keyframe",
            "manual_keyframe",
            "manual_correction",
        )
    )


def _preceding_missing_run(
    result: TrackingResult,
    sample_index: int,
    sensor_index: int,
) -> tuple[int, float | None]:
    cursor = sample_index - 1
    count = 0
    while cursor >= 0:
        if int(result.frame_indices[cursor + 1]) != int(result.frame_indices[cursor]) + 1:
            break
        if result.valid[cursor, sensor_index]:
            break
        count += 1
        cursor -= 1
    if count == 0:
        return 0, None
    first_missing = sample_index - count
    duration = float(result.timestamps_s[sample_index] - result.timestamps_s[first_missing])
    return count, duration


def _longest_contiguous_run(
    observations: Sequence[EvaluationObservation],
    *,
    predicate: Any,
) -> Mapping[str, int | float | None]:
    """Return the longest source-frame-adjacent run; sparse held-out gaps never bridge."""

    grouped: dict[tuple[str, str, str, CorrectionPhase], list[EvaluationObservation]] = defaultdict(list)
    for row in observations:
        grouped[
            (
                row.frame_key.series_id,
                row.frame_key.trial_id,
                row.sensor_id,
                row.correction_phase,
            )
        ].append(row)
    longest_frames = 0
    longest_span_s: float | None = None
    run_frames = 0
    run_start_time = 0.0
    run_stop_time = 0.0
    previous_index: int | None = None

    def close_run() -> None:
        nonlocal longest_frames, longest_span_s, run_frames
        if run_frames > longest_frames:
            longest_frames = run_frames
            longest_span_s = float(run_stop_time - run_start_time)
        elif run_frames == longest_frames and run_frames > 0:
            candidate = float(run_stop_time - run_start_time)
            longest_span_s = candidate if longest_span_s is None else max(longest_span_s, candidate)
        run_frames = 0

    for rows in grouped.values():
        previous_index = None
        run_frames = 0
        for row in sorted(rows, key=lambda item: item.frame_key.frame_index):
            selected = bool(predicate(row))
            adjacent = previous_index is not None and row.frame_key.frame_index == previous_index + 1
            if selected:
                if not adjacent or run_frames == 0:
                    close_run()
                    run_frames = 1
                    run_start_time = row.presentation_time_s
                else:
                    run_frames += 1
                run_stop_time = row.presentation_time_s
            else:
                close_run()
            previous_index = row.frame_key.frame_index
        close_run()
    return MappingProxyType(
        {
            "frames": longest_frames,
            "sample_span_s": longest_span_s,
            "requires_adjacent_source_frames": True,
        }
    )


def _confidence_calibration(
    observations: Sequence[EvaluationObservation],
    *,
    success_threshold_px: float,
    bin_count: int,
) -> Mapping[str, Any]:
    if not np.isfinite(success_threshold_px) or success_threshold_px < 0.0:
        raise ValueError("confidence success threshold must be non-negative and finite")
    if bin_count < 2:
        raise ValueError("confidence calibration requires at least two bins")
    confidences: list[float] = []
    targets: list[float] = []
    excluded_partial_or_ambiguous = 0
    excluded_missing_confidence = 0
    for row in observations:
        if row.reference_visibility in {
            ReferenceVisibility.PARTIALLY_OCCLUDED,
            ReferenceVisibility.AMBIGUOUS,
        }:
            excluded_partial_or_ambiguous += 1
            continue
        if row.prediction_confidence is None:
            excluded_missing_confidence += 1
            continue
        successful_pose = False
        if row.reference_visibility is ReferenceVisibility.VISIBLE and row.prediction_valid:
            center_error = float(
                np.linalg.norm(np.asarray(row.predicted_center_xy) - np.asarray(row.reference_center_xy))
            )
            successful_pose = center_error <= success_threshold_px
        confidences.append(float(row.prediction_confidence))
        targets.append(float(successful_pose))
    confidence_array = np.asarray(confidences, dtype=np.float64)
    target_array = np.asarray(targets, dtype=np.float64)
    if confidence_array.size == 0:
        return MappingProxyType(
            {
                "n": 0,
                "brier_score": None,
                "expected_calibration_error": None,
                "mean_confidence": None,
                "observed_success_fraction": None,
                "success_threshold_px": success_threshold_px,
                "bins": (),
                "excluded_partial_or_ambiguous": excluded_partial_or_ambiguous,
                "excluded_missing_confidence": excluded_missing_confidence,
            }
        )
    bin_indices = np.minimum((confidence_array * bin_count).astype(int), bin_count - 1)
    bin_rows: list[Mapping[str, Any]] = []
    ece = 0.0
    for index in range(bin_count):
        selected = bin_indices == index
        count = int(np.count_nonzero(selected))
        if count:
            mean_confidence = float(np.mean(confidence_array[selected]))
            success_fraction = float(np.mean(target_array[selected]))
            ece += count / confidence_array.size * abs(mean_confidence - success_fraction)
        else:
            mean_confidence = None
            success_fraction = None
        bin_rows.append(
            MappingProxyType(
                {
                    "lower": index / bin_count,
                    "upper": (index + 1) / bin_count,
                    "count": count,
                    "mean_confidence": mean_confidence,
                    "observed_success_fraction": success_fraction,
                }
            )
        )
    return MappingProxyType(
        {
            "n": int(confidence_array.size),
            "brier_score": float(np.mean(np.square(confidence_array - target_array))),
            "expected_calibration_error": float(ece),
            "mean_confidence": float(np.mean(confidence_array)),
            "observed_success_fraction": float(np.mean(target_array)),
            "success_threshold_px": success_threshold_px,
            "bins": tuple(bin_rows),
            "excluded_partial_or_ambiguous": excluded_partial_or_ambiguous,
            "excluded_missing_confidence": excluded_missing_confidence,
        }
    )


def _correction_phase_metrics(
    observations: Sequence[EvaluationObservation],
) -> Mapping[str, Mapping[str, Any]]:
    output: dict[str, Mapping[str, Any]] = {}
    for phase in CorrectionPhase:
        rows = [row for row in observations if row.correction_phase is phase]
        if not rows:
            continue
        visible = [row for row in rows if row.reference_visibility is ReferenceVisibility.VISIBLE]
        valid = [row for row in visible if row.prediction_valid]
        center_errors = [
            float(np.linalg.norm(np.asarray(row.predicted_center_xy) - np.asarray(row.reference_center_xy)))
            for row in valid
        ]
        angle_errors = [
            _angle_difference_deg(
                np.asarray((row.reference_lower_xy, row.reference_upper_xy), dtype=np.float64),
                np.asarray((row.predicted_lower_xy, row.predicted_upper_xy), dtype=np.float64),
            )
            for row in valid
        ]
        output[phase.value] = MappingProxyType(
            {
                "holder_frames": len(rows),
                "visible_holder_frames": len(visible),
                "missing_visible_holder_frames": len(visible) - len(valid),
                "missing_data_fraction": (
                    float((len(visible) - len(valid)) / len(visible)) if visible else None
                ),
                "sensing_center_disagreement_px": _distribution(center_errors),
                "holder_angle_disagreement_deg": _distribution(angle_errors),
            }
        )
    return MappingProxyType(output)


def _paired_correction_metrics(
    observations: Sequence[EvaluationObservation],
) -> Mapping[str, Any]:
    grouped: dict[tuple[Any, ...], dict[CorrectionPhase, EvaluationObservation]] = defaultdict(dict)
    for row in observations:
        if row.correction_phase is CorrectionPhase.UNSPECIFIED:
            continue
        # Pair within one exact retained reviewer observation.  Frame/sensor
        # alone is ambiguous whenever ALL_INDIVIDUAL_SESSIONS retains two
        # raters or repeat annotations for the same image evidence.
        key = (
            row.frame_key.canonical(),
            row.sensor_id,
            row.reference_slot_id,
            row.reference_reviewer_id,
            row.reference_session_id,
            row.reference_repeat_index,
            row.reference_observation_sha256,
        )
        if row.correction_phase in grouped[key]:
            raise ValueError("duplicate correction-phase observation for one held-out frame/holder")
        grouped[key][row.correction_phase] = row
    center_reductions: list[float] = []
    angle_reductions: list[float] = []
    recovered = 0
    newly_missing = 0
    paired = 0
    coordinate_pairs = 0
    for phases in grouped.values():
        before = phases.get(CorrectionPhase.BEFORE_CORRECTION)
        after = phases.get(CorrectionPhase.AFTER_CORRECTION)
        if before is None or after is None:
            continue
        paired += 1
        if not before.prediction_valid and after.prediction_valid:
            recovered += 1
        if before.prediction_valid and not after.prediction_valid:
            newly_missing += 1
        if (
            before.reference_visibility is not ReferenceVisibility.VISIBLE
            or after.reference_visibility is not ReferenceVisibility.VISIBLE
            or not before.prediction_valid
            or not after.prediction_valid
        ):
            continue
        coordinate_pairs += 1
        reference_points = np.asarray(
            (before.reference_lower_xy, before.reference_upper_xy), dtype=np.float64
        )
        before_points = np.asarray((before.predicted_lower_xy, before.predicted_upper_xy), dtype=np.float64)
        after_points = np.asarray((after.predicted_lower_xy, after.predicted_upper_xy), dtype=np.float64)
        before_center_error = float(
            np.linalg.norm(np.asarray(before.predicted_center_xy) - np.asarray(before.reference_center_xy))
        )
        after_center_error = float(
            np.linalg.norm(np.asarray(after.predicted_center_xy) - np.asarray(after.reference_center_xy))
        )
        center_reductions.append(before_center_error - after_center_error)
        angle_reductions.append(
            _angle_difference_deg(reference_points, before_points)
            - _angle_difference_deg(reference_points, after_points)
        )
    return MappingProxyType(
        {
            "paired_holder_frames": paired,
            "paired_coordinate_holder_frames": coordinate_pairs,
            "missing_before_recovered_after": recovered,
            "valid_before_missing_after": newly_missing,
            "sensing_center_error_reduction_px": _distribution(center_reductions),
            "holder_angle_error_reduction_deg": _distribution(angle_reductions),
            "positive_reduction_means_improvement": True,
        }
    )


def compute_validation_metrics(
    observations: Iterable[EvaluationObservation],
    *,
    resources: Iterable[ResourceUsage] = (),
    reviewer_uncertainty: Mapping[str, Any] | None = None,
    manual_corrections: Iterable[ManualCorrectionActivity] = (),
    confidence_success_threshold_px: float = 2.0,
    confidence_bin_count: int = 10,
    evidence_bindings: ValidationEvidenceBindings | None = None,
) -> ValidationMetricsReport:
    """Compute held-out video disagreement and operational failure metrics."""

    rows = tuple(observations)
    if not rows:
        raise ValueError("validation metrics require at least one observation")
    non_held_out = [row for row in rows if row.evidence_use is not EvidenceUse.HELD_OUT_VALIDATION]
    if non_held_out:
        raise EvidenceLeakageError("validation metrics may only consume held-out observations")

    point_errors: list[float] = []
    edge_errors: list[float] = []
    angle_errors: list[float] = []
    center_errors: list[float] = []
    reacquisition_errors: list[float] = []
    reacquisition_delay_frames: list[float] = []
    reacquisition_delay_s: list[float] = []
    identity_swaps = 0
    identity_evaluable = 0
    visible_expected = 0
    visible_detected = 0
    visible_missing = 0
    occluded_expected = 0
    occluded_correctly_missing = 0
    false_continuity = 0
    visibility_excluded_partial_or_ambiguous = 0
    residuals: dict[tuple[str, str, str], list[tuple[float, np.ndarray]]] = defaultdict(list)
    coverage = Counter(row.output_class.value for row in rows)

    for row in rows:
        reference_visible = row.reference_visibility is ReferenceVisibility.VISIBLE
        if reference_visible:
            visible_expected += 1
            if not row.prediction_valid:
                visible_missing += 1
                continue
            visible_detected += 1
            reference_points = np.asarray((row.reference_lower_xy, row.reference_upper_xy), dtype=np.float64)
            predicted_points = np.asarray((row.predicted_lower_xy, row.predicted_upper_xy), dtype=np.float64)
            endpoint_errors = np.linalg.norm(predicted_points - reference_points, axis=1)
            point_errors.extend(endpoint_errors.tolist())
            edge_errors.append(float(np.sqrt(np.mean(np.square(endpoint_errors)))))
            angle_errors.append(_angle_difference_deg(reference_points, predicted_points))
            center_error_vector = np.asarray(row.predicted_center_xy) - np.asarray(row.reference_center_xy)
            center_error = float(np.linalg.norm(center_error_vector))
            center_errors.append(center_error)
            residuals[(row.frame_key.series_id, row.frame_key.trial_id, row.sensor_id)].append(
                (row.presentation_time_s, center_error_vector)
            )
            if row.missing_run_length_before > 0:
                reacquisition_errors.append(center_error)
                reacquisition_delay_frames.append(float(row.missing_run_length_before))
                if row.missing_run_duration_before_s is not None:
                    reacquisition_delay_s.append(float(row.missing_run_duration_before_s))
            if row.predicted_identity is not None:
                identity_evaluable += 1
                identity_swaps += int(row.predicted_identity != row.sensor_id)
        elif row.reference_visibility in {
            ReferenceVisibility.FULLY_OCCLUDED,
            ReferenceVisibility.OUT_OF_FRAME,
        }:
            occluded_expected += 1
            false_continuity += int(row.prediction_valid)
            occluded_correctly_missing += int(not row.prediction_valid)
        else:
            visibility_excluded_partial_or_ambiguous += 1

    drift_values: list[float] = []
    drift_rates: list[float] = []
    for residual_rows in residuals.values():
        ordered = sorted(residual_rows, key=lambda item: item[0])
        if len(ordered) < 2:
            continue
        duration = ordered[-1][0] - ordered[0][0]
        if duration <= 0.0:
            continue
        drift = float(np.linalg.norm(ordered[-1][1] - ordered[0][1]))
        drift_values.append(drift)
        drift_rates.append(drift / duration)

    resource_rows = tuple(resources)
    runtime_values = [row.runtime_s for row in resource_rows]
    rss_values = [row.peak_rss_mb for row in resource_rows]
    vram_values = [row.peak_vram_mb for row in resource_rows if row.peak_vram_mb is not None]
    fps_values = [row.processed_frames / row.runtime_s for row in resource_rows if row.runtime_s > 0.0]
    resource_by_phase: dict[str, Mapping[str, Any]] = {}
    for phase in CorrectionPhase:
        phase_resources = [row for row in resource_rows if row.correction_phase is phase]
        if not phase_resources:
            continue
        resource_by_phase[phase.value] = MappingProxyType(
            {
                "runtime_s": _distribution(row.runtime_s for row in phase_resources),
                "processing_rate_frames_per_s": _distribution(
                    row.processed_frames / row.runtime_s for row in phase_resources if row.runtime_s > 0.0
                ),
                "peak_rss_mb": _distribution(row.peak_rss_mb for row in phase_resources),
                "peak_vram_mb": _distribution(
                    row.peak_vram_mb for row in phase_resources if row.peak_vram_mb is not None
                ),
            }
        )
    correction_rows = tuple(manual_corrections)
    corrections_by_method: dict[str, Mapping[str, Any]] = {}
    grouped_corrections: dict[str, list[ManualCorrectionActivity]] = defaultdict(list)
    for correction in correction_rows:
        grouped_corrections[correction.method_id].append(correction)
    for method_id, method_rows in sorted(grouped_corrections.items()):
        count = sum(row.corrections for row in method_rows)
        duration = sum(row.analyzed_duration_s for row in method_rows)
        corrections_by_method[method_id] = MappingProxyType(
            {
                "corrections": count,
                "analyzed_duration_s": duration,
                "manual_corrections_per_min": float(60.0 * count / duration),
            }
        )
    correction_count = sum(row.corrections for row in correction_rows)
    correction_duration = sum(row.analyzed_duration_s for row in correction_rows)
    longest_missing = _longest_contiguous_run(
        rows,
        predicate=lambda row: (
            row.reference_visibility is ReferenceVisibility.VISIBLE and not row.prediction_valid
        ),
    )
    longest_false_continuity = _longest_contiguous_run(
        rows,
        predicate=lambda row: (
            row.reference_visibility in {ReferenceVisibility.FULLY_OCCLUDED, ReferenceVisibility.OUT_OF_FRAME}
            and row.prediction_valid
        ),
    )
    total = len(rows)
    summary: dict[str, Any] = {
        "point_disagreement_px": _distribution(point_errors),
        "edge_rms_endpoint_disagreement_px": _distribution(edge_errors),
        "holder_angle_disagreement_deg": _distribution(angle_errors),
        "sensing_center_disagreement_px": _distribution(center_errors),
        "center_residual_drift_px": _distribution(drift_values),
        "center_residual_drift_rate_px_per_s": _distribution(drift_rates),
        "visible_reference_holder_frames": visible_expected,
        "missing_visible_holder_frames": visible_missing,
        "missing_data_fraction": float(visible_missing / visible_expected) if visible_expected else None,
        "visibility_sensitivity": (float(visible_detected / visible_expected) if visible_expected else None),
        "visibility_specificity": (
            float(occluded_correctly_missing / occluded_expected) if occluded_expected else None
        ),
        "visibility_excluded_partial_or_ambiguous_holder_frames": (visibility_excluded_partial_or_ambiguous),
        "longest_missing_run": longest_missing,
        "reacquisition_events": len(reacquisition_errors),
        "reacquisition_sensing_center_disagreement_px": _distribution(reacquisition_errors),
        "reacquisition_delay_frames": _distribution(reacquisition_delay_frames),
        "reacquisition_delay_s": _distribution(reacquisition_delay_s),
        "identity_swaps": identity_swaps,
        "identity_evaluable_holder_frames": identity_evaluable,
        "identity_swap_fraction": (
            float(identity_swaps / identity_evaluable) if identity_evaluable else None
        ),
        "occluded_or_out_of_frame_holder_frames": occluded_expected,
        "false_continuity_holder_frames": false_continuity,
        "false_continuity_fraction": (
            float(false_continuity / occluded_expected) if occluded_expected else None
        ),
        "longest_false_continuity_run": longest_false_continuity,
        "coverage": {
            evidence_class.value: {
                "count": int(coverage[evidence_class.value]),
                "fraction": float(coverage[evidence_class.value] / total),
            }
            for evidence_class in OutputEvidenceClass
        },
        "runtime_s": _distribution(runtime_values),
        "processing_rate_frames_per_s": _distribution(fps_values),
        "peak_rss_mb": _distribution(rss_values),
        "peak_vram_mb": _distribution(vram_values),
        "resource_usage_by_correction_phase": MappingProxyType(resource_by_phase),
        "manual_corrections": {
            "corrections": correction_count,
            "analyzed_duration_s": correction_duration,
            "manual_corrections_per_min": (
                float(60.0 * correction_count / correction_duration) if correction_duration > 0.0 else None
            ),
            "by_method": MappingProxyType(corrections_by_method),
        },
        "confidence_calibration": _confidence_calibration(
            rows,
            success_threshold_px=confidence_success_threshold_px,
            bin_count=confidence_bin_count,
        ),
        "before_after_correction": {
            "by_phase": _correction_phase_metrics(rows),
            "paired": _paired_correction_metrics(rows),
        },
        "reviewer_disagreement": dict(reviewer_uncertainty or {}),
    }
    definitions = {
        "point_disagreement_px": "Euclidean error of each ordered rear-edge endpoint.",
        "edge_rms_endpoint_disagreement_px": (
            "Root-mean-square of the two ordered endpoint errors for one holder/frame."
        ),
        "holder_angle_disagreement_deg": (
            "Wrapped absolute angle disagreement of the ordered holder edge; its RMSE is reported."
        ),
        "sensing_center_disagreement_px": ("Euclidean disagreement of geometry-derived sensing centres."),
        "center_residual_drift_px": (
            "Magnitude of change in the signed predicted-minus-reference centre residual "
            "between first and last held-out observations per trial/holder."
        ),
        "missing_data_fraction": "Missing predictions divided by visible held-out holder/frames.",
        "visibility_sensitivity": "Valid outputs divided by reviewed visible held-out holder/frames.",
        "visibility_specificity": (
            "Missing outputs divided by reviewed fully occluded or out-of-frame holder/frames; "
            "partial occlusion and ambiguity are excluded."
        ),
        "longest_missing_run": (
            "Longest run of missing visible outputs over adjacent source frames, never bridged "
            "across sparse held-out frame gaps."
        ),
        "reacquisition_sensing_center_disagreement_px": (
            "Centre disagreement on the first valid output after an explicitly recorded missing run."
        ),
        "reacquisition_delay_frames": (
            "Explicit number of missing source frames preceding each first valid reacquired output."
        ),
        "reacquisition_delay_s": (
            "Explicit source-timestamp duration of the missing interval when supplied by the tracker."
        ),
        "identity_swap_fraction": "Wrong predicted holder identities among evaluable visible outputs.",
        "false_continuity_fraction": (
            "Valid reported poses during reviewed occlusion or out-of-frame intervals."
        ),
        "longest_false_continuity_run": (
            "Longest adjacent-source-frame run of reported poses during full occlusion/out-of-frame."
        ),
        "coverage": "Separate measured, assisted, model-only, and missing output fractions.",
        "manual_corrections": (
            "Explicit reviewed corrections per analyzed minute; held-out frames are prohibited inputs."
        ),
        "confidence_calibration": (
            "Brier score and equal-width reliability bins for confidence versus a prespecified "
            "visible-pose centre-error success threshold."
        ),
        "before_after_correction": (
            "Scientifically labelled held-out runs before and after corrections learned exclusively "
            "outside the held-out partition; positive paired error reduction means improvement."
        ),
    }
    scientific_scope = {
        "evaluation_partition": EvidenceUse.HELD_OUT_VALIDATION.value,
        "manual_video_reference_is_independent_metrological_ground_truth": False,
        "accuracy_claim_permitted": False,
        "imu_agreement_used_for_method_selection": False,
        "missingness_is_not_coordinate_error": True,
        "frame_level_observations_are_not_independent_participants": True,
        "confidence_success_threshold_px": confidence_success_threshold_px,
        "confidence_success_threshold_is_not_selected_by_imu": True,
        "manual_correction_records_use_held_out_frames": False,
        "before_after_runs_remain_held_out_evaluations": True,
        "missing_observations_preserved": True,
        "interpolation_counted_as_measurement": False,
        "false_continuity_across_occlusion_reported": True,
    }
    return ValidationMetricsReport(
        summary=MappingProxyType(summary),
        definitions=MappingProxyType(definitions),
        scientific_scope=MappingProxyType(scientific_scope),
        evidence_bindings=evidence_bindings,
    )


def compute_campaign_validation_metrics(
    evidence: CampaignEvaluationEvidence,
    *,
    resources: Iterable[ResourceUsage] = (),
    manual_corrections: Iterable[ManualCorrectionActivity] = (),
    confidence_success_threshold_px: float = 2.0,
    confidence_bin_count: int = 10,
) -> ValidationMetricsReport:
    """Compute a canonically bound K3 report from one K2 evidence bundle."""

    resource_rows = tuple(resources)
    correction_rows = tuple(manual_corrections)
    bindings = ValidationEvidenceBindings.from_campaign_evidence(
        evidence,
        resources=resource_rows,
        manual_corrections=correction_rows,
    )
    report = compute_validation_metrics(
        evidence.observations,
        resources=resource_rows,
        reviewer_uncertainty=evidence.reviewer_uncertainty,
        manual_corrections=correction_rows,
        confidence_success_threshold_px=confidence_success_threshold_px,
        confidence_bin_count=confidence_bin_count,
        evidence_bindings=bindings,
    )
    scope = dict(report.scientific_scope)
    scope.update(
        {
            "reference_rule": evidence.reference_rule.mode.value,
            "individual_reviewer_observations_retained": True,
            "reviewer_coordinates_averaged": False,
            "campaign_evidence_sha256": evidence.evidence_sha256,
            "observation_source_labels_retained": True,
        }
    )
    return ValidationMetricsReport(
        summary=report.summary,
        definitions=report.definitions,
        scientific_scope=scope,
        evidence_bindings=bindings,
    )


def export_validation_metrics_report(
    report: ValidationMetricsReport,
    destination: str | Path,
) -> Path:
    """Write canonical JSON without pickling or non-finite numeric tokens."""

    path = Path(destination)
    if path.suffix.lower() != ".json":
        path = path / "validation_metrics_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        json.dumps(
            report.to_dict(),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    )
    return path


@dataclass(frozen=True, slots=True)
class ValidationMetricsCapstoneEntry:
    """One native K3 report labelled by its predeclared held-out trial."""

    trial_id: str
    report: ValidationMetricsReport

    def __post_init__(self) -> None:
        trial_id = self.trial_id.strip()
        if not trial_id:
            raise ValueError("capstone tracker entry requires a held-out trial id")
        if self.report.evidence_bindings is None:
            raise ValueError("capstone tracker entry requires canonically bound native evidence")
        if self.report.evidence_bindings.trial_id != trial_id:
            raise ValueError("capstone tracker trial id differs from its native K3 binding")
        scope = self.report.scientific_scope
        if (
            scope.get("evaluation_partition") != EvidenceUse.HELD_OUT_VALIDATION.value
            or scope.get("imu_agreement_used_for_method_selection") is not False
            or scope.get("manual_video_reference_is_independent_metrological_ground_truth") is not False
            or scope.get("frame_level_observations_are_not_independent_participants") is not True
        ):
            raise ValueError("native tracker report violates held-out scientific safeguards")
        object.__setattr__(self, "trial_id", trial_id)

    @property
    def configuration_sha256(self) -> str:
        assert self.report.evidence_bindings is not None
        return self.report.evidence_bindings.configuration_sha256


@dataclass(frozen=True, slots=True)
class ValidationMetricsCapstoneArtifact:
    """Strict TRACKER_METRICS artifact retaining every native K3 report."""

    payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        prepared = _jsonable(self.payload)
        if prepared.get("schema") != "cervical_imu_lab.validation_metrics_report.v1":
            raise ValueError("tracker capstone artifact has an unsupported schema")
        declared = prepared.get("report_sha256")
        canonical = {key: value for key, value in prepared.items() if key != "report_sha256"}
        if declared != _canonical_digest(canonical):
            raise ValueError("tracker capstone report hash does not bind its payload")
        object.__setattr__(self, "payload", MappingProxyType(prepared))

    @property
    def report_sha256(self) -> str:
        return str(self.payload["report_sha256"])

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(self.payload)


def _required_sha(value: str, *, label: str) -> str:
    return _sha256(value, label=label)


def build_validation_metrics_capstone_artifact(
    entries: Sequence[ValidationMetricsCapstoneEntry],
    *,
    protocol_sha256: str,
    partition_manifest_sha256: str,
    configuration_matrix_sha256: str,
    campaign_sha256: str,
    campaign_payload_sha256: str,
    schedule_sha256: str,
    expected_held_out_trial_ids: Sequence[str],
    expected_configuration_sha256: Sequence[str],
) -> ValidationMetricsCapstoneArtifact:
    """Aggregate exact held-out K3 reports; observed manifests are always derived."""

    prepared = tuple(entries)
    if not prepared:
        raise ValueError("tracker capstone aggregate requires native K3 reports")
    expected_trials = tuple(sorted(str(value).strip() for value in expected_held_out_trial_ids))
    if (
        not expected_trials
        or any(not value for value in expected_trials)
        or len(expected_trials) != len(set(expected_trials))
    ):
        raise ValueError("predeclared held-out trial manifest must be unique and non-empty")
    observed_trials = tuple(sorted({entry.trial_id for entry in prepared}))
    if observed_trials != expected_trials:
        raise EvidenceLeakageError(
            "native K3 reports do not exactly cover the predeclared held-out trial manifest"
        )
    expected_configurations = tuple(
        sorted(
            {
                _required_sha(value, label="expected tracker configuration")
                for value in expected_configuration_sha256
            }
        )
    )
    if not expected_configurations:
        raise ValueError("predeclared tracker configuration manifest cannot be empty")
    observed_configurations = tuple(sorted({entry.configuration_sha256 for entry in prepared}))
    if observed_configurations != expected_configurations:
        raise ValueError("native K3 reports do not cover the predeclared configuration manifest")
    entry_keys = tuple((entry.trial_id, entry.configuration_sha256) for entry in prepared)
    if len(entry_keys) != len(set(entry_keys)):
        raise ValueError("tracker capstone aggregate contains duplicate trial/configuration reports")
    expected_entry_keys = {
        (trial_id, configuration_sha256)
        for trial_id in expected_trials
        for configuration_sha256 in expected_configurations
    }
    if set(entry_keys) != expected_entry_keys:
        raise ValueError("native K3 reports do not cover every held-out trial/configuration combination")

    common = {
        "protocol_sha256": _required_sha(protocol_sha256, label="protocol"),
        "partition_manifest_sha256": _required_sha(
            partition_manifest_sha256,
            label="partition manifest",
        ),
        "campaign_sha256": _required_sha(campaign_sha256, label="campaign"),
        "campaign_payload_sha256": _required_sha(
            campaign_payload_sha256,
            label="campaign payload",
        ),
        "schedule_sha256": _required_sha(schedule_sha256, label="schedule"),
    }
    configuration_matrix = _required_sha(
        configuration_matrix_sha256,
        label="configuration matrix",
    )
    for entry in prepared:
        bindings = entry.report.evidence_bindings
        assert bindings is not None
        binding_attributes = {
            "partition_manifest_sha256": "partition_sha256",
        }
        for name, expected in common.items():
            if getattr(bindings, binding_attributes.get(name, name)) != expected:
                raise ValueError(f"native K3 {entry.trial_id} report has a {name} mismatch")
        scope = entry.report.scientific_scope
        if (
            scope.get("missing_observations_preserved") is not True
            or scope.get("interpolation_counted_as_measurement") is not False
            or scope.get("false_continuity_across_occlusion_reported") is not True
        ):
            raise ValueError("native K3 report lacks the required missingness contract")

    visible_total = sum(int(entry.report.summary["visible_reference_holder_frames"]) for entry in prepared)
    missing_total = sum(int(entry.report.summary["missing_visible_holder_frames"]) for entry in prepared)
    if visible_total <= 0:
        raise ValueError("tracker capstone aggregate contains no visible held-out observations")
    occluded_total = sum(
        int(entry.report.summary["occluded_or_out_of_frame_holder_frames"]) for entry in prepared
    )
    false_continuity_total = sum(
        int(entry.report.summary["false_continuity_holder_frames"]) for entry in prepared
    )
    identity_evaluable = sum(
        int(entry.report.summary["identity_evaluable_holder_frames"]) for entry in prepared
    )
    identity_swaps = sum(int(entry.report.summary["identity_swaps"]) for entry in prepared)
    native_reports = [
        {
            "trial_id": entry.trial_id,
            "configuration_sha256": entry.configuration_sha256,
            "native_report_sha256": entry.report.evidence_sha256,
            "native_report": entry.report.to_dict(),
        }
        for entry in sorted(prepared, key=lambda row: (row.trial_id, row.configuration_sha256))
    ]
    payload: dict[str, Any] = {
        "schema": "cervical_imu_lab.validation_metrics_report.v1",
        **common,
        "configuration_matrix_sha256": configuration_matrix,
        "expected_trial_ids": list(expected_trials),
        "observed_trial_ids": list(observed_trials),
        "expected_configuration_sha256": list(expected_configurations),
        "observed_configuration_sha256": list(observed_configurations),
        "complete": True,
        "summary": {
            "missing_data_fraction": float(missing_total / visible_total),
            "visible_reference_holder_frames": visible_total,
            "missing_visible_holder_frames": missing_total,
            "false_continuity_fraction": (
                float(false_continuity_total / occluded_total) if occluded_total else None
            ),
            "identity_swap_fraction": (
                float(identity_swaps / identity_evaluable) if identity_evaluable else None
            ),
            "native_report_count": len(native_reports),
            "non_poolable_distributions_remain_in_native_reports": True,
        },
        "missingness": {
            "missing_observations_preserved": True,
            "interpolation_counted_as_measurement": False,
            "false_continuity_across_occlusion_reported": True,
        },
        "native_reports": native_reports,
        "scientific_scope": {
            "evaluation_partition": EvidenceUse.HELD_OUT_VALIDATION.value,
            "imu_agreement_used_for_method_selection": False,
            "manual_video_reference_is_independent_metrological_ground_truth": False,
            "frame_level_observations_are_not_independent_participants": True,
            "trial_manifest_is_protocol_held_out_subset": True,
            "distributional_statistics_are_not_reconstructed_from_summaries": True,
        },
    }
    payload["report_sha256"] = _canonical_digest(payload)
    return ValidationMetricsCapstoneArtifact(payload)


def export_validation_metrics_capstone_artifact(
    artifact: ValidationMetricsCapstoneArtifact,
    destination: str | Path,
) -> Path:
    path = Path(destination)
    if path.suffix.lower() != ".json":
        path = path / "tracker_metrics_capstone.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            artifact.to_dict(),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


@dataclass(frozen=True, slots=True)
class GoNoGoCriteria:
    """Thresholds that must be locked before any candidate method is tuned."""

    protocol_id: str
    locked_at_utc: datetime
    max_point_median_px: float
    max_point_p95_px: float
    max_center_median_px: float
    max_missing_data_fraction: float
    max_reacquisition_p95_px: float
    max_identity_swap_fraction: float
    max_false_continuity_fraction: float
    min_measured_coverage_fraction: float
    max_runtime_median_s: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.protocol_id.strip():
            raise ValueError("go/no-go protocol identifier is required")
        _aware_datetime(self.locked_at_utc, label="criteria lock time")
        values = (
            self.max_point_median_px,
            self.max_point_p95_px,
            self.max_center_median_px,
            self.max_missing_data_fraction,
            self.max_reacquisition_p95_px,
            self.max_identity_swap_fraction,
            self.max_false_continuity_fraction,
            self.min_measured_coverage_fraction,
        )
        if not np.isfinite(values).all() or any(value < 0.0 for value in values):
            raise ValueError("go/no-go thresholds must be non-negative finite values")
        for value in (
            self.max_missing_data_fraction,
            self.max_identity_swap_fraction,
            self.max_false_continuity_fraction,
            self.min_measured_coverage_fraction,
        ):
            if value > 1.0:
                raise ValueError("fraction thresholds must lie between zero and one")
        if self.max_runtime_median_s is not None and (
            not math.isfinite(self.max_runtime_median_s) or self.max_runtime_median_s < 0.0
        ):
            raise ValueError("optional runtime threshold must be non-negative and finite")

    @property
    def criteria_sha256(self) -> str:
        payload = asdict(self)
        payload["locked_at_utc"] = self.locked_at_utc.isoformat()
        return _canonical_digest(payload)


@dataclass(frozen=True, slots=True)
class MethodSelectionPlan:
    """Scientific guard for selecting a video method from held-out video evidence."""

    plan_id: str
    candidate_method_ids: tuple[str, ...]
    criteria_sha256: str
    criteria_locked_at_utc: datetime
    tuning_started_at_utc: datetime
    selection_metric: str = "held_out_manual_video_disagreement"
    evidence_use: EvidenceUse = EvidenceUse.HELD_OUT_VALIDATION
    uses_imu_agreement: bool = False

    def __post_init__(self) -> None:
        methods = tuple(method.strip() for method in self.candidate_method_ids)
        if not self.plan_id.strip() or len(methods) < 2 or any(not method for method in methods):
            raise ValueError("selection plan requires an identifier and at least two methods")
        if len(methods) != len(set(methods)):
            raise ValueError("candidate method identifiers must be unique")
        if not _SHA256_PATTERN.fullmatch(self.criteria_sha256.lower()):
            raise ValueError("selection plan requires the locked criteria SHA-256")
        locked = _aware_datetime(self.criteria_locked_at_utc, label="criteria lock time")
        started = _aware_datetime(self.tuning_started_at_utc, label="tuning start time")
        if locked >= started:
            raise ValueError("go/no-go criteria must be locked before tuning starts")
        if EvidenceUse(self.evidence_use) is not EvidenceUse.HELD_OUT_VALIDATION:
            raise EvidenceLeakageError("method selection must use held-out video evidence")
        if self.uses_imu_agreement:
            raise ValueError("IMU agreement cannot select a video-processing or tracking method")
        if "imu" in self.selection_metric.casefold():
            raise ValueError("method-selection metric cannot be an IMU agreement measure")
        object.__setattr__(self, "candidate_method_ids", methods)
        object.__setattr__(self, "criteria_sha256", self.criteria_sha256.lower())
        object.__setattr__(self, "evidence_use", EvidenceUse(self.evidence_use))


@dataclass(frozen=True, slots=True)
class GoNoGoReport:
    passed: bool
    checks: Mapping[str, Mapping[str, Any]]
    criteria_sha256: str
    scientific_scope: Mapping[str, Any] = field(default_factory=dict)


def _metric_value(summary: Mapping[str, Any], key: str, statistic: str | None = None) -> float | None:
    value: Any = summary[key]
    if statistic is not None:
        value = value[statistic]
    return None if value is None else float(value)


def evaluate_go_no_go(
    metrics: ValidationMetricsReport,
    criteria: GoNoGoCriteria,
    selection_plan: MethodSelectionPlan,
) -> GoNoGoReport:
    """Evaluate only the criteria cryptographically bound before tuning."""

    if selection_plan.criteria_sha256 != criteria.criteria_sha256:
        raise ValueError("selection plan is not bound to the supplied pre-registered criteria")
    if selection_plan.criteria_locked_at_utc != criteria.locked_at_utc:
        raise ValueError("selection plan and criteria disagree about the pre-tuning lock time")
    summary = metrics.summary
    definitions: tuple[tuple[str, float | None, str, float], ...] = (
        (
            "point_median_px",
            _metric_value(summary, "point_disagreement_px", "median"),
            "maximum",
            criteria.max_point_median_px,
        ),
        (
            "point_p95_px",
            _metric_value(summary, "point_disagreement_px", "p95"),
            "maximum",
            criteria.max_point_p95_px,
        ),
        (
            "center_median_px",
            _metric_value(summary, "sensing_center_disagreement_px", "median"),
            "maximum",
            criteria.max_center_median_px,
        ),
        (
            "missing_data_fraction",
            _metric_value(summary, "missing_data_fraction"),
            "maximum",
            criteria.max_missing_data_fraction,
        ),
        (
            "reacquisition_p95_px",
            _metric_value(summary, "reacquisition_sensing_center_disagreement_px", "p95"),
            "maximum",
            criteria.max_reacquisition_p95_px,
        ),
        (
            "identity_swap_fraction",
            _metric_value(summary, "identity_swap_fraction"),
            "maximum",
            criteria.max_identity_swap_fraction,
        ),
        (
            "false_continuity_fraction",
            _metric_value(summary, "false_continuity_fraction"),
            "maximum",
            criteria.max_false_continuity_fraction,
        ),
        (
            "measured_coverage_fraction",
            float(summary["coverage"][OutputEvidenceClass.MEASURED.value]["fraction"]),
            "minimum",
            criteria.min_measured_coverage_fraction,
        ),
    )
    checks: dict[str, Mapping[str, Any]] = {}
    for name, observed, rule, threshold in definitions:
        passed = observed is not None and (
            observed <= threshold if rule == "maximum" else observed >= threshold
        )
        checks[name] = MappingProxyType(
            {
                "observed": observed,
                "rule": rule,
                "threshold": threshold,
                "passed": bool(passed),
            }
        )
    if criteria.max_runtime_median_s is not None:
        observed = _metric_value(summary, "runtime_s", "median")
        checks["runtime_median_s"] = MappingProxyType(
            {
                "observed": observed,
                "rule": "maximum",
                "threshold": criteria.max_runtime_median_s,
                "passed": bool(observed is not None and observed <= criteria.max_runtime_median_s),
            }
        )
    passed = all(bool(check["passed"]) for check in checks.values())
    return GoNoGoReport(
        passed=passed,
        checks=MappingProxyType(checks),
        criteria_sha256=criteria.criteria_sha256,
        scientific_scope=MappingProxyType(
            {
                "selection_evidence": selection_plan.evidence_use.value,
                "selection_metric": selection_plan.selection_metric,
                "imu_agreement_used_for_selection": False,
                "accuracy_claim_permitted": False,
            }
        ),
    )


@dataclass(frozen=True, slots=True)
class GoNoGoCapstoneEntry:
    """One candidate's native locked-check result and execution configuration."""

    candidate_id: str
    trial_id: str
    configuration_sha256: str
    report: GoNoGoReport
    tracker_metrics_report: ValidationMetricsReport

    def __post_init__(self) -> None:
        candidate = self.candidate_id.strip()
        trial_id = self.trial_id.strip()
        if not candidate or not trial_id:
            raise ValueError("acceptance entry requires candidate and held-out trial ids")
        object.__setattr__(self, "candidate_id", candidate)
        object.__setattr__(self, "trial_id", trial_id)
        object.__setattr__(
            self,
            "configuration_sha256",
            _sha256(self.configuration_sha256, label="candidate configuration"),
        )
        bindings = self.tracker_metrics_report.evidence_bindings
        if bindings is None:
            raise ValueError("acceptance entry requires bound native tracker metrics")
        if bindings.configuration_sha256 != self.configuration_sha256:
            raise ValueError("acceptance candidate and tracker-metrics configurations differ")
        if bindings.trial_id != trial_id:
            raise ValueError("acceptance trial differs from its native tracker-metrics binding")
        scope = self.tracker_metrics_report.scientific_scope
        if (
            scope.get("evaluation_partition") != EvidenceUse.HELD_OUT_VALIDATION.value
            or scope.get("imu_agreement_used_for_method_selection") is not False
        ):
            raise ValueError("acceptance source metrics are not held-out video-only evidence")


@dataclass(frozen=True, slots=True)
class GoNoGoCapstoneArtifact:
    """Strict ACCEPTANCE_REPORT artifact derived solely from native locked checks."""

    payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        prepared = _jsonable(self.payload)
        if prepared.get("schema") != "cervical_imu_lab.go_no_go_report.v1":
            raise ValueError("acceptance capstone artifact has an unsupported schema")
        declared = prepared.get("report_sha256")
        canonical = {key: value for key, value in prepared.items() if key != "report_sha256"}
        if declared != _canonical_digest(canonical):
            raise ValueError("acceptance report hash does not bind its payload")
        object.__setattr__(self, "payload", MappingProxyType(prepared))

    @property
    def report_sha256(self) -> str:
        return str(self.payload["report_sha256"])

    def to_dict(self) -> dict[str, Any]:
        return _jsonable(self.payload)


def _locked_check_outcome(check: Mapping[str, Any]) -> bool:
    observed = check.get("observed")
    threshold = check.get("threshold")
    rule = check.get("rule")
    if observed is None or threshold is None:
        return False
    comparisons = {
        "maximum": float(observed) <= float(threshold),
        "<=": float(observed) <= float(threshold),
        "<": float(observed) < float(threshold),
        "minimum": float(observed) >= float(threshold),
        ">=": float(observed) >= float(threshold),
        ">": float(observed) > float(threshold),
    }
    return comparisons.get(str(rule), False)


def _go_no_go_source_value(metrics: ValidationMetricsReport, check_id: str) -> float | None:
    summary = metrics.summary
    routes: Mapping[str, tuple[str, str | None]] = {
        "point_median_px": ("point_disagreement_px", "median"),
        "point_p95_px": ("point_disagreement_px", "p95"),
        "center_median_px": ("sensing_center_disagreement_px", "median"),
        "missing_data_fraction": ("missing_data_fraction", None),
        "reacquisition_p95_px": (
            "reacquisition_sensing_center_disagreement_px",
            "p95",
        ),
        "identity_swap_fraction": ("identity_swap_fraction", None),
        "false_continuity_fraction": ("false_continuity_fraction", None),
        "runtime_median_s": ("runtime_s", "median"),
    }
    if check_id == "measured_coverage_fraction":
        value = summary["coverage"][OutputEvidenceClass.MEASURED.value]["fraction"]
    else:
        if check_id not in routes:
            raise ValueError(f"acceptance check {check_id!r} has no native K3 metric route")
        metric, statistic = routes[check_id]
        value = summary[metric]
        if statistic is not None:
            value = value[statistic]
    return None if value is None else float(value)


def build_go_no_go_capstone_artifact(
    entries: Sequence[GoNoGoCapstoneEntry],
    *,
    selection_plan: MethodSelectionPlan,
    candidate_configuration_sha256: Mapping[str, str],
    expected_held_out_trial_ids: Sequence[str],
    protocol_sha256: str,
    partition_manifest_sha256: str,
    configuration_matrix_sha256: str,
    campaign_sha256: str,
    campaign_payload_sha256: str,
    schedule_sha256: str,
    criteria_document_sha256: str,
) -> GoNoGoCapstoneArtifact:
    """Build manifests and pass state from predeclared candidates and native checks only."""

    prepared = tuple(entries)
    expected_candidates = tuple(sorted(selection_plan.candidate_method_ids))
    declared_configuration_map = {
        str(candidate).strip(): _sha256(value, label="predeclared candidate configuration")
        for candidate, value in candidate_configuration_sha256.items()
    }
    if set(declared_configuration_map) != set(expected_candidates):
        raise ValueError("candidate configuration map must exactly cover the selection plan")
    observed_candidates = tuple(sorted({entry.candidate_id for entry in prepared}))
    if observed_candidates != expected_candidates:
        raise ValueError("native acceptance reports do not cover every predeclared candidate")
    expected_trials = tuple(sorted(str(value).strip() for value in expected_held_out_trial_ids))
    if (
        not expected_trials
        or any(not value for value in expected_trials)
        or len(expected_trials) != len(set(expected_trials))
    ):
        raise ValueError("acceptance requires a unique predeclared held-out trial manifest")
    entry_keys = tuple((entry.candidate_id, entry.trial_id) for entry in prepared)
    if len(entry_keys) != len(set(entry_keys)):
        raise ValueError("acceptance aggregate contains a duplicate candidate/trial report")
    expected_entry_keys = {
        (candidate_id, trial_id) for candidate_id in expected_candidates for trial_id in expected_trials
    }
    if set(entry_keys) != expected_entry_keys:
        raise ValueError("acceptance reports do not cover every candidate/held-out-trial pair")
    for entry in prepared:
        if entry.configuration_sha256 != declared_configuration_map[entry.candidate_id]:
            raise ValueError(f"candidate {entry.candidate_id} result uses an undeclared configuration")
        if entry.report.criteria_sha256 != selection_plan.criteria_sha256:
            raise ValueError("native acceptance report is not bound to the selection criteria")
        scope = entry.report.scientific_scope
        if (
            scope.get("selection_evidence") != EvidenceUse.HELD_OUT_VALIDATION.value
            or scope.get("imu_agreement_used_for_selection") is not False
            or scope.get("accuracy_claim_permitted") is not False
            or scope.get("selection_metric") != selection_plan.selection_metric
        ):
            raise ValueError("native acceptance report violates its selection plan")

    checks: dict[str, Any] = {}
    native_reports: list[dict[str, Any]] = []
    tracker_metrics_manifest: dict[str, dict[str, str]] = {
        candidate_id: {
            entry.trial_id: entry.tracker_metrics_report.evidence_sha256
            for entry in prepared
            if entry.candidate_id == candidate_id
        }
        for candidate_id in expected_candidates
    }
    tracker_metrics_sha256 = _canonical_digest(tracker_metrics_manifest)
    for entry in sorted(prepared, key=lambda row: (row.candidate_id, row.trial_id)):
        derived: list[bool] = []
        native_checks: dict[str, Any] = {}
        metrics_sha256 = entry.tracker_metrics_report.evidence_sha256
        bindings = entry.tracker_metrics_report.evidence_bindings
        assert bindings is not None
        bindings_sha256 = _canonical_digest(bindings)
        for check_id, native_check in sorted(entry.report.checks.items()):
            check = _jsonable(native_check)
            source_value = _go_no_go_source_value(entry.tracker_metrics_report, check_id)
            observed = check.get("observed")
            if source_value is None:
                if observed is not None:
                    raise ValueError(f"native {entry.candidate_id} check {check_id} invents an observation")
            elif observed is None or not math.isclose(
                float(observed),
                source_value,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(f"native {entry.candidate_id} check {check_id} differs from its K3 report")
            outcome = _locked_check_outcome(check)
            if check.get("passed") is not outcome:
                raise ValueError(f"native {entry.candidate_id} check {check_id} contradicts its threshold")
            derived.append(outcome)
            check["source_tracker_metrics_report_sha256"] = metrics_sha256
            check["source_evidence_bindings_sha256"] = bindings_sha256
            check["metric_evidence_sha256"] = tracker_metrics_sha256
            checks[f"{entry.candidate_id}::{entry.trial_id}::{check_id}"] = check
            native_checks[check_id] = check
        if not derived or entry.report.passed is not all(derived):
            raise ValueError(f"native {entry.candidate_id} pass state is not derived from its checks")
        native_reports.append(
            {
                "candidate_id": entry.candidate_id,
                "trial_id": entry.trial_id,
                "configuration_sha256": entry.configuration_sha256,
                "passed": entry.report.passed,
                "checks": native_checks,
                "criteria_sha256": entry.report.criteria_sha256,
                "scientific_scope": _jsonable(entry.report.scientific_scope),
                "tracker_metrics_report_sha256": metrics_sha256,
                "tracker_metrics_evidence_bindings_sha256": bindings_sha256,
                "tracker_metrics_report": entry.tracker_metrics_report.to_dict(),
            }
        )
    passed = all(bool(check["passed"]) for check in checks.values())
    expected_configurations = tuple(sorted(set(declared_configuration_map.values())))
    observed_configurations = tuple(sorted({entry.configuration_sha256 for entry in prepared}))
    payload: dict[str, Any] = {
        "schema": "cervical_imu_lab.go_no_go_report.v1",
        "protocol_sha256": _sha256(protocol_sha256, label="protocol"),
        "partition_manifest_sha256": _sha256(
            partition_manifest_sha256,
            label="partition manifest",
        ),
        "configuration_matrix_sha256": _sha256(
            configuration_matrix_sha256,
            label="configuration matrix",
        ),
        "campaign_sha256": _sha256(campaign_sha256, label="campaign"),
        "campaign_payload_sha256": _sha256(
            campaign_payload_sha256,
            label="campaign payload",
        ),
        "schedule_sha256": _sha256(schedule_sha256, label="schedule"),
        "criteria_sha256": _sha256(
            criteria_document_sha256,
            label="criteria document",
        ),
        "locked_criteria_sha256": selection_plan.criteria_sha256,
        "tracker_metrics_report_sha256": tracker_metrics_sha256,
        "tracker_metrics_report_manifest": tracker_metrics_manifest,
        "selection_plan": {
            "plan_id": selection_plan.plan_id,
            "candidate_method_ids": list(selection_plan.candidate_method_ids),
            "criteria_sha256": selection_plan.criteria_sha256,
            "criteria_locked_at_utc": selection_plan.criteria_locked_at_utc.isoformat(),
            "tuning_started_at_utc": selection_plan.tuning_started_at_utc.isoformat(),
            "selection_metric": selection_plan.selection_metric,
            "evidence_use": selection_plan.evidence_use.value,
            "uses_imu_agreement": selection_plan.uses_imu_agreement,
        },
        "expected_candidate_ids": list(expected_candidates),
        "observed_candidate_ids": list(observed_candidates),
        "expected_held_out_trial_ids": list(expected_trials),
        "observed_held_out_trial_ids": sorted({entry.trial_id for entry in prepared}),
        "expected_configuration_sha256": list(expected_configurations),
        "observed_configuration_sha256": list(observed_configurations),
        "complete": observed_candidates == expected_candidates,
        "passed": passed,
        "checks": checks,
        "native_reports": native_reports,
        "scientific_scope": {
            "selection_evidence": EvidenceUse.HELD_OUT_VALIDATION.value,
            "selection_metric": selection_plan.selection_metric,
            "imu_agreement_used_for_selection": False,
            "accuracy_claim_permitted": False,
            "pass_state_derived_from_locked_checks": True,
            "observed_manifests_derived_from_native_reports": True,
        },
    }
    payload["report_sha256"] = _canonical_digest(payload)
    return GoNoGoCapstoneArtifact(payload)


def export_go_no_go_capstone_artifact(
    artifact: GoNoGoCapstoneArtifact,
    destination: str | Path,
) -> Path:
    path = Path(destination)
    if path.suffix.lower() != ".json":
        path = path / "go_no_go_capstone.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            artifact.to_dict(),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


__all__ = [
    "AnnotationReview",
    "AnnotationSchedule",
    "AnnotationScheduleEntry",
    "CampaignEvaluationEvidence",
    "CorrectionPhase",
    "DEFAULT_STRATUM_COUNTS",
    "EvidenceLeakageError",
    "EvidenceUse",
    "EvaluationObservation",
    "FrameEvidenceAssignment",
    "FrameKey",
    "GoNoGoCriteria",
    "GoNoGoCapstoneArtifact",
    "GoNoGoCapstoneEntry",
    "GoNoGoReport",
    "LockedHolderGeometryProfile",
    "ManualCorrectionActivity",
    "MethodSelectionPlan",
    "MovFrameCandidate",
    "ObservationSourceRule",
    "OutputEvidenceClass",
    "ReferenceSelectionMode",
    "ReferenceSessionRule",
    "ReferenceVisibility",
    "ResourceUsage",
    "TrackingEvidenceIdentity",
    "ValidationEvidenceBindings",
    "ValidationMetricsCapstoneArtifact",
    "ValidationMetricsCapstoneEntry",
    "ValidationMetricsReport",
    "ValidationStratum",
    "build_mov_annotation_schedule",
    "make_annotation_schedule_contract",
    "build_campaign_evaluation_evidence",
    "build_go_no_go_capstone_artifact",
    "build_validation_metrics_capstone_artifact",
    "compute_campaign_validation_metrics",
    "compute_validation_metrics",
    "enforce_held_out_isolation",
    "evaluate_go_no_go",
    "export_validation_metrics_report",
    "export_go_no_go_capstone_artifact",
    "export_validation_metrics_capstone_artifact",
    "reviewer_uncertainty_summary",
    "validate_schedule_partition",
]
