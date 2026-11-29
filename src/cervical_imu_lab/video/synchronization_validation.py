"""Synchronization sensitivity ensembles for retrospective video/IMU review.

This module deliberately retains competing alignments.  Signal registration is
dependent on the compared waveform and is therefore not independent timing
validation.  Frame perturbations use actual presentation timestamps, missing
samples remain missing, and movement events that cannot be paired remain
explicitly unmatched.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import find_peaks

from .synchronization import (
    SynchronizationAnchor,
    SynchronizationModel,
    estimate_affine_alignment,
    fit_anchor_alignment,
    interpolate_visible,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
ParameterValue = str | float | int | bool | None


def _normalized_sha256(value: str, *, label: str) -> str:
    prepared = str(value).strip().lower()
    if len(prepared) != 64:
        raise ValueError(f"{label} requires a complete SHA-256 value")
    try:
        int(prepared, 16)
    except ValueError as exc:
        raise ValueError(f"{label} SHA-256 must be hexadecimal") from exc
    return prepared


def _json_compatible(value: Any) -> Any:
    """Return deterministic built-in scalars/containers for evidence serialization."""

    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_compatible(item) for item in value]
    return value


def _slug(value: str) -> str:
    output = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return output or "unnamed"


def _readonly(value: ArrayLike, *, dtype: Any) -> NDArray[Any]:
    array = np.asarray(value, dtype=dtype).copy()
    array.setflags(write=False)
    return array


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(
        _json_compatible(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _array_sha256(value: ArrayLike, *, dtype: str) -> str:
    """Hash an exact numeric array with explicit dtype and shape metadata."""

    array = np.ascontiguousarray(np.asarray(value, dtype=np.dtype(dtype)))
    header = json.dumps(
        {"dtype": array.dtype.str, "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return sha256(header + b"\0" + array.tobytes(order="C")).hexdigest()


@dataclass(frozen=True, slots=True)
class SynchronizationWindow:
    label: str
    imu_start_s: float
    imu_stop_s: float
    video_start_s: float
    video_stop_s: float

    def __post_init__(self) -> None:
        values = (self.imu_start_s, self.imu_stop_s, self.video_start_s, self.video_stop_s)
        if not self.label.strip() or not np.isfinite(values).all():
            raise ValueError("synchronization trim window needs a label and finite bounds")
        if self.imu_stop_s <= self.imu_start_s or self.video_stop_s <= self.video_start_s:
            raise ValueError("synchronization trim-window stops must follow starts")

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible({
            "label": self.label,
            "imu_start_s": self.imu_start_s,
            "imu_stop_s": self.imu_stop_s,
            "video_start_s": self.video_start_s,
            "video_stop_s": self.video_stop_s,
        })


@dataclass(frozen=True, slots=True)
class NeutralMarkerAlternative:
    label: str
    imu_time_s: float
    video_time_s: float
    uncertainty_s: float = 0.05
    source: str = "reviewed_neutral_marker"

    def __post_init__(self) -> None:
        if not self.label.strip() or not self.source.strip():
            raise ValueError("neutral-marker alternative needs a label and source")
        if not np.isfinite((self.imu_time_s, self.video_time_s)).all():
            raise ValueError("neutral-marker times must be finite")
        if not np.isfinite(self.uncertainty_s) or self.uncertainty_s <= 0.0:
            raise ValueError("neutral-marker uncertainty must be positive finite seconds")

    def as_anchor(self) -> SynchronizationAnchor:
        return SynchronizationAnchor(
            imu_time_s=self.imu_time_s,
            video_time_s=self.video_time_s,
            source=self.source,
            uncertainty_s=self.uncertainty_s,
        )


@dataclass(frozen=True, slots=True)
class MovementEvent:
    event_id: str
    time_s: float
    direction: str
    source: str = "reviewed_movement_event"

    def __post_init__(self) -> None:
        if not self.event_id.strip() or not self.source.strip() or not np.isfinite(self.time_s):
            raise ValueError("movement event needs an identifier, finite time, and source")
        direction = self.direction.strip().lower()
        if direction not in {"flexion", "extension", "unknown"}:
            raise ValueError("movement direction must be flexion, extension, or unknown")
        object.__setattr__(self, "direction", direction)


@dataclass(frozen=True, slots=True)
class MovementMatch:
    imu_event_id: str
    video_event_id: str
    timing_difference_s: float
    imu_direction: str
    video_direction: str
    direction_consistent: bool | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "imu_event_id": self.imu_event_id,
            "video_event_id": self.video_event_id,
            "timing_difference_s": self.timing_difference_s,
            "imu_direction": self.imu_direction,
            "video_direction": self.video_direction,
            "direction_consistent": self.direction_consistent,
        }


@dataclass(frozen=True, slots=True)
class MovementMatchAudit:
    matches: tuple[MovementMatch, ...] = ()
    unmatched_imu_event_ids: tuple[str, ...] = ()
    unmatched_video_event_ids: tuple[str, ...] = ()
    direction_consistent: bool | None = None
    tolerance_s: float = 0.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.tolerance_s) or self.tolerance_s < 0.0:
            raise ValueError("movement-audit tolerance must be finite and non-negative")
        object.__setattr__(self, "matches", tuple(self.matches))
        object.__setattr__(self, "unmatched_imu_event_ids", tuple(self.unmatched_imu_event_ids))
        object.__setattr__(self, "unmatched_video_event_ids", tuple(self.unmatched_video_event_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "matches": [match.to_dict() for match in self.matches],
            "unmatched_imu_event_ids": list(self.unmatched_imu_event_ids),
            "unmatched_video_event_ids": list(self.unmatched_video_event_ids),
            "direction_consistent": self.direction_consistent,
            "tolerance_s": self.tolerance_s,
            "unmatched_movements_preserved": True,
        }


@dataclass(frozen=True, slots=True)
class SynchronizationCandidate:
    candidate_id: str
    family: str
    scenario: str
    model: SynchronizationModel
    confidence: float
    confidence_basis: str
    evidence: tuple[str, ...]
    dependence_warnings: tuple[str, ...]
    parameters: tuple[tuple[str, ParameterValue], ...] = ()
    movement_audit: MovementMatchAudit = field(default_factory=MovementMatchAudit)

    def __post_init__(self) -> None:
        if not self.candidate_id.strip() or not self.family.strip() or not self.scenario.strip():
            raise ValueError("synchronization candidate needs stable identifiers")
        if not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("candidate confidence must be between zero and one")
        if not self.confidence_basis.strip() or not self.evidence:
            raise ValueError("candidate confidence basis and evidence must be explicit")
        evidence = tuple(self.evidence)
        warnings = tuple(self.dependence_warnings)
        parameters = tuple((str(key), value) for key, value in self.parameters)
        keys = tuple(key for key, _ in parameters)
        if len(keys) != len(set(keys)):
            raise ValueError("candidate parameter keys must be unique")
        frozen_model = SynchronizationModel(
            scale=self.model.scale,
            offset_s=self.model.offset_s,
            confidence=self.model.confidence,
            residual_s=self.model.residual_s,
            method=self.model.method,
            anchors=tuple(self.model.anchors),
            diagnostics=MappingProxyType(dict(self.model.diagnostics)),
        )
        object.__setattr__(self, "model", frozen_model)
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "dependence_warnings", warnings)
        object.__setattr__(self, "parameters", parameters)

    @property
    def direction_consistent(self) -> bool | None:
        return self.movement_audit.direction_consistent

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible({
            "candidate_id": self.candidate_id,
            "family": self.family,
            "scenario": self.scenario,
            "model": {
                "scale": self.model.scale,
                "offset_s": self.model.offset_s,
                "confidence": self.model.confidence,
                "residual_s": (
                    self.model.residual_s if np.isfinite(self.model.residual_s) else None
                ),
                "method": self.model.method,
                "anchors": [
                    {
                        "imu_time_s": anchor.imu_time_s,
                        "video_time_s": anchor.video_time_s,
                        "source": anchor.source,
                        "uncertainty_s": anchor.uncertainty_s,
                    }
                    for anchor in self.model.anchors
                ],
                "diagnostics": dict(self.model.diagnostics),
            },
            "confidence": self.confidence,
            "confidence_basis": self.confidence_basis,
            "evidence": list(self.evidence),
            "dependence_warnings": list(self.dependence_warnings),
            "parameters": dict(self.parameters),
            "movement_audit": self.movement_audit.to_dict(),
        })


@dataclass(frozen=True, slots=True)
class SynchronizationAttemptFailure:
    family: str
    scenario: str
    reason: str
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        if not all(item.strip() for item in (self.family, self.scenario, self.reason)):
            raise ValueError("failed synchronization attempt must remain interpretable")
        object.__setattr__(self, "evidence", tuple(self.evidence))

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "scenario": self.scenario,
            "reason": self.reason,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True, slots=True)
class SynchronizationEnsemble:
    candidates: tuple[SynchronizationCandidate, ...]
    failed_attempts: tuple[SynchronizationAttemptFailure, ...]
    equally_defensible_groups: tuple[tuple[str, ...], ...]
    selection_status: str
    provenance: tuple[tuple[str, ParameterValue], ...]

    def __post_init__(self) -> None:
        candidates = tuple(self.candidates)
        failures = tuple(self.failed_attempts)
        groups = tuple(tuple(group) for group in self.equally_defensible_groups)
        provenance = tuple((str(key), value) for key, value in self.provenance)
        if not candidates and not failures:
            raise ValueError("synchronization ensemble cannot be empty")
        ids = tuple(candidate.candidate_id for candidate in candidates)
        if len(ids) != len(set(ids)):
            raise ValueError("synchronization candidate identifiers must be unique")
        provenance_keys = tuple(key for key, _ in provenance)
        if len(provenance_keys) != len(set(provenance_keys)):
            raise ValueError("synchronization provenance keys must be unique")
        if not self.selection_status.strip():
            raise ValueError("synchronization ensemble selection status is required")
        known = set(ids)
        if any(
            candidate_id not in known
            for group in groups
            for candidate_id in group
        ):
            raise ValueError("equally defensible group contains an unknown candidate")
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "failed_attempts", failures)
        object.__setattr__(self, "equally_defensible_groups", groups)
        object.__setattr__(self, "provenance", provenance)

    def candidate(self, candidate_id: str) -> SynchronizationCandidate:
        for candidate in self.candidates:
            if candidate.candidate_id == candidate_id:
                return candidate
        raise KeyError(f"unknown synchronization candidate {candidate_id!r}")

    @property
    def expected_candidate_ids(self) -> tuple[str, ...]:
        return tuple(candidate.candidate_id for candidate in self.candidates)

    def canonical_payload(self) -> dict[str, Any]:
        return _json_compatible({
            "schema": "cervical_imu_lab.synchronization_sensitivity_ensemble.v1",
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "failed_attempts": [failure.to_dict() for failure in self.failed_attempts],
            "equally_defensible_groups": [list(group) for group in self.equally_defensible_groups],
            "selection_status": self.selection_status,
            "provenance": dict(self.provenance),
            "equally_defensible_candidates_collapsed": False,
            "hardware_synchronized": False,
            "independent_timing_validation": False,
        })

    @property
    def ensemble_sha256(self) -> str:
        encoded = json.dumps(
            self.canonical_payload(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return sha256(encoded.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return self.canonical_payload() | {
            "ensemble_sha256": self.ensemble_sha256,
            "expected_candidate_ids": list(self.expected_candidate_ids),
        }


@dataclass(frozen=True, slots=True)
class SynchronizationCapstoneBindings:
    """Locked K1/K2/K3 evidence identities required by a K5 capstone export."""

    protocol_sha256: str
    partition_manifest_sha256: str
    configuration_matrix_sha256: str
    annotation_campaign_payload_sha256: str
    annotation_schedule_sha256: str
    criteria_document_sha256: str

    def __post_init__(self) -> None:
        for field_name in (
            "protocol_sha256",
            "partition_manifest_sha256",
            "configuration_matrix_sha256",
            "annotation_campaign_payload_sha256",
            "annotation_schedule_sha256",
            "criteria_document_sha256",
        ):
            object.__setattr__(
                self,
                field_name,
                _normalized_sha256(getattr(self, field_name), label=field_name),
            )

    def to_provenance(self) -> dict[str, ParameterValue]:
        return {
            "protocol_sha256": self.protocol_sha256,
            "partition_manifest_sha256": self.partition_manifest_sha256,
            "configuration_matrix_sha256": self.configuration_matrix_sha256,
            "annotation_campaign_payload_sha256": self.annotation_campaign_payload_sha256,
            "annotation_schedule_sha256": self.annotation_schedule_sha256,
            "criteria_document_sha256": self.criteria_document_sha256,
        }


@dataclass(frozen=True, slots=True)
class SynchronizationTrialEvidence:
    """One trial's immutable source/timing inputs and unranked K5 ensemble."""

    series_id: str
    trial_id: str
    source_video_sha256: str
    presentation_pts: tuple[int, ...]
    presentation_timestamps_s: tuple[float, ...]
    imu_timestamps_s: tuple[float, ...]
    time_base_s: float
    analysis_start_pts: int
    analysis_stop_pts: int
    ensemble: SynchronizationEnsemble
    expected_candidate_ids: tuple[str, ...]
    synchronization_settings: Mapping[str, ParameterValue]
    missing_candidate_reasons: Mapping[str, str] = field(default_factory=dict)
    video_registration_signal: tuple[float, ...] | None = None
    imu_registration_signal: tuple[float, ...] | None = None
    manual_anchor_manifest: tuple[Mapping[str, Any], ...] = ()
    neutral_marker_manifest: tuple[Mapping[str, Any], ...] = ()
    movement_event_manifest: tuple[Mapping[str, Any], ...] = ()
    trim_window_manifest: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        series_id = self.series_id.strip().upper()
        trial_id = self.trial_id.strip()
        if not series_id or not trial_id:
            raise ValueError("trial synchronization evidence requires series and trial identifiers")
        source_sha = _normalized_sha256(self.source_video_sha256, label="source video")
        pts = tuple(self.presentation_pts)
        timestamps = tuple(float(value) for value in self.presentation_timestamps_s)
        imu_timestamps = tuple(float(value) for value in self.imu_timestamps_s)
        if not pts or any(not isinstance(value, int) for value in pts):
            raise TypeError("trial synchronization evidence requires integer presentation PTS")
        if len(pts) != len(timestamps):
            raise ValueError("presentation PTS and seconds timestamps must have equal length")
        if any(current <= previous for previous, current in zip(pts, pts[1:], strict=False)):
            raise ValueError("presentation PTS must be strictly increasing")
        if (
            not np.isfinite(timestamps).all()
            or any(
                current <= previous
                for previous, current in zip(timestamps, timestamps[1:], strict=False)
            )
        ):
            raise ValueError("presentation timestamps must be finite and strictly increasing")
        if (
            not imu_timestamps
            or not np.isfinite(imu_timestamps).all()
            or any(
                current <= previous
                for previous, current in zip(imu_timestamps, imu_timestamps[1:], strict=False)
            )
        ):
            raise ValueError("IMU timestamps must be finite and strictly increasing")
        time_base = float(self.time_base_s)
        if not np.isfinite(time_base) or time_base <= 0.0:
            raise ValueError("video time base must be positive finite seconds per PTS unit")
        if len(pts) > 1 and not np.allclose(
            np.diff(np.asarray(timestamps)),
            np.diff(np.asarray(pts, dtype=np.float64)) * time_base,
            rtol=1e-9,
            atol=1e-12,
        ):
            raise ValueError("presentation timestamps are inconsistent with PTS and time base")
        if (
            not isinstance(self.analysis_start_pts, int)
            or not isinstance(self.analysis_stop_pts, int)
            or self.analysis_start_pts not in pts
            or self.analysis_stop_pts not in pts
            or self.analysis_stop_pts < self.analysis_start_pts
        ):
            raise ValueError("analysis PTS interval must be ordered and present in source PTS")
        expected = tuple(str(value).strip() for value in self.expected_candidate_ids)
        if not expected or any(not value for value in expected) or len(expected) != len(set(expected)):
            raise ValueError("trial synchronization requires unique predeclared candidate ids")
        missing = {
            str(key).strip(): str(value).strip()
            for key, value in self.missing_candidate_reasons.items()
        }
        if any(not key or not reason for key, reason in missing.items()):
            raise ValueError("missing synchronization candidates require explicit reasons")
        observed = self.ensemble.expected_candidate_ids
        if set(observed) & set(missing) or set(observed) | set(missing) != set(expected):
            raise ValueError(
                "trial synchronization candidate cells must exactly cover the predeclared manifest"
            )
        if tuple(candidate for candidate in expected if candidate in set(observed)) != observed:
            raise ValueError("native synchronization candidate order differs from its manifest")
        settings = _json_compatible(self.synchronization_settings)
        if not isinstance(settings, dict) or not settings:
            raise ValueError("trial synchronization requires explicit search/settings provenance")
        video_signal = self._signal(
            self.video_registration_signal,
            expected_size=len(pts),
            label="video registration signal",
        )
        imu_signal = self._signal(
            self.imu_registration_signal,
            expected_size=len(imu_timestamps),
            label="IMU registration signal",
        )
        manifests = {
            "manual_anchor_manifest": tuple(_json_compatible(self.manual_anchor_manifest)),
            "neutral_marker_manifest": tuple(_json_compatible(self.neutral_marker_manifest)),
            "movement_event_manifest": tuple(_json_compatible(self.movement_event_manifest)),
            "trim_window_manifest": tuple(_json_compatible(self.trim_window_manifest)),
        }
        required_provenance: dict[str, ParameterValue] = {
            "series_id": series_id,
            "trial_id": trial_id,
            "source_video_sha256": source_sha,
            "presentation_pts_sha256": _array_sha256(pts, dtype="<i8"),
            "presentation_timestamps_sha256": _array_sha256(timestamps, dtype="<f8"),
            "imu_timestamps_sha256": _array_sha256(imu_timestamps, dtype="<f8"),
            "timing_input_sha256": self._timing_digest(
                series_id=series_id,
                trial_id=trial_id,
                source_sha256=source_sha,
                pts=pts,
                timestamps=timestamps,
                imu_timestamps=imu_timestamps,
                time_base_s=time_base,
                settings=settings,
                video_signal=video_signal,
                imu_signal=imu_signal,
                manifests=manifests,
            ),
            "analysis_start_pts": self.analysis_start_pts,
            "analysis_stop_pts": self.analysis_stop_pts,
            "time_base_s": time_base,
            "imu_agreement_used_for_method_selection": False,
            "selected_candidate_id": None,
        }
        provenance = dict(self.ensemble.provenance)
        for key, value in required_provenance.items():
            if key in provenance and provenance[key] != value:
                raise ValueError(f"native synchronization provenance conflicts with {key}")
            provenance[key] = value
        if not self.ensemble.selection_status.startswith("not_selected"):
            raise ValueError("trial synchronization alternatives cannot be ranked or selected")
        bound_ensemble = SynchronizationEnsemble(
            candidates=self.ensemble.candidates,
            failed_attempts=self.ensemble.failed_attempts,
            equally_defensible_groups=self.ensemble.equally_defensible_groups,
            selection_status=self.ensemble.selection_status,
            provenance=tuple(provenance.items()),
        )
        object.__setattr__(self, "series_id", series_id)
        object.__setattr__(self, "trial_id", trial_id)
        object.__setattr__(self, "source_video_sha256", source_sha)
        object.__setattr__(self, "presentation_pts", pts)
        object.__setattr__(self, "presentation_timestamps_s", timestamps)
        object.__setattr__(self, "imu_timestamps_s", imu_timestamps)
        object.__setattr__(self, "time_base_s", time_base)
        object.__setattr__(self, "expected_candidate_ids", expected)
        object.__setattr__(self, "missing_candidate_reasons", MappingProxyType(missing))
        object.__setattr__(self, "synchronization_settings", MappingProxyType(settings))
        object.__setattr__(self, "video_registration_signal", video_signal)
        object.__setattr__(self, "imu_registration_signal", imu_signal)
        for name, value in manifests.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "ensemble", bound_ensemble)

    @staticmethod
    def _signal(
        values: tuple[float, ...] | None,
        *,
        expected_size: int,
        label: str,
    ) -> tuple[float, ...] | None:
        if values is None:
            return None
        prepared = tuple(float(value) for value in values)
        if len(prepared) != expected_size or not np.isfinite(prepared).all():
            raise ValueError(f"{label} must be finite and match its timeline")
        return prepared

    def _timing_digest(
        self,
        *,
        series_id: str,
        trial_id: str,
        source_sha256: str,
        pts: tuple[int, ...],
        timestamps: tuple[float, ...],
        imu_timestamps: tuple[float, ...],
        time_base_s: float,
        settings: Mapping[str, Any],
        video_signal: tuple[float, ...] | None,
        imu_signal: tuple[float, ...] | None,
        manifests: Mapping[str, Any],
    ) -> str:
        payload = {
            "series_id": series_id,
            "trial_id": trial_id,
            "source_video_sha256": source_sha256,
            "presentation_pts_sha256": _array_sha256(pts, dtype="<i8"),
            "presentation_timestamps_sha256": _array_sha256(timestamps, dtype="<f8"),
            "imu_timestamps_sha256": _array_sha256(imu_timestamps, dtype="<f8"),
            "video_registration_signal_sha256": (
                None if video_signal is None else _array_sha256(video_signal, dtype="<f8")
            ),
            "imu_registration_signal_sha256": (
                None if imu_signal is None else _array_sha256(imu_signal, dtype="<f8")
            ),
            **{
                f"{name}_sha256": _canonical_sha256(value)
                for name, value in manifests.items()
            },
            "synchronization_settings_sha256": _canonical_sha256(settings),
            "time_base_s": time_base_s,
            "analysis_start_pts": self.analysis_start_pts,
            "analysis_stop_pts": self.analysis_stop_pts,
        }
        return _canonical_sha256(payload)

    @property
    def presentation_pts_sha256(self) -> str:
        return _array_sha256(self.presentation_pts, dtype="<i8")

    @property
    def presentation_timestamps_sha256(self) -> str:
        return _array_sha256(self.presentation_timestamps_s, dtype="<f8")

    @property
    def imu_timestamps_sha256(self) -> str:
        return _array_sha256(self.imu_timestamps_s, dtype="<f8")

    @property
    def timing_input_sha256(self) -> str:
        return str(dict(self.ensemble.provenance)["timing_input_sha256"])

    @property
    def native_ensemble_sha256(self) -> str:
        return self.ensemble.ensemble_sha256

    @property
    def candidate_payload_by_id(self) -> dict[str, dict[str, Any]]:
        observed = {
            candidate.candidate_id: candidate.to_dict()
            for candidate in self.ensemble.candidates
        }
        return {
            candidate_id: (
                observed[candidate_id]
                if candidate_id in observed
                else {
                    "candidate_id": candidate_id,
                    "status": "missing",
                    "missing_reason": self.missing_candidate_reasons[candidate_id],
                }
            )
            for candidate_id in self.expected_candidate_ids
        }

    @property
    def candidate_sha256_by_id(self) -> dict[str, str]:
        return {
            candidate_id: _canonical_sha256(payload)
            for candidate_id, payload in self.candidate_payload_by_id.items()
        }

    def manifest_payload(self) -> dict[str, Any]:
        return {
            "series_id": self.series_id,
            "trial_id": self.trial_id,
            "source_video_sha256": self.source_video_sha256,
            "presentation_pts_sha256": self.presentation_pts_sha256,
            "presentation_timestamps_sha256": self.presentation_timestamps_sha256,
            "imu_timestamps_sha256": self.imu_timestamps_sha256,
            "timing_input_sha256": self.timing_input_sha256,
            "time_base_s": self.time_base_s,
            "analysis_start_pts": self.analysis_start_pts,
            "analysis_stop_pts": self.analysis_stop_pts,
            "native_ensemble_sha256": self.native_ensemble_sha256,
            "expected_candidate_ids": list(self.expected_candidate_ids),
            "observed_candidate_ids": list(self.ensemble.expected_candidate_ids),
            "missing_candidate_reasons": dict(self.missing_candidate_reasons),
            "candidate_sha256_by_id": self.candidate_sha256_by_id,
        }

    def to_dict(self) -> dict[str, Any]:
        return self.manifest_payload() | {
            "presentation_pts": list(self.presentation_pts),
            "presentation_timestamps_s": list(self.presentation_timestamps_s),
            "imu_timestamps_s": list(self.imu_timestamps_s),
            "synchronization_settings": dict(self.synchronization_settings),
            "manual_anchor_manifest": list(self.manual_anchor_manifest),
            "neutral_marker_manifest": list(self.neutral_marker_manifest),
            "movement_event_manifest": list(self.movement_event_manifest),
            "trim_window_manifest": list(self.trim_window_manifest),
            "native_ensemble": self.ensemble.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CapstoneSynchronizationAggregate:
    """Strict K5 artifact containing one source/timing-bound ensemble per trial."""

    trial_evidence: tuple[SynchronizationTrialEvidence, ...]
    bindings: SynchronizationCapstoneBindings
    expected_trial_ids: tuple[str, ...]
    expected_candidate_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        trials = tuple(sorted(self.trial_evidence, key=lambda row: row.trial_id))
        expected_trials = tuple(sorted(str(value).strip() for value in self.expected_trial_ids))
        expected_candidates = tuple(str(value).strip() for value in self.expected_candidate_ids)
        if (
            not expected_trials
            or any(not value for value in expected_trials)
            or len(expected_trials) != len(set(expected_trials))
        ):
            raise ValueError("K5 capstone requires a unique predeclared full-corpus trial manifest")
        if (
            not expected_candidates
            or any(not value for value in expected_candidates)
            or len(expected_candidates) != len(set(expected_candidates))
        ):
            raise ValueError("K5 capstone requires unique predeclared candidate ids")
        observed_trials = tuple(row.trial_id for row in trials)
        if observed_trials != expected_trials:
            raise ValueError("K5 native ensembles do not cover every predeclared trial")
        if len({(row.series_id, row.trial_id) for row in trials}) != len(trials):
            raise ValueError("K5 trial synchronization identities are duplicated")
        if any(row.expected_candidate_ids != expected_candidates for row in trials):
            raise ValueError("K5 trial candidate manifest differs across the corpus")
        required = self.bindings.to_provenance()
        for trial in trials:
            provenance = dict(trial.ensemble.provenance)
            for key, value in required.items():
                if provenance.get(key) != value:
                    raise ValueError(f"K5 trial {trial.trial_id} is not bound to {key}")
            if provenance.get("imu_agreement_used_for_method_selection") is not False:
                raise ValueError("K5 capstone cannot select synchronization by IMU agreement")
            if provenance.get("selected_candidate_id") not in (None, ""):
                raise ValueError("K5 capstone must retain synchronization alternatives")
        object.__setattr__(self, "trial_evidence", trials)
        object.__setattr__(self, "expected_trial_ids", expected_trials)
        object.__setattr__(self, "expected_candidate_ids", expected_candidates)

    def trial(self, trial_id: str) -> SynchronizationTrialEvidence:
        for row in self.trial_evidence:
            if row.trial_id == trial_id:
                return row
        raise KeyError(f"unknown synchronization trial {trial_id!r}")

    @property
    def trial_ensemble_manifest(self) -> dict[str, str]:
        return {row.trial_id: row.native_ensemble_sha256 for row in self.trial_evidence}

    @property
    def trial_candidate_manifest(self) -> dict[str, dict[str, Any]]:
        return {
            row.trial_id: {
                "expected_candidate_ids": list(row.expected_candidate_ids),
                "observed_candidate_ids": list(row.ensemble.expected_candidate_ids),
                "missing_candidate_reasons": dict(row.missing_candidate_reasons),
                "candidate_sha256_by_id": row.candidate_sha256_by_id,
            }
            for row in self.trial_evidence
        }

    def synchronization_trial_manifest(self) -> dict[str, dict[str, Any]]:
        return {row.trial_id: row.manifest_payload() for row in self.trial_evidence}

    def _payload_without_hash(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.synchronization_sensitivity_aggregate.v2",
            **self.bindings.to_provenance(),
            "expected_trial_ids": list(self.expected_trial_ids),
            "observed_trial_ids": [row.trial_id for row in self.trial_evidence],
            "expected_candidate_ids": list(self.expected_candidate_ids),
            "complete": True,
            "native_ensembles": [row.to_dict() for row in self.trial_evidence],
            "trial_ensemble_manifest": self.trial_ensemble_manifest,
            "trial_candidate_manifest": self.trial_candidate_manifest,
            "scientific_scope": {
                "actual_presentation_timestamps_used": True,
                "nominal_frame_rate_used_for_timing": False,
                "offline_processing_primary": True,
                "method_selected_by_imu_agreement": False,
                "equally_defensible_candidates_collapsed": False,
                "missing_candidates_preserved": True,
            },
        }

    @property
    def report_sha256(self) -> str:
        return _canonical_sha256(self._payload_without_hash())

    def to_dict(self) -> dict[str, Any]:
        return self._payload_without_hash() | {"report_sha256": self.report_sha256}


def build_capstone_synchronization_aggregate(
    trial_evidence: Iterable[SynchronizationTrialEvidence],
    bindings: SynchronizationCapstoneBindings,
    *,
    expected_trial_ids: Iterable[str],
    expected_candidate_ids: Iterable[str],
) -> CapstoneSynchronizationAggregate:
    """Build one immutable K5 singleton containing every full-corpus trial."""

    rows = tuple(trial_evidence)
    if not rows:
        raise ValueError("K5 capstone export requires trial-scoped synchronization evidence")
    required = bindings.to_provenance()
    rebound: list[SynchronizationTrialEvidence] = []
    for row in rows:
        provenance = dict(row.ensemble.provenance)
        for key, expected in required.items():
            existing = provenance.get(key)
            if existing is not None and existing != expected:
                raise ValueError(f"existing synchronization provenance conflicts with {key}")
            provenance[key] = expected
        rebound.append(
            dataclass_replace(
                row,
                ensemble=SynchronizationEnsemble(
                    candidates=row.ensemble.candidates,
                    failed_attempts=row.ensemble.failed_attempts,
                    equally_defensible_groups=row.ensemble.equally_defensible_groups,
                    selection_status=row.ensemble.selection_status,
                    provenance=tuple(provenance.items()),
                ),
            )
        )
    return CapstoneSynchronizationAggregate(
        trial_evidence=tuple(rebound),
        bindings=bindings,
        expected_trial_ids=tuple(expected_trial_ids),
        expected_candidate_ids=tuple(expected_candidate_ids),
    )


def export_capstone_synchronization_aggregate(
    aggregate: CapstoneSynchronizationAggregate,
    destination: str | Path,
) -> Path:
    """Write canonical K5 capstone JSON without collapsing any candidate."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(aggregate.to_dict(), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return path


@dataclass(frozen=True, slots=True, eq=False)
class AlignedCrossModalCandidate:
    candidate: SynchronizationCandidate
    imu_times_s: FloatArray
    mapped_video_times_s: FloatArray
    imu_values: FloatArray
    video_values_at_imu: FloatArray
    element_valid: BoolArray
    valid: BoolArray

    def __post_init__(self) -> None:
        imu_times = _readonly(self.imu_times_s, dtype=np.float64)
        mapped = _readonly(self.mapped_video_times_s, dtype=np.float64)
        imu_values = _readonly(self.imu_values, dtype=np.float64)
        video_values = _readonly(self.video_values_at_imu, dtype=np.float64)
        element_valid = _readonly(self.element_valid, dtype=np.bool_)
        valid = _readonly(self.valid, dtype=np.bool_)
        if imu_times.ndim != 1 or mapped.shape != imu_times.shape or valid.shape != imu_times.shape:
            raise ValueError("aligned cross-modal timelines and validity must be one-dimensional")
        if imu_values.shape[0] != imu_times.size or video_values.shape != imu_values.shape:
            raise ValueError("aligned IMU/video values must preserve identical sample shape")
        if element_valid.shape != imu_values.shape:
            raise ValueError("element validity must match aligned value shape")
        object.__setattr__(self, "imu_times_s", imu_times)
        object.__setattr__(self, "mapped_video_times_s", mapped)
        object.__setattr__(self, "imu_values", imu_values)
        object.__setattr__(self, "video_values_at_imu", video_values)
        object.__setattr__(self, "element_valid", element_valid)
        object.__setattr__(self, "valid", valid)


@dataclass(frozen=True, slots=True)
class CandidateMetricEvaluation[MetricValue]:
    candidate_id: str
    metric_value: MetricValue
    valid_sample_count: int
    total_sample_count: int
    observed_fraction: float
    direction_consistent: bool | None
    unmatched_imu_event_ids: tuple[str, ...]
    unmatched_video_event_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SynchronizationMetricEnsemble[MetricValue]:
    evaluations: tuple[CandidateMetricEvaluation[MetricValue], ...]
    source_candidate_ids: tuple[str, ...]
    missing_samples_filled: bool = False

    def __post_init__(self) -> None:
        evaluations = tuple(self.evaluations)
        source_ids = tuple(self.source_candidate_ids)
        if tuple(item.candidate_id for item in evaluations) != source_ids:
            raise ValueError("metric evaluations must preserve every source candidate in order")
        object.__setattr__(self, "evaluations", evaluations)
        object.__setattr__(self, "source_candidate_ids", source_ids)


def enumerate_synchronization_candidates(
    *,
    manual_anchors: Iterable[SynchronizationAnchor] = (),
    imu_times_s: ArrayLike | None = None,
    imu_signal: ArrayLike | None = None,
    video_pts_s: ArrayLike | None = None,
    video_signal: ArrayLike | None = None,
    initial_offset_s: float | None = None,
    max_offset_adjustment_s: float = 0.5,
    frame_perturbation_steps: tuple[int, ...] = (-1, 1, -3, 3),
    clock_scale_deviations: tuple[float, ...] = (-0.005, 0.005),
    trim_scenarios: tuple[SynchronizationWindow, ...] = (),
    neutral_marker_alternatives: tuple[NeutralMarkerAlternative, ...] = (),
    imu_movements: tuple[MovementEvent, ...] = (),
    video_movements: tuple[MovementEvent, ...] = (),
    movement_match_tolerance_s: float = 0.25,
    local_peak_prominence: float = 0.35,
    maximum_local_peak_candidates: int = 8,
    confidence_equivalence_tolerance: float = 0.02,
) -> SynchronizationEnsemble:
    """Enumerate defensible retrospective synchronization alternatives.

    Confidence values are method-dependent support scores, not calibrated
    probabilities.  No candidate is selected by this function.
    """

    anchors = tuple(manual_anchors)
    if max_offset_adjustment_s <= 0.0 or movement_match_tolerance_s <= 0.0:
        raise ValueError("synchronization search and movement tolerances must be positive")
    if local_peak_prominence <= 0.0 or maximum_local_peak_candidates < 1:
        raise ValueError("local-peak settings must be positive")
    if confidence_equivalence_tolerance < 0.0:
        raise ValueError("confidence equivalence tolerance cannot be negative")
    if any(step == 0 for step in frame_perturbation_steps):
        raise ValueError("frame perturbations must be nonzero; baseline is already retained")
    if any(not np.isfinite(item) or abs(item) >= 0.1 or item == 0.0 for item in clock_scale_deviations):
        raise ValueError("clock-scale deviations must be finite, nonzero, and below ten percent")
    if len(set(frame_perturbation_steps)) != len(frame_perturbation_steps):
        raise ValueError("frame perturbation steps must be unique")
    if len(set(clock_scale_deviations)) != len(clock_scale_deviations):
        raise ValueError("clock-scale deviations must be unique")

    imu_time, imu_value, video_time, video_value = _optional_signal_inputs(
        imu_times_s,
        imu_signal,
        video_pts_s,
        video_signal,
    )
    pts_summary = _pts_summary(video_time)
    candidates: list[SynchronizationCandidate] = []
    failures: list[SynchronizationAttemptFailure] = []

    def add_candidate(
        family: str,
        scenario: str,
        model: SynchronizationModel,
        *,
        confidence_basis: str,
        evidence: tuple[str, ...],
        warnings: tuple[str, ...],
        parameters: tuple[tuple[str, ParameterValue], ...] = (),
    ) -> None:
        candidate_id = synchronization_candidate_id(family, scenario)
        audit = audit_movement_matching(
            model,
            imu_movements,
            video_movements,
            tolerance_s=movement_match_tolerance_s,
        )
        candidates.append(
            SynchronizationCandidate(
                candidate_id=candidate_id,
                family=family,
                scenario=scenario,
                model=model,
                confidence=model.confidence,
                confidence_basis=confidence_basis,
                evidence=evidence,
                dependence_warnings=warnings,
                parameters=parameters,
                movement_audit=audit,
            )
        )

    def record_failure(family: str, scenario: str, reason: str, evidence: tuple[str, ...]) -> None:
        failures.append(
            SynchronizationAttemptFailure(
                family=family,
                scenario=scenario,
                reason=reason,
                evidence=evidence,
            )
        )

    if anchors:
        for allow_scale, scenario in ((False, "all-anchors-fixed-clock"), (True, "all-anchors-affine")):
            if allow_scale and len(anchors) < 2:
                continue
            try:
                model = fit_anchor_alignment(anchors, allow_clock_scale=allow_scale)
            except ValueError as exc:
                record_failure("manual_anchor", scenario, str(exc), ("reviewed event anchors",))
            else:
                add_candidate(
                    "manual_anchor",
                    scenario,
                    model,
                    confidence_basis="weighted anchor residual and declared timing uncertainty",
                    evidence=(f"{len(anchors)} reviewed anchor(s)",),
                    warnings=(
                        "manual event identity and timestamp uncertainty remain investigator-dependent",
                    ),
                    parameters=(("clock_scale_fitted", allow_scale),),
                )

    if (
        imu_time is not None
        and imu_value is not None
        and video_time is not None
        and video_value is not None
    ):
        base_offset = (
            float(initial_offset_s)
            if initial_offset_s is not None
            else float(video_time[0] - imu_time[0])
        )
        signal_scenarios: list[
            tuple[
                str,
                FloatArray,
                FloatArray,
                FloatArray,
                FloatArray,
                tuple[tuple[str, ParameterValue], ...],
            ]
        ] = [
            (
                "full-reviewed-window",
                imu_time,
                imu_value,
                video_time,
                video_value,
                (
                    ("trim_scenario", "full-reviewed-window"),
                    ("trim_bounds_source", "full_reviewed_signal_input"),
                    ("imu_trim_start_s", float(imu_time[0])),
                    ("imu_trim_stop_s", float(imu_time[-1])),
                    ("video_trim_start_s", float(video_time[0])),
                    ("video_trim_stop_s", float(video_time[-1])),
                ),
            )
        ]
        for window in trim_scenarios:
            try:
                windowed = _apply_trim_window(imu_time, imu_value, video_time, video_value, window)
            except ValueError as exc:
                record_failure("trim_sensitivity", window.label, str(exc), ("explicit trim bounds",))
            else:
                signal_scenarios.append(
                    (
                        window.label,
                        *windowed,
                        (
                            ("trim_scenario", window.label),
                            ("trim_bounds_source", "explicit_reviewed_bounds"),
                            ("imu_trim_start_s", window.imu_start_s),
                            ("imu_trim_stop_s", window.imu_stop_s),
                            ("video_trim_start_s", window.video_start_s),
                            ("video_trim_stop_s", window.video_stop_s),
                        ),
                    )
                )
        for scenario, imu_t, imu_v, video_t, video_v, trim_parameters in signal_scenarios:
            for derivative in (False, True):
                family = (
                    "bounded_derivative_correlation"
                    if derivative
                    else "bounded_signal_correlation"
                )
                if derivative and np.any(~np.isfinite(imu_v)):
                    record_failure(
                        family,
                        scenario,
                        "derivative registration is not evaluated across missing IMU samples",
                        ("missing IMU samples preserved",),
                    )
                    continue
                try:
                    model = estimate_affine_alignment(
                        imu_t,
                        imu_v,
                        video_t,
                        video_v,
                        initial_offset_s=base_offset,
                        max_offset_adjustment_s=max_offset_adjustment_s,
                        allow_clock_scale=False,
                        use_derivative=derivative,
                    )
                except ValueError as exc:
                    record_failure(family, scenario, str(exc), ("nominated signal window",))
                else:
                    add_candidate(
                        family,
                        scenario,
                        model,
                        confidence_basis="within-window waveform correlation times observed coverage",
                        evidence=(
                            "raw signal" if not derivative else "time derivative of signal",
                            f"trim scenario: {scenario}",
                        ),
                        warnings=(
                            "registration and comparison use related signal information",
                            "support score is not independent timing accuracy",
                        ),
                        parameters=trim_parameters + (("used_derivative", derivative),),
                    )
        peak_models = _local_peak_models(
            imu_time,
            imu_value,
            video_time,
            video_value,
            initial_offset_s=base_offset,
            max_offset_adjustment_s=max_offset_adjustment_s,
            minimum_prominence=local_peak_prominence,
            maximum_candidates=maximum_local_peak_candidates,
        )
        if not peak_models:
            record_failure(
                "bounded_local_peak",
                "full-reviewed-window",
                "no bounded, sufficiently prominent local-peak pairing was identified",
                ("observed signal peaks",),
            )
        for peak in peak_models:
            add_candidate(
                "bounded_local_peak",
                peak[0],
                peak[1],
                confidence_basis="paired normalized peak prominence with bounded offset proximity",
                evidence=peak[2],
                warnings=(
                    "peak pairing is signal-dependent and not independent timing validation",
                    "repetitive movements can make several peak pairs equally plausible",
                ),
                parameters=peak[3],
            )

    for alternative in neutral_marker_alternatives:
        model = fit_anchor_alignment((alternative.as_anchor(),), allow_clock_scale=False)
        add_candidate(
            "neutral_marker",
            alternative.label,
            model,
            confidence_basis="single reviewed neutral marker with declared uncertainty",
            evidence=(f"neutral marker source: {alternative.source}",),
            warnings=(
                "a single neutral marker identifies offset but cannot validate clock scale",
                "anatomical neutral identification remains reviewer-dependent",
            ),
            parameters=(
                ("imu_neutral_time_s", alternative.imu_time_s),
                ("video_neutral_time_s", alternative.video_time_s),
                ("marker_uncertainty_s", alternative.uncertainty_s),
            ),
        )

    base_candidates = tuple(candidates)
    pivot_imu = _imu_pivot(anchors, imu_time, imu_movements)
    if frame_perturbation_steps and video_time is None:
        record_failure(
            "frame_offset_perturbation",
            "all-requested-steps",
            "actual video presentation timestamps are required for frame perturbations",
            ("frame steps requested",),
        )
    elif video_time is not None:
        for base in base_candidates:
            mapped_pivot = float(base.model.imu_to_video((pivot_imu,))[0])
            for step in frame_perturbation_steps:
                try:
                    delta = _actual_pts_step(video_time, mapped_pivot, step)
                except ValueError as exc:
                    record_failure(
                        "frame_offset_perturbation",
                        f"{base.candidate_id}:{step:+d}-frame",
                        str(exc),
                        ("actual irregular video PTS",),
                    )
                    continue
                model = _variant_model(
                    base.model,
                    offset_s=base.model.offset_s + delta,
                    method=f"{base.model.method}+actual_pts_frame_perturbation",
                    diagnostics={
                        "parent_candidate_id": base.candidate_id,
                        "frame_step": step,
                        "actual_pts_delta_s": delta,
                        "irregular_pts_respected": True,
                    },
                )
                add_candidate(
                    "frame_offset_perturbation",
                    f"{base.candidate_id}:{step:+d}-frame",
                    model,
                    confidence_basis="inherited parent support for sensitivity analysis; not rescored",
                    evidence=("actual presentation-timestamp perturbation",),
                    warnings=base.dependence_warnings
                    + ("perturbation is a sensitivity scenario, not new evidence",),
                    parameters=(
                        ("parent_candidate_id", base.candidate_id),
                        ("frame_step", step),
                        ("actual_pts_delta_s", delta),
                    ),
                )

    for base in base_candidates:
        mapped_pivot = float(base.model.imu_to_video((pivot_imu,))[0])
        for deviation in clock_scale_deviations:
            scale = base.model.scale * (1.0 + deviation)
            offset = mapped_pivot - scale * pivot_imu
            model = _variant_model(
                base.model,
                scale=scale,
                offset_s=offset,
                method=f"{base.model.method}+clock_scale_sensitivity",
                diagnostics={
                    "parent_candidate_id": base.candidate_id,
                    "clock_scale_relative_deviation": deviation,
                    "mapping_preserved_at_imu_pivot_s": pivot_imu,
                },
            )
            add_candidate(
                "clock_scale_sensitivity",
                f"{base.candidate_id}:{deviation:+.6f}",
                model,
                confidence_basis="inherited parent support for clock-scale sensitivity; not rescored",
                evidence=("explicit clock-scale perturbation about fixed pivot",),
                warnings=base.dependence_warnings
                + ("clock-scale scenario is not independently identified",),
                parameters=(
                    ("parent_candidate_id", base.candidate_id),
                    ("relative_scale_deviation", deviation),
                    ("imu_pivot_s", pivot_imu),
                ),
            )

    groups = _equally_defensible_groups(tuple(candidates), confidence_equivalence_tolerance)
    selection_status = (
        "not_selected_multiple_equally_defensible_candidates_retained"
        if groups
        else "not_selected_method_dependent_support_not_directly_comparable"
    )
    provenance: tuple[tuple[str, ParameterValue], ...] = (
        ("validation_protocol", "V3_K5"),
        ("offline_processing_primary", True),
        ("irregular_video_pts_used", bool(pts_summary["irregular"])),
        ("video_pts_interval_min_s", pts_summary["minimum_interval_s"]),
        ("video_pts_interval_median_s", pts_summary["median_interval_s"]),
        ("video_pts_interval_max_s", pts_summary["maximum_interval_s"]),
        ("missing_samples_filled", False),
        ("equally_defensible_candidates_collapsed", False),
        ("confidence_is_calibrated_probability", False),
        ("support_scores_comparable_across_families", False),
        ("selected_candidate_id", None),
    )
    return SynchronizationEnsemble(
        candidates=tuple(candidates),
        failed_attempts=tuple(failures),
        equally_defensible_groups=groups,
        selection_status=selection_status,
        provenance=provenance,
    )


def synchronization_candidate_id(family: str, scenario: str) -> str:
    """Return a stable semantic K5 slot id independent of enumeration order.

    The readable slugs are accompanied by a digest of the exact, unslugged
    family/scenario pair so different declarations cannot alias after slugging.
    """

    family_value = str(family).strip()
    scenario_value = str(scenario).strip()
    if not family_value or not scenario_value:
        raise ValueError("synchronization candidate family and scenario are required")
    semantic = json.dumps(
        {"family": family_value, "scenario": scenario_value},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    digest = sha256(semantic).hexdigest()[:12]
    return f"sync-{_slug(family_value)}-{_slug(scenario_value)}-{digest}"


def audit_movement_matching(
    model: SynchronizationModel,
    imu_movements: tuple[MovementEvent, ...],
    video_movements: tuple[MovementEvent, ...],
    *,
    tolerance_s: float,
) -> MovementMatchAudit:
    """One-to-one nearest-time audit that never discards unmatched movements."""

    if tolerance_s <= 0.0:
        raise ValueError("movement matching tolerance must be positive")
    if len({event.event_id for event in imu_movements}) != len(imu_movements):
        raise ValueError("IMU movement event identifiers must be unique")
    if len({event.event_id for event in video_movements}) != len(video_movements):
        raise ValueError("video movement event identifiers must be unique")
    paired_indices = _monotone_event_pairs(
        model,
        imu_movements,
        video_movements,
        tolerance_s=tolerance_s,
    )
    used_imu: set[int] = set()
    used_video: set[int] = set()
    matches: list[MovementMatch] = []
    for imu_index, video_index in paired_indices:
        imu_event = imu_movements[imu_index]
        video_event = video_movements[video_index]
        mapped = float(model.imu_to_video((imu_event.time_s,))[0])
        direction = (
            None
            if "unknown" in {imu_event.direction, video_event.direction}
            else imu_event.direction == video_event.direction
        )
        matches.append(
            MovementMatch(
                imu_event_id=imu_event.event_id,
                video_event_id=video_event.event_id,
                timing_difference_s=video_event.time_s - mapped,
                imu_direction=imu_event.direction,
                video_direction=video_event.direction,
                direction_consistent=direction,
            )
        )
        used_imu.add(imu_index)
        used_video.add(video_index)
    known_direction = [
        match.direction_consistent
        for match in matches
        if match.direction_consistent is not None
    ]
    overall_direction = bool(all(known_direction)) if known_direction else None
    return MovementMatchAudit(
        matches=tuple(matches),
        unmatched_imu_event_ids=tuple(
            event.event_id for index, event in enumerate(imu_movements) if index not in used_imu
        ),
        unmatched_video_event_ids=tuple(
            event.event_id for index, event in enumerate(video_movements) if index not in used_video
        ),
        direction_consistent=overall_direction,
        tolerance_s=tolerance_s,
    )


def _monotone_event_pairs(
    model: SynchronizationModel,
    imu_movements: tuple[MovementEvent, ...],
    video_movements: tuple[MovementEvent, ...],
    *,
    tolerance_s: float,
) -> tuple[tuple[int, int], ...]:
    """Maximum-cardinality, minimum-error chronological event pairing."""

    imu_order = sorted(
        range(len(imu_movements)),
        key=lambda index: float(model.imu_to_video((imu_movements[index].time_s,))[0]),
    )
    video_order = sorted(range(len(video_movements)), key=lambda index: video_movements[index].time_s)
    # Each state is (matched count, absolute timing cost, original-index pairs).
    states: list[list[tuple[int, float, tuple[tuple[int, int], ...]]]] = [
        [(0, 0.0, ()) for _ in range(len(video_order) + 1)]
        for _ in range(len(imu_order) + 1)
    ]

    def better(
        left: tuple[int, float, tuple[tuple[int, int], ...]],
        right: tuple[int, float, tuple[tuple[int, int], ...]],
    ) -> tuple[int, float, tuple[tuple[int, int], ...]]:
        if left[0] != right[0]:
            return left if left[0] > right[0] else right
        if not np.isclose(left[1], right[1], atol=1e-15, rtol=0.0):
            return left if left[1] < right[1] else right
        return left if left[2] <= right[2] else right

    for imu_position, imu_index in enumerate(imu_order, start=1):
        mapped = float(model.imu_to_video((imu_movements[imu_index].time_s,))[0])
        for video_position, video_index in enumerate(video_order, start=1):
            best = better(
                states[imu_position - 1][video_position],
                states[imu_position][video_position - 1],
            )
            difference = abs(video_movements[video_index].time_s - mapped)
            if difference <= tolerance_s:
                previous = states[imu_position - 1][video_position - 1]
                matched = (
                    previous[0] + 1,
                    previous[1] + difference,
                    previous[2] + ((imu_index, video_index),),
                )
                best = better(best, matched)
            states[imu_position][video_position] = best
    return states[-1][-1][2]


def propagate_cross_modal_metric[MetricValue](
    ensemble: SynchronizationEnsemble,
    *,
    imu_times_s: ArrayLike,
    imu_values: ArrayLike,
    video_times_s: ArrayLike,
    video_values: ArrayLike,
    metric: Callable[[AlignedCrossModalCandidate], MetricValue],
    max_interpolation_gap_s: float,
    video_visible: ArrayLike | None = None,
) -> SynchronizationMetricEnsemble[MetricValue]:
    """Apply every candidate to one metric with visibility-preserving interpolation."""

    if max_interpolation_gap_s <= 0.0:
        raise ValueError("metric propagation requires a positive maximum interpolation gap")
    imu_time = np.asarray(imu_times_s, dtype=np.float64)
    video_time = np.asarray(video_times_s, dtype=np.float64)
    imu_array = np.asarray(imu_values, dtype=np.float64)
    video_array = np.asarray(video_values, dtype=np.float64)
    if imu_time.ndim != 1 or video_time.ndim != 1:
        raise ValueError("metric propagation timelines must be one-dimensional")
    if imu_array.shape[0] != imu_time.size or video_array.shape[0] != video_time.size:
        raise ValueError("metric values must preserve the leading timeline dimension")
    if imu_array.shape[1:] != video_array.shape[1:]:
        raise ValueError("cross-modal values must have matching non-time dimensions")
    if np.any(~np.isfinite(imu_time)) or np.any(np.diff(imu_time) <= 0.0):
        raise ValueError("IMU metric timestamps must be finite and strictly increasing")
    if np.any(~np.isfinite(video_time)) or np.any(np.diff(video_time) <= 0.0):
        raise ValueError("video metric timestamps must be finite and strictly increasing")
    visibility = None if video_visible is None else np.asarray(video_visible, dtype=np.bool_)
    if visibility is not None and visibility.shape != video_time.shape:
        raise ValueError("generic video visibility must match the video timeline")
    evaluations: list[CandidateMetricEvaluation[MetricValue]] = []
    for candidate in ensemble.candidates:
        mapped = candidate.model.imu_to_video(imu_time)
        flat_video = video_array.reshape(video_time.size, -1)
        flat_matched = np.full((imu_time.size, flat_video.shape[1]), np.nan, dtype=np.float64)
        base_visibility = (
            np.ones(video_time.shape, dtype=np.bool_) if visibility is None else visibility
        )
        for column in range(flat_video.shape[1]):
            column_visible = base_visibility & np.isfinite(flat_video[:, column])
            flat_matched[:, column] = interpolate_visible(
                video_time,
                flat_video[:, column],
                mapped,
                visible=column_visible,
                max_gap_s=max_interpolation_gap_s,
            )
        matched = flat_matched.reshape((imu_time.size, *video_array.shape[1:]))
        element_valid = np.isfinite(imu_array) & np.isfinite(matched)
        valid = np.all(element_valid.reshape(imu_time.size, -1), axis=1)
        aligned = AlignedCrossModalCandidate(
            candidate=candidate,
            imu_times_s=imu_time,
            mapped_video_times_s=mapped,
            imu_values=imu_array,
            video_values_at_imu=matched,
            element_valid=element_valid,
            valid=valid,
        )
        value = metric(aligned)
        count = int(np.count_nonzero(valid))
        evaluations.append(
            CandidateMetricEvaluation(
                candidate_id=candidate.candidate_id,
                metric_value=value,
                valid_sample_count=count,
                total_sample_count=imu_time.size,
                observed_fraction=float(count / max(imu_time.size, 1)),
                direction_consistent=candidate.direction_consistent,
                unmatched_imu_event_ids=candidate.movement_audit.unmatched_imu_event_ids,
                unmatched_video_event_ids=candidate.movement_audit.unmatched_video_event_ids,
            )
        )
    return SynchronizationMetricEnsemble(
        evaluations=tuple(evaluations),
        source_candidate_ids=tuple(candidate.candidate_id for candidate in ensemble.candidates),
        missing_samples_filled=False,
    )


def _optional_signal_inputs(
    imu_times_s: ArrayLike | None,
    imu_signal: ArrayLike | None,
    video_pts_s: ArrayLike | None,
    video_signal: ArrayLike | None,
) -> tuple[FloatArray | None, FloatArray | None, FloatArray | None, FloatArray | None]:
    if video_pts_s is None:
        video_time = None
    else:
        video_time = np.asarray(video_pts_s, dtype=np.float64)
        if video_time.ndim != 1 or video_time.size < 2:
            raise ValueError("video PTS must contain at least two one-dimensional timestamps")
        if np.any(~np.isfinite(video_time)) or np.any(np.diff(video_time) <= 0.0):
            raise ValueError("video PTS must be finite and strictly increasing")
    signal_supplied = tuple(value is not None for value in (imu_times_s, imu_signal, video_signal))
    if any(signal_supplied) and (not all(signal_supplied) or video_time is None):
        raise ValueError("signal synchronization requires both timelines and both signals")
    if not any(signal_supplied):
        return None, None, video_time, None
    imu_time = np.asarray(imu_times_s, dtype=np.float64)
    imu_value = np.asarray(imu_signal, dtype=np.float64)
    video_value = np.asarray(video_signal, dtype=np.float64)
    if imu_time.ndim != 1:
        raise ValueError("synchronization timelines must be one-dimensional")
    assert video_time is not None
    if imu_value.shape != imu_time.shape or video_value.shape != video_time.shape:
        raise ValueError("synchronization signals must match their timelines")
    if np.any(~np.isfinite(imu_time)) or np.any(np.diff(imu_time) <= 0.0):
        raise ValueError("IMU synchronization timestamps must be finite and strictly increasing")
    if np.any(~np.isfinite(video_time)) or np.any(np.diff(video_time) <= 0.0):
        raise ValueError("video PTS must be finite and strictly increasing")
    if np.count_nonzero(np.isfinite(imu_value)) < 4 or np.count_nonzero(np.isfinite(video_value)) < 4:
        raise ValueError("synchronization signals require at least four observed values")
    return imu_time, imu_value, video_time, video_value


def _apply_trim_window(
    imu_time: FloatArray,
    imu_value: FloatArray,
    video_time: FloatArray,
    video_value: FloatArray,
    window: SynchronizationWindow,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    imu_mask = (imu_time >= window.imu_start_s) & (imu_time <= window.imu_stop_s)
    video_mask = (video_time >= window.video_start_s) & (video_time <= window.video_stop_s)
    if np.count_nonzero(imu_mask & np.isfinite(imu_value)) < 4:
        raise ValueError("trim scenario leaves fewer than four observed IMU samples")
    if np.count_nonzero(video_mask & np.isfinite(video_value)) < 4:
        raise ValueError("trim scenario leaves fewer than four observed video samples")
    return imu_time[imu_mask], imu_value[imu_mask], video_time[video_mask], video_value[video_mask]


def _local_peak_models(
    imu_time: FloatArray,
    imu_value: FloatArray,
    video_time: FloatArray,
    video_value: FloatArray,
    *,
    initial_offset_s: float,
    max_offset_adjustment_s: float,
    minimum_prominence: float,
    maximum_candidates: int,
) -> tuple[
    tuple[str, SynchronizationModel, tuple[str, ...], tuple[tuple[str, ParameterValue], ...]],
    ...,
]:
    imu_peaks = _finite_peak_indices(imu_value, minimum_prominence)
    video_peaks = _finite_peak_indices(video_value, minimum_prominence)
    pairs: list[tuple[float, float, int, int, float]] = []
    for imu_index, imu_prominence in imu_peaks:
        for video_index, video_prominence in video_peaks:
            offset = float(video_time[video_index] - imu_time[imu_index])
            distance = abs(offset - initial_offset_s)
            if distance <= max_offset_adjustment_s:
                support = float(np.clip(min(imu_prominence, video_prominence) / 2.0, 0.0, 1.0))
                pairs.append((distance, -support, imu_index, video_index, offset))
    output = []
    for rank, (_, negative_support, imu_index, video_index, offset) in enumerate(
        sorted(pairs)[:maximum_candidates]
    ):
        support = -negative_support
        model = SynchronizationModel(
            scale=1.0,
            offset_s=offset,
            confidence=support,
            residual_s=float("nan"),
            method="bounded_local_peak_pair",
            diagnostics={
                "imu_peak_time_s": float(imu_time[imu_index]),
                "video_peak_time_s": float(video_time[video_index]),
                "offset_search_bounded": True,
                "timing_residual_identifiable": False,
                "hardware_synchronized": False,
                "independent_timing_validation": False,
            },
        )
        output.append(
            (
                f"peak-pair-{rank:02d}",
                model,
                (
                    f"IMU peak at {imu_time[imu_index]:.9f} s",
                    f"video peak at actual PTS {video_time[video_index]:.9f} s",
                ),
                (
                    ("imu_peak_index", int(imu_index)),
                    ("video_peak_index", int(video_index)),
                    ("offset_s", offset),
                ),
            )
        )
    return tuple(output)


def _finite_peak_indices(signal: FloatArray, minimum_prominence: float) -> tuple[tuple[int, float], ...]:
    valid_indices = np.flatnonzero(np.isfinite(signal))
    if valid_indices.size < 3:
        return ()
    breaks = np.flatnonzero(np.diff(valid_indices) != 1)
    groups = np.split(valid_indices, breaks + 1)
    finite = signal[np.isfinite(signal)]
    centre = float(np.median(finite))
    scale = float(np.std(finite))
    if scale <= 1e-12:
        return ()
    output: list[tuple[int, float]] = []
    for group in groups:
        if group.size < 3:
            continue
        normalized_magnitude = np.abs((signal[group] - centre) / scale)
        peaks, properties = find_peaks(normalized_magnitude, prominence=minimum_prominence)
        output.extend(
            (int(group[index]), float(prominence))
            for index, prominence in zip(peaks, properties["prominences"], strict=True)
        )
    return tuple(output)


def _variant_model(
    base: SynchronizationModel,
    *,
    scale: float | None = None,
    offset_s: float | None = None,
    method: str,
    diagnostics: dict[str, Any],
) -> SynchronizationModel:
    return SynchronizationModel(
        scale=base.scale if scale is None else scale,
        offset_s=base.offset_s if offset_s is None else offset_s,
        confidence=base.confidence,
        residual_s=base.residual_s,
        method=method,
        anchors=base.anchors,
        diagnostics=dict(base.diagnostics) | diagnostics,
    )


def _actual_pts_step(video_pts: FloatArray, reference_video_time_s: float, step: int) -> float:
    if reference_video_time_s < video_pts[0] or reference_video_time_s > video_pts[-1]:
        raise ValueError("mapped perturbation reference lies outside retained video PTS")
    nearest = int(np.argmin(np.abs(video_pts - reference_video_time_s)))
    target = nearest + int(step)
    if target < 0 or target >= video_pts.size:
        raise ValueError("requested frame perturbation falls outside retained video PTS")
    return float(video_pts[target] - video_pts[nearest])


def _imu_pivot(
    anchors: tuple[SynchronizationAnchor, ...],
    imu_time: FloatArray | None,
    imu_movements: tuple[MovementEvent, ...],
) -> float:
    if anchors:
        return float(np.median([anchor.imu_time_s for anchor in anchors]))
    if imu_time is not None:
        return float(np.median(imu_time))
    if imu_movements:
        return float(np.median([event.time_s for event in imu_movements]))
    return 0.0


def _pts_summary(video_time: FloatArray | None) -> dict[str, float | bool | None]:
    if video_time is None or video_time.size < 2:
        return {
            "minimum_interval_s": None,
            "median_interval_s": None,
            "maximum_interval_s": None,
            "irregular": False,
        }
    intervals = np.diff(video_time)
    median = float(np.median(intervals))
    return {
        "minimum_interval_s": float(np.min(intervals)),
        "median_interval_s": median,
        "maximum_interval_s": float(np.max(intervals)),
        "irregular": bool(np.max(np.abs(intervals - median)) > max(1e-9, abs(median) * 1e-4)),
    }


def _equally_defensible_groups(
    candidates: tuple[SynchronizationCandidate, ...],
    tolerance: float,
) -> tuple[tuple[str, ...], ...]:
    groups: list[tuple[str, ...]] = []
    bases = sorted({candidate.confidence_basis for candidate in candidates})
    for basis in bases:
        remaining = sorted(
            (candidate for candidate in candidates if candidate.confidence_basis == basis),
            key=lambda item: (-item.confidence, item.candidate_id),
        )
        while remaining:
            reference = remaining[0]
            group = tuple(
                item.candidate_id
                for item in remaining
                if abs(item.confidence - reference.confidence) <= tolerance
            )
            if len(group) > 1:
                groups.append(group)
            members = set(group)
            remaining = [item for item in remaining if item.candidate_id not in members]
    return tuple(groups)


__all__ = [
    "AlignedCrossModalCandidate",
    "CapstoneSynchronizationAggregate",
    "CandidateMetricEvaluation",
    "MovementEvent",
    "MovementMatch",
    "MovementMatchAudit",
    "NeutralMarkerAlternative",
    "SynchronizationAttemptFailure",
    "SynchronizationCandidate",
    "SynchronizationCapstoneBindings",
    "SynchronizationEnsemble",
    "SynchronizationMetricEnsemble",
    "SynchronizationTrialEvidence",
    "SynchronizationWindow",
    "audit_movement_matching",
    "build_capstone_synchronization_aggregate",
    "enumerate_synchronization_candidates",
    "synchronization_candidate_id",
    "export_capstone_synchronization_aggregate",
    "propagate_cross_modal_metric",
]
