"""Strict, immutable Stage K acceptance-criteria evidence.

This module deliberately contains no prose-only acceptance path.  A locked
artifact consists of typed numerical rows, an explicit pilot evidence basis,
and immutable protocol/configuration bindings.  The canonical semantic digest
can be bound by the validation protocol before held-out evaluation starts.

The ``protocol_binding_sha256`` is the immutable protocol identity available
before the criteria document is locked (for example, a pre-lock protocol
contract digest).  It is intentionally distinct from a final protocol digest
that embeds the criteria document's byte hash, avoiding a circular hash.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any

ACCEPTANCE_CRITERIA_SCHEMA = "cervical_imu_lab.acceptance_criteria.v1"

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$")
_EXTERNAL_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:[._-][A-Za-z0-9]+)*$")
_VERSION_PATTERN = re.compile(r"^(?:v)?[0-9]+(?:\.[0-9]+){0,3}(?:-[a-z0-9]+(?:[.-][a-z0-9]+)*)?$")
_PLACEHOLDER_IDENTIFIERS = frozenset(
    {
        "generic",
        "n-a",
        "na",
        "none",
        "not_applicable",
        "not_specified",
        "tbd",
        "todo",
        "unknown",
        "unspecified",
    }
)


class AcceptanceComparator(StrEnum):
    """Unambiguous one-sided numerical acceptance operators."""

    LESS_THAN = "less_than"
    LESS_THAN_OR_EQUAL = "less_than_or_equal"
    GREATER_THAN = "greater_than"
    GREATER_THAN_OR_EQUAL = "greater_than_or_equal"


class AcceptanceUnit(StrEnum):
    """Canonical units supported by the Stage K numerical evidence."""

    PIXEL = "px"
    DEGREE = "deg"
    MILLIMETRE = "mm"
    FRACTION = "fraction_0_1"
    SECOND = "s"
    FRAME = "frame"
    COUNT = "count"
    FRAME_PER_SECOND = "frame_per_s"
    MEBIBYTE = "MiB"
    CORRECTION_PER_MINUTE = "correction_per_min"


class AcceptanceCriteriaValidationError(ValueError):
    """Raised when a criteria artifact is ambiguous, mutable, or unbound."""


def _identifier(value: object, *, label: str) -> str:
    if not isinstance(value, str):
        raise AcceptanceCriteriaValidationError(f"{label} must be a string identifier")
    prepared = value.strip()
    if (
        prepared != value
        or not _IDENTIFIER_PATTERN.fullmatch(prepared)
        or prepared.casefold() in _PLACEHOLDER_IDENTIFIERS
    ):
        raise AcceptanceCriteriaValidationError(f"{label} must be a canonical, non-placeholder identifier")
    return prepared


def _external_identifier(value: object, *, label: str) -> str:
    """Validate a retained corpus identifier without changing its case."""

    if not isinstance(value, str):
        raise AcceptanceCriteriaValidationError(f"{label} must be a string identifier")
    prepared = value.strip()
    if (
        prepared != value
        or not _EXTERNAL_IDENTIFIER_PATTERN.fullmatch(prepared)
        or prepared.casefold() in _PLACEHOLDER_IDENTIFIERS
    ):
        raise AcceptanceCriteriaValidationError(f"{label} must be a canonical, non-placeholder identifier")
    return prepared


def _protocol_version(value: object) -> str:
    if not isinstance(value, str) or value.strip() != value or not _VERSION_PATTERN.fullmatch(value):
        raise AcceptanceCriteriaValidationError(
            "protocol version must be a canonical numeric version identifier"
        )
    return value


def _sha256(value: object, *, label: str) -> str:
    if not isinstance(value, str):
        raise AcceptanceCriteriaValidationError(f"{label} must be a SHA-256 string")
    prepared = value.lower()
    if value != prepared or not _SHA256_PATTERN.fullmatch(prepared):
        raise AcceptanceCriteriaValidationError(f"{label} must be lowercase hexadecimal SHA-256")
    return prepared


def _aware_utc(value: object, *, label: str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except (TypeError, ValueError) as exc:
            raise AcceptanceCriteriaValidationError(f"{label} must be an ISO-8601 timestamp") from exc
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise AcceptanceCriteriaValidationError(f"{label} must be timezone-aware")
    return value.astimezone(UTC)


def _finite_number(value: object, *, label: str, nonnegative: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise AcceptanceCriteriaValidationError(f"{label} must be a JSON number")
    prepared = float(value)
    if not math.isfinite(prepared) or (nonnegative and prepared < 0.0):
        qualifier = "non-negative finite" if nonnegative else "finite"
        raise AcceptanceCriteriaValidationError(f"{label} must be a {qualifier} number")
    return prepared


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _require_exact_keys(
    payload: Mapping[str, Any],
    expected: set[str],
    *,
    label: str,
) -> None:
    observed = set(payload)
    if observed != expected:
        missing = sorted(expected - observed)
        unknown = sorted(observed - expected)
        raise AcceptanceCriteriaValidationError(
            f"{label} fields are not canonical; missing={missing}, unknown={unknown}"
        )


@dataclass(frozen=True, slots=True)
class AcceptanceCriterion:
    """One numeric, pilot-bound acceptance decision."""

    criterion_id: str
    estimand_id: str
    statistic_id: str
    comparator: AcceptanceComparator
    threshold: float
    unit: AcceptanceUnit
    pilot_basis_id: str
    threshold_derivation_id: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "criterion_id",
            _identifier(self.criterion_id, label="criterion id"),
        )
        object.__setattr__(
            self,
            "estimand_id",
            _identifier(self.estimand_id, label="estimand id"),
        )
        object.__setattr__(
            self,
            "statistic_id",
            _identifier(self.statistic_id, label="statistic id"),
        )
        object.__setattr__(
            self,
            "pilot_basis_id",
            _identifier(self.pilot_basis_id, label="pilot-basis id"),
        )
        object.__setattr__(
            self,
            "threshold_derivation_id",
            _identifier(self.threshold_derivation_id, label="threshold-derivation id"),
        )
        try:
            comparator = AcceptanceComparator(self.comparator)
        except (TypeError, ValueError) as exc:
            raise AcceptanceCriteriaValidationError(
                "criterion comparator must be an explicit supported operator"
            ) from exc
        try:
            unit = AcceptanceUnit(self.unit)
        except ValueError as exc:
            raise AcceptanceCriteriaValidationError(
                "criterion unit must be an explicit canonical unit"
            ) from exc
        threshold = _finite_number(self.threshold, label="criterion threshold")
        if unit is AcceptanceUnit.FRACTION and threshold > 1.0:
            raise AcceptanceCriteriaValidationError(
                "fraction acceptance thresholds must lie between zero and one"
            )
        object.__setattr__(self, "comparator", comparator)
        object.__setattr__(self, "threshold", threshold)
        object.__setattr__(self, "unit", unit)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "criterion_id": self.criterion_id,
            "estimand_id": self.estimand_id,
            "statistic_id": self.statistic_id,
            "comparator": self.comparator.value,
            "threshold": self.threshold,
            "unit": self.unit.value,
            "pilot_basis_id": self.pilot_basis_id,
            "threshold_derivation_id": self.threshold_derivation_id,
        }

    def accepts(self, observed_value: int | float) -> bool:
        """Evaluate a finite observed value using the exact locked comparator."""

        observed = _finite_number(
            observed_value,
            label=f"observed value for {self.criterion_id}",
        )
        if self.comparator is AcceptanceComparator.LESS_THAN:
            return observed < self.threshold
        if self.comparator is AcceptanceComparator.LESS_THAN_OR_EQUAL:
            return observed <= self.threshold
        if self.comparator is AcceptanceComparator.GREATER_THAN:
            return observed > self.threshold
        return observed >= self.threshold


@dataclass(frozen=True, slots=True)
class PilotEvidenceBasis:
    """Immutable evidence from the pilot partition used to set thresholds."""

    basis_id: str
    pilot_trial_ids: tuple[str, ...]
    pilot_evidence_sha256: str
    pilot_summary_sha256: str
    derivation_protocol_id: str
    completed_at_utc: datetime

    def __post_init__(self) -> None:
        basis_id = _identifier(self.basis_id, label="pilot-basis id")
        derivation = _identifier(
            self.derivation_protocol_id,
            label="pilot derivation-protocol id",
        )
        trials = tuple(
            sorted(_external_identifier(value, label="pilot trial id") for value in self.pilot_trial_ids)
        )
        if not trials or len(trials) != len(set(trials)):
            raise AcceptanceCriteriaValidationError(
                "pilot basis requires unique, prespecified pilot trial ids"
            )
        object.__setattr__(self, "basis_id", basis_id)
        object.__setattr__(self, "pilot_trial_ids", trials)
        object.__setattr__(
            self,
            "pilot_evidence_sha256",
            _sha256(self.pilot_evidence_sha256, label="pilot evidence SHA-256"),
        )
        object.__setattr__(
            self,
            "pilot_summary_sha256",
            _sha256(self.pilot_summary_sha256, label="pilot summary SHA-256"),
        )
        object.__setattr__(self, "derivation_protocol_id", derivation)
        object.__setattr__(
            self,
            "completed_at_utc",
            _aware_utc(self.completed_at_utc, label="pilot completion time"),
        )

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "basis_id": self.basis_id,
            "pilot_trial_ids": list(self.pilot_trial_ids),
            "pilot_evidence_sha256": self.pilot_evidence_sha256,
            "pilot_summary_sha256": self.pilot_summary_sha256,
            "derivation_protocol_id": self.derivation_protocol_id,
            "completed_at_utc": self.completed_at_utc.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class AcceptanceCriteriaBindings:
    """Protocol and complete execution-configuration identities."""

    protocol_id: str
    protocol_version: str
    protocol_binding_sha256: str
    partition_manifest_sha256: str
    configuration_matrix_sha256: str
    expected_configuration_sha256: tuple[str, ...]

    def __post_init__(self) -> None:
        protocol_id = _identifier(self.protocol_id, label="protocol id")
        protocol_version = _protocol_version(self.protocol_version)
        configurations = tuple(
            sorted(
                _sha256(value, label="execution configuration SHA-256")
                for value in self.expected_configuration_sha256
            )
        )
        if not configurations or len(configurations) != len(set(configurations)):
            raise AcceptanceCriteriaValidationError(
                "criteria bindings require unique expected execution configurations"
            )
        object.__setattr__(self, "protocol_id", protocol_id)
        object.__setattr__(self, "protocol_version", protocol_version)
        object.__setattr__(
            self,
            "protocol_binding_sha256",
            _sha256(self.protocol_binding_sha256, label="protocol binding SHA-256"),
        )
        object.__setattr__(
            self,
            "partition_manifest_sha256",
            _sha256(self.partition_manifest_sha256, label="partition-manifest SHA-256"),
        )
        object.__setattr__(
            self,
            "configuration_matrix_sha256",
            _sha256(self.configuration_matrix_sha256, label="configuration-matrix SHA-256"),
        )
        object.__setattr__(self, "expected_configuration_sha256", configurations)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "protocol_version": self.protocol_version,
            "protocol_binding_sha256": self.protocol_binding_sha256,
            "partition_manifest_sha256": self.partition_manifest_sha256,
            "configuration_matrix_sha256": self.configuration_matrix_sha256,
            "expected_configuration_sha256": list(self.expected_configuration_sha256),
        }


@dataclass(frozen=True, slots=True)
class AcceptanceCriteriaArtifact:
    """Canonical, already-locked numerical criteria artifact."""

    criteria_set_id: str
    created_at_utc: datetime
    locked_at_utc: datetime
    pilot_basis: PilotEvidenceBasis
    bindings: AcceptanceCriteriaBindings
    expected_estimand_ids: tuple[str, ...]
    criteria: tuple[AcceptanceCriterion, ...]

    def __post_init__(self) -> None:
        criteria_set_id = _identifier(self.criteria_set_id, label="criteria-set id")
        created = _aware_utc(self.created_at_utc, label="criteria creation time")
        locked = _aware_utc(self.locked_at_utc, label="criteria lock time")
        estimands = tuple(
            sorted(_identifier(value, label="expected estimand id") for value in self.expected_estimand_ids)
        )
        rows = tuple(sorted(self.criteria, key=lambda row: row.criterion_id))
        if not estimands or len(estimands) != len(set(estimands)):
            raise AcceptanceCriteriaValidationError("criteria artifact requires unique expected estimands")
        if not rows or len(rows) != len({row.criterion_id for row in rows}):
            raise AcceptanceCriteriaValidationError(
                "criteria artifact requires unique numerical criterion ids"
            )
        row_estimands = {row.estimand_id for row in rows}
        if row_estimands != set(estimands):
            raise AcceptanceCriteriaValidationError(
                "criteria rows must cover exactly the predeclared estimand manifest"
            )
        if any(row.pilot_basis_id != self.pilot_basis.basis_id for row in rows):
            raise AcceptanceCriteriaValidationError(
                "every numerical criterion must bind the artifact's pilot evidence basis"
            )
        if self.pilot_basis.completed_at_utc < created:
            raise AcceptanceCriteriaValidationError(
                "pilot evidence cannot be completed before criteria creation"
            )
        if locked <= self.pilot_basis.completed_at_utc:
            raise AcceptanceCriteriaValidationError(
                "criteria must be locked strictly after pilot evidence is completed"
            )
        object.__setattr__(self, "criteria_set_id", criteria_set_id)
        object.__setattr__(self, "created_at_utc", created)
        object.__setattr__(self, "locked_at_utc", locked)
        object.__setattr__(self, "expected_estimand_ids", estimands)
        object.__setattr__(self, "criteria", rows)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": ACCEPTANCE_CRITERIA_SCHEMA,
            "criteria_set_id": self.criteria_set_id,
            "created_at_utc": self.created_at_utc.isoformat(),
            "locked_at_utc": self.locked_at_utc.isoformat(),
            "pilot_basis": self.pilot_basis.canonical_payload(),
            "bindings": self.bindings.canonical_payload(),
            "expected_estimand_ids": list(self.expected_estimand_ids),
            "criteria": [row.canonical_payload() for row in self.criteria],
            "scientific_scope": {
                "numeric_criteria_required": True,
                "pilot_informed": True,
                "locked_before_evaluation_required": True,
                "generic_text_is_acceptance_evidence": False,
                "imu_agreement_used_for_video_method_selection": False,
            },
        }

    @property
    def artifact_sha256(self) -> str:
        return _canonical_sha256(self.canonical_payload())

    @property
    def criteria_by_id(self) -> Mapping[str, AcceptanceCriterion]:
        return MappingProxyType({row.criterion_id: row for row in self.criteria})

    def to_dict(self) -> dict[str, Any]:
        return {**self.canonical_payload(), "artifact_sha256": self.artifact_sha256}


_TOP_LEVEL_FIELDS = {
    "schema",
    "criteria_set_id",
    "created_at_utc",
    "locked_at_utc",
    "pilot_basis",
    "bindings",
    "expected_estimand_ids",
    "criteria",
    "scientific_scope",
    "artifact_sha256",
}
_PILOT_FIELDS = {
    "basis_id",
    "pilot_trial_ids",
    "pilot_evidence_sha256",
    "pilot_summary_sha256",
    "derivation_protocol_id",
    "completed_at_utc",
}
_BINDING_FIELDS = {
    "protocol_id",
    "protocol_version",
    "protocol_binding_sha256",
    "partition_manifest_sha256",
    "configuration_matrix_sha256",
    "expected_configuration_sha256",
}
_CRITERION_FIELDS = {
    "criterion_id",
    "estimand_id",
    "statistic_id",
    "comparator",
    "threshold",
    "unit",
    "pilot_basis_id",
    "threshold_derivation_id",
}
_SCIENTIFIC_SCOPE = {
    "numeric_criteria_required": True,
    "pilot_informed": True,
    "locked_before_evaluation_required": True,
    "generic_text_is_acceptance_evidence": False,
    "imu_agreement_used_for_video_method_selection": False,
}


def validate_acceptance_criteria_artifact(
    payload: Mapping[str, Any],
    *,
    expected_artifact_sha256: str | None = None,
    expected_protocol_binding_sha256: str | None = None,
    expected_configuration_matrix_sha256: str | None = None,
    expected_configuration_sha256: Sequence[str] | None = None,
    evaluation_started_at_utc: datetime | None = None,
) -> AcceptanceCriteriaArtifact:
    """Parse and cross-check a canonical locked artifact.

    Passing ``expected_artifact_sha256`` is the strict post-lock substitution
    guard: even a changed document with a recomputed self-hash is rejected.
    ``evaluation_started_at_utc`` must be strictly later than the lock time.
    """

    if not isinstance(payload, Mapping):
        raise AcceptanceCriteriaValidationError("acceptance criteria must be a JSON object")
    _require_exact_keys(payload, _TOP_LEVEL_FIELDS, label="acceptance-criteria artifact")
    if payload.get("schema") != ACCEPTANCE_CRITERIA_SCHEMA:
        raise AcceptanceCriteriaValidationError("unsupported acceptance-criteria schema")
    if payload.get("scientific_scope") != _SCIENTIFIC_SCOPE:
        raise AcceptanceCriteriaValidationError(
            "acceptance-criteria scientific scope is incomplete or ambiguous"
        )
    pilot_payload = payload.get("pilot_basis")
    binding_payload = payload.get("bindings")
    criterion_payloads = payload.get("criteria")
    if not isinstance(pilot_payload, Mapping) or not isinstance(binding_payload, Mapping):
        raise AcceptanceCriteriaValidationError("pilot basis and bindings must be JSON objects")
    if not isinstance(criterion_payloads, list):
        raise AcceptanceCriteriaValidationError("criteria must be a canonical JSON list")
    _require_exact_keys(pilot_payload, _PILOT_FIELDS, label="pilot basis")
    _require_exact_keys(binding_payload, _BINDING_FIELDS, label="criteria bindings")
    for index, row in enumerate(criterion_payloads):
        if not isinstance(row, Mapping):
            raise AcceptanceCriteriaValidationError(f"criterion {index} must be a JSON object")
        _require_exact_keys(row, _CRITERION_FIELDS, label=f"criterion {index}")

    pilot = PilotEvidenceBasis(**dict(pilot_payload))
    bindings = AcceptanceCriteriaBindings(**dict(binding_payload))
    criteria = tuple(AcceptanceCriterion(**dict(row)) for row in criterion_payloads)
    artifact = AcceptanceCriteriaArtifact(
        criteria_set_id=payload["criteria_set_id"],
        created_at_utc=payload["created_at_utc"],
        locked_at_utc=payload["locked_at_utc"],
        pilot_basis=pilot,
        bindings=bindings,
        expected_estimand_ids=tuple(payload["expected_estimand_ids"]),
        criteria=criteria,
    )
    supplied_hash = _sha256(payload.get("artifact_sha256"), label="artifact SHA-256")
    if supplied_hash != artifact.artifact_sha256:
        raise AcceptanceCriteriaValidationError(
            "acceptance-criteria hash does not bind the canonical numerical document"
        )
    if payload != artifact.to_dict():
        raise AcceptanceCriteriaValidationError(
            "acceptance-criteria document is valid but not in canonical form"
        )
    if expected_artifact_sha256 is not None and supplied_hash != _sha256(
        expected_artifact_sha256,
        label="expected artifact SHA-256",
    ):
        raise AcceptanceCriteriaValidationError(
            "acceptance-criteria artifact differs from the prelocked semantic digest"
        )
    if expected_protocol_binding_sha256 is not None and (
        bindings.protocol_binding_sha256
        != _sha256(expected_protocol_binding_sha256, label="expected protocol binding SHA-256")
    ):
        raise AcceptanceCriteriaValidationError("acceptance criteria bind another protocol")
    if expected_configuration_matrix_sha256 is not None and (
        bindings.configuration_matrix_sha256
        != _sha256(
            expected_configuration_matrix_sha256,
            label="expected configuration-matrix SHA-256",
        )
    ):
        raise AcceptanceCriteriaValidationError("acceptance criteria bind another configuration matrix")
    if expected_configuration_sha256 is not None:
        expected_configurations = tuple(
            sorted(
                _sha256(value, label="expected execution configuration SHA-256")
                for value in expected_configuration_sha256
            )
        )
        if bindings.expected_configuration_sha256 != expected_configurations:
            raise AcceptanceCriteriaValidationError(
                "acceptance criteria do not bind the complete expected configuration set"
            )
    if evaluation_started_at_utc is not None:
        started = _aware_utc(evaluation_started_at_utc, label="evaluation start time")
        if started <= artifact.locked_at_utc:
            raise AcceptanceCriteriaValidationError(
                "acceptance criteria must be locked before evaluation starts"
            )
    return artifact


def export_acceptance_criteria_artifact(
    artifact: AcceptanceCriteriaArtifact,
    destination: str | Path,
) -> Path:
    """Write canonical hash-bearing JSON without changing the locked artifact."""

    path = Path(destination)
    if path.suffix.lower() != ".json":
        path = path / "acceptance_criteria.json"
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


def load_acceptance_criteria_artifact(
    source: str | Path,
    **validation_expectations: Any,
) -> AcceptanceCriteriaArtifact:
    """Load JSON and apply the same strict semantic/cross-binding validation."""

    path = Path(source)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AcceptanceCriteriaValidationError(
            "acceptance-criteria artifact is not readable canonical JSON"
        ) from exc
    return validate_acceptance_criteria_artifact(payload, **validation_expectations)


__all__ = [
    "ACCEPTANCE_CRITERIA_SCHEMA",
    "AcceptanceComparator",
    "AcceptanceCriteriaArtifact",
    "AcceptanceCriteriaBindings",
    "AcceptanceCriteriaValidationError",
    "AcceptanceCriterion",
    "AcceptanceUnit",
    "PilotEvidenceBasis",
    "export_acceptance_criteria_artifact",
    "load_acceptance_criteria_artifact",
    "validate_acceptance_criteria_artifact",
]
