"""Immutable, versioned protocol contracts for video-tracker validation.

The protocol binds whole-trial chronological partitions, declared processing
configurations, explicit estimands, and a reviewer design before validation is
used for method selection.  It stores no invented acceptance thresholds and
forbids IMU agreement from selecting a video method.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_VERSION_PATTERN = re.compile(r"^(?:0|[1-9]\d*)\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")
ANNOTATION_SELECTION_RULE = "chronologically_even_within_investigator_screened_stratum"
REQUIRED_ANNOTATION_STRATA = frozenset(
    {
        "clean_visible",
        "motion_blur",
        "holder_overlap",
        "partial_occlusion",
        "movement_extreme",
    }
)
REQUIRED_CAPSTONE_REGRESSION_INVARIANTS = frozenset(
    {
        "coordinate_roundtrip",
        "link_length",
        "missingness_preserved",
    }
)

GEOMETRY_SENSITIVITY_SCHEMA = "geometry_sensitivity.v1"
GEOMETRY_SENSITIVITY_NOMINAL_LEVELS: Mapping[str, float | int] = MappingProxyType(
    {
        "holder_dimension_factor": 1.0,
        "center_offset_parallel_delta_mm": 0.0,
        "center_offset_normal_delta_mm": 0.0,
        "camera_facing_sign": 1,
        "initial_horizontal_translation_mm": 0.0,
        "inter_holder_spacing_factor": 1.0,
        "link_length_factor": 1.0,
        "apparent_scale_factor": 1.0,
    }
)
GEOMETRY_SENSITIVITY_WAIVER_REASON_CODES = frozenset(
    {
        "bounded_by_independent_evidence",
        "factor_not_applicable_to_declared_estimand",
        "physically_fixed_by_traceable_metrology",
    }
)


def _digest(value: Any) -> str:
    encoded = json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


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


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


def _sha256(value: str, *, label: str) -> str:
    digest = str(value).strip().lower()
    if not _SHA256_PATTERN.fullmatch(digest):
        raise ValueError(f"{label} must contain exactly 64 hexadecimal characters")
    return digest


def _aware(value: datetime, *, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must include an explicit timezone")
    return value


def _canonical_geometry_scenario_payload(
    scenario_id: str,
    value: Mapping[str, Any],
) -> dict[str, Any]:
    required = {
        "schema",
        "scenario_id",
        *GEOMETRY_SENSITIVITY_NOMINAL_LEVELS,
        "hypothesis",
    }
    if set(value) != required:
        raise ValueError(
            "geometry scenario payload must contain exactly the canonical v1 fields"
        )
    identifier = str(value.get("scenario_id", "")).strip()
    hypothesis = str(value.get("hypothesis", "")).strip()
    if (
        value.get("schema") != GEOMETRY_SENSITIVITY_SCHEMA
        or not identifier
        or identifier != scenario_id
        or not hypothesis
    ):
        raise ValueError("geometry scenario payload has an invalid schema or identity")
    numeric: dict[str, float | int] = {}
    for factor_id in GEOMETRY_SENSITIVITY_NOMINAL_LEVELS:
        raw = value.get(factor_id)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"geometry scenario factor {factor_id!r} must be numeric")
        if not math.isfinite(float(raw)):
            raise ValueError(f"geometry scenario factor {factor_id!r} must be finite")
        if factor_id == "camera_facing_sign":
            if int(raw) != raw or int(raw) not in {-1, 1}:
                raise ValueError("camera_facing_sign must be exactly -1 or +1")
            numeric[factor_id] = int(raw)
        else:
            numeric[factor_id] = float(raw)
    for factor_id in (
        "holder_dimension_factor",
        "inter_holder_spacing_factor",
        "link_length_factor",
        "apparent_scale_factor",
    ):
        if numeric[factor_id] <= 0.0:
            raise ValueError(f"geometry scenario factor {factor_id!r} must be positive")
    return {
        "schema": GEOMETRY_SENSITIVITY_SCHEMA,
        "scenario_id": identifier,
        **numeric,
        "hypothesis": hypothesis,
    }


def _canonical_geometry_factor_waiver(
    factor_id: str,
    value: Mapping[str, Any],
) -> dict[str, str]:
    required = {
        "factor_id",
        "reason_code",
        "scientific_justification",
        "evidence_sha256",
    }
    if set(value) != required or str(value.get("factor_id", "")).strip() != factor_id:
        raise ValueError("geometry factor waiver is not canonically identified")
    reason = str(value.get("reason_code", "")).strip()
    justification = str(value.get("scientific_justification", "")).strip()
    if reason not in GEOMETRY_SENSITIVITY_WAIVER_REASON_CODES:
        raise ValueError("geometry factor waiver has an unsupported reason code")
    if len(justification) < 60:
        raise ValueError(
            "geometry factor waiver requires a substantive scientific justification"
        )
    return {
        "factor_id": factor_id,
        "reason_code": reason,
        "scientific_justification": justification,
        "evidence_sha256": _sha256(
            str(value.get("evidence_sha256", "")),
            label="geometry factor-waiver evidence SHA-256",
        ),
    }


def validate_geometry_sensitivity_contract(
    *,
    scenario_payload_by_id: Mapping[str, Mapping[str, Any]],
    scenario_configuration_sha256_by_id: Mapping[str, str],
    factor_waivers_by_id: Mapping[str, Mapping[str, Any]] | None = None,
) -> Mapping[str, Any]:
    """Validate canonical K4 scenarios and minimum isolated factor coverage.

    Every continuous factor requires a nominal, isolated lower/negative and
    isolated upper/positive level.  Camera facing requires nominal ``+1`` and
    isolated ``-1``.  A missing factor may be waived only with a protocol-bound
    reason and evidence digest.  A nominal-only matrix is never sufficient.
    """

    if not isinstance(scenario_payload_by_id, Mapping) or not scenario_payload_by_id:
        raise ValueError("geometry sensitivity requires canonical scenario payloads")
    payloads: dict[str, dict[str, Any]] = {}
    for scenario_id, raw in scenario_payload_by_id.items():
        identifier = str(scenario_id).strip()
        if not identifier or not isinstance(raw, Mapping) or identifier in payloads:
            raise ValueError("geometry sensitivity scenario identities are invalid")
        payloads[identifier] = _canonical_geometry_scenario_payload(identifier, raw)
    payloads = dict(sorted(payloads.items()))
    derived_hashes = {
        scenario_id: _digest(payload) for scenario_id, payload in payloads.items()
    }
    declared_hashes = {
        str(scenario_id).strip(): _sha256(
            str(digest), label="geometry scenario configuration SHA-256"
        )
        for scenario_id, digest in scenario_configuration_sha256_by_id.items()
    }
    if (
        dict(sorted(declared_hashes.items())) != derived_hashes
        or len(set(derived_hashes.values())) != len(derived_hashes)
    ):
        raise ValueError("geometry scenario hashes do not bind the canonical payloads")

    nominal_ids = tuple(
        scenario_id
        for scenario_id, payload in payloads.items()
        if all(
            payload[factor_id] == nominal
            for factor_id, nominal in GEOMETRY_SENSITIVITY_NOMINAL_LEVELS.items()
        )
    )
    non_nominal_ids = tuple(
        scenario_id
        for scenario_id, payload in payloads.items()
        if scenario_id not in nominal_ids
    )
    if not nominal_ids:
        raise ValueError("geometry sensitivity matrix lacks an exact nominal scenario")
    if not non_nominal_ids:
        raise ValueError("geometry sensitivity matrix cannot be nominal-only")

    waivers_raw = {} if factor_waivers_by_id is None else factor_waivers_by_id
    if not isinstance(waivers_raw, Mapping):
        raise ValueError("geometry factor waivers must be a mapping")
    waivers: dict[str, dict[str, str]] = {}
    for factor_id, raw in waivers_raw.items():
        identifier = str(factor_id).strip()
        if identifier not in GEOMETRY_SENSITIVITY_NOMINAL_LEVELS:
            raise ValueError("geometry factor waiver names an unknown factor")
        if not isinstance(raw, Mapping):
            raise ValueError("geometry factor waiver must be a mapping")
        waivers[identifier] = _canonical_geometry_factor_waiver(identifier, raw)
    waivers = dict(sorted(waivers.items()))

    coverage: dict[str, dict[str, Any]] = {}
    for factor_id, nominal in GEOMETRY_SENSITIVITY_NOMINAL_LEVELS.items():
        isolated = {
            scenario_id: payload
            for scenario_id, payload in payloads.items()
            if all(
                other == factor_id or payload[other] == other_nominal
                for other, other_nominal in GEOMETRY_SENSITIVITY_NOMINAL_LEVELS.items()
            )
        }
        lower_ids = tuple(
            scenario_id
            for scenario_id, payload in isolated.items()
            if payload[factor_id] < nominal
        )
        if factor_id == "camera_facing_sign":
            upper_ids = nominal_ids
            covered = bool(lower_ids)
            required_rule = "nominal_plus_isolated_reversed_sign"
        else:
            upper_ids = tuple(
                scenario_id
                for scenario_id, payload in isolated.items()
                if payload[factor_id] > nominal
            )
            covered = bool(lower_ids and upper_ids)
            required_rule = "nominal_plus_isolated_lower_and_upper"
        waiver = waivers.get(factor_id)
        if covered and waiver is not None:
            raise ValueError("covered geometry factors cannot also be waived")
        if not covered and waiver is None:
            raise ValueError(
                f"geometry sensitivity lacks required isolated levels for {factor_id!r}"
            )
        coverage[factor_id] = {
            "status": "covered" if covered else "waived",
            "required_level_rule": required_rule,
            "nominal_scenario_ids": list(nominal_ids),
            "isolated_lower_or_negative_scenario_ids": list(lower_ids),
            "isolated_upper_or_positive_scenario_ids": list(upper_ids),
            "waiver_sha256": None if waiver is None else _digest(waiver),
        }

    return {
        "scenario_payload_by_id": payloads,
        "scenario_configuration_sha256_by_id": derived_hashes,
        "factor_waivers_by_id": waivers,
        "factor_coverage_by_id": dict(sorted(coverage.items())),
    }


class PartitionRole(StrEnum):
    PILOT = "pilot"
    DEVELOPMENT = "development"
    HELD_OUT_VALIDATION = "held_out_validation"


_PARTITION_ORDER = {
    PartitionRole.PILOT: 0,
    PartitionRole.DEVELOPMENT: 1,
    PartitionRole.HELD_OUT_VALIDATION: 2,
}


@dataclass(frozen=True, slots=True)
class WholeTrialAssignment:
    """One complete trial interval assigned to exactly one evidence partition."""

    series_id: str
    trial_id: str
    source_video_name: str
    source_video_sha256: str
    chronological_index: int
    start_frame: int
    stop_frame: int
    start_pts: int
    stop_pts: int
    role: PartitionRole

    def __post_init__(self) -> None:
        series = self.series_id.strip().upper()
        trial = self.trial_id.strip()
        source = self.source_video_name.strip()
        if not series or not trial:
            raise ValueError("whole-trial assignment requires series and trial identifiers")
        if not source.lower().endswith(".mov"):
            raise ValueError("whole-trial validation partitions must reference original .MOV sources")
        if self.chronological_index < 0:
            raise ValueError("trial chronological index cannot be negative")
        if self.start_frame < 0 or self.stop_frame < self.start_frame:
            raise ValueError("whole-trial frame interval is invalid")
        if self.stop_pts < self.start_pts:
            raise ValueError("whole-trial PTS interval is invalid")
        object.__setattr__(self, "series_id", series)
        object.__setattr__(self, "trial_id", trial)
        object.__setattr__(self, "source_video_name", source)
        object.__setattr__(
            self,
            "source_video_sha256",
            _sha256(self.source_video_sha256, label="source-video SHA-256"),
        )
        object.__setattr__(self, "role", PartitionRole(self.role))

    @property
    def trial_key(self) -> tuple[str, str]:
        return self.series_id, self.trial_id


@dataclass(frozen=True, slots=True)
class ChronologicalPartitionManifest:
    """Leakage-resistant whole-trial chronological evidence partition."""

    manifest_id: str
    assignments: tuple[WholeTrialAssignment, ...]
    created_at_utc: datetime
    locked_at_utc: datetime | None = None
    strategy: str = "whole_trial_chronological_noninterleaved"

    def __post_init__(self) -> None:
        if not self.manifest_id.strip():
            raise ValueError("partition manifest identifier is required")
        created = _aware(self.created_at_utc, label="partition creation time")
        assignments = tuple(
            sorted(
                self.assignments,
                key=lambda row: (row.series_id, row.chronological_index, row.trial_id),
            )
        )
        if not assignments:
            raise ValueError("partition manifest requires at least one whole trial")
        trial_keys = [assignment.trial_key for assignment in assignments]
        if len(trial_keys) != len(set(trial_keys)):
            raise ValueError("a trial cannot be split across evidence partitions")
        per_series: dict[str, list[WholeTrialAssignment]] = {}
        for assignment in assignments:
            per_series.setdefault(assignment.series_id, []).append(assignment)
        for series, rows in per_series.items():
            chronology = [row.chronological_index for row in rows]
            if len(chronology) != len(set(chronology)):
                raise ValueError(f"series {series} contains duplicate chronological indices")
            role_order = [_PARTITION_ORDER[row.role] for row in rows]
            if role_order != sorted(role_order):
                raise ValueError(
                    f"series {series} interleaves later evidence roles with earlier development roles"
                )
            by_source: dict[tuple[str, str], list[WholeTrialAssignment]] = {}
            for row in rows:
                key = row.source_video_name, row.source_video_sha256
                by_source.setdefault(key, []).append(row)
            for source_rows in by_source.values():
                ordered = sorted(source_rows, key=lambda row: row.start_frame)
                if any(
                    previous.stop_frame >= current.start_frame
                    for previous, current in zip(ordered, ordered[1:], strict=False)
                ):
                    raise ValueError("whole-trial intervals overlap within one source video")
        locked = self.locked_at_utc
        if locked is not None:
            locked = _aware(locked, label="partition lock time")
            if locked < created:
                raise ValueError("partition cannot be locked before it is created")
        object.__setattr__(self, "manifest_id", self.manifest_id.strip())
        object.__setattr__(self, "assignments", assignments)
        object.__setattr__(self, "created_at_utc", created)
        object.__setattr__(self, "locked_at_utc", locked)

    @property
    def manifest_sha256(self) -> str:
        return _digest(
            {
                "manifest_id": self.manifest_id,
                "strategy": self.strategy,
                "assignments": self.assignments,
            }
        )

    @property
    def is_locked(self) -> bool:
        return self.locked_at_utc is not None

    def lock(self, locked_at_utc: datetime) -> ChronologicalPartitionManifest:
        if self.is_locked:
            raise ValueError("partition manifest is already locked")
        return replace(self, locked_at_utc=_aware(locked_at_utc, label="partition lock time"))


@dataclass(frozen=True, slots=True)
class DeclaredConfiguration:
    """One exact preprocessing/tracker configuration scheduled for comparison."""

    configuration_id: str
    backend_id: str
    preprocessing_profile_id: str
    software_version: str
    settings: Mapping[str, Any]
    declared_role: str = "candidate"

    def __post_init__(self) -> None:
        values = (
            self.configuration_id.strip(),
            self.backend_id.strip(),
            self.preprocessing_profile_id.strip(),
            self.software_version.strip(),
            self.declared_role.strip(),
        )
        if any(not value for value in values):
            raise ValueError("declared configuration identifiers and version are required")
        try:
            json.dumps(_jsonable(self.settings), sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("configuration settings must be finite JSON-compatible values") from exc
        object.__setattr__(self, "configuration_id", values[0])
        object.__setattr__(self, "backend_id", values[1])
        object.__setattr__(self, "preprocessing_profile_id", values[2])
        object.__setattr__(self, "software_version", values[3])
        object.__setattr__(self, "declared_role", values[4])
        object.__setattr__(self, "settings", _freeze(self.settings))

    @property
    def configuration_sha256(self) -> str:
        return _digest(self)

    @property
    def execution_sha256(self) -> str:
        """Hash numerical execution identity independently of the display row ID."""

        return _digest(
            {
                "backend_id": self.backend_id,
                "preprocessing_profile_id": self.preprocessing_profile_id,
                "software_version": self.software_version,
                "settings": self.settings,
            }
        )


@dataclass(frozen=True, slots=True)
class ConfigurationMatrix:
    matrix_id: str
    configurations: tuple[DeclaredConfiguration, ...]
    created_at_utc: datetime
    locked_at_utc: datetime | None = None

    def __post_init__(self) -> None:
        if not self.matrix_id.strip():
            raise ValueError("configuration matrix identifier is required")
        rows = tuple(sorted(self.configurations, key=lambda row: row.configuration_id))
        if not rows:
            raise ValueError("configuration matrix requires at least one declared candidate")
        identifiers = [row.configuration_id for row in rows]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("configuration identifiers must be unique")
        hashes = [row.execution_sha256 for row in rows]
        if len(hashes) != len(set(hashes)):
            raise ValueError("configuration matrix contains duplicate numerical configurations")
        created = _aware(self.created_at_utc, label="configuration-matrix creation time")
        locked = self.locked_at_utc
        if locked is not None:
            locked = _aware(locked, label="configuration-matrix lock time")
            if locked < created:
                raise ValueError("configuration matrix cannot be locked before it is created")
        object.__setattr__(self, "matrix_id", self.matrix_id.strip())
        object.__setattr__(self, "configurations", rows)
        object.__setattr__(self, "created_at_utc", created)
        object.__setattr__(self, "locked_at_utc", locked)

    @property
    def matrix_sha256(self) -> str:
        return _digest(
            {
                "matrix_id": self.matrix_id,
                "configurations": self.configurations,
            }
        )

    @property
    def is_locked(self) -> bool:
        return self.locked_at_utc is not None

    def lock(self, locked_at_utc: datetime) -> ConfigurationMatrix:
        if self.is_locked:
            raise ValueError("configuration matrix is already locked")
        return replace(self, locked_at_utc=_aware(locked_at_utc, label="matrix lock time"))


@dataclass(frozen=True, slots=True)
class GeometrySensitivityCellManifest:
    """Predeclared Cartesian K4 trial x execution-config x scenario cells."""

    manifest_id: str
    expected_held_out_trial_ids: tuple[str, ...]
    expected_execution_configuration_sha256: tuple[str, ...]
    scenario_payload_by_id: Mapping[str, Mapping[str, Any]]
    scenario_configuration_sha256_by_id: Mapping[str, str]
    created_at_utc: datetime
    factor_waivers_by_id: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    locked_at_utc: datetime | None = None
    factor_coverage_by_id: Mapping[str, Mapping[str, Any]] = field(
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        manifest_id = self.manifest_id.strip()
        trials = tuple(sorted(str(value).strip() for value in self.expected_held_out_trial_ids))
        configurations = tuple(
            sorted(
                _sha256(value, label="geometry execution configuration SHA-256")
                for value in self.expected_execution_configuration_sha256
            )
        )
        contract = validate_geometry_sensitivity_contract(
            scenario_payload_by_id=self.scenario_payload_by_id,
            scenario_configuration_sha256_by_id=(
                self.scenario_configuration_sha256_by_id
            ),
            factor_waivers_by_id=self.factor_waivers_by_id,
        )
        scenarios = contract["scenario_configuration_sha256_by_id"]
        if (
            not manifest_id
            or not trials
            or any(not value for value in trials)
            or len(trials) != len(set(trials))
            or not configurations
            or len(configurations) != len(set(configurations))
            or not scenarios
            or any(not key for key in scenarios)
            or len(scenarios.values()) != len(set(scenarios.values()))
        ):
            raise ValueError("geometry sensitivity manifest identities must be unique and nonempty")
        created = _aware(self.created_at_utc, label="geometry sensitivity creation time")
        locked = self.locked_at_utc
        if locked is not None:
            locked = _aware(locked, label="geometry sensitivity lock time")
            if locked < created:
                raise ValueError("geometry sensitivity cannot be locked before creation")
        object.__setattr__(self, "manifest_id", manifest_id)
        object.__setattr__(self, "expected_held_out_trial_ids", trials)
        object.__setattr__(self, "expected_execution_configuration_sha256", configurations)
        object.__setattr__(
            self,
            "scenario_payload_by_id",
            _freeze(contract["scenario_payload_by_id"]),
        )
        object.__setattr__(
            self,
            "scenario_configuration_sha256_by_id",
            _freeze(contract["scenario_configuration_sha256_by_id"]),
        )
        object.__setattr__(
            self, "factor_waivers_by_id", _freeze(contract["factor_waivers_by_id"])
        )
        object.__setattr__(
            self, "factor_coverage_by_id", _freeze(contract["factor_coverage_by_id"])
        )
        object.__setattr__(self, "created_at_utc", created)
        object.__setattr__(self, "locked_at_utc", locked)

    @property
    def expected_cells(self) -> tuple[Mapping[str, str], ...]:
        cells = []
        for trial_id in self.expected_held_out_trial_ids:
            for configuration in self.expected_execution_configuration_sha256:
                for scenario_id, scenario_sha in self.scenario_configuration_sha256_by_id.items():
                    identity = {
                        "trial_id": trial_id,
                        "execution_configuration_sha256": configuration,
                        "scenario_id": scenario_id,
                        "scenario_configuration_sha256": scenario_sha,
                    }
                    cells.append(MappingProxyType({**identity, "cell_id": _digest(identity)}))
        return tuple(cells)

    @property
    def expected_cell_ids(self) -> tuple[str, ...]:
        return tuple(str(cell["cell_id"]) for cell in self.expected_cells)

    @property
    def manifest_sha256(self) -> str:
        return _digest(
            {
                "manifest_id": self.manifest_id,
                "expected_held_out_trial_ids": self.expected_held_out_trial_ids,
                "expected_execution_configuration_sha256": (
                    self.expected_execution_configuration_sha256
                ),
                "scenario_configuration_sha256_by_id": (
                    self.scenario_configuration_sha256_by_id
                ),
                "scenario_payload_by_id": self.scenario_payload_by_id,
                "factor_waivers_by_id": self.factor_waivers_by_id,
                "factor_coverage_by_id": self.factor_coverage_by_id,
                "expected_cells": self.expected_cells,
            }
        )

    @property
    def is_locked(self) -> bool:
        return self.locked_at_utc is not None

    def lock(self, locked_at_utc: datetime) -> GeometrySensitivityCellManifest:
        if self.is_locked:
            raise ValueError("geometry sensitivity manifest is already locked")
        return replace(
            self,
            locked_at_utc=_aware(locked_at_utc, label="geometry sensitivity lock time"),
        )


class EstimandEvidenceSource(StrEnum):
    MANUAL_VIDEO_DISAGREEMENT = "manual_video_disagreement"
    OPERATIONAL_VIDEO_OUTCOME = "operational_video_outcome"
    IMU_COMPARISON = "imu_comparison_supplementary_only"


@dataclass(frozen=True, slots=True)
class MetricEstimand:
    """A declared scientific quantity; this is not an acceptance threshold."""

    estimand_id: str
    metric_name: str
    unit: str
    target_population: str
    observational_unit: str
    aggregation_rule: str
    missing_data_rule: str
    evidence_source: EstimandEvidenceSource
    used_for_method_selection: bool
    interpretation: str
    interpolation_counted_as_measurement: bool = False

    def __post_init__(self) -> None:
        text = (
            self.estimand_id.strip(),
            self.metric_name.strip(),
            self.unit.strip(),
            self.target_population.strip(),
            self.observational_unit.strip(),
            self.aggregation_rule.strip(),
            self.missing_data_rule.strip(),
            self.interpretation.strip(),
        )
        if any(not value for value in text):
            raise ValueError("metric estimand requires complete scientific definitions")
        source = EstimandEvidenceSource(self.evidence_source)
        if self.used_for_method_selection and source is EstimandEvidenceSource.IMU_COMPARISON:
            raise ValueError("IMU comparison cannot be a video-method selection estimand")
        if self.interpolation_counted_as_measurement:
            raise ValueError("interpolated coordinates cannot be counted as measured evidence")
        object.__setattr__(self, "estimand_id", text[0])
        object.__setattr__(self, "metric_name", text[1])
        object.__setattr__(self, "unit", text[2])
        object.__setattr__(self, "target_population", text[3])
        object.__setattr__(self, "observational_unit", text[4])
        object.__setattr__(self, "aggregation_rule", text[5])
        object.__setattr__(self, "missing_data_rule", text[6])
        object.__setattr__(self, "interpretation", text[7])
        object.__setattr__(self, "evidence_source", source)


@dataclass(frozen=True, slots=True)
class ReviewerSessionSpec:
    reviewer_id: str
    session_id: str
    repeat_index: int
    blinded_to_method_outputs: bool = True
    blinded_to_previous_session: bool = True

    def __post_init__(self) -> None:
        if not self.reviewer_id.strip() or not self.session_id.strip() or self.repeat_index < 0:
            raise ValueError("reviewer session requires reviewer/session identifiers and repeat index")
        if not self.blinded_to_method_outputs:
            raise ValueError("validation reviewers must be blinded to candidate method outputs")
        if self.repeat_index > 0 and not self.blinded_to_previous_session:
            raise ValueError("repeated-rater sessions must be blinded to previous annotations")
        object.__setattr__(self, "reviewer_id", self.reviewer_id.strip())
        object.__setattr__(self, "session_id", self.session_id.strip())


@dataclass(frozen=True, slots=True)
class ReviewerDesign:
    """Two independent reviewers or one reviewer in blinded repeated sessions."""

    sessions: tuple[ReviewerSessionSpec, ...]

    def __post_init__(self) -> None:
        sessions = tuple(
            sorted(self.sessions, key=lambda row: (row.reviewer_id, row.repeat_index, row.session_id))
        )
        identities = [(row.reviewer_id, row.session_id, row.repeat_index) for row in sessions]
        if not sessions or len(identities) != len(set(identities)):
            raise ValueError("reviewer design requires unique sessions")
        reviewer_repeats = [(row.reviewer_id, row.repeat_index) for row in sessions]
        if len(reviewer_repeats) != len(set(reviewer_repeats)):
            raise ValueError("one reviewer cannot assign the same repeat index to two sessions")
        reviewers = {row.reviewer_id for row in sessions}
        independent = len(reviewers) >= 2
        repeated = any(
            len({row.repeat_index for row in sessions if row.reviewer_id == reviewer}) >= 2
            for reviewer in reviewers
        )
        if not independent and not repeated:
            raise ValueError(
                "reviewer design requires two reviewers or blinded repeated sessions"
            )
        object.__setattr__(self, "sessions", sessions)

    @property
    def design_kind(self) -> str:
        reviewers = {row.reviewer_id for row in self.sessions}
        if len(reviewers) >= 2:
            return "independent_reviewers"
        return "blinded_repeated_rater"


class CriteriaState(StrEnum):
    DRAFT = "draft"
    PILOT_INFORMED = "pilot_informed"
    LOCKED = "locked"


@dataclass(frozen=True, slots=True)
class RegressionExecutionSpec:
    """Predeclared executable identity for one Stage K regression check.

    Passing regression evidence must be produced by a real pytest invocation.
    This excludes a zero-exit no-op command while keeping the exact executable,
    node ids, working directory, expected result, and scientific invariants
    inspectable and cryptographically bound before capstone evaluation.
    """

    test_id: str
    invariant_ids: tuple[str, ...]
    command: tuple[str, ...]
    pytest_node_ids: tuple[str, ...]
    working_directory: str | None = None

    def __post_init__(self) -> None:
        test_id = str(self.test_id).strip()
        invariants = tuple(sorted(str(value).strip() for value in self.invariant_ids))
        command = tuple(str(value).strip() for value in self.command)
        node_ids = tuple(sorted(str(value).strip() for value in self.pytest_node_ids))
        cwd = None if self.working_directory is None else str(self.working_directory).strip()
        if not test_id:
            raise ValueError("regression execution specification requires a test id")
        if (
            not invariants
            or any(not value for value in invariants)
            or len(invariants) != len(set(invariants))
        ):
            raise ValueError("regression execution specification requires unique invariants")
        if not command or any(not value for value in command):
            raise ValueError("regression execution specification requires an exact command")
        if (
            not node_ids
            or any(not value or ".py" not in value for value in node_ids)
            or len(node_ids) != len(set(node_ids))
        ):
            raise ValueError("regression execution specification requires pytest node ids")
        executable = command[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if executable in {"pytest", "pytest.exe", "py.test", "py.test.exe"}:
            pytest_arguments = command[1:]
        elif executable in {"python", "python.exe", "python3", "python3.exe"} and command[
            1:3
        ] == ("-m", "pytest"):
            pytest_arguments = command[3:]
        else:
            raise ValueError(
                "regression execution specification must invoke pytest, not a no-op driver"
            )
        forbidden = {"--collect-only", "--co", "--help", "--version"}
        if any(argument in forbidden for argument in pytest_arguments):
            raise ValueError("regression execution specification cannot use non-executing pytest modes")
        if any(node_id not in pytest_arguments for node_id in node_ids):
            raise ValueError("every locked pytest node id must occur in the exact command")
        if cwd == "":
            raise ValueError("working_directory must be null or non-empty")
        object.__setattr__(self, "test_id", test_id)
        object.__setattr__(self, "invariant_ids", invariants)
        object.__setattr__(self, "command", command)
        object.__setattr__(self, "pytest_node_ids", node_ids)
        object.__setattr__(self, "working_directory", cwd)

    @property
    def command_payload(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "argv": list(self.command),
                "cwd": self.working_directory,
            }
        )

    @property
    def command_sha256(self) -> str:
        return _digest(self.command_payload)

    @property
    def expected_result_payload(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "schema": "cervical_imu_lab.pytest_regression_result.v1",
                "test_id": self.test_id,
                "invariant_ids": list(self.invariant_ids),
                "pytest_node_ids": list(self.pytest_node_ids),
                "passed": True,
            }
        )

    @property
    def expected_result_sha256(self) -> str:
        return _digest(self.expected_result_payload)

    @property
    def spec_sha256(self) -> str:
        return _digest(
            {
                "test_id": self.test_id,
                "invariant_ids": self.invariant_ids,
                "command_sha256": self.command_sha256,
                "pytest_node_ids": self.pytest_node_ids,
                "expected_result_sha256": self.expected_result_sha256,
            }
        )


@dataclass(frozen=True, slots=True)
class ImuBaselineSpec:
    """Predeclared IMU baseline and exact reproduction execution for one trial."""

    series_id: str
    trial_id: str
    baseline_input_sha256: str
    baseline_input_size_bytes: int
    baseline_result_sha256: str
    baseline_result_size_bytes: int
    input_format_id: str
    result_format_id: str
    producer_id: str
    command: tuple[str, ...]
    working_directory: str | None = None

    def __post_init__(self) -> None:
        series = str(self.series_id).strip().upper()
        trial = str(self.trial_id).strip()
        input_format = str(self.input_format_id).strip()
        result_format = str(self.result_format_id).strip()
        producer = str(self.producer_id).strip()
        command = tuple(str(value).strip() for value in self.command)
        cwd = None if self.working_directory is None else str(self.working_directory).strip()
        if not series or not trial or not input_format or not result_format or not producer:
            raise ValueError("IMU baseline specification requires trial and format identities")
        if not command or any(not value for value in command):
            raise ValueError("IMU baseline specification requires an exact reproduction command")
        if cwd == "":
            raise ValueError("working_directory must be null or non-empty")
        for field_name in ("baseline_input_sha256", "baseline_result_sha256"):
            object.__setattr__(
                self,
                field_name,
                _sha256(getattr(self, field_name), label=field_name),
            )
        for field_name in ("baseline_input_size_bytes", "baseline_result_size_bytes"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")
        object.__setattr__(self, "series_id", series)
        object.__setattr__(self, "trial_id", trial)
        object.__setattr__(self, "input_format_id", input_format)
        object.__setattr__(self, "result_format_id", result_format)
        object.__setattr__(self, "producer_id", producer)
        object.__setattr__(self, "command", command)
        object.__setattr__(self, "working_directory", cwd)

    @property
    def trial_key(self) -> str:
        return f"{self.series_id}:{self.trial_id}"

    @property
    def command_payload(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "argv": list(self.command),
                "cwd": self.working_directory,
            }
        )

    @property
    def command_sha256(self) -> str:
        return _digest(self.command_payload)

    @property
    def spec_sha256(self) -> str:
        return _digest(self)


@dataclass(frozen=True, slots=True)
class CapstoneEvidencePlan:
    """Protocol-locked K8 plan for native regression and IMU evidence."""

    plan_id: str
    regression_specs: tuple[RegressionExecutionSpec, ...]
    imu_baseline_specs: tuple[ImuBaselineSpec, ...]
    created_at_utc: datetime
    locked_at_utc: datetime | None = None

    def __post_init__(self) -> None:
        plan_id = str(self.plan_id).strip()
        regressions = tuple(sorted(self.regression_specs, key=lambda row: row.test_id))
        baselines = tuple(sorted(self.imu_baseline_specs, key=lambda row: row.trial_key))
        created = _aware(self.created_at_utc, label="capstone evidence-plan creation time")
        locked = self.locked_at_utc
        if not plan_id or not regressions or not baselines:
            raise ValueError("capstone evidence plan requires regression and IMU specifications")
        if len(regressions) != len({row.test_id for row in regressions}):
            raise ValueError("capstone evidence plan repeats a regression test id")
        if len(baselines) != len({row.trial_key for row in baselines}):
            raise ValueError("capstone evidence plan repeats an IMU trial identity")
        covered = {value for row in regressions for value in row.invariant_ids}
        if not REQUIRED_CAPSTONE_REGRESSION_INVARIANTS.issubset(covered):
            raise ValueError("capstone evidence plan omits a mandatory regression invariant")
        if locked is not None:
            locked = _aware(locked, label="capstone evidence-plan lock time")
            if locked < created:
                raise ValueError("capstone evidence plan cannot be locked before creation")
        object.__setattr__(self, "plan_id", plan_id)
        object.__setattr__(self, "regression_specs", regressions)
        object.__setattr__(self, "imu_baseline_specs", baselines)
        object.__setattr__(self, "created_at_utc", created)
        object.__setattr__(self, "locked_at_utc", locked)

    @property
    def plan_sha256(self) -> str:
        return _digest(
            {
                "plan_id": self.plan_id,
                "regression_specs": self.regression_specs,
                "imu_baseline_specs": self.imu_baseline_specs,
            }
        )

    @property
    def is_locked(self) -> bool:
        return self.locked_at_utc is not None

    def lock(self, locked_at_utc: datetime) -> CapstoneEvidencePlan:
        if self.is_locked:
            raise ValueError("capstone evidence plan is already locked")
        return replace(
            self,
            locked_at_utc=_aware(locked_at_utc, label="capstone evidence-plan lock time"),
        )


@dataclass(frozen=True, slots=True)
class AnnotationScheduleContract:
    """Pre-review lock for the exact manual-annotation schedule and its design.

    The full schedule rows remain in the campaign artifact. Their canonical
    digest, required series, condition counts, and deterministic selection rule
    are frozen here with the protocol before any review can be recorded.
    """

    schedule_sha256: str
    required_series: tuple[str, ...]
    per_trial_stratum_counts: Mapping[str, int]
    selection_rule: str
    created_at_utc: datetime
    locked_at_utc: datetime | None = None

    def __post_init__(self) -> None:
        schedule_sha = _sha256(self.schedule_sha256, label="annotation schedule SHA-256")
        required_series = tuple(sorted(str(value).strip().upper() for value in self.required_series))
        if (
            not required_series
            or any(not value for value in required_series)
            or len(required_series) != len(set(required_series))
        ):
            raise ValueError("annotation schedule requires unique non-empty series identifiers")
        counts = {
            str(stratum).strip(): int(count)
            for stratum, count in self.per_trial_stratum_counts.items()
        }
        if set(counts) != REQUIRED_ANNOTATION_STRATA or any(count < 1 for count in counts.values()):
            raise ValueError(
                "annotation schedule must predeclare every canonical validation stratum"
            )
        selection_rule = self.selection_rule.strip()
        if selection_rule != ANNOTATION_SELECTION_RULE:
            raise ValueError("annotation schedule uses an unsupported or non-canonical selection rule")
        created = _aware(self.created_at_utc, label="annotation schedule contract creation time")
        locked = self.locked_at_utc
        if locked is not None:
            locked = _aware(locked, label="annotation schedule contract lock time")
            if locked < created:
                raise ValueError("annotation schedule contract cannot be locked before creation")
        object.__setattr__(self, "schedule_sha256", schedule_sha)
        object.__setattr__(self, "required_series", required_series)
        object.__setattr__(
            self,
            "per_trial_stratum_counts",
            MappingProxyType(dict(sorted(counts.items()))),
        )
        object.__setattr__(self, "selection_rule", selection_rule)
        object.__setattr__(self, "created_at_utc", created)
        object.__setattr__(self, "locked_at_utc", locked)

    @property
    def contract_sha256(self) -> str:
        return _digest(
            {
                "schedule_sha256": self.schedule_sha256,
                "required_series": self.required_series,
                "per_trial_stratum_counts": self.per_trial_stratum_counts,
                "selection_rule": self.selection_rule,
            }
        )

    @property
    def is_locked(self) -> bool:
        return self.locked_at_utc is not None

    def lock(self, locked_at_utc: datetime) -> AnnotationScheduleContract:
        if self.is_locked:
            raise ValueError("annotation schedule contract is already locked")
        return replace(
            self,
            locked_at_utc=_aware(locked_at_utc, label="annotation schedule contract lock time"),
        )


@dataclass(frozen=True, slots=True)
class CriteriaLifecycle:
    """State and cryptographic bindings only; numerical thresholds live elsewhere."""

    state: CriteriaState
    created_at_utc: datetime
    pilot_informed_at_utc: datetime | None = None
    pilot_evidence_sha256: str | None = None
    locked_at_utc: datetime | None = None
    criteria_document_sha256: str | None = None

    def __post_init__(self) -> None:
        state = CriteriaState(self.state)
        created = _aware(self.created_at_utc, label="criteria lifecycle creation time")
        pilot_at = self.pilot_informed_at_utc
        locked_at = self.locked_at_utc
        pilot_hash = self.pilot_evidence_sha256
        criteria_hash = self.criteria_document_sha256
        if state is CriteriaState.DRAFT:
            if any(value is not None for value in (pilot_at, pilot_hash, locked_at, criteria_hash)):
                raise ValueError("draft criteria cannot contain pilot or lock evidence")
        else:
            if pilot_at is None or pilot_hash is None:
                raise ValueError("pilot-informed criteria require timestamped pilot evidence")
            pilot_at = _aware(pilot_at, label="pilot-informed time")
            pilot_hash = _sha256(pilot_hash, label="pilot evidence SHA-256")
            if pilot_at < created:
                raise ValueError("criteria cannot be pilot-informed before creation")
        if state is CriteriaState.LOCKED:
            if locked_at is None or criteria_hash is None:
                raise ValueError("locked criteria require timestamp and criteria-document hash")
            locked_at = _aware(locked_at, label="criteria lock time")
            criteria_hash = _sha256(criteria_hash, label="criteria document SHA-256")
            if locked_at < pilot_at:
                raise ValueError("criteria cannot be locked before pilot review")
        elif locked_at is not None or criteria_hash is not None:
            raise ValueError("unlocked criteria cannot contain lock evidence")
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "created_at_utc", created)
        object.__setattr__(self, "pilot_informed_at_utc", pilot_at)
        object.__setattr__(self, "pilot_evidence_sha256", pilot_hash)
        object.__setattr__(self, "locked_at_utc", locked_at)
        object.__setattr__(self, "criteria_document_sha256", criteria_hash)

    def mark_pilot_informed(
        self,
        *,
        at_utc: datetime,
        pilot_evidence_sha256: str,
    ) -> CriteriaLifecycle:
        if self.state is not CriteriaState.DRAFT:
            raise ValueError("only draft criteria can become pilot-informed")
        return replace(
            self,
            state=CriteriaState.PILOT_INFORMED,
            pilot_informed_at_utc=_aware(at_utc, label="pilot-informed time"),
            pilot_evidence_sha256=_sha256(
                pilot_evidence_sha256, label="pilot evidence SHA-256"
            ),
        )

    def lock(
        self,
        *,
        at_utc: datetime,
        criteria_document_sha256: str,
    ) -> CriteriaLifecycle:
        if self.state is not CriteriaState.PILOT_INFORMED:
            raise ValueError("criteria must be pilot-informed before locking")
        return replace(
            self,
            state=CriteriaState.LOCKED,
            locked_at_utc=_aware(at_utc, label="criteria lock time"),
            criteria_document_sha256=_sha256(
                criteria_document_sha256, label="criteria document SHA-256"
            ),
        )


@dataclass(frozen=True, slots=True)
class ValidationProtocol:
    """Complete immutable validation intent, version, hashes, and lock state."""

    protocol_id: str
    version: str
    created_at_utc: datetime
    partition_manifest: ChronologicalPartitionManifest
    configuration_matrix: ConfigurationMatrix
    estimands: tuple[MetricEstimand, ...]
    reviewer_design: ReviewerDesign
    criteria_lifecycle: CriteriaLifecycle
    annotation_schedule_contract: AnnotationScheduleContract | None = None
    geometry_sensitivity_manifest: GeometrySensitivityCellManifest | None = None
    capstone_evidence_plan: CapstoneEvidencePlan | None = None
    uses_imu_for_method_selection: bool = False
    interpolation_is_measurement: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.protocol_id.strip() or not _VERSION_PATTERN.fullmatch(self.version.strip()):
            raise ValueError("protocol requires an identifier and semantic version")
        created = _aware(self.created_at_utc, label="protocol creation time")
        estimands = tuple(sorted(self.estimands, key=lambda row: row.estimand_id))
        identifiers = [row.estimand_id for row in estimands]
        if not estimands or len(identifiers) != len(set(identifiers)):
            raise ValueError("protocol estimands must be non-empty and uniquely identified")
        if not any(row.used_for_method_selection for row in estimands):
            raise ValueError("protocol must declare at least one video-only selection estimand")
        if self.uses_imu_for_method_selection:
            raise ValueError("IMU agreement cannot select a video-processing method")
        if self.interpolation_is_measurement:
            raise ValueError("interpolation cannot be labelled as measured video evidence")
        if self.criteria_lifecycle.created_at_utc < created:
            raise ValueError("criteria lifecycle cannot predate its protocol")
        locked = self.criteria_lifecycle.state is CriteriaState.LOCKED
        roles = {assignment.role for assignment in self.partition_manifest.assignments}
        geometry_manifest = self.geometry_sensitivity_manifest
        annotation_contract = self.annotation_schedule_contract
        evidence_plan = self.capstone_evidence_plan
        if evidence_plan is not None:
            expected_trial_keys = {
                f"{assignment.series_id}:{assignment.trial_id}"
                for assignment in self.partition_manifest.assignments
            }
            observed_trial_keys = {row.trial_key for row in evidence_plan.imu_baseline_specs}
            if observed_trial_keys != expected_trial_keys:
                raise ValueError("capstone IMU baseline plan differs from whole-trial partitions")
        if geometry_manifest is not None:
            held_out_trials = tuple(
                sorted(
                    assignment.trial_id
                    for assignment in self.partition_manifest.assignments
                    if assignment.role is PartitionRole.HELD_OUT_VALIDATION
                )
            )
            execution_configurations = tuple(
                sorted(row.execution_sha256 for row in self.configuration_matrix.configurations)
            )
            if geometry_manifest.expected_held_out_trial_ids != held_out_trials:
                raise ValueError(
                    "geometry sensitivity trials differ from the held-out partition"
                )
            if (
                geometry_manifest.expected_execution_configuration_sha256
                != execution_configurations
            ):
                raise ValueError(
                    "geometry sensitivity configurations differ from the execution matrix"
                )
        if locked and (
            not self.partition_manifest.is_locked or not self.configuration_matrix.is_locked
        ):
            raise ValueError("locked criteria require locked partition and configuration manifests")
        if locked and annotation_contract is None:
            raise ValueError("locked protocol requires a pre-review annotation schedule contract")
        if locked and not {
            PartitionRole.PILOT,
            PartitionRole.HELD_OUT_VALIDATION,
        }.issubset(roles):
            raise ValueError("locked protocol requires both pilot and held-out whole-trial partitions")
        if locked:
            lock_time = self.criteria_lifecycle.locked_at_utc
            if self.partition_manifest.locked_at_utc != lock_time:
                raise ValueError("partition and criteria lock timestamps must match")
            if self.configuration_matrix.locked_at_utc != lock_time:
                raise ValueError("configuration and criteria lock timestamps must match")
            if annotation_contract is not None and annotation_contract.locked_at_utc != lock_time:
                raise ValueError("annotation schedule and criteria lock timestamps must match")
            if geometry_manifest is not None and geometry_manifest.locked_at_utc != lock_time:
                raise ValueError("geometry sensitivity and criteria lock timestamps must match")
            if evidence_plan is not None and evidence_plan.locked_at_utc != lock_time:
                raise ValueError("capstone evidence plan and criteria lock timestamps must match")
        object.__setattr__(self, "protocol_id", self.protocol_id.strip())
        object.__setattr__(self, "version", self.version.strip())
        object.__setattr__(self, "created_at_utc", created)
        object.__setattr__(self, "estimands", estimands)

    @property
    def protocol_sha256(self) -> str:
        return _digest(
            {
                "protocol_id": self.protocol_id,
                "version": self.version,
                "created_at_utc": self.created_at_utc,
                "partition_manifest_sha256": self.partition_manifest.manifest_sha256,
                "partition_locked_at_utc": self.partition_manifest.locked_at_utc,
                "configuration_matrix_sha256": self.configuration_matrix.matrix_sha256,
                "configuration_locked_at_utc": self.configuration_matrix.locked_at_utc,
                "annotation_schedule_contract_sha256": (
                    None
                    if self.annotation_schedule_contract is None
                    else self.annotation_schedule_contract.contract_sha256
                ),
                "annotation_schedule_locked_at_utc": (
                    None
                    if self.annotation_schedule_contract is None
                    else self.annotation_schedule_contract.locked_at_utc
                ),
                "geometry_sensitivity_manifest_sha256": (
                    None
                    if self.geometry_sensitivity_manifest is None
                    else self.geometry_sensitivity_manifest.manifest_sha256
                ),
                "geometry_sensitivity_locked_at_utc": (
                    None
                    if self.geometry_sensitivity_manifest is None
                    else self.geometry_sensitivity_manifest.locked_at_utc
                ),
                "capstone_evidence_plan_sha256": (
                    None
                    if self.capstone_evidence_plan is None
                    else self.capstone_evidence_plan.plan_sha256
                ),
                "capstone_evidence_plan_locked_at_utc": (
                    None
                    if self.capstone_evidence_plan is None
                    else self.capstone_evidence_plan.locked_at_utc
                ),
                "estimands": self.estimands,
                "reviewer_design": self.reviewer_design,
                "criteria_lifecycle": self.criteria_lifecycle,
                "uses_imu_for_method_selection": False,
                "interpolation_is_measurement": False,
                "notes": self.notes,
            }
        )

    @property
    def is_locked(self) -> bool:
        return self.criteria_lifecycle.state is CriteriaState.LOCKED

    def mark_criteria_pilot_informed(
        self,
        *,
        at_utc: datetime,
        pilot_evidence_sha256: str,
    ) -> ValidationProtocol:
        return replace(
            self,
            criteria_lifecycle=self.criteria_lifecycle.mark_pilot_informed(
                at_utc=at_utc,
                pilot_evidence_sha256=pilot_evidence_sha256,
            ),
        )

    def lock(
        self,
        *,
        at_utc: datetime,
        criteria_document_sha256: str,
    ) -> ValidationProtocol:
        if self.is_locked:
            raise ValueError("validation protocol is already locked")
        locked_at = _aware(at_utc, label="protocol lock time")
        partitions = (
            self.partition_manifest
            if self.partition_manifest.is_locked
            else self.partition_manifest.lock(locked_at)
        )
        matrix = (
            self.configuration_matrix
            if self.configuration_matrix.is_locked
            else self.configuration_matrix.lock(locked_at)
        )
        if partitions.locked_at_utc != locked_at or matrix.locked_at_utc != locked_at:
            raise ValueError("existing manifest locks do not match the requested protocol lock")
        criteria = self.criteria_lifecycle.lock(
            at_utc=locked_at,
            criteria_document_sha256=criteria_document_sha256,
        )
        geometry_manifest = self.geometry_sensitivity_manifest
        if geometry_manifest is not None and not geometry_manifest.is_locked:
            geometry_manifest = geometry_manifest.lock(locked_at)
        annotation_contract = self.annotation_schedule_contract
        if annotation_contract is None:
            raise ValueError("protocol cannot be locked without an annotation schedule contract")
        if not annotation_contract.is_locked:
            annotation_contract = annotation_contract.lock(locked_at)
        if annotation_contract.locked_at_utc != locked_at:
            raise ValueError("existing annotation schedule lock does not match the protocol lock")
        evidence_plan = self.capstone_evidence_plan
        if evidence_plan is not None and not evidence_plan.is_locked:
            evidence_plan = evidence_plan.lock(locked_at)
        if evidence_plan is not None and evidence_plan.locked_at_utc != locked_at:
            raise ValueError("existing capstone evidence-plan lock does not match the protocol lock")
        return replace(
            self,
            partition_manifest=partitions,
            configuration_matrix=matrix,
            criteria_lifecycle=criteria,
            annotation_schedule_contract=annotation_contract,
            geometry_sensitivity_manifest=geometry_manifest,
            capstone_evidence_plan=evidence_plan,
        )

    def canonical_payload(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "schema_version": "video_validation_protocol_v1",
                "protocol_sha256": self.protocol_sha256,
                "protocol": _jsonable(self),
            }
        )


def make_configuration_matrix(
    matrix_id: str,
    configurations: Sequence[DeclaredConfiguration],
    *,
    created_at_utc: datetime,
) -> ConfigurationMatrix:
    """Named constructor used by importers without exposing mutable lists."""

    return ConfigurationMatrix(
        matrix_id=matrix_id,
        configurations=tuple(configurations),
        created_at_utc=created_at_utc,
    )


__all__ = [
    "ANNOTATION_SELECTION_RULE",
    "REQUIRED_ANNOTATION_STRATA",
    "AnnotationScheduleContract",
    "CapstoneEvidencePlan",
    "ChronologicalPartitionManifest",
    "ConfigurationMatrix",
    "CriteriaLifecycle",
    "CriteriaState",
    "DeclaredConfiguration",
    "EstimandEvidenceSource",
    "GeometrySensitivityCellManifest",
    "ImuBaselineSpec",
    "MetricEstimand",
    "PartitionRole",
    "ReviewerDesign",
    "ReviewerSessionSpec",
    "RegressionExecutionSpec",
    "REQUIRED_CAPSTONE_REGRESSION_INVARIANTS",
    "ValidationProtocol",
    "WholeTrialAssignment",
    "make_configuration_matrix",
]
