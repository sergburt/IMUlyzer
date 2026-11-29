"""Held-out 2-D geometry validation and parameter-sensitivity contracts.

This module deliberately stops at observed/derived image-plane geometry.  It
does not import CAD, infer monocular depth, or select a geometry configuration
by agreement with the IMU.  Every candidate remains a separately labelled
result so that sensitivity is visible rather than optimized away.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cervical_imu_lab.video.validation_protocol import (
    GEOMETRY_SENSITIVITY_SCHEMA,
    GeometrySensitivityCellManifest,
)


class GeometrySource(StrEnum):
    WORKBOOK = "workbook_geometry"
    VIDEO_UNSCALED = "video_geometry_unscaled"
    VIDEO_HOLDER_SCALED = "video_geometry_holder_scaled"
    UNCONSTRAINED_TRACKING = "unconstrained_2d_tracking"
    MEASURED_2D_ASSISTED = "measured_2d_geometry_assisted"


class GeometryEvidenceRole(StrEnum):
    MANUAL_REFERENCE = "manual_uncertain_reference"
    AUTOMATIC = "automatically_tracked"
    GEOMETRY_DERIVED = "geometry_derived"
    ASSISTED = "geometry_assisted"


class GeometryWaiverEvidenceKind(StrEnum):
    """Allowed scientific bases for omitting one K4 sensitivity factor."""

    INDEPENDENT_METROLOGY = "independent_metrology"
    VALIDATED_PROTOCOL_LIMIT = "validated_protocol_limit"
    SCIENTIFIC_NONAPPLICABILITY = "scientific_nonapplicability"


@dataclass(frozen=True, slots=True)
class GeometryWaiverEvidence:
    """Factor-specific, byte-backed evidence for one protocol waiver.

    The embedded source is intentionally retained in the frozen bundle.  This
    proves which measurement/note was reviewed; it does not make the source
    scientifically adequate by itself, so the factor binding remains explicit
    and reviewable.
    """

    factor_id: str
    reason_code: str
    evidence_kind: GeometryWaiverEvidenceKind
    factor_binding: str
    source_name: str
    source_media_type: str
    source_sha256: str
    source_size_bytes: int
    source_content_base64: str

    @classmethod
    def from_bytes(
        cls,
        *,
        factor_id: str,
        reason_code: str,
        evidence_kind: GeometryWaiverEvidenceKind,
        factor_binding: str,
        source_name: str,
        source_media_type: str,
        content: bytes,
    ) -> GeometryWaiverEvidence:
        return cls(
            factor_id=factor_id,
            reason_code=reason_code,
            evidence_kind=evidence_kind,
            factor_binding=factor_binding,
            source_name=source_name,
            source_media_type=source_media_type,
            source_sha256=sha256(content).hexdigest(),
            source_size_bytes=len(content),
            source_content_base64=base64.b64encode(content).decode("ascii"),
        )

    def __post_init__(self) -> None:
        factor_id = self.factor_id.strip()
        reason_code = self.reason_code.strip()
        factor_binding = self.factor_binding.strip()
        source_name = self.source_name.strip()
        source_media_type = self.source_media_type.strip()
        if not factor_id or not reason_code or not source_name or not source_media_type:
            raise ValueError("geometry waiver evidence requires named factor/source fields")
        if len(factor_binding) < 60:
            raise ValueError("geometry waiver evidence requires a substantive factor binding")
        if len(self.source_sha256) != 64:
            raise ValueError("geometry waiver source SHA-256 is invalid")
        try:
            content = base64.b64decode(self.source_content_base64, validate=True)
            int(self.source_sha256, 16)
        except (ValueError, TypeError) as exc:
            raise ValueError("geometry waiver source bytes are invalid") from exc
        if (
            not isinstance(self.source_size_bytes, int)
            or self.source_size_bytes <= 0
            or len(content) != self.source_size_bytes
            or sha256(content).hexdigest() != self.source_sha256.lower()
        ):
            raise ValueError("geometry waiver source bytes do not match size/SHA-256")
        object.__setattr__(self, "factor_id", factor_id)
        object.__setattr__(self, "reason_code", reason_code)
        object.__setattr__(
            self, "evidence_kind", GeometryWaiverEvidenceKind(self.evidence_kind)
        )
        object.__setattr__(self, "factor_binding", factor_binding)
        object.__setattr__(self, "source_name", source_name)
        object.__setattr__(self, "source_media_type", source_media_type)
        object.__setattr__(self, "source_sha256", self.source_sha256.lower())

    def payload(self) -> dict[str, Any]:
        return {
            "factor_id": self.factor_id,
            "reason_code": self.reason_code,
            "evidence_kind": self.evidence_kind.value,
            "factor_binding": self.factor_binding,
            "source_name": self.source_name,
            "source_media_type": self.source_media_type,
            "source_sha256": self.source_sha256,
            "source_size_bytes": self.source_size_bytes,
            "source_content_base64": self.source_content_base64,
        }


def build_geometry_waiver_evidence_bundle(
    *,
    evidence_id: str,
    created_at_utc: datetime,
    entries: Iterable[GeometryWaiverEvidence],
) -> dict[str, Any]:
    """Build one canonical, factor-bound K4 waiver-evidence bundle."""

    if created_at_utc.tzinfo is None or created_at_utc.utcoffset() is None:
        raise ValueError("geometry waiver evidence timestamp requires a timezone")
    prepared = sorted(entries, key=lambda row: row.factor_id)
    if not evidence_id.strip() or not prepared:
        raise ValueError("geometry waiver evidence bundle cannot be empty")
    if len({row.factor_id for row in prepared}) != len(prepared):
        raise ValueError("geometry waiver evidence factors must be unique")
    payload: dict[str, Any] = {
        "schema": "cervical_imu_lab.geometry_waiver_evidence.v1",
        "evidence_id": evidence_id.strip(),
        "created_at_utc": created_at_utc.isoformat(),
        "factor_evidence": [row.payload() for row in prepared],
    }
    payload["evidence_sha256"] = _digest(payload)
    return payload


def write_geometry_waiver_evidence_bundle(
    payload: Mapping[str, Any], path: str | Path
) -> Path:
    """Persist an immutable-ready canonical K4 waiver-evidence bundle."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return target


def _digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _freeze_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_json(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item) for item in value)
    return value


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    return value


def _array_digest(array: NDArray[Any]) -> str:
    canonical = np.ascontiguousarray(array)
    digest = sha256()
    digest.update(str(canonical.dtype).encode("ascii"))
    digest.update(json.dumps(canonical.shape).encode("ascii"))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _readonly(value: ArrayLike, *, dtype: Any, label: str) -> NDArray[Any]:
    array = np.asarray(value, dtype=dtype).copy()
    if array.size == 0:
        raise ValueError(f"{label} cannot be empty")
    array.setflags(write=False)
    return array


def _distribution(values: ArrayLike) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    observed = array[np.isfinite(array)]
    if not observed.size:
        return {
            "count": 0,
            "median": None,
            "mean": None,
            "rmse": None,
            "p95": None,
            "iqr": None,
            "minimum": None,
            "maximum": None,
        }
    return {
        "count": int(observed.size),
        "median": float(np.median(observed)),
        "mean": float(np.mean(observed)),
        "rmse": float(np.sqrt(np.mean(np.square(observed)))),
        "p95": float(np.quantile(observed, 0.95)),
        "iqr": float(np.quantile(observed, 0.75) - np.quantile(observed, 0.25)),
        "minimum": float(np.min(observed)),
        "maximum": float(np.max(observed)),
    }


@dataclass(frozen=True, slots=True)
class GeometrySensitivityScenario:
    """One declared 2-D geometry perturbation; never an implicit optimizer state."""

    scenario_id: str
    holder_dimension_factor: float = 1.0
    center_offset_parallel_delta_mm: float = 0.0
    center_offset_normal_delta_mm: float = 0.0
    camera_facing_sign: int = 1
    initial_horizontal_translation_mm: float = 0.0
    inter_holder_spacing_factor: float = 1.0
    link_length_factor: float = 1.0
    apparent_scale_factor: float = 1.0
    hypothesis: str = "nominal_2d_geometry"

    def __post_init__(self) -> None:
        if not self.scenario_id.strip() or not self.hypothesis.strip():
            raise ValueError("geometry sensitivity scenario requires identifiers")
        positive = (
            self.holder_dimension_factor,
            self.inter_holder_spacing_factor,
            self.link_length_factor,
            self.apparent_scale_factor,
        )
        values = positive + (
            self.center_offset_parallel_delta_mm,
            self.center_offset_normal_delta_mm,
            self.initial_horizontal_translation_mm,
        )
        if not np.isfinite(values).all() or any(value <= 0.0 for value in positive):
            raise ValueError("geometry sensitivity values must be finite and scale factors positive")
        if self.camera_facing_sign not in {-1, 1}:
            raise ValueError("camera-facing sign must be -1 or +1")
        object.__setattr__(self, "scenario_id", self.scenario_id.strip())
        object.__setattr__(self, "hypothesis", self.hypothesis.strip())

    @property
    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": GEOMETRY_SENSITIVITY_SCHEMA,
            "scenario_id": self.scenario_id,
            "holder_dimension_factor": float(self.holder_dimension_factor),
            "center_offset_parallel_delta_mm": float(
                self.center_offset_parallel_delta_mm
            ),
            "center_offset_normal_delta_mm": float(
                self.center_offset_normal_delta_mm
            ),
            "camera_facing_sign": int(self.camera_facing_sign),
            "initial_horizontal_translation_mm": float(
                self.initial_horizontal_translation_mm
            ),
            "inter_holder_spacing_factor": float(self.inter_holder_spacing_factor),
            "link_length_factor": float(self.link_length_factor),
            "apparent_scale_factor": float(self.apparent_scale_factor),
            "hypothesis": self.hypothesis,
        }

    @property
    def configuration_sha256(self) -> str:
        return _digest(self.canonical_payload)


def build_geometry_sensitivity_matrix(
    *,
    dimension_factors: Iterable[float] = (0.95, 1.0, 1.05),
    center_offset_parallel_deltas_mm: Iterable[float] = (0.0,),
    center_offset_normal_deltas_mm: Iterable[float] = (0.0,),
    camera_facing_signs: Iterable[int] = (1, -1),
    inter_holder_spacing_factors: Iterable[float] = (0.98, 1.0, 1.02),
    link_length_factors: Iterable[float] = (0.98, 1.0, 1.02),
    scale_factors: Iterable[float] = (0.98, 1.0, 1.02),
    include_nominal_only_translation_check: bool = True,
    include_default_sensor_centre_offset_checks: bool = True,
    sensor_centre_offset_check_mm: float = 1.0,
) -> tuple[GeometrySensitivityScenario, ...]:
    """Create a deterministic, declared matrix without choosing a winner.

    The intentionally small defaults are a falsification screen.  Investigators
    should replace them with measured tolerances before locking a protocol.
    """

    dimensions = tuple(dimension_factors)
    parallel_offsets = tuple(center_offset_parallel_deltas_mm)
    normal_offsets = tuple(center_offset_normal_deltas_mm)
    facings = tuple(camera_facing_signs)
    spacings = tuple(inter_holder_spacing_factors)
    link_lengths = tuple(link_length_factors)
    scales = tuple(scale_factors)
    scenarios: list[GeometrySensitivityScenario] = []
    for dimension in dimensions:
        for parallel_offset in parallel_offsets:
            for normal_offset in normal_offsets:
                for facing in facings:
                    for spacing in spacings:
                        for link_length in link_lengths:
                            for scale in scales:
                                scenario_id = (
                                    f"dim-{dimension:.6g}_parallel-{parallel_offset:.6g}_"
                                    f"normal-{normal_offset:.6g}_facing-{facing:+d}_"
                                    f"spacing-{spacing:.6g}_link-{link_length:.6g}_"
                                    f"scale-{scale:.6g}"
                                )
                                scenarios.append(
                                    GeometrySensitivityScenario(
                                        scenario_id=scenario_id,
                                        holder_dimension_factor=float(dimension),
                                        center_offset_parallel_delta_mm=float(parallel_offset),
                                        center_offset_normal_delta_mm=float(normal_offset),
                                        camera_facing_sign=int(facing),
                                        inter_holder_spacing_factor=float(spacing),
                                        link_length_factor=float(link_length),
                                        apparent_scale_factor=float(scale),
                                    )
                                )
    if include_default_sensor_centre_offset_checks:
        delta = float(sensor_centre_offset_check_mm)
        if not np.isfinite(delta) or delta <= 0.0:
            raise ValueError("sensor-centre offset check must be finite and positive")
        if not any(value != 0.0 for value in parallel_offsets):
            scenarios.extend(
                GeometrySensitivityScenario(
                    scenario_id=f"center-parallel-{sign * delta:+.6g}-mm",
                    center_offset_parallel_delta_mm=sign * delta,
                    hypothesis="sensor_centre_parallel_offset_sensitivity",
                )
                for sign in (-1, 1)
            )
        if not any(value != 0.0 for value in normal_offsets):
            scenarios.extend(
                GeometrySensitivityScenario(
                    scenario_id=f"center-normal-{sign * delta:+.6g}-mm",
                    center_offset_normal_delta_mm=sign * delta,
                    hypothesis="sensor_centre_normal_offset_sensitivity",
                )
                for sign in (-1, 1)
            )
    if include_nominal_only_translation_check:
        scenarios.extend(
            (
                GeometrySensitivityScenario(
                    scenario_id="translation-minus-10-mm",
                    initial_horizontal_translation_mm=-10.0,
                    hypothesis="coordinate_translation_invariance",
                ),
                GeometrySensitivityScenario(
                    scenario_id="translation-plus-10-mm",
                    initial_horizontal_translation_mm=10.0,
                    hypothesis="coordinate_translation_invariance",
                ),
            )
        )
    unique = {scenario.configuration_sha256: scenario for scenario in scenarios}
    return tuple(unique[key] for key in sorted(unique))


@dataclass(frozen=True, slots=True, eq=False)
class GeometryValidationCase:
    """Candidate and uncertain manual reference for one whole trial/configuration."""

    series_id: str
    trial_id: str
    direction: str
    source_video_sha256: str
    configuration_sha256: str
    protocol_sha256: str
    partition_manifest_sha256: str
    annotation_campaign_payload_sha256: str
    annotation_schedule_sha256: str
    estimand_id: str
    geometry_source: GeometrySource
    evidence_role: GeometryEvidenceRole
    sensor_ids: tuple[str, ...]
    frame_indices: NDArray[np.int64]
    presentation_timestamps_s: NDArray[np.float64]
    reference_positions: NDArray[np.float64]
    candidate_positions: NDArray[np.float64]
    reference_valid: NDArray[np.bool_]
    candidate_valid: NDArray[np.bool_]
    units: str
    base_sensor_id: str = "S8"
    reviewed_baseline_frame_index: int = 0
    expected_adjacent_lengths: NDArray[np.float64] | None = None
    scenario: GeometrySensitivityScenario | None = None
    held_out: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not all(
            (
                self.series_id.strip(),
                self.trial_id.strip(),
                self.direction.strip(),
                self.estimand_id.strip(),
            )
        ):
            raise ValueError("geometry validation case requires series, trial and direction")
        digests = (
            self.source_video_sha256,
            self.configuration_sha256,
            self.protocol_sha256,
            self.partition_manifest_sha256,
            self.annotation_campaign_payload_sha256,
            self.annotation_schedule_sha256,
        )
        if any(len(value) != 64 for value in digests):
            raise ValueError("geometry validation requires complete SHA-256 evidence bindings")
        try:
            for value in digests:
                int(value, 16)
        except ValueError as exc:
            raise ValueError("geometry validation SHA-256 values must be hexadecimal") from exc
        ids = tuple(str(sensor).strip() for sensor in self.sensor_ids)
        if not ids or len(ids) != len(set(ids)) or self.base_sensor_id not in ids:
            raise ValueError("geometry validation needs unique sensors including its base sensor")
        frames = _readonly(self.frame_indices, dtype=np.int64, label="frame indices")
        times = _readonly(
            self.presentation_timestamps_s,
            dtype=np.float64,
            label="presentation timestamps",
        )
        reference = _readonly(
            self.reference_positions, dtype=np.float64, label="reference positions"
        )
        candidate = _readonly(
            self.candidate_positions, dtype=np.float64, label="candidate positions"
        )
        reference_valid = _readonly(
            self.reference_valid, dtype=np.bool_, label="reference validity"
        )
        candidate_valid = _readonly(
            self.candidate_valid, dtype=np.bool_, label="candidate validity"
        )
        expected_shape = (frames.size, len(ids))
        if times.shape != frames.shape or reference.shape != (*expected_shape, 2):
            raise ValueError("geometry reference positions must have shape (frames, sensors, 2)")
        if candidate.shape != reference.shape:
            raise ValueError("candidate and reference geometry arrays must share a shape")
        if reference_valid.shape != expected_shape or candidate_valid.shape != expected_shape:
            raise ValueError("geometry validity masks must have shape (frames, sensors)")
        if np.any(np.diff(frames) <= 0) or np.any(np.diff(times) <= 0.0):
            raise ValueError("frame indices and actual presentation timestamps must increase")
        if not np.isfinite(times).all():
            raise ValueError("presentation timestamps must be finite")
        if self.reviewed_baseline_frame_index not in set(frames.tolist()):
            raise ValueError("geometry scale drift requires an explicitly reviewed baseline frame")
        if not np.isfinite(reference[reference_valid]).all() or not np.isfinite(
            candidate[candidate_valid]
        ).all():
            raise ValueError("valid geometry coordinates must be finite")
        if np.isfinite(reference[~reference_valid]).any() or np.isfinite(
            candidate[~candidate_valid]
        ).any():
            raise ValueError("missing geometry coordinates must remain NaN")
        if not self.units.strip():
            raise ValueError("geometry validation units are required")
        expected = None
        if self.expected_adjacent_lengths is not None:
            expected = _readonly(
                self.expected_adjacent_lengths,
                dtype=np.float64,
                label="expected adjacent lengths",
            )
            if expected.shape != (len(ids) - 1,) or not np.isfinite(expected).all() or np.any(
                expected <= 0.0
            ):
                raise ValueError("expected adjacent lengths require one positive value per link")
        if not self.held_out:
            raise ValueError("geometry validation may consume only protected held-out observations")
        object.__setattr__(self, "geometry_source", GeometrySource(self.geometry_source))
        object.__setattr__(self, "evidence_role", GeometryEvidenceRole(self.evidence_role))
        object.__setattr__(self, "source_video_sha256", self.source_video_sha256.lower())
        object.__setattr__(self, "configuration_sha256", self.configuration_sha256.lower())
        object.__setattr__(self, "protocol_sha256", self.protocol_sha256.lower())
        object.__setattr__(
            self, "partition_manifest_sha256", self.partition_manifest_sha256.lower()
        )
        object.__setattr__(
            self,
            "annotation_campaign_payload_sha256",
            self.annotation_campaign_payload_sha256.lower(),
        )
        object.__setattr__(
            self, "annotation_schedule_sha256", self.annotation_schedule_sha256.lower()
        )
        object.__setattr__(self, "sensor_ids", ids)
        object.__setattr__(self, "frame_indices", frames)
        object.__setattr__(self, "presentation_timestamps_s", times)
        object.__setattr__(self, "reference_positions", reference)
        object.__setattr__(self, "candidate_positions", candidate)
        object.__setattr__(self, "reference_valid", reference_valid)
        object.__setattr__(self, "candidate_valid", candidate_valid)
        object.__setattr__(self, "expected_adjacent_lengths", expected)
        metadata = _jsonable(self.metadata)
        try:
            json.dumps(metadata, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("geometry validation metadata must be finite JSON data") from exc
        object.__setattr__(self, "metadata", _freeze_json(metadata))

    @property
    def canonical_evidence(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.geometry_validation_case.v2",
            "series_id": self.series_id,
            "trial_id": self.trial_id,
            "direction": self.direction,
            "source_video_sha256": self.source_video_sha256,
            "configuration_sha256": self.configuration_sha256,
            "protocol_sha256": self.protocol_sha256,
            "partition_manifest_sha256": self.partition_manifest_sha256,
            "annotation_campaign_payload_sha256": self.annotation_campaign_payload_sha256,
            "annotation_schedule_sha256": self.annotation_schedule_sha256,
            "estimand_id": self.estimand_id,
            "geometry_source": self.geometry_source.value,
            "evidence_role": self.evidence_role.value,
            "sensor_ids": list(self.sensor_ids),
            "frame_indices_sha256": _array_digest(self.frame_indices),
            "presentation_timestamps_sha256": _array_digest(self.presentation_timestamps_s),
            "reference_positions_sha256": _array_digest(self.reference_positions),
            "candidate_positions_sha256": _array_digest(self.candidate_positions),
            "reference_valid_sha256": _array_digest(self.reference_valid),
            "candidate_valid_sha256": _array_digest(self.candidate_valid),
            "expected_adjacent_lengths_sha256": (
                None
                if self.expected_adjacent_lengths is None
                else _array_digest(self.expected_adjacent_lengths)
            ),
            "units": self.units,
            "base_sensor_id": self.base_sensor_id,
            "reviewed_baseline_frame_index": self.reviewed_baseline_frame_index,
            "scenario_sha256": (
                None if self.scenario is None else self.scenario.configuration_sha256
            ),
            "scenario_id": None if self.scenario is None else self.scenario.scenario_id,
            "scenario_configuration_sha256": (
                None if self.scenario is None else self.scenario.configuration_sha256
            ),
            "scenario_payload": (
                None if self.scenario is None else self.scenario.canonical_payload
            ),
            "metadata": _jsonable(self.metadata),
        }

    @property
    def evidence_sha256(self) -> str:
        return _digest(self.canonical_evidence)


@dataclass(frozen=True, slots=True)
class GeometryValidationReport:
    case_id: str
    summary: Mapping[str, Any]
    per_sensor: Mapping[str, Mapping[str, Any]]
    scientific_scope: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "summary", _freeze_json(dict(self.summary)))
        object.__setattr__(self, "per_sensor", _freeze_json(dict(self.per_sensor)))
        object.__setattr__(self, "scientific_scope", _freeze_json(dict(self.scientific_scope)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.geometry_validation_report.v1",
            "case_id": self.case_id,
            "summary": _jsonable(self.summary),
            "per_sensor": _jsonable(self.per_sensor),
            "scientific_scope": _jsonable(self.scientific_scope),
        }

    @property
    def report_sha256(self) -> str:
        return _digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class GeometryValidationBundle:
    """Complete, predeclared K4 case set ready for a capstone artifact."""

    expected_case_ids: tuple[str, ...]
    expected_trial_ids: tuple[str, ...]
    expected_configuration_sha256: tuple[str, ...]
    locked_sensitivity_manifest: GeometrySensitivityCellManifest
    reports: tuple[GeometryValidationReport, ...]
    case_evidence: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        expected = tuple(self.expected_case_ids)
        expected_trials = tuple(sorted(str(value) for value in self.expected_trial_ids))
        expected_configurations = tuple(
            sorted(str(value).lower() for value in self.expected_configuration_sha256)
        )
        reports = tuple(self.reports)
        sensitivity_manifest = self.locked_sensitivity_manifest
        case_evidence = tuple(_freeze_json(dict(row)) for row in self.case_evidence)
        observed = tuple(report.case_id for report in reports)
        if not expected or len(expected) != len(set(expected)):
            raise ValueError("geometry bundle requires unique predeclared case identifiers")
        if len(observed) != len(set(observed)):
            raise ValueError("geometry bundle contains duplicate case reports")
        missing = set(expected) - set(observed)
        unexpected = set(observed) - set(expected)
        if missing or unexpected:
            raise ValueError(
                "geometry validation coverage differs from the predeclared matrix: "
                f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        if (
            not expected_trials
            or len(expected_trials) != len(set(expected_trials))
            or any(not value.strip() for value in expected_trials)
        ):
            raise ValueError("geometry bundle requires a predeclared held-out trial manifest")
        observed_trials = {
            str(report.scientific_scope.get("trial_id")) for report in reports
        }
        if observed_trials != set(expected_trials):
            raise ValueError("geometry reports do not cover the held-out trial manifest")
        if (
            not expected_configurations
            or len(expected_configurations) != len(set(expected_configurations))
            or any(len(value) != 64 for value in expected_configurations)
        ):
            raise ValueError("geometry bundle requires predeclared configuration SHA-256 values")
        try:
            for value in expected_configurations:
                int(value, 16)
        except ValueError as exc:
            raise ValueError("geometry bundle configuration SHA-256 must be hexadecimal") from exc
        observed_configurations = {
            str(report.scientific_scope.get("configuration_sha256")) for report in reports
        }
        if observed_configurations != set(expected_configurations):
            raise ValueError(
                "geometry reports do not cover the predeclared configuration matrix"
            )
        if not sensitivity_manifest.is_locked:
            raise ValueError("geometry sensitivity manifest must be locked before evaluation")
        if sensitivity_manifest.expected_held_out_trial_ids != expected_trials:
            raise ValueError("geometry bundle trials differ from the locked sensitivity manifest")
        if (
            sensitivity_manifest.expected_execution_configuration_sha256
            != expected_configurations
        ):
            raise ValueError(
                "geometry bundle configurations differ from the locked sensitivity manifest"
            )
        expected_cells = {
            str(cell["cell_id"]): dict(cell) for cell in sensitivity_manifest.expected_cells
        }
        observed_cells: dict[str, str] = {}
        for report in reports:
            scope = report.scientific_scope
            scenario_id = str(scope.get("scenario_id", ""))
            scenario_sha = str(scope.get("scenario_configuration_sha256", ""))
            cell_identity = {
                "trial_id": str(scope.get("trial_id", "")),
                "execution_configuration_sha256": str(
                    scope.get("configuration_sha256", "")
                ),
                "scenario_id": scenario_id,
                "scenario_configuration_sha256": scenario_sha,
            }
            cell_id = _digest(cell_identity)
            if (
                cell_id not in expected_cells
                or expected_cells[cell_id] != {**cell_identity, "cell_id": cell_id}
                or cell_id in observed_cells
            ):
                raise ValueError(
                    "geometry report is outside or duplicates the locked Cartesian cell matrix"
                )
            observed_cells[cell_id] = report.case_id
        if set(observed_cells) != set(expected_cells):
            raise ValueError("geometry reports do not cover every locked Cartesian sensitivity cell")
        evidence_ids = tuple(str(row.get("case_id", "")) for row in case_evidence)
        if evidence_ids != expected or len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("geometry case evidence does not match the predeclared case matrix")
        evidence_by_id: dict[str, Mapping[str, Any]] = {}
        for row in case_evidence:
            canonical = row.get("canonical_evidence")
            if not isinstance(canonical, Mapping) or _digest(_jsonable(canonical)) != row.get(
                "case_id"
            ):
                raise ValueError("geometry case evidence does not bind its canonical payload")
            evidence_by_id[str(row["case_id"])] = canonical
        for report in reports:
            scope = report.scientific_scope
            scenario_id = str(scope.get("scenario_id", ""))
            declared_payload = sensitivity_manifest.scenario_payload_by_id.get(scenario_id)
            evidence = evidence_by_id[report.case_id]
            if (
                declared_payload is None
                or _jsonable(scope.get("scenario_payload")) != _jsonable(declared_payload)
                or _jsonable(evidence.get("scenario_payload")) != _jsonable(declared_payload)
            ):
                raise ValueError("geometry case does not preserve its locked scenario payload")
        protocol_hashes = {report.scientific_scope.get("protocol_sha256") for report in reports}
        partition_hashes = {
            report.scientific_scope.get("partition_manifest_sha256") for report in reports
        }
        campaign_hashes = {
            report.scientific_scope.get("annotation_campaign_payload_sha256")
            for report in reports
        }
        schedule_hashes = {
            report.scientific_scope.get("annotation_schedule_sha256") for report in reports
        }
        if any(len(values) != 1 or None in values for values in (
            protocol_hashes,
            partition_hashes,
            campaign_hashes,
            schedule_hashes,
        )):
            raise ValueError("geometry bundle reports must share locked protocol evidence")
        object.__setattr__(self, "expected_case_ids", expected)
        object.__setattr__(self, "expected_trial_ids", expected_trials)
        object.__setattr__(
            self, "expected_configuration_sha256", expected_configurations
        )
        object.__setattr__(self, "reports", reports)
        object.__setattr__(self, "case_evidence", case_evidence)

    def to_dict(self) -> dict[str, Any]:
        first = self.reports[0].scientific_scope
        payload = {
            "schema": "cervical_imu_lab.geometry_validation_matrix.v1",
            "protocol_sha256": first["protocol_sha256"],
            "partition_manifest_sha256": first["partition_manifest_sha256"],
            "annotation_campaign_payload_sha256": first[
                "annotation_campaign_payload_sha256"
            ],
            "annotation_schedule_sha256": first["annotation_schedule_sha256"],
            "expected_case_ids": list(self.expected_case_ids),
            "observed_case_ids": [report.case_id for report in self.reports],
            "expected_trial_ids": list(self.expected_trial_ids),
            "observed_trial_ids": sorted(
                {str(report.scientific_scope["trial_id"]) for report in self.reports}
            ),
            "expected_configuration_sha256": list(
                self.expected_configuration_sha256
            ),
            "observed_configuration_sha256": sorted(
                {
                    str(report.scientific_scope["configuration_sha256"])
                    for report in self.reports
                }
            ),
            "locked_geometry_sensitivity_manifest": {
                "manifest_id": self.locked_sensitivity_manifest.manifest_id,
                "expected_held_out_trial_ids": list(
                    self.locked_sensitivity_manifest.expected_held_out_trial_ids
                ),
                "expected_execution_configuration_sha256": list(
                    self.locked_sensitivity_manifest.expected_execution_configuration_sha256
                ),
                "scenario_configuration_sha256_by_id": dict(
                    self.locked_sensitivity_manifest.scenario_configuration_sha256_by_id
                ),
                "scenario_payload_by_id": _jsonable(
                    self.locked_sensitivity_manifest.scenario_payload_by_id
                ),
                "factor_waivers_by_id": _jsonable(
                    self.locked_sensitivity_manifest.factor_waivers_by_id
                ),
                "factor_coverage_by_id": _jsonable(
                    self.locked_sensitivity_manifest.factor_coverage_by_id
                ),
                "expected_cells": [
                    dict(cell) for cell in self.locked_sensitivity_manifest.expected_cells
                ],
                "created_at_utc": self.locked_sensitivity_manifest.created_at_utc.isoformat(),
                "locked_at_utc": self.locked_sensitivity_manifest.locked_at_utc.isoformat(),
            },
            "geometry_sensitivity_manifest_sha256": (
                self.locked_sensitivity_manifest.manifest_sha256
            ),
            "expected_cell_ids": list(self.locked_sensitivity_manifest.expected_cell_ids),
            "observed_cell_ids": [
                _digest(
                    {
                        "trial_id": str(report.scientific_scope["trial_id"]),
                        "execution_configuration_sha256": str(
                            report.scientific_scope["configuration_sha256"]
                        ),
                        "scenario_id": str(report.scientific_scope["scenario_id"]),
                        "scenario_configuration_sha256": str(
                            report.scientific_scope["scenario_configuration_sha256"]
                        ),
                    }
                )
                for report in self.reports
            ],
            "reports": [report.to_dict() for report in self.reports],
            "case_evidence": [_jsonable(row) for row in self.case_evidence],
            "complete": True,
            "scientific_scope": {
                "two_dimensional_only": True,
                "cad_or_3d_used": False,
                "manual_reference_is_uncertain": True,
                "configurations_ranked_or_averaged": False,
                "whole_trial_estimands_required_for_inference": True,
            },
        }
        payload["bundle_sha256"] = _digest(payload)
        return payload

    @property
    def bundle_sha256(self) -> str:
        return str(self.to_dict()["bundle_sha256"])


def evaluate_geometry_case(case: GeometryValidationCase) -> GeometryValidationReport:
    """Evaluate a candidate in native units and in an S8-relative frame."""

    jointly_valid = case.reference_valid & case.candidate_valid
    vectors = case.candidate_positions - case.reference_positions
    errors = np.linalg.norm(vectors, axis=2)
    errors[~jointly_valid] = np.nan
    per_sensor = {
        sensor: _distribution(errors[:, index])
        for index, sensor in enumerate(case.sensor_ids)
    }

    base_index = case.sensor_ids.index(case.base_sensor_id)
    base_valid = jointly_valid[:, base_index]
    relative_reference = case.reference_positions - case.reference_positions[:, base_index : base_index + 1]
    relative_candidate = case.candidate_positions - case.candidate_positions[:, base_index : base_index + 1]
    relative_valid = jointly_valid & base_valid[:, None]
    relative_error = np.linalg.norm(relative_candidate - relative_reference, axis=2)
    relative_error[~relative_valid] = np.nan

    reference_links = np.linalg.norm(np.diff(case.reference_positions, axis=1), axis=2)
    candidate_links = np.linalg.norm(np.diff(case.candidate_positions, axis=1), axis=2)
    link_valid = jointly_valid[:, :-1] & jointly_valid[:, 1:]
    link_reference_disagreement = candidate_links - reference_links
    link_reference_disagreement[~link_valid] = np.nan
    expected_link_disagreement = None
    if case.expected_adjacent_lengths is not None:
        expected_link_disagreement = candidate_links - case.expected_adjacent_lengths[None, :]
        expected_link_disagreement[~link_valid] = np.nan

    scale_drift: list[float] = []
    baseline_index = int(np.flatnonzero(case.frame_indices == case.reviewed_baseline_frame_index)[0])
    for link_index in range(len(case.sensor_ids) - 1):
        visible = np.flatnonzero(link_valid[:, link_index])
        if visible.size < 2 or not link_valid[baseline_index, link_index]:
            continue
        baseline = candidate_links[baseline_index, link_index]
        if baseline > 0.0:
            scale_drift.extend(np.abs(candidate_links[visible, link_index] / baseline - 1.0))

    summary = {
        "coordinate_disagreement": _distribution(errors),
        "s8_relative_coordinate_disagreement": _distribution(relative_error),
        "adjacent_length_reference_disagreement": _distribution(link_reference_disagreement),
        "adjacent_length_expected_disagreement": (
            None
            if expected_link_disagreement is None
            else _distribution(expected_link_disagreement)
        ),
        "absolute_fractional_link_scale_drift": _distribution(scale_drift),
        "candidate_coverage": float(np.mean(case.candidate_valid)),
        "jointly_observed_fraction": float(np.mean(jointly_valid)),
        "units": case.units,
        "whole_trial_estimands": {
            "coordinate_rmse": (
                None
                if not np.isfinite(errors).any()
                else float(np.sqrt(np.nanmean(np.square(errors))))
            ),
            "s8_relative_coordinate_rmse": (
                None
                if not np.isfinite(relative_error).any()
                else float(np.sqrt(np.nanmean(np.square(relative_error))))
            ),
            "adjacent_length_reference_rmse": (
                None
                if not np.isfinite(link_reference_disagreement).any()
                else float(np.sqrt(np.nanmean(np.square(link_reference_disagreement))))
            ),
        },
        "scale_drift_baseline_frame_index": case.reviewed_baseline_frame_index,
    }
    case_payload = {
        "source_video_sha256": case.source_video_sha256.lower(),
        "configuration_sha256": case.configuration_sha256.lower(),
        "series_id": case.series_id,
        "trial_id": case.trial_id,
        "direction": case.direction,
            "geometry_source": case.geometry_source.value,
            "evidence_role": "held_out_validation",
            "observation_evidence_role": case.evidence_role.value,
        "protocol_sha256": case.protocol_sha256,
        "partition_manifest_sha256": case.partition_manifest_sha256,
        "annotation_campaign_payload_sha256": case.annotation_campaign_payload_sha256,
        "annotation_schedule_sha256": case.annotation_schedule_sha256,
        "estimand_id": case.estimand_id,
        "evidence_sha256": case.evidence_sha256,
        "scenario_sha256": (
            None if case.scenario is None else case.scenario.configuration_sha256
        ),
        "scenario_id": None if case.scenario is None else case.scenario.scenario_id,
        "scenario_configuration_sha256": (
            None if case.scenario is None else case.scenario.configuration_sha256
        ),
        "scenario_payload": (
            None if case.scenario is None else case.scenario.canonical_payload
        ),
    }
    return GeometryValidationReport(
        case_id=case.evidence_sha256,
        summary=summary,
        per_sensor=per_sensor,
        scientific_scope={
            **case_payload,
            "held_out": True,
            "reference_is_uncertain_manual_video_measurement": True,
            "independent_ground_truth": False,
            "imu_used_for_method_selection": False,
            "two_dimensional_only": True,
            "cad_or_3d_used": False,
            "configurations_ranked_or_averaged": False,
            "phase_samples_are_not_independent_replicates": True,
            "frame_sensor_distributions_are_descriptive_only": True,
            "cross_trial_inference_must_use_whole_trial_estimands": True,
        },
    )


def evaluate_geometry_matrix(
    cases: Iterable[GeometryValidationCase],
) -> tuple[GeometryValidationReport, ...]:
    """Evaluate every declared case while preserving all alternatives."""

    rows = tuple(cases)
    if not rows:
        raise ValueError("geometry validation matrix cannot be empty")
    keys = [row.evidence_sha256 for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("geometry validation matrix contains duplicate trial/configuration cases")
    return tuple(evaluate_geometry_case(row) for row in rows)


def build_geometry_validation_bundle(
    cases: Iterable[GeometryValidationCase],
    *,
    expected_case_ids: Iterable[str],
    expected_trial_ids: Iterable[str],
    expected_configuration_sha256: Iterable[str],
    locked_sensitivity_manifest: GeometrySensitivityCellManifest,
) -> GeometryValidationBundle:
    """Evaluate the complete predeclared K4 matrix without ranking alternatives."""

    rows = tuple(cases)
    reports = evaluate_geometry_matrix(rows)
    return GeometryValidationBundle(
        expected_case_ids=tuple(str(value) for value in expected_case_ids),
        expected_trial_ids=tuple(str(value) for value in expected_trial_ids),
        expected_configuration_sha256=tuple(
            str(value) for value in expected_configuration_sha256
        ),
        locked_sensitivity_manifest=locked_sensitivity_manifest,
        reports=reports,
        case_evidence=tuple(
            {
                "case_id": case.evidence_sha256,
                "canonical_evidence": case.canonical_evidence,
            }
            for case in rows
        ),
    )


def export_geometry_validation_bundle(
    bundle: GeometryValidationBundle,
    path: str | Path,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(bundle.to_dict(), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return target


__all__ = [
    "GeometryEvidenceRole",
    "GeometrySensitivityScenario",
    "GeometrySource",
    "GeometryValidationCase",
    "GeometryValidationBundle",
    "GeometryValidationReport",
    "GeometryWaiverEvidence",
    "GeometryWaiverEvidenceKind",
    "build_geometry_validation_bundle",
    "build_geometry_sensitivity_matrix",
    "build_geometry_waiver_evidence_bundle",
    "evaluate_geometry_case",
    "evaluate_geometry_matrix",
    "export_geometry_validation_bundle",
    "write_geometry_waiver_evidence_bundle",
]
