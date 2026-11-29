"""Whole-trial Stage K6 validation aggregation and numerical export.

One record is one precomputed whole-trial (or trial-by-phase-bin) estimand.
Individual video/IMU frames never become independent statistical units.  The
module reports disagreement and coverage; it never relabels either modality as
independent accuracy or uses IMU agreement to select a video method.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .comparison import AngleAgreement, SensorOrientationAgreement, SensorTrajectoryAgreement
from .synchronization_validation import (
    CapstoneSynchronizationAggregate,
    SynchronizationCandidate,
    SynchronizationEnsemble,
    SynchronizationTrialEvidence,
)


class MetricRole(StrEnum):
    HELD_OUT_VIDEO_REFERENCE = "held_out_video_reference_disagreement"
    IMU_VIDEO_CROSS_MODAL = "imu_video_cross_modal_disagreement"
    OPERATIONAL = "tracking_operational_metric"
    UNCERTAINTY = "uncertainty_metric"


class ObservationRepresentation(StrEnum):
    RAW = "raw"
    REVIEWED = "reviewed"
    UNCONSTRAINED = "unconstrained"
    GEOMETRY_ASSISTED = "geometry_assisted"
    MODEL_ONLY = "model_only"
    MISSING = "missing"


class CrossModalAgreementKind(StrEnum):
    ANGLE = "angle"
    SENSOR_TRAJECTORY = "sensor_trajectory"
    SENSOR_ORIENTATION = "sensor_orientation"


AgreementResult = AngleAgreement | SensorTrajectoryAgreement | SensorOrientationAgreement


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


@dataclass(frozen=True, slots=True)
class CrossModalRecordSpecification:
    kind: CrossModalAgreementKind
    metric_prefix: str
    units: str
    sensor_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.metric_prefix.strip() or not self.units.strip():
            raise ValueError("cross-modal record specification needs metric prefix and units")
        kind = CrossModalAgreementKind(self.kind)
        sensor_ids = tuple(str(sensor_id).strip() for sensor_id in self.sensor_ids)
        if kind is CrossModalAgreementKind.ANGLE and sensor_ids:
            raise ValueError("angle agreement specification must not declare per-sensor identities")
        if kind is not CrossModalAgreementKind.ANGLE and (
            not sensor_ids
            or any(not sensor_id for sensor_id in sensor_ids)
            or len(sensor_ids) != len(set(sensor_ids))
        ):
            raise ValueError("sensor agreement specification requires unique sensor identities")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "sensor_ids", sensor_ids)


@dataclass(frozen=True, slots=True)
class CandidateAgreementOutcome:
    agreement: AgreementResult | None
    missing_reason: str = ""

    def __post_init__(self) -> None:
        if self.agreement is None and not self.missing_reason.strip():
            raise ValueError("missing candidate agreement requires an explicit reason")
        if self.agreement is not None and self.missing_reason:
            raise ValueError("observed candidate agreement cannot also be marked missing")

    @classmethod
    def observed(cls, agreement: AgreementResult) -> CandidateAgreementOutcome:
        return cls(agreement=agreement)

    @classmethod
    def missing(cls, reason: str) -> CandidateAgreementOutcome:
        return cls(agreement=None, missing_reason=reason)


@dataclass(frozen=True, slots=True)
class BatchEvidenceBindings:
    protocol_sha256: str
    partition_manifest_sha256: str
    configuration_matrix_sha256: str
    annotation_campaign_payload_sha256: str
    estimand_ids: tuple[str, ...]
    campaign_ready_for_analysis: bool
    synchronization_ensemble_sha256: str | None = None
    expected_synchronization_candidate_ids: tuple[str, ...] = ()
    synchronization_report_sha256: str | None = None
    synchronization_trial_manifest: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    annotation_schedule_sha256: str | None = None
    criteria_document_sha256: str | None = None

    def __post_init__(self) -> None:
        digests = (
            self.protocol_sha256,
            self.partition_manifest_sha256,
            self.configuration_matrix_sha256,
            self.annotation_campaign_payload_sha256,
        )
        if any(len(value) != 64 for value in digests):
            raise ValueError("batch evidence bindings require complete SHA-256 values")
        try:
            for value in digests:
                int(value, 16)
        except ValueError as exc:
            raise ValueError("batch evidence SHA-256 values must be hexadecimal") from exc
        estimands = tuple(str(value).strip() for value in self.estimand_ids)
        if not estimands or any(not value for value in estimands) or len(estimands) != len(
            set(estimands)
        ):
            raise ValueError("batch evidence requires unique declared estimand identifiers")
        if not self.campaign_ready_for_analysis:
            raise ValueError("batch validation cannot run before the manual campaign audit is ready")
        expected_candidates = tuple(
            str(value).strip() for value in self.expected_synchronization_candidate_ids
        )
        global_ensemble_sha = self.synchronization_ensemble_sha256
        synchronization_report_sha = self.synchronization_report_sha256
        trial_manifest = {
            str(trial_id).strip(): _jsonable(row)
            for trial_id, row in self.synchronization_trial_manifest.items()
        }
        if synchronization_report_sha is not None:
            if not _is_sha256(synchronization_report_sha):
                raise ValueError("K5 aggregate report binding requires a complete SHA-256")
            if global_ensemble_sha is not None or expected_candidates:
                raise ValueError("trial-scoped synchronization cannot also use one global ensemble")
            if not trial_manifest or any(not trial_id for trial_id in trial_manifest):
                raise ValueError("trial-scoped synchronization requires a non-empty trial manifest")
            corpus_candidate_manifest: tuple[str, ...] | None = None
            for trial_id, row in trial_manifest.items():
                if not isinstance(row, Mapping) or row.get("trial_id") != trial_id:
                    raise ValueError("synchronization trial manifest contains a relabelled trial")
                if not str(row.get("series_id", "")).strip():
                    raise ValueError("synchronization trial manifest lacks a series identity")
                for key in (
                    "source_video_sha256",
                    "presentation_pts_sha256",
                    "presentation_timestamps_sha256",
                    "imu_timestamps_sha256",
                    "timing_input_sha256",
                    "native_ensemble_sha256",
                ):
                    if not _is_sha256(row.get(key)):
                        raise ValueError(f"synchronization trial manifest lacks {key}")
                expected = tuple(row.get("expected_candidate_ids", ()))
                observed = tuple(row.get("observed_candidate_ids", ()))
                missing = row.get("missing_candidate_reasons", {})
                candidate_hashes = row.get("candidate_sha256_by_id", {})
                if (
                    not expected
                    or len(expected) != len(set(expected))
                    or not isinstance(missing, Mapping)
                    or not isinstance(candidate_hashes, Mapping)
                    or set(observed) & set(missing)
                    or set(observed) | set(missing) != set(expected)
                    or set(candidate_hashes) != set(expected)
                    or any(not _is_sha256(value) for value in candidate_hashes.values())
                ):
                    raise ValueError("synchronization trial candidate manifest is incomplete")
                if corpus_candidate_manifest is None:
                    corpus_candidate_manifest = expected
                elif expected != corpus_candidate_manifest:
                    raise ValueError(
                        "synchronization candidate manifest differs between trials"
                    )
        elif global_ensemble_sha is not None:
            if trial_manifest:
                raise ValueError(
                    "one global synchronization ensemble cannot carry a trial manifest"
                )
            if not _is_sha256(global_ensemble_sha):
                raise ValueError("synchronization ensemble binding requires a complete SHA-256")
            if (
                not expected_candidates
                or any(not value for value in expected_candidates)
                or len(expected_candidates) != len(set(expected_candidates))
            ):
                raise ValueError(
                    "synchronization ensemble binding requires unique expected candidate IDs"
                )
        elif expected_candidates or trial_manifest:
            raise ValueError("synchronization manifests require their matching report SHA-256")
        optional_digests = {
            "annotation_schedule_sha256": self.annotation_schedule_sha256,
            "criteria_document_sha256": self.criteria_document_sha256,
        }
        for label, value in optional_digests.items():
            if value is None:
                continue
            if len(value) != 64:
                raise ValueError(f"{label} requires a complete SHA-256")
            try:
                int(value, 16)
            except ValueError as exc:
                raise ValueError(f"{label} must be hexadecimal") from exc
        object.__setattr__(self, "protocol_sha256", self.protocol_sha256.lower())
        object.__setattr__(self, "partition_manifest_sha256", self.partition_manifest_sha256.lower())
        object.__setattr__(
            self, "configuration_matrix_sha256", self.configuration_matrix_sha256.lower()
        )
        object.__setattr__(
            self,
            "annotation_campaign_payload_sha256",
            self.annotation_campaign_payload_sha256.lower(),
        )
        object.__setattr__(self, "estimand_ids", estimands)
        object.__setattr__(
            self,
            "synchronization_ensemble_sha256",
            (
                None
                if self.synchronization_ensemble_sha256 is None
                else self.synchronization_ensemble_sha256.lower()
            ),
        )
        object.__setattr__(
            self,
            "expected_synchronization_candidate_ids",
            expected_candidates,
        )
        object.__setattr__(
            self,
            "synchronization_report_sha256",
            None if synchronization_report_sha is None else synchronization_report_sha.lower(),
        )
        object.__setattr__(
            self,
            "synchronization_trial_manifest",
            _freeze_json(dict(sorted(trial_manifest.items()))),
        )
        object.__setattr__(
            self,
            "annotation_schedule_sha256",
            (
                None
                if self.annotation_schedule_sha256 is None
                else self.annotation_schedule_sha256.lower()
            ),
        )
        object.__setattr__(
            self,
            "criteria_document_sha256",
            (
                None
                if self.criteria_document_sha256 is None
                else self.criteria_document_sha256.lower()
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_sha256": self.protocol_sha256,
            "partition_manifest_sha256": self.partition_manifest_sha256,
            "configuration_matrix_sha256": self.configuration_matrix_sha256,
            "annotation_campaign_payload_sha256": self.annotation_campaign_payload_sha256,
            "estimand_ids": list(self.estimand_ids),
            "campaign_ready_for_analysis": self.campaign_ready_for_analysis,
            "synchronization_ensemble_sha256": self.synchronization_ensemble_sha256,
            "expected_synchronization_candidate_ids": list(
                self.expected_synchronization_candidate_ids
            ),
            "synchronization_report_sha256": self.synchronization_report_sha256,
            "synchronization_trial_manifest": _jsonable(self.synchronization_trial_manifest),
            "annotation_schedule_sha256": self.annotation_schedule_sha256,
            "criteria_document_sha256": self.criteria_document_sha256,
        }


def _sha256(payload: Mapping[str, Any]) -> str:
    value = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(value.encode("utf-8")).hexdigest()


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64 or value != value.lower():
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class TrialMetricRecord:
    series_id: str
    trial_id: str
    direction: str
    metric_name: str
    units: str
    role: MetricRole
    source_video_sha256: str
    configuration_sha256: str
    value: float | None
    estimand_id: str
    sensor_id: str = "all"
    phase_bin: str = "whole_trial"
    visibility_class: str = "all"
    backend_id: str = "unreported"
    preprocessing_id: str = "off_original"
    synchronization_id: str = "unreported"
    geometry_source: str = "unreported"
    scale_model: str = "unreported"
    representation: ObservationRepresentation = ObservationRepresentation.RAW
    observed_sample_count: int = 0
    possible_sample_count: int = 0
    uncertainty_lower: float | None = None
    uncertainty_upper: float | None = None
    missing_reason: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        required = (
            self.series_id,
            self.trial_id,
            self.direction,
            self.metric_name,
            self.units,
            self.sensor_id,
            self.phase_bin,
            self.estimand_id,
        )
        if any(not str(item).strip() for item in required):
            raise ValueError("trial metric record is missing an identifying field")
        for digest in (self.source_video_sha256, self.configuration_sha256):
            if len(digest) != 64:
                raise ValueError("trial metric record requires source and configuration SHA-256")
            try:
                int(digest, 16)
            except ValueError as exc:
                raise ValueError("trial metric SHA-256 values must be hexadecimal") from exc
        if self.value is not None and not np.isfinite(self.value):
            raise ValueError("observed trial metric value must be finite")
        if self.value is not None and self.observed_sample_count == 0:
            raise ValueError("a finite trial metric requires at least one observed source sample")
        if self.value is None and not self.missing_reason.strip():
            raise ValueError("missing trial metric requires an explicit reason")
        if self.observed_sample_count < 0 or self.possible_sample_count < 0:
            raise ValueError("trial metric sample counts cannot be negative")
        if self.observed_sample_count > self.possible_sample_count:
            raise ValueError("observed sample count cannot exceed possible sample count")
        if (self.uncertainty_lower is None) != (self.uncertainty_upper is None):
            raise ValueError("uncertainty interval requires both limits")
        if self.uncertainty_lower is not None and (
            not np.isfinite((self.uncertainty_lower, self.uncertainty_upper)).all()
            or self.uncertainty_lower > self.uncertainty_upper
        ):
            raise ValueError("trial metric uncertainty interval is invalid")
        metadata = _jsonable(self.metadata)
        try:
            json.dumps(metadata, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("trial metric metadata must be finite JSON data") from exc
        object.__setattr__(self, "role", MetricRole(self.role))
        object.__setattr__(self, "representation", ObservationRepresentation(self.representation))
        if self.representation is ObservationRepresentation.MISSING and self.value is not None:
            raise ValueError("a missing representation cannot contain a finite metric")
        object.__setattr__(self, "source_video_sha256", self.source_video_sha256.lower())
        object.__setattr__(self, "configuration_sha256", self.configuration_sha256.lower())
        object.__setattr__(self, "metadata", _freeze_json(metadata))

    @property
    def coverage(self) -> float | None:
        if self.possible_sample_count == 0:
            return None
        return self.observed_sample_count / self.possible_sample_count

    @property
    def record_key(self) -> tuple[str, ...]:
        return (
            self.series_id,
            self.trial_id,
            self.direction,
            self.metric_name,
            self.units,
            self.estimand_id,
            self.sensor_id,
            self.phase_bin,
            self.visibility_class,
            self.role.value,
            self.source_video_sha256,
            self.backend_id,
            self.preprocessing_id,
            self.geometry_source,
            self.scale_model,
            self.configuration_sha256,
            self.synchronization_id,
            self.representation.value,
        )


_STRATUM_FIELDS = (
    "metric_name",
    "units",
    "estimand_id",
    "role",
    "series_id",
    "direction",
    "sensor_id",
    "phase_bin",
    "visibility_class",
    "backend_id",
    "preprocessing_id",
    "synchronization_id",
    "geometry_source",
    "scale_model",
    "representation",
    "configuration_sha256",
)


@dataclass(frozen=True, slots=True)
class AggregatedTrialMetric:
    strata: Mapping[str, str]
    n_trials_total: int
    n_trials_observed: int
    observed_fraction: float
    median: float | None
    mean: float | None
    rmse: float | None
    p95: float | None
    iqr: float | None
    minimum: float | None
    maximum: float | None
    trial_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "strata", _freeze_json(dict(self.strata)))
        object.__setattr__(self, "trial_ids", tuple(self.trial_ids))


@dataclass(frozen=True, slots=True)
class BatchValidationReport:
    records: tuple[TrialMetricRecord, ...]
    aggregations: tuple[AggregatedTrialMetric, ...]
    group_by: tuple[str, ...]
    evidence_bindings: BatchEvidenceBindings
    report_sha256: str
    scientific_scope: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "records", tuple(self.records))
        object.__setattr__(self, "aggregations", tuple(self.aggregations))
        object.__setattr__(self, "group_by", tuple(self.group_by))
        object.__setattr__(self, "scientific_scope", _freeze_json(dict(self.scientific_scope)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.stage_k6_batch_report.v1",
            "report_sha256": self.report_sha256,
            "group_by": list(self.group_by),
            "evidence_bindings": self.evidence_bindings.to_dict(),
            "records": [_record_payload(record) for record in self.records],
            "aggregations": [_aggregation_payload(item) for item in self.aggregations],
            "scientific_scope": _jsonable(self.scientific_scope),
        }


@dataclass(frozen=True, slots=True)
class CapstoneBatchAggregate:
    """Strict-gate-ready full-corpus K6 whole-trial descriptive artifact."""

    report: BatchValidationReport
    expected_trial_ids: tuple[str, ...]
    expected_configuration_sha256: tuple[str, ...]

    def __post_init__(self) -> None:
        trials = tuple(str(value).strip() for value in self.expected_trial_ids)
        configurations = tuple(
            str(value).strip().lower() for value in self.expected_configuration_sha256
        )
        if not trials or any(not value for value in trials) or len(trials) != len(set(trials)):
            raise ValueError("K6 capstone trial manifest must be non-empty and unique")
        if (
            not configurations
            or any(not _is_sha256(value) for value in configurations)
            or len(configurations) != len(set(configurations))
        ):
            raise ValueError("K6 capstone configuration manifest must contain unique SHA-256s")
        object.__setattr__(self, "expected_trial_ids", trials)
        object.__setattr__(self, "expected_configuration_sha256", configurations)

    def to_dict(self) -> dict[str, Any]:
        payload = self.report.to_dict()
        # The native K6 digest binds canonical record-key ordering.  Preserve
        # that exact order in the capstone artifact so the strict validator
        # hashes the same scientific payload produced by aggregation.
        payload["records"] = [
            _record_payload(row)
            for row in sorted(self.report.records, key=lambda item: item.record_key)
        ]
        return payload | {
            "expected_trial_ids": list(self.expected_trial_ids),
            "observed_trial_ids": list(self.expected_trial_ids),
            "expected_configuration_sha256": list(self.expected_configuration_sha256),
            "observed_configuration_sha256": list(self.expected_configuration_sha256),
            "complete": True,
        }


def _metric_values(summary: Any) -> tuple[tuple[str, float], ...]:
    return (
        ("bias", float(summary.bias)),
        ("mae", float(summary.mae)),
        ("rmse", float(summary.rmse)),
        ("median_absolute_difference", float(summary.median_absolute_difference)),
        ("iqr_absolute_difference", float(summary.iqr_absolute_difference)),
    )


def _record_payload(record: TrialMetricRecord) -> dict[str, Any]:
    return {
        "series_id": record.series_id,
        "trial_id": record.trial_id,
        "direction": record.direction,
        "metric_name": record.metric_name,
        "units": record.units,
        "role": record.role.value,
        "source_video_sha256": record.source_video_sha256,
        "configuration_sha256": record.configuration_sha256,
        "value": record.value,
        "estimand_id": record.estimand_id,
        "sensor_id": record.sensor_id,
        "phase_bin": record.phase_bin,
        "visibility_class": record.visibility_class,
        "backend_id": record.backend_id,
        "preprocessing_id": record.preprocessing_id,
        "synchronization_id": record.synchronization_id,
        "geometry_source": record.geometry_source,
        "scale_model": record.scale_model,
        "representation": record.representation.value,
        "observed_sample_count": record.observed_sample_count,
        "possible_sample_count": record.possible_sample_count,
        "coverage": record.coverage,
        "uncertainty_lower": record.uncertainty_lower,
        "uncertainty_upper": record.uncertainty_upper,
        "missing_reason": record.missing_reason,
        "metadata": _jsonable(record.metadata),
    }


def _aggregation_payload(item: AggregatedTrialMetric) -> dict[str, Any]:
    return {
        "strata": _jsonable(item.strata),
        "n_trials_total": item.n_trials_total,
        "n_trials_observed": item.n_trials_observed,
        "observed_fraction": item.observed_fraction,
        "median": item.median,
        "mean": item.mean,
        "rmse": item.rmse,
        "p95": item.p95,
        "iqr": item.iqr,
        "minimum": item.minimum,
        "maximum": item.maximum,
        "trial_ids": list(item.trial_ids),
    }


def records_from_agreement(
    agreement: AgreementResult,
    *,
    series_id: str,
    trial_id: str,
    direction: str,
    source_video_sha256: str,
    configuration_sha256: str,
    backend_id: str,
    preprocessing_id: str,
    synchronization_id: str,
    geometry_source: str,
    scale_model: str,
    representation: ObservationRepresentation,
    estimand_id: str,
    metric_prefix: str | None = None,
    additional_metadata: Mapping[str, Any] | None = None,
) -> tuple[TrialMetricRecord, ...]:
    """Collapse a detailed agreement result into whole-trial statistical units."""

    metadata = dict(additional_metadata or {})
    metadata.update(
        {
            "independent_accuracy": False,
            "trial_is_statistical_unit": True,
            "phase_samples_are_dependent": True,
            "method_selected_by_imu_agreement": False,
        }
    )
    common = {
        "series_id": series_id,
        "trial_id": trial_id,
        "direction": direction,
        "role": MetricRole.IMU_VIDEO_CROSS_MODAL,
        "source_video_sha256": source_video_sha256,
        "configuration_sha256": configuration_sha256,
        "estimand_id": estimand_id,
        "backend_id": backend_id,
        "preprocessing_id": preprocessing_id,
        "synchronization_id": synchronization_id,
        "geometry_source": geometry_source,
        "scale_model": scale_model,
        "representation": representation,
        "metadata": metadata,
    }
    records: list[TrialMetricRecord] = []
    if isinstance(agreement, AngleAgreement):
        prefix = metric_prefix or str(agreement.metadata.get("metric", "angle"))
        possible = int(agreement.valid.size)
        observed = int(np.count_nonzero(agreement.valid))
        for statistic, value in _metric_values(agreement.summary):
            records.append(
                TrialMetricRecord(
                    **common,
                    metric_name=f"{prefix}_{statistic}",
                    units=agreement.summary.units,
                    value=value if np.isfinite(value) else None,
                    observed_sample_count=observed,
                    possible_sample_count=possible,
                    missing_reason="not_identifiable" if not np.isfinite(value) else "",
                )
            )
        return tuple(records)

    if isinstance(agreement, SensorTrajectoryAgreement):
        prefix = metric_prefix or "sensor_position_vector"
        possible_per_sensor = int(agreement.valid.shape[0])
        for sensor_index, sensor_id in enumerate(agreement.sensor_ids):
            observed = int(np.count_nonzero(agreement.valid[:, sensor_index]))
            for statistic, value in _metric_values(agreement.per_sensor[sensor_id]):
                records.append(
                    TrialMetricRecord(
                        **common,
                        metric_name=f"{prefix}_{statistic}",
                        units=agreement.per_sensor[sensor_id].units,
                        value=value if np.isfinite(value) else None,
                        sensor_id=sensor_id,
                        observed_sample_count=observed,
                        possible_sample_count=possible_per_sensor,
                        missing_reason="not_identifiable" if not np.isfinite(value) else "",
                    )
                )
        return tuple(records)

    prefix = metric_prefix or "holder_orientation"
    possible_per_sensor = int(agreement.valid.shape[0])
    for sensor_index, sensor_id in enumerate(agreement.sensor_ids):
        observed = int(np.count_nonzero(agreement.valid[:, sensor_index]))
        for statistic, value in _metric_values(agreement.per_sensor[sensor_id]):
            records.append(
                TrialMetricRecord(
                    **common,
                    metric_name=f"{prefix}_{statistic}",
                    units=agreement.per_sensor[sensor_id].units,
                    value=value if np.isfinite(value) else None,
                    sensor_id=sensor_id,
                    observed_sample_count=observed,
                    possible_sample_count=possible_per_sensor,
                    missing_reason="not_identifiable" if not np.isfinite(value) else "",
                )
            )
    return tuple(records)


_CROSS_MODAL_STATISTICS = (
    "bias",
    "mae",
    "rmse",
    "median_absolute_difference",
    "iqr_absolute_difference",
)


def records_from_synchronization_ensemble(
    ensemble: SynchronizationEnsemble,
    evaluator: Callable[[SynchronizationCandidate], CandidateAgreementOutcome],
    *,
    specification: CrossModalRecordSpecification,
    series_id: str,
    trial_id: str,
    direction: str,
    source_video_sha256: str,
    configuration_sha256: str,
    backend_id: str,
    preprocessing_id: str,
    geometry_source: str,
    scale_model: str,
    representation: ObservationRepresentation,
    estimand_id: str,
    possible_sample_count_when_missing: int,
    imu_movement_event_id: str | None = None,
    video_movement_event_id: str | None = None,
) -> tuple[TrialMetricRecord, ...]:
    """Evaluate every K5 candidate and materialize complete K6 evidence.

    Candidate order is preserved.  The adapter never ranks, filters, or selects
    on cross-modal disagreement.  A movement that is unmatched under one
    candidate produces explicit missing records for that candidate and
    estimand rather than disappearing from the batch denominator.
    """

    if possible_sample_count_when_missing < 0:
        raise ValueError("missing candidate sample count cannot be negative")
    if not ensemble.candidates:
        raise ValueError("K6 cross-modal adaptation requires identified K5 candidates")
    intended_representation = ObservationRepresentation(representation)
    output: list[TrialMetricRecord] = []
    for candidate in ensemble.candidates:
        candidate_metadata = _synchronization_candidate_metadata(
            ensemble,
            candidate,
            intended_representation=intended_representation,
        )
        unmatched_reason = _candidate_unmatched_reason(
            candidate,
            imu_movement_event_id=imu_movement_event_id,
            video_movement_event_id=video_movement_event_id,
        )
        if unmatched_reason:
            output.extend(
                _missing_candidate_records(
                    specification,
                    missing_reason=unmatched_reason,
                    possible_sample_count=possible_sample_count_when_missing,
                    metadata=candidate_metadata,
                    series_id=series_id,
                    trial_id=trial_id,
                    direction=direction,
                    source_video_sha256=source_video_sha256,
                    configuration_sha256=configuration_sha256,
                    backend_id=backend_id,
                    preprocessing_id=preprocessing_id,
                    synchronization_id=candidate.candidate_id,
                    geometry_source=geometry_source,
                    scale_model=scale_model,
                    estimand_id=estimand_id,
                )
            )
            continue
        outcome = evaluator(candidate)
        if not isinstance(outcome, CandidateAgreementOutcome):
            raise TypeError("synchronization evaluator must return CandidateAgreementOutcome")
        if outcome.agreement is None:
            output.extend(
                _missing_candidate_records(
                    specification,
                    missing_reason=outcome.missing_reason,
                    possible_sample_count=possible_sample_count_when_missing,
                    metadata=candidate_metadata,
                    series_id=series_id,
                    trial_id=trial_id,
                    direction=direction,
                    source_video_sha256=source_video_sha256,
                    configuration_sha256=configuration_sha256,
                    backend_id=backend_id,
                    preprocessing_id=preprocessing_id,
                    synchronization_id=candidate.candidate_id,
                    geometry_source=geometry_source,
                    scale_model=scale_model,
                    estimand_id=estimand_id,
                )
            )
            continue
        _validate_agreement_specification(outcome.agreement, specification)
        output.extend(
            records_from_agreement(
                outcome.agreement,
                series_id=series_id,
                trial_id=trial_id,
                direction=direction,
                source_video_sha256=source_video_sha256,
                configuration_sha256=configuration_sha256,
                backend_id=backend_id,
                preprocessing_id=preprocessing_id,
                synchronization_id=candidate.candidate_id,
                geometry_source=geometry_source,
                scale_model=scale_model,
                representation=intended_representation,
                estimand_id=estimand_id,
                metric_prefix=specification.metric_prefix,
                additional_metadata=candidate_metadata,
            )
        )
    return tuple(output)


def records_from_trial_synchronization_evidence(
    synchronization: CapstoneSynchronizationAggregate,
    evaluator: Callable[[SynchronizationCandidate], CandidateAgreementOutcome],
    *,
    trial_id: str,
    specification: CrossModalRecordSpecification,
    direction: str,
    configuration_sha256: str,
    backend_id: str,
    preprocessing_id: str,
    geometry_source: str,
    scale_model: str,
    representation: ObservationRepresentation,
    estimand_id: str,
    possible_sample_count_when_missing: int,
    imu_movement_event_id: str | None = None,
    video_movement_event_id: str | None = None,
) -> tuple[TrialMetricRecord, ...]:
    """Create K6 records from the exact K5 ensemble belonging to one trial.

    The source/series identities and timing hashes are taken from the immutable
    K5 trial evidence rather than supplied again by a caller.  Every declared
    candidate becomes evidence.  A candidate that K5 could not construct is an
    explicit missing K6 stratum and is never replaced by a candidate from a
    different trial.
    """

    if possible_sample_count_when_missing < 0:
        raise ValueError("missing candidate sample count cannot be negative")
    trial = synchronization.trial(trial_id)
    intended_representation = ObservationRepresentation(representation)
    observed_by_id = {
        candidate.candidate_id: candidate for candidate in trial.ensemble.candidates
    }
    common_metadata = _trial_synchronization_metadata(synchronization, trial)
    output: list[TrialMetricRecord] = []
    for candidate_id in trial.expected_candidate_ids:
        candidate = observed_by_id.get(candidate_id)
        if candidate is None:
            missing_reason = trial.missing_candidate_reasons[candidate_id]
            candidate_payload = trial.candidate_payload_by_id[candidate_id]
            metadata = common_metadata | {
                "synchronization_candidate": candidate_payload,
                "synchronization_candidate_sha256": trial.candidate_sha256_by_id[
                    candidate_id
                ],
                "synchronization_candidate_status": "missing",
                "intended_representation": intended_representation.value,
                "candidate_retained_without_agreement_ranking": True,
                "method_selected_by_imu_agreement": False,
                "missing_samples_filled": False,
            }
            output.extend(
                _missing_candidate_records(
                    specification,
                    missing_reason=f"k5_candidate_unavailable:{missing_reason}",
                    possible_sample_count=possible_sample_count_when_missing,
                    metadata=metadata,
                    series_id=trial.series_id,
                    trial_id=trial.trial_id,
                    direction=direction,
                    source_video_sha256=trial.source_video_sha256,
                    configuration_sha256=configuration_sha256,
                    backend_id=backend_id,
                    preprocessing_id=preprocessing_id,
                    synchronization_id=candidate_id,
                    geometry_source=geometry_source,
                    scale_model=scale_model,
                    estimand_id=estimand_id,
                )
            )
            continue

        candidate_metadata = _synchronization_candidate_metadata(
            trial.ensemble,
            candidate,
            intended_representation=intended_representation,
        ) | common_metadata | {
            "synchronization_candidate_status": "observed",
            "synchronization_candidate_sha256": trial.candidate_sha256_by_id[
                candidate_id
            ],
        }
        unmatched_reason = _candidate_unmatched_reason(
            candidate,
            imu_movement_event_id=imu_movement_event_id,
            video_movement_event_id=video_movement_event_id,
        )
        if unmatched_reason:
            output.extend(
                _missing_candidate_records(
                    specification,
                    missing_reason=unmatched_reason,
                    possible_sample_count=possible_sample_count_when_missing,
                    metadata=candidate_metadata,
                    series_id=trial.series_id,
                    trial_id=trial.trial_id,
                    direction=direction,
                    source_video_sha256=trial.source_video_sha256,
                    configuration_sha256=configuration_sha256,
                    backend_id=backend_id,
                    preprocessing_id=preprocessing_id,
                    synchronization_id=candidate_id,
                    geometry_source=geometry_source,
                    scale_model=scale_model,
                    estimand_id=estimand_id,
                )
            )
            continue
        outcome = evaluator(candidate)
        if not isinstance(outcome, CandidateAgreementOutcome):
            raise TypeError("synchronization evaluator must return CandidateAgreementOutcome")
        if outcome.agreement is None:
            output.extend(
                _missing_candidate_records(
                    specification,
                    missing_reason=outcome.missing_reason,
                    possible_sample_count=possible_sample_count_when_missing,
                    metadata=candidate_metadata,
                    series_id=trial.series_id,
                    trial_id=trial.trial_id,
                    direction=direction,
                    source_video_sha256=trial.source_video_sha256,
                    configuration_sha256=configuration_sha256,
                    backend_id=backend_id,
                    preprocessing_id=preprocessing_id,
                    synchronization_id=candidate_id,
                    geometry_source=geometry_source,
                    scale_model=scale_model,
                    estimand_id=estimand_id,
                )
            )
            continue
        _validate_agreement_specification(outcome.agreement, specification)
        output.extend(
            records_from_agreement(
                outcome.agreement,
                series_id=trial.series_id,
                trial_id=trial.trial_id,
                direction=direction,
                source_video_sha256=trial.source_video_sha256,
                configuration_sha256=configuration_sha256,
                backend_id=backend_id,
                preprocessing_id=preprocessing_id,
                synchronization_id=candidate_id,
                geometry_source=geometry_source,
                scale_model=scale_model,
                representation=intended_representation,
                estimand_id=estimand_id,
                metric_prefix=specification.metric_prefix,
                additional_metadata=candidate_metadata,
            )
        )
    return tuple(output)


def _trial_synchronization_metadata(
    synchronization: CapstoneSynchronizationAggregate,
    trial: SynchronizationTrialEvidence,
) -> dict[str, Any]:
    manifest = trial.manifest_payload()
    return {
        "synchronization_report_sha256": synchronization.report_sha256,
        "synchronization_series_id": trial.series_id,
        "synchronization_trial_id": trial.trial_id,
        "synchronization_source_video_sha256": trial.source_video_sha256,
        "synchronization_presentation_pts_sha256": trial.presentation_pts_sha256,
        "synchronization_presentation_timestamps_sha256": (
            trial.presentation_timestamps_sha256
        ),
        "synchronization_imu_timestamps_sha256": trial.imu_timestamps_sha256,
        "synchronization_timing_input_sha256": trial.timing_input_sha256,
        "synchronization_ensemble_sha256": trial.native_ensemble_sha256,
        "expected_synchronization_candidate_ids": list(trial.expected_candidate_ids),
        "observed_synchronization_candidate_ids": list(
            trial.ensemble.expected_candidate_ids
        ),
        "missing_synchronization_candidate_reasons": dict(
            trial.missing_candidate_reasons
        ),
        "synchronization_candidate_sha256_by_id": trial.candidate_sha256_by_id,
        "synchronization_trial_manifest": manifest,
        "synchronization_ensemble_provenance": dict(trial.ensemble.provenance),
        "synchronization_selection_status": trial.ensemble.selection_status,
        "candidate_retained_without_agreement_ranking": True,
        "method_selected_by_imu_agreement": False,
        "missing_samples_filled": False,
    }


def _synchronization_candidate_metadata(
    ensemble: SynchronizationEnsemble,
    candidate: SynchronizationCandidate,
    *,
    intended_representation: ObservationRepresentation,
) -> dict[str, Any]:
    return {
        "synchronization_ensemble_sha256": ensemble.ensemble_sha256,
        "expected_synchronization_candidate_ids": list(ensemble.expected_candidate_ids),
        "synchronization_ensemble_provenance": dict(ensemble.provenance),
        "synchronization_failed_attempts": [
            failure.to_dict() for failure in ensemble.failed_attempts
        ],
        "synchronization_selection_status": ensemble.selection_status,
        "equally_defensible_candidate_groups": [
            list(group) for group in ensemble.equally_defensible_groups
        ],
        "synchronization_candidate": candidate.to_dict(),
        "intended_representation": intended_representation.value,
        "candidate_retained_without_agreement_ranking": True,
        "method_selected_by_imu_agreement": False,
        "missing_samples_filled": False,
    }


def _candidate_unmatched_reason(
    candidate: SynchronizationCandidate,
    *,
    imu_movement_event_id: str | None,
    video_movement_event_id: str | None,
) -> str:
    audit = candidate.movement_audit
    reasons = []
    if imu_movement_event_id is not None and (
        imu_movement_event_id in audit.unmatched_imu_event_ids
    ):
        reasons.append(f"unmatched_imu_movement:{imu_movement_event_id}")
    if video_movement_event_id is not None and (
        video_movement_event_id in audit.unmatched_video_event_ids
    ):
        reasons.append(f"unmatched_video_movement:{video_movement_event_id}")
    if (
        not reasons
        and imu_movement_event_id is not None
        and video_movement_event_id is not None
        and not any(
            match.imu_event_id == imu_movement_event_id
            and match.video_event_id == video_movement_event_id
            for match in audit.matches
        )
    ):
        reasons.append(
            f"movement_pair_not_matched:{imu_movement_event_id}:{video_movement_event_id}"
        )
    return ";".join(reasons)


def _validate_agreement_specification(
    agreement: AgreementResult,
    specification: CrossModalRecordSpecification,
) -> None:
    if specification.kind is CrossModalAgreementKind.ANGLE:
        if not isinstance(agreement, AngleAgreement):
            raise TypeError("angle record specification requires AngleAgreement")
        if agreement.summary.units != specification.units:
            raise ValueError("angle agreement units differ from the K6 record specification")
        return
    if specification.kind is CrossModalAgreementKind.SENSOR_TRAJECTORY:
        if not isinstance(agreement, SensorTrajectoryAgreement):
            raise TypeError(
                "sensor-trajectory record specification requires SensorTrajectoryAgreement"
            )
    elif not isinstance(agreement, SensorOrientationAgreement):
        raise TypeError(
            "sensor-orientation record specification requires SensorOrientationAgreement"
        )
    if agreement.sensor_ids != specification.sensor_ids:
        raise ValueError("agreement sensor identity/order differs from the K6 specification")
    if any(
        agreement.per_sensor[sensor_id].units != specification.units
        for sensor_id in agreement.sensor_ids
    ):
        raise ValueError("sensor agreement units differ from the K6 record specification")


def _missing_candidate_records(
    specification: CrossModalRecordSpecification,
    *,
    missing_reason: str,
    possible_sample_count: int,
    metadata: Mapping[str, Any],
    series_id: str,
    trial_id: str,
    direction: str,
    source_video_sha256: str,
    configuration_sha256: str,
    backend_id: str,
    preprocessing_id: str,
    synchronization_id: str,
    geometry_source: str,
    scale_model: str,
    estimand_id: str,
) -> tuple[TrialMetricRecord, ...]:
    sensor_ids = specification.sensor_ids or ("all",)
    return tuple(
        TrialMetricRecord(
            series_id=series_id,
            trial_id=trial_id,
            direction=direction,
            metric_name=f"{specification.metric_prefix}_{statistic}",
            units=specification.units,
            role=MetricRole.IMU_VIDEO_CROSS_MODAL,
            source_video_sha256=source_video_sha256,
            configuration_sha256=configuration_sha256,
            value=None,
            estimand_id=estimand_id,
            sensor_id=sensor_id,
            backend_id=backend_id,
            preprocessing_id=preprocessing_id,
            synchronization_id=synchronization_id,
            geometry_source=geometry_source,
            scale_model=scale_model,
            representation=ObservationRepresentation.MISSING,
            observed_sample_count=0,
            possible_sample_count=possible_sample_count,
            missing_reason=missing_reason,
            metadata=dict(metadata),
        )
        for sensor_id in sensor_ids
        for statistic in _CROSS_MODAL_STATISTICS
    )


def phase_binned_trial_records(
    phase_percent: ArrayLike,
    difference: ArrayLike,
    *,
    bins: Sequence[float] = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0),
    metric_name: str,
    units: str,
    common: Mapping[str, Any],
) -> tuple[TrialMetricRecord, ...]:
    """Create one descriptive RMSE per phase bin for one trial.

    The output remains trial-level.  Bins describe where disagreement occurs;
    they are not treated as additional participants.
    """

    phase = np.asarray(phase_percent, dtype=np.float64).reshape(-1)
    values = np.asarray(difference, dtype=np.float64).reshape(-1)
    edges = np.asarray(tuple(bins), dtype=np.float64)
    if phase.shape != values.shape or edges.size < 2 or np.any(np.diff(edges) <= 0.0):
        raise ValueError("phase bins require aligned samples and increasing boundaries")
    records = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        included = (phase >= lower) & (phase <= upper if index == edges.size - 2 else phase < upper)
        observed = included & np.isfinite(values)
        value = (
            float(np.sqrt(np.mean(np.square(values[observed]))))
            if np.any(observed)
            else None
        )
        records.append(
            TrialMetricRecord(
                **common,
                metric_name=metric_name,
                units=units,
                value=value,
                phase_bin=f"{lower:g}-{upper:g}%",
                observed_sample_count=int(np.count_nonzero(observed)),
                possible_sample_count=int(np.count_nonzero(included)),
                missing_reason="no_observed_samples_in_phase_bin" if value is None else "",
                metadata={
                    "trial_is_statistical_unit": True,
                    "phase_bin_is_descriptive_not_an_independent_replicate": True,
                },
            )
        )
    return tuple(records)


def aggregate_trial_metrics(
    records: Iterable[TrialMetricRecord],
    *,
    evidence_bindings: BatchEvidenceBindings,
    group_by: Sequence[str] = _STRATUM_FIELDS,
) -> BatchValidationReport:
    rows = tuple(records)
    if not rows:
        raise ValueError("batch validation requires at least one trial metric record")
    keys = [row.record_key for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("batch validation contains duplicate trial/configuration metric records")
    undeclared_estimands = {row.estimand_id for row in rows} - set(evidence_bindings.estimand_ids)
    if undeclared_estimands:
        raise ValueError(
            f"batch record uses an undeclared estimand: {sorted(undeclared_estimands)[0]}"
        )
    _validate_synchronization_candidate_coverage(rows, evidence_bindings)
    fields = tuple(group_by)
    unknown = set(fields) - set(_STRATUM_FIELDS)
    if unknown:
        raise ValueError(f"unsupported batch stratum: {sorted(unknown)[0]}")
    if "metric_name" not in fields or "units" not in fields:
        raise ValueError("batch aggregation must retain metric name and units")

    grouped: dict[tuple[str, ...], list[TrialMetricRecord]] = defaultdict(list)
    for row in rows:
        values = []
        for field_name in fields:
            value = getattr(row, field_name)
            values.append(value.value if isinstance(value, StrEnum) else str(value))
        grouped[tuple(values)].append(row)

    aggregations: list[AggregatedTrialMetric] = []
    for key in sorted(grouped):
        members = grouped[key]
        trial_keys = tuple(sorted({(row.series_id, row.trial_id) for row in members}))
        if len(members) != len(trial_keys):
            raise ValueError(
                "aggregation would count more than one record from the same trial in one stratum"
            )
        trial_ids = tuple(f"{series_id}:{trial_id}" for series_id, trial_id in trial_keys)
        values = np.asarray(
            [row.value for row in members if row.value is not None], dtype=np.float64
        )
        if values.size:
            median = float(np.median(values))
            mean = float(np.mean(values))
            rmse = float(np.sqrt(np.mean(np.square(values))))
            p95 = float(np.quantile(values, 0.95))
            iqr = float(np.quantile(values, 0.75) - np.quantile(values, 0.25))
            minimum = float(np.min(values))
            maximum = float(np.max(values))
        else:
            median = mean = rmse = p95 = iqr = minimum = maximum = None
        aggregations.append(
            AggregatedTrialMetric(
                strata=dict(zip(fields, key, strict=True)),
                n_trials_total=len(trial_ids),
                n_trials_observed=int(values.size),
                observed_fraction=float(values.size / len(trial_ids)),
                median=median,
                mean=mean,
                rmse=rmse,
                p95=p95,
                iqr=iqr,
                minimum=minimum,
                maximum=maximum,
                trial_ids=trial_ids,
            )
        )

    digest_payload = {
        "schema": "cervical_imu_lab.stage_k6_batch_evidence.v2",
        "group_by": list(fields),
        "evidence_bindings": evidence_bindings.to_dict(),
        "records": [
            _record_payload(row) for row in sorted(rows, key=lambda item: item.record_key)
        ],
    }
    return BatchValidationReport(
        records=rows,
        aggregations=tuple(aggregations),
        group_by=fields,
        evidence_bindings=evidence_bindings,
        report_sha256=_sha256(digest_payload),
        scientific_scope={
            "statistical_unit": "whole trial",
            "phase_bins_are_descriptive_within_trial": True,
            "individual_frames_counted_as_participants": False,
            "imu_is_independent_ground_truth": False,
            "manual_video_reference_is_uncertain": True,
            "method_selected_by_imu_agreement": False,
            "synchronization_candidate_coverage_enforced": bool(
                evidence_bindings.expected_synchronization_candidate_ids
                or evidence_bindings.synchronization_trial_manifest
            ),
            "synchronization_ensemble_sha256": (
                evidence_bindings.synchronization_ensemble_sha256
            ),
            "expected_synchronization_candidate_ids": list(
                evidence_bindings.expected_synchronization_candidate_ids
            ),
            "synchronization_report_sha256": (
                evidence_bindings.synchronization_report_sha256
            ),
            "synchronization_trial_manifest": _jsonable(
                evidence_bindings.synchronization_trial_manifest
            ),
            "synchronization_evidence_is_trial_scoped": bool(
                evidence_bindings.synchronization_trial_manifest
            ),
            "final_publication_figure_stage": "deferred_stage_14",
            "protocol_sha256": evidence_bindings.protocol_sha256,
            "partition_manifest_sha256": evidence_bindings.partition_manifest_sha256,
            "configuration_matrix_sha256": evidence_bindings.configuration_matrix_sha256,
            "annotation_campaign_payload_sha256": (
                evidence_bindings.annotation_campaign_payload_sha256
            ),
            "annotation_schedule_sha256": evidence_bindings.annotation_schedule_sha256,
            "criteria_document_sha256": evidence_bindings.criteria_document_sha256,
        },
    )


def _validate_synchronization_candidate_coverage(
    rows: tuple[TrialMetricRecord, ...],
    bindings: BatchEvidenceBindings,
) -> None:
    cross_modal = tuple(row for row in rows if row.role is MetricRole.IMU_VIDEO_CROSS_MODAL)
    if not cross_modal:
        return
    if bindings.synchronization_report_sha256 is not None:
        _validate_trial_synchronization_candidate_coverage(cross_modal, bindings)
        return
    ensemble_sha = bindings.synchronization_ensemble_sha256
    expected_ids = bindings.expected_synchronization_candidate_ids
    if ensemble_sha is None or not expected_ids:
        raise ValueError(
            "cross-modal K6 records require a bound synchronization ensemble and candidate manifest"
        )
    expected = set(expected_ids)
    grouped: dict[tuple[str, ...], list[TrialMetricRecord]] = defaultdict(list)
    for row in cross_modal:
        if row.synchronization_id not in expected:
            raise ValueError(
                f"cross-modal record uses unexpected synchronization candidate "
                f"{row.synchronization_id!r}"
            )
        metadata = row.metadata
        if metadata.get("synchronization_ensemble_sha256") != ensemble_sha:
            raise ValueError("cross-modal record synchronization ensemble hash is unbound")
        metadata_ids = tuple(metadata.get("expected_synchronization_candidate_ids", ()))
        if metadata_ids != expected_ids:
            raise ValueError("cross-modal record candidate manifest differs from batch bindings")
        candidate_payload = metadata.get("synchronization_candidate")
        if not isinstance(candidate_payload, Mapping) or (
            candidate_payload.get("candidate_id") != row.synchronization_id
        ):
            raise ValueError("cross-modal record lacks matching synchronization provenance")
        if metadata.get("method_selected_by_imu_agreement") is not False:
            raise ValueError("cross-modal record must prohibit selection by IMU agreement")
        grouped[_synchronization_coverage_key(row)].append(row)
    for members in grouped.values():
        candidate_ids = tuple(row.synchronization_id for row in members)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("cross-modal stratum repeats a synchronization candidate")
        observed = set(candidate_ids)
        if observed != expected:
            missing = sorted(expected - observed)
            extra = sorted(observed - expected)
            detail = f"missing={missing}, unexpected={extra}"
            raise ValueError(f"partial synchronization candidate coverage in K6 stratum: {detail}")


def _validate_trial_synchronization_candidate_coverage(
    rows: tuple[TrialMetricRecord, ...],
    bindings: BatchEvidenceBindings,
) -> None:
    report_sha = bindings.synchronization_report_sha256
    manifest = bindings.synchronization_trial_manifest
    assert report_sha is not None
    grouped: dict[tuple[str, ...], list[TrialMetricRecord]] = defaultdict(list)
    for row in rows:
        trial_manifest = manifest.get(row.trial_id)
        if not isinstance(trial_manifest, Mapping):
            raise ValueError("cross-modal K6 record has no same-trial K5 evidence")
        expected = tuple(trial_manifest.get("expected_candidate_ids", ()))
        observed = set(trial_manifest.get("observed_candidate_ids", ()))
        missing = dict(trial_manifest.get("missing_candidate_reasons", {}))
        candidate_hashes = dict(trial_manifest.get("candidate_sha256_by_id", {}))
        metadata = row.metadata
        exact_bindings = {
            "synchronization_report_sha256": report_sha,
            "synchronization_series_id": trial_manifest.get("series_id"),
            "synchronization_trial_id": row.trial_id,
            "synchronization_source_video_sha256": row.source_video_sha256,
            "synchronization_presentation_pts_sha256": trial_manifest.get(
                "presentation_pts_sha256"
            ),
            "synchronization_presentation_timestamps_sha256": trial_manifest.get(
                "presentation_timestamps_sha256"
            ),
            "synchronization_imu_timestamps_sha256": trial_manifest.get(
                "imu_timestamps_sha256"
            ),
            "synchronization_timing_input_sha256": trial_manifest.get(
                "timing_input_sha256"
            ),
            "synchronization_ensemble_sha256": trial_manifest.get(
                "native_ensemble_sha256"
            ),
        }
        if row.series_id != trial_manifest.get("series_id"):
            raise ValueError("K6 series identity differs from its same-trial K5 evidence")
        if row.source_video_sha256 != trial_manifest.get("source_video_sha256"):
            raise ValueError("K6 source video differs from its same-trial K5 evidence")
        mismatch = next(
            (
                key
                for key, expected_value in exact_bindings.items()
                if metadata.get(key) != expected_value
            ),
            None,
        )
        if mismatch is not None:
            raise ValueError(f"cross-modal K6 record is not bound to same-trial {mismatch}")
        if tuple(metadata.get("expected_synchronization_candidate_ids", ())) != expected:
            raise ValueError("cross-modal K6 candidate manifest differs from same-trial K5")
        if dict(metadata.get("synchronization_candidate_sha256_by_id", {})) != candidate_hashes:
            raise ValueError("cross-modal K6 candidate hashes differ from same-trial K5")
        if metadata.get("method_selected_by_imu_agreement") is not False:
            raise ValueError("cross-modal record must prohibit selection by IMU agreement")
        if row.synchronization_id not in set(expected):
            raise ValueError("cross-modal record uses an undeclared same-trial candidate")
        candidate_payload = metadata.get("synchronization_candidate")
        if not isinstance(candidate_payload, Mapping) or (
            candidate_payload.get("candidate_id") != row.synchronization_id
        ):
            raise ValueError("cross-modal record lacks matching synchronization provenance")
        candidate_sha = metadata.get("synchronization_candidate_sha256")
        if (
            not _is_sha256(candidate_sha)
            or _sha256(_jsonable(candidate_payload)) != candidate_sha
            or candidate_hashes.get(row.synchronization_id) != candidate_sha
        ):
            raise ValueError("cross-modal K6 candidate payload differs from same-trial K5")
        status = metadata.get("synchronization_candidate_status", "observed")
        if row.synchronization_id in observed:
            if status != "observed":
                raise ValueError("observed K5 candidate was relabelled missing in K6")
        elif row.synchronization_id in missing:
            expected_missing_payload = {
                "candidate_id": row.synchronization_id,
                "status": "missing",
                "missing_reason": missing[row.synchronization_id],
            }
            if (
                status != "missing"
                or row.value is not None
                or not row.missing_reason.startswith("k5_candidate_unavailable:")
                or _jsonable(candidate_payload) != expected_missing_payload
            ):
                raise ValueError("missing K5 candidate lacks explicit same-trial K6 missingness")
        else:  # pragma: no cover - BatchEvidenceBindings rejects this first.
            raise ValueError("same-trial synchronization manifest is inconsistent")
        grouped[_synchronization_coverage_key(row)].append(row)
    for members in grouped.values():
        expected = set(
            manifest[members[0].trial_id].get("expected_candidate_ids", ())
        )
        candidate_ids = tuple(row.synchronization_id for row in members)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("cross-modal stratum repeats a synchronization candidate")
        if set(candidate_ids) != expected:
            raise ValueError("partial synchronization candidate coverage in K6 stratum")


def _synchronization_coverage_key(row: TrialMetricRecord) -> tuple[str, ...]:
    intended_representation = str(
        row.metadata.get("intended_representation", row.representation.value)
    )
    return (
        row.series_id,
        row.trial_id,
        row.direction,
        row.metric_name,
        row.units,
        row.estimand_id,
        row.sensor_id,
        row.phase_bin,
        row.visibility_class,
        row.role.value,
        row.source_video_sha256,
        row.backend_id,
        row.preprocessing_id,
        row.geometry_source,
        row.scale_model,
        row.configuration_sha256,
        intended_representation,
    )


def build_capstone_batch_aggregate(
    report: BatchValidationReport,
    *,
    expected_trial_ids: Sequence[str],
    expected_configuration_sha256: Sequence[str],
) -> CapstoneBatchAggregate:
    """Validate and wrap complete full-corpus K6 evidence for the strict gate.

    The expected trial/configuration manifests are predeclared inputs, not
    inferred success claims.  Every trial/configuration cell must include the
    complete K5 candidate manifest.  Missing or unmatched comparisons remain
    explicit missing records; no candidate is ranked by cross-modal agreement.
    """

    aggregate = CapstoneBatchAggregate(
        report=report,
        expected_trial_ids=tuple(expected_trial_ids),
        expected_configuration_sha256=tuple(expected_configuration_sha256),
    )
    rows = report.records
    if not rows:
        raise ValueError("K6 capstone export requires whole-trial records")
    bindings = report.evidence_bindings
    required_bindings = {
        "protocol_sha256": bindings.protocol_sha256,
        "partition_manifest_sha256": bindings.partition_manifest_sha256,
        "configuration_matrix_sha256": bindings.configuration_matrix_sha256,
        "annotation_campaign_payload_sha256": bindings.annotation_campaign_payload_sha256,
        "annotation_schedule_sha256": bindings.annotation_schedule_sha256,
        "criteria_document_sha256": bindings.criteria_document_sha256,
        "synchronization_report_sha256": bindings.synchronization_report_sha256,
    }
    missing_binding = next(
        (
            name
            for name, value in required_bindings.items()
            if value is None or not _is_sha256(value)
        ),
        None,
    )
    if missing_binding is not None:
        raise ValueError(f"K6 capstone export lacks exact {missing_binding} binding")
    if not bindings.synchronization_trial_manifest:
        raise ValueError("K6 capstone export lacks the trial-scoped K5 manifest")

    _validate_synchronization_candidate_coverage(rows, bindings)
    expected_trials = set(aggregate.expected_trial_ids)
    expected_configurations = set(aggregate.expected_configuration_sha256)
    series_by_trial: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        series_by_trial[row.trial_id].add(row.series_id)
    if any(len(series) != 1 for series in series_by_trial.values()):
        raise ValueError("K6 capstone trial identifiers collide across series")
    observed_trials = set(series_by_trial)
    observed_configurations = {row.configuration_sha256 for row in rows}
    if observed_trials != expected_trials:
        raise ValueError("K6 record trials do not match the predeclared full-corpus manifest")
    if set(bindings.synchronization_trial_manifest) != expected_trials:
        raise ValueError("K6 synchronization evidence lacks a predeclared full-corpus trial")
    if observed_configurations != expected_configurations:
        raise ValueError("K6 record configurations do not match the predeclared matrix manifest")

    expected_pairs = {
        (trial_id, configuration_sha256)
        for trial_id in aggregate.expected_trial_ids
        for configuration_sha256 in aggregate.expected_configuration_sha256
    }
    observed_pairs = {(row.trial_id, row.configuration_sha256) for row in rows}
    if observed_pairs != expected_pairs:
        raise ValueError("K6 batch lacks complete trial-by-configuration coverage")
    cross_modal = tuple(row for row in rows if row.role is MetricRole.IMU_VIDEO_CROSS_MODAL)
    cross_modal_pairs = {(row.trial_id, row.configuration_sha256) for row in cross_modal}
    if cross_modal_pairs != expected_pairs:
        raise ValueError(
            "K6 batch requires explicit cross-modal candidate evidence for every trial/configuration"
        )

    expected_sync_provenance = {
        "protocol_sha256": bindings.protocol_sha256,
        "partition_manifest_sha256": bindings.partition_manifest_sha256,
        "configuration_matrix_sha256": bindings.configuration_matrix_sha256,
        "annotation_campaign_payload_sha256": bindings.annotation_campaign_payload_sha256,
        "annotation_schedule_sha256": bindings.annotation_schedule_sha256,
        "criteria_document_sha256": bindings.criteria_document_sha256,
        "imu_agreement_used_for_method_selection": False,
    }
    for row in cross_modal:
        provenance = row.metadata.get("synchronization_ensemble_provenance")
        if not isinstance(provenance, Mapping):
            raise ValueError("K6 cross-modal record lacks complete K5 provenance")
        mismatch = next(
            (
                name
                for name, expected in expected_sync_provenance.items()
                if provenance.get(name) != expected
            ),
            None,
        )
        if mismatch is not None:
            raise ValueError(f"K5/K6 evidence binding differs for {mismatch}")
        if row.metadata.get("candidate_retained_without_agreement_ranking") is not True:
            raise ValueError("K6 cross-modal record does not prove unranked candidate retention")
        if row.metadata.get("missing_samples_filled") is not False:
            raise ValueError("K6 cross-modal record cannot fill missing samples")
        trial_manifest = bindings.synchronization_trial_manifest[row.trial_id]
        if (
            row.metadata.get("synchronization_report_sha256")
            != bindings.synchronization_report_sha256
            or row.metadata.get("synchronization_ensemble_sha256")
            != trial_manifest.get("native_ensemble_sha256")
            or row.metadata.get("synchronization_trial_id") != row.trial_id
            or row.metadata.get("synchronization_series_id") != row.series_id
            or row.metadata.get("synchronization_source_video_sha256")
            != row.source_video_sha256
        ):
            raise ValueError("K6 record references synchronization evidence from another trial")

    scientific_scope = report.scientific_scope
    if (
        scientific_scope.get("statistical_unit") != "whole trial"
        or scientific_scope.get("individual_frames_counted_as_participants") is not False
        or scientific_scope.get("imu_is_independent_ground_truth") is not False
        or scientific_scope.get("method_selected_by_imu_agreement") is not False
    ):
        raise ValueError("K6 capstone report violates trial-unit or no-IMU-selection safeguards")

    native_digest = _sha256(
        {
            "schema": "cervical_imu_lab.stage_k6_batch_evidence.v2",
            "group_by": list(report.group_by),
            "evidence_bindings": bindings.to_dict(),
            "records": [
                _record_payload(row) for row in sorted(rows, key=lambda item: item.record_key)
            ],
        }
    )
    if report.report_sha256 != native_digest:
        raise ValueError("K6 native report hash does not bind its records and evidence")
    return aggregate


def export_capstone_batch_aggregate(
    aggregate: CapstoneBatchAggregate,
    destination: str | Path,
) -> Path:
    """Write the strict-gate-ready K6 aggregate as canonical JSON."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(aggregate.to_dict(), indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    return path


def export_batch_report(report: BatchValidationReport, directory: str | Path) -> dict[str, Path]:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "stage_k6_batch_report.json"
    csv_path = target / "stage_k6_trial_metrics.csv"
    json_path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    records = report.to_dict()["records"]
    columns = [
        "series_id",
        "trial_id",
        "direction",
        "metric_name",
        "estimand_id",
        "units",
        "role",
        "value",
        "sensor_id",
        "phase_bin",
        "visibility_class",
        "backend_id",
        "preprocessing_id",
        "synchronization_id",
        "geometry_source",
        "scale_model",
        "representation",
        "observed_sample_count",
        "possible_sample_count",
        "coverage",
        "uncertainty_lower",
        "uncertainty_upper",
        "missing_reason",
        "source_video_sha256",
        "configuration_sha256",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return {"json": json_path, "csv": csv_path}


__all__ = [
    "AggregatedTrialMetric",
    "BatchEvidenceBindings",
    "BatchValidationReport",
    "CapstoneBatchAggregate",
    "CandidateAgreementOutcome",
    "CrossModalAgreementKind",
    "CrossModalRecordSpecification",
    "MetricRole",
    "ObservationRepresentation",
    "TrialMetricRecord",
    "aggregate_trial_metrics",
    "build_capstone_batch_aggregate",
    "export_capstone_batch_aggregate",
    "export_batch_report",
    "phase_binned_trial_records",
    "records_from_agreement",
    "records_from_synchronization_ensemble",
    "records_from_trial_synchronization_evidence",
]
