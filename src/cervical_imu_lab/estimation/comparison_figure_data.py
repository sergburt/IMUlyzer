"""Deterministic scientific data adapters for IMU comparison figures.

The comparison runner deliberately accepts generic :class:`AttemptOutput`
objects.  This module is the stricter publication-facing boundary: it validates
the shared numerical schema, pairs every comparator with the locked reference,
retains failure/missingness rows, and produces immutable scalar tables for
IMU-C1 through IMU-C9.  None of the outcomes are accuracy estimates.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from cervical_imu_lab.persistence.comparison_bundle import (
    inspect_comparison_bundle,
    load_comparison_bundle,
)

from .comparison_runner import (
    AttemptRecord,
    AttemptStatus,
    ComparisonRunResult,
    RunState,
    build_attempts,
)
from .comparison_specs import (
    AlgorithmConfiguration,
    ComparisonFamily,
    OrientationEstimator,
    canonical_sha256,
    changed_components,
)
from .scientific_array_contract import OUTPUT_SCHEMA, validate_scientific_array_contract

COMPARISON_FIGURE_DATA_SCHEMA = "cervical_imu_lab.imu_comparison_figure_data.v1"
COMPARISON_ATTEMPT_ARRAY_SCHEMA = OUTPUT_SCHEMA
ANCHOR_SENSOR_ID = "S8"
ANCHOR_LABEL = "S8/C7"
EXPECTED_SENSOR_IDS = ("S8", "S7", "S6", "S5", "S4", "S3", "S2", "S1")

MANDATORY_ARRAY_NAMES = (
    "time_s",
    "phase_percent",
    "external_angle_deg",
    "functional_orientation_deg",
    "sensing_centre_position_mm",
    "valid_mask",
)
OPTIONAL_DIAGNOSTIC_ARRAY_NAMES = (
    "gyro_bias_rad_s",
    "gyro_bias_sigma_rad_s",
    "rest_detected",
)

type Scalar = str | int | float | bool | None


class ComparisonFigureId(StrEnum):
    IMU_C1 = "IMU-C1"
    IMU_C2 = "IMU-C2"
    IMU_C3 = "IMU-C3"
    IMU_C4 = "IMU-C4"
    IMU_C5 = "IMU-C5"
    IMU_C6 = "IMU-C6"
    IMU_C7 = "IMU-C7"
    IMU_C8 = "IMU-C8"
    IMU_C9 = "IMU-C9"


class FigureDataState(StrEnum):
    AVAILABLE = "available"
    PARTIAL = "partial_with_explicit_missingness"
    UNAVAILABLE = "unavailable"


class FigureDisplayMode(StrEnum):
    AUTO = "auto"
    OVERLAY = "overlay"
    SMALL_MULTIPLES = "small_multiples"


class ComparisonOutcome(StrEnum):
    FUNCTIONAL_ORIENTATION_RMS_DEG = "functional_orientation_rms_difference_deg"
    ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG = "endpoint_external_angle_difference_deg"
    WHOLE_PHASE_EXTERNAL_ANGLE_RMS_DEG = "whole_phase_external_angle_rms_difference_deg"
    WHOLE_CHAIN_RMS_MM = "whole_chain_sensing_centre_rms_difference_mm"
    ENDPOINT_EXTERNAL_ANGLE_CHANGE_DEG = "endpoint_external_angle_change_deg"


class AttemptFigureState(StrEnum):
    COMPLETED = "completed"
    MISSING = "missing"
    FAILED = "failed"
    CANCELLED = "cancelled"
    UNAVAILABLE = "unavailable"


class IncompatibleRunPolicy(StrEnum):
    REJECT = "reject"
    PARTITION = "partition"


class ComparisonOutputSchemaError(ValueError):
    """A completed attempt cannot support figures without inventing data."""


def _clean_scalar(value: Any) -> Scalar:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("figure tables use null, not NaN or infinity")
        return value
    raise TypeError(f"figure table values must be scalar JSON values, got {type(value).__name__}")


@dataclass(frozen=True, slots=True)
class FigureTable:
    """Immutable, deterministic, unit-annotated scalar table."""

    name: str
    columns: tuple[str, ...]
    units: tuple[str | None, ...]
    rows: tuple[tuple[Scalar, ...], ...] = ()

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        columns = tuple(str(item).strip() for item in self.columns)
        units = tuple(None if item is None else str(item) for item in self.units)
        if not name or not columns or any(not item for item in columns):
            raise ValueError("figure table name and columns are required")
        if len(columns) != len(set(columns)):
            raise ValueError("figure table columns must be unique")
        if len(units) != len(columns):
            raise ValueError("figure table units must align with columns")
        rows = tuple(tuple(_clean_scalar(value) for value in row) for row in self.rows)
        if any(len(row) != len(columns) for row in rows):
            raise ValueError("figure table rows must align with columns")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "columns", columns)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "rows", rows)

    def records(self) -> tuple[dict[str, Scalar], ...]:
        return tuple(dict(zip(self.columns, row, strict=True)) for row in self.rows)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "columns": list(self.columns),
            "units": list(self.units),
            "rows": [list(row) for row in self.rows],
        }

    @property
    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class ComparisonFigureProvenance:
    run_id: str
    manifest_sha256: str
    family: str
    mode: str
    common_pipeline_sha256: str
    trial_ids: tuple[str, ...]
    source_digests: tuple[tuple[str, str], ...]
    code_identity: tuple[str, str]
    attempt_output_sha256: tuple[tuple[str, str | None], ...]
    bundle_path: str | None = None
    bundle_sha256: str | None = None
    result_sha256: str | None = None
    selected_runs: tuple[
        tuple[str, str, str | None, str | None], ...
    ] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "manifest_sha256": self.manifest_sha256,
            "family": self.family,
            "mode": self.mode,
            "common_pipeline_sha256": self.common_pipeline_sha256,
            "trial_ids": list(self.trial_ids),
            "source_digests": [
                {"name": name, "sha256": digest} for name, digest in self.source_digests
            ],
            "code_identity": {
                "name": self.code_identity[0],
                "sha256": self.code_identity[1],
            },
            "attempt_output_sha256": [
                {"attempt_id": attempt_id, "output_sha256": digest}
                for attempt_id, digest in self.attempt_output_sha256
            ],
            "bundle_path": self.bundle_path,
            "bundle_sha256": self.bundle_sha256,
            "result_sha256": self.result_sha256,
            "selected_runs": [
                {
                    "run_id": run_id,
                    "manifest_sha256": manifest_sha256,
                    "bundle_sha256": selected_bundle_sha256,
                    "result_sha256": selected_result_sha256,
                }
                for (
                    run_id,
                    manifest_sha256,
                    selected_bundle_sha256,
                    selected_result_sha256,
                ) in self.selected_runs
            ],
        }


def _readonly(value: NDArray[Any]) -> NDArray[Any]:
    array = np.asarray(value).copy()
    array.setflags(write=False)
    return array


@dataclass(frozen=True, slots=True, eq=False)
class ScientificAttemptData:
    trial_id: str
    series_id: str
    direction: str
    sensor_ids: tuple[str, ...]
    anchor_sensor_id: str
    time_s: NDArray[np.float64]
    phase_percent: NDArray[np.float64]
    external_angle_deg: NDArray[np.float64]
    functional_orientation_deg: NDArray[np.float64]
    sensing_centre_position_mm: NDArray[np.float64]
    valid_mask: NDArray[np.bool_]
    gyro_bias_rad_s: NDArray[np.float64] | None = None
    gyro_bias_sigma_rad_s: NDArray[np.float64] | None = None
    rest_detected: NDArray[np.bool_] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in (
            "time_s",
            "phase_percent",
            "external_angle_deg",
            "functional_orientation_deg",
            "sensing_centre_position_mm",
            "valid_mask",
            "gyro_bias_rad_s",
            "gyro_bias_sigma_rad_s",
            "rest_detected",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _readonly(value))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def anchor_index(self) -> int:
        return self.sensor_ids.index(self.anchor_sensor_id)

    @property
    def sample_count(self) -> int:
        return int(self.time_s.size)


@dataclass(frozen=True, slots=True)
class AdaptedAttempt:
    record: AttemptRecord
    state: AttemptFigureState
    reason: str
    data: ScientificAttemptData | None = None

    @property
    def usable(self) -> bool:
        return self.state is AttemptFigureState.COMPLETED and self.data is not None


@dataclass(frozen=True, slots=True)
class ComparisonFigureDataset:
    result: ComparisonRunResult
    attempts: tuple[AdaptedAttempt, ...]
    provenance: ComparisonFigureProvenance

    def __post_init__(self) -> None:
        if len(self.attempts) != len(self.result.records):
            raise ValueError("figure dataset must preserve every comparison attempt")

    @property
    def configurations(self) -> tuple[AlgorithmConfiguration, ...]:
        return (self.result.manifest.reference, *self.result.manifest.comparators)

    def attempt(
        self,
        trial_id: str,
        configuration: AlgorithmConfiguration,
    ) -> AdaptedAttempt:
        matches = tuple(
            item
            for item in self.attempts
            if item.record.attempt.trial_id == trial_id
            and item.record.attempt.configuration.configuration_sha256
            == configuration.configuration_sha256
        )
        if len(matches) != 1:
            raise ValueError("comparison result does not contain exactly one requested attempt")
        return matches[0]


@dataclass(frozen=True, slots=True)
class RunSetCompatibilityIssue:
    code: str
    message: str
    run_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ComparisonFigureRunSet:
    partitions: tuple[ComparisonFigureDataset, ...]
    issues: tuple[RunSetCompatibilityIssue, ...]
    selected_run_ids: tuple[str, ...]

    @property
    def selection_sha256(self) -> str:
        return canonical_sha256(
            {
                "selected_run_ids": list(self.selected_run_ids),
                "partition_manifest_sha256": [
                    item.result.manifest.manifest_sha256 for item in self.partitions
                ],
                "issues": [
                    {
                        "code": item.code,
                        "message": item.message,
                        "run_ids": list(item.run_ids),
                    }
                    for item in self.issues
                ],
            }
        )


@dataclass(frozen=True, slots=True)
class ComparisonFigureData:
    figure_id: ComparisonFigureId
    title: str
    state: FigureDataState
    message: str
    display_mode: FigureDisplayMode
    comparator_configuration_sha256: tuple[str, ...]
    unit_groups: tuple[str, ...]
    tables: tuple[FigureTable, ...]
    notes: tuple[str, ...]
    provenance: ComparisonFigureProvenance

    def table(self, name: str) -> FigureTable:
        matches = tuple(item for item in self.tables if item.name == name)
        if len(matches) != 1:
            raise KeyError(name)
        return matches[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": COMPARISON_FIGURE_DATA_SCHEMA,
            "figure_id": self.figure_id.value,
            "title": self.title,
            "state": self.state.value,
            "message": self.message,
            "display_mode": self.display_mode.value,
            "comparator_configuration_sha256": list(
                self.comparator_configuration_sha256
            ),
            "unit_groups": list(self.unit_groups),
            "tables": [item.to_dict() for item in self.tables],
            "notes": list(self.notes),
            "provenance": self.provenance.to_dict(),
            "scientific_interpretation": (
                "algorithm_or_configuration_dependence_not_accuracy_or_ground_truth_error"
            ),
        }

    @property
    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True, slots=True)
class _Pair:
    trial_id: str
    reference: AdaptedAttempt
    comparator: AdaptedAttempt
    state: AttemptFigureState
    reason: str

    @property
    def usable(self) -> bool:
        return (
            self.state is AttemptFigureState.COMPLETED
            and self.reference.data is not None
            and self.comparator.data is not None
        )


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_comparison_figure_dataset(path: str | Path) -> ComparisonFigureDataset:
    """Load a hash-verified comparison bundle and adapt every preserved attempt."""

    source = Path(path).expanduser().resolve()
    inspection = inspect_comparison_bundle(source)
    if not inspection.valid:
        raise ValueError(f"comparison bundle is invalid: {inspection.message}")
    result = load_comparison_bundle(source)
    return adapt_comparison_run_result(
        result,
        bundle_path=source,
        bundle_sha256=_file_sha256(source),
        result_sha256=inspection.result_sha256,
    )


def adapt_comparison_run_result(
    result: ComparisonRunResult,
    *,
    bundle_path: str | Path | None = None,
    bundle_sha256: str | None = None,
    result_sha256: str | None = None,
) -> ComparisonFigureDataset:
    """Validate completed outputs without replacing failures or incomplete schemas."""

    source_sha256_by_name = {item.name: item.sha256 for item in result.manifest.sources}
    adapted = tuple(
        _adapt_record(
            record,
            common_pipeline_sha256=result.manifest.common_pipeline.common_pipeline_sha256,
            source_sha256_by_name=source_sha256_by_name,
        )
        for record in result.records
    )
    path_text = None if bundle_path is None else str(Path(bundle_path).expanduser().resolve())
    provenance = ComparisonFigureProvenance(
        run_id=result.manifest.run_id,
        manifest_sha256=result.manifest.manifest_sha256,
        family=result.manifest.family.value,
        mode=result.manifest.mode.value,
        common_pipeline_sha256=result.manifest.common_pipeline.common_pipeline_sha256,
        trial_ids=result.manifest.scope.trial_ids,
        source_digests=tuple((item.name, item.sha256) for item in result.manifest.sources),
        code_identity=(
            result.manifest.code_identity.name,
            result.manifest.code_identity.sha256,
        ),
        attempt_output_sha256=tuple(
            (
                record.attempt.attempt_id,
                None if record.output is None else record.output.output_sha256,
            )
            for record in result.records
        ),
        bundle_path=path_text,
        bundle_sha256=bundle_sha256,
        result_sha256=result_sha256,
        selected_runs=(
            (
                result.manifest.run_id,
                result.manifest.manifest_sha256,
                bundle_sha256,
                result_sha256,
            ),
        ),
    )
    return ComparisonFigureDataset(result, adapted, provenance)


def prepare_comparison_figure_run_set(
    datasets: Sequence[ComparisonFigureDataset],
    *,
    on_incompatible: IncompatibleRunPolicy | str = IncompatibleRunPolicy.REJECT,
) -> ComparisonFigureRunSet:
    """Merge compatible selected runs or partition them without pooling branches.

    Cross-run merging is deliberately stricter than displaying one bundle.  It
    requires an identical locked reference, scope, evidence identities,
    estimand, geometry, coordinate frame, phase grids, and reference arrays.
    The declared comparison family still determines the one factor allowed to
    vary.  Comparator outputs remain distinct configurations and are never
    averaged together.
    """

    selected = tuple(datasets)
    if not selected:
        raise ValueError("comparison figure run set cannot be empty")
    policy = IncompatibleRunPolicy(on_incompatible)
    groups: list[list[ComparisonFigureDataset]] = []
    issues: list[RunSetCompatibilityIssue] = []
    for dataset in selected:
        placed = False
        for group in groups:
            differences = _run_compatibility_differences(group[0], dataset)
            if not differences:
                group.append(dataset)
                placed = True
                break
        if placed:
            continue
        if groups:
            differences = _run_compatibility_differences(groups[0][0], dataset)
            issues.append(
                RunSetCompatibilityIssue(
                    "INCOMPATIBLE_SELECTED_RUN",
                    "; ".join(differences),
                    (groups[0][0].result.manifest.run_id, dataset.result.manifest.run_id),
                )
            )
        groups.append([dataset])
    if policy is IncompatibleRunPolicy.REJECT and len(groups) > 1:
        detail = " | ".join(item.message for item in issues)
        raise ValueError("selected comparison runs are not scientifically comparable: " + detail)
    partitions = tuple(_merge_compatible_run_group(tuple(group)) for group in groups)
    return ComparisonFigureRunSet(
        partitions,
        tuple(issues),
        tuple(item.result.manifest.run_id for item in selected),
    )


def _run_compatibility_differences(
    first: ComparisonFigureDataset,
    second: ComparisonFigureDataset,
) -> tuple[str, ...]:
    left = first.result.manifest
    right = second.result.manifest
    differences: list[str] = []
    if left.family is not right.family:
        differences.append("comparison family differs")
    if left.mode is not right.mode:
        differences.append("comparison mode differs")
    if left.scope.to_dict() != right.scope.to_dict():
        differences.append("trial scope or stratum differs")
    if left.reference.configuration_sha256 != right.reference.configuration_sha256:
        differences.append("locked reference configuration differs")
    if left.common_pipeline != right.common_pipeline:
        differences.append("common pipeline factors differ")
    if left.sources != right.sources:
        differences.append("source evidence identities differ")
    if left.code_identity != right.code_identity:
        differences.append("code identity differs")
    if differences:
        return tuple(differences)
    required_context = ("estimand_id", "geometry_sha256", "coordinate_frame")
    for trial_id in left.scope.trial_ids:
        left_attempt = first.attempt(trial_id, left.reference)
        right_attempt = second.attempt(trial_id, right.reference)
        if not left_attempt.usable or not right_attempt.usable:
            differences.append(f"{trial_id}: locked reference is not schema-complete in both runs")
            continue
        assert left_attempt.data is not None and right_attempt.data is not None
        for field_name in required_context:
            left_value = left_attempt.data.metadata.get(field_name)
            right_value = right_attempt.data.metadata.get(field_name)
            if left_value is None or right_value is None:
                differences.append(
                    f"{trial_id}: cross-run comparison lacks required {field_name} identity"
                )
            elif left_value != right_value:
                differences.append(f"{trial_id}: {field_name} differs")
        if not np.array_equal(
            left_attempt.data.phase_percent, right_attempt.data.phase_percent
        ):
            differences.append(f"{trial_id}: normalized phase grid differs")
        if not _scientific_arrays_equal(left_attempt.data, right_attempt.data):
            differences.append(f"{trial_id}: locked reference numerical output differs")
    return tuple(dict.fromkeys(differences))


def _merge_compatible_run_group(
    datasets: tuple[ComparisonFigureDataset, ...],
) -> ComparisonFigureDataset:
    if len(datasets) == 1:
        return datasets[0]
    base = datasets[0].result.manifest
    comparators: list[AlgorithmConfiguration] = []
    seen: set[str] = set()
    for dataset in datasets:
        for configuration in dataset.result.manifest.comparators:
            if configuration.configuration_sha256 not in seen:
                comparators.append(configuration)
                seen.add(configuration.configuration_sha256)
    merged_manifest = replace(base, comparators=tuple(comparators))
    records: list[AttemptRecord] = []
    for attempt in build_attempts(merged_manifest):
        candidates = tuple(
            dataset.attempt(attempt.trial_id, attempt.configuration).record
            for dataset in datasets
            if any(
                configuration.configuration_sha256
                == attempt.configuration.configuration_sha256
                for configuration in dataset.configurations
            )
        )
        if not candidates:
            raise ValueError("compatible run merge lost a planned attempt")
        first = candidates[0]
        for candidate in candidates[1:]:
            first_digest = None if first.output is None else first.output.output_sha256
            candidate_digest = None if candidate.output is None else candidate.output.output_sha256
            if first.status is not candidate.status or first_digest != candidate_digest:
                raise ValueError(
                    "selected runs disagree on a duplicate reference/comparator attempt; "
                    "branches were not averaged"
                )
        records.append(
            AttemptRecord(
                attempt,
                first.status,
                first.runtime_seconds,
                first.output,
                first.message,
                first.exception_type,
            )
        )
    statuses = {item.status for item in records}
    if statuses & {AttemptStatus.CANCELLED, AttemptStatus.NOT_ATTEMPTED_CANCELLED}:
        state = RunState.CANCELLED
    elif statuses & {AttemptStatus.FAILED, AttemptStatus.MISSING}:
        state = RunState.COMPLETE_WITH_FAILURES
    else:
        state = RunState.COMPLETE
    merged_result = ComparisonRunResult(
        merged_manifest,
        state,
        tuple(records),
        sum(item.runtime_seconds for item in records),
    )
    merged = adapt_comparison_run_result(merged_result)
    selected_runs = tuple(
        item
        for dataset in datasets
        for item in dataset.provenance.selected_runs
    )
    provenance = replace(
        merged.provenance,
        selected_runs=selected_runs,
        bundle_path=None,
        bundle_sha256=None,
        result_sha256=None,
    )
    return replace(merged, provenance=provenance)


def _adapt_record(
    record: AttemptRecord,
    *,
    common_pipeline_sha256: str,
    source_sha256_by_name: Mapping[str, str],
) -> AdaptedAttempt:
    status = record.status
    if status in {AttemptStatus.COMPLETED, AttemptStatus.CACHED}:
        assert record.output is not None
        try:
            data = _validate_output(
                record,
                common_pipeline_sha256=common_pipeline_sha256,
                source_sha256_by_name=source_sha256_by_name,
            )
        except ComparisonOutputSchemaError as exc:
            return AdaptedAttempt(record, AttemptFigureState.UNAVAILABLE, str(exc))
        return AdaptedAttempt(record, AttemptFigureState.COMPLETED, "", data)
    state = {
        AttemptStatus.MISSING: AttemptFigureState.MISSING,
        AttemptStatus.FAILED: AttemptFigureState.FAILED,
        AttemptStatus.CANCELLED: AttemptFigureState.CANCELLED,
        AttemptStatus.NOT_ATTEMPTED_CANCELLED: AttemptFigureState.CANCELLED,
    }[status]
    reason = record.message.strip() or status.value
    return AdaptedAttempt(record, state, reason)


def _numeric_array(
    arrays: Mapping[str, NDArray[Any]],
    name: str,
    shape: tuple[int, ...],
) -> NDArray[np.float64]:
    array = np.asarray(arrays[name])
    if array.shape != shape or not np.issubdtype(array.dtype, np.number):
        raise ComparisonOutputSchemaError(f"{name} must have numeric shape {shape}")
    return np.asarray(array, dtype=np.float64)


def _validate_output(
    record: AttemptRecord,
    *,
    common_pipeline_sha256: str,
    source_sha256_by_name: Mapping[str, str],
) -> ScientificAttemptData:
    assert record.output is not None
    arrays = record.output.arrays
    absent = [name for name in MANDATORY_ARRAY_NAMES if name not in arrays]
    if absent:
        raise ComparisonOutputSchemaError(
            "completed output is unavailable to scientific figures; missing arrays: "
            + ", ".join(absent)
        )
    metadata = dict(record.output.metadata)
    try:
        validate_scientific_array_contract(metadata, arrays)
    except ValueError as exc:
        raise ComparisonOutputSchemaError(str(exc)) from exc
    if metadata.get("configuration_sha256") != record.attempt.configuration.configuration_sha256:
        raise ComparisonOutputSchemaError(
            "metadata configuration_sha256 differs from the locked attempt"
        )
    if metadata.get("common_pipeline_sha256") != common_pipeline_sha256:
        raise ComparisonOutputSchemaError(
            "metadata common_pipeline_sha256 differs from the locked manifest"
        )
    expected_source_sha256 = source_sha256_by_name.get(
        f"trial:{record.attempt.trial_id}"
    )
    if metadata.get("source_sha256") != expected_source_sha256:
        raise ComparisonOutputSchemaError(
            "metadata source_sha256 differs from the locked trial evidence"
        )
    trial_id = str(metadata.get("trial_id", "")).strip()
    series_id = str(metadata.get("series_id", "")).strip().upper()
    direction = str(metadata.get("direction", "")).strip()
    sensor_ids = tuple(str(item).strip() for item in metadata.get("sensor_ids", ()))
    anchor_sensor_id = str(metadata.get("anchor_sensor_id", "")).strip()
    if trial_id != record.attempt.trial_id:
        raise ComparisonOutputSchemaError("metadata trial_id differs from the locked attempt")
    if not series_id or direction not in {"extension_to_flexion", "flexion_to_extension"}:
        raise ComparisonOutputSchemaError(
            "metadata requires series_id and a canonical movement direction"
        )
    if sensor_ids != EXPECTED_SENSOR_IDS:
        raise ComparisonOutputSchemaError(
            "metadata sensor_ids must be S8 through S1 in locked base-to-tip order"
        )
    if anchor_sensor_id != ANCHOR_SENSOR_ID or anchor_sensor_id not in sensor_ids:
        raise ComparisonOutputSchemaError("the constructed S8/C7 anchor must be sensor S8")
    if metadata.get("anchor_is_constructed_zero") is not True:
        raise ComparisonOutputSchemaError("metadata must declare S8/C7 as a constructed zero")
    estimand_id = str(metadata.get("estimand_id", "")).strip()
    geometry_sha256 = str(metadata.get("geometry_sha256", "")).strip()
    coordinate_frame = str(metadata.get("coordinate_frame", "")).strip()
    if not estimand_id or not coordinate_frame:
        raise ComparisonOutputSchemaError(
            "metadata requires explicit estimand_id and coordinate_frame"
        )
    if len(geometry_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in geometry_sha256
    ):
        raise ComparisonOutputSchemaError("metadata geometry_sha256 must be lowercase SHA-256")

    time = np.asarray(arrays["time_s"], dtype=np.float64)
    phase = np.asarray(arrays["phase_percent"], dtype=np.float64)
    if time.ndim != 1 or phase.shape != time.shape or time.size < 2:
        raise ComparisonOutputSchemaError("time_s and phase_percent must be aligned 1-D arrays")
    if not np.isfinite(time).all() or not np.isfinite(phase).all():
        raise ComparisonOutputSchemaError("time and phase coordinates must be finite")
    if np.any(np.diff(time) <= 0.0):
        raise ComparisonOutputSchemaError("time_s must be strictly increasing")
    if np.any(np.diff(phase) < 0.0) or phase[0] != 0.0 or phase[-1] != 100.0:
        raise ComparisonOutputSchemaError("phase_percent must increase from exactly 0 to 100")

    samples = int(time.size)
    sensors = len(sensor_ids)
    valid = np.asarray(arrays["valid_mask"])
    if valid.shape != (samples, sensors) or valid.dtype != np.bool_:
        raise ComparisonOutputSchemaError("valid_mask must be bool with shape samples×sensors")
    angle = _numeric_array(arrays, "external_angle_deg", (samples,))
    orientation = _numeric_array(
        arrays, "functional_orientation_deg", (samples, sensors)
    )
    position = _numeric_array(
        arrays, "sensing_centre_position_mm", (samples, sensors, 3)
    )
    sample_valid = valid.all(axis=1)
    if not np.isfinite(angle[sample_valid]).all() or not np.isnan(angle[~sample_valid]).all():
        raise ComparisonOutputSchemaError(
            "external_angle_deg must be finite only for all-sensor-valid samples and NaN otherwise"
        )
    if not np.isfinite(orientation[valid]).all() or not np.isnan(orientation[~valid]).all():
        raise ComparisonOutputSchemaError(
            "functional_orientation_deg must be finite at valid cells and NaN at invalid cells"
        )
    expanded = np.repeat(valid[:, :, None], 3, axis=2)
    if not np.isfinite(position[expanded]).all() or not np.isnan(position[~expanded]).all():
        raise ComparisonOutputSchemaError(
            "sensing_centre_position_mm must be finite at valid cells and NaN at invalid cells"
        )
    if not np.all(position[:, :, 2][valid] == 0.0):
        raise ComparisonOutputSchemaError("padded physiological sensing-centre z must be exactly zero")
    anchor_index = sensor_ids.index(anchor_sensor_id)
    anchor_valid = valid[:, anchor_index]
    if not np.all(position[:, anchor_index][anchor_valid] == 0.0):
        raise ComparisonOutputSchemaError("S8/C7 sensing-centre position must remain exact zero")

    bias = _optional_float_array(
        arrays, "gyro_bias_rad_s", (samples, sensors, 3), valid
    )
    sigma = _optional_float_array(
        arrays, "gyro_bias_sigma_rad_s", (samples, sensors), valid
    )
    rest = None
    if "rest_detected" in arrays:
        rest_array = np.asarray(arrays["rest_detected"])
        if rest_array.shape != (samples, sensors) or rest_array.dtype != np.bool_:
            raise ComparisonOutputSchemaError(
                "rest_detected must be bool with shape samples×sensors"
            )
        if np.any(rest_array[~valid]):
            raise ComparisonOutputSchemaError("rest_detected must be false at invalid cells")
        rest = rest_array
    return ScientificAttemptData(
        trial_id=trial_id,
        series_id=series_id,
        direction=direction,
        sensor_ids=sensor_ids,
        anchor_sensor_id=anchor_sensor_id,
        time_s=time,
        phase_percent=phase,
        external_angle_deg=angle,
        functional_orientation_deg=orientation,
        sensing_centre_position_mm=position,
        valid_mask=valid,
        gyro_bias_rad_s=bias,
        gyro_bias_sigma_rad_s=sigma,
        rest_detected=rest,
        metadata=metadata,
    )


def _optional_float_array(
    arrays: Mapping[str, NDArray[Any]],
    name: str,
    shape: tuple[int, ...],
    valid: NDArray[np.bool_],
) -> NDArray[np.float64] | None:
    if name not in arrays:
        return None
    array = _numeric_array(arrays, name, shape)
    expanded = valid if array.ndim == 2 else np.repeat(valid[:, :, None], 3, axis=2)
    valid_values = array[expanded]
    if np.isinf(valid_values).any() or not np.isnan(array[~expanded]).all():
        raise ComparisonOutputSchemaError(
            f"{name} must use finite values or explicit NaN at valid cells and NaN at invalid cells"
        )
    return array


def _configuration_label(configuration: AlgorithmConfiguration) -> str:
    orientation = {
        OrientationEstimator.CAUSAL_VQF_6D: "Causal VQF 6-D",
        OrientationEstimator.OFFLINE_VQF_6D: "OfflineVQF 6-D",
        OrientationEstimator.COMPLEMENTARY_6D: "Complementary filter 6-D",
        OrientationEstimator.GYRO_ONLY: "Gyro-only negative control",
    }[configuration.orientation]
    if configuration.grid_cell is not None:
        cell = configuration.grid_cell
        return (
            f"tauAcc={cell.tau_acc_s:g} s · lambda={cell.spatial_lambda:g} · "
            f"Huber={cell.huber_threshold_deg:g} deg"
        )
    if configuration.orientation is OrientationEstimator.OFFLINE_VQF_6D:
        return f"{orientation} · {configuration.bias_policy.value}"
    return orientation


def _selected_comparators(
    dataset: ComparisonFigureDataset,
    identifiers: Sequence[str] | None,
) -> tuple[AlgorithmConfiguration, ...]:
    available = dataset.result.manifest.comparators
    if identifiers is None:
        return available
    requested = tuple(str(item) for item in identifiers)
    selected = tuple(
        configuration
        for configuration in available
        if configuration.configuration_sha256 in requested
        or configuration.configuration_id in requested
    )
    if len(selected) != len(requested):
        known = {
            item.configuration_sha256 for item in selected
        } | {item.configuration_id for item in selected}
        missing = [item for item in requested if item not in known]
        raise ValueError("unknown comparator configuration(s): " + ", ".join(missing))
    return selected


def resolve_display_mode(
    requested: FigureDisplayMode | str,
    comparator_count: int,
) -> FigureDisplayMode:
    """Enforce the reference-plus-two literal overlay limit."""

    mode = FigureDisplayMode(requested)
    if comparator_count < 1:
        return FigureDisplayMode.SMALL_MULTIPLES
    if mode is FigureDisplayMode.OVERLAY and comparator_count > 2:
        raise ValueError("literal overlays are limited to the reference plus two comparators")
    if mode is FigureDisplayMode.AUTO:
        return (
            FigureDisplayMode.OVERLAY
            if comparator_count <= 2
            else FigureDisplayMode.SMALL_MULTIPLES
        )
    return mode


def _pair(
    dataset: ComparisonFigureDataset,
    trial_id: str,
    comparator: AlgorithmConfiguration,
    *,
    require_time_alignment: bool = False,
) -> _Pair:
    reference = dataset.attempt(trial_id, dataset.result.manifest.reference)
    compared = dataset.attempt(trial_id, comparator)
    unusable = [item for item in (reference, compared) if not item.usable]
    if unusable:
        state = _pair_failure_state(unusable)
        reason = "; ".join(
            f"{item.record.attempt.role} {item.state.value}: {item.reason}" for item in unusable
        )
        return _Pair(trial_id, reference, compared, state, reason)
    assert reference.data is not None and compared.data is not None
    left, right = reference.data, compared.data
    mismatch: list[str] = []
    if left.sensor_ids != right.sensor_ids:
        mismatch.append("sensor order")
    if left.series_id != right.series_id or left.direction != right.direction:
        mismatch.append("trial stratum")
    for context_name in ("estimand_id", "geometry_sha256", "coordinate_frame"):
        left_value = left.metadata.get(context_name)
        right_value = right.metadata.get(context_name)
        if left_value is None or right_value is None:
            mismatch.append(f"missing {context_name} identity")
        elif left_value != right_value:
            mismatch.append(context_name)
    if not np.array_equal(left.phase_percent, right.phase_percent):
        mismatch.append("phase grid")
    if require_time_alignment and not np.array_equal(left.time_s, right.time_s):
        mismatch.append("elapsed-time grid")
    if mismatch:
        return _Pair(
            trial_id,
            reference,
            compared,
            AttemptFigureState.UNAVAILABLE,
            "paired output mismatch: " + ", ".join(mismatch),
        )
    return _Pair(trial_id, reference, compared, AttemptFigureState.COMPLETED, "")


def _pair_failure_state(items: Sequence[AdaptedAttempt]) -> AttemptFigureState:
    for state in (
        AttemptFigureState.FAILED,
        AttemptFigureState.MISSING,
        AttemptFigureState.CANCELLED,
        AttemptFigureState.UNAVAILABLE,
    ):
        if any(item.state is state for item in items):
            return state
    return AttemptFigureState.UNAVAILABLE


def _pair_metrics(pair: _Pair) -> dict[ComparisonOutcome, tuple[float | None, int, int]]:
    outcomes = {
        outcome: (None, 0, 0)
        for outcome in (
            ComparisonOutcome.FUNCTIONAL_ORIENTATION_RMS_DEG,
            ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG,
            ComparisonOutcome.WHOLE_PHASE_EXTERNAL_ANGLE_RMS_DEG,
            ComparisonOutcome.WHOLE_CHAIN_RMS_MM,
        )
    }
    if not pair.usable:
        return outcomes
    assert pair.reference.data is not None and pair.comparator.data is not None
    reference, comparator = pair.reference.data, pair.comparator.data
    common = reference.valid_mask & comparator.valid_mask

    orientation_expected = int(common.size)
    orientation_valid = common & np.isfinite(reference.functional_orientation_deg)
    orientation_valid &= np.isfinite(comparator.functional_orientation_deg)
    orientation_count = int(orientation_valid.sum())
    if orientation_count:
        delta = (
            comparator.functional_orientation_deg[orientation_valid]
            - reference.functional_orientation_deg[orientation_valid]
        )
        outcomes[ComparisonOutcome.FUNCTIONAL_ORIENTATION_RMS_DEG] = (
            float(np.sqrt(np.mean(np.square(delta)))),
            orientation_count,
            orientation_expected,
        )

    endpoint_expected = 2
    endpoints = np.asarray((0, reference.sample_count - 1), dtype=int)
    endpoint_valid = np.isfinite(reference.external_angle_deg[endpoints]) & np.isfinite(
        comparator.external_angle_deg[endpoints]
    )
    if bool(endpoint_valid.all()):
        reference_change = float(
            reference.external_angle_deg[-1] - reference.external_angle_deg[0]
        )
        comparator_change = float(
            comparator.external_angle_deg[-1] - comparator.external_angle_deg[0]
        )
        outcomes[ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG] = (
            comparator_change - reference_change,
            endpoint_expected,
            endpoint_expected,
        )
    else:
        outcomes[ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG] = (
            None,
            int(endpoint_valid.sum()),
            endpoint_expected,
        )

    angle_valid = np.isfinite(reference.external_angle_deg) & np.isfinite(
        comparator.external_angle_deg
    )
    angle_count = int(angle_valid.sum())
    if angle_count:
        delta = comparator.external_angle_deg[angle_valid] - reference.external_angle_deg[
            angle_valid
        ]
        outcomes[ComparisonOutcome.WHOLE_PHASE_EXTERNAL_ANGLE_RMS_DEG] = (
            float(np.sqrt(np.mean(np.square(delta)))),
            angle_count,
            reference.sample_count,
        )

    non_anchor = np.ones(len(reference.sensor_ids), dtype=np.bool_)
    non_anchor[reference.anchor_index] = False
    spatial_valid = common & non_anchor[None, :]
    spatial_count = int(spatial_valid.sum())
    spatial_expected = int(reference.sample_count * non_anchor.sum())
    if spatial_count:
        delta = (
            comparator.sensing_centre_position_mm[spatial_valid]
            - reference.sensing_centre_position_mm[spatial_valid]
        )
        outcomes[ComparisonOutcome.WHOLE_CHAIN_RMS_MM] = (
            float(np.sqrt(np.mean(np.sum(np.square(delta), axis=1)))),
            spatial_count,
            spatial_expected,
        )
    return outcomes


def _endpoint_change(data: ScientificAttemptData) -> float | None:
    if not np.isfinite(data.external_angle_deg[[0, -1]]).all():
        return None
    return float(data.external_angle_deg[-1] - data.external_angle_deg[0])


def _state_from_rows(states: Iterable[AttemptFigureState], value_count: int) -> FigureDataState:
    state_values = tuple(states)
    if value_count == 0:
        return FigureDataState.UNAVAILABLE
    if any(item is not AttemptFigureState.COMPLETED for item in state_values):
        return FigureDataState.PARTIAL
    return FigureDataState.AVAILABLE


def _table(
    name: str,
    columns: Sequence[str],
    rows: Iterable[Sequence[Scalar]],
    units: Sequence[str | None] | None = None,
) -> FigureTable:
    column_tuple = tuple(columns)
    return FigureTable(
        name,
        column_tuple,
        tuple(units or (None,) * len(column_tuple)),
        tuple(tuple(row) for row in rows),
    )


def _attempt_rows(
    dataset: ComparisonFigureDataset,
    configurations: Sequence[AlgorithmConfiguration],
) -> FigureTable:
    selected = {item.configuration_sha256 for item in configurations}
    rows = []
    for item in dataset.attempts:
        configuration = item.record.attempt.configuration
        if configuration.configuration_sha256 not in selected:
            continue
        rows.append(
            (
                item.record.attempt.trial_id,
                item.record.attempt.role,
                configuration.configuration_id,
                configuration.configuration_sha256,
                _configuration_label(configuration),
                item.state.value,
                item.record.status.value,
                item.reason or None,
                item.record.exception_type or None,
                None if item.record.output is None else item.record.output.output_sha256,
                item.record.output.valid_observation_count if item.record.output else None,
                item.record.output.missing_observation_count if item.record.output else None,
            )
        )
    return _table(
        "attempt_coverage",
        (
            "trial_id",
            "role",
            "configuration_id",
            "configuration_sha256",
            "configuration_label",
            "figure_state",
            "runner_status",
            "message",
            "exception_type",
            "output_sha256",
            "declared_valid_observations",
            "declared_missing_observations",
        ),
        rows,
    )


_C1_OUTCOMES = (
    (
        ComparisonOutcome.FUNCTIONAL_ORIENTATION_RMS_DEG,
        "Pre-spatial functional-orientation RMS difference",
        "deg",
    ),
    (
        ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG,
        "Signed endpoint external-angle difference",
        "deg",
    ),
    (
        ComparisonOutcome.WHOLE_PHASE_EXTERNAL_ANGLE_RMS_DEG,
        "Whole-phase external-angle RMS difference",
        "deg",
    ),
    (
        ComparisonOutcome.WHOLE_CHAIN_RMS_MM,
        "Whole-chain sensing-centre RMS difference",
        "mm",
    ),
)


def build_imu_c1_data(
    dataset: ComparisonFigureDataset,
    *,
    comparator_ids: Sequence[str] | None = None,
    display_mode: FigureDisplayMode | str = FigureDisplayMode.AUTO,
) -> ComparisonFigureData:
    comparators = _selected_comparators(dataset, comparator_ids)
    mode = resolve_display_mode(display_mode, len(comparators))
    rows: list[tuple[Scalar, ...]] = []
    summaries: list[tuple[Scalar, ...]] = []
    all_states: list[AttemptFigureState] = []
    value_count = 0
    for comparator in comparators:
        comparator_metrics: dict[ComparisonOutcome, list[float]] = defaultdict(list)
        comparator_states: dict[ComparisonOutcome, list[AttemptFigureState]] = defaultdict(list)
        for trial_id in dataset.result.manifest.scope.trial_ids:
            pair = _pair(dataset, trial_id, comparator)
            all_states.append(pair.state)
            data = pair.reference.data or pair.comparator.data
            series = None if data is None else data.series_id
            direction = None if data is None else data.direction
            metrics = _pair_metrics(pair)
            for outcome, label, unit in _C1_OUTCOMES:
                value, valid, expected = metrics[outcome]
                if value is not None:
                    comparator_metrics[outcome].append(value)
                    value_count += 1
                comparator_states[outcome].append(pair.state)
                rows.append(
                    (
                        comparator.configuration_id,
                        comparator.configuration_sha256,
                        _configuration_label(comparator),
                        trial_id,
                        series,
                        direction,
                        outcome.value,
                        label,
                        unit,
                        value,
                        pair.state.value,
                        pair.reason or None,
                        valid,
                        expected,
                        None if expected == 0 else valid / expected,
                        comparator.diagnostic_only,
                    )
                )
        for outcome, label, unit in _C1_OUTCOMES:
            values = comparator_metrics[outcome]
            states = comparator_states[outcome]
            percentiles = (
                (None, None, None, None, None)
                if not values
                else tuple(float(item) for item in np.percentile(values, (0, 25, 50, 75, 100)))
            )
            summaries.append(
                (
                    comparator.configuration_id,
                    comparator.configuration_sha256,
                    _configuration_label(comparator),
                    outcome.value,
                    label,
                    unit,
                    len(values),
                    len(dataset.result.manifest.scope.trial_ids),
                    sum(item is AttemptFigureState.FAILED for item in states),
                    sum(item is AttemptFigureState.MISSING for item in states),
                    sum(item is AttemptFigureState.CANCELLED for item in states),
                    sum(item is AttemptFigureState.UNAVAILABLE for item in states),
                    *percentiles,
                    comparator.diagnostic_only,
                )
            )
    state = _state_from_rows(all_states, value_count)
    if state is FigureDataState.AVAILABLE and any(
        row[9] is None or row[12] < row[13] for row in rows
    ):
        state = FigureDataState.PARTIAL
    message = (
        "paired trial-level processing dependence; not accuracy"
        if state is not FigureDataState.UNAVAILABLE
        else "no selected comparator has a schema-complete pair with the locked reference"
    )
    return ComparisonFigureData(
        ComparisonFigureId.IMU_C1,
        "Paired processing-dependence summary",
        state,
        message,
        mode,
        tuple(item.configuration_sha256 for item in comparators),
        ("deg", "mm"),
        (
            _table(
                "paired_effects",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "trial_id",
                    "series_id",
                    "direction",
                    "outcome",
                    "outcome_label",
                    "unit",
                    "value",
                    "state",
                    "reason",
                    "valid_observations",
                    "expected_observations",
                    "coverage_fraction",
                    "diagnostic_only",
                ),
                rows,
                units=(None,) * 8 + (None, None, None, None, None, None, "fraction", None),
            ),
            _table(
                "comparator_summary",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "outcome",
                    "outcome_label",
                    "unit",
                    "completed_trials",
                    "planned_trials",
                    "failed_trials",
                    "missing_trials",
                    "cancelled_trials",
                    "unavailable_trials",
                    "minimum",
                    "q1",
                    "median",
                    "q3",
                    "maximum",
                    "diagnostic_only",
                ),
                summaries,
            ),
            _attempt_rows(dataset, (dataset.result.manifest.reference, *comparators)),
        ),
        (
            "Each displayed point is one paired trial; samples and sensors do not increase N.",
            "S8/C7 is excluded from whole-chain spatial RMS and retained as the constructed anchor.",
            "Gyro-only is a diagnostic negative control and is rendered on a separate scale.",
        ),
        dataset.provenance,
    )


C2_PERCENT_MIN_REFERENCE_ANGLE_DEG = 1.0


def build_imu_c2_data(
    dataset: ComparisonFigureDataset,
    *,
    comparator_ids: Sequence[str] | None = None,
    unit: str = "deg",
) -> ComparisonFigureData:
    if unit not in {"deg", "%"}:
        raise ValueError("C2 unit must be deg or %")
    comparators = _selected_comparators(dataset, comparator_ids)
    if any(item.orientation is not OrientationEstimator.OFFLINE_VQF_6D for item in comparators):
        return _unavailable(
            dataset,
            ComparisonFigureId.IMU_C2,
            "Phase-resolved Causal–OfflineVQF difference",
            "IMU-C2 requires only exact OfflineVQF comparator branches",
            comparators,
        )
    trace_rows: list[tuple[Scalar, ...]] = []
    summary_values: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    summary_percentages: dict[tuple[str, str, float], list[float]] = defaultdict(list)
    small_reference_counts: dict[tuple[str, str, float], int] = defaultdict(int)
    planned: dict[tuple[str, str, float], int] = defaultdict(int)
    states: list[AttemptFigureState] = []
    for comparator in comparators:
        for trial_id in dataset.result.manifest.scope.trial_ids:
            pair = _pair(dataset, trial_id, comparator)
            states.append(pair.state)
            data = pair.reference.data or pair.comparator.data
            if not pair.usable:
                trace_rows.append(
                    (
                        comparator.configuration_id,
                        comparator.configuration_sha256,
                        _configuration_label(comparator),
                        trial_id,
                        None if data is None else data.series_id,
                        None if data is None else data.direction,
                        None,
                        None,
                        pair.state.value,
                        pair.reason or None,
                        None, None, None, "paired_result_missing",
                    )
                )
                if data is not None:
                    for phase in data.phase_percent:
                        planned[
                            (
                                comparator.configuration_sha256,
                                data.direction,
                                float(phase),
                            )
                        ] += 1
                continue
            assert pair.reference.data is not None and pair.comparator.data is not None
            reference, compared = pair.reference.data, pair.comparator.data
            for index, phase in enumerate(reference.phase_percent):
                key = (comparator.configuration_sha256, reference.direction, float(phase))
                planned[key] += 1
                valid = np.isfinite(reference.external_angle_deg[index]) and np.isfinite(
                    compared.external_angle_deg[index]
                )
                value = (
                    float(compared.external_angle_deg[index] - reference.external_angle_deg[index])
                    if valid
                    else None
                )
                if value is not None:
                    summary_values[key].append(value)
                reference_angle = float(reference.external_angle_deg[index]) if valid else None
                compared_angle = float(compared.external_angle_deg[index]) if valid else None
                percentage = None
                percentage_status = "paired_result_missing"
                if reference_angle is not None and value is not None:
                    if abs(reference_angle) < C2_PERCENT_MIN_REFERENCE_ANGLE_DEG:
                        percentage_status = "reference_angle_below_display_threshold"
                        small_reference_counts[key] += 1
                    else:
                        percentage = 100.0 * value / abs(reference_angle)
                        summary_percentages[key].append(percentage)
                        percentage_status = "available"
                trace_rows.append(
                    (
                        comparator.configuration_id,
                        comparator.configuration_sha256,
                        _configuration_label(comparator),
                        trial_id,
                        reference.series_id,
                        reference.direction,
                        float(phase),
                        value,
                        AttemptFigureState.COMPLETED.value if valid else AttemptFigureState.MISSING.value,
                        None if valid else "paired angle unavailable at this phase",
                        reference_angle, compared_angle, percentage, percentage_status,
                    )
                )
    summary_rows: list[tuple[Scalar, ...]] = []
    for comparator in comparators:
        for direction in ("extension_to_flexion", "flexion_to_extension"):
            phases = sorted(
                {
                    key[2]
                    for key in planned
                    if key[0] == comparator.configuration_sha256 and key[1] == direction
                }
            )
            for phase in phases:
                key = (comparator.configuration_sha256, direction, phase)
                values = summary_values[key]
                stats = (
                    (None, None, None, None)
                    if not values
                    else (
                        *(float(item) for item in np.percentile(values, (25, 50, 75))),
                        float(np.percentile(np.abs(values), 95)),
                    )
                )
                percentages = summary_percentages[key]
                percent_stats = (
                    (None, None, None, None) if not percentages else (
                        *(float(item) for item in np.percentile(percentages, (25, 50, 75))),
                        float(np.percentile(np.abs(percentages), 95)),
                    )
                )
                summary_rows.append(
                    (
                        comparator.configuration_id,
                        comparator.configuration_sha256,
                        _configuration_label(comparator),
                        direction,
                        phase,
                        len(values),
                        planned[key],
                        *stats,
                        len(percentages), small_reference_counts[key], *percent_stats,
                    )
                )
    value_count = sum(row[7] is not None for row in trace_rows)
    state = _state_from_rows(states, value_count)
    if unit == "%" and value_count and sum(map(len, summary_percentages.values())) < value_count:
        state = FigureDataState.PARTIAL
    if state is FigureDataState.AVAILABLE and any(
        row[8] != AttemptFigureState.COMPLETED.value for row in trace_rows
    ):
        state = FigureDataState.PARTIAL
    mode = (
        FigureDisplayMode.OVERLAY
        if len(comparators) == 1
        else FigureDisplayMode.SMALL_MULTIPLES
    )
    return ComparisonFigureData(
        ComparisonFigureId.IMU_C2,
        "Phase-resolved Causal–OfflineVQF difference",
        state,
        ("OfflineVQF minus locked Causal VQF 6-D; neither branch is truth"
         if unit == "deg" else
         "100 * (OfflineVQF - causal) / abs(causal angle at the same phase); neither branch is truth"),
        mode,
        tuple(item.configuration_sha256 for item in comparators),
        (unit,),
        (
            _table(
                "trial_phase_differences",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "trial_id",
                    "series_id",
                    "direction",
                    "phase_percent",
                    "offline_minus_causal_deg",
                    "state",
                    "reason",
                    "causal_angle_deg", "offline_angle_deg",
                    "relative_difference_percent", "percentage_status",
                ),
                trace_rows,
                units=(None, None, None, None, None, None, "%", "deg", None, None, "deg", "deg", "%", None),
            ),
            _table(
                "phase_summary",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "direction",
                    "phase_percent",
                    "valid_trials",
                    "planned_trials",
                    "q1_deg",
                    "median_deg",
                    "q3_deg",
                    "p95_absolute_deg",
                    "percentage_valid_trials", "percentage_small_reference_trials",
                    "q1_percent", "median_percent", "q3_percent", "p95_absolute_percent",
                ),
                summary_rows,
                units=(None, None, None, None, "%", None, None, "deg", "deg", "deg", "deg")
                + (None, None, "%", "%", "%", "%"),
            ),
            _attempt_rows(dataset, (dataset.result.manifest.reference, *comparators)),
        ),
        (
            "Multiple OfflineVQF policies use aligned rows, never overlapping uncertainty ribbons.",
            "Coverage is the directly observed valid-trial count at each phase.",
            "Signed percentage uses each trial's absolute causal reference angle at the same phase, "
            "not endpoint movement or a ratio of medians. Quartiles and P95 are across trial-wise ratios.",
            f"Percentage is N/A where abs(causal angle) < {C2_PERCENT_MIN_REFERENCE_ANGLE_DEG:g} deg "
            "(display guard, not a clinical threshold); degree values remain available. "
            "Percentage coverage excludes these samples; gaps are not zeros or interpolated values.",
        ),
        dataset.provenance,
    )


def _lambda_zero_equivalence(
    dataset: ComparisonFigureDataset,
    configurations: Sequence[AlgorithmConfiguration],
) -> dict[str, tuple[str, int, int, str | None]]:
    """Verify the exact numerical identity expected when Huber is inactive."""

    output: dict[str, tuple[str, int, int, str | None]] = {}
    by_key: dict[str, list[AlgorithmConfiguration]] = defaultdict(list)
    for configuration in configurations:
        cell = configuration.grid_cell
        if cell is not None and cell.huber_is_structurally_inactive:
            by_key[cell.structural_equivalence_key].append(configuration)
    for key, members in by_key.items():
        checked = 0
        planned = len(dataset.result.manifest.scope.trial_ids)
        violation: str | None = None
        unavailable = False
        first = members[0]
        for trial_id in dataset.result.manifest.scope.trial_ids:
            baseline = dataset.attempt(trial_id, first)
            group = tuple(dataset.attempt(trial_id, item) for item in members)
            if not baseline.usable or any(not item.usable for item in group):
                unavailable = True
                continue
            assert baseline.data is not None
            checked += 1
            for item in group[1:]:
                assert item.data is not None
                if not _scientific_arrays_equal(baseline.data, item.data):
                    violation = f"{trial_id}: Huber variants differ while lambda=0"
                    break
            if violation is not None:
                break
        status = "violated" if violation else "unavailable" if unavailable else "verified"
        output[key] = (status, checked, planned, violation)
    return output


def _scientific_arrays_equal(
    first: ScientificAttemptData,
    second: ScientificAttemptData,
) -> bool:
    if first.sensor_ids != second.sensor_ids:
        return False
    names = (
        "time_s",
        "phase_percent",
        "external_angle_deg",
        "functional_orientation_deg",
        "sensing_centre_position_mm",
        "valid_mask",
    )
    return all(
        np.array_equal(getattr(first, name), getattr(second, name), equal_nan=True)
        for name in names
    )


# Display guard for relative differences, not an accuracy or clinical threshold.
C3_PERCENT_MIN_REFERENCE_CHANGE_DEG = 1.0


def build_imu_c3_data(
    dataset: ComparisonFigureDataset,
    *,
    outcome: ComparisonOutcome | str = ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG,
) -> ComparisonFigureData:
    configurations = dataset.result.manifest.comparators
    selected_outcome = ComparisonOutcome(outcome)
    allowed = {
        ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG: "deg",
        ComparisonOutcome.WHOLE_CHAIN_RMS_MM: "mm",
    }
    if dataset.result.manifest.family is not ComparisonFamily.FIXED_PARAMETER_GRID:
        return _unavailable(
            dataset,
            ComparisonFigureId.IMU_C3,
            "Parameter interaction map",
            "IMU-C3 requires an exact parameter-grid comparison bundle",
            configurations,
        )
    if selected_outcome not in allowed:
        raise ValueError("IMU-C3 supports one explicitly separated angular or spatial outcome")
    equivalence = _lambda_zero_equivalence(dataset, configurations)
    video_reference = any(item.name == "methods:video_reference"
                          for item in dataset.result.manifest.evidence_snapshots)
    if video_reference and selected_outcome is not ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG:
        return _unavailable(dataset, ComparisonFigureId.IMU_C3, "Video-reference parameter grid",
                            "Video reference defines endpoint angular disagreement, not a spatial metric",
                            configurations)
    video_detail_rows = []
    row_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    row_percentages: dict[tuple[str, str], list[float]] = defaultdict(list)
    small_reference_counts: dict[tuple[str, str], int] = defaultdict(int)
    paired_rows: list[tuple[Scalar, ...]] = []
    row_states: dict[tuple[str, str], list[AttemptFigureState]] = defaultdict(list)
    directions: set[str] = set()
    for configuration in configurations:
        for trial_id in dataset.result.manifest.scope.trial_ids:
            pair = _pair(dataset, trial_id, configuration)
            data = pair.reference.data or pair.comparator.data
            direction = "unknown" if data is None else data.direction
            directions.add(direction)
            key = (configuration.configuration_sha256, direction)
            row_states[key].append(pair.state)
            value = _pair_metrics(pair)[selected_outcome][0]
            if video_reference:
                # Video is the reference here; a failed nominal IMU attempt
                # cannot invalidate an otherwise available comparator/video pair.
                row_states[key][-1] = pair.comparator.state
                comparison = (pair.comparator.data.metadata.get("shared_video_comparison", {})
                              if pair.comparator.data else {})
                endpoint = comparison.get("endpoint", {})
                value = (endpoint.get("absolute_difference_deg")
                         if endpoint.get("available") else None)
                if value is None and pair.comparator.usable:
                    row_states[key][-1] = AttemptFigureState.MISSING
                video_detail_rows.append((
                    configuration.configuration_sha256, trial_id, direction,
                    endpoint.get("signed_difference_deg") if endpoint.get("available") else None,
                    value, bool(endpoint.get("available")),
                    endpoint.get("reason") or comparison.get("reason"),
                    comparison.get("comparison_sha256"),
                ))
            if value is not None:
                row_values[key].append(value)
            reference_change = None
            percentage = None
            percentage_status = "not_applicable_to_spatial_outcome"
            if selected_outcome is ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG:
                if pair.reference.data is not None:
                    reference_change = _endpoint_change(pair.reference.data)
                percentage_status = "paired_result_missing"
                if value is not None and reference_change is not None:
                    if abs(reference_change) < C3_PERCENT_MIN_REFERENCE_CHANGE_DEG:
                        percentage_status = "reference_change_below_display_threshold"
                        small_reference_counts[key] += 1
                    else:
                        percentage = 100.0 * value / abs(reference_change)
                        row_percentages[key].append(percentage)
                        percentage_status = "available"
            if video_reference:
                reference_change = None
                percentage = None
                percentage_status = "not_defined_for_video_closeness_metric"
                row_percentages[key].clear()
            paired_rows.append((
                configuration.configuration_sha256, trial_id, direction, allowed[selected_outcome],
                value, reference_change, percentage, percentage_status,
            ))
    grid_rows: list[tuple[Scalar, ...]] = []
    value_count = 0
    all_states: list[AttemptFigureState] = []
    for direction in sorted(directions, key=_direction_order):
        for configuration in configurations:
            assert configuration.grid_cell is not None
            cell = configuration.grid_cell
            key = (configuration.configuration_sha256, direction)
            values = row_values[key]
            states = row_states[key]
            all_states.extend(states)
            if values:
                value_count += 1
            equivalence_status, checked, planned, violation = (
                equivalence[cell.structural_equivalence_key]
                if cell.huber_is_structurally_inactive
                else ("not_applicable", 0, 0, None)
            )
            grid_rows.append(
                (
                    configuration.configuration_id,
                    configuration.configuration_sha256,
                    configuration.orientation.value,
                    cell.cell_id,
                    direction,
                    cell.tau_acc_s,
                    cell.spatial_lambda,
                    cell.huber_threshold_deg,
                    cell.huber_is_structurally_inactive,
                    cell.structural_equivalence_key,
                    equivalence_status,
                    checked,
                    planned,
                    violation,
                    ("median_absolute_start_to_end_angular_disagreement_deg" if video_reference
                     else selected_outcome.value),
                    allowed[selected_outcome],
                    None if not values else float(np.median(values)),
                    len(values),
                    len(states),
                    sum(item is AttemptFigureState.FAILED for item in states),
                    sum(item is AttemptFigureState.MISSING for item in states),
                    sum(item is AttemptFigureState.CANCELLED for item in states),
                    sum(item is AttemptFigureState.UNAVAILABLE for item in states),
                    (
                        cell.tau_acc_s == dataset.result.manifest.reference.tau_acc_s
                        and cell.spatial_lambda
                        == dataset.result.manifest.reference.reconstruction.spatial_lambda
                        and cell.huber_threshold_deg
                        == dataset.result.manifest.reference.reconstruction.huber_threshold_deg
                    ),
                    float(np.median(row_percentages[key])) if row_percentages[key] else None,
                    len(row_percentages[key]),
                    small_reference_counts[key],
                    C3_PERCENT_MIN_REFERENCE_CHANGE_DEG,
                )
            )
    equivalence_rows = []
    for key in sorted(equivalence):
        status, checked, planned, violation = equivalence[key]
        equivalence_rows.append((key, status, checked, planned, violation))
    state = _state_from_rows(all_states, value_count)
    if state is FigureDataState.AVAILABLE and any(
        row[17] < row[18] for row in grid_rows
    ):
        state = FigureDataState.PARTIAL
    if any(value[0] != "verified" for value in equivalence.values()):
        state = FigureDataState.PARTIAL if value_count else FigureDataState.UNAVAILABLE
    video_summary = []
    if video_reference:
        from cervical_imu_lab.video.shared_comparison import aggregate_endpoint_disagreement

        for configuration in configurations:
            records = [row for row in video_detail_rows if row[0] == configuration.configuration_sha256]
            summary = aggregate_endpoint_disagreement([
                {"available": row[5], "signed_difference_deg": row[3], "absolute_difference_deg": row[4]}
                for row in records])
            video_summary.append((configuration.configuration_sha256, summary["value"],
                                  summary["included_trials"], summary["total_trials"], summary["coverage"]))
    return ComparisonFigureData(
        ComparisonFigureId.IMU_C3,
        "Parameter interaction map",
        state,
        (
            "Median absolute start-to-end angular disagreement from shared video measurements; "
            "closeness, not anatomical accuracy" if video_reference else
            f"median paired {selected_outcome.value} from the locked nominal result; "
            "configuration dependence, not accuracy"
        ),
        FigureDisplayMode.SMALL_MULTIPLES,
        tuple(item.configuration_sha256 for item in configurations),
        (allowed[selected_outcome],),
        (
            _table(
                "interaction_cells",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "orientation_branch",
                    "cell_id",
                    "direction",
                    "tau_acc_s",
                    "spatial_lambda",
                    "huber_threshold_deg",
                    "huber_structurally_inactive",
                    "structural_equivalence_key",
                    "equivalence_status",
                    "equivalence_checked_trials",
                    "equivalence_planned_trials",
                    "equivalence_message",
                    "outcome",
                    "unit",
                    "median_paired_change",
                    "completed_trials",
                    "planned_trials",
                    "failed_trials",
                    "missing_trials",
                    "cancelled_trials",
                    "unavailable_trials",
                    "locked_nominal_cell",
                    "median_relative_change_percent",
                    "percentage_valid_trials",
                    "percentage_small_reference_trials",
                    "percentage_min_reference_change_deg",
                ),
                grid_rows,
                units=(
                    None,
                    None,
                    None,
                    None,
                    None,
                    "s",
                    None,
                    "deg",
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    allowed[selected_outcome],
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ) + ("%", None, None, "deg"),
            ),
            _table(
                "paired_trial_changes",
                ("configuration_sha256", "trial_id", "direction", "unit", "paired_change",
                 "reference_endpoint_change_deg", "relative_change_percent", "percentage_status"),
                paired_rows,
                units=(None, None, None, None, allowed[selected_outcome], "deg", "%", None),
            ),
            _table(
                "lambda_zero_equivalence",
                (
                    "structural_equivalence_key",
                    "status",
                    "checked_trials",
                    "planned_trials",
                    "message",
                ),
                equivalence_rows,
            ),
            _attempt_rows(dataset, (dataset.result.manifest.reference, *configurations)),
        ) + ((_table("video_reference_trial_disagreement", (
            "configuration_sha256", "trial_id", "direction", "signed_difference_deg",
            "absolute_difference_deg", "available", "unavailable_reason", "comparison_sha256",
        ), video_detail_rows), _table("video_reference_primary_closeness", (
            "configuration_sha256", "median_absolute_start_to_end_angular_disagreement_deg",
            "included_trials", "total_trials", "coverage",
        ), video_summary)) if video_reference else ()),
        (
            "All 27 requested cells and every failed/unavailable attempt remain represented.",
            (
                "Huber is structurally inactive at lambda=0; those cells are linked and not "
                "independent evidence."
            ),
            "Angular and spatial outcomes require separate data objects and renderings.",
            (
                "Video-reference cells show median absolute endpoint-link disagreement across trials; "
                "signed trial differences and availability are retained in the detailed metrics. "
                "Coverage always uses the complete declared cohort; no automatic best configuration."
                if video_reference else
                "Angular percentage = 100 * paired degree difference / abs(reference start-to-end "
                "angle change), calculated per trial before taking the median; not accuracy. "
                "Percentages are unavailable when abs(reference change) < "
                f"{C3_PERCENT_MIN_REFERENCE_CHANGE_DEG:g} deg "
                "(display guard, not a clinical threshold). Degree and percentage coverage remain separate. "
                "No percentage is defined for the spatial RMS outcome."
            ),
        ),
        dataset.provenance,
    )


def build_imu_c4_data(dataset: ComparisonFigureDataset) -> ComparisonFigureData:
    configurations = dataset.result.manifest.comparators
    if dataset.result.manifest.family is not ComparisonFamily.FIXED_PARAMETER_GRID:
        return _unavailable(
            dataset,
            ComparisonFigureId.IMU_C4,
            "Trial-level configuration envelope",
            "IMU-C4 requires an exact parameter-grid comparison bundle",
            configurations,
        )
    rows: list[tuple[Scalar, ...]] = []
    states: list[AttemptFigureState] = []
    value_count = 0
    for trial_id in dataset.result.manifest.scope.trial_ids:
        reference = dataset.attempt(trial_id, dataset.result.manifest.reference)
        data = reference.data
        nominal = None if data is None else _endpoint_change(data)
        values: list[float] = []
        counts: dict[AttemptFigureState, int] = defaultdict(int)
        for configuration in configurations:
            item = dataset.attempt(trial_id, configuration)
            states.append(item.state)
            counts[item.state] += 1
            value = None if item.data is None else _endpoint_change(item.data)
            if value is not None:
                values.append(value)
        if nominal is not None and values:
            value_count += 1
        rows.append(
            (
                trial_id,
                None if data is None else data.series_id,
                None if data is None else data.direction,
                nominal,
                None if not values else min(values),
                None if not values else float(np.percentile(values, 25)),
                None if not values else float(np.median(values)),
                None if not values else float(np.percentile(values, 75)),
                None if not values else max(values),
                len(values),
                len(configurations),
                counts[AttemptFigureState.FAILED],
                counts[AttemptFigureState.MISSING],
                counts[AttemptFigureState.CANCELLED],
                counts[AttemptFigureState.UNAVAILABLE],
                "configuration_envelope_not_confidence_interval",
            )
        )
    state = _state_from_rows(states, value_count)
    if state is FigureDataState.AVAILABLE and any(
        row[3] is None or row[9] < row[10] for row in rows
    ):
        state = FigureDataState.PARTIAL
    return ComparisonFigureData(
        ComparisonFigureId.IMU_C4,
        "Trial-level configuration envelope",
        state,
        "range across the 27 prespecified specifications; not a confidence interval",
        FigureDisplayMode.SMALL_MULTIPLES,
        tuple(item.configuration_sha256 for item in configurations),
        ("deg",),
        (
            _table(
                "trial_envelopes",
                (
                    "trial_id",
                    "series_id",
                    "direction",
                    "nominal_endpoint_change_deg",
                    "minimum_deg",
                    "q1_deg",
                    "median_deg",
                    "q3_deg",
                    "maximum_deg",
                    "completed_cells",
                    "planned_cells",
                    "failed_cells",
                    "missing_cells",
                    "cancelled_cells",
                    "unavailable_cells",
                    "interval_semantics",
                ),
                rows,
                units=(None, None, None, "deg", "deg", "deg", "deg", "deg", "deg")
                + (None,) * 7,
            ),
            _attempt_rows(dataset, (dataset.result.manifest.reference, *configurations)),
        ),
        (
            "The 27 configurations are analysis specifications, not independent observations.",
            "Each row is one recorded trial and retains its E-series and direction stratum.",
        ),
        dataset.provenance,
    )


def build_imu_c5_data(
    dataset: ComparisonFigureDataset,
    *,
    comparator_ids: Sequence[str] | None = None,
    display_mode: FigureDisplayMode | str = FigureDisplayMode.AUTO,
) -> ComparisonFigureData:
    comparators = _selected_comparators(dataset, comparator_ids)
    requested_mode = resolve_display_mode(display_mode, len(comparators))
    mode = (
        FigureDisplayMode.OVERLAY
        if len(comparators) == 1 and requested_mode is FigureDisplayMode.OVERLAY
        else FigureDisplayMode.SMALL_MULTIPLES
    )
    trial_rows: list[tuple[Scalar, ...]] = []
    groups: dict[tuple[str, str, float, str], list[tuple[float | None, float | None]]] = (
        defaultdict(list)
    )
    planned: dict[tuple[str, str, float, str], int] = defaultdict(int)
    states: list[AttemptFigureState] = []
    for comparator in comparators:
        for trial_id in dataset.result.manifest.scope.trial_ids:
            pair = _pair(dataset, trial_id, comparator)
            states.append(pair.state)
            data = pair.reference.data or pair.comparator.data
            if not pair.usable:
                trial_rows.append(
                    (
                        comparator.configuration_id,
                        comparator.configuration_sha256,
                        _configuration_label(comparator),
                        trial_id,
                        None if data is None else data.series_id,
                        None if data is None else data.direction,
                        None,
                        None,
                        None,
                        None,
                        None,
                        pair.state.value,
                        pair.reason or None,
                    )
                )
                if data is not None:
                    for phase in data.phase_percent:
                        for sensor_id in data.sensor_ids:
                            key = (
                                comparator.configuration_sha256,
                                data.direction,
                                float(phase),
                                sensor_id,
                            )
                            planned[key] += 1
                            groups[key].append((None, None))
                continue
            assert pair.reference.data is not None and pair.comparator.data is not None
            reference, compared = pair.reference.data, pair.comparator.data
            common = reference.valid_mask & compared.valid_mask
            for sample, phase in enumerate(reference.phase_percent):
                for sensor, sensor_id in enumerate(reference.sensor_ids):
                    key = (
                        comparator.configuration_sha256,
                        reference.direction,
                        float(phase),
                        sensor_id,
                    )
                    planned[key] += 1
                    valid = bool(common[sample, sensor])
                    orientation = (
                        float(
                            compared.functional_orientation_deg[sample, sensor]
                            - reference.functional_orientation_deg[sample, sensor]
                        )
                        if valid
                        else None
                    )
                    anchor = sensor_id == reference.anchor_sensor_id
                    position = (
                        None
                        if anchor or not valid
                        else float(
                            np.linalg.norm(
                                compared.sensing_centre_position_mm[sample, sensor]
                                - reference.sensing_centre_position_mm[sample, sensor]
                            )
                        )
                    )
                    groups[key].append((orientation, position))
                    trial_rows.append(
                        (
                            comparator.configuration_id,
                            comparator.configuration_sha256,
                            _configuration_label(comparator),
                            trial_id,
                            reference.series_id,
                            reference.direction,
                            float(phase),
                            sensor_id,
                            orientation,
                            position,
                            anchor,
                            AttemptFigureState.COMPLETED.value if valid else AttemptFigureState.MISSING.value,
                            None if valid else "paired sensor/phase cell unavailable",
                        )
                    )
    cell_rows: list[tuple[Scalar, ...]] = []
    value_count = 0
    for comparator in comparators:
        keys = sorted(
            (
                key
                for key in planned
                if key[0] == comparator.configuration_sha256
            ),
            key=lambda key: (_direction_order(key[1]), key[2], key[3]),
        )
        for key in keys:
            _digest, direction, phase, sensor_id = key
            values = groups[key]
            orientation_values = [item[0] for item in values if item[0] is not None]
            position_values = [item[1] for item in values if item[1] is not None]
            if orientation_values or position_values:
                value_count += 1
            cell_rows.append(
                (
                    comparator.configuration_id,
                    comparator.configuration_sha256,
                    _configuration_label(comparator),
                    direction,
                    phase,
                    sensor_id,
                    sensor_id == ANCHOR_SENSOR_ID,
                    None if not orientation_values else float(np.median(orientation_values)),
                    len(orientation_values),
                    planned[key],
                    None if not position_values else float(np.median(position_values)),
                    len(position_values),
                    0 if sensor_id == ANCHOR_SENSOR_ID else planned[key],
                )
            )
    state = _state_from_rows(states, value_count)
    if state is FigureDataState.AVAILABLE and any(
        row[11] != AttemptFigureState.COMPLETED.value for row in trial_rows
    ):
        state = FigureDataState.PARTIAL
    return ComparisonFigureData(
        ComparisonFigureId.IMU_C5,
        "Sensor-by-phase algorithm-dependence heatmap",
        state,
        "paired branch dependence by sensor and normalized phase; not accuracy",
        mode,
        tuple(item.configuration_sha256 for item in comparators),
        ("deg", "mm"),
        (
            _table(
                "trial_sensor_phase",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "trial_id",
                    "series_id",
                    "direction",
                    "phase_percent",
                    "sensor_id",
                    "functional_orientation_difference_deg",
                    "sensing_centre_vector_difference_mm",
                    "constructed_anchor",
                    "state",
                    "reason",
                ),
                trial_rows,
                units=(None,) * 6 + ("%", None, "deg", "mm") + (None,) * 3,
            ),
            _table(
                "sensor_phase_summary",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "direction",
                    "phase_percent",
                    "sensor_id",
                    "constructed_anchor",
                    "median_functional_orientation_difference_deg",
                    "orientation_valid_trials",
                    "orientation_planned_trials",
                    "median_sensing_centre_vector_difference_mm",
                    "spatial_valid_trials",
                    "spatial_planned_trials",
                ),
                cell_rows,
                units=(None, None, None, None, "%", None, None, "deg", None, None, "mm", None, None),
            ),
            _attempt_rows(dataset, (dataset.result.manifest.reference, *comparators)),
        ),
        (
            "S8/C7 is visibly marked and excluded from every spatial summary denominator.",
            "The orientation quantity is functional orientation; absolute six-axis heading is not observed.",
            "Coverage and missing cells remain explicit for each unit-separated heatmap.",
        ),
        dataset.provenance,
    )


def build_imu_c6_data(
    dataset: ComparisonFigureDataset,
    *,
    comparator_ids: Sequence[str] | None = None,
) -> ComparisonFigureData:
    comparators = _selected_comparators(dataset, comparator_ids)
    if any(item.orientation is not OrientationEstimator.GYRO_ONLY for item in comparators):
        return _unavailable(
            dataset,
            ComparisonFigureId.IMU_C6,
            "Gyro-only negative-control drift",
            "IMU-C6 requires only explicitly diagnostic gyro-only comparator branches",
            comparators,
        )
    trace_rows: list[tuple[Scalar, ...]] = []
    endpoint_rows: list[tuple[Scalar, ...]] = []
    states: list[AttemptFigureState] = []
    value_count = 0
    for comparator in comparators:
        if not comparator.diagnostic_only:
            return _unavailable(
                dataset,
                ComparisonFigureId.IMU_C6,
                "Gyro-only negative-control drift",
                "gyro-only configuration is not marked diagnostic-only",
                comparators,
            )
        for trial_id in dataset.result.manifest.scope.trial_ids:
            pair = _pair(dataset, trial_id, comparator, require_time_alignment=True)
            states.append(pair.state)
            data = pair.reference.data or pair.comparator.data
            endpoint = _pair_metrics(pair)[
                ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG
            ][0]
            if endpoint is not None:
                value_count += 1
            endpoint_rows.append(
                (
                    comparator.configuration_id,
                    comparator.configuration_sha256,
                    _configuration_label(comparator),
                    trial_id,
                    None if data is None else data.series_id,
                    None if data is None else data.direction,
                    endpoint,
                    pair.state.value,
                    pair.reason or None,
                )
            )
            if not pair.usable:
                trace_rows.append(
                    (
                        comparator.configuration_id,
                        comparator.configuration_sha256,
                        _configuration_label(comparator),
                        trial_id,
                        None,
                        None,
                        None,
                        None,
                        pair.state.value,
                        pair.reason or None,
                    )
                )
                continue
            assert pair.reference.data is not None and pair.comparator.data is not None
            reference, compared = pair.reference.data, pair.comparator.data
            elapsed = reference.time_s - reference.time_s[0]
            for index, time_s in enumerate(elapsed):
                valid = np.isfinite(reference.external_angle_deg[index]) and np.isfinite(
                    compared.external_angle_deg[index]
                )
                trace_rows.append(
                    (
                        comparator.configuration_id,
                        comparator.configuration_sha256,
                        _configuration_label(comparator),
                        trial_id,
                        reference.series_id,
                        reference.direction,
                        float(time_s),
                        (
                            float(
                                compared.external_angle_deg[index]
                                - reference.external_angle_deg[index]
                            )
                            if valid
                            else None
                        ),
                        AttemptFigureState.COMPLETED.value if valid else AttemptFigureState.MISSING.value,
                        None if valid else "paired angle unavailable at this elapsed time",
                    )
                )
    state = _state_from_rows(states, value_count)
    if state is FigureDataState.AVAILABLE and (
        any(row[8] != AttemptFigureState.COMPLETED.value for row in trace_rows)
        or any(row[7] != AttemptFigureState.COMPLETED.value for row in endpoint_rows)
    ):
        state = FigureDataState.PARTIAL
    return ComparisonFigureData(
        ComparisonFigureId.IMU_C6,
        "Gyro-only negative-control drift",
        state,
        "gyro-only minus locked primary versus elapsed time; expected drift is the control signal",
        (
            FigureDisplayMode.OVERLAY
            if len(comparators) == 1
            else FigureDisplayMode.SMALL_MULTIPLES
        ),
        tuple(item.configuration_sha256 for item in comparators),
        ("deg",),
        (
            _table(
                "elapsed_drift",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "trial_id",
                    "series_id",
                    "direction",
                    "elapsed_time_s",
                    "gyro_minus_primary_deg",
                    "state",
                    "reason",
                ),
                trace_rows,
                units=(None, None, None, None, None, None, "s", "deg", None, None),
            ),
            _table(
                "endpoint_divergence",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "trial_id",
                    "series_id",
                    "direction",
                    "endpoint_divergence_deg",
                    "state",
                    "reason",
                ),
                endpoint_rows,
                units=(None, None, None, None, None, None, "deg", None, None),
            ),
            _attempt_rows(dataset, (dataset.result.manifest.reference, *comparators)),
        ),
        (
            "Gyro-only is never ranked as a preferred estimator.",
            "Elapsed time is not replaced by normalized phase.",
        ),
        dataset.provenance,
    )


def build_imu_c7_data(
    dataset: ComparisonFigureDataset,
    *,
    comparator_ids: Sequence[str] | None = None,
) -> ComparisonFigureData:
    comparators = _selected_comparators(dataset, comparator_ids)
    branches = (dataset.result.manifest.reference, *comparators)
    if any(item.orientation is not OrientationEstimator.OFFLINE_VQF_6D for item in branches):
        return _unavailable(
            dataset,
            ComparisonFigureId.IMU_C7,
            "OfflineVQF bias-policy and rest diagnostics",
            "IMU-C7 requires an OfflineVQF reference and OfflineVQF bias-policy branches",
            comparators,
        )
    diagnostics: list[tuple[Scalar, ...]] = []
    states: list[AttemptFigureState] = []
    diagnostic_value_count = 0
    for configuration in branches:
        for trial_id in dataset.result.manifest.scope.trial_ids:
            item = dataset.attempt(trial_id, configuration)
            states.append(item.state)
            if not item.usable or item.data is None:
                diagnostics.append(
                    (
                        configuration.configuration_id,
                        configuration.configuration_sha256,
                        _configuration_label(configuration),
                        configuration.bias_policy.value,
                        trial_id,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        item.state.value,
                        item.reason or None,
                    )
                )
                continue
            data = item.data
            for sensor_index, sensor_id in enumerate(data.sensor_ids):
                valid = data.valid_mask[:, sensor_index]
                bias_value = None
                sigma_value = None
                rest_value = None
                reasons: list[str] = []
                if data.gyro_bias_rad_s is None:
                    reasons.append("gyro_bias_rad_s unavailable")
                elif np.any(valid):
                    bias_rows = data.gyro_bias_rad_s[valid, sensor_index]
                    bias_rows = bias_rows[np.isfinite(bias_rows).all(axis=1)]
                    if bias_rows.size:
                        magnitudes = np.linalg.norm(bias_rows, axis=1)
                        bias_value = float(np.degrees(np.median(magnitudes)))
                        diagnostic_value_count += 1
                    else:
                        reasons.append("gyro_bias_rad_s has no finite valid observations")
                if data.gyro_bias_sigma_rad_s is None:
                    reasons.append("gyro_bias_sigma_rad_s unavailable")
                elif np.any(valid):
                    sigma_values = data.gyro_bias_sigma_rad_s[valid, sensor_index]
                    sigma_values = sigma_values[np.isfinite(sigma_values)]
                    if sigma_values.size:
                        sigma_value = float(np.degrees(np.median(sigma_values)))
                    else:
                        reasons.append(
                            "gyro_bias_sigma_rad_s has no finite valid observations"
                        )
                if data.rest_detected is None:
                    reasons.append("rest_detected unavailable")
                elif np.any(valid):
                    rest_value = float(100.0 * np.mean(data.rest_detected[valid, sensor_index]))
                diagnostics.append(
                    (
                        configuration.configuration_id,
                        configuration.configuration_sha256,
                        _configuration_label(configuration),
                        configuration.bias_policy.value,
                        trial_id,
                        data.series_id,
                        data.direction,
                        sensor_id,
                        bias_value,
                        sigma_value,
                        rest_value,
                        (
                            AttemptFigureState.COMPLETED.value
                            if not reasons
                            else AttemptFigureState.UNAVAILABLE.value
                        ),
                        "; ".join(reasons) or None,
                    )
                )
    paired_rows: list[tuple[Scalar, ...]] = []
    for comparator in comparators:
        for trial_id in dataset.result.manifest.scope.trial_ids:
            pair = _pair(dataset, trial_id, comparator)
            data = pair.reference.data or pair.comparator.data
            value = _pair_metrics(pair)[
                ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG
            ][0]
            paired_rows.append(
                (
                    comparator.configuration_id,
                    comparator.configuration_sha256,
                    _configuration_label(comparator),
                    trial_id,
                    None if data is None else data.series_id,
                    None if data is None else data.direction,
                    value,
                    pair.state.value,
                    pair.reason or None,
                )
            )
    state = _state_from_rows(states, diagnostic_value_count)
    if any(row[-2] == AttemptFigureState.UNAVAILABLE.value for row in diagnostics):
        state = FigureDataState.PARTIAL if diagnostic_value_count else FigureDataState.UNAVAILABLE
    if state is FigureDataState.AVAILABLE and any(
        row[7] != AttemptFigureState.COMPLETED.value for row in paired_rows
    ):
        state = FigureDataState.PARTIAL
    return ComparisonFigureData(
        ComparisonFigureId.IMU_C7,
        "OfflineVQF bias-policy and rest diagnostics",
        state,
        (
            "directly reported OfflineVQF bias/rest diagnostics and paired output change; "
            "lower repeatability is not superiority"
        ),
        FigureDisplayMode.SMALL_MULTIPLES,
        tuple(item.configuration_sha256 for item in comparators),
        ("deg/s", "%", "deg"),
        (
            _table(
                "bias_rest_diagnostics",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "bias_policy",
                    "trial_id",
                    "series_id",
                    "direction",
                    "sensor_id",
                    "median_bias_magnitude_deg_s",
                    "median_bias_uncertainty_deg_s",
                    "rest_coverage_percent",
                    "state",
                    "reason",
                ),
                diagnostics,
                units=(None,) * 8 + ("deg/s", "deg/s", "%", None, None),
            ),
            _table(
                "paired_output_change",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "trial_id",
                    "series_id",
                    "direction",
                    "endpoint_external_angle_difference_deg",
                    "state",
                    "reason",
                ),
                paired_rows,
                units=(None, None, None, None, None, None, "deg", None, None),
            ),
            _attempt_rows(dataset, branches),
        ),
        (
            "Bias magnitude and uncertainty are converted from rad/s to deg/s only for display.",
            "Missing diagnostics remain unavailable rather than being inferred from another policy.",
        ),
        dataset.provenance,
    )


def build_imu_c8_data(
    dataset: ComparisonFigureDataset,
    *,
    comparator_ids: Sequence[str] | None = None,
) -> ComparisonFigureData:
    comparators = _selected_comparators(dataset, comparator_ids)
    configurations = (dataset.result.manifest.reference, *comparators)
    attempts = _attempt_rows(dataset, configurations)
    completion_rows: list[tuple[Scalar, ...]] = []
    for configuration in configurations:
        selected = tuple(
            item
            for item in dataset.attempts
            if item.record.attempt.configuration.configuration_sha256
            == configuration.configuration_sha256
        )
        completion_rows.append(
            (
                configuration.configuration_id,
                configuration.configuration_sha256,
                _configuration_label(configuration),
                "reference" if configuration == dataset.result.manifest.reference else "comparator",
                sum(item.state is AttemptFigureState.COMPLETED for item in selected),
                len(selected),
                sum(item.state is AttemptFigureState.MISSING for item in selected),
                sum(item.state is AttemptFigureState.FAILED for item in selected),
                sum(item.state is AttemptFigureState.CANCELLED for item in selected),
                sum(item.state is AttemptFigureState.UNAVAILABLE for item in selected),
            )
        )
    completed = sum(row[4] for row in completion_rows)
    state = FigureDataState.AVAILABLE if completed else FigureDataState.PARTIAL
    return ComparisonFigureData(
        ComparisonFigureId.IMU_C8,
        "Completion and failure matrix",
        state,
        "every planned trial × branch/configuration attempt is retained",
        FigureDisplayMode.SMALL_MULTIPLES,
        tuple(item.configuration_sha256 for item in comparators),
        (),
        (
            attempts,
            _table(
                "completion_denominators",
                (
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "role",
                    "completed_attempts",
                    "planned_attempts",
                    "missing_attempts",
                    "failed_attempts",
                    "cancelled_attempts",
                    "unavailable_attempts",
                ),
                completion_rows,
            ),
        ),
        (
            "Completed outputs that fail the scientific-array schema are visibly unavailable.",
            "No denominator is reconstructed from successful branches only.",
        ),
        dataset.provenance,
    )


def build_imu_c9_data(
    dataset: ComparisonFigureDataset,
    *,
    comparator_ids: Sequence[str] | None = None,
) -> ComparisonFigureData:
    comparators = _selected_comparators(dataset, comparator_ids)
    configurations = (dataset.result.manifest.reference, *comparators)
    outcome_rows: list[tuple[Scalar, ...]] = []
    summary_rows: list[tuple[Scalar, ...]] = []
    choice_rows: list[tuple[Scalar, ...]] = []
    all_states: list[AttemptFigureState] = []
    value_count = 0
    reference = dataset.result.manifest.reference
    for order, configuration in enumerate(configurations):
        values: list[float] = []
        states: list[AttemptFigureState] = []
        for trial_id in dataset.result.manifest.scope.trial_ids:
            attempt = dataset.attempt(trial_id, configuration)
            all_states.append(attempt.state)
            states.append(attempt.state)
            value = None if attempt.data is None else _endpoint_change(attempt.data)
            if value is not None:
                values.append(value)
                value_count += 1
            outcome_rows.append(
                (
                    order,
                    configuration.configuration_id,
                    configuration.configuration_sha256,
                    _configuration_label(configuration),
                    "reference" if order == 0 else "comparator",
                    trial_id,
                    None if attempt.data is None else attempt.data.series_id,
                    None if attempt.data is None else attempt.data.direction,
                    value,
                    attempt.state.value,
                    attempt.reason or None,
                )
            )
        summary_rows.append(
            (
                order,
                configuration.configuration_id,
                configuration.configuration_sha256,
                _configuration_label(configuration),
                None if not values else float(np.median(values)),
                len(values),
                len(states),
                sum(item is AttemptFigureState.FAILED for item in states),
                sum(item is AttemptFigureState.MISSING for item in states),
                sum(item is AttemptFigureState.CANCELLED for item in states),
                sum(item is AttemptFigureState.UNAVAILABLE for item in states),
            )
        )
        cell = configuration.grid_cell
        choice_rows.append(
            (
                order,
                configuration.configuration_id,
                configuration.configuration_sha256,
                configuration.orientation.value,
                configuration.bias_policy.value,
                configuration.static_calibration.source.value,
                configuration.functional_axis.source.value,
                configuration.reconstruction.mode.value,
                configuration.tau_acc_s,
                configuration.reconstruction.spatial_lambda,
                configuration.reconstruction.huber_threshold_deg,
                None if cell is None else cell.cell_id,
                configuration.diagnostic_only,
                ",".join(changed_components(reference, configuration)) or "locked_reference",
            )
        )
    state = _state_from_rows(all_states, value_count)
    if state is FigureDataState.AVAILABLE and any(
        row[8] is None for row in outcome_rows
    ):
        state = FigureDataState.PARTIAL
    return ComparisonFigureData(
        ComparisonFigureId.IMU_C9,
        "Complete specification/ablation map",
        state,
        "trial-level endpoint outcome across complete specifications; failures retained",
        FigureDisplayMode.SMALL_MULTIPLES,
        tuple(item.configuration_sha256 for item in comparators),
        ("deg",),
        (
            _table(
                "trial_specification_outcomes",
                (
                    "specification_order",
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "role",
                    "trial_id",
                    "series_id",
                    "direction",
                    "endpoint_external_angle_change_deg",
                    "state",
                    "reason",
                ),
                outcome_rows,
                units=(None,) * 8 + ("deg", None, None),
            ),
            _table(
                "specification_summary",
                (
                    "specification_order",
                    "configuration_id",
                    "configuration_sha256",
                    "configuration_label",
                    "median_endpoint_change_deg",
                    "completed_trials",
                    "planned_trials",
                    "failed_trials",
                    "missing_trials",
                    "cancelled_trials",
                    "unavailable_trials",
                ),
                summary_rows,
                units=(None, None, None, None, "deg") + (None,) * 6,
            ),
            _table(
                "configuration_choices",
                (
                    "specification_order",
                    "configuration_id",
                    "configuration_sha256",
                    "orientation",
                    "bias_policy",
                    "static_calibration",
                    "functional_axis",
                    "reconstruction",
                    "tau_acc_s",
                    "spatial_lambda",
                    "huber_threshold_deg",
                    "grid_cell_id",
                    "diagnostic_only",
                    "changed_components",
                ),
                choice_rows,
                units=(None,) * 8 + ("s", None, "deg") + (None,) * 3,
            ),
            _attempt_rows(dataset, configurations),
        ),
        (
            "Every valid specification and every failure remains in machine-readable data.",
            "Specifications and parameter cells are analytical choices, not independent samples.",
        ),
        dataset.provenance,
    )


def build_comparison_figure_data(
    dataset: ComparisonFigureDataset,
    figure_id: ComparisonFigureId | str,
    *,
    comparator_ids: Sequence[str] | None = None,
    outcome: ComparisonOutcome | str | None = None,
    display_mode: FigureDisplayMode | str = FigureDisplayMode.AUTO,
    c2_unit: str = "deg",
) -> ComparisonFigureData:
    """Freeze the draft warning into Methods figure data and its identity."""
    import json
    from dataclasses import replace

    from cervical_imu_lab.video.draft_predictions import LABEL

    data = _build_comparison_figure_data(dataset, figure_id, comparator_ids=comparator_ids,
                                       outcome=outcome, display_mode=display_mode, c2_unit=c2_unit)

    def snapshot_has_draft(snapshot):
        # Never traverse trajectory scalars just to find a setting.
        keys = ('"video_draft_predictions"', '"draft_calculations"')
        if not any(key in snapshot.canonical_json for key in keys):
            return False
        value = json.loads(snapshot.canonical_json)
        if value.get("video_draft_predictions"):
            return True
        candidates = list(value.get("datasets", {}).values())
        candidates += [row.get("dataset", {}) for row in value.get("trials", {}).values()]
        candidates += [geometry.get("metadata", {})
                       for geometry in value.get("processing_geometry_by_trial", {}).values()]
        return any(bool(item.get("draft_calculations", {}).get("enabled")) for item in candidates)

    if any(snapshot_has_draft(item) for item in dataset.result.manifest.evidence_snapshots):
        data = replace(data, notes=(*data.notes, LABEL))
    return data


def _build_comparison_figure_data(
    dataset: ComparisonFigureDataset,
    figure_id: ComparisonFigureId | str,
    *,
    comparator_ids: Sequence[str] | None = None,
    outcome: ComparisonOutcome | str | None = None,
    display_mode: FigureDisplayMode | str = FigureDisplayMode.AUTO,
    c2_unit: str = "deg",
) -> ComparisonFigureData:
    """Build one immutable data object through the stable IMU-C1–C9 registry."""

    selected = ComparisonFigureId(figure_id)
    if selected is ComparisonFigureId.IMU_C1:
        return build_imu_c1_data(
            dataset, comparator_ids=comparator_ids, display_mode=display_mode
        )
    if selected is ComparisonFigureId.IMU_C2:
        return build_imu_c2_data(dataset, comparator_ids=comparator_ids, unit=c2_unit)
    if selected is ComparisonFigureId.IMU_C3:
        return build_imu_c3_data(
            dataset,
            outcome=(
                outcome
                if outcome is not None
                else ComparisonOutcome.ENDPOINT_EXTERNAL_ANGLE_DIFFERENCE_DEG
            ),
        )
    if selected is ComparisonFigureId.IMU_C4:
        return build_imu_c4_data(dataset)
    if selected is ComparisonFigureId.IMU_C5:
        return build_imu_c5_data(
            dataset, comparator_ids=comparator_ids, display_mode=display_mode
        )
    if selected is ComparisonFigureId.IMU_C6:
        return build_imu_c6_data(dataset, comparator_ids=comparator_ids)
    if selected is ComparisonFigureId.IMU_C7:
        return build_imu_c7_data(dataset, comparator_ids=comparator_ids)
    if selected is ComparisonFigureId.IMU_C8:
        return build_imu_c8_data(dataset, comparator_ids=comparator_ids)
    return build_imu_c9_data(dataset, comparator_ids=comparator_ids)


def build_comparison_figure_run_set(
    datasets: Sequence[ComparisonFigureDataset] | ComparisonFigureRunSet,
    figure_id: ComparisonFigureId | str,
    *,
    on_incompatible: IncompatibleRunPolicy | str = IncompatibleRunPolicy.REJECT,
    comparator_ids: Sequence[str] | None = None,
    outcome: ComparisonOutcome | str | None = None,
    display_mode: FigureDisplayMode | str = FigureDisplayMode.AUTO,
    c2_unit: str = "deg",
) -> tuple[ComparisonFigureData, ...]:
    """Build one figure per scientifically compatible selected-run partition."""

    run_set = (
        datasets
        if isinstance(datasets, ComparisonFigureRunSet)
        else prepare_comparison_figure_run_set(
            datasets,
            on_incompatible=on_incompatible,
        )
    )
    return tuple(
        build_comparison_figure_data(
            partition,
            figure_id,
            comparator_ids=comparator_ids,
            outcome=outcome,
            display_mode=display_mode,
            c2_unit=c2_unit,
        )
        for partition in run_set.partitions
    )


def _unavailable(
    dataset: ComparisonFigureDataset,
    figure_id: ComparisonFigureId,
    title: str,
    reason: str,
    comparators: Sequence[AlgorithmConfiguration],
) -> ComparisonFigureData:
    configurations = (dataset.result.manifest.reference, *comparators)
    return ComparisonFigureData(
        figure_id,
        title,
        FigureDataState.UNAVAILABLE,
        reason,
        FigureDisplayMode.SMALL_MULTIPLES,
        tuple(item.configuration_sha256 for item in comparators),
        (),
        (_attempt_rows(dataset, configurations),),
        ("No primary-result substitution or inferred values were used.",),
        dataset.provenance,
    )


def _direction_order(value: str) -> tuple[int, str]:
    return (
        {
            "extension_to_flexion": 0,
            "flexion_to_extension": 1,
            "unknown": 2,
        }.get(value, 3),
        value,
    )


__all__ = [
    "ANCHOR_LABEL",
    "ANCHOR_SENSOR_ID",
    "COMPARISON_ATTEMPT_ARRAY_SCHEMA",
    "COMPARISON_FIGURE_DATA_SCHEMA",
    "EXPECTED_SENSOR_IDS",
    "MANDATORY_ARRAY_NAMES",
    "OPTIONAL_DIAGNOSTIC_ARRAY_NAMES",
    "AdaptedAttempt",
    "AttemptFigureState",
    "ComparisonFigureData",
    "ComparisonFigureDataset",
    "ComparisonFigureId",
    "ComparisonFigureProvenance",
    "ComparisonFigureRunSet",
    "ComparisonOutcome",
    "ComparisonOutputSchemaError",
    "FigureDataState",
    "FigureDisplayMode",
    "FigureTable",
    "IncompatibleRunPolicy",
    "RunSetCompatibilityIssue",
    "ScientificAttemptData",
    "adapt_comparison_run_result",
    "build_comparison_figure_data",
    "build_comparison_figure_run_set",
    "build_imu_c1_data",
    "build_imu_c2_data",
    "build_imu_c3_data",
    "build_imu_c4_data",
    "build_imu_c5_data",
    "build_imu_c6_data",
    "build_imu_c7_data",
    "build_imu_c8_data",
    "build_imu_c9_data",
    "load_comparison_figure_dataset",
    "prepare_comparison_figure_run_set",
    "resolve_display_mode",
]
