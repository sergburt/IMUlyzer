"""Real-corpus execution adapter for immutable IMU comparison manifests.

The comparison runner is intentionally generic.  This module is its only
bridge to the Delsys corpus and keeps every comparator on the same decoded,
aligned and assigned SI input.  A branch failure is allowed to escape to the
runner and is never converted into a primary-chain result.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import Event, RLock
from types import MappingProxyType
from typing import Any

import numpy as np

from cervical_imu_lab.calibration import (
    FunctionalAxisConfig,
    StaticCalibrationConfig,
    calibrate_static_window,
    estimate_functional_sagittal_axes,
)
from cervical_imu_lab.coordinate_frames import physiological_positions_xy, reflect_signed_planar
from cervical_imu_lab.domain import (
    AlignedImuData,
    CalibrationResult,
    OrientationEstimate,
    QCReport,
    SagittalCalibration,
    SensorGeometry,
)
from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    ComparisonAttempt,
    ComparisonCancelled,
    ComparisonMissingData,
    ProgressCallback,
)
from cervical_imu_lab.estimation.comparison_specs import (
    CommonPipelineSpec,
    ComparisonManifest,
    EvidenceDigest,
    EvidenceSnapshot,
    FunctionalAxisSource,
    GyroscopeBiasPolicy,
    ReconstructionMode,
    ScopeKind,
    StaticCalibrationSource,
    canonical_sha256,
)
from cervical_imu_lab.estimation.comparison_specs import (
    OrientationEstimator as ComparisonOrientationEstimator,
)
from cervical_imu_lab.estimation.curve import CurveConfig, estimate_external_curves
from cervical_imu_lab.estimation.geometry_providers import GeometryProvider
from cervical_imu_lab.estimation.orientation import (
    GyroBiasPolicy,
    OrientationBranchConfig,
    OrientationEstimator,
    estimate_orientation_branch,
)
from cervical_imu_lab.io import (
    align_inertial_channels,
    assign_sensor_streams_to_geometry,
    load_delsys_csv,
)
from cervical_imu_lab.validation import assess_imu_quality

from .scientific_array_contract import OUTPUT_SCHEMA, output_units, reconstructed_tangent_change_deg

EVIDENCE_SCHEMA = "cervical_imu_lab.imu_comparison_evidence.v1"
COMPARISON_PHASE_PERCENT = np.linspace(0.0, 100.0, 101, dtype=np.float64)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metadata_value(value: Any) -> Any:
    """Convert diagnostics to finite JSON metadata without duplicating arrays."""

    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return {
            "array_shape": list(contiguous.shape),
            "array_dtype": contiguous.dtype.str,
            "array_bytes_sha256": sha256(contiguous.tobytes(order="C")).hexdigest(),
        }
    if isinstance(value, np.generic):
        return _metadata_value(value.item())
    if isinstance(value, Mapping):
        return {str(key): _metadata_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_metadata_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _true_runs(mask: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Return half-open contiguous true runs without joining a missing gap."""

    values = np.asarray(mask, dtype=np.bool_)
    padded = np.concatenate(([False], values, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return tuple((int(start), int(stop)) for start, stop in changes.reshape(-1, 2))


def _phase_resample_numeric(
    values: np.ndarray,
    valid: np.ndarray,
    source_phase: np.ndarray,
    target_phase: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate sensor columns only inside directly valid contiguous runs."""

    source = np.asarray(values, dtype=np.float64)
    source_valid = np.asarray(valid, dtype=np.bool_)
    if source.ndim < 2 or source_valid.shape != source.shape[:2]:
        raise ValueError("phase-resampled arrays require sample x sensor validity")
    output = np.full((len(target_phase), *source.shape[1:]), np.nan, dtype=np.float64)
    output_valid = np.zeros((len(target_phase), source.shape[1]), dtype=np.bool_)
    trailing = int(np.prod(source.shape[2:], dtype=int)) if source.ndim > 2 else 1
    flattened = source.reshape(source.shape[0], source.shape[1], trailing)
    output_flat = output.reshape(len(target_phase), source.shape[1], trailing)
    for sensor in range(source.shape[1]):
        for start, stop in _true_runs(source_valid[:, sensor]):
            phase = source_phase[start:stop]
            if stop - start == 1:
                targets = np.flatnonzero(np.isclose(target_phase, phase[0], atol=1e-12))
            else:
                targets = np.flatnonzero(
                    (target_phase >= phase[0] - 1e-12) & (target_phase <= phase[-1] + 1e-12)
                )
            if targets.size == 0:
                continue
            for component in range(trailing):
                samples = flattened[start:stop, sensor, component]
                if stop - start == 1:
                    output_flat[targets, sensor, component] = samples[0]
                else:
                    output_flat[targets, sensor, component] = np.interp(target_phase[targets], phase, samples)
            output_valid[targets, sensor] = True
    return output, output_valid


def _phase_resample_boolean(
    values: np.ndarray,
    valid: np.ndarray,
    source_phase: np.ndarray,
    target_phase: np.ndarray,
) -> np.ndarray:
    """Nearest-sample boolean resampling constrained to valid contiguous runs."""

    source = np.asarray(values, dtype=np.bool_)
    source_valid = np.asarray(valid, dtype=np.bool_)
    output = np.zeros((len(target_phase), source.shape[1]), dtype=np.bool_)
    for sensor in range(source.shape[1]):
        for start, stop in _true_runs(source_valid[:, sensor]):
            phase = source_phase[start:stop]
            targets = np.flatnonzero((target_phase >= phase[0] - 1e-12) & (target_phase <= phase[-1] + 1e-12))
            if targets.size == 0:
                continue
            indexes = np.searchsorted(phase, target_phase[targets], side="left")
            indexes = np.clip(indexes, 0, len(phase) - 1)
            previous = np.clip(indexes - 1, 0, len(phase) - 1)
            choose_previous = np.abs(target_phase[targets] - phase[previous]) <= np.abs(
                target_phase[targets] - phase[indexes]
            )
            indexes[choose_previous] = previous[choose_previous]
            output[targets, sensor] = source[start + indexes, sensor]
    return output


def _continuous_quaternion_signs(quaternions: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Choose equivalent quaternion signs continuously inside each valid run."""

    output = np.asarray(quaternions, dtype=np.float64).copy()
    for sensor in range(output.shape[1]):
        for start, stop in _true_runs(valid[:, sensor]):
            for sample in range(start + 1, stop):
                if float(np.dot(output[sample - 1, sensor], output[sample, sensor])) < 0.0:
                    output[sample, sensor] *= -1.0
    return output


@dataclass(frozen=True, slots=True)
class ComparisonCommonConfig:
    """Factors that must remain fixed inside one component-isolated manifest."""

    base_sensor_id: str = "S8"
    reverse_sensor_assignment: bool = False
    reference_frame_mode: str = "base_body_relative"
    reference_sample_policy: str = "direction_aware_extension"
    automatic_static_window_s: float = 0.5
    nominal_sagittal_axis: str = "Y"
    complementary_gain: float = 1.8
    complementary_acceleration_tolerance_g: float = 0.18
    compute_uncertainty: bool = False
    uncertainty_stride: int = 1
    phase_normalization: str = "chronological_linear_101_point_grid_gap_preserving"
    missingness_policy: str = "whole_chain_validity_no_gap_interpolation"

    def __post_init__(self) -> None:
        if not self.base_sensor_id.strip():
            raise ValueError("comparison base sensor identifier is required")
        if self.reference_frame_mode not in {
            "base_body_relative",
            "base_translated_gravity_aligned",
        }:
            raise ValueError("unsupported comparison reference frame")
        if self.reference_sample_policy not in {
            "direction_aware_extension",
            "trial_start",
            "trial_end",
            "mapped_time",
        }:
            raise ValueError("unsupported comparison reference-sample policy")
        if self.automatic_static_window_s <= 0.0:
            raise ValueError("automatic static window must be positive")
        if self.nominal_sagittal_axis not in {"X", "Y", "Z"}:
            raise ValueError("nominal sagittal axis must be X, Y, or Z")
        if self.complementary_gain < 0.0 or self.complementary_acceleration_tolerance_g <= 0:
            raise ValueError("invalid complementary-filter common tuning")
        if self.uncertainty_stride <= 0:
            raise ValueError("uncertainty stride must be positive")
        if not self.phase_normalization.strip() or not self.missingness_policy.strip():
            raise ValueError("phase normalization and missingness policy must be explicit")

    @classmethod
    def from_spec(cls, spec: CommonPipelineSpec) -> ComparisonCommonConfig:
        return cls(
            base_sensor_id=spec.base_sensor_id,
            reverse_sensor_assignment=spec.reverse_sensor_assignment,
            reference_frame_mode=spec.reference_frame_mode,
            reference_sample_policy=spec.reference_sample_policy,
            automatic_static_window_s=spec.automatic_static_window_s,
            nominal_sagittal_axis=spec.nominal_sagittal_axis,
            complementary_gain=spec.complementary_gain,
            complementary_acceleration_tolerance_g=(spec.complementary_acceleration_tolerance_g),
            compute_uncertainty=spec.compute_uncertainty,
            uncertainty_stride=spec.uncertainty_stride,
            phase_normalization=spec.phase_normalization,
            missingness_policy=spec.missingness_policy,
        )

    def to_spec(self) -> CommonPipelineSpec:
        return CommonPipelineSpec(
            base_sensor_id=self.base_sensor_id,
            reverse_sensor_assignment=self.reverse_sensor_assignment,
            reference_frame_mode=self.reference_frame_mode,
            reference_sample_policy=self.reference_sample_policy,
            automatic_static_window_s=self.automatic_static_window_s,
            nominal_sagittal_axis=self.nominal_sagittal_axis,
            complementary_gain=self.complementary_gain,
            complementary_acceleration_tolerance_g=(self.complementary_acceleration_tolerance_g),
            compute_uncertainty=self.compute_uncertainty,
            uncertainty_stride=self.uncertainty_stride,
            phase_normalization=self.phase_normalization,
            missingness_policy=self.missingness_policy,
        )

    @property
    def configuration_sha256(self) -> str:
        return self.to_spec().common_pipeline_sha256


@dataclass(frozen=True, slots=True)
class ReviewedStaticInterval:
    trial_id: str
    start_s: float
    end_s: float
    evidence_sha256: str

    def __post_init__(self) -> None:
        if (
            not self.trial_id.strip()
            or not all(math.isfinite(item) for item in (self.start_s, self.end_s))
            or self.start_s < 0.0
            or self.end_s <= self.start_s
        ):
            raise ValueError("invalid reviewed static interval")
        object.__setattr__(
            self, "evidence_sha256", EvidenceDigest("reviewed static evidence", self.evidence_sha256).sha256
        )


@dataclass(frozen=True, slots=True)
class SharedFunctionalAxes:
    sensor_ids: tuple[str, ...]
    axes_sensor_frame: np.ndarray
    contributing_trial_ids: tuple[str, ...]
    evidence_sha256: str
    source_bytes: bytes | None = None
    provenance_json: str = "{}"

    def __post_init__(self) -> None:
        axes = np.asarray(self.axes_sensor_frame, dtype=np.float64).copy()
        sensors = tuple(self.sensor_ids)
        if not sensors or len(sensors) != len(set(sensors)) or any(not item.strip() for item in sensors):
            raise ValueError("shared functional axes require unique explicit sensor identities")
        if axes.shape != (len(self.sensor_ids), 3):
            raise ValueError("shared functional axes must have shape sensor_count x 3")
        norms = np.linalg.norm(axes, axis=1)
        if not np.all(np.isfinite(axes)) or not np.allclose(norms, 1.0, atol=1e-6):
            raise ValueError("shared functional axes must be finite unit vectors")
        contributors = tuple(sorted({str(item) for item in self.contributing_trial_ids}))
        if not contributors:
            raise ValueError("shared functional axes require contributing trial identifiers")
        object.__setattr__(
            self,
            "evidence_sha256",
            EvidenceDigest("shared functional-axis evidence", self.evidence_sha256).sha256,
        )
        if self.source_bytes is not None:
            original = bytes(self.source_bytes)
            if sha256(original).hexdigest() != self.evidence_sha256:
                raise ValueError("shared functional-axis original bytes differ from evidence identity")
            payload = json.loads(original.decode("utf-8"))
            if payload.get("schema") != EVIDENCE_SCHEMA or payload.get("kind") != "shared_axes":
                raise ValueError("shared functional-axis original schema/kind differs")
            if payload.get("coordinate_frame", "sensor_local_xyz") != "sensor_local_xyz":
                raise ValueError("shared functional-axis artifact is not in the sensor-local frame")
            if (
                tuple(payload["sensor_ids"]) != sensors
                or tuple(sorted(set(payload["contributing_trial_ids"]))) != contributors
                or not np.array_equal(np.asarray(payload["axes_sensor_frame"], dtype=float), axes)
            ):
                raise ValueError("shared functional-axis values differ from their original imported bytes")
            object.__setattr__(self, "source_bytes", original)
        provenance = json.loads(self.provenance_json)
        if not isinstance(provenance, dict):
            raise ValueError("shared functional-axis provenance must be an object")
        object.__setattr__(
            self,
            "provenance_json",
            json.dumps(
                provenance,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ),
        )
        axes.setflags(write=False)
        object.__setattr__(self, "sensor_ids", sensors)
        object.__setattr__(self, "axes_sensor_frame", axes)
        object.__setattr__(self, "contributing_trial_ids", contributors)

    @property
    def provenance(self) -> dict[str, Any]:
        return json.loads(self.provenance_json)


class ComparisonEvidenceResolver:
    """Hash-bound evidence values used by reviewed/static and shared-axis modes."""

    def __init__(
        self,
        *,
        reviewed_static: Mapping[str, ReviewedStaticInterval] | None = None,
        shared_axes: Mapping[str, SharedFunctionalAxes] | None = None,
        evidence_snapshots: tuple[EvidenceSnapshot, ...] = (),
    ) -> None:
        self._reviewed_static = MappingProxyType(dict(reviewed_static or {}))
        self._shared_axes = MappingProxyType(dict(shared_axes or {}))
        snapshots = tuple(evidence_snapshots)
        if len({item.name for item in snapshots}) != len(snapshots):
            raise ValueError("resolver evidence snapshot names must be unique")
        self.evidence_snapshots = snapshots

    @property
    def reviewed_static(self) -> Mapping[str, ReviewedStaticInterval]:
        return self._reviewed_static

    @property
    def shared_axes(self) -> Mapping[str, SharedFunctionalAxes]:
        return self._shared_axes

    @classmethod
    def from_json_files(
        cls,
        *,
        reviewed_static_path: str | Path | None = None,
        shared_axes_paths: tuple[str | Path, ...] = (),
    ) -> ComparisonEvidenceResolver:
        reviewed: dict[str, ReviewedStaticInterval] = {}
        axes: dict[str, SharedFunctionalAxes] = {}
        snapshots = []
        if reviewed_static_path is not None:
            path = Path(reviewed_static_path).expanduser().resolve()
            original = path.read_bytes()
            payload = json.loads(original.decode("utf-8"))
            if payload.get("schema") != EVIDENCE_SCHEMA or payload.get("kind") != "reviewed_static":
                raise ValueError("unsupported reviewed-static evidence schema")
            digest = sha256(original).hexdigest()
            for trial_id, row in dict(payload.get("trials", {})).items():
                reviewed[str(trial_id)] = ReviewedStaticInterval(
                    str(trial_id), float(row["start_s"]), float(row["end_s"]), digest
                )
            snapshots.append(
                EvidenceSnapshot(
                    f"external:reviewed_static:{digest}",
                    json.dumps(
                        {
                            "schema": "cervical_imu_lab.external_comparison_evidence.v1",
                            "kind": "reviewed_static",
                            "evidence_sha256": digest,
                            "original_bytes_hex": original.hex(),
                            "source_review_acceptance": "legacy_schema_no_session_acceptance_claim",
                        },
                        allow_nan=False,
                    ),
                )
            )
        for raw_path in shared_axes_paths:
            path = Path(raw_path).expanduser().resolve()
            original = path.read_bytes()
            payload = json.loads(original.decode("utf-8"))
            if payload.get("schema") != EVIDENCE_SCHEMA or payload.get("kind") != "shared_axes":
                raise ValueError("unsupported shared-axis evidence schema")
            digest = sha256(original).hexdigest()
            artifact = SharedFunctionalAxes(
                sensor_ids=tuple(str(item) for item in payload["sensor_ids"]),
                axes_sensor_frame=np.asarray(payload["axes_sensor_frame"], dtype=np.float64),
                contributing_trial_ids=tuple(str(item) for item in payload["contributing_trial_ids"]),
                evidence_sha256=digest,
                source_bytes=original,
                provenance_json=json.dumps(
                    {
                        "schema": payload["schema"],
                        "kind": payload["kind"],
                        "declared_metadata": payload.get("metadata", {}),
                        "coordinate_frame": "sensor_local_xyz",
                        "creation_provenance": payload.get("creation_provenance"),
                        "source_hashes": payload.get("source_hashes"),
                        "configuration_sha256": payload.get("configuration_sha256"),
                    },
                    allow_nan=False,
                ),
            )
            axes[digest] = artifact
        return cls(reviewed_static=reviewed, shared_axes=axes, evidence_snapshots=tuple(snapshots))

    def static_interval(self, trial_id: str, expected_sha256: str | None = None) -> tuple[float, float]:
        interval = self._reviewed_static.get(trial_id)
        if interval is None:
            raise ComparisonMissingData(f"{trial_id}: reviewed static interval is unavailable")
        if expected_sha256 is not None and interval.evidence_sha256 != expected_sha256:
            raise ComparisonMissingData(f"{trial_id}: reviewed static evidence hash differs")
        return interval.start_s, interval.end_s

    def functional_axes(self, digest: str, trial_id: str) -> SharedFunctionalAxes:
        artifact = self._shared_axes.get(digest)
        if artifact is None:
            raise ComparisonMissingData("held-out/session-shared axis evidence is unavailable")
        if trial_id in artifact.contributing_trial_ids:
            raise ComparisonMissingData(f"{trial_id}: target trial contributed to protected functional axes")
        return artifact


@dataclass(frozen=True, slots=True)
class _PreparedTrial:
    aligned: AlignedImuData
    geometry: SensorGeometry
    qc: QCReport
    source_sha256: str


class CorpusComparisonExecutionAdapter:
    """Execute exact comparison attempts against the immutable 22-trial corpus."""

    def __init__(
        self,
        *,
        repo_root: str | Path,
        entries: Mapping[str, Mapping[str, Any]],
        geometry_provider: GeometryProvider,
        evidence: ComparisonEvidenceResolver | None = None,
        common: ComparisonCommonConfig | None = None,
        catalogue_sha256: str | None = None,
    ) -> None:
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.entries = MappingProxyType({str(key): dict(value) for key, value in entries.items()})
        self.geometry_provider = geometry_provider
        self._geometry_context = {}
        self.evidence = evidence or ComparisonEvidenceResolver()
        self._frozen_evidence_snapshots = self.evidence.evidence_snapshots
        parent = next((row for row in self.evidence.evidence_snapshots
                       if row.name == "methods:parent_processing"), None)
        self._parent_snapshot_sha256 = None if parent is None else parent.sha256
        if parent is not None:
            self._geometry_context = json.loads(parent.canonical_json)
            snapshot = self._geometry_context.get("processing_geometry")
            if snapshot is not None:
                from cervical_imu_lab.services.processing_geometry import restore_geometry

                self.geometry_provider = restore_geometry(snapshot)
        self.common = common or ComparisonCommonConfig()
        self.catalogue_sha256 = catalogue_sha256
        self._prepared: dict[str, _PreparedTrial] = {}
        self._orientation_cache: OrderedDict[str, OrientationEstimate] = OrderedDict()
        self._geometry_cache = {}
        self._geometry_metadata_cache = {}
        self._shared_metadata = {}
        self._orientation_metadata = {}
        self._calibration_cache = {}
        self._axis_cache = {}
        self._active_trial = None
        from .video_reference import MethodsVideoContext

        self._video_context = MethodsVideoContext(self.evidence)
        self._lock = RLock()

    @property
    def common_pipeline_sha256(self) -> str:
        return self.common.configuration_sha256

    def _geometry_for_trial(self, trial_id):
        from cervical_imu_lab.services.video_trial_geometry import geometry_for_trial

        if trial_id not in self._geometry_cache:
            self._geometry_cache[trial_id] = geometry_for_trial(
                self._geometry_context, trial_id, self.geometry_provider)
        return self._geometry_cache[trial_id]

    def _parent_metadata(self, trial_id, prepared):
        from .comparison_runner import freeze_shared_metadata

        row = self._parent_trial_evidence(trial_id, prepared) or {}
        if trial_id not in self._shared_metadata:
            self._shared_metadata[trial_id] = freeze_shared_metadata(
                _metadata_value(row.get("calibration_diagnostics", {})))
        return self._shared_metadata[trial_id]

    def _geometry_metadata(self, trial_id):
        from .comparison_runner import freeze_shared_metadata

        if trial_id not in self._geometry_metadata_cache:
            self._geometry_metadata_cache[trial_id] = freeze_shared_metadata(
                self._geometry_for_trial(trial_id).describe())
        return self._geometry_metadata_cache[trial_id]

    def validate_manifest(self, manifest: ComparisonManifest) -> None:
        """Bind scope, geometry, and hidden factors before any cache lookup."""

        if self.evidence.evidence_snapshots != self._frozen_evidence_snapshots:
            raise ValueError("Execution evidence changed; create a new frozen study adapter")
        if manifest.common_pipeline.common_pipeline_sha256 != self.common_pipeline_sha256:
            raise ValueError("locked common pipeline differs from the execution adapter")
        unknown = set(manifest.scope.trial_ids) - set(self.entries)
        if unknown:
            raise ValueError("comparison scope contains unknown corpus trials")
        if manifest.scope.kind is ScopeKind.COMPLETE_CORPUS and set(manifest.scope.trial_ids) != set(
            self.entries
        ):
            raise ValueError("complete-corpus scope differs from the canonical trial catalogue")
        if manifest.scope.kind is ScopeKind.SERIES_DIRECTION:
            canonical_direction = {
                "E-to-F": "extension_to_flexion",
                "F-to-E": "flexion_to_extension",
            }.get(str(manifest.scope.direction), str(manifest.scope.direction))
            for trial_id in manifest.scope.trial_ids:
                entry = self.entries[trial_id]
                if (
                    str(entry["series_id"]).upper() != manifest.scope.series_id
                    or str(entry["movement"]["direction_label"]) != canonical_direction
                ):
                    raise ValueError("series/direction scope differs from the canonical catalogue")
        sources = {item.name: item.sha256 for item in manifest.sources}
        for trial_id in manifest.scope.trial_ids:
            expected = str(self.entries[trial_id]["source_csv"]["sha256"])
            if sources.get(f"trial:{trial_id}") != expected:
                raise ValueError(f"{trial_id}: source CSV evidence differs from the locked manifest")
            path = self.repo_root / self.entries[trial_id]["source_csv"]["path"]
            if not path.is_file() or _file_sha256(path) != expected:
                raise ValueError(f"{trial_id}: source CSV bytes changed or disappeared before execution")
        if sources.get("common_pipeline") != self.common_pipeline_sha256:
            raise ValueError("common-pipeline source receipt differs from the locked manifest")
        if self.catalogue_sha256 is not None and (
            sources.get("manifest:trials.json") != self.catalogue_sha256
        ):
            raise ValueError("corpus catalogue evidence differs from the locked manifest")
        for name, digest in self.geometry_provider.source_hashes().items():
            if sources.get(f"geometry:{name}") != digest:
                raise ValueError("active geometry evidence differs from the locked manifest")
        self._validate_methods_evidence(manifest)

    def _validate_methods_evidence(self, manifest: ComparisonManifest) -> None:
        """Bind versioned evidence before any cached attempt may be reused."""
        from cervical_imu_lab.services.methods_evidence import (
            AXIS_SELECTION_NAME,
            CALIBRATION_SNAPSHOT_NAME,
            MethodsCalibrationSnapshot,
            axes_from_snapshot,
            build_axis_selection,
        )

        declared = {item.name: item for item in manifest.evidence_snapshots}
        retained = {item.name: item for item in self.evidence.evidence_snapshots}
        from .video_reference import validate_video_reference

        parent_snapshot = declared.get("methods:parent_processing")
        if parent_snapshot is not None:
            if retained.get(parent_snapshot.name) != parent_snapshot:
                raise ValueError("frozen parent processing evidence differs from execution evidence")
            payload = self._geometry_context
            if (
                payload.get("schema") != "methods_parent_processing.v1"
                or manifest.parent_run is None
                or payload.get("parent_run") != manifest.parent_run.to_dict()
            ):
                raise ValueError("frozen processing evidence does not match the exact parent RUN/branch")
            if set(payload.get("trials", {})) != set(manifest.scope.trial_ids):
                raise ValueError("frozen processing evidence must cover exactly the Methods trials")
            for trial_id, row in payload["trials"].items():
                alignment = payload.get("trial_video_alignments", {}).get(trial_id)
                if alignment is not None:
                    from cervical_imu_lab.video.trial_alignment import validate_alignment

                    validate_alignment(alignment, trial_id=trial_id,
                                       source_sha256=row["source_sha256"], require_coverage=False)
                if row.get("source_sha256") != self.entries[trial_id]["source_csv"]["sha256"]:
                    raise ValueError(f"{trial_id}: parent processing source differs from execution corpus")
                axes = np.asarray(row["axes_sensor_frame"], dtype=float)
                if (
                    axes.shape != (len(row["sensor_ids"]), 3)
                    or not np.all(np.isfinite(axes))
                    or not np.allclose(np.linalg.norm(axes, axis=1), 1.0, atol=1e-6)
                ):
                    raise ValueError(f"{trial_id}: invalid frozen parent functional axes")
                start, end = row["calibration_window_s"]
                if not math.isfinite(start) or not math.isfinite(end) or start >= end:
                    raise ValueError(f"{trial_id}: invalid frozen calibration interval")
        elif "methods:parent_processing" in retained:
            raise ValueError("undeclared parent processing evidence cannot affect execution")
        validate_video_reference(manifest, retained, context=getattr(self, "_video_context", None),
                                 processing=getattr(self, "_geometry_context", None))
        configurations = (manifest.reference, *manifest.comparators)
        reviewed_hashes = {
            item.static_calibration.evidence_sha256
            for item in configurations
            if item.static_calibration.source is StaticCalibrationSource.INVESTIGATOR_REVIEWED
        }
        for name, snapshot in {**retained, **declared}.items():
            if not name.startswith("external:reviewed_static:"):
                continue
            payload = json.loads(snapshot.canonical_json)
            digest = payload.get("evidence_sha256")
            if digest not in reviewed_hashes:
                continue
            if declared.get(name) != snapshot or retained.get(name) != snapshot:
                raise ValueError("external reviewed-static evidence has no matching declared snapshot")
            if (
                payload.get("schema") != "cervical_imu_lab.external_comparison_evidence.v1"
                or payload.get("kind") != "reviewed_static"
                or payload.get("source_review_acceptance") != "legacy_schema_no_session_acceptance_claim"
                or name != f"external:reviewed_static:{digest}"
            ):
                raise ValueError("external reviewed-static snapshot schema/provenance differs")
            original = bytes.fromhex(payload["original_bytes_hex"])
            if sha256(original).hexdigest() != digest:
                raise ValueError("external reviewed-static bytes differ from original evidence identity")
            imported = json.loads(original.decode("utf-8"))
            if imported.get("schema") != EVIDENCE_SCHEMA or imported.get("kind") != "reviewed_static":
                raise ValueError("external reviewed-static original file schema/kind differs")
            for trial_id in manifest.scope.trial_ids:
                row = imported.get("trials", {}).get(trial_id)
                if row is None:
                    raise ComparisonMissingData(f"{trial_id}: external reviewed interval is unavailable")
                expected = ReviewedStaticInterval(
                    trial_id, float(row["start_s"]), float(row["end_s"]), digest
                )
                if self.evidence.reviewed_static.get(trial_id) != expected:
                    raise ValueError(f"{trial_id}: reviewed interval differs from original imported bytes")
        calibration = declared.get(CALIBRATION_SNAPSHOT_NAME)
        if calibration is None and (
            CALIBRATION_SNAPSHOT_NAME in {item.name for item in manifest.sources}
            or CALIBRATION_SNAPSHOT_NAME in retained
        ):
            raise ValueError("typed session calibration evidence has no matching declared snapshot")
        if calibration is not None:
            if retained.get(calibration.name) != calibration:
                raise ValueError("session calibration snapshot differs from execution evidence")
            snapshot = MethodsCalibrationSnapshot.from_manifest_snapshot(calibration)
            if snapshot.trial_ids != tuple(sorted(manifest.scope.trial_ids)):
                raise ValueError("session calibration snapshot trial coverage differs from the checked scope")
            for receipt in snapshot.receipts:
                entry = self.entries[receipt.trial_id]
                if receipt.review.scope.source_sha256 != entry["source_csv"]["sha256"]:
                    raise ValueError(f"{receipt.trial_id}: reviewed source differs from the execution corpus")
                interval = self.evidence.static_interval(receipt.trial_id, snapshot.snapshot_sha256)
                if interval != receipt.native_window_s:
                    raise ValueError(
                        f"{receipt.trial_id}: reviewed native interval differs from the snapshot"
                    )
            if any(
                item.static_calibration.source is StaticCalibrationSource.INVESTIGATOR_REVIEWED
                and item.static_calibration.evidence_sha256 != snapshot.snapshot_sha256
                for item in configurations
            ):
                raise ValueError("reviewed configuration does not reference the retained session snapshot")
        axis_snapshot = declared.get(AXIS_SELECTION_NAME)
        if axis_snapshot is not None:
            artifacts = axes_from_snapshot(axis_snapshot)
            geometry = self.geometry_provider.get_geometry(base_sensor_id=self.common.base_sensor_id)
            for digest, artifact in artifacts.items():
                current = self.evidence.shared_axes.get(digest)
                if (
                    current is None
                    or current.sensor_ids != artifact.sensor_ids
                    or not np.array_equal(current.axes_sensor_frame, artifact.axes_sensor_frame)
                    or current.contributing_trial_ids != artifact.contributing_trial_ids
                ):
                    raise ValueError("selected protected-axis artifact differs from execution evidence")
                if tuple(artifact.sensor_ids) != tuple(geometry.sensor_ids):
                    raise ValueError(
                        "protected-axis sensor identities/order differ from the current geometry"
                    )
            for configuration in configurations:
                spec = configuration.functional_axis
                if not spec.trial_evidence:
                    continue
                mapping = {item.trial_id: item.evidence_sha256 for item in spec.trial_evidence}
                if set(mapping) != set(manifest.scope.trial_ids):
                    raise ValueError(
                        "protected-axis mapping must cover exactly the checked evaluation trials"
                    )
                expected_spec, _, rebuilt = build_axis_selection(mapping, artifacts)
                if expected_spec != spec or rebuilt != axis_snapshot:
                    raise ValueError(
                        "protected-axis mapping/specification differs from its retained snapshot"
                    )
        elif any(item.functional_axis.trial_evidence for item in configurations):
            raise ValueError("per-trial protected-axis mapping has no retained evidence snapshot")

    def execute(
        self,
        attempt: ComparisonAttempt,
        cancel_event: Event,
        progress: ProgressCallback,
    ) -> AttemptOutput:
        self._checkpoint(cancel_event)
        if self._active_trial != attempt.trial_id:
            # The runner is trial-major. Keep native intermediate arrays only
            # for the current trial; finished attempts retain their own outputs.
            self._orientation_cache.clear()
            self._orientation_metadata.clear()
            self._calibration_cache.clear()
            self._axis_cache.clear()
            self._active_trial = attempt.trial_id
        prepared = self._prepare(attempt.trial_id)
        progress(0.15, f"{attempt.trial_id}: aligned immutable SI input")
        calibration_key = canonical_sha256(attempt.configuration.static_calibration.to_dict())
        if calibration_key not in self._calibration_cache:
            self._calibration_cache[calibration_key] = self._calibration(attempt, prepared)
        calibration = self._calibration_cache[calibration_key]
        self._checkpoint(cancel_event)
        progress(0.28, f"{attempt.trial_id}: static calibration resolved")
        orientation_key = canonical_sha256(
            {
                "trial_id": attempt.trial_id,
                "source_sha256": prepared.source_sha256,
                "orientation": attempt.configuration.orientation.value,
                "bias_policy": attempt.configuration.bias_policy.value,
                "tau_acc_s": attempt.configuration.tau_acc_s,
                "static_calibration": attempt.configuration.static_calibration.to_dict(),
                "common_pipeline_sha256": self.common_pipeline_sha256,
                "parent_processing_sha256": self._parent_snapshot_sha256,
            }
        )
        with self._lock:
            orientation = self._orientation_cache.pop(orientation_key, None)
            if orientation is not None:
                self._orientation_cache[orientation_key] = orientation
        if orientation is None:
            orientation = estimate_orientation_branch(
                prepared.aligned,
                calibration,
                self._orientation_config(attempt),
            )
            self._checkpoint(cancel_event)
            with self._lock:
                self._orientation_cache[orientation_key] = orientation
                while len(self._orientation_cache) > 16:
                    evicted, _ = self._orientation_cache.popitem(last=False)
                    self._orientation_metadata.pop(evicted, None)
        else:
            progress(0.48, f"{attempt.trial_id}: identical orientation branch reused")
        self._checkpoint(cancel_event)
        progress(0.55, f"{attempt.trial_id}: orientation branch complete")
        axis_key = (calibration_key, canonical_sha256(attempt.configuration.functional_axis.to_dict()))
        if axis_key not in self._axis_cache:
            self._axis_cache[axis_key] = self._sagittal_calibration(attempt, prepared, calibration)
        sagittal = self._axis_cache[axis_key]
        curve_config = CurveConfig(
            spline_smoothing=attempt.configuration.reconstruction.spatial_lambda,
            robust_huber_deg=attempt.configuration.reconstruction.huber_threshold_deg,
            reference_frame_mode=self.common.reference_frame_mode,
            compute_uncertainty=self.common.compute_uncertainty,
            reference_sample=self._reference_sample(attempt.trial_id),
            uncertainty_stride=self.common.uncertainty_stride,
            reference_time_s=self._reference_time(attempt.trial_id),
            geometry_source_kind=self.geometry_provider.source_kind,
        )
        progress(0.58, f"{attempt.trial_id}: reconstructing native curve")
        discrete, robust = estimate_external_curves(prepared.geometry, orientation, sagittal, curve_config)
        selected = (
            discrete
            if attempt.configuration.reconstruction.mode is ReconstructionMode.DISCRETE_FIXED_LINK
            else robust
        )
        self._checkpoint(cancel_event)
        progress(0.82, f"{attempt.trial_id}: resampling valid native signals")

        sensor_ids = selected.sensor_ids
        orientation_indexes = [orientation.sensor_ids.index(item) for item in sensor_ids]
        orientation_valid = np.asarray(orientation.valid_mask[:, orientation_indexes], dtype=np.bool_)
        # The robust spatial fit couples all nodes; use the same conservative
        # whole-chain validity rule for every branch so comparison availability
        # cannot depend on a favorable reconstruction choice.
        frame_valid = np.all(orientation_valid, axis=1)
        valid_mask = np.broadcast_to(frame_valid[:, None], orientation_valid.shape).copy()
        reference_index = int(selected.diagnostics["curve_reference_index"])
        interpolated = selected.diagnostics.get("curve_reference_interpolated", False)
        if not frame_valid[reference_index] or (interpolated and not frame_valid[reference_index - 1]):
            raise ComparisonMissingData("Reconstruction reference is outside valid orientation evidence")

        raw_tangent = np.unwrap(discrete.tangent_rad, axis=0)
        tangent_reference = (np.deg2rad(discrete.diagnostics["workbook_reference_tangent_deg"])[None, :]
                             if interpolated else raw_tangent[reference_index : reference_index + 1])
        functional_deg = np.rad2deg(
            reflect_signed_planar(raw_tangent - tangent_reference)
        )
        reconstructed_deg = reconstructed_tangent_change_deg(selected)
        selected_tangent = np.unwrap(selected.tangent_rad, axis=0)
        external = np.unwrap(selected_tangent[:, -1] - selected_tangent[:, 0])
        if interpolated:
            reference_tangent = np.deg2rad(selected.diagnostics["workbook_reference_tangent_deg"])
            external_reference = reference_tangent[-1] - reference_tangent[0]
        else:
            external_reference = external[reference_index]
        external_deg = np.rad2deg(reflect_signed_planar(external - external_reference))
        base_index = sensor_ids.index(selected.base_sensor_id)
        positions_xy = physiological_positions_xy(selected.points_mm, base_index)
        positions_xyz = np.pad(positions_xy, ((0, 0), (0, 0), (0, 1)))
        quaternions = orientation.quaternion_wxyz[:, orientation_indexes].copy()

        functional_deg[~valid_mask] = np.nan
        reconstructed_deg[~valid_mask] = np.nan
        positions_xyz[~valid_mask] = np.nan
        quaternions[~valid_mask] = np.nan
        external_deg = external_deg.astype(np.float64, copy=True)
        external_deg[~frame_valid] = np.nan

        sample_count = len(selected.time_s)
        gyro_bias, gyro_sigma, rest = self._bias_diagnostics(
            orientation.diagnostics,
            calibration,
            orientation_indexes,
            valid_mask,
        )
        has_bias_sigma = orientation.diagnostics.get("vqf_bias_sigma_rad_s") is not None
        has_rest_detection = orientation.diagnostics.get("vqf_rest_detected") is not None
        source_phase = np.linspace(0.0, 100.0, sample_count, dtype=np.float64)
        target_phase = COMPARISON_PHASE_PERCENT
        functional_phase, phase_valid = _phase_resample_numeric(
            functional_deg, valid_mask, source_phase, target_phase
        )
        reconstructed_phase, reconstructed_valid = _phase_resample_numeric(
            reconstructed_deg, valid_mask, source_phase, target_phase
        )
        phase_valid &= reconstructed_valid
        positions_phase, positions_valid = _phase_resample_numeric(
            positions_xyz, valid_mask, source_phase, target_phase
        )
        quaternion_source = _continuous_quaternion_signs(quaternions, valid_mask)
        quaternions_phase, quaternion_valid = _phase_resample_numeric(
            quaternion_source, valid_mask, source_phase, target_phase
        )
        bias_phase, bias_valid = _phase_resample_numeric(gyro_bias, valid_mask, source_phase, target_phase)
        phase_valid &= positions_valid & quaternion_valid & bias_valid
        external_phase, external_valid = _phase_resample_numeric(
            external_deg[:, None], frame_valid[:, None], source_phase, target_phase
        )
        phase_valid &= external_valid

        # This interpolation only expresses the already-computed estimator on
        # a common comparison grid. Quaternion signs are made continuous first,
        # then the interpolated samples are normalized. No missing run is joined.
        quaternion_norm = np.linalg.norm(quaternions_phase, axis=2)
        quaternion_ok = phase_valid & np.isfinite(quaternion_norm) & (quaternion_norm > 1e-12)
        quaternions_phase[quaternion_ok] /= quaternion_norm[quaternion_ok, None]
        phase_valid &= quaternion_ok
        for array in (
            functional_phase,
            reconstructed_phase,
            positions_phase,
            quaternions_phase,
            bias_phase,
        ):
            array[~phase_valid] = np.nan
        external_phase = external_phase[:, 0]
        external_phase[~np.all(phase_valid, axis=1)] = np.nan
        elapsed = np.asarray(selected.time_s - selected.time_s[0], dtype=np.float64)
        arrays = {
            "time_s": np.interp(target_phase, source_phase, elapsed),
            "phase_percent": target_phase,
            "valid_mask": phase_valid,
            "external_angle_deg": external_phase,
            "functional_orientation_deg": functional_phase,
            "reconstructed_tangent_change_deg": reconstructed_phase,
            "sensing_centre_position_mm": positions_phase,
            "orientation_quaternion_wxyz": quaternions_phase,
            "gyro_bias_rad_s": bias_phase,
        }
        if has_bias_sigma:
            sigma_phase, sigma_valid = _phase_resample_numeric(
                gyro_sigma, valid_mask, source_phase, target_phase
            )
            sigma_phase[~(phase_valid & sigma_valid)] = np.nan
            arrays["gyro_bias_sigma_rad_s"] = sigma_phase
        if has_rest_detection:
            rest_phase = _phase_resample_boolean(rest, valid_mask, source_phase, target_phase)
            rest_phase[~phase_valid] = False
            arrays["rest_detected"] = rest_phase
        entry = self.entries[attempt.trial_id]
        direction = str(entry["movement"]["direction_label"])
        from .comparison_runner import freeze_shared_metadata

        progress(0.88, f"{attempt.trial_id}: preparing frozen provenance")
        if orientation_key not in self._orientation_metadata:
            self._orientation_metadata[orientation_key] = freeze_shared_metadata(
                _metadata_value(orientation.diagnostics))
        metadata = {
            "schema": OUTPUT_SCHEMA,
            "trial_video_alignment": self._parent_trial_alignment(attempt.trial_id, prepared),
            "trial_id": attempt.trial_id,
            "series_id": str(entry["series_id"]),
            "direction": direction,
            "sensor_ids": list(sensor_ids),
            "anchor_sensor_id": selected.base_sensor_id,
            "anchor_is_constructed_zero": True,
            "coordinate_frame": "S8/C7-relative physiological sagittal (+X anterior, +Y cranial)",
            "estimand_id": "external_s8_c7_relative_planar_sensor_centre_chain",
            "geometry_sha256": canonical_sha256(
                {
                    "source_kind": self._geometry_for_trial(attempt.trial_id).source_kind,
                    "cache_identity": self._geometry_for_trial(attempt.trial_id).cache_identity,
                }
            ),
            "phase_normalization": self.common.phase_normalization,
            "native_sample_count": sample_count,
            "comparison_phase_sample_count": len(target_phase),
            "missingness_policy": self.common.missingness_policy,
            "units": output_units(),
            "quantity_definitions": {
                "functional_orientation_deg": "discrete_unsmoothed_tangent_change",
                "reconstructed_tangent_change_deg": "selected_reconstruction_tangent_change",
                "quaternion_sensor_order": "sensor_ids",
            },
            "configuration_sha256": attempt.configuration.configuration_sha256,
            "common_pipeline_sha256": self.common.configuration_sha256,
            "orientation": self._orientation_metadata[orientation_key],
            "calibration": _metadata_value(calibration.diagnostics),
            "parent_calibration": self._parent_metadata(attempt.trial_id, prepared),
            "functional_axis": _metadata_value(sagittal.diagnostics),
            "curve": _metadata_value(selected.diagnostics),
            "source_sha256": prepared.source_sha256,
            "geometry_source_kind": self.geometry_provider.source_kind,
            "geometry_cache_identity": self._geometry_for_trial(attempt.trial_id).cache_identity,
            "initial_geometry": self._geometry_metadata(attempt.trial_id),
            "scientific_interpretation": "algorithm_or_configuration_dependence_not_accuracy",
        }
        parent = self._parent_trial_evidence(attempt.trial_id, prepared)
        from .video_reference import compare_methods_native

        progress(0.90, f"{attempt.trial_id}: native-time video comparison")
        video_comparison = compare_methods_native(
            self.evidence, attempt.trial_id, selected.time_s, positions_xyz, sensor_ids,
            attempt.configuration.configuration_sha256,
            frame_mode=self.common.reference_frame_mode,
            reference_time_s=selected.diagnostics.get("curve_reference_trial_time_s"),
            context=self._video_context,
        )
        if video_comparison is not None:
            metadata["shared_video_comparison"] = video_comparison
            metadata["comparison_reference"] = "video_measurement"
        alignment = metadata["trial_video_alignment"]
        if alignment is not None:
            # These are corresponding timestamps, not substituted video observations.
            if not np.isclose(elapsed[-1], alignment["imu_timeline"]["duration_s"], rtol=0, atol=1e-9):
                raise ComparisonMissingData("Methods endpoints differ from the frozen aligned trial duration")
            arrays["mapped_video_time_s"] = arrays["time_s"] + alignment["segment_start_s"]
            metadata["units"]["mapped_video_time_s"] = "s"
            metadata["video_outcome_status"] = "IMU-only Methods outcomes; no video observations substituted"
            if video_comparison is not None:
                metadata["video_outcome_status"] = (
                    "Shared endpoint-link comparison at frozen native trial times")
        if parent is not None:
            # Reapplying an automatic RUN window as explicit sample bounds does
            # not turn it into a manual review.
            metadata["calibration"]["selection_mode"] = parent.get("calibration_diagnostics", {}).get(
                "selection_mode", "frozen_parent_run")
            metadata["calibration"]["application_mode"] = "exact_saved_run_interval"
        self._checkpoint(cancel_event)
        progress(0.98, f"{attempt.trial_id}: sealing comparison output")
        return AttemptOutput(
            arrays=arrays,
            metadata=metadata,
            valid_observation_count=int(np.sum(phase_valid)),
            missing_observation_count=int(phase_valid.size - np.sum(phase_valid)),
        )

    def _prepare(self, trial_id: str) -> _PreparedTrial:
        with self._lock:
            cached = self._prepared.get(trial_id)
        if cached is not None:
            return cached
        if trial_id not in self.entries:
            raise ComparisonMissingData(f"unknown corpus trial {trial_id}")
        entry = self.entries[trial_id]
        path = (self.repo_root / str(entry["source_csv"]["path"])).resolve()
        if not path.is_file():
            raise ComparisonMissingData(f"{trial_id}: source CSV is unavailable")
        expected_hash = str(entry["source_csv"]["sha256"])
        recording = load_delsys_csv(path)
        if recording.source_sha256 != expected_hash:
            raise ValueError(f"{trial_id}: source CSV differs from the audited manifest")
        geometry = self._geometry_for_trial(trial_id).get_geometry(base_sensor_id=self.common.base_sensor_id)
        aligned = assign_sensor_streams_to_geometry(
            align_inertial_channels(recording),
            geometry,
            reverse=self.common.reverse_sensor_assignment,
        )
        qc = assess_imu_quality(aligned, geometry)
        if not qc.accepted:
            errors = "; ".join(flag.message for flag in qc.flags if flag.severity.value == "error")
            raise ComparisonMissingData(f"{trial_id}: inertial QC rejected the trial: {errors}")
        prepared = _PreparedTrial(aligned, geometry, qc, recording.source_sha256)
        with self._lock:
            self._prepared[trial_id] = prepared
        return prepared

    def _calibration(
        self,
        attempt: ComparisonAttempt,
        prepared: _PreparedTrial,
    ) -> CalibrationResult:
        source = attempt.configuration.static_calibration.source
        from cervical_imu_lab.calibration_thresholds import CalibrationThresholds

        thresholds = CalibrationThresholds()
        start: float | None = None
        end: float | None = None
        parent = self._parent_trial_evidence(attempt.trial_id, prepared)
        if parent is not None:
            # Processing evidence stores trial-relative bounds; core static
            # calibration consumes the recording's native clock.
            if parent.get("calibration_time_basis", "trial_relative") != "trial_relative":
                raise ComparisonMissingData("Unsupported parent calibration time basis")
            origin = float(prepared.aligned.time_s[0])
            start, end = (origin + float(value) for value in parent["calibration_window_s"])
            indices = parent.get("calibration_sample_indices")
            if indices is not None:
                first, stop = indices
                if (
                    not isinstance(first, int)
                    or not isinstance(stop, int)
                    or not 0 <= first < stop <= len(prepared.aligned.time_s)
                ):
                    raise ComparisonMissingData("Invalid frozen parent calibration sample indices")
                start = float(prepared.aligned.time_s[first])
                end = float(prepared.aligned.time_s[stop - 1])
                native = parent.get("calibration_window_native_s")
                if native is None or not np.allclose(native, (start, end), atol=1e-12, rtol=0):
                    raise ComparisonMissingData(
                        "Frozen calibration samples differ from the parent native clock"
                    )
            thresholds = CalibrationThresholds(**parent["calibration_thresholds"])
        elif source is StaticCalibrationSource.INVESTIGATOR_REVIEWED:
            start, end = self.evidence.static_interval(
                attempt.trial_id,
                attempt.configuration.static_calibration.evidence_sha256,
            )
            from cervical_imu_lab.services.methods_evidence import (
                CALIBRATION_SNAPSHOT_NAME,
                MethodsCalibrationSnapshot,
            )

            frozen = next(
                (item for item in self.evidence.evidence_snapshots if item.name == CALIBRATION_SNAPSHOT_NAME),
                None,
            )
            if frozen is not None:
                snapshot = MethodsCalibrationSnapshot.from_manifest_snapshot(frozen)
                receipt = next(
                    (item for item in snapshot.receipts if item.trial_id == attempt.trial_id), None
                )
                actual_bounds = (float(prepared.aligned.time_s[0]), float(prepared.aligned.time_s[-1]))
                if (
                    receipt is None
                    or receipt.review.scope.source_sha256 != prepared.source_sha256
                    or not np.allclose(receipt.native_bounds_s, actual_bounds, atol=1e-9, rtol=0)
                    or receipt.sensor_ids != tuple(prepared.aligned.sensor_ids)
                    or (start, end) != receipt.native_window_s
                ):
                    raise ComparisonMissingData(
                        f"{attempt.trial_id}: reviewed source/native clock/sensor evidence "
                        "differs from aligned data"
                    )
                thresholds = receipt.review.thresholds or CalibrationThresholds()
        return calibrate_static_window(
            prepared.aligned,
            StaticCalibrationConfig(
                window_s=self.common.automatic_static_window_s,
                start_s=start,
                end_s=end,
                **thresholds.to_dict(),
            ),
        )

    def _sagittal_calibration(
        self,
        attempt: ComparisonAttempt,
        prepared: _PreparedTrial,
        calibration: CalibrationResult,
    ) -> SagittalCalibration:
        spec = attempt.configuration.functional_axis
        parent = self._parent_trial_evidence(attempt.trial_id, prepared)
        if parent is not None:
            return SagittalCalibration(
                sensor_ids=prepared.aligned.sensor_ids,
                axes_sensor_frame=np.asarray(parent["axes_sensor_frame"], dtype=np.float64),
                explained_variance=np.asarray(parent["explained_variance"], dtype=np.float64),
                nominal_axis=parent.get("nominal_axis", self.common.nominal_sagittal_axis),
                diagnostics={
                    **parent.get("axis_diagnostics", {}),
                    "source": "frozen_parent_run_same_trial",
                    "same_trial_outcome_used": True,
                },
            )
        if spec.source is FunctionalAxisSource.SAME_TRIAL:
            return estimate_functional_sagittal_axes(
                prepared.aligned,
                calibration,
                FunctionalAxisConfig(
                    nominal_axis=self.common.nominal_sagittal_axis,
                    reference_sensor_id=self.common.base_sensor_id,
                ),
            )
        if spec.source is FunctionalAxisSource.DECLARED_NOMINAL:
            axis = np.eye(3, dtype=np.float64)["XYZ".index(self.common.nominal_sagittal_axis)]
            axes = np.broadcast_to(axis, (len(prepared.aligned.sensor_ids), 3)).copy()
            return SagittalCalibration(
                sensor_ids=prepared.aligned.sensor_ids,
                axes_sensor_frame=axes,
                explained_variance=np.zeros(len(axes), dtype=np.float64),
                nominal_axis=self.common.nominal_sagittal_axis,
                diagnostics={
                    "source": "declared_nominal",
                    "evidence_sha256": spec.evidence_sha256,
                    "same_trial_outcome_used": False,
                },
            )
        if spec.evidence_sha256 is None:
            raise ComparisonMissingData("held-out functional-axis evidence hash is absent")
        mapping = next((item for item in spec.trial_evidence if item.trial_id == attempt.trial_id), None)
        if spec.trial_evidence and mapping is None:
            raise ComparisonMissingData(f"{attempt.trial_id}: protected-axis mapping is missing")
        artifact_digest = mapping.evidence_sha256 if mapping is not None else spec.evidence_sha256
        artifact = self.evidence.functional_axes(artifact_digest, attempt.trial_id)
        if tuple(artifact.sensor_ids) != prepared.aligned.sensor_ids:
            raise ComparisonMissingData("shared functional-axis sensor order differs from trial data")
        expected_contributors = (
            mapping.contributing_trial_ids if mapping is not None else spec.contributing_trial_ids
        )
        if tuple(artifact.contributing_trial_ids) != tuple(expected_contributors):
            raise ComparisonMissingData("shared functional-axis contributors differ from manifest")
        return SagittalCalibration(
            sensor_ids=artifact.sensor_ids,
            axes_sensor_frame=artifact.axes_sensor_frame,
            explained_variance=np.zeros(len(artifact.sensor_ids), dtype=np.float64),
            nominal_axis=self.common.nominal_sagittal_axis,
            diagnostics={
                "source": "held_out_session_shared",
                "evidence_sha256": artifact.evidence_sha256,
                "contributing_trial_ids": list(artifact.contributing_trial_ids),
                "same_trial_outcome_used": False,
            },
        )

    def _parent_trial_evidence(self, trial_id, prepared):
        snapshot = next(
            (item for item in self.evidence.evidence_snapshots if item.name == "methods:parent_processing"),
            None,
        )
        if snapshot is None:
            return None
        row = self._geometry_context.get("trials", {}).get(trial_id)
        if (
            row is None
            or row.get("source_sha256") != prepared.source_sha256
            or tuple(row.get("sensor_ids", ())) != prepared.aligned.sensor_ids
        ):
            raise ComparisonMissingData(
                f"{trial_id}: frozen parent source/sensor identities differ from aligned data"
            )
        return row

    def _parent_trial_alignment(self, trial_id, prepared):
        """Retain the RUN clock; IMU-only Methods never substitutes video outcomes."""
        snapshot = next((item for item in self.evidence.evidence_snapshots
                         if item.name == "methods:parent_processing"), None)
        if snapshot is None:
            return None
        record = self._geometry_context.get("trial_video_alignments", {}).get(trial_id)
        if record is not None:
            from cervical_imu_lab.video.trial_alignment import validate_alignment

            validate_alignment(record, trial_id=trial_id, native_times=prepared.aligned.time_s,
                               source_sha256=prepared.source_sha256, require_coverage=False)
        return record

    def _orientation_config(self, attempt: ComparisonAttempt) -> OrientationBranchConfig:
        mapping = {
            ComparisonOrientationEstimator.CAUSAL_VQF_6D: OrientationEstimator.CAUSAL_VQF_6D,
            ComparisonOrientationEstimator.OFFLINE_VQF: OrientationEstimator.OFFLINE_VQF_6D,
            ComparisonOrientationEstimator.COMPLEMENTARY: OrientationEstimator.COMPLEMENTARY_6D,
            ComparisonOrientationEstimator.GYRO_ONLY: OrientationEstimator.GYRO_ONLY,
        }
        bias = (
            GyroBiasPolicy.NATIVE_RAW_GYRO
            if attempt.configuration.bias_policy is GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO
            else GyroBiasPolicy.EXTERNAL_STATIC_PREBIAS
        )
        estimator = mapping[attempt.configuration.orientation]
        kwargs: dict[str, Any] = {
            "estimator": estimator,
            "bias_policy": bias,
        }
        if estimator is OrientationEstimator.COMPLEMENTARY_6D:
            kwargs.update(
                accelerometer_gain=self.common.complementary_gain,
                acceleration_tolerance_g=self.common.complementary_acceleration_tolerance_g,
            )
        if estimator in {
            OrientationEstimator.CAUSAL_VQF_6D,
            OrientationEstimator.OFFLINE_VQF_6D,
        }:
            kwargs["tau_acc_s"] = attempt.configuration.tau_acc_s
        return OrientationBranchConfig(**kwargs)

    def _reference_sample(self, trial_id: str) -> str:
        if self._geometry_for_trial(trial_id).source_kind == "video_holder_geometry":
            return "mapped_time"
        if self.common.reference_sample_policy == "trial_start":
            return "start"
        if self.common.reference_sample_policy == "trial_end":
            return "end"
        direction = str(self.entries[trial_id]["movement"]["direction_label"])
        return "start" if direction == "extension_to_flexion" else "end"

    def _reference_time(self, trial_id: str) -> float | None:
        if self._geometry_for_trial(trial_id).source_kind == "video_holder_geometry":
            from cervical_imu_lab.services.processing_geometry import (
                mapped_trial_reference,
                validate_video_mapping,
            )

            provider = validate_video_mapping(self._geometry_for_trial(trial_id))
            return mapped_trial_reference(provider, trial_id)
        if self.common.reference_sample_policy == "mapped_time":
            raise ComparisonMissingData("Mapped anchoring requires the selected RUN's video geometry")
        return None

    @staticmethod
    def _bias_diagnostics(
        diagnostics: Mapping[str, Any],
        calibration: CalibrationResult,
        indexes: list[int],
        valid_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sample_count, sensor_count = valid_mask.shape
        total = diagnostics.get("vqf_total_bias_rad_s")
        if total is None:
            bias = np.broadcast_to(
                calibration.gyro_bias_rad_s[indexes][None, :, :],
                (sample_count, sensor_count, 3),
            ).copy()
        else:
            bias = np.asarray(total, dtype=np.float64)[:, indexes].copy()
        sigma_raw = diagnostics.get("vqf_bias_sigma_rad_s")
        sigma = (
            np.full((sample_count, sensor_count), np.nan, dtype=np.float64)
            if sigma_raw is None
            else np.asarray(sigma_raw, dtype=np.float64)[:, indexes].copy()
        )
        rest_raw = diagnostics.get("vqf_rest_detected")
        rest = (
            np.zeros((sample_count, sensor_count), dtype=np.bool_)
            if rest_raw is None
            else np.asarray(rest_raw, dtype=np.bool_)[:, indexes].copy()
        )
        bias[~valid_mask] = np.nan
        sigma[~valid_mask] = np.nan
        rest[~valid_mask] = False
        return bias, sigma, rest

    @staticmethod
    def _checkpoint(cancel_event: Event) -> None:
        if cancel_event.is_set():
            raise ComparisonCancelled("comparison attempt cancelled at a safe checkpoint")


__all__ = [
    "ComparisonCommonConfig",
    "ComparisonEvidenceResolver",
    "CorpusComparisonExecutionAdapter",
    "EVIDENCE_SCHEMA",
    "OUTPUT_SCHEMA",
    "ReviewedStaticInterval",
    "SharedFunctionalAxes",
]
