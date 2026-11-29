"""Immutable contracts for offline IMU algorithm comparison campaigns.

This module deliberately contains no estimator implementation.  It freezes the
scientific factor being changed, the evidence scope, and deterministic run
identity before an orientation/reconstruction adapter is invoked.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from enum import StrEnum
from hashlib import sha256
from typing import Any

from cervical_imu_lab.persistence.canonical_json import (
    canonical_json_bytes,
    canonical_json_sha256,
    cooperative_json_loads,
)

SCHEMA = "cervical_imu_lab.imu_comparison_manifest.v1"
GRID_TAU_ACC_S = (1.5, 3.0, 6.0)
GRID_SPATIAL_LAMBDA = (0.0, 0.2, 0.5)
GRID_HUBER_DEG = (1.5, 3.0, 6.0)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class OrientationEstimator(StrEnum):
    CAUSAL_VQF_6D = "causal_vqf_6d"
    OFFLINE_VQF_6D = "offline_vqf_6d"
    OFFLINE_VQF = "offline_vqf_6d"
    COMPLEMENTARY_6D = "complementary_filter_6d"
    COMPLEMENTARY = "complementary_filter_6d"
    GYRO_ONLY = "gyro_only_negative_control"


class GyroscopeBiasPolicy(StrEnum):
    EXTERNAL_STATIC_PREBIAS = "external_static_prebias"
    NATIVE_RAW_GYRO = "native_raw_gyro"
    NATIVE_VQF_RAW_GYRO = "native_raw_gyro"


class StaticCalibrationSource(StrEnum):
    INVESTIGATOR_REVIEWED = "investigator_reviewed_interval"
    AUTOMATIC_QUIET_WINDOW = "automatic_quiet_window"


class FunctionalAxisSource(StrEnum):
    HELD_OUT_SESSION_SHARED = "held_out_session_shared"
    SAME_TRIAL = "same_trial"
    DECLARED_NOMINAL = "declared_nominal"


class ReconstructionMode(StrEnum):
    DISCRETE_FIXED_LINK = "discrete_fixed_link"
    ROBUST_SPATIAL = "robust_spatial"


class ComparisonFamily(StrEnum):
    MATCHED_ORIENTATION = "matched_orientation_estimators"
    OFFLINE_VQF_BIAS_POLICY = "offline_vqf_bias_policy"
    STATIC_CALIBRATION = "static_calibration_source"
    FUNCTIONAL_AXIS = "functional_axis_source"
    RECONSTRUCTION = "reconstruction_mode"
    FIXED_PARAMETER_GRID = "fixed_27_cell_parameter_grid"
    COMPOUND_EXPLORATORY = "compound_exploratory_contrast"


class ComparisonMode(StrEnum):
    SCIENTIFIC_COMPARABLE = "scientific_comparable"
    COMPOUND_EXPLORATORY = "compound_exploratory"


class ScopeKind(StrEnum):
    CURRENT_TRIAL = "current_trial"
    SERIES_DIRECTION = "series_direction"
    EXPLICIT_TRIALS = "explicit_trials"
    COMPLETE_CORPUS = "complete_corpus"


class IssueSeverity(StrEnum):
    ERROR = "error"
    WARNING = "warning"


def _require_sha256(value: str, *, label: str) -> str:
    digest = str(value).strip().lower()
    if not _SHA256.fullmatch(digest):
        raise ValueError(f"{label} must contain exactly 64 lowercase hexadecimal characters")
    return digest


def _canonical_bytes(value: Any) -> bytes:
    return canonical_json_bytes(value)


def canonical_sha256(value: Any) -> str:
    """Return a strict deterministic digest for a JSON-compatible value."""

    return canonical_json_sha256(value)


@dataclass(frozen=True, slots=True)
class EvidenceDigest:
    name: str
    sha256: str

    def __post_init__(self) -> None:
        name = str(self.name).strip()
        if not name:
            raise ValueError("evidence digest name is required")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "sha256", _require_sha256(self.sha256, label=name))

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class EvidenceSnapshot:
    """Canonical immutable evidence, retained even when every attempt fails.

    The JSON text prevents mutation through a nested mapping. Historical manifests
    omit snapshots entirely, preserving their original identities.
    """

    name: str
    canonical_json: str
    _digest: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("evidence snapshot requires an explicit name")
        payload = cooperative_json_loads(self.canonical_json)
        if not isinstance(payload, dict) or not isinstance(payload.get("schema"), str):
            raise ValueError("evidence snapshot requires an object with a versioned schema")
        object.__setattr__(self, "canonical_json", _canonical_bytes(payload).decode("utf-8"))

    @property
    def sha256(self) -> str:
        if self._digest is None:
            object.__setattr__(self, "_digest", sha256(self.canonical_json.encode("utf-8")).hexdigest())
        return self._digest

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "sha256": self.sha256,
                "payload": cooperative_json_loads(self.canonical_json)}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> EvidenceSnapshot:
        if set(value) != {"name", "sha256", "payload"}:
            raise ValueError("unsupported evidence snapshot fields")
        snapshot = cls(value["name"], _canonical_bytes(value["payload"]).decode("utf-8"))
        if snapshot.sha256 != value["sha256"]:
            raise ValueError("evidence snapshot SHA-256 differs from its contents")
        return snapshot


@dataclass(frozen=True, slots=True)
class StaticCalibrationSpec:
    source: StaticCalibrationSource
    evidence_sha256: str | None = None

    def __post_init__(self) -> None:
        evidence = self.evidence_sha256
        if evidence is not None:
            evidence = _require_sha256(evidence, label="reviewed-static evidence SHA-256")
        if self.source is StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW and evidence is not None:
            raise ValueError("automatic static calibration cannot carry reviewed evidence")
        object.__setattr__(self, "evidence_sha256", evidence)

    def to_dict(self) -> dict[str, str | None]:
        return {"source": self.source.value, "evidence_sha256": self.evidence_sha256}


@dataclass(frozen=True, slots=True)
class AxisTrialEvidence:
    """Explicit protected artifact for one evaluated trial, never first-file fallback."""

    trial_id: str
    evidence_sha256: str
    contributing_trial_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.trial_id, str) or not self.trial_id.strip():
            raise ValueError("axis mapping requires an evaluated trial identity")
        contributors = tuple(sorted(set(self.contributing_trial_ids)))
        if not contributors or any(not isinstance(item, str) or not item.strip() for item in contributors):
            raise ValueError("axis mapping requires explicit contributing trials")
        if self.trial_id in contributors:
            raise ValueError(f"{self.trial_id}: target trial contributed to protected functional axes")
        object.__setattr__(self, "contributing_trial_ids", contributors)
        object.__setattr__(
            self,
            "evidence_sha256",
            _require_sha256(self.evidence_sha256, label="mapped functional-axis evidence SHA-256"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trial_id": self.trial_id,
            "evidence_sha256": self.evidence_sha256,
            "contributing_trial_ids": list(self.contributing_trial_ids),
        }


@dataclass(frozen=True, slots=True)
class FunctionalAxisSpec:
    source: FunctionalAxisSource
    evidence_sha256: str | None = None
    contributing_trial_ids: tuple[str, ...] = ()
    trial_evidence: tuple[AxisTrialEvidence, ...] = ()

    def __post_init__(self) -> None:
        contributors = tuple(sorted({str(item).strip() for item in self.contributing_trial_ids}))
        if any(not item for item in contributors):
            raise ValueError("functional-axis contributing trial identifiers cannot be empty")
        evidence = self.evidence_sha256
        if evidence is not None:
            evidence = _require_sha256(evidence, label="functional-axis evidence SHA-256")
        if (
            self.source
            in {
                FunctionalAxisSource.HELD_OUT_SESSION_SHARED,
                FunctionalAxisSource.DECLARED_NOMINAL,
            }
            and evidence is None
        ):
            raise ValueError(f"{self.source.value} requires an immutable evidence SHA-256")
        if self.source is FunctionalAxisSource.HELD_OUT_SESSION_SHARED and not contributors:
            raise ValueError("held-out/session-shared axes must declare contributing trials")
        if self.source is not FunctionalAxisSource.HELD_OUT_SESSION_SHARED and contributors:
            raise ValueError("only held-out/session-shared axes declare contributing trials")
        assignments = tuple(sorted(self.trial_evidence, key=lambda item: item.trial_id))
        if assignments:
            if self.source is not FunctionalAxisSource.HELD_OUT_SESSION_SHARED:
                raise ValueError("only protected/shared axes may carry per-trial artifact mappings")
            if len({item.trial_id for item in assignments}) != len(assignments):
                raise ValueError("protected-axis trial mappings cannot repeat evaluated trials")
            mapped_contributors = tuple(
                sorted({trial for assignment in assignments for trial in assignment.contributing_trial_ids})
            )
            if contributors != mapped_contributors:
                raise ValueError("protected-axis contributor summary differs from per-trial mappings")
        object.__setattr__(self, "evidence_sha256", evidence)
        object.__setattr__(self, "contributing_trial_ids", contributors)
        object.__setattr__(self, "trial_evidence", assignments)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "source": self.source.value,
            "evidence_sha256": self.evidence_sha256,
            "contributing_trial_ids": list(self.contributing_trial_ids),
        }
        if self.trial_evidence:
            payload["trial_evidence"] = [item.to_dict() for item in self.trial_evidence]
        return payload


@dataclass(frozen=True, slots=True)
class ReconstructionSpec:
    mode: ReconstructionMode
    spatial_lambda: float = 0.2
    huber_threshold_deg: float = 3.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.spatial_lambda) or self.spatial_lambda < 0.0:
            raise ValueError("spatial lambda must be finite and non-negative")
        if not math.isfinite(self.huber_threshold_deg) or self.huber_threshold_deg <= 0.0:
            raise ValueError("Huber threshold must be positive finite degrees")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value,
            "spatial_lambda": self.spatial_lambda,
            "huber_threshold_deg": self.huber_threshold_deg,
        }


@dataclass(frozen=True, slots=True)
class ParameterGridCell:
    tau_acc_s: float
    spatial_lambda: float
    huber_threshold_deg: float

    def __post_init__(self) -> None:
        import math

        for name in ("tau_acc_s", "spatial_lambda", "huber_threshold_deg"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if value < 0 or (name != "spatial_lambda" and value == 0):
                raise ValueError(
                    f"{name} must be {'non-negative' if name == 'spatial_lambda' else 'positive'}"
                )

    @property
    def cell_id(self) -> str:
        def label(value):
            compact = f"{value:g}"
            return compact if float(compact) == value else repr(float(value))

        return (
            f"tau-{label(self.tau_acc_s)}__lambda-{label(self.spatial_lambda)}"
            f"__huber-{label(self.huber_threshold_deg)}"
        )

    @property
    def huber_is_structurally_inactive(self) -> bool:
        return self.spatial_lambda == 0.0

    @property
    def structural_equivalence_key(self) -> str:
        if self.huber_is_structurally_inactive:
            return self.cell_id.rsplit("__huber-", 1)[0] + "__huber-inactive"
        return self.cell_id

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "tau_acc_s": self.tau_acc_s,
            "spatial_lambda": self.spatial_lambda,
            "huber_threshold_deg": self.huber_threshold_deg,
            "huber_is_structurally_inactive": self.huber_is_structurally_inactive,
            "structural_equivalence_key": self.structural_equivalence_key,
        }


@dataclass(frozen=True, slots=True)
class AlgorithmConfiguration:
    orientation: OrientationEstimator
    bias_policy: GyroscopeBiasPolicy
    static_calibration: StaticCalibrationSpec
    functional_axis: FunctionalAxisSpec
    reconstruction: ReconstructionSpec
    tau_acc_s: float = 3.0
    diagnostic_only: bool = False
    grid_cell: ParameterGridCell | None = None
    _digest: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not math.isfinite(self.tau_acc_s) or self.tau_acc_s <= 0.0:
            raise ValueError("tauAcc must be positive finite seconds")
        if (
            self.bias_policy is GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO
            and self.orientation is not OrientationEstimator.OFFLINE_VQF
        ):
            raise ValueError("native/raw-gyro VQF bias policy is valid only for OfflineVQF")
        if self.orientation is OrientationEstimator.GYRO_ONLY and not self.diagnostic_only:
            raise ValueError("gyro-only output must remain explicitly diagnostic-only")
        if self.grid_cell is not None:
            if self.tau_acc_s != self.grid_cell.tau_acc_s:
                raise ValueError("configuration tauAcc must equal its grid-cell tauAcc")
            if self.reconstruction.spatial_lambda != self.grid_cell.spatial_lambda:
                raise ValueError("reconstruction lambda must equal its grid-cell lambda")
            if self.reconstruction.huber_threshold_deg != self.grid_cell.huber_threshold_deg:
                raise ValueError("reconstruction Huber threshold must equal its grid cell")

    @property
    def configuration_sha256(self) -> str:
        if self._digest is None:
            object.__setattr__(self, "_digest", canonical_sha256(self.to_dict(include_identity=False)))
        return self._digest

    @property
    def configuration_id(self) -> str:
        return f"IMUCFG-{self.configuration_sha256[:16]}"

    def to_dict(self, *, include_identity: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "orientation": self.orientation.value,
            "bias_policy": self.bias_policy.value,
            "static_calibration": self.static_calibration.to_dict(),
            "functional_axis": self.functional_axis.to_dict(),
            "reconstruction": self.reconstruction.to_dict(),
            "tau_acc_s": self.tau_acc_s,
            "diagnostic_only": self.diagnostic_only,
            "grid_cell": None if self.grid_cell is None else self.grid_cell.to_dict(),
        }
        if include_identity:
            payload["configuration_sha256"] = self.configuration_sha256
            payload["configuration_id"] = self.configuration_id
        return payload


@dataclass(frozen=True, slots=True)
class AnalysisScope:
    kind: ScopeKind
    trial_ids: tuple[str, ...]
    series_id: str | None = None
    direction: str | None = None

    def __post_init__(self) -> None:
        trials = tuple(sorted({str(item).strip() for item in self.trial_ids}))
        if not trials or any(not item for item in trials):
            raise ValueError("comparison scope requires explicit non-empty trial identifiers")
        series = None if self.series_id is None else str(self.series_id).strip().upper()
        direction = None if self.direction is None else str(self.direction).strip()
        if self.kind is ScopeKind.CURRENT_TRIAL and len(trials) != 1:
            raise ValueError("current-trial scope must contain exactly one trial")
        if self.kind is ScopeKind.SERIES_DIRECTION and (not series or not direction):
            raise ValueError("series/direction scope requires both series and direction")
        if self.kind is not ScopeKind.SERIES_DIRECTION and (series or direction):
            raise ValueError("series and direction metadata are valid only for series scope")
        object.__setattr__(self, "trial_ids", trials)
        object.__setattr__(self, "series_id", series)
        object.__setattr__(self, "direction", direction)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "trial_ids": list(self.trial_ids),
            "series_id": self.series_id,
            "direction": self.direction,
        }


_FACTOR_NAMES = (
    "orientation",
    "bias_policy",
    "static_calibration",
    "functional_axis",
    "reconstruction",
    "tau_acc_s",
    "grid_cell",
)


def changed_components(
    reference: AlgorithmConfiguration,
    comparator: AlgorithmConfiguration,
) -> tuple[str, ...]:
    return tuple(name for name in _FACTOR_NAMES if getattr(reference, name) != getattr(comparator, name))


@dataclass(frozen=True, slots=True)
class CompatibilityDecision:
    compatible: bool
    changed_components: tuple[str, ...]
    messages: tuple[str, ...] = ()


def assess_compatibility(
    reference: AlgorithmConfiguration,
    comparator: AlgorithmConfiguration,
    *,
    family: ComparisonFamily,
    mode: ComparisonMode = ComparisonMode.SCIENTIFIC_COMPARABLE,
) -> CompatibilityDecision:
    """Check whether a contrast isolates the factor declared by ``family``."""

    changed = changed_components(reference, comparator)
    if mode is ComparisonMode.COMPOUND_EXPLORATORY:
        return CompatibilityDecision(
            compatible=bool(changed),
            changed_components=changed,
            messages=("compound exploratory contrast; causal attribution is not supported",),
        )
    allowed: dict[ComparisonFamily, frozenset[str]] = {
        ComparisonFamily.MATCHED_ORIENTATION: frozenset({"orientation"}),
        ComparisonFamily.OFFLINE_VQF_BIAS_POLICY: frozenset({"bias_policy"}),
        ComparisonFamily.STATIC_CALIBRATION: frozenset({"static_calibration"}),
        ComparisonFamily.FUNCTIONAL_AXIS: frozenset({"functional_axis"}),
        ComparisonFamily.RECONSTRUCTION: frozenset({"reconstruction"}),
        ComparisonFamily.FIXED_PARAMETER_GRID: frozenset({"tau_acc_s", "reconstruction", "grid_cell"}),
    }
    if family is ComparisonFamily.COMPOUND_EXPLORATORY:
        return CompatibilityDecision(
            compatible=False,
            changed_components=changed,
            messages=("compound family requires compound-exploratory mode",),
        )
    expected = allowed[family]
    problems: list[str] = []
    if not changed:
        problems.append("reference and comparator are identical")
    if any(name not in expected for name in changed):
        problems.append(
            "comparison changes non-declared components: "
            + ", ".join(name for name in changed if name not in expected)
        )
    if family is ComparisonFamily.MATCHED_ORIENTATION:
        if comparator.bias_policy is not GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS:
            problems.append("matched orientation comparison requires external static prebias")
    elif family is ComparisonFamily.OFFLINE_VQF_BIAS_POLICY:
        if (
            reference.orientation is not OrientationEstimator.OFFLINE_VQF
            or comparator.orientation is not OrientationEstimator.OFFLINE_VQF
        ):
            problems.append("bias-policy comparison requires OfflineVQF on both sides")
    elif family is ComparisonFamily.FIXED_PARAMETER_GRID:
        if reference.orientation != comparator.orientation or comparator.grid_cell is None:
            problems.append("parameter-grid comparison requires a matched estimator and an exact grid cell")
    return CompatibilityDecision(
        compatible=not problems,
        changed_components=changed,
        messages=tuple(problems),
    )


def generate_fixed_27_cell_configurations(
    base: AlgorithmConfiguration,
) -> tuple[AlgorithmConfiguration, ...]:
    """Generate the exact prespecified grid in stable tau/lambda/Huber order."""

    if base.orientation is not OrientationEstimator.CAUSAL_VQF_6D:
        raise ValueError("fixed 27-cell grid must be based on Causal VQF 6-D")
    configurations: list[AlgorithmConfiguration] = []
    for tau_acc_s in GRID_TAU_ACC_S:
        for spatial_lambda in GRID_SPATIAL_LAMBDA:
            for huber_threshold_deg in GRID_HUBER_DEG:
                cell = ParameterGridCell(tau_acc_s, spatial_lambda, huber_threshold_deg)
                configurations.append(
                    replace(
                        base,
                        tau_acc_s=tau_acc_s,
                        reconstruction=replace(
                            base.reconstruction,
                            spatial_lambda=spatial_lambda,
                            huber_threshold_deg=huber_threshold_deg,
                        ),
                        grid_cell=cell,
                    )
                )
    return tuple(configurations)


@dataclass(frozen=True, slots=True)
class CommonPipelineSpec:
    """Hidden/common factors frozen once for every branch in a manifest."""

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
            raise ValueError("common pipeline base sensor is required")
        if self.reference_frame_mode not in {
            "base_body_relative",
            "base_translated_gravity_aligned",
        }:
            raise ValueError("unsupported common-pipeline reference frame")
        if self.reference_sample_policy not in {
            "direction_aware_extension",
            "trial_start",
            "trial_end",
            "mapped_time",
        }:
            raise ValueError("unsupported common-pipeline reference-sample policy")
        if self.automatic_static_window_s <= 0.0:
            raise ValueError("common automatic static window must be positive")
        if self.nominal_sagittal_axis not in {"X", "Y", "Z"}:
            raise ValueError("common nominal sagittal axis must be X, Y, or Z")
        if self.complementary_gain < 0.0 or self.complementary_acceleration_tolerance_g <= 0:
            raise ValueError("invalid common complementary-filter tuning")
        if self.uncertainty_stride <= 0:
            raise ValueError("common uncertainty stride must be positive")
        if not self.phase_normalization.strip() or not self.missingness_policy.strip():
            raise ValueError("phase and missingness policies must be explicit")

    @property
    def common_pipeline_sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_sensor_id": self.base_sensor_id,
            "reverse_sensor_assignment": self.reverse_sensor_assignment,
            "reference_frame_mode": self.reference_frame_mode,
            "reference_sample_policy": self.reference_sample_policy,
            "automatic_static_window_s": self.automatic_static_window_s,
            "nominal_sagittal_axis": self.nominal_sagittal_axis,
            "complementary_gain": self.complementary_gain,
            "complementary_acceleration_tolerance_g": (self.complementary_acceleration_tolerance_g),
            "compute_uncertainty": self.compute_uncertainty,
            "uncertainty_stride": self.uncertainty_stride,
            "phase_normalization": self.phase_normalization,
            "missingness_policy": self.missingness_policy,
        }


@dataclass(frozen=True, slots=True)
class ComparisonManifest:
    family: ComparisonFamily
    mode: ComparisonMode
    scope: AnalysisScope
    reference: AlgorithmConfiguration
    comparators: tuple[AlgorithmConfiguration, ...]
    sources: tuple[EvidenceDigest, ...]
    code_identity: EvidenceDigest
    common_pipeline: CommonPipelineSpec = field(default_factory=CommonPipelineSpec)
    evidence_snapshots: tuple[EvidenceSnapshot, ...] = ()

    # Optional only for historical/standalone studies. New desktop studies bind
    # their parent RUN by immutable ID and semantic content, not a display alias.
    parent_run: EvidenceDigest | None = None
    _digest: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.parent_run is not None and not isinstance(self.parent_run, EvidenceDigest):
            raise ValueError("Methods parent RUN must contain an immutable ID and SHA-256")
        comparators = tuple(self.comparators)
        if not comparators:
            raise ValueError("comparison manifest requires at least one comparator")
        identifiers = [item.configuration_sha256 for item in comparators]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("comparison manifest cannot repeat comparator configurations")
        sources = tuple(sorted(self.sources, key=lambda item: item.name))
        if not sources or len({item.name for item in sources}) != len(sources):
            raise ValueError("comparison sources must be non-empty and uniquely named")
        decisions = tuple(
            assess_compatibility(self.reference, item, family=self.family, mode=self.mode)
            for item in comparators
        )
        errors = [
            message for decision in decisions for message in decision.messages if not decision.compatible
        ]
        if errors:
            raise ValueError("incompatible comparison manifest: " + "; ".join(errors))
        if self.family is ComparisonFamily.FIXED_PARAMETER_GRID:
            cells = tuple(item.grid_cell for item in comparators)
            expected = tuple(
                ParameterGridCell(tau, spatial, huber)
                for tau in sorted({cell.tau_acc_s for cell in cells})
                for spatial in sorted({cell.spatial_lambda for cell in cells})
                for huber in sorted({cell.huber_threshold_deg for cell in cells})
            )
            if cells != expected:
                raise ValueError(
                    "parameter-grid manifest must contain the complete rectangular grid in stable order"
                )
            if (
                self.reference.orientation
                not in {OrientationEstimator.CAUSAL_VQF_6D, OrientationEstimator.OFFLINE_VQF}
                and len({cell.tau_acc_s for cell in cells}) != 1
            ):
                raise ValueError("tauAcc cannot vary for an estimator that does not use it")
        object.__setattr__(self, "comparators", comparators)
        object.__setattr__(self, "sources", sources)
        snapshots = tuple(sorted(self.evidence_snapshots, key=lambda item: item.name))
        if len({item.name for item in snapshots}) != len(snapshots):
            raise ValueError("comparison evidence snapshot names must be unique")
        receipts = {item.name: item.sha256 for item in sources}
        if any(receipts.get(item.name) != item.sha256 for item in snapshots):
            raise ValueError("comparison evidence snapshots must match named source receipts")
        object.__setattr__(self, "evidence_snapshots", snapshots)

    @property
    def manifest_sha256(self) -> str:
        if self._digest is None:
            digest = sha256()
            for chunk in self.canonical_chunks():
                digest.update(chunk)
            object.__setattr__(self, "_digest", digest.hexdigest())
        return self._digest

    def canonical_chunks(self):
        """Exact v1 bytes, without reparsing the frozen evidence into large trees."""
        payload = self._base_dict()
        if self.evidence_snapshots:
            payload["evidence_snapshots"] = None
        yield b"{"
        for index, (key, value) in enumerate(sorted(payload.items())):
            if index:
                yield b","
            yield _canonical_bytes(key) + b":"
            if key != "evidence_snapshots":
                yield _canonical_bytes(value)
                continue
            yield b"["
            for row, snapshot in enumerate(self.evidence_snapshots):
                if row:
                    yield b","
                yield b'{"name":' + _canonical_bytes(snapshot.name) + b',"payload":'
                # Each string is already canonical and owned by EvidenceSnapshot.
                for offset in range(0, len(snapshot.canonical_json), 262144):
                    yield snapshot.canonical_json[offset:offset + 262144].encode("utf-8")
                yield b',"sha256":' + _canonical_bytes(snapshot.sha256) + b"}"
            yield b"]"
        yield b"}"

    @property
    def run_id(self) -> str:
        return f"IMUCMP-{self.manifest_sha256[:20]}"

    def to_dict(self, *, include_identity: bool = True) -> dict[str, Any]:
        payload = self._base_dict()
        if self.evidence_snapshots:
            payload["evidence_snapshots"] = [item.to_dict() for item in self.evidence_snapshots]
        if include_identity:
            payload["manifest_sha256"] = self.manifest_sha256
            payload["run_id"] = self.run_id
        return payload

    def _base_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": SCHEMA,
            "family": self.family.value,
            "mode": self.mode.value,
            "scope": self.scope.to_dict(),
            "reference": self.reference.to_dict(),
            "comparators": [item.to_dict() for item in self.comparators],
            "sources": [item.to_dict() for item in self.sources],
            "code_identity": self.code_identity.to_dict(),
            "common_pipeline": self.common_pipeline.to_dict(),
            "common_pipeline_sha256": self.common_pipeline.common_pipeline_sha256,
            "scientific_interpretation": "algorithm_or_configuration_dependence_not_accuracy",
        }
        if self.parent_run is not None:
            payload["parent_run"] = self.parent_run.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class PreflightIssue:
    code: str
    severity: IssueSeverity
    message: str
    trial_id: str | None = None
    configuration_id: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceInventory:
    reviewed_static_receipts: tuple[EvidenceDigest, ...] = ()
    available_source_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        receipts = tuple(sorted(self.reviewed_static_receipts, key=lambda item: item.name))
        if len({item.name for item in receipts}) != len(receipts):
            raise ValueError("reviewed-static receipts must have unique trial names")
        names = tuple(sorted({str(item).strip() for item in self.available_source_names}))
        if any(not item for item in names):
            raise ValueError("available source names cannot be empty")
        object.__setattr__(self, "reviewed_static_receipts", receipts)
        object.__setattr__(self, "available_source_names", names)


@dataclass(frozen=True, slots=True)
class ComparisonReadiness:
    ready: bool
    issues: tuple[PreflightIssue, ...]
    manifest_sha256: str
    planned_attempt_count: int


def preflight_manifest(
    manifest: ComparisonManifest,
    inventory: EvidenceInventory,
) -> ComparisonReadiness:
    """Fail closed when required source/evidence receipts are unavailable."""

    issues: list[PreflightIssue] = []
    source_names = {item.name for item in manifest.sources}
    available = set(inventory.available_source_names)
    for trial_id in manifest.scope.trial_ids:
        source_name = f"trial:{trial_id}"
        if source_name not in source_names:
            issues.append(
                PreflightIssue(
                    "MISSING_TRIAL_SOURCE",
                    IssueSeverity.ERROR,
                    "trial source is absent",
                    trial_id,
                )
            )
        elif source_name not in available:
            issues.append(
                PreflightIssue(
                    "UNAVAILABLE_TRIAL_SOURCE",
                    IssueSeverity.ERROR,
                    "trial source is unavailable",
                    trial_id,
                )
            )
    all_configs = (manifest.reference, *manifest.comparators)
    reviewed_by_trial = {item.name: item.sha256 for item in inventory.reviewed_static_receipts}
    if any(
        item.static_calibration.source is StaticCalibrationSource.INVESTIGATOR_REVIEWED
        for item in all_configs
    ):
        for trial_id in manifest.scope.trial_ids:
            expected_hashes = {
                item.static_calibration.evidence_sha256
                for item in all_configs
                if item.static_calibration.source is StaticCalibrationSource.INVESTIGATOR_REVIEWED
                and item.static_calibration.evidence_sha256 is not None
            }
            if trial_id not in reviewed_by_trial:
                issues.append(
                    PreflightIssue(
                        "MISSING_REVIEWED_STATIC",
                        IssueSeverity.ERROR,
                        "investigator-reviewed static interval receipt is required",
                        trial_id,
                    )
                )
            elif not expected_hashes:
                issues.append(
                    PreflightIssue(
                        "UNBOUND_REVIEWED_STATIC",
                        IssueSeverity.ERROR,
                        "reviewed static interval is not bound to an evidence SHA-256",
                        trial_id,
                    )
                )
            elif any(digest not in {item.sha256 for item in manifest.sources} for digest in expected_hashes):
                issues.append(
                    PreflightIssue(
                        "UNREGISTERED_REVIEWED_STATIC_EVIDENCE",
                        IssueSeverity.ERROR,
                        "reviewed static evidence hash is absent from manifest sources",
                        trial_id,
                    )
                )
            elif reviewed_by_trial[trial_id] not in expected_hashes:
                issues.append(
                    PreflightIssue(
                        "REVIEWED_STATIC_HASH_MISMATCH",
                        IssueSeverity.ERROR,
                        "reviewed static receipt differs from the locked configuration",
                        trial_id,
                    )
                )
    for configuration in all_configs:
        axis = configuration.functional_axis
        if axis.evidence_sha256 is not None and axis.evidence_sha256 not in {
            item.sha256 for item in manifest.sources
        }:
            issues.append(
                PreflightIssue(
                    "UNREGISTERED_AXIS_EVIDENCE",
                    IssueSeverity.ERROR,
                    "functional-axis evidence hash is absent from manifest sources",
                    configuration_id=configuration.configuration_id,
                )
            )
        if axis.trial_evidence:
            mapped = {item.trial_id: item for item in axis.trial_evidence}
            for trial_id in manifest.scope.trial_ids:
                assignment = mapped.get(trial_id)
                if assignment is None:
                    issues.append(
                        PreflightIssue(
                            "MISSING_AXIS_TRIAL_MAPPING",
                            IssueSeverity.ERROR,
                            "selected trial has no explicit protected-axis artifact",
                            trial_id,
                            configuration.configuration_id,
                        )
                    )
                elif assignment.evidence_sha256 not in {item.sha256 for item in manifest.sources}:
                    issues.append(
                        PreflightIssue(
                            "UNREGISTERED_AXIS_TRIAL_EVIDENCE",
                            IssueSeverity.ERROR,
                            "mapped protected-axis artifact is absent from source receipts",
                            trial_id,
                            configuration.configuration_id,
                        )
                    )
        elif axis.source is FunctionalAxisSource.HELD_OUT_SESSION_SHARED and set(
            axis.contributing_trial_ids
        ) & set(manifest.scope.trial_ids):
            issues.append(
                PreflightIssue(
                    "FUNCTIONAL_AXIS_TARGET_LEAKAGE",
                    IssueSeverity.ERROR,
                    "held-out/session-shared functional axis includes a target trial",
                    configuration_id=configuration.configuration_id,
                )
            )
    if manifest.mode is ComparisonMode.COMPOUND_EXPLORATORY:
        issues.append(
            PreflightIssue(
                "COMPOUND_EXPLORATORY",
                IssueSeverity.WARNING,
                "multiple components change; result supports no single-component attribution",
            )
        )
    return ComparisonReadiness(
        ready=not any(item.severity is IssueSeverity.ERROR for item in issues),
        issues=tuple(issues),
        manifest_sha256=manifest.manifest_sha256,
        planned_attempt_count=len(manifest.scope.trial_ids) * (1 + len(manifest.comparators)),
    )


__all__ = [
    "AlgorithmConfiguration",
    "AnalysisScope",
    "AxisTrialEvidence",
    "ComparisonFamily",
    "ComparisonManifest",
    "ComparisonMode",
    "ComparisonReadiness",
    "CommonPipelineSpec",
    "CompatibilityDecision",
    "EvidenceDigest",
    "EvidenceInventory",
    "EvidenceSnapshot",
    "FunctionalAxisSource",
    "FunctionalAxisSpec",
    "GRID_HUBER_DEG",
    "GRID_SPATIAL_LAMBDA",
    "GRID_TAU_ACC_S",
    "GyroscopeBiasPolicy",
    "IssueSeverity",
    "OrientationEstimator",
    "ParameterGridCell",
    "PreflightIssue",
    "ReconstructionMode",
    "ReconstructionSpec",
    "ScopeKind",
    "StaticCalibrationSource",
    "StaticCalibrationSpec",
    "assess_compatibility",
    "canonical_sha256",
    "changed_components",
    "generate_fixed_27_cell_configurations",
    "preflight_manifest",
]
