"""Prespecified Stage K1 synthetic experiment matrix and recovery evidence.

The matrix varies one declared image/initialization condition at a time and adds
one combined-stress case.  It produces deterministic engineering fixtures only;
it is not biological, anatomical, or clinical ground truth.
"""

from __future__ import annotations

import json
import tracemalloc
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.synthetic_validation import (
    SyntheticConditionKind,
    SyntheticConditionWindow,
    SyntheticMotionKeyframe,
    SyntheticValidationConfig,
    SyntheticValidationSequence,
    SyntheticVisibility,
    generate_synthetic_validation_sequence,
)
from cervical_imu_lab.video.validation_evidence import (
    CorrectionPhase,
    EvaluationObservation,
    FrameKey,
    OutputEvidenceClass,
    ReferenceVisibility,
    compute_validation_metrics,
)


def _digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _validated_sha256(value: str, *, label: str) -> str:
    digest = str(value).lower()
    if len(digest) != 64:
        raise ValueError(f"{label} must be a SHA-256 digest")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ValueError(f"{label} must be hexadecimal") from exc
    return digest


class SyntheticMatrixFactor(StrEnum):
    BASELINE = "baseline"
    MOTION_BLUR = "motion_blur"
    GAUSSIAN_NOISE = "gaussian_noise"
    HDR_TONE_TRANSFORM = "hdr_tone_transform"
    PARTIAL_OCCLUSION = "partial_occlusion"
    FULL_OCCLUSION_AND_GAP = "full_occlusion_and_gap"
    CROSSING_AND_IDENTITY = "crossing_and_identity_ambiguity"
    FACING_SIGN = "incorrect_facing_sign"
    ENDPOINT_ORDER = "incorrect_endpoint_order"
    COMBINED_STRESS = "combined_stress"


@dataclass(frozen=True, slots=True)
class SyntheticExperimentCase:
    case_id: str
    factor: SyntheticMatrixFactor
    level: str
    configuration: SyntheticValidationConfig
    expected_observation_policy: str

    def __post_init__(self) -> None:
        if not self.case_id.strip() or not self.level.strip():
            raise ValueError("synthetic matrix case requires an id and level")
        if not self.expected_observation_policy.strip():
            raise ValueError("synthetic matrix case requires an observation policy")
        object.__setattr__(self, "factor", SyntheticMatrixFactor(self.factor))

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "factor": self.factor.value,
            "level": self.level,
            "configuration_sha256": self.configuration.configuration_sha256,
            "configuration": self.configuration.canonical_payload(),
            "expected_observation_policy": self.expected_observation_policy,
        }

    @property
    def case_sha256(self) -> str:
        return _digest(self.canonical_payload())


@dataclass(frozen=True, slots=True)
class SyntheticExperimentMatrix:
    matrix_id: str
    protocol_sha256: str
    acceptance_criteria_sha256: str
    cases: tuple[SyntheticExperimentCase, ...]

    def __post_init__(self) -> None:
        if not self.matrix_id.strip():
            raise ValueError("synthetic experiment matrix requires an id")
        protocol = _validated_sha256(self.protocol_sha256, label="protocol SHA-256")
        criteria = _validated_sha256(
            self.acceptance_criteria_sha256,
            label="acceptance-criteria SHA-256",
        )
        cases = tuple(self.cases)
        ids = tuple(case.case_id for case in cases)
        configs = tuple(case.configuration.configuration_sha256 for case in cases)
        if not cases or len(ids) != len(set(ids)) or len(configs) != len(set(configs)):
            raise ValueError("synthetic experiment cases and configurations must be unique")
        object.__setattr__(self, "protocol_sha256", protocol)
        object.__setattr__(self, "acceptance_criteria_sha256", criteria)
        object.__setattr__(self, "cases", cases)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.synthetic_experiment_matrix.v1",
            "matrix_id": self.matrix_id,
            "protocol_sha256": self.protocol_sha256,
            "acceptance_criteria_sha256": self.acceptance_criteria_sha256,
            "cases": [case.canonical_payload() for case in self.cases],
            "scientific_scope": {
                "engineering_fixture_only": True,
                "anatomical_or_clinical_truth": False,
                "criteria_locked_before_execution": True,
            },
        }

    @property
    def matrix_sha256(self) -> str:
        return _digest(self.canonical_payload())

    def iter_sequences(self) -> Iterator[tuple[SyntheticExperimentCase, SyntheticValidationSequence]]:
        for case in self.cases:
            yield case, generate_synthetic_validation_sequence(case.configuration)


def build_stage_k1_synthetic_matrix(
    *,
    protocol_sha256: str,
    acceptance_criteria_sha256: str,
    base_configuration: SyntheticValidationConfig | None = None,
    matrix_id: str = "stage-k1-ofat-v1",
) -> SyntheticExperimentMatrix:
    """Build a bounded one-factor-at-a-time matrix plus a combined stress case."""

    base = base_configuration or SyntheticValidationConfig()
    if base.frame_count < 12:
        raise ValueError("the standard Stage K1 matrix requires at least 12 frames")
    if base.conditions:
        raise ValueError("the standard Stage K1 matrix requires a condition-free base")
    if not base.motion_keyframes:
        base = replace(
            base,
            motion_keyframes=(
                SyntheticMotionKeyframe(0),
                SyntheticMotionKeyframe(
                    base.frame_count - 1,
                    translation_xy=(18.0, -8.0),
                    rotation_deg=18.0,
                    scale=1.10,
                ),
            ),
        )
    first = next(sensor for sensor in base.sensor_ids if sensor != base.base_sensor_id)
    second = next(sensor for sensor in base.sensor_ids if sensor not in {base.base_sensor_id, first})
    start = max(1, base.frame_count // 4)
    stop = min(base.frame_count - 2, (3 * base.frame_count) // 4)
    middle = (start + stop) // 2

    def condition(
        kind: SyntheticConditionKind,
        *,
        magnitude: float = 0.0,
        sensor_ids: tuple[str, ...] = (),
        condition_start: int = start,
        condition_stop: int = stop,
    ) -> SyntheticConditionWindow:
        return SyntheticConditionWindow(
            kind=kind,
            start_frame=condition_start,
            stop_frame=condition_stop,
            sensor_ids=sensor_ids,
            magnitude=magnitude,
        )

    specs: tuple[
        tuple[str, SyntheticMatrixFactor, str, tuple[SyntheticConditionWindow, ...], str], ...
    ] = (
        ("baseline", SyntheticMatrixFactor.BASELINE, "original", (), "all visible truth is observable"),
        (
            "blur-mild",
            SyntheticMatrixFactor.MOTION_BLUR,
            "1.0",
            (condition(SyntheticConditionKind.MOTION_BLUR, magnitude=1.0),),
            "blurred visible pixels remain observations when accepted by quality control",
        ),
        (
            "blur-severe",
            SyntheticMatrixFactor.MOTION_BLUR,
            "3.0",
            (condition(SyntheticConditionKind.MOTION_BLUR, magnitude=3.0),),
            "uncertain blurred outputs may become missing",
        ),
        (
            "noise-mild",
            SyntheticMatrixFactor.GAUSSIAN_NOISE,
            "2.0",
            (condition(SyntheticConditionKind.GAUSSIAN_NOISE, magnitude=2.0),),
            "noisy visible pixels remain observations when accepted by quality control",
        ),
        (
            "noise-severe",
            SyntheticMatrixFactor.GAUSSIAN_NOISE,
            "7.0",
            (condition(SyntheticConditionKind.GAUSSIAN_NOISE, magnitude=7.0),),
            "uncertain noisy outputs may become missing",
        ),
        (
            "hdr-half-stop",
            SyntheticMatrixFactor.HDR_TONE_TRANSFORM,
            "0.5",
            (condition(SyntheticConditionKind.HDR_TONE_TRANSFORM, magnitude=0.5),),
            "tone conversion cannot change coordinates or PTS",
        ),
        (
            "hdr-one-stop",
            SyntheticMatrixFactor.HDR_TONE_TRANSFORM,
            "1.0",
            (condition(SyntheticConditionKind.HDR_TONE_TRANSFORM, magnitude=1.0),),
            "tone conversion cannot change coordinates or PTS",
        ),
        (
            "partial-occlusion",
            SyntheticMatrixFactor.PARTIAL_OCCLUSION,
            "50-percent",
            (
                condition(
                    SyntheticConditionKind.PARTIAL_OCCLUSION,
                    magnitude=0.5,
                    sensor_ids=(first,),
                ),
            ),
            "partial visibility is measured only when accepted by quality control",
        ),
        (
            "full-occlusion-gap",
            SyntheticMatrixFactor.FULL_OCCLUSION_AND_GAP,
            "declared-missing",
            (
                condition(
                    SyntheticConditionKind.FULL_OCCLUSION,
                    sensor_ids=(first,),
                    condition_stop=middle,
                ),
                condition(
                    SyntheticConditionKind.GAP,
                    sensor_ids=(second,),
                    condition_start=middle + 1,
                ),
            ),
            "full occlusion and frame gaps must remain missing until reacquisition",
        ),
        (
            "crossing-identity",
            SyntheticMatrixFactor.CROSSING_AND_IDENTITY,
            "maximum-crossing",
            (
                condition(
                    SyntheticConditionKind.CROSSING,
                    magnitude=1.0,
                    sensor_ids=(first, second),
                ),
                condition(
                    SyntheticConditionKind.IDENTITY_AMBIGUITY,
                    sensor_ids=(first, second),
                    condition_start=middle,
                    condition_stop=middle,
                ),
            ),
            "identity ambiguity must produce missing data or explicit review",
        ),
        (
            "facing-sign",
            SyntheticMatrixFactor.FACING_SIGN,
            "reversed",
            (
                condition(
                    SyntheticConditionKind.FACING_SIGN_ERROR,
                    sensor_ids=base.sensor_ids,
                    condition_start=base.reference_frame_index,
                    condition_stop=base.reference_frame_index,
                ),
            ),
            "wrong facing is a declared initialization hypothesis, never rewritten truth",
        ),
        (
            "endpoint-order",
            SyntheticMatrixFactor.ENDPOINT_ORDER,
            "reversed",
            (
                condition(
                    SyntheticConditionKind.ENDPOINT_ORDER_ERROR,
                    sensor_ids=(first,),
                    condition_start=base.reference_frame_index,
                    condition_stop=base.reference_frame_index,
                ),
            ),
            "wrong endpoint order is a declared initialization fault, never rewritten truth",
        ),
        (
            "combined-stress",
            SyntheticMatrixFactor.COMBINED_STRESS,
            "blur-noise-hdr-crossing-occlusion",
            (
                condition(SyntheticConditionKind.MOTION_BLUR, magnitude=2.0),
                condition(SyntheticConditionKind.GAUSSIAN_NOISE, magnitude=4.0),
                condition(SyntheticConditionKind.HDR_TONE_TRANSFORM, magnitude=0.75),
                condition(
                    SyntheticConditionKind.CROSSING,
                    magnitude=0.8,
                    sensor_ids=(first, second),
                ),
                condition(
                    SyntheticConditionKind.PARTIAL_OCCLUSION,
                    magnitude=0.5,
                    sensor_ids=(first,),
                ),
            ),
            "combined uncertainty may become missing; plausible continuation is not evidence",
        ),
    )
    cases = tuple(
        SyntheticExperimentCase(
            case_id=case_id,
            factor=factor,
            level=level,
            configuration=replace(base, conditions=conditions),
            expected_observation_policy=policy,
        )
        for case_id, factor, level, conditions, policy in specs
    )
    return SyntheticExperimentMatrix(
        matrix_id=matrix_id,
        protocol_sha256=protocol_sha256,
        acceptance_criteria_sha256=acceptance_criteria_sha256,
        cases=cases,
    )


def _distribution(values: np.ndarray) -> dict[str, float | int | None]:
    finite = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return {"count": 0, "median": None, "rmse": None, "p95": None, "maximum": None}
    return {
        "count": int(finite.size),
        "median": float(np.median(finite)),
        "rmse": float(np.sqrt(np.mean(np.square(finite)))),
        "p95": float(np.quantile(finite, 0.95)),
        "maximum": float(np.max(finite)),
    }


def _aware_utc(value: datetime, *, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must include an explicit timezone")
    return value.astimezone(UTC)


def _nonnegative(value: float, *, label: str) -> float:
    converted = float(value)
    if not np.isfinite(converted) or converted < 0.0:
        raise ValueError(f"{label} must be non-negative and finite")
    return converted


def _fraction(value: float, *, label: str) -> float:
    converted = _nonnegative(value, label=label)
    if converted > 1.0:
        raise ValueError(f"{label} must lie between zero and one")
    return converted


def _json_value(value: Any) -> Any:
    """Return a JSON-safe mutable copy while rejecting non-finite evidence."""

    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, datetime):
        return _aware_utc(value, label="evidence datetime").isoformat()
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("synthetic evidence cannot contain NaN or infinity")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported synthetic evidence value {type(value).__name__}")


def _assert_no_imu_dependency(value: Any, *, path: str = "evidence") -> None:
    """Reject evidence that declares any IMU dependency for method selection."""

    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key).lower()
            false_claim = (
                item is False
                or item is None
                or (isinstance(item, (int, float)) and item == 0)
                or (isinstance(item, str) and item.lower() in {"", "none", "not_used"})
            )
            if "imu" in key_text and not false_claim:
                raise ValueError(f"synthetic K1 evaluation cannot use IMU evidence ({path}.{key})")
            _assert_no_imu_dependency(item, path=f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _assert_no_imu_dependency(item, path=f"{path}[{index}]")


@dataclass(frozen=True, slots=True)
class SyntheticRecoveryCriteria:
    """Numerical K1 recovery limits locked before any backend is executed."""

    criteria_id: str
    criteria_document_sha256: str
    locked_at_utc: datetime
    max_endpoint_p95_px: float
    max_center_p95_px: float
    max_angle_rmse_deg: float
    max_scale_p95_mm_per_px: float
    max_relative_position_p95_mm: float
    max_relative_displacement_p95_mm: float
    min_measured_coverage_fraction: float
    max_false_continuity_fraction: float
    max_identity_swap_fraction: float
    max_reacquisition_delay_frames: float
    max_reacquisition_center_p95_px: float

    def __post_init__(self) -> None:
        if not self.criteria_id.strip():
            raise ValueError("synthetic recovery criteria require an id")
        object.__setattr__(
            self,
            "criteria_document_sha256",
            _validated_sha256(
                self.criteria_document_sha256,
                label="recovery criteria document SHA-256",
            ),
        )
        object.__setattr__(
            self,
            "locked_at_utc",
            _aware_utc(self.locked_at_utc, label="criteria lock time"),
        )
        for name in (
            "max_endpoint_p95_px",
            "max_center_p95_px",
            "max_angle_rmse_deg",
            "max_scale_p95_mm_per_px",
            "max_relative_position_p95_mm",
            "max_relative_displacement_p95_mm",
            "max_reacquisition_delay_frames",
            "max_reacquisition_center_p95_px",
        ):
            object.__setattr__(self, name, _nonnegative(getattr(self, name), label=name))
        for name in (
            "min_measured_coverage_fraction",
            "max_false_continuity_fraction",
            "max_identity_swap_fraction",
        ):
            object.__setattr__(self, name, _fraction(getattr(self, name), label=name))

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.synthetic_recovery_criteria.v1",
            "criteria_id": self.criteria_id,
            "criteria_document_sha256": self.criteria_document_sha256,
            "locked_at_utc": self.locked_at_utc.isoformat(),
            "max_endpoint_p95_px": self.max_endpoint_p95_px,
            "max_center_p95_px": self.max_center_p95_px,
            "max_angle_rmse_deg": self.max_angle_rmse_deg,
            "max_scale_p95_mm_per_px": self.max_scale_p95_mm_per_px,
            "max_relative_position_p95_mm": self.max_relative_position_p95_mm,
            "max_relative_displacement_p95_mm": self.max_relative_displacement_p95_mm,
            "min_measured_coverage_fraction": self.min_measured_coverage_fraction,
            "max_false_continuity_fraction": self.max_false_continuity_fraction,
            "max_identity_swap_fraction": self.max_identity_swap_fraction,
            "max_reacquisition_delay_frames": self.max_reacquisition_delay_frames,
            "max_reacquisition_center_p95_px": self.max_reacquisition_center_p95_px,
            "locked_before_execution_required": True,
            "selection_uses_imu": False,
        }

    @property
    def criteria_sha256(self) -> str:
        return _digest(self.canonical_payload())


class SyntheticCaseStatus(StrEnum):
    PASSED = "passed"
    FAILED_CRITERIA = "failed_criteria"
    EXECUTION_FAILED = "execution_failed"
    MISSING = "missing"


class SyntheticMatrixIncompleteError(ValueError):
    """Raised when a matrix result omits, duplicates, or invents a scenario."""


@dataclass(frozen=True, slots=True)
class SyntheticBackendExecution:
    """One offline callback result with optional independently measured resources."""

    tracking: TrackingResult
    evidence: Mapping[str, Any] = field(default_factory=dict)
    peak_rss_mb: float | None = None
    peak_vram_mb: float | None = None

    def __post_init__(self) -> None:
        evidence = _json_value(self.evidence or {})
        _assert_no_imu_dependency(evidence)
        object.__setattr__(self, "evidence", evidence)
        for name in ("peak_rss_mb", "peak_vram_mb"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _nonnegative(value, label=name))


def _validate_tracking_axes(
    case: SyntheticExperimentCase,
    sequence: SyntheticValidationSequence,
    tracking: TrackingResult,
) -> None:
    manifest = sequence.manifest
    if case.configuration.configuration_sha256 != manifest.configuration_sha256:
        raise ValueError("synthetic case and truth manifest configurations differ")
    if tuple(tracking.sensor_ids) != tuple(manifest.sensor_ids):
        raise ValueError("synthetic recovery requires the complete ordered holder set")
    if tuple(int(value) for value in tracking.frame_indices) != manifest.frame_indices:
        raise ValueError("tracking frame axis must exactly match the synthetic truth manifest")
    if not np.allclose(
        tracking.timestamps_s,
        np.asarray(manifest.presentation_times_s),
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError("tracking timestamps do not match synthetic presentation timestamps")
    source_pts = tracking.metadata.get("source_pts")
    if source_pts is not None and tuple(int(value) for value in source_pts) != manifest.pts:
        raise ValueError("tracking PTS do not match the immutable synthetic truth manifest")


def _reference_visibility(truth: Any) -> ReferenceVisibility:
    if truth.identity_ambiguous:
        return ReferenceVisibility.AMBIGUOUS
    if truth.visibility is SyntheticVisibility.VISIBLE:
        return ReferenceVisibility.VISIBLE
    if truth.visibility is SyntheticVisibility.PARTIALLY_OCCLUDED:
        return ReferenceVisibility.PARTIALLY_OCCLUDED
    return ReferenceVisibility.FULLY_OCCLUDED


def _output_class(
    tracking: TrackingResult,
    frame_position: int,
    sensor_position: int,
    visibility: ReferenceVisibility,
) -> OutputEvidenceClass:
    if not bool(tracking.valid[frame_position, sensor_position]):
        return OutputEvidenceClass.MISSING
    if visibility is not ReferenceVisibility.VISIBLE:
        return OutputEvidenceClass.MODEL_ONLY
    if tracking.observation_source is None:
        return OutputEvidenceClass.MEASURED
    source = str(tracking.observation_source[frame_position, sensor_position]).lower()
    if any(token in source for token in ("model", "predict", "occluded")):
        return OutputEvidenceClass.MODEL_ONLY
    if any(token in source for token in ("assist", "consensus", "support", "infer")):
        return OutputEvidenceClass.ASSISTED
    return OutputEvidenceClass.MEASURED


def _nearest_predicted_identity(
    sequence: SyntheticValidationSequence,
    frame_index: int,
    predicted_center: np.ndarray,
) -> str | None:
    candidates = tuple(
        truth
        for truth in sequence.manifest.records
        if truth.source_frame_index == frame_index
        and truth.visibility is SyntheticVisibility.VISIBLE
        and not truth.identity_ambiguous
    )
    if not candidates:
        return None
    ranked = sorted(
        (
            (
                float(np.linalg.norm(predicted_center - np.asarray(truth.sensor_center_xy))),
                truth.sensor_id,
            )
            for truth in candidates
        ),
        key=lambda row: (row[0], row[1]),
    )
    if len(ranked) > 1 and abs(ranked[1][0] - ranked[0][0]) <= 1e-7:
        return None
    return ranked[0][1]


def synthetic_tracking_to_evaluation_observations(
    case: SyntheticExperimentCase,
    sequence: SyntheticValidationSequence,
    tracking: TrackingResult,
    *,
    correction_phase: CorrectionPhase = CorrectionPhase.UNSPECIFIED,
) -> tuple[EvaluationObservation, ...]:
    """Adapt exact synthetic axes into held-out K3 observations without IMU evidence."""

    _validate_tracking_axes(case, sequence, tracking)
    manifest = sequence.manifest
    phase = CorrectionPhase(correction_phase)
    output: list[EvaluationObservation] = []
    for sensor_position, sensor_id in enumerate(manifest.sensor_ids):
        missing_count = 0
        missing_start_s: float | None = None
        for frame_position, frame_index in enumerate(manifest.frame_indices):
            truth = manifest.record(frame_index, sensor_id)
            valid = bool(tracking.valid[frame_position, sensor_position])
            visibility = _reference_visibility(truth)
            run_length = missing_count if valid else 0
            run_duration = (
                float(manifest.presentation_times_s[frame_position] - missing_start_s)
                if valid and missing_count and missing_start_s is not None
                else None
            )
            if valid:
                predicted_center = np.asarray(
                    tracking.centers_xy[frame_position, sensor_position], dtype=np.float64
                )
                predicted_identity = (
                    _nearest_predicted_identity(sequence, frame_index, predicted_center)
                    if visibility is ReferenceVisibility.VISIBLE
                    else None
                )
                predicted_lower = tuple(
                    float(value)
                    for value in tracking.endpoints_xy[frame_position, sensor_position, 0]
                )
                predicted_upper = tuple(
                    float(value)
                    for value in tracking.endpoints_xy[frame_position, sensor_position, 1]
                )
                predicted_center_xy = tuple(float(value) for value in predicted_center)
            else:
                predicted_identity = None
                predicted_lower = None
                predicted_upper = None
                predicted_center_xy = None
            reference_visible = visibility is ReferenceVisibility.VISIBLE
            output.append(
                EvaluationObservation(
                    frame_key=FrameKey(
                        series_id="SYNTHETIC",
                        trial_id=case.case_id,
                        source_video_sha256=manifest.source_sha256,
                        frame_index=frame_index,
                    ),
                    pts=manifest.pts[frame_position],
                    presentation_time_s=manifest.presentation_times_s[frame_position],
                    sensor_id=sensor_id,
                    reference_visibility=visibility,
                    prediction_valid=valid,
                    output_class=_output_class(
                        tracking,
                        frame_position,
                        sensor_position,
                        visibility,
                    ),
                    reference_lower_xy=(truth.ordered_lower_xy if reference_visible else None),
                    reference_upper_xy=(truth.ordered_upper_xy if reference_visible else None),
                    predicted_lower_xy=predicted_lower,
                    predicted_upper_xy=predicted_upper,
                    reference_center_xy=(truth.sensor_center_xy if reference_visible else None),
                    predicted_center_xy=predicted_center_xy,
                    predicted_identity=predicted_identity,
                    missing_run_length_before=run_length,
                    missing_run_duration_before_s=run_duration,
                    prediction_confidence=float(
                        tracking.confidence[frame_position, sensor_position]
                    ),
                    correction_phase=phase,
                )
            )
            if valid:
                missing_count = 0
                missing_start_s = None
            else:
                if missing_count == 0:
                    missing_start_s = manifest.presentation_times_s[frame_position]
                missing_count += 1
    return tuple(output)


@dataclass(frozen=True, slots=True)
class SyntheticRecoveryReport:
    case_id: str
    case_sha256: str
    truth_manifest_sha256: str
    tracking_backend_id: str
    metrics: Mapping[str, Any]
    scientific_scope: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.synthetic_recovery_report.v1",
            **asdict(self),
        }


def evaluate_synthetic_tracking_recovery(
    case: SyntheticExperimentCase,
    sequence: SyntheticValidationSequence,
    tracking: TrackingResult,
) -> SyntheticRecoveryReport:
    """Compare one tracker output with immutable synthetic truth without filling gaps."""

    _validate_tracking_axes(case, sequence, tracking)
    manifest = sequence.manifest

    frame_count = len(tracking.frame_indices)
    sensor_count = len(tracking.sensor_ids)
    truth_endpoints = np.empty((frame_count, sensor_count, 2, 2), dtype=np.float64)
    truth_centers = np.empty((frame_count, sensor_count, 2), dtype=np.float64)
    truth_angles = np.empty((frame_count, sensor_count), dtype=np.float64)
    truth_scale = np.empty((frame_count, sensor_count), dtype=np.float64)
    truth_relative_mm = np.empty((frame_count, sensor_count, 2), dtype=np.float64)
    observable = np.empty((frame_count, sensor_count), dtype=np.bool_)
    identity_evaluable = np.zeros((frame_count, sensor_count), dtype=np.bool_)
    predicted_identity = np.empty((frame_count, sensor_count), dtype=object)
    for frame_position, frame in enumerate(tracking.frame_indices):
        for sensor_position, sensor_id in enumerate(tracking.sensor_ids):
            truth = manifest.record(int(frame), sensor_id)
            truth_endpoints[frame_position, sensor_position] = (
                truth.ordered_lower_xy,
                truth.ordered_upper_xy,
            )
            truth_centers[frame_position, sensor_position] = truth.sensor_center_xy
            truth_angles[frame_position, sensor_position] = truth.angle_rad
            truth_scale[frame_position, sensor_position] = truth.local_scale_mm_per_px
            truth_relative_mm[frame_position, sensor_position] = truth.s8_relative_xy_mm
            observable[frame_position, sensor_position] = (
                truth.visibility is not SyntheticVisibility.FULLY_OCCLUDED
                and not truth.identity_ambiguous
            )
            identity_evaluable[frame_position, sensor_position] = (
                truth.visibility is SyntheticVisibility.VISIBLE
                and not truth.identity_ambiguous
            )

    valid = np.asarray(tracking.valid, dtype=np.bool_)
    for frame_position, frame in enumerate(tracking.frame_indices):
        for sensor_position in range(sensor_count):
            predicted_identity[frame_position, sensor_position] = (
                _nearest_predicted_identity(
                    sequence,
                    int(frame),
                    np.asarray(tracking.centers_xy[frame_position, sensor_position]),
                )
                if valid[frame_position, sensor_position]
                and identity_evaluable[frame_position, sensor_position]
                else None
            )
    measured = valid & observable
    endpoint_error = np.linalg.norm(tracking.endpoints_xy - truth_endpoints, axis=-1)
    midpoint_error = np.linalg.norm(
        np.mean(tracking.endpoints_xy, axis=2) - np.mean(truth_endpoints, axis=2),
        axis=-1,
    )
    center_error = np.linalg.norm(tracking.centers_xy - truth_centers, axis=-1)
    angle_error = np.abs(
        np.arctan2(
            np.sin(tracking.orientation_rad - truth_angles),
            np.cos(tracking.orientation_rad - truth_angles),
        )
    )
    edge_lengths = np.linalg.norm(
        tracking.endpoints_xy[:, :, 1] - tracking.endpoints_xy[:, :, 0],
        axis=-1,
    )
    estimated_scale = np.divide(
        tracking.profile.edge_height_mm,
        tracking.profile.centre_scale_length(edge_lengths),
        out=np.full_like(edge_lengths, np.nan),
        where=edge_lengths > 1e-12,
    )
    scale_error = np.abs(estimated_scale - truth_scale)

    base_index = tracking.sensor_ids.index(manifest.base_sensor_id)
    base_scale = estimated_scale[:, base_index]
    relative_px = tracking.centers_xy - tracking.centers_xy[:, base_index : base_index + 1]
    estimated_relative_mm = relative_px.copy()
    estimated_relative_mm[:, :, 1] *= -1.0
    estimated_relative_mm *= base_scale[:, None, None]
    base_measured = measured[:, base_index]
    relative_valid = measured & base_measured[:, None]
    relative_error = np.linalg.norm(estimated_relative_mm - truth_relative_mm, axis=-1)

    reference_frame = sequence.initialization_edges[0].frame_index
    reference_matches = np.flatnonzero(tracking.frame_indices == reference_frame)
    displacement_errors: list[float] = []
    if reference_matches.size:
        reference_position = int(reference_matches[0])
        for sensor_position in range(sensor_count):
            if not relative_valid[reference_position, sensor_position]:
                continue
            candidate_delta = (
                estimated_relative_mm[:, sensor_position]
                - estimated_relative_mm[reference_position, sensor_position]
            )
            truth_delta = (
                truth_relative_mm[:, sensor_position]
                - truth_relative_mm[reference_position, sensor_position]
            )
            eligible = relative_valid[:, sensor_position]
            displacement_errors.extend(
                np.linalg.norm(candidate_delta[eligible] - truth_delta[eligible], axis=-1).tolist()
            )

    observations = synthetic_tracking_to_evaluation_observations(case, sequence, tracking)
    k3_summary = _json_value(compute_validation_metrics(observations).summary)
    has_predicted_identity = np.fromiter(
        (value is not None for value in predicted_identity.flat),
        dtype=np.bool_,
        count=predicted_identity.size,
    ).reshape(predicted_identity.shape)
    identity_mask = valid & identity_evaluable & has_predicted_identity
    identity_swaps = sum(
        predicted_identity[frame_position, sensor_position]
        != tracking.sensor_ids[sensor_position]
        for frame_position, sensor_position in zip(*np.nonzero(identity_mask), strict=True)
    )
    declared_missing = ~observable
    declared_missing_count = int(np.count_nonzero(declared_missing))
    false_continuity_count = int(np.count_nonzero(declared_missing & valid))

    metrics = {
        "ordered_endpoint_disagreement_px": _distribution(endpoint_error[measured]),
        "holder_midpoint_disagreement_px": _distribution(midpoint_error[measured]),
        "sensor_center_disagreement_px": _distribution(center_error[measured]),
        "holder_angle_disagreement_deg": _distribution(np.rad2deg(angle_error[measured])),
        "local_scale_disagreement_mm_per_px": _distribution(scale_error[measured]),
        "s8_relative_position_disagreement_mm": _distribution(relative_error[relative_valid]),
        "s8_relative_displacement_disagreement_mm": _distribution(
            np.asarray(displacement_errors, dtype=np.float64)
        ),
        "observable_holder_frames": int(np.count_nonzero(observable)),
        "measured_holder_frames": int(np.count_nonzero(measured)),
        "measured_coverage_fraction": float(
            np.count_nonzero(measured) / max(1, np.count_nonzero(observable))
        ),
        "missing_visible_holder_frames": int(np.count_nonzero(observable & ~valid)),
        "false_continuity_holder_frames": false_continuity_count,
        "false_continuity_fraction": (
            float(false_continuity_count / declared_missing_count)
            if declared_missing_count
            else None
        ),
        "declared_missing_holder_frames": declared_missing_count,
        "identity_evaluable_holder_frames": int(np.count_nonzero(identity_mask)),
        "identity_swaps": int(identity_swaps),
        "identity_swap_fraction": (
            float(identity_swaps / np.count_nonzero(identity_mask))
            if np.count_nonzero(identity_mask)
            else None
        ),
        "longest_missing_run": k3_summary["longest_missing_run"],
        "longest_false_continuity_run": k3_summary["longest_false_continuity_run"],
        "reacquisition_delay_frames": k3_summary["reacquisition_delay_frames"],
        "reacquisition_sensing_center_disagreement_px": k3_summary[
            "reacquisition_sensing_center_disagreement_px"
        ],
        "visibility_sensitivity": k3_summary["visibility_sensitivity"],
        "visibility_specificity": k3_summary["visibility_specificity"],
        "confidence_calibration": k3_summary["confidence_calibration"],
        "coverage": k3_summary["coverage"],
        "initialization_fault_count": len(sequence.initialization_faults),
        "k3_validation_summary": k3_summary,
    }
    return SyntheticRecoveryReport(
        case_id=case.case_id,
        case_sha256=case.case_sha256,
        truth_manifest_sha256=manifest.manifest_sha256,
        tracking_backend_id=tracking.backend_id,
        metrics=metrics,
        scientific_scope={
            "engineering_fixture_only": True,
            "anatomical_or_clinical_truth": False,
            "missing_observations_filled": False,
            "acceptance_decision_embedded": False,
            "criteria_sha256_required_by_matrix": True,
            "held_out_only": True,
            "method_selection_uses_imu": False,
        },
    )


def synthetic_profile(case: SyntheticExperimentCase) -> HolderGeometryProfile:
    """Return the exact profile for a truth-oracle test, never for real measurements."""

    config = case.configuration
    return HolderGeometryProfile(
        name="synthetic truth profile; not a measured holder",
        edge_height_mm=config.edge_height_mm,
        center_offset_parallel_mm=config.center_offset_parallel_mm,
        center_offset_normal_mm=config.center_offset_normal_mm,
        facing_sign=config.true_facing_sign,
        sensor_ids=config.sensor_ids,
        description="Stage K1 deterministic engineering fixture only",
    )


def synthetic_initialization_profile(
    case: SyntheticExperimentCase,
    sequence: SyntheticValidationSequence,
) -> HolderGeometryProfile:
    """Return the declared initialization hypothesis supplied to a real backend."""

    declared = set(sequence.declared_facing_sign_by_sensor.values())
    if len(declared) != 1:
        raise ValueError(
            "the current holder profile has one global facing sign; a synthetic case "
            "must therefore declare the same initialization sign for every holder"
        )
    truth = synthetic_profile(case)
    return replace(
        truth,
        name="synthetic declared initialization profile; engineering fixture only",
        facing_sign=declared.pop(),
        description=(
            "Declared Stage K1 initialization hypothesis. It may intentionally differ from truth."
        ),
    )


def _criteria_checks(
    report: SyntheticRecoveryReport,
    criteria: SyntheticRecoveryCriteria,
) -> dict[str, dict[str, Any]]:
    metrics = report.metrics

    def maximum(
        name: str,
        observed: float | None,
        limit: float,
        *,
        not_applicable_allowed: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        not_applicable = observed is None and not_applicable_allowed
        return name, {
            "observed": observed,
            "limit": limit,
            "comparison": "less_than_or_equal",
            "not_applicable": not_applicable,
            "passed": bool(not_applicable or (observed is not None and observed <= limit)),
        }

    checks = dict(
        (
            maximum(
                "ordered_endpoint_p95_px",
                metrics["ordered_endpoint_disagreement_px"]["p95"],
                criteria.max_endpoint_p95_px,
            ),
            maximum(
                "sensor_center_p95_px",
                metrics["sensor_center_disagreement_px"]["p95"],
                criteria.max_center_p95_px,
            ),
            maximum(
                "holder_angle_rmse_deg",
                metrics["holder_angle_disagreement_deg"]["rmse"],
                criteria.max_angle_rmse_deg,
            ),
            maximum(
                "local_scale_p95_mm_per_px",
                metrics["local_scale_disagreement_mm_per_px"]["p95"],
                criteria.max_scale_p95_mm_per_px,
            ),
            maximum(
                "s8_relative_position_p95_mm",
                metrics["s8_relative_position_disagreement_mm"]["p95"],
                criteria.max_relative_position_p95_mm,
            ),
            maximum(
                "s8_relative_displacement_p95_mm",
                metrics["s8_relative_displacement_disagreement_mm"]["p95"],
                criteria.max_relative_displacement_p95_mm,
            ),
            maximum(
                "false_continuity_fraction",
                metrics["false_continuity_fraction"],
                criteria.max_false_continuity_fraction,
                not_applicable_allowed=True,
            ),
            maximum(
                "identity_swap_fraction",
                metrics["identity_swap_fraction"],
                criteria.max_identity_swap_fraction,
                not_applicable_allowed=True,
            ),
            maximum(
                "reacquisition_delay_frames_p95",
                metrics["reacquisition_delay_frames"]["p95"],
                criteria.max_reacquisition_delay_frames,
                not_applicable_allowed=True,
            ),
            maximum(
                "reacquisition_center_p95_px",
                metrics["reacquisition_sensing_center_disagreement_px"]["p95"],
                criteria.max_reacquisition_center_p95_px,
                not_applicable_allowed=True,
            ),
        )
    )
    coverage = float(metrics["measured_coverage_fraction"])
    checks["measured_coverage_fraction"] = {
        "observed": coverage,
        "limit": criteria.min_measured_coverage_fraction,
        "comparison": "greater_than_or_equal",
        "not_applicable": False,
        "passed": coverage >= criteria.min_measured_coverage_fraction,
    }
    return checks


@dataclass(frozen=True, slots=True)
class SyntheticCaseExecutionResult:
    case_id: str
    case_sha256: str
    status: SyntheticCaseStatus
    recovery_report: SyntheticRecoveryReport | None
    criteria_checks: Mapping[str, Any]
    runtime_s: float
    peak_python_allocated_mb: float
    peak_rss_mb: float | None = None
    peak_vram_mb: float | None = None
    evidence: Mapping[str, Any] = field(default_factory=dict)
    error_type: str | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        if not self.case_id.strip():
            raise ValueError("synthetic case result requires an id")
        object.__setattr__(self, "case_sha256", _validated_sha256(self.case_sha256, label="case"))
        object.__setattr__(self, "status", SyntheticCaseStatus(self.status))
        object.__setattr__(self, "runtime_s", _nonnegative(self.runtime_s, label="runtime_s"))
        object.__setattr__(
            self,
            "peak_python_allocated_mb",
            _nonnegative(self.peak_python_allocated_mb, label="peak_python_allocated_mb"),
        )
        for name in ("peak_rss_mb", "peak_vram_mb"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _nonnegative(value, label=name))
        checks = _json_value(self.criteria_checks)
        evidence = _json_value(self.evidence)
        _assert_no_imu_dependency(evidence)
        object.__setattr__(self, "criteria_checks", checks)
        object.__setattr__(self, "evidence", evidence)
        if self.status in {SyntheticCaseStatus.PASSED, SyntheticCaseStatus.FAILED_CRITERIA}:
            if self.recovery_report is None or not checks:
                raise ValueError("evaluated synthetic case requires a report and criteria checks")
        elif self.recovery_report is not None:
            raise ValueError("missing or failed synthetic case cannot contain a recovery report")

    @property
    def passed(self) -> bool:
        return self.status is SyntheticCaseStatus.PASSED

    def scientific_payload(self) -> dict[str, Any]:
        """Deterministic decision content; volatile runtime/resource data are excluded."""

        return {
            "case_id": self.case_id,
            "case_sha256": self.case_sha256,
            "status": self.status.value,
            "recovery_report": (
                self.recovery_report.to_dict() if self.recovery_report is not None else None
            ),
            "criteria_checks": _json_value(self.criteria_checks),
            "error_type": self.error_type,
            "error_message": self.error_message,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.scientific_payload(),
            "runtime_s": self.runtime_s,
            "peak_python_allocated_mb": self.peak_python_allocated_mb,
            "peak_rss_mb": self.peak_rss_mb,
            "peak_vram_mb": self.peak_vram_mb,
            "evidence": _json_value(self.evidence),
        }


@dataclass(frozen=True, slots=True)
class SyntheticMatrixResult:
    matrix_id: str
    matrix_sha256: str
    protocol_sha256: str
    acceptance_criteria_sha256: str
    recovery_criteria_sha256: str
    execution_started_at_utc: datetime
    expected_case_ids: tuple[str, ...]
    case_results: tuple[SyntheticCaseExecutionResult, ...]

    def __post_init__(self) -> None:
        for name in (
            "matrix_sha256",
            "protocol_sha256",
            "acceptance_criteria_sha256",
            "recovery_criteria_sha256",
        ):
            object.__setattr__(self, name, _validated_sha256(getattr(self, name), label=name))
        object.__setattr__(
            self,
            "execution_started_at_utc",
            _aware_utc(self.execution_started_at_utc, label="execution start time"),
        )
        expected = tuple(sorted(self.expected_case_ids))
        results = tuple(sorted(self.case_results, key=lambda row: row.case_id))
        ids = tuple(row.case_id for row in results)
        if len(ids) != len(set(ids)):
            raise SyntheticMatrixIncompleteError("synthetic matrix result has duplicate case ids")
        if ids != expected:
            missing = sorted(set(expected) - set(ids))
            extra = sorted(set(ids) - set(expected))
            raise SyntheticMatrixIncompleteError(
                f"synthetic matrix result coverage mismatch; missing={missing}, extra={extra}"
            )
        object.__setattr__(self, "expected_case_ids", expected)
        object.__setattr__(self, "case_results", results)

    @property
    def complete_case_coverage(self) -> bool:
        return tuple(row.case_id for row in self.case_results) == self.expected_case_ids

    @property
    def failed_case_ids(self) -> tuple[str, ...]:
        return tuple(row.case_id for row in self.case_results if not row.passed)

    @property
    def missing_case_ids(self) -> tuple[str, ...]:
        return tuple(
            row.case_id for row in self.case_results if row.status is SyntheticCaseStatus.MISSING
        )

    @property
    def passed(self) -> bool:
        return self.complete_case_coverage and all(row.passed for row in self.case_results)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.synthetic_validation_matrix_result.v1",
            "matrix_id": self.matrix_id,
            "matrix_sha256": self.matrix_sha256,
            "protocol_sha256": self.protocol_sha256,
            "acceptance_criteria_sha256": self.acceptance_criteria_sha256,
            "recovery_criteria_sha256": self.recovery_criteria_sha256,
            "expected_case_ids": list(self.expected_case_ids),
            "complete_case_coverage": self.complete_case_coverage,
            "passed": self.passed,
            "case_results": [row.scientific_payload() for row in self.case_results],
            "scientific_scope": {
                "engineering_fixture_only": True,
                "anatomical_or_clinical_truth": False,
                "selection_uses_imu": False,
                "all_cases_required": True,
            },
        }

    @property
    def result_sha256(self) -> str:
        return _digest(self.canonical_payload())

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.canonical_payload(),
            "result_sha256": self.result_sha256,
            "execution_started_at_utc": self.execution_started_at_utc.isoformat(),
            "failed_case_ids": list(self.failed_case_ids),
            "missing_case_ids": list(self.missing_case_ids),
            "scenario_reports": [row.to_dict() for row in self.case_results],
        }


def _validate_criteria_lock(
    matrix: SyntheticExperimentMatrix,
    criteria: SyntheticRecoveryCriteria,
    execution_started_at_utc: datetime,
) -> datetime:
    started = _aware_utc(execution_started_at_utc, label="execution start time")
    if criteria.criteria_document_sha256 != matrix.acceptance_criteria_sha256:
        raise ValueError("recovery criteria document is not the one bound into the matrix")
    if criteria.locked_at_utc >= started:
        raise ValueError("recovery criteria must be immutably locked before backend execution")
    return started


def assemble_synthetic_matrix_result(
    matrix: SyntheticExperimentMatrix,
    criteria: SyntheticRecoveryCriteria,
    case_results: Sequence[SyntheticCaseExecutionResult],
    *,
    execution_started_at_utc: datetime,
) -> SyntheticMatrixResult:
    """Assemble only a complete prespecified case set; ordering cannot change its hash."""

    started = _validate_criteria_lock(matrix, criteria, execution_started_at_utc)
    expected_by_id = {case.case_id: case for case in matrix.cases}
    supplied = tuple(case_results)
    ids = tuple(row.case_id for row in supplied)
    if len(ids) != len(set(ids)):
        raise SyntheticMatrixIncompleteError("duplicate synthetic scenario result")
    if set(ids) != set(expected_by_id):
        missing = sorted(set(expected_by_id) - set(ids))
        extra = sorted(set(ids) - set(expected_by_id))
        raise SyntheticMatrixIncompleteError(
            f"synthetic matrix result coverage mismatch; missing={missing}, extra={extra}"
        )
    for row in supplied:
        if row.case_sha256 != expected_by_id[row.case_id].case_sha256:
            raise ValueError(f"synthetic scenario hash mismatch for {row.case_id}")
    return SyntheticMatrixResult(
        matrix_id=matrix.matrix_id,
        matrix_sha256=matrix.matrix_sha256,
        protocol_sha256=matrix.protocol_sha256,
        acceptance_criteria_sha256=matrix.acceptance_criteria_sha256,
        recovery_criteria_sha256=criteria.criteria_sha256,
        execution_started_at_utc=started,
        expected_case_ids=tuple(expected_by_id),
        case_results=supplied,
    )


SyntheticBackendRunner = Callable[
    [SyntheticExperimentCase, SyntheticValidationSequence, HolderGeometryProfile],
    TrackingResult | SyntheticBackendExecution | None,
]


def make_offline_backend_runner(backend: Any) -> SyntheticBackendRunner:
    """Adapt a real backend to immutable recorded synthetic frames and exact time axes."""

    if not callable(getattr(backend, "track", None)):
        raise TypeError("offline synthetic backend must expose track(...)")

    def execute(
        case: SyntheticExperimentCase,
        sequence: SyntheticValidationSequence,
        profile: HolderGeometryProfile,
    ) -> SyntheticBackendExecution:
        manifest = sequence.manifest
        tracking = backend.track(
            sequence.frames_rgb,
            sequence.initialization_edges,
            profile,
            frame_indices=manifest.frame_indices,
            timestamps_s=manifest.presentation_times_s,
        )
        metadata = dict(tracking.metadata)
        metadata.update(
            {
                "source_pts": manifest.pts,
                "synthetic_manifest_sha256": manifest.manifest_sha256,
                "offline_recorded_frames": True,
                "selection_uses_imu": False,
            }
        )
        tracking = replace(tracking, metadata=metadata)
        return SyntheticBackendExecution(
            tracking=tracking,
            evidence={
                "adapter": "generic_offline_recorded_frame_runner",
                "backend_id": tracking.backend_id,
                "offline": True,
                "selection_uses_imu": False,
            },
        )

    return execute


def _execute_case(
    case: SyntheticExperimentCase,
    sequence: SyntheticValidationSequence,
    runner: SyntheticBackendRunner,
    criteria: SyntheticRecoveryCriteria,
    execution_configuration_sha256: str | None,
) -> SyntheticCaseExecutionResult:
    start = perf_counter()
    tracing_before = tracemalloc.is_tracing()
    if not tracing_before:
        tracemalloc.start()
    tracemalloc.reset_peak()
    try:
        profile = synthetic_initialization_profile(case, sequence)
        raw = runner(case, sequence, profile)
        if raw is None:
            status = SyntheticCaseStatus.MISSING
            execution = None
            report = None
            checks: Mapping[str, Any] = {}
            error_type = "MissingBackendResult"
            error_message = "backend callback returned no scenario result"
        else:
            execution = raw if isinstance(raw, SyntheticBackendExecution) else SyntheticBackendExecution(raw)
            report = evaluate_synthetic_tracking_recovery(case, sequence, execution.tracking)
            checks = _criteria_checks(report, criteria)
            status = (
                SyntheticCaseStatus.PASSED
                if all(bool(row["passed"]) for row in checks.values())
                else SyntheticCaseStatus.FAILED_CRITERIA
            )
            error_type = None
            error_message = None
    except Exception as exc:  # each declared scenario must still receive an explicit result
        status = SyntheticCaseStatus.EXECUTION_FAILED
        execution = None
        report = None
        checks = {}
        error_type = type(exc).__name__
        error_message = str(exc)
    _, peak_bytes = tracemalloc.get_traced_memory()
    if not tracing_before:
        tracemalloc.stop()
    runtime_s = perf_counter() - start
    evidence = {
        "case_sha256": case.case_sha256,
        "truth_manifest_sha256": sequence.manifest.manifest_sha256,
        "source_sha256": sequence.manifest.source_sha256,
        "processed_frames": len(sequence.manifest.frame_indices),
        "offline_recorded_frames": True,
        "selection_uses_imu": False,
    }
    if execution_configuration_sha256 is not None:
        evidence["execution_configuration_sha256"] = execution_configuration_sha256
    if execution is not None:
        evidence["backend"] = _json_value(execution.evidence)
    return SyntheticCaseExecutionResult(
        case_id=case.case_id,
        case_sha256=case.case_sha256,
        status=status,
        recovery_report=report,
        criteria_checks=checks,
        runtime_s=runtime_s,
        peak_python_allocated_mb=float(peak_bytes / (1024.0**2)),
        peak_rss_mb=(execution.peak_rss_mb if execution is not None else None),
        peak_vram_mb=(execution.peak_vram_mb if execution is not None else None),
        evidence=evidence,
        error_type=error_type,
        error_message=error_message,
    )


def run_synthetic_recovery_matrix(
    matrix: SyntheticExperimentMatrix,
    criteria: SyntheticRecoveryCriteria,
    backend_or_runner: Any,
    *,
    execution_started_at_utc: datetime | None = None,
    execution_configuration_sha256: str | None = None,
) -> SyntheticMatrixResult:
    """Run every K1 scenario offline and retain failures/missing cases explicitly."""

    started = _validate_criteria_lock(
        matrix,
        criteria,
        execution_started_at_utc or datetime.now(UTC),
    )
    runner: SyntheticBackendRunner = (
        make_offline_backend_runner(backend_or_runner)
        if callable(getattr(backend_or_runner, "track", None))
        else backend_or_runner
    )
    if not callable(runner):
        raise TypeError("synthetic matrix runner must be callable or expose track(...)")
    execution_configuration = (
        None
        if execution_configuration_sha256 is None
        else _validated_sha256(
            execution_configuration_sha256,
            label="execution configuration SHA-256",
        )
    )
    results = tuple(
        _execute_case(case, sequence, runner, criteria, execution_configuration)
        for case, sequence in matrix.iter_sequences()
    )
    return assemble_synthetic_matrix_result(
        matrix,
        criteria,
        results,
        execution_started_at_utc=started,
    )


def export_synthetic_matrix_result(
    result: SyntheticMatrixResult,
    destination: str | Path,
) -> Path:
    """Write a deterministic, hash-bearing JSON K1 scenario report."""

    path = Path(destination)
    if not path.suffix:
        path = path / "stage_k1_synthetic_validation_matrix.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(payload, encoding="utf-8")
    return path


def _synthetic_capstone_digest_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Mirror the immutable strict-role digest fields without importing the K8 gate."""

    return {
        key: payload.get(key)
        for key in (
            "schema",
            "matrix_id",
            "matrix_sha256",
            "protocol_sha256",
            "acceptance_criteria_sha256",
            "recovery_criteria_sha256",
            "expected_case_ids",
            "expected_configuration_sha256",
            "observed_configuration_sha256",
            "complete_case_coverage",
            "passed",
            "case_results",
            "scientific_scope",
        )
    }


@dataclass(frozen=True, slots=True)
class SyntheticCapstoneArtifact:
    """Strict K8-role JSON produced only from one complete native K1 matrix result."""

    payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        prepared = _json_value(self.payload)
        if prepared.get("schema") != "cervical_imu_lab.synthetic_validation_matrix_result.v1":
            raise ValueError("synthetic capstone artifact has an unsupported schema")
        expected = _digest(_synthetic_capstone_digest_payload(prepared))
        if prepared.get("result_sha256") != expected:
            raise ValueError("synthetic capstone result hash does not bind its strict payload")
        object.__setattr__(self, "payload", prepared)

    @property
    def result_sha256(self) -> str:
        return str(self.payload["result_sha256"])

    def to_dict(self) -> dict[str, Any]:
        return _json_value(self.payload)


def build_synthetic_capstone_artifact(
    matrix: SyntheticExperimentMatrix,
    result: SyntheticMatrixResult,
    *,
    expected_execution_configuration_sha256: Sequence[str],
) -> SyntheticCapstoneArtifact:
    """Bind native K1 reports and exact case/configuration manifests for the K8 role."""

    if not result.complete_case_coverage:
        raise ValueError("a capstone synthetic artifact requires complete native case coverage")
    if (
        result.matrix_id != matrix.matrix_id
        or result.matrix_sha256 != matrix.matrix_sha256
        or result.protocol_sha256 != matrix.protocol_sha256
        or result.acceptance_criteria_sha256 != matrix.acceptance_criteria_sha256
    ):
        raise ValueError("native synthetic result is not bound to the supplied matrix")
    matrix_cases = {case.case_id: case for case in matrix.cases}
    if set(result.expected_case_ids) != set(matrix_cases):
        raise ValueError("native synthetic result and matrix case manifests differ")

    expected_configurations = tuple(
        sorted(
            {
                _validated_sha256(value, label="expected execution configuration")
                for value in expected_execution_configuration_sha256
            }
        )
    )
    if not expected_configurations:
        raise ValueError("capstone synthetic artifact requires predeclared execution configurations")
    observed_configurations: set[str] = set()
    case_results: list[dict[str, Any]] = []
    case_outcomes: list[bool] = []
    for row in result.case_results:
        case = matrix_cases[row.case_id]
        if row.case_sha256 != case.case_sha256 or row.recovery_report is None:
            raise ValueError(
                f"native synthetic scenario {row.case_id} was not evaluated against locked criteria"
            )
        derived_case_passed = all(
            bool(check.get("passed")) for check in row.criteria_checks.values()
        )
        expected_status = (
            SyntheticCaseStatus.PASSED
            if derived_case_passed
            else SyntheticCaseStatus.FAILED_CRITERIA
        )
        if not row.criteria_checks or row.status is not expected_status:
            raise ValueError(
                f"native synthetic scenario {row.case_id} status contradicts its locked criteria"
            )
        case_outcomes.append(derived_case_passed)
        execution_configuration = row.evidence.get("execution_configuration_sha256")
        if not isinstance(execution_configuration, str):
            raise ValueError(
                f"native synthetic scenario lacks an execution configuration for {row.case_id}"
            )
        observed_configurations.add(
            _validated_sha256(
                execution_configuration,
                label=f"{row.case_id} execution configuration",
            )
        )
        scientific_payload = row.scientific_payload()
        case_results.append(
            {
                **scientific_payload,
                # The strict aggregate has a binary scientific decision.  The
                # more specific native status (for example ``failed_criteria``)
                # remains immutable in ``native_scenario_report`` below.
                "status": "passed" if derived_case_passed else "failed",
                "execution_configuration_sha256": execution_configuration,
                "case_manifest": {
                    **case.canonical_payload(),
                    "case_sha256": case.case_sha256,
                },
                "native_scenario_report": row.to_dict(),
            }
        )
    if observed_configurations != set(expected_configurations):
        raise ValueError("K1 observed execution configurations differ from the predeclared set")
    condition_configurations = sorted(
        {case.configuration.configuration_sha256 for case in matrix.cases}
    )
    scope = {
        "engineering_fixture_only": True,
        "anatomical_or_clinical_truth": False,
        "selection_uses_imu": False,
        "all_cases_required": True,
        "missing_observations_filled": False,
        "native_matrix_result_sha256": result.result_sha256,
        "native_matrix_result": result.to_dict(),
        "matrix_manifest": matrix.canonical_payload(),
        "synthetic_condition_configuration_manifest": condition_configurations,
        "execution_configuration_manifest": list(expected_configurations),
    }
    payload: dict[str, Any] = {
        "schema": "cervical_imu_lab.synthetic_validation_matrix_result.v1",
        "matrix_id": result.matrix_id,
        "matrix_sha256": result.matrix_sha256,
        "protocol_sha256": result.protocol_sha256,
        "acceptance_criteria_sha256": result.acceptance_criteria_sha256,
        "recovery_criteria_sha256": result.recovery_criteria_sha256,
        "expected_case_ids": list(result.expected_case_ids),
        "complete_case_coverage": True,
        "passed": all(case_outcomes),
        "case_results": case_results,
        "scientific_scope": scope,
        "expected_configuration_sha256": list(expected_configurations),
        "observed_configuration_sha256": sorted(observed_configurations),
    }
    payload["result_sha256"] = _digest(_synthetic_capstone_digest_payload(payload))
    return SyntheticCapstoneArtifact(payload)


def export_synthetic_capstone_artifact(
    artifact: SyntheticCapstoneArtifact,
    destination: str | Path,
) -> Path:
    """Write the strict K1 aggregate without replacing any native scenario report."""

    path = Path(destination)
    if path.suffix.lower() != ".json":
        path = path / "synthetic_validation_capstone.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(artifact.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


__all__ = [
    "SyntheticBackendExecution",
    "SyntheticBackendRunner",
    "SyntheticCaseExecutionResult",
    "SyntheticCaseStatus",
    "SyntheticCapstoneArtifact",
    "SyntheticExperimentCase",
    "SyntheticExperimentMatrix",
    "SyntheticMatrixIncompleteError",
    "SyntheticMatrixFactor",
    "SyntheticMatrixResult",
    "SyntheticRecoveryCriteria",
    "SyntheticRecoveryReport",
    "assemble_synthetic_matrix_result",
    "build_stage_k1_synthetic_matrix",
    "build_synthetic_capstone_artifact",
    "evaluate_synthetic_tracking_recovery",
    "export_synthetic_matrix_result",
    "export_synthetic_capstone_artifact",
    "make_offline_backend_runner",
    "run_synthetic_recovery_matrix",
    "synthetic_initialization_profile",
    "synthetic_profile",
    "synthetic_tracking_to_evaluation_observations",
]
