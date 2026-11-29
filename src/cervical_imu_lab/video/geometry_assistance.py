"""Measured 2-D rigid-holder geometry assistance without CAD dependence.

Exact rigidity is applied only inside one measured holder.  Relations between
different holders are optional diagnostic soft-prior scores and never move a
pose.  Raw observations, unconstrained fits, assisted estimates, rejected
hypotheses, missing measurements, model-only proposals, and uncertainty remain
separate in every result.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .models import HolderEdge, HolderGeometryProfile, TrackingResult
from .rigid_holder import edge_to_pose
from .uncertainty import (
    HolderPoseUncertainty,
    HolderUncertaintyBudget,
    estimate_holder_pose_uncertainty,
)

FloatArray = NDArray[np.float64]
PointXY = tuple[float, float]
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")


class GeometryEvidenceLabel(StrEnum):
    RAW = "raw_observation"
    UNCONSTRAINED = "unconstrained_fit"
    ASSISTED = "measured_geometry_assisted"
    REJECTED = "rejected_hypothesis"
    MISSING = "missing_measurement"
    MODEL_ONLY = "model_only_proposal"
    UNCERTAINTY = "uncertainty_estimate"


def _point(value: object, *, label: str) -> PointXY:
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{label} must contain two finite coordinates")
    return float(point[0]), float(point[1])


def _point_sequence(
    value: object | None,
    *,
    label: str,
    minimum: int,
) -> tuple[PointXY, ...]:
    if value is None:
        return ()
    points = np.asarray(value, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < minimum:
        raise ValueError(f"{label} must contain at least {minimum} two-dimensional points")
    if not np.isfinite(points).all():
        raise ValueError(f"{label} points must be finite")
    return tuple((float(point[0]), float(point[1])) for point in points)


def _canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class MeasuredHolderGeometry2D:
    """Investigator-measured holder geometry in millimetres.

    Simplified silhouette coordinates are ``(parallel, interior-normal)`` from
    the back-edge midpoint.  The interior normal is mapped using ``facing_sign``.
    Tolerances are half-width limits with an explicitly declared distribution.
    """

    sensor_id: str
    back_edge_height_mm: float
    back_edge_height_tolerance_mm: float = 0.0
    center_offset_parallel_mm: float = 0.0
    center_offset_normal_mm: float = 0.0
    center_offset_parallel_tolerance_mm: float = 0.0
    center_offset_normal_tolerance_mm: float = 0.0
    facing_sign: int = 1
    silhouette_local_mm: tuple[PointXY, ...] = ()
    silhouette_tolerance_mm: float = 0.0
    back_edge_has_180_degree_symmetry: bool = True
    tolerance_distribution: str = "rectangular"
    measurement_note: str = ""

    def __post_init__(self) -> None:
        if not self.sensor_id.strip():
            raise ValueError("measured holder geometry requires a sensor identifier")
        values = (
            self.back_edge_height_mm,
            self.back_edge_height_tolerance_mm,
            self.center_offset_parallel_mm,
            self.center_offset_normal_mm,
            self.center_offset_parallel_tolerance_mm,
            self.center_offset_normal_tolerance_mm,
            self.silhouette_tolerance_mm,
        )
        if not np.isfinite(values).all() or self.back_edge_height_mm <= 0.0:
            raise ValueError("measured holder dimensions must be finite and edge height positive")
        if min(
            self.back_edge_height_tolerance_mm,
            self.center_offset_parallel_tolerance_mm,
            self.center_offset_normal_tolerance_mm,
            self.silhouette_tolerance_mm,
        ) < 0.0:
            raise ValueError("measured holder tolerances cannot be negative")
        if self.facing_sign not in {-1, 1}:
            raise ValueError("measured holder facing sign must be -1 or +1")
        silhouette = _point_sequence(
            self.silhouette_local_mm,
            label="simplified holder silhouette",
            minimum=3,
        ) if self.silhouette_local_mm else ()
        if self.tolerance_distribution not in {"rectangular", "normal_1sigma"}:
            raise ValueError("tolerance distribution must be rectangular or normal_1sigma")
        object.__setattr__(self, "silhouette_local_mm", silhouette)

    def standard_uncertainty(self, tolerance_mm: float) -> float:
        return (
            float(tolerance_mm / np.sqrt(3.0))
            if self.tolerance_distribution == "rectangular"
            else float(tolerance_mm)
        )

    def profile(self) -> HolderGeometryProfile:
        return HolderGeometryProfile(
            name=f"measured 2-D geometry for {self.sensor_id}",
            edge_height_mm=self.back_edge_height_mm,
            center_offset_parallel_mm=self.center_offset_parallel_mm,
            center_offset_normal_mm=self.center_offset_normal_mm,
            facing_sign=self.facing_sign,
            sensor_ids=(self.sensor_id,),
            description=self.measurement_note,
        )

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "back_edge_height_mm": self.back_edge_height_mm,
            "back_edge_height_tolerance_mm": self.back_edge_height_tolerance_mm,
            "center_offset_parallel_mm": self.center_offset_parallel_mm,
            "center_offset_normal_mm": self.center_offset_normal_mm,
            "center_offset_parallel_tolerance_mm": self.center_offset_parallel_tolerance_mm,
            "center_offset_normal_tolerance_mm": self.center_offset_normal_tolerance_mm,
            "facing_sign": self.facing_sign,
            "silhouette_local_mm": [list(point) for point in self.silhouette_local_mm],
            "silhouette_tolerance_mm": self.silhouette_tolerance_mm,
            "back_edge_has_180_degree_symmetry": self.back_edge_has_180_degree_symmetry,
            "directed_endpoint_convention": "lower_to_upper",
            "tolerance_distribution": self.tolerance_distribution,
            "measurement_note": self.measurement_note,
        }


@dataclass(frozen=True, slots=True)
class MeasuredGeometrySet2D:
    holders: tuple[MeasuredHolderGeometry2D, ...]
    measurement_source: str
    source_document_sha256: str = ""
    nominal_inter_holder_pitch_mm: float | None = None
    inter_holder_pitch_tolerance_mm: float | None = None

    def __post_init__(self) -> None:
        holders = tuple(self.holders)
        if not holders:
            raise ValueError("measured geometry set cannot be empty")
        ids = tuple(holder.sensor_id for holder in holders)
        if len(ids) != len(set(ids)):
            raise ValueError("measured geometry set contains duplicate sensor identifiers")
        if not self.measurement_source.strip():
            raise ValueError("measured geometry source description is required")
        if self.source_document_sha256 and not _SHA256.fullmatch(self.source_document_sha256):
            raise ValueError("geometry source document SHA-256 is invalid")
        if self.nominal_inter_holder_pitch_mm is not None and (
            not np.isfinite(self.nominal_inter_holder_pitch_mm)
            or self.nominal_inter_holder_pitch_mm <= 0.0
        ):
            raise ValueError("optional inter-holder pitch must be positive finite millimetres")
        if self.inter_holder_pitch_tolerance_mm is not None and (
            not np.isfinite(self.inter_holder_pitch_tolerance_mm)
            or self.inter_holder_pitch_tolerance_mm <= 0.0
        ):
            raise ValueError("optional inter-holder pitch tolerance must be positive")
        if (self.nominal_inter_holder_pitch_mm is None) != (
            self.inter_holder_pitch_tolerance_mm is None
        ):
            raise ValueError("soft pitch prior requires both nominal value and tolerance")
        object.__setattr__(self, "holders", holders)
        object.__setattr__(self, "source_document_sha256", self.source_document_sha256.lower())

    @property
    def sensor_ids(self) -> tuple[str, ...]:
        return tuple(holder.sensor_id for holder in self.holders)

    def holder(self, sensor_id: str) -> MeasuredHolderGeometry2D:
        for holder in self.holders:
            if holder.sensor_id == sensor_id:
                return holder
        raise KeyError(f"no measured 2-D geometry exists for holder {sensor_id!r}")

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.measured_geometry_set_2d.v1",
            "units": "mm",
            "source_kind": "investigator_measured_2d_holder_geometry",
            "measurement_source": self.measurement_source,
            "source_document_sha256": self.source_document_sha256,
            "holders": [holder.canonical_payload() for holder in self.holders],
            "nominal_inter_holder_pitch_mm": self.nominal_inter_holder_pitch_mm,
            "inter_holder_pitch_tolerance_mm": self.inter_holder_pitch_tolerance_mm,
            "cad_or_step_dependency": False,
            "independent_ground_truth": False,
            "two_dimensional_symmetry_limit": (
                "an undirected back-edge line does not establish lower/upper polarity; "
                "directed endpoint identity is required for a measured assisted pose"
            ),
            "silhouette_limit": (
                "visible 2-D contour residual only; hidden contour, depth, and out-of-plane pose "
                "are not inferred"
            ),
        }

    @property
    def geometry_sha256(self) -> str:
        return _canonical_sha256(self.canonical_payload())

    def common_tracking_profile(self, sensor_ids: tuple[str, ...]) -> HolderGeometryProfile:
        """Return the common nominal profile required by ``TrackingResult``.

        The evidence model permits separate measurements and tolerances for
        every holder.  The current tracking container, however, declares one
        nominal rigid profile for all holders.  This adapter therefore refuses
        to collapse genuinely different nominal holder geometries into a
        misleading common profile.
        """

        requested = tuple(sensor_ids)
        if not requested:
            raise ValueError("a tracking profile requires at least one holder")
        measured = tuple(self.holder(sensor_id) for sensor_id in requested)
        reference = measured[0]
        nominal = (
            reference.back_edge_height_mm,
            reference.center_offset_parallel_mm,
            reference.center_offset_normal_mm,
            reference.facing_sign,
        )
        for holder in measured[1:]:
            candidate = (
                holder.back_edge_height_mm,
                holder.center_offset_parallel_mm,
                holder.center_offset_normal_mm,
                holder.facing_sign,
            )
            if candidate != nominal:
                raise ValueError(
                    "current TrackingResult cannot encode different nominal geometry per holder; "
                    "retain the per-holder GeometryAssistanceBatch evidence instead"
                )
        return HolderGeometryProfile(
            name="investigator-measured common 2-D holder geometry",
            edge_height_mm=reference.back_edge_height_mm,
            center_offset_parallel_mm=reference.center_offset_parallel_mm,
            center_offset_normal_mm=reference.center_offset_normal_mm,
            holder_pitch_mm=self.nominal_inter_holder_pitch_mm,
            facing_sign=reference.facing_sign,
            sensor_ids=requested,
            description=(
                "Derived from measured per-holder geometry; tolerances remain in the separate "
                "Stage-G evidence record."
            ),
        )


@dataclass(frozen=True, slots=True)
class GeometryAssistanceConfig:
    enabled: bool = False
    minimum_raw_confidence: float = 0.1
    maximum_line_rms_px: float = 2.0
    maximum_silhouette_rms_px: float = 4.0
    maximum_center_sigma_px: float = 5.0
    allow_model_only_output: bool = False
    use_inter_holder_soft_prior: bool = False
    inter_holder_soft_prior_weight: float = 1.0
    silhouette_samples_per_edge: int = 12

    def __post_init__(self) -> None:
        values = (
            self.minimum_raw_confidence,
            self.maximum_line_rms_px,
            self.maximum_silhouette_rms_px,
            self.maximum_center_sigma_px,
            self.inter_holder_soft_prior_weight,
        )
        if not np.isfinite(values).all():
            raise ValueError("geometry assistance thresholds must be finite")
        if not 0.0 <= self.minimum_raw_confidence <= 1.0:
            raise ValueError("minimum raw confidence must be between zero and one")
        if min(values[1:]) < 0.0 or self.silhouette_samples_per_edge < 2:
            raise ValueError("geometry assistance tolerances and sampling must be non-negative")
        if not self.enabled and (self.allow_model_only_output or self.use_inter_holder_soft_prior):
            raise ValueError("model-only output and soft priors require geometry assistance enabled")

    @property
    def mode(self) -> str:
        return "measured_2d_assistance" if self.enabled else "off_unconstrained"

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.geometry_assistance_config.v1",
            "mode": self.mode,
            **asdict(self),
            "offline_primary": True,
            "missing_data_filled": False,
            "inter_holder_prior_changes_pose": False,
            "directed_lower_upper_endpoints_required_for_measurement": True,
            "line_fit_role": "refines a directed observed edge; an undirected line remains ambiguous",
            "silhouette_role": "scores visible 2-D residual only; it does not recover occlusion",
        }

    @property
    def configuration_sha256(self) -> str:
        return _canonical_sha256(self.canonical_payload())

    @classmethod
    def ab_pair(cls, **assisted_options: Any) -> tuple[GeometryAssistanceConfig, GeometryAssistanceConfig]:
        """Return explicit OFF and measured-assistance configurations for A/B review."""

        return cls(enabled=False), cls(enabled=True, **assisted_options)


@dataclass(frozen=True, slots=True)
class RawHolderGeometryHypothesis:
    hypothesis_id: str
    source_video_sha256: str
    sensor_id: str
    frame_index: int
    pts_s: float
    edge_endpoints_xy: tuple[PointXY, PointXY] | None = None
    line_points_xy: tuple[PointXY, ...] = ()
    silhouette_points_xy: tuple[PointXY, ...] = ()
    confidence: float = 1.0
    endpoint_sigma_px: float = 1.0
    observation_source: str = "raw_tracker_hypothesis"
    endpoint_direction_convention: str = "lower_to_upper"
    model_only_edge_xy: tuple[PointXY, PointXY] | None = None

    def __post_init__(self) -> None:
        if not self.hypothesis_id or not self.sensor_id:
            raise ValueError("geometry hypothesis requires identifiers")
        if not _SHA256.fullmatch(self.source_video_sha256):
            raise ValueError("geometry hypothesis source SHA-256 is invalid")
        if self.frame_index < 0 or not np.isfinite(self.pts_s):
            raise ValueError("geometry hypothesis frame and PTS are invalid")
        endpoints = None
        if self.edge_endpoints_xy is not None:
            raw = _point_sequence(self.edge_endpoints_xy, label="raw edge endpoints", minimum=2)
            if len(raw) != 2:
                raise ValueError("raw edge hypothesis must contain exactly two endpoints")
            if np.linalg.norm(np.subtract(raw[1], raw[0])) <= 1e-9:
                raise ValueError("raw edge endpoints must be distinct")
            endpoints = (raw[0], raw[1])
        line = (
            _point_sequence(self.line_points_xy, label="raw line points", minimum=2)
            if self.line_points_xy
            else ()
        )
        silhouette = (
            _point_sequence(self.silhouette_points_xy, label="raw silhouette points", minimum=3)
            if self.silhouette_points_xy
            else ()
        )
        model_edge = None
        if self.model_only_edge_xy is not None:
            raw_model = _point_sequence(
                self.model_only_edge_xy,
                label="model-only edge",
                minimum=2,
            )
            if len(raw_model) != 2 or np.linalg.norm(np.subtract(raw_model[1], raw_model[0])) <= 1e-9:
                raise ValueError("model-only edge must contain two distinct endpoints")
            model_edge = (raw_model[0], raw_model[1])
        if not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("geometry hypothesis confidence must be between zero and one")
        if not np.isfinite(self.endpoint_sigma_px) or self.endpoint_sigma_px < 0.0:
            raise ValueError("endpoint uncertainty must be finite and non-negative")
        if not self.observation_source.strip():
            raise ValueError("geometry hypothesis observation source is required")
        if self.endpoint_direction_convention != "lower_to_upper":
            raise ValueError("geometry hypotheses must use directed lower-to-upper endpoints")
        object.__setattr__(self, "source_video_sha256", self.source_video_sha256.lower())
        object.__setattr__(self, "edge_endpoints_xy", endpoints)
        object.__setattr__(self, "line_points_xy", line)
        object.__setattr__(self, "silhouette_points_xy", silhouette)
        object.__setattr__(self, "model_only_edge_xy", model_edge)

    @property
    def has_raw_observation(self) -> bool:
        return self.edge_endpoints_xy is not None or bool(self.line_points_xy) or bool(
            self.silhouette_points_xy
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "source_video_sha256": self.source_video_sha256,
            "sensor_id": self.sensor_id,
            "frame_index": self.frame_index,
            "pts_s": self.pts_s,
            "edge_endpoints_xy": _points_json(self.edge_endpoints_xy),
            "line_points_xy": _points_json(self.line_points_xy),
            "silhouette_points_xy": _points_json(self.silhouette_points_xy),
            "confidence": self.confidence,
            "endpoint_sigma_px": self.endpoint_sigma_px,
            "observation_source": self.observation_source,
            "endpoint_direction_convention": self.endpoint_direction_convention,
            "model_only_edge_xy": _points_json(self.model_only_edge_xy),
        }


@dataclass(frozen=True, slots=True)
class UnconstrainedEdgeFit:
    lower_xy: PointXY
    upper_xy: PointXY
    midpoint_xy: PointXY
    orientation_rad: float
    edge_length_px: float
    line_rms_px: float
    fit_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GeometryFitScores:
    line_rms_px: float
    silhouette_rms_px: float | None
    silhouette_p95_px: float | None
    local_scale_mm_per_px: float
    accepted: bool
    rejection_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class AssistedHolderPose2D:
    sensor_id: str
    frame_index: int
    center_xy: PointXY
    lower_xy: PointXY
    upper_xy: PointXY
    orientation_rad: float
    local_scale_mm_per_px: float
    predicted_silhouette_xy: tuple[PointXY, ...]
    evidence_class: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RejectedGeometryHypothesis:
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"reasons": list(self.reasons)}


@dataclass(frozen=True, slots=True)
class MissingGeometryMeasurement:
    reason: str
    model_proposal_available: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GeometryAssistanceDecision:
    raw: RawHolderGeometryHypothesis
    unconstrained: UnconstrainedEdgeFit | None
    assisted: AssistedHolderPose2D | None
    rejected: RejectedGeometryHypothesis | None
    missing: MissingGeometryMeasurement | None
    model_only: AssistedHolderPose2D | None
    uncertainty: HolderPoseUncertainty | None
    scores: GeometryFitScores | None
    geometry_sha256: str
    configuration_sha256: str

    @property
    def evidence_labels(self) -> tuple[str, ...]:
        labels: list[str] = []
        if self.raw.has_raw_observation:
            labels.append(GeometryEvidenceLabel.RAW)
        if self.unconstrained is not None:
            labels.append(GeometryEvidenceLabel.UNCONSTRAINED)
        if self.assisted is not None:
            labels.append(GeometryEvidenceLabel.ASSISTED)
        if self.rejected is not None:
            labels.append(GeometryEvidenceLabel.REJECTED)
        if self.missing is not None:
            labels.append(GeometryEvidenceLabel.MISSING)
        if self.model_only is not None:
            labels.append(GeometryEvidenceLabel.MODEL_ONLY)
        if self.uncertainty is not None:
            labels.append(GeometryEvidenceLabel.UNCERTAINTY)
        return tuple(str(label) for label in labels)

    @property
    def selected_measurement_center_xy(self) -> PointXY | None:
        """Return only raw-supported assisted measurement; never model-only output."""

        return None if self.assisted is None else self.assisted.center_xy

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.geometry_assistance_decision.v1",
            "raw": self.raw.to_dict(),
            "unconstrained": None if self.unconstrained is None else self.unconstrained.to_dict(),
            "assisted": None if self.assisted is None else self.assisted.to_dict(),
            "rejected": None if self.rejected is None else self.rejected.to_dict(),
            "missing": None if self.missing is None else self.missing.to_dict(),
            "model_only": None if self.model_only is None else self.model_only.to_dict(),
            "uncertainty": None if self.uncertainty is None else asdict(self.uncertainty),
            "scores": None if self.scores is None else self.scores.to_dict(),
            "evidence_labels": list(self.evidence_labels),
            "geometry_sha256": self.geometry_sha256,
            "configuration_sha256": self.configuration_sha256,
            "model_only_is_not_measurement": True,
            "missing_data_filled": False,
        }


@dataclass(frozen=True, slots=True)
class SoftInterHolderPriorScore:
    frame_index: int
    sensor_a: str
    sensor_b: str
    observed_distance_mm: float
    nominal_distance_mm: float
    standardized_residual: float
    weighted_penalty: float
    influenced_pose: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class GeometryAssistanceBatch:
    source_video_sha256: str
    decisions: tuple[GeometryAssistanceDecision, ...]
    soft_prior_scores: tuple[SoftInterHolderPriorScore, ...]
    geometry_provenance: dict[str, Any]
    configuration: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.geometry_assistance_batch.v1",
            "source_video_sha256": self.source_video_sha256,
            "decisions": [decision.to_dict() for decision in self.decisions],
            "soft_prior_scores": [score.to_dict() for score in self.soft_prior_scores],
            "geometry_provenance": self.geometry_provenance,
            "configuration": self.configuration,
            "exact_rigidity_scope": "within_each_holder_only",
            "inter_holder_relations": "optional_score_only_soft_priors",
            "cad_or_step_dependency": False,
            "directed_endpoint_identity_required": True,
            "silhouette_visibility_limit": "visible 2-D residual scoring only",
        }


@dataclass(frozen=True, slots=True)
class GeometryAssistedTracking:
    """Post-tracking Stage-G result with raw source and evidence kept separate."""

    source: TrackingResult
    primary: TrackingResult
    evidence: GeometryAssistanceBatch

    def numeric_evidence(self) -> dict[str, NDArray[Any]]:
        """Return a no-pickle NPZ-ready evidence table.

        NaN is retained for unavailable numeric values.  ``missing`` and
        ``rejected`` are separate boolean arrays, so absence is not mistaken
        for zero or for a model proposal.
        """

        shape = self.source.valid.shape
        unconstrained = np.full((*shape, 2, 2), np.nan, dtype=np.float64)
        assisted_centers = np.full((*shape, 2), np.nan, dtype=np.float64)
        assisted_endpoints = np.full((*shape, 2, 2), np.nan, dtype=np.float64)
        model_only_centers = np.full((*shape, 2), np.nan, dtype=np.float64)
        line_rms = np.full(shape, np.nan, dtype=np.float64)
        silhouette_rms = np.full(shape, np.nan, dtype=np.float64)
        center_sigma = np.full(shape, np.nan, dtype=np.float64)
        assisted_valid = np.zeros(shape, dtype=np.bool_)
        model_only_valid = np.zeros(shape, dtype=np.bool_)
        rejected = np.zeros(shape, dtype=np.bool_)
        missing = np.zeros(shape, dtype=np.bool_)
        labels = np.full(shape, "", dtype="<U192")
        frame_lookup = {
            int(frame_index): index
            for index, frame_index in enumerate(self.source.frame_indices)
        }
        sensor_lookup = {
            sensor_id: index for index, sensor_id in enumerate(self.source.sensor_ids)
        }
        for decision in self.evidence.decisions:
            row = frame_lookup[decision.raw.frame_index]
            column = sensor_lookup[decision.raw.sensor_id]
            labels[row, column] = "|".join(decision.evidence_labels)
            rejected[row, column] = decision.rejected is not None
            missing[row, column] = decision.missing is not None
            if decision.unconstrained is not None:
                unconstrained[row, column] = (
                    decision.unconstrained.lower_xy,
                    decision.unconstrained.upper_xy,
                )
            if decision.assisted is not None:
                assisted_valid[row, column] = True
                assisted_centers[row, column] = decision.assisted.center_xy
                assisted_endpoints[row, column] = (
                    decision.assisted.lower_xy,
                    decision.assisted.upper_xy,
                )
            if decision.model_only is not None:
                model_only_valid[row, column] = True
                model_only_centers[row, column] = decision.model_only.center_xy
            if decision.scores is not None:
                line_rms[row, column] = decision.scores.line_rms_px
                if decision.scores.silhouette_rms_px is not None:
                    silhouette_rms[row, column] = decision.scores.silhouette_rms_px
            if decision.uncertainty is not None:
                center_sigma[row, column] = decision.uncertainty.center_sigma_px
        return {
            "frame_indices": np.asarray(self.source.frame_indices),
            "timestamps_s": np.asarray(self.source.timestamps_s),
            "sensor_ids": np.asarray(self.source.sensor_ids, dtype="<U32"),
            "raw_valid": np.asarray(self.source.valid),
            "raw_endpoints_xy": np.asarray(self.source.endpoints_xy),
            "unconstrained_endpoints_xy": unconstrained,
            "primary_valid": np.asarray(self.primary.valid),
            "assisted_valid": assisted_valid,
            "assisted_endpoints_xy": assisted_endpoints,
            "assisted_centers_xy": assisted_centers,
            "model_only_centers_xy": model_only_centers,
            "model_only_valid": model_only_valid,
            "line_rms_px": line_rms,
            "silhouette_rms_px": silhouette_rms,
            "center_sigma_px": center_sigma,
            "rejected": rejected,
            "missing": missing,
            "evidence_labels": labels,
            "source_video_sha256": np.asarray(self.evidence.source_video_sha256, dtype="<U64"),
            "geometry_sha256": np.asarray(
                self.evidence.geometry_provenance["geometry_sha256"], dtype="<U64"
            ),
            "configuration_sha256": np.asarray(
                self.evidence.configuration["configuration_sha256"], dtype="<U64"
            ),
        }


def assist_holder_hypothesis(
    hypothesis: RawHolderGeometryHypothesis,
    geometry_set: MeasuredGeometrySet2D,
    config: GeometryAssistanceConfig,
) -> GeometryAssistanceDecision:
    """Fit one holder independently and retain every evidence layer."""

    geometry = geometry_set.holder(hypothesis.sensor_id)
    geometry_hash = geometry_set.geometry_sha256
    config_hash = config.configuration_sha256
    unconstrained: UnconstrainedEdgeFit | None = None
    fit_error: str | None = None
    if hypothesis.edge_endpoints_xy is not None or hypothesis.line_points_xy:
        try:
            unconstrained = _fit_unconstrained_edge(hypothesis)
        except ValueError as exc:
            fit_error = str(exc)

    if not config.enabled:
        missing = None
        rejected = None
        if hypothesis.has_raw_observation and unconstrained is None:
            rejected = RejectedGeometryHypothesis((fit_error or "edge or line fit unavailable",))
            missing = MissingGeometryMeasurement("raw image evidence could not define a holder edge")
        elif not hypothesis.has_raw_observation:
            missing = MissingGeometryMeasurement(
                "no raw image observation; geometry assistance is disabled",
                model_proposal_available=hypothesis.model_only_edge_xy is not None,
            )
        return GeometryAssistanceDecision(
            raw=hypothesis,
            unconstrained=unconstrained,
            assisted=None,
            rejected=rejected,
            missing=missing,
            model_only=None,
            uncertainty=None,
            scores=None,
            geometry_sha256=geometry_hash,
            configuration_sha256=config_hash,
        )

    if unconstrained is None:
        model_pose = None
        if config.allow_model_only_output and hypothesis.model_only_edge_xy is not None:
            model_fit = _fit_endpoint_pair(hypothesis.model_only_edge_xy, source="model_only_edge")
            model_pose = _assisted_pose(
                hypothesis,
                model_fit,
                geometry,
                evidence_class=GeometryEvidenceLabel.MODEL_ONLY,
            )
        reasons = (fit_error or "no raw edge or line observation",)
        return GeometryAssistanceDecision(
            raw=hypothesis,
            unconstrained=None,
            assisted=None,
            rejected=(
                RejectedGeometryHypothesis(reasons) if hypothesis.has_raw_observation else None
            ),
            missing=MissingGeometryMeasurement(
                "no accepted raw-supported holder measurement",
                model_proposal_available=hypothesis.model_only_edge_xy is not None,
            ),
            model_only=model_pose,
            uncertainty=None,
            scores=None,
            geometry_sha256=geometry_hash,
            configuration_sha256=config_hash,
        )

    if hypothesis.edge_endpoints_xy is None:
        reason = (
            "directed lower/upper endpoints absent; 2-D line polarity remains 180-degree ambiguous"
        )
        return GeometryAssistanceDecision(
            raw=hypothesis,
            unconstrained=unconstrained,
            assisted=None,
            rejected=RejectedGeometryHypothesis((reason,)),
            missing=MissingGeometryMeasurement(
                "undirected line evidence cannot locate the sensing centre without endpoint identity"
            ),
            model_only=None,
            uncertainty=None,
            scores=GeometryFitScores(
                line_rms_px=unconstrained.line_rms_px,
                silhouette_rms_px=None,
                silhouette_p95_px=None,
                local_scale_mm_per_px=(
                    geometry.back_edge_height_mm / unconstrained.edge_length_px
                ),
                accepted=False,
                rejection_reasons=(reason,),
            ),
            geometry_sha256=geometry_hash,
            configuration_sha256=config_hash,
        )

    uncertainty = estimate_holder_pose_uncertainty(
        edge_length_px=unconstrained.edge_length_px,
        edge_height_mm=geometry.back_edge_height_mm,
        center_offset_parallel_mm=geometry.center_offset_parallel_mm,
        center_offset_normal_mm=geometry.center_offset_normal_mm,
        budget=HolderUncertaintyBudget(
            endpoint_sigma_px=hypothesis.endpoint_sigma_px,
            edge_height_sigma_mm=geometry.standard_uncertainty(
                geometry.back_edge_height_tolerance_mm
            ),
            center_offset_parallel_sigma_mm=geometry.standard_uncertainty(
                geometry.center_offset_parallel_tolerance_mm
            ),
            center_offset_normal_sigma_mm=geometry.standard_uncertainty(
                geometry.center_offset_normal_tolerance_mm
            ),
        ),
    )
    candidate = _assisted_pose(
        hypothesis,
        unconstrained,
        geometry,
        evidence_class=GeometryEvidenceLabel.ASSISTED,
    )
    silhouette_rms = silhouette_p95 = None
    if hypothesis.silhouette_points_xy and candidate.predicted_silhouette_xy:
        silhouette_rms, silhouette_p95 = _silhouette_score(
            hypothesis.silhouette_points_xy,
            candidate.predicted_silhouette_xy,
            samples_per_edge=config.silhouette_samples_per_edge,
        )
    reasons: list[str] = []
    if hypothesis.confidence < config.minimum_raw_confidence:
        reasons.append("raw hypothesis confidence below configured minimum")
    if unconstrained.line_rms_px > config.maximum_line_rms_px:
        reasons.append("line residual exceeds configured threshold")
    if silhouette_rms is not None and silhouette_rms > config.maximum_silhouette_rms_px:
        reasons.append("silhouette residual exceeds configured threshold")
    if uncertainty.center_sigma_px > config.maximum_center_sigma_px:
        reasons.append("propagated sensor-centre uncertainty exceeds configured threshold")
    scores = GeometryFitScores(
        line_rms_px=unconstrained.line_rms_px,
        silhouette_rms_px=silhouette_rms,
        silhouette_p95_px=silhouette_p95,
        local_scale_mm_per_px=candidate.local_scale_mm_per_px,
        accepted=not reasons,
        rejection_reasons=tuple(reasons),
    )
    return GeometryAssistanceDecision(
        raw=hypothesis,
        unconstrained=unconstrained,
        assisted=candidate if not reasons else None,
        rejected=RejectedGeometryHypothesis(tuple(reasons)) if reasons else None,
        missing=(
            MissingGeometryMeasurement("raw hypothesis rejected; no measurement substituted")
            if reasons
            else None
        ),
        model_only=None,
        uncertainty=uncertainty,
        scores=scores,
        geometry_sha256=geometry_hash,
        configuration_sha256=config_hash,
    )


def assist_geometry_batch(
    hypotheses: tuple[RawHolderGeometryHypothesis, ...],
    geometry_set: MeasuredGeometrySet2D,
    config: GeometryAssistanceConfig,
) -> GeometryAssistanceBatch:
    if not hypotheses:
        raise ValueError("geometry assistance batch cannot be empty")
    source_hashes = {hypothesis.source_video_sha256 for hypothesis in hypotheses}
    if len(source_hashes) != 1:
        raise ValueError("geometry assistance batch cannot mix source videos")
    keys = [(item.frame_index, item.sensor_id) for item in hypotheses]
    if len(keys) != len(set(keys)):
        raise ValueError("geometry assistance batch has duplicate frame/sensor hypotheses")
    decisions = tuple(
        assist_holder_hypothesis(hypothesis, geometry_set, config)
        for hypothesis in hypotheses
    )
    soft_scores = score_inter_holder_soft_priors(decisions, geometry_set, config)
    return GeometryAssistanceBatch(
        source_video_sha256=next(iter(source_hashes)),
        decisions=decisions,
        soft_prior_scores=soft_scores,
        geometry_provenance=geometry_set.canonical_payload()
        | {"geometry_sha256": geometry_set.geometry_sha256},
        configuration=config.canonical_payload()
        | {"configuration_sha256": config.configuration_sha256},
    )


def apply_measured_geometry_assistance(
    result: TrackingResult,
    geometry_set: MeasuredGeometrySet2D,
    config: GeometryAssistanceConfig,
    *,
    source_video_sha256: str | None = None,
    endpoint_sigma_px: float | NDArray[np.float64] = 1.0,
) -> GeometryAssistedTracking:
    """Apply measured-holder assistance after tracking, never across gaps.

    The source result is immutable and remains available as ``output.source``.
    The returned primary trajectory contains only accepted raw-supported
    observations.  Rejected and originally invalid frame/holder cells remain
    invalid with NaN pose arrays.  Optional model-only proposals exist only in
    ``output.evidence`` and can never enter ``output.primary``.
    """

    if not isinstance(result, TrackingResult):
        raise TypeError("measured geometry assistance requires a TrackingResult")
    if config.enabled and result.profile.reference_edge_length_px is not None:
        raise ValueError(
            "Measured 2-D holder assistance requires full edges; it cannot resize "
            "midpoint/direction segments calibrated with one common reference line"
        )
    source_hash = _resolve_tracking_source_sha256(result, source_video_sha256)
    if not set(result.sensor_ids).issubset(geometry_set.sensor_ids):
        missing = sorted(set(result.sensor_ids) - set(geometry_set.sensor_ids))
        raise ValueError(f"measured geometry is missing tracked holders: {missing}")
    sigma = np.asarray(endpoint_sigma_px, dtype=np.float64)
    if sigma.ndim == 0:
        sigma = np.full(result.valid.shape, float(sigma), dtype=np.float64)
    if sigma.shape != result.valid.shape:
        raise ValueError("endpoint sigma must be scalar or match frame/holder validity shape")
    if not np.isfinite(sigma).all() or np.any(sigma < 0.0):
        raise ValueError("endpoint sigma must contain finite non-negative pixels")

    hypotheses: list[RawHolderGeometryHypothesis] = []
    for row, (frame_index, pts_s) in enumerate(
        zip(result.frame_indices, result.timestamps_s, strict=True)
    ):
        for column, sensor_id in enumerate(result.sensor_ids):
            valid = bool(result.valid[row, column])
            endpoints = None
            if valid:
                edge = result.endpoints_xy[row, column]
                endpoints = (
                    (float(edge[0, 0]), float(edge[0, 1])),
                    (float(edge[1, 0]), float(edge[1, 1])),
                )
            source = "missing"
            if valid:
                source = (
                    str(result.observation_source[row, column])
                    if result.observation_source is not None
                    else "tracking_result_raw_edge"
                )
            hypotheses.append(
                RawHolderGeometryHypothesis(
                    hypothesis_id=(
                        f"{result.backend_id}:{int(frame_index)}:{sensor_id}:measured-geometry"
                    ),
                    source_video_sha256=source_hash,
                    sensor_id=sensor_id,
                    frame_index=int(frame_index),
                    pts_s=float(pts_s),
                    edge_endpoints_xy=endpoints,
                    confidence=float(result.confidence[row, column]),
                    endpoint_sigma_px=float(sigma[row, column]),
                    observation_source=source,
                )
            )
    evidence = assist_geometry_batch(tuple(hypotheses), geometry_set, config)
    metadata = dict(result.metadata)
    metadata["geometry_assistance"] = {
        "schema": "cervical_imu_lab.geometry_assisted_tracking.v1",
        "source_backend_id": result.backend_id,
        "source_video_sha256": source_hash,
        "geometry_sha256": geometry_set.geometry_sha256,
        "configuration_sha256": config.configuration_sha256,
        "mode": config.mode,
        "raw_source_result_preserved": True,
        "model_only_enters_primary": False,
        "missing_data_filled": False,
        "smoothed_representation_reprocessed": False,
    }
    if not config.enabled:
        primary = _copy_tracking_result(
            result,
            backend_id=result.backend_id,
            metadata=metadata,
        )
        return GeometryAssistedTracking(source=result, primary=primary, evidence=evidence)

    profile = geometry_set.common_tracking_profile(result.sensor_ids)
    shape = result.valid.shape
    endpoints = np.full((*shape, 2, 2), np.nan, dtype=np.float64)
    centers = np.full((*shape, 2), np.nan, dtype=np.float64)
    orientation = np.full(shape, np.nan, dtype=np.float64)
    valid = np.zeros(shape, dtype=np.bool_)
    observation_source = np.full(shape, "missing", dtype="<U64")
    endpoint_observed = (
        None
        if result.endpoint_observed is None
        else np.zeros_like(result.endpoint_observed, dtype=np.bool_)
    )
    frame_lookup = {
        int(frame_index): index for index, frame_index in enumerate(result.frame_indices)
    }
    sensor_lookup = {sensor_id: index for index, sensor_id in enumerate(result.sensor_ids)}
    for decision in evidence.decisions:
        pose = decision.assisted
        if pose is None:
            continue
        row = frame_lookup[pose.frame_index]
        column = sensor_lookup[pose.sensor_id]
        if not result.valid[row, column]:
            raise RuntimeError("geometry assistance attempted to create data in a source gap")
        endpoints[row, column] = (pose.lower_xy, pose.upper_xy)
        centers[row, column] = pose.center_xy
        orientation[row, column] = pose.orientation_rad
        valid[row, column] = True
        observation_source[row, column] = GeometryEvidenceLabel.ASSISTED
        if endpoint_observed is not None:
            endpoint_observed[row, column] = result.endpoint_observed[row, column]
    metadata["geometry_assistance"] |= {
        "accepted_frame_holder_count": int(np.count_nonzero(valid)),
        "rejected_or_missing_frame_holder_count": int(valid.size - np.count_nonzero(valid)),
    }
    primary = TrackingResult(
        backend_id=result.backend_id,
        sensor_ids=result.sensor_ids,
        frame_indices=result.frame_indices,
        timestamps_s=result.timestamps_s,
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=orientation,
        confidence=result.confidence,
        valid=valid,
        profile=profile,
        forward_backward_error_px=result.forward_backward_error_px,
        support_point_count=result.support_point_count,
        edge_length_ratio=result.edge_length_ratio,
        endpoint_observed=endpoint_observed,
        observation_source=observation_source,
        metadata=metadata,
    )
    return GeometryAssistedTracking(source=result, primary=primary, evidence=evidence)


def score_inter_holder_soft_priors(
    decisions: tuple[GeometryAssistanceDecision, ...],
    geometry_set: MeasuredGeometrySet2D,
    config: GeometryAssistanceConfig,
) -> tuple[SoftInterHolderPriorScore, ...]:
    """Score optional relations without moving or creating any holder pose."""

    if not config.enabled or not config.use_inter_holder_soft_prior:
        return ()
    nominal = geometry_set.nominal_inter_holder_pitch_mm
    tolerance = geometry_set.inter_holder_pitch_tolerance_mm
    if nominal is None or tolerance is None:
        raise ValueError("enabled inter-holder soft prior lacks measured pitch and tolerance")
    by_frame: dict[int, dict[str, AssistedHolderPose2D]] = defaultdict(dict)
    for decision in decisions:
        if decision.assisted is not None:
            by_frame[decision.assisted.frame_index][decision.assisted.sensor_id] = decision.assisted
    output: list[SoftInterHolderPriorScore] = []
    for frame, poses in sorted(by_frame.items()):
        for sensor_a, sensor_b in zip(
            geometry_set.sensor_ids[:-1], geometry_set.sensor_ids[1:], strict=True
        ):
            if sensor_a not in poses or sensor_b not in poses:
                continue
            pose_a, pose_b = poses[sensor_a], poses[sensor_b]
            pooled_scale = float(
                np.median((pose_a.local_scale_mm_per_px, pose_b.local_scale_mm_per_px))
            )
            observed = float(
                np.linalg.norm(np.subtract(pose_b.center_xy, pose_a.center_xy)) * pooled_scale
            )
            standardized = (observed - nominal) / tolerance
            output.append(
                SoftInterHolderPriorScore(
                    frame_index=frame,
                    sensor_a=sensor_a,
                    sensor_b=sensor_b,
                    observed_distance_mm=observed,
                    nominal_distance_mm=nominal,
                    standardized_residual=standardized,
                    weighted_penalty=config.inter_holder_soft_prior_weight * standardized**2,
                )
            )
    return tuple(output)


def _fit_unconstrained_edge(hypothesis: RawHolderGeometryHypothesis) -> UnconstrainedEdgeFit:
    if hypothesis.line_points_xy:
        points = np.asarray(hypothesis.line_points_xy, dtype=np.float64)
        center = np.mean(points, axis=0)
        _, singular_values, axes = np.linalg.svd(points - center, full_matrices=False)
        if singular_values[0] <= 1e-9:
            raise ValueError("raw line points do not identify a holder direction")
        tangent = axes[0]
        if hypothesis.edge_endpoints_xy is not None:
            endpoints = np.asarray(hypothesis.edge_endpoints_xy, dtype=np.float64)
            hint = endpoints[1] - endpoints[0]
            if float(np.dot(tangent, hint)) < 0.0:
                tangent = -tangent
            projections = (endpoints - center) @ tangent
            lower = center + projections[0] * tangent
            upper = center + projections[1] * tangent
            score_points = np.vstack((points, endpoints))
        else:
            if abs(tangent[1]) >= abs(tangent[0]):
                if tangent[1] > 0.0:  # image upper is smaller Y
                    tangent = -tangent
            elif tangent[0] < 0.0:
                tangent = -tangent
            projections = (points - center) @ tangent
            lower = center + float(np.min(projections)) * tangent
            upper = center + float(np.max(projections)) * tangent
            score_points = points
        normal = np.asarray((-tangent[1], tangent[0]))
        residual = (score_points - center) @ normal
        line_rms = float(np.sqrt(np.mean(np.square(residual))))
        return _edge_fit(lower, upper, line_rms=line_rms, source="total_least_squares_line")
    if hypothesis.edge_endpoints_xy is not None:
        return _fit_endpoint_pair(hypothesis.edge_endpoints_xy, source="raw_endpoint_pair")
    raise ValueError("raw silhouette alone does not identify a directed holder edge")


def _fit_endpoint_pair(
    endpoints: tuple[PointXY, PointXY],
    *,
    source: str,
) -> UnconstrainedEdgeFit:
    return _edge_fit(
        np.asarray(endpoints[0], dtype=np.float64),
        np.asarray(endpoints[1], dtype=np.float64),
        line_rms=0.0,
        source=source,
    )


def _edge_fit(
    lower: FloatArray,
    upper: FloatArray,
    *,
    line_rms: float,
    source: str,
) -> UnconstrainedEdgeFit:
    vector = upper - lower
    length = float(np.linalg.norm(vector))
    if length <= 1e-9:
        raise ValueError("fitted holder edge is degenerate")
    midpoint = (lower + upper) * 0.5
    return UnconstrainedEdgeFit(
        lower_xy=(float(lower[0]), float(lower[1])),
        upper_xy=(float(upper[0]), float(upper[1])),
        midpoint_xy=(float(midpoint[0]), float(midpoint[1])),
        orientation_rad=float(np.arctan2(vector[1], vector[0])),
        edge_length_px=length,
        line_rms_px=float(line_rms),
        fit_source=source,
    )


def _assisted_pose(
    hypothesis: RawHolderGeometryHypothesis,
    fit: UnconstrainedEdgeFit,
    geometry: MeasuredHolderGeometry2D,
    *,
    evidence_class: GeometryEvidenceLabel,
) -> AssistedHolderPose2D:
    pose = edge_to_pose(
        HolderEdge(
            sensor_id=hypothesis.sensor_id,
            lower_xy=fit.lower_xy,
            upper_xy=fit.upper_xy,
            frame_index=hypothesis.frame_index,
            confidence=hypothesis.confidence,
        ),
        geometry.profile(),
    )
    predicted = _predicted_silhouette(fit, geometry)
    return AssistedHolderPose2D(
        sensor_id=hypothesis.sensor_id,
        frame_index=hypothesis.frame_index,
        center_xy=pose.center_xy,
        lower_xy=fit.lower_xy,
        upper_xy=fit.upper_xy,
        orientation_rad=fit.orientation_rad,
        local_scale_mm_per_px=pose.scale_mm_per_px,
        predicted_silhouette_xy=predicted,
        evidence_class=str(evidence_class),
    )


def _predicted_silhouette(
    fit: UnconstrainedEdgeFit,
    geometry: MeasuredHolderGeometry2D,
) -> tuple[PointXY, ...]:
    if not geometry.silhouette_local_mm:
        return ()
    lower = np.asarray(fit.lower_xy, dtype=np.float64)
    upper = np.asarray(fit.upper_xy, dtype=np.float64)
    tangent = (upper - lower) / fit.edge_length_px
    left_normal = np.asarray((-tangent[1], tangent[0]))
    midpoint = (lower + upper) * 0.5
    px_per_mm = fit.edge_length_px / geometry.back_edge_height_mm
    output = []
    for parallel_mm, interior_normal_mm in geometry.silhouette_local_mm:
        point = midpoint + px_per_mm * (
            parallel_mm * tangent + geometry.facing_sign * interior_normal_mm * left_normal
        )
        output.append((float(point[0]), float(point[1])))
    return tuple(output)


def _silhouette_score(
    observed_xy: tuple[PointXY, ...],
    predicted_vertices_xy: tuple[PointXY, ...],
    *,
    samples_per_edge: int,
) -> tuple[float, float]:
    observed = np.asarray(observed_xy, dtype=np.float64)
    predicted = _sample_polygon(predicted_vertices_xy, samples_per_edge=samples_per_edge)
    distance = np.linalg.norm(observed[:, None, :] - predicted[None, :, :], axis=2)
    symmetric = np.concatenate((np.min(distance, axis=1), np.min(distance, axis=0)))
    return float(np.sqrt(np.mean(np.square(symmetric)))), float(np.quantile(symmetric, 0.95))


def _sample_polygon(vertices_xy: tuple[PointXY, ...], *, samples_per_edge: int) -> FloatArray:
    vertices = np.asarray(vertices_xy, dtype=np.float64)
    samples = []
    fractions = np.linspace(0.0, 1.0, samples_per_edge, endpoint=False)
    for start, stop in zip(vertices, np.roll(vertices, -1, axis=0), strict=True):
        samples.append(start[None, :] + fractions[:, None] * (stop - start)[None, :])
    return np.vstack(samples)


def _resolve_tracking_source_sha256(
    result: TrackingResult,
    explicit: str | None,
) -> str:
    candidates: list[object] = []
    if explicit is not None:
        if not isinstance(explicit, str) or not _SHA256.fullmatch(explicit):
            raise ValueError("explicit source-video SHA-256 is invalid")
        candidates.append(explicit)
    metadata = result.metadata
    for key in ("source_video_sha256", "source_sha256"):
        if key in metadata:
            candidates.append(metadata[key])
    preprocessing = metadata.get("tracker_input_preprocessing")
    if isinstance(preprocessing, dict) and "source_sha256" in preprocessing:
        candidates.append(preprocessing["source_sha256"])
    elif hasattr(preprocessing, "get"):
        nested = preprocessing.get("source_sha256")
        if nested is not None:
            candidates.append(nested)
    if any(not isinstance(candidate, str) or not _SHA256.fullmatch(candidate) for candidate in candidates):
        raise ValueError("tracking metadata contains an invalid source-video SHA-256")
    normalised = {str(candidate).lower() for candidate in candidates}
    if not normalised:
        raise ValueError(
            "post-tracking geometry assistance requires an exact source-video SHA-256"
        )
    if len(normalised) != 1:
        raise ValueError("explicit and tracking metadata source-video SHA-256 disagree")
    return next(iter(normalised))


def _copy_tracking_result(
    result: TrackingResult,
    *,
    backend_id: str,
    metadata: dict[str, Any],
) -> TrackingResult:
    return TrackingResult(
        backend_id=backend_id,
        sensor_ids=result.sensor_ids,
        frame_indices=result.frame_indices,
        timestamps_s=result.timestamps_s,
        endpoints_xy=result.endpoints_xy,
        centers_xy=result.centers_xy,
        orientation_rad=result.orientation_rad,
        confidence=result.confidence,
        valid=result.valid,
        profile=result.profile,
        forward_backward_error_px=result.forward_backward_error_px,
        support_point_count=result.support_point_count,
        edge_length_ratio=result.edge_length_ratio,
        endpoint_observed=result.endpoint_observed,
        observation_source=result.observation_source,
        smoothed_endpoints_xy=result.smoothed_endpoints_xy,
        smoothed_centers_xy=result.smoothed_centers_xy,
        smoothed_orientation_rad=result.smoothed_orientation_rad,
        metadata=metadata,
    )


def _points_json(points: tuple[PointXY, ...] | None) -> list[list[float]] | None:
    if points is None:
        return None
    return [[float(x), float(y)] for x, y in points]


__all__ = [
    "AssistedHolderPose2D",
    "GeometryAssistanceBatch",
    "GeometryAssistanceConfig",
    "GeometryAssistanceDecision",
    "GeometryAssistedTracking",
    "GeometryEvidenceLabel",
    "GeometryFitScores",
    "MeasuredGeometrySet2D",
    "MeasuredHolderGeometry2D",
    "MissingGeometryMeasurement",
    "RawHolderGeometryHypothesis",
    "RejectedGeometryHypothesis",
    "SoftInterHolderPriorScore",
    "UnconstrainedEdgeFit",
    "assist_geometry_batch",
    "assist_holder_hypothesis",
    "apply_measured_geometry_assistance",
    "score_inter_holder_soft_priors",
]
