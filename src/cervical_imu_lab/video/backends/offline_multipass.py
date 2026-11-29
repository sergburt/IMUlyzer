"""Offline, evidence-preserving multipass KLT/ECC tracking.

This module is deliberately additive.  It reuses Advanced KLT's directional
observation, bounded fusion, and gap-preserving smoothing primitives without
changing the existing KLT or Advanced KLT backends.  The public result keeps
forward, reverse, fused, and smoothed representations independently available.

Directional disagreement is missing data.  Reacquisition candidates are an
auditable review queue containing only directly observed directional poses plus
an explicit null hypothesis; they are never inserted into the fused trajectory.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Any, Literal, cast

import cv2
import numpy as np

from cervical_imu_lab.video.backends.advanced_klt import (
    AdvancedKLTConfig,
    AdvancedKLTTracker,
    _DirectionalPass,
)
from cervical_imu_lab.video.backends.base import TrackingBackend, TrackingConfig
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult

BACKEND_ID = "offline_multipass_klt_ecc"
RepresentationName = Literal["forward", "reverse", "fused", "smoothed"]


def _readonly_array(value: Any, *, dtype: Any, ndim: int, label: str) -> np.ndarray:
    array = np.asarray(value, dtype=dtype).copy()
    if array.ndim != ndim:
        raise ValueError(f"{label} must have {ndim} dimensions")
    array.setflags(write=False)
    return array


def _freeze_metadata(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): _freeze_metadata(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_metadata(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_metadata(item) for item in value)
    if isinstance(value, np.ndarray):
        output = value.copy()
        output.setflags(write=False)
        return output
    return value


def _scaled_int(value: int, factor: float, *, minimum: int = 1, odd: bool = False) -> int:
    scaled = max(minimum, int(round(float(value) * factor)))
    if odd and scaled % 2 == 0:
        scaled += 1
    return scaled


@dataclass(frozen=True, slots=True)
class HolderScalePolicy:
    """Resolution scaling relative to one explicit algorithm calibration size.

    ``reference_edge_length_px`` is not physical calibration.  It declares the
    median holder-edge size for which the supplied pixel thresholds were tuned.
    """

    enabled: bool = True
    reference_edge_length_px: float = 30.0
    minimum_scale: float = 0.50
    maximum_scale: float = 4.00

    def __post_init__(self) -> None:
        values = np.asarray(
            (self.reference_edge_length_px, self.minimum_scale, self.maximum_scale),
            dtype=np.float64,
        )
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError("holder-size scaling values must be positive and finite")
        if self.minimum_scale > self.maximum_scale:
            raise ValueError("holder-size scaling bounds must be ordered")


@dataclass(frozen=True, slots=True)
class ScaledAdvancedConfig:
    """One Advanced KLT configuration and its explicit scaling audit."""

    config: AdvancedKLTConfig
    observed_median_edge_px: float
    raw_scale_factor: float
    applied_scale_factor: float
    scaled_fields: tuple[str, ...]
    unchanged_fields: tuple[str, ...]

    def metadata(self) -> dict[str, Any]:
        return {
            "observed_median_edge_px": self.observed_median_edge_px,
            "raw_scale_factor": self.raw_scale_factor,
            "applied_scale_factor": self.applied_scale_factor,
            "scaled_fields": self.scaled_fields,
            "unchanged_fields": self.unchanged_fields,
            "scaled_configuration": asdict(self.config),
            "scale_is_resolution_parameterisation_not_metric_calibration": True,
        }


def scale_advanced_config_for_holder_size(
    initial_edges: Sequence[HolderEdge],
    base: AdvancedKLTConfig,
    policy: HolderScalePolicy,
) -> ScaledAdvancedConfig:
    """Scale only declared image-distance parameters from observed holder size."""

    edges = tuple(initial_edges)
    if not edges:
        raise ValueError("holder-size scaling requires at least one mapped edge")
    lengths = np.asarray([edge.length_px for edge in edges], dtype=np.float64)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0.0):
        raise ValueError("mapped holder edges must have positive finite pixel lengths")
    observed = float(np.median(lengths))
    raw_factor = observed / policy.reference_edge_length_px
    factor = float(np.clip(raw_factor, policy.minimum_scale, policy.maximum_scale))
    if not policy.enabled:
        factor = 1.0

    klt = base.klt
    scaled_klt = replace(
        klt,
        window_size_px=_scaled_int(klt.window_size_px, factor, minimum=5, odd=True),
        maximum_forward_backward_px=klt.maximum_forward_backward_px * factor,
        support_search_radius_px=_scaled_int(klt.support_search_radius_px, factor),
        support_back_margin_px=_scaled_int(klt.support_back_margin_px, factor, minimum=0),
        support_minimum_distance_px=klt.support_minimum_distance_px * factor,
        support_cross_holder_exclusion_px=klt.support_cross_holder_exclusion_px * factor,
        ransac_reprojection_px=klt.ransac_reprojection_px * factor,
        maximum_frame_displacement_px=klt.maximum_frame_displacement_px * factor,
        maximum_reference_correction_px=klt.maximum_reference_correction_px * factor,
        edge_refinement_search_radius_px=_scaled_int(
            klt.edge_refinement_search_radius_px, factor
        ),
        maximum_edge_refinement_shift_px=klt.maximum_edge_refinement_shift_px * factor,
    )
    scaled = replace(
        base,
        klt=scaled_klt,
        ecc_body_depth_px=_scaled_int(base.ecc_body_depth_px, factor),
        ecc_back_margin_px=_scaled_int(base.ecc_back_margin_px, factor),
        ecc_along_margin_px=_scaled_int(base.ecc_along_margin_px, factor),
        ecc_mask_dilation_px=_scaled_int(base.ecc_mask_dilation_px, factor),
        ecc_identity_guard_px=base.ecc_identity_guard_px * factor,
        ecc_minimum_patch_radius_px=_scaled_int(base.ecc_minimum_patch_radius_px, factor),
        ecc_maximum_endpoint_shift_px=base.ecc_maximum_endpoint_shift_px * factor,
        fusion_maximum_endpoint_disagreement_px=(
            base.fusion_maximum_endpoint_disagreement_px * factor
        ),
    )
    scaled_fields = (
        "klt.window_size_px",
        "klt.maximum_forward_backward_px",
        "klt.support_search_radius_px",
        "klt.support_back_margin_px",
        "klt.support_minimum_distance_px",
        "klt.support_cross_holder_exclusion_px",
        "klt.ransac_reprojection_px",
        "klt.maximum_frame_displacement_px",
        "klt.maximum_reference_correction_px",
        "klt.edge_refinement_search_radius_px",
        "klt.maximum_edge_refinement_shift_px",
        "ecc_body_depth_px",
        "ecc_back_margin_px",
        "ecc_along_margin_px",
        "ecc_mask_dilation_px",
        "ecc_identity_guard_px",
        "ecc_minimum_patch_radius_px",
        "ecc_maximum_endpoint_shift_px",
        "fusion_maximum_endpoint_disagreement_px",
    )
    unchanged_fields = (
        "pyramid_levels",
        "maximum_iterations",
        "photometric_and_eigenvalue_thresholds",
        "edge_length_ratios",
        "consensus_fractions",
        "ECC_correlation_scale_angle_and_anisotropy_limits",
        "temporal_and_anchor_decay_parameters",
    )
    return ScaledAdvancedConfig(
        config=scaled,
        observed_median_edge_px=observed,
        raw_scale_factor=raw_factor,
        applied_scale_factor=factor,
        scaled_fields=scaled_fields,
        unchanged_fields=unchanged_fields,
    )


@dataclass(frozen=True, slots=True)
class OfflineMultipassConfig:
    """Settings unique to the offline evidence and review layer."""

    advanced: AdvancedKLTConfig = field(default_factory=AdvancedKLTConfig)
    holder_scale: HolderScalePolicy = field(default_factory=HolderScalePolicy)
    enable_temporal_smoothing: bool = True
    reacquisition_top_k: int = 3
    reacquisition_null_score: float = 0.65
    record_high_confidence_template_proposals: bool = True
    template_update_minimum_confidence: float = 0.95
    template_update_maximum_disagreement_fraction: float = 0.50
    template_update_minimum_interval_frames: int = 30
    template_update_minimum_image_quality: float = 0.35
    template_update_maximum_boundary_clipping_fraction: float = 0.05

    def __post_init__(self) -> None:
        if self.reacquisition_top_k < 1:
            raise ValueError("reacquisition top-K must be positive")
        if not 0.0 <= self.reacquisition_null_score <= 1.0:
            raise ValueError("reacquisition null score must lie in [0, 1]")
        if not 0.0 <= self.template_update_minimum_confidence <= 1.0:
            raise ValueError("template-update confidence must lie in [0, 1]")
        fraction = self.template_update_maximum_disagreement_fraction
        if not np.isfinite(fraction) or not 0.0 < fraction <= 1.0:
            raise ValueError("template-update disagreement fraction must lie in (0, 1]")
        if self.template_update_minimum_interval_frames < 1:
            raise ValueError("template-update interval must be positive")
        if not 0.0 <= self.template_update_minimum_image_quality <= 1.0:
            raise ValueError("template-update image quality must lie in [0, 1]")
        if not 0.0 <= self.template_update_maximum_boundary_clipping_fraction <= 1.0:
            raise ValueError("template-update boundary clipping must lie in [0, 1]")

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.offline_multipass_config.v1",
            **asdict(self),
            "offline_primary": True,
            "missing_data_filled": False,
            "imu_used_for_selection": False,
        }

    @property
    def configuration_sha256(self) -> str:
        encoded = json.dumps(
            self.canonical_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class HolderQualityMaps:
    """PTS-aligned per-holder diagnostics; these are not accuracy estimates."""

    sensor_ids: tuple[str, ...]
    frame_indices: np.ndarray
    source_pts: np.ndarray
    forward_valid: np.ndarray
    reverse_valid: np.ndarray
    fused_valid: np.ndarray
    forward_confidence: np.ndarray
    reverse_confidence: np.ndarray
    fused_confidence: np.ndarray
    forward_anchor_frame: np.ndarray
    reverse_anchor_frame: np.ndarray
    forward_backward_error_px: np.ndarray
    support_point_count: np.ndarray
    edge_length_residual: np.ndarray
    directional_disagreement_px: np.ndarray
    endpoint_observed_count: np.ndarray
    texture_quality: np.ndarray
    edge_strength_quality: np.ndarray
    blur_quality: np.ndarray
    saturation_quality: np.ndarray
    visibility_evidence_score: np.ndarray
    boundary_clipping_fraction: np.ndarray
    diagnostic_quality_score: np.ndarray

    def __post_init__(self) -> None:
        sensors = tuple(str(value) for value in self.sensor_ids)
        if not sensors or len(sensors) != len(set(sensors)):
            raise ValueError("quality maps require unique sensor identifiers")
        frames = _readonly_array(
            self.frame_indices, dtype=np.int64, ndim=1, label="quality-map frames"
        )
        pts = _readonly_array(self.source_pts, dtype=np.int64, ndim=1, label="quality-map PTS")
        if frames.shape != pts.shape:
            raise ValueError("quality-map frames and PTS must align")
        shape = (len(frames), len(sensors))
        bool_names = ("forward_valid", "reverse_valid", "fused_valid")
        int_names = (
            "forward_anchor_frame",
            "reverse_anchor_frame",
            "support_point_count",
            "endpoint_observed_count",
        )
        float_names = (
            "forward_confidence",
            "reverse_confidence",
            "fused_confidence",
            "forward_backward_error_px",
            "edge_length_residual",
            "directional_disagreement_px",
            "texture_quality",
            "edge_strength_quality",
            "blur_quality",
            "saturation_quality",
            "visibility_evidence_score",
            "boundary_clipping_fraction",
            "diagnostic_quality_score",
        )
        object.__setattr__(self, "sensor_ids", sensors)
        object.__setattr__(self, "frame_indices", frames)
        object.__setattr__(self, "source_pts", pts)
        for name in bool_names:
            array = _readonly_array(getattr(self, name), dtype=np.bool_, ndim=2, label=name)
            if array.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            object.__setattr__(self, name, array)
        for name in int_names:
            array = _readonly_array(getattr(self, name), dtype=np.int64, ndim=2, label=name)
            if array.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            object.__setattr__(self, name, array)
        for name in float_names:
            array = _readonly_array(getattr(self, name), dtype=np.float64, ndim=2, label=name)
            if array.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            object.__setattr__(self, name, array)
        score = self.diagnostic_quality_score
        if not np.isfinite(score).all() or np.any((score < 0.0) | (score > 1.0)):
            raise ValueError("diagnostic quality scores must be finite and lie in [0, 1]")

    def numeric_maps(self) -> dict[str, np.ndarray]:
        """Return independent numeric copies suitable for export."""

        return {
            name: np.asarray(getattr(self, name)).copy()
            for name in (
                "frame_indices",
                "source_pts",
                "forward_valid",
                "reverse_valid",
                "fused_valid",
                "forward_confidence",
                "reverse_confidence",
                "fused_confidence",
                "forward_anchor_frame",
                "reverse_anchor_frame",
                "forward_backward_error_px",
                "support_point_count",
                "edge_length_residual",
                "directional_disagreement_px",
                "endpoint_observed_count",
                "texture_quality",
                "edge_strength_quality",
                "blur_quality",
                "saturation_quality",
                "visibility_evidence_score",
                "boundary_clipping_fraction",
                "diagnostic_quality_score",
            )
        }


@dataclass(frozen=True, slots=True, eq=False)
class ReacquisitionCandidate:
    """One directly observed directional pose offered for human review."""

    candidate_id: str
    branch: Literal["forward", "reverse"]
    frame_index: int
    source_pts: int
    timestamp_s: float
    sensor_id: str
    endpoints_xy: np.ndarray
    confidence: float
    quality_score: float
    observation_source: str
    anchor_frame: int
    rank: int = 0
    score_components: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        endpoints = _readonly_array(
            self.endpoints_xy, dtype=np.float64, ndim=2, label="candidate endpoints"
        )
        if endpoints.shape != (2, 2) or not np.isfinite(endpoints).all():
            raise ValueError("reacquisition candidate must contain two finite endpoints")
        if not self.sensor_id.strip() or not self.candidate_id.strip():
            raise ValueError("reacquisition candidate identity is required")
        if self.frame_index < 0 or not np.isfinite(self.timestamp_s):
            raise ValueError("reacquisition candidate frame/time is invalid")
        if not 0.0 <= self.confidence <= 1.0 or not 0.0 <= self.quality_score <= 1.0:
            raise ValueError("reacquisition scores must lie in [0, 1]")
        if self.rank < 0:
            raise ValueError("candidate rank cannot be negative")
        components = {
            str(name): float(value) for name, value in self.score_components.items()
        }
        if not np.isfinite(tuple(components.values())).all():
            raise ValueError("candidate score components must be finite")
        object.__setattr__(self, "endpoints_xy", endpoints)
        object.__setattr__(self, "score_components", MappingProxyType(components))


@dataclass(frozen=True, slots=True)
class NullReacquisitionHypothesis:
    """Explicit option that no candidate is a defensible observation."""

    reason: str
    score: float = 0.65
    rank: int = 1
    selected_pending_review: bool = True
    retained_as_missing: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.score <= 1.0 or self.rank < 1:
            raise ValueError("null reacquisition score/rank is invalid")
        if not self.selected_pending_review or not self.retained_as_missing:
            raise ValueError("null hypothesis must remain selected and missing pending review")


@dataclass(frozen=True, slots=True)
class ReacquisitionHypothesisSet:
    """Ranked observed candidates plus a mandatory null; never auto-applied."""

    frame_index: int
    source_pts: int
    timestamp_s: float
    sensor_id: str
    missing_reason: str
    candidates: tuple[ReacquisitionCandidate, ...]
    null_hypothesis: NullReacquisitionHypothesis
    selected_candidate_id: str | None = None
    automatic_selection_applied: bool = False

    def __post_init__(self) -> None:
        candidates = tuple(self.candidates)
        if self.selected_candidate_id is not None or self.automatic_selection_applied:
            raise ValueError("offline reacquisition hypotheses cannot be auto-selected")
        if not self.null_hypothesis.retained_as_missing:
            raise ValueError("the null reacquisition hypothesis must retain missingness")
        if any(candidate.sensor_id != self.sensor_id for candidate in candidates):
            raise ValueError("reacquisition candidates must match their holder hypothesis")
        ranks = [candidate.quality_score for candidate in candidates]
        if ranks != sorted(ranks, reverse=True):
            raise ValueError("reacquisition candidates must be sorted by descending quality")
        object.__setattr__(self, "candidates", candidates)


@dataclass(frozen=True, slots=True)
class TemplateUpdateRecord:
    """Audit record; only reviewed anchors affect the current tracking pass."""

    frame_index: int
    source_pts: int
    timestamp_s: float
    sensor_id: str
    evidence_kind: Literal["investigator_reviewed", "high_confidence_proposal"]
    status: Literal["applied_reviewed_anchor", "eligible_not_applied"]
    confidence: float
    affects_current_tracking: bool
    reason: str
    template_sha256: str

    def __post_init__(self) -> None:
        if self.frame_index < 0 or not self.sensor_id.strip() or not np.isfinite(self.timestamp_s):
            raise ValueError("template-update record identity/frame/time is invalid")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("template-update confidence must lie in [0, 1]")
        if len(self.template_sha256) != 64 or any(
            value not in "0123456789abcdef" for value in self.template_sha256
        ):
            raise ValueError("template-update record requires an exact SHA-256")
        reviewed = self.evidence_kind == "investigator_reviewed"
        if reviewed != self.affects_current_tracking:
            raise ValueError("only investigator-reviewed anchors may affect current tracking")


@dataclass(frozen=True, slots=True, eq=False)
class OfflineMultipassResult:
    """Four explicit representations plus numeric quality and audit evidence."""

    source_pts: np.ndarray
    forward: TrackingResult
    reverse: TrackingResult
    fused: TrackingResult
    smoothed: TrackingResult | None
    quality_maps: HolderQualityMaps
    reacquisition_hypotheses: tuple[ReacquisitionHypothesisSet, ...]
    template_updates: tuple[TemplateUpdateRecord, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pts = _readonly_array(self.source_pts, dtype=np.int64, ndim=1, label="source PTS")
        if len(pts) > 1 and np.any(np.diff(pts) <= 0):
            raise ValueError("source presentation timestamps must be strictly increasing")
        references = (self.forward, self.reverse, self.fused)
        if self.smoothed is not None:
            references = (*references, self.smoothed)
        expected = self.fused
        if pts.shape != expected.frame_indices.shape:
            raise ValueError("source PTS must align exactly with tracking frames")
        for result in references:
            if result.sensor_ids != expected.sensor_ids:
                raise ValueError("multipass representations use different holder identities")
            if not np.array_equal(result.frame_indices, expected.frame_indices):
                raise ValueError("multipass representations use different source frames")
            if not np.array_equal(result.timestamps_s, expected.timestamps_s):
                raise ValueError("multipass representations use different presentation times")
            if result.profile != expected.profile:
                raise ValueError("multipass representations use different holder geometry")
        if not np.array_equal(self.quality_maps.frame_indices, expected.frame_indices):
            raise ValueError("quality maps do not align with tracking frames")
        if not np.array_equal(self.quality_maps.source_pts, pts):
            raise ValueError("quality maps do not align with source PTS")
        if self.quality_maps.sensor_ids != expected.sensor_ids:
            raise ValueError("quality maps use different holder identities")
        hypotheses = tuple(self.reacquisition_hypotheses)
        templates = tuple(self.template_updates)
        frame_to_row = {int(frame): row for row, frame in enumerate(expected.frame_indices)}
        for hypothesis in hypotheses:
            row = frame_to_row.get(hypothesis.frame_index)
            if row is None or hypothesis.sensor_id not in expected.sensor_ids:
                raise ValueError("reacquisition hypothesis lies outside its tracking result")
            if hypothesis.source_pts != int(pts[row]) or not np.isclose(
                hypothesis.timestamp_s,
                expected.timestamps_s[row],
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError("reacquisition hypothesis does not preserve source PTS/time")
        for update in templates:
            row = frame_to_row.get(update.frame_index)
            if row is None or update.sensor_id not in expected.sensor_ids:
                raise ValueError("template-update record lies outside its tracking result")
            if update.source_pts != int(pts[row]) or not np.isclose(
                update.timestamp_s,
                expected.timestamps_s[row],
                rtol=0.0,
                atol=1e-12,
            ):
                raise ValueError("template-update record does not preserve source PTS/time")
        object.__setattr__(self, "source_pts", pts)
        object.__setattr__(self, "reacquisition_hypotheses", hypotheses)
        object.__setattr__(self, "template_updates", templates)
        object.__setattr__(self, "metadata", _freeze_metadata(self.metadata))

    def available_representations(self) -> tuple[RepresentationName, ...]:
        values: list[RepresentationName] = ["forward", "reverse", "fused"]
        if self.smoothed is not None:
            values.append("smoothed")
        return tuple(values)

    def representation(self, name: RepresentationName | str) -> TrackingResult:
        """Return a stable TrackingResult view for UI, export, or comparison."""

        if name not in {"forward", "reverse", "fused", "smoothed"}:
            raise KeyError(f"unknown offline multipass representation: {name}")
        value = getattr(self, str(name))
        if value is None:
            raise ValueError(f"offline multipass representation {name!r} was not computed")
        return cast(TrackingResult, value)

    def numeric_representation(self, name: RepresentationName | str) -> dict[str, np.ndarray]:
        """Return PTS-aligned numeric copies; large arrays are not hidden in metadata."""

        result = self.representation(name)
        payload = {
            "frame_indices": result.frame_indices.copy(),
            "timestamps_s": result.timestamps_s.copy(),
            "source_pts": self.source_pts.copy(),
            "endpoints_xy": result.endpoints_xy.copy(),
            "centers_xy": result.centers_xy.copy(),
            "orientation_rad": result.orientation_rad.copy(),
            "confidence": result.confidence.copy(),
            "valid": result.valid.copy(),
            "missing": np.logical_not(result.valid),
        }
        for name_ in (
            "forward_backward_error_px",
            "support_point_count",
            "edge_length_ratio",
            "endpoint_observed",
            "observation_source",
        ):
            value = getattr(result, name_)
            if value is not None:
                payload[name_] = np.asarray(value).copy()
        if name == "forward":
            payload["anchor_frame"] = self.quality_maps.forward_anchor_frame.copy()
        elif name == "reverse":
            payload["anchor_frame"] = self.quality_maps.reverse_anchor_frame.copy()
        return payload


EngineFactory = Callable[[AdvancedKLTConfig, HolderGeometryProfile], AdvancedKLTTracker]


class OfflineMultipassKLTECCTracker(TrackingBackend):
    """Recorded-video, full-sequence multipass KLT/ECC evidence backend."""

    backend_id = BACKEND_ID
    display_name = "Offline Multipass KLT/ECC"

    def __init__(
        self,
        config: OfflineMultipassConfig | AdvancedKLTConfig | TrackingConfig | None = None,
        *,
        profile: HolderGeometryProfile | None = None,
        engine_factory: EngineFactory | None = None,
    ) -> None:
        if isinstance(config, OfflineMultipassConfig):
            self.config = config
        elif isinstance(config, AdvancedKLTConfig):
            self.config = OfflineMultipassConfig(advanced=config)
        elif isinstance(config, TrackingConfig):
            self.config = OfflineMultipassConfig(advanced=AdvancedKLTConfig(klt=config))
        elif config is None:
            self.config = OfflineMultipassConfig()
        else:
            raise TypeError("offline multipass config is invalid")
        self.profile = profile
        self._engine_factory = engine_factory or self._default_engine_factory

    @staticmethod
    def _default_engine_factory(
        config: AdvancedKLTConfig,
        profile: HolderGeometryProfile,
    ) -> AdvancedKLTTracker:
        return AdvancedKLTTracker(config, profile=profile)

    def track(
        self,
        frames: Iterable[np.ndarray | Any],
        initial_edges: Sequence[HolderEdge],
        profile: HolderGeometryProfile | None = None,
        *,
        frame_indices: Sequence[int] | None = None,
        timestamps_s: Sequence[float] | None = None,
        progress: Callable[[int, int | None], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> TrackingResult:
        del frames, initial_edges, profile, frame_indices, timestamps_s, progress, cancelled
        raise RuntimeError(
            "Offline Multipass KLT/ECC requires a seekable recorded-video reader; "
            "call track_video(...) and select its fused or other explicit representation"
        )

    def track_video(
        self,
        reader: Any,
        initial_edges: Sequence[HolderEdge],
        profile: HolderGeometryProfile | None = None,
        *,
        start_frame: int = 0,
        stop_frame: int | None = None,
        reviewed_keyframes: Mapping[int, Sequence[HolderEdge]] | None = None,
        progress: Callable[..., None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> OfflineMultipassResult:
        """Run complete forward and reverse passes over one immutable interval."""

        selected_profile = profile or self.profile
        if selected_profile is None:
            raise ValueError("Offline Multipass KLT/ECC requires a holder geometry profile")
        start = int(start_frame)
        stop = int(reader.frame_count - 1 if stop_frame is None else stop_frame)
        frame_count = int(reader.frame_count)
        if start < 0 or stop < start or stop >= frame_count:
            raise ValueError(
                f"offline multipass range [{start}, {stop}] lies outside [0, {frame_count - 1}]"
            )
        edges = tuple(initial_edges)
        if not edges:
            raise ValueError("offline multipass tracking requires mapped initial holder edges")
        sensor_ids = tuple(edge.sensor_id for edge in edges)
        if len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("initial offline multipass holder identities must be unique")
        if not set(sensor_ids).issubset(selected_profile.sensor_ids):
            raise ValueError("initial holders must be declared by the geometry profile")
        if any(edge.frame_index != start for edge in edges):
            raise ValueError("all initial holder edges must be mapped on start_frame")

        scaled = scale_advanced_config_for_holder_size(
            edges, self.config.advanced, self.config.holder_scale
        )
        engine = self._engine_factory(scaled.config, selected_profile)
        anchors = engine._validated_anchors(edges, reviewed_keyframes, start, stop)
        frame_indices = np.arange(start, stop + 1, dtype=np.int64)
        timestamps = np.asarray(reader.timestamps()[start : stop + 1], dtype=np.float64)
        if timestamps.shape != frame_indices.shape or not np.isfinite(timestamps).all():
            raise ValueError("seekable video reader did not provide interval presentation times")
        if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0.0):
            raise ValueError("video presentation timestamps must be strictly increasing")
        source_pts = self._source_pts(reader, start, stop)

        self._report(progress, 0.0, "Offline multipass forward observations")
        forward_pass = engine._directional_pass(
            reader,
            sensor_ids,
            anchors,
            selected_profile,
            start,
            stop,
            direction=1,
            progress=progress,
            progress_start=0.0,
            progress_span=0.42,
            cancelled=cancelled,
        )
        reverse_anchors, reverse_seed_sources = self._reverse_seed_anchors(
            anchors,
            forward_pass,
            sensor_ids,
            start,
            stop,
        )
        self._report(progress, 0.42, "Offline multipass reverse observations")
        reverse_pass = engine._directional_pass(
            reader,
            sensor_ids,
            reverse_anchors,
            selected_profile,
            start,
            stop,
            direction=-1,
            progress=progress,
            progress_start=0.42,
            progress_span=0.42,
            cancelled=cancelled,
        )
        self._report(progress, 0.84, "Offline multipass bounded fusion")
        fused_arrays = engine._fuse_directional_passes(
            forward_pass,
            reverse_pass,
            sensor_ids,
            anchors,
            edges,
            start,
            stop,
        )
        reviewed_mask = engine._reviewed_mask(sensor_ids, anchors, start, stop)
        smoothed_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None
        if self.config.enable_temporal_smoothing:
            smoothed_arrays = engine._temporally_smooth(
                fused_arrays["endpoints_xy"],
                fused_arrays["valid"],
                fused_arrays["confidence"],
                frame_indices,
                timestamps,
                reviewed_mask,
                selected_profile,
            )
        else:
            smoothed_arrays = None

        forward_result = self._directional_result(
            forward_pass,
            "forward",
            sensor_ids,
            frame_indices,
            timestamps,
            selected_profile,
            scaled,
        )
        reverse_result = self._directional_result(
            reverse_pass,
            "reverse",
            sensor_ids,
            frame_indices,
            timestamps,
            selected_profile,
            scaled,
        )
        reverse_result = replace(
            reverse_result,
            metadata=dict(reverse_result.metadata)
            | {
                "reverse_seed_source_per_holder": reverse_seed_sources,
                "forward_derived_reverse_is_dependent_evidence": any(
                    item["source"] == "forward_derived" for item in reverse_seed_sources.values()
                ),
                "reverse_agreement_is_not_an_independent_accuracy_vote": True,
            },
        )
        fused_result = self._fused_result(
            fused_arrays,
            sensor_ids,
            frame_indices,
            timestamps,
            selected_profile,
            scaled,
            anchors,
            forward_pass,
            reverse_pass,
            smoothed_arrays,
            cancelled,
        )
        smoothed_result = (
            fused_result.temporally_smoothed_view() if smoothed_arrays is not None else None
        )
        quality_maps = self._quality_maps(
            reader,
            forward_pass,
            reverse_pass,
            fused_result,
            frame_indices,
            source_pts,
            scaled.config,
            cancelled=cancelled,
        )
        reacquisition = self._reacquisition_hypotheses(
            forward_pass,
            reverse_pass,
            fused_result,
            quality_maps,
            source_pts,
            scaled.config,
            top_k=self.config.reacquisition_top_k,
            null_score=self.config.reacquisition_null_score,
        )
        template_updates = self._template_updates(
            anchors,
            fused_result,
            quality_maps,
            source_pts,
            scaled.config,
        )
        low_quality_review = fused_result.valid & (
            quality_maps.diagnostic_quality_score < 0.25
        )
        metadata = {
            "implementation_version": "offline_multipass_klt_ecc_v1",
            "backend_id": self.backend_id,
            "engine_backend": engine.backend_id,
            "configuration": self.config.canonical_payload(),
            "configuration_sha256": self.config.configuration_sha256,
            "offline_full_sequence": True,
            "predictive_backend_nature_rewritten": False,
            "holder_scale": scaled.metadata(),
            "representations": {
                "forward": "direct directional observation pass",
                "reverse": "direct reverse directional observation pass",
                "fused": "bounded bidirectional fusion; disagreement is missing",
                "smoothed": (
                    "derived contiguous-valid-run smoothing" if smoothed_result is not None else "disabled"
                ),
            },
            "fusion": dict(fused_arrays["metadata"]),
            "smoothing": (
                dict(smoothed_arrays[3]) if smoothed_arrays is not None else {"computed": False}
            ),
            "missing_data_policy": {
                "directional_disagreement_becomes_missing": True,
                "interpolation_across_gaps": False,
                "automatic_reacquisition_applied": False,
                "null_hypothesis_retained": True,
            },
            "template_update_policy": {
                "reviewed_anchors_applied": True,
                "high_confidence_proposals_recorded_only": (
                    self.config.record_high_confidence_template_proposals
                ),
                "unreviewed_template_updates_applied": False,
            },
            "source_pts_preserved": True,
            "reverse_seed_source_per_holder": reverse_seed_sources,
            "forward_derived_reverse_is_dependent_evidence": any(
                item["source"] == "forward_derived" for item in reverse_seed_sources.values()
            ),
            "directional_agreement_is_review_evidence_not_accuracy": True,
            "quality_summary": {
                "maps": (
                    "texture_quality",
                    "edge_strength_quality",
                    "blur_quality",
                    "saturation_quality",
                    "visibility_evidence_score",
                    "boundary_clipping_fraction",
                ),
                "low_quality_review_count": int(np.count_nonzero(low_quality_review)),
                "missing_or_reacquisition_review_count": len(reacquisition),
                "review_required_count": int(np.count_nonzero(low_quality_review))
                + len(reacquisition),
                "quality_is_diagnostic_not_accuracy": True,
            },
            "reacquisition_hypotheses": {
                "set_count": len(reacquisition),
                "explicit_null_per_set": True,
                "automatic_selection_applied": False,
            },
            "source_frame_and_pts_count": len(source_pts),
            "raw_evidence_preserved": True,
            "cancelled": engine._is_cancelled(cancelled),
        }
        self._report(progress, 1.0, "Offline multipass complete")
        return OfflineMultipassResult(
            source_pts=source_pts,
            forward=forward_result,
            reverse=reverse_result,
            fused=fused_result,
            smoothed=smoothed_result,
            quality_maps=quality_maps,
            reacquisition_hypotheses=reacquisition,
            template_updates=template_updates,
            metadata=metadata,
        )

    @staticmethod
    def _reverse_seed_anchors(
        reviewed_anchors: Mapping[int, tuple[HolderEdge, ...]],
        forward: _DirectionalPass,
        sensor_ids: tuple[str, ...],
        start: int,
        stop: int,
    ) -> tuple[dict[int, tuple[HolderEdge, ...]], dict[str, dict[str, Any]]]:
        """Build reverse seeds without claiming forward-derived seeds are independent evidence."""

        by_frame: dict[int, list[HolderEdge]] = {
            int(frame): list(edges) for frame, edges in reviewed_anchors.items()
        }
        reviewed_by_sensor = {
            sensor_id: max(
                frame
                for frame, edges in reviewed_anchors.items()
                if any(edge.sensor_id == sensor_id for edge in edges)
            )
            for sensor_id in sensor_ids
        }
        provenance: dict[str, dict[str, Any]] = {}
        for column, sensor_id in enumerate(sensor_ids):
            reviewed_frame = int(reviewed_by_sensor[sensor_id])
            valid_rows = np.flatnonzero(forward.valid[:, column])
            derived_frame = (
                int(start + valid_rows[-1]) if valid_rows.size else reviewed_frame
            )
            if derived_frame > reviewed_frame:
                row = derived_frame - start
                points = np.asarray(forward.endpoints_xy[row, column], dtype=np.float64)
                edge = HolderEdge(
                    sensor_id=sensor_id,
                    lower_xy=tuple(points[0]),
                    upper_xy=tuple(points[1]),
                    frame_index=derived_frame,
                    visible=True,
                    confidence=float(forward.confidence[row, column]),
                )
                by_frame.setdefault(derived_frame, []).append(edge)
                provenance[sensor_id] = {
                    "source": "forward_derived",
                    "frame_index": derived_frame,
                    "dependent_on_forward_pass": True,
                    "independent_confirmation": False,
                }
            else:
                provenance[sensor_id] = {
                    "source": "reviewed",
                    "frame_index": reviewed_frame,
                    "dependent_on_forward_pass": False,
                    "independent_confirmation": False,
                }
        anchors = {
            frame: tuple(sorted(edges, key=lambda item: sensor_ids.index(item.sensor_id)))
            for frame, edges in sorted(by_frame.items())
            if start <= frame <= stop
        }
        return anchors, provenance

    def _directional_result(
        self,
        directional: _DirectionalPass,
        branch: Literal["forward", "reverse"],
        sensor_ids: tuple[str, ...],
        frame_indices: np.ndarray,
        timestamps: np.ndarray,
        profile: HolderGeometryProfile,
        scaled: ScaledAdvancedConfig,
    ) -> TrackingResult:
        centers, orientation = AdvancedKLTTracker._poses_from_endpoints(
            directional.endpoints_xy, directional.valid, profile
        )
        metadata = {
            "implementation_version": "offline_multipass_klt_ecc_v1",
            "backend_id": self.backend_id,
            "selected_representation": branch,
            "directional_observations": directional.metadata,
            "holder_scale": scaled.metadata(),
            "raw_observations_primary": True,
            "no_gap_interpolation": True,
            "anchor_frame_available_in_quality_maps": True,
        }
        return TrackingResult(
            backend_id=self.backend_id,
            sensor_ids=sensor_ids,
            frame_indices=frame_indices,
            timestamps_s=timestamps,
            endpoints_xy=directional.endpoints_xy,
            centers_xy=centers,
            orientation_rad=orientation,
            confidence=directional.confidence,
            valid=directional.valid,
            profile=profile,
            forward_backward_error_px=directional.forward_backward_error_px,
            support_point_count=directional.support_point_count,
            edge_length_ratio=directional.edge_length_ratio,
            endpoint_observed=directional.endpoint_observed,
            observation_source=directional.observation_source,
            metadata=metadata,
        )

    def _fused_result(
        self,
        fused: Mapping[str, Any],
        sensor_ids: tuple[str, ...],
        frame_indices: np.ndarray,
        timestamps: np.ndarray,
        profile: HolderGeometryProfile,
        scaled: ScaledAdvancedConfig,
        anchors: Mapping[int, tuple[HolderEdge, ...]],
        forward: _DirectionalPass,
        reverse: _DirectionalPass,
        smoothed: tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]] | None,
        cancelled: Callable[[], bool] | None,
    ) -> TrackingResult:
        centers, orientation = AdvancedKLTTracker._poses_from_endpoints(
            fused["endpoints_xy"], fused["valid"], profile
        )
        metadata = {
            "implementation_version": "offline_multipass_klt_ecc_v1",
            "backend_id": self.backend_id,
            "selected_representation": "fused",
            "holder_scale": scaled.metadata(),
            "reviewed_keyframes": {
                str(frame): tuple(edge.sensor_id for edge in edges)
                for frame, edges in sorted(anchors.items())
            },
            "directional_tracking": {
                "forward": forward.metadata,
                "reverse": reverse.metadata,
            },
            "bidirectional_fusion": dict(fused["metadata"]),
            "temporal_smoothing": (
                dict(smoothed[3]) if smoothed is not None else {"computed": False}
            ),
            "raw_observations_primary": True,
            "directional_disagreement_is_missing": True,
            "no_gap_interpolation": True,
            "independent_ground_truth": False,
            "cancelled": AdvancedKLTTracker._is_cancelled(cancelled),
        }
        return TrackingResult(
            backend_id=self.backend_id,
            sensor_ids=sensor_ids,
            frame_indices=frame_indices,
            timestamps_s=timestamps,
            endpoints_xy=fused["endpoints_xy"],
            centers_xy=centers,
            orientation_rad=orientation,
            confidence=fused["confidence"],
            valid=fused["valid"],
            profile=profile,
            forward_backward_error_px=fused["forward_backward_error_px"],
            support_point_count=fused["support_point_count"],
            edge_length_ratio=fused["edge_length_ratio"],
            endpoint_observed=fused["endpoint_observed"],
            observation_source=fused["observation_source"],
            smoothed_endpoints_xy=(smoothed[0] if smoothed is not None else None),
            smoothed_centers_xy=(smoothed[1] if smoothed is not None else None),
            smoothed_orientation_rad=(smoothed[2] if smoothed is not None else None),
            metadata=metadata,
        )

    @staticmethod
    def _source_pts(reader: Any, start: int, stop: int) -> np.ndarray:
        metadata_pts = tuple(getattr(reader.metadata, "presentation_pts", ()))
        if len(metadata_pts) > stop:
            pts = np.asarray(metadata_pts[start : stop + 1], dtype=np.int64)
        else:
            try:
                pts = np.asarray(
                    [int(reader.frame(index).pts) for index in range(start, stop + 1)],
                    dtype=np.int64,
                )
            except (AttributeError, TypeError) as exc:
                raise ValueError(
                    "seekable video reader must expose actual source PTS in metadata or frame(index)"
                ) from exc
        expected = stop - start + 1
        if pts.shape != (expected,) or (len(pts) > 1 and np.any(np.diff(pts) <= 0)):
            raise ValueError("source PTS must align with frames and be strictly increasing")
        return pts

    @staticmethod
    def _directional_disagreement(
        forward: _DirectionalPass,
        reverse: _DirectionalPass,
    ) -> np.ndarray:
        output = np.full(forward.valid.shape, np.nan, dtype=np.float64)
        both = forward.valid & reverse.valid
        if np.any(both):
            distance = np.max(
                np.linalg.norm(forward.endpoints_xy - reverse.endpoints_xy, axis=3),
                axis=2,
            )
            output[both] = distance[both]
        return output

    def _quality_maps(
        self,
        reader: Any,
        forward: _DirectionalPass,
        reverse: _DirectionalPass,
        fused: TrackingResult,
        frame_indices: np.ndarray,
        source_pts: np.ndarray,
        config: AdvancedKLTConfig,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> HolderQualityMaps:
        disagreement = self._directional_disagreement(forward, reverse)
        edge_residual = np.full(fused.valid.shape, np.nan, dtype=np.float64)
        if fused.edge_length_ratio is not None:
            edge_residual[fused.valid] = np.abs(fused.edge_length_ratio[fused.valid] - 1.0)
        fb = (
            np.asarray(fused.forward_backward_error_px, dtype=np.float64)
            if fused.forward_backward_error_px is not None
            else np.full(fused.valid.shape, np.nan, dtype=np.float64)
        )
        support = (
            np.asarray(fused.support_point_count, dtype=np.int64)
            if fused.support_point_count is not None
            else np.zeros(fused.valid.shape, dtype=np.int64)
        )
        observed_count = (
            np.sum(fused.endpoint_observed, axis=2, dtype=np.int64)
            if fused.endpoint_observed is not None
            else np.zeros(fused.valid.shape, dtype=np.int64)
        )
        image_quality = self._image_quality_maps(
            reader, forward, reverse, fused, cancelled=cancelled
        )
        score = np.where(fused.valid, fused.confidence, 0.0).astype(np.float64)
        finite_fb = fused.valid & np.isfinite(fb)
        score[finite_fb] *= np.exp(
            -fb[finite_fb] / max(config.klt.maximum_forward_backward_px, 1e-12)
        )
        finite_length = fused.valid & np.isfinite(edge_residual)
        score[finite_length] *= np.exp(-edge_residual[finite_length] / 0.25)
        finite_disagreement = fused.valid & np.isfinite(disagreement)
        score[finite_disagreement] *= np.exp(
            -disagreement[finite_disagreement]
            / max(config.fusion_maximum_endpoint_disagreement_px, 1e-12)
        )
        for name in (
            "texture_quality",
            "edge_strength_quality",
            "blur_quality",
            "saturation_quality",
        ):
            values = image_quality[name]
            finite = fused.valid & np.isfinite(values)
            score[finite] *= np.sqrt(np.clip(values[finite], 0.0, 1.0))
        clipping = image_quality["boundary_clipping_fraction"]
        finite_clipping = fused.valid & np.isfinite(clipping)
        score[finite_clipping] *= 1.0 - np.clip(clipping[finite_clipping], 0.0, 1.0)
        score = np.clip(score, 0.0, 1.0)
        return HolderQualityMaps(
            sensor_ids=fused.sensor_ids,
            frame_indices=frame_indices,
            source_pts=source_pts,
            forward_valid=forward.valid,
            reverse_valid=reverse.valid,
            fused_valid=fused.valid,
            forward_confidence=forward.confidence,
            reverse_confidence=reverse.confidence,
            fused_confidence=fused.confidence,
            forward_anchor_frame=forward.anchor_frame,
            reverse_anchor_frame=reverse.anchor_frame,
            forward_backward_error_px=fb,
            support_point_count=support,
            edge_length_residual=edge_residual,
            directional_disagreement_px=disagreement,
            endpoint_observed_count=observed_count,
            texture_quality=image_quality["texture_quality"],
            edge_strength_quality=image_quality["edge_strength_quality"],
            blur_quality=image_quality["blur_quality"],
            saturation_quality=image_quality["saturation_quality"],
            visibility_evidence_score=image_quality["visibility_evidence_score"],
            boundary_clipping_fraction=image_quality["boundary_clipping_fraction"],
            diagnostic_quality_score=score,
        )

    @staticmethod
    def _image_quality_maps(
        reader: Any,
        forward: _DirectionalPass,
        reverse: _DirectionalPass,
        fused: TrackingResult,
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, np.ndarray]:
        """Measure tracker-input image evidence around each observed/candidate holder.

        These bounded diagnostics schedule review; they are not calibrated probabilities and do
        not create or move a trajectory.
        """

        shape = fused.valid.shape
        output = {
            name: np.full(shape, np.nan, dtype=np.float64)
            for name in (
                "texture_quality",
                "edge_strength_quality",
                "blur_quality",
                "saturation_quality",
                "visibility_evidence_score",
                "boundary_clipping_fraction",
            )
        }
        output["visibility_evidence_score"][:] = np.where(
            fused.valid,
            1.0,
            np.where(forward.valid | reverse.valid, 0.5, 0.0),
        )

        frame_by_index: dict[int, Any] = {}
        frame_method = getattr(reader, "frame", None)
        if not callable(frame_method):
            iter_method = getattr(reader, "iter_frames", None)
            if callable(iter_method) and fused.frame_indices.size:
                start = int(np.min(fused.frame_indices))
                stop = int(np.max(fused.frame_indices)) + 1
                frame_by_index = {
                    int(frame.index): frame
                    for frame in iter_method(start=start, stop=stop)
                    if hasattr(frame, "index")
                }
        for row, frame_index in enumerate(fused.frame_indices):
            if cancelled is not None and cancelled():
                raise RuntimeError("offline multipass quality-map construction cancelled")
            frame = (
                frame_method(int(frame_index))
                if callable(frame_method)
                else frame_by_index.get(int(frame_index))
            )
            if frame is None or not hasattr(frame, "image_rgb"):
                continue
            image = np.asarray(frame.image_rgb)
            if image.ndim == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            elif image.ndim == 2:
                gray = image
            else:
                continue
            gray = np.ascontiguousarray(np.clip(gray, 0, 255).astype(np.uint8))
            height, width = gray.shape
            for column in range(len(fused.sensor_ids)):
                if fused.valid[row, column]:
                    endpoints = fused.endpoints_xy[row, column]
                elif forward.valid[row, column]:
                    endpoints = forward.endpoints_xy[row, column]
                elif reverse.valid[row, column]:
                    endpoints = reverse.endpoints_xy[row, column]
                else:
                    continue
                if not np.isfinite(endpoints).all():
                    continue
                edge_length = float(np.linalg.norm(endpoints[1] - endpoints[0]))
                margin = max(3.0, 0.35 * edge_length)
                minimum = np.floor(np.min(endpoints, axis=0) - margin).astype(int)
                maximum = np.ceil(np.max(endpoints, axis=0) + margin).astype(int) + 1
                requested_width = max(1, int(maximum[0] - minimum[0]))
                requested_height = max(1, int(maximum[1] - minimum[1]))
                x0, y0 = max(0, minimum[0]), max(0, minimum[1])
                x1, y1 = min(width, maximum[0]), min(height, maximum[1])
                clipped_area = max(0, x1 - x0) * max(0, y1 - y0)
                requested_area = requested_width * requested_height
                clipping = 1.0 - clipped_area / max(requested_area, 1)
                output["boundary_clipping_fraction"][row, column] = float(
                    np.clip(clipping, 0.0, 1.0)
                )
                if clipped_area < 16:
                    continue
                patch = gray[y0:y1, x0:x1]
                gx = cv2.Scharr(patch, cv2.CV_32F, 1, 0)
                gy = cv2.Scharr(patch, cv2.CV_32F, 0, 1)
                gradient = np.hypot(gx, gy)
                edge_strength = float(np.percentile(gradient, 75.0))
                structure = cv2.cornerMinEigenVal(patch, blockSize=3, ksize=3)
                texture = float(np.percentile(np.maximum(structure, 0.0), 90.0))
                laplacian_variance = float(cv2.Laplacian(patch, cv2.CV_32F).var())
                saturation_fraction = float(np.mean((patch <= 1) | (patch >= 254)))
                output["edge_strength_quality"][row, column] = edge_strength / (
                    edge_strength + 250.0
                )
                output["texture_quality"][row, column] = texture / (texture + 100.0)
                output["blur_quality"][row, column] = laplacian_variance / (
                    laplacian_variance + 100.0
                )
                output["saturation_quality"][row, column] = 1.0 - saturation_fraction
        return output

    @staticmethod
    def _directional_candidate_quality(
        directional: _DirectionalPass,
        row: int,
        column: int,
    ) -> tuple[float, dict[str, float]]:
        confidence = float(directional.confidence[row, column])
        length_ratio = float(directional.edge_length_ratio[row, column])
        length_consistency = (
            float(np.exp(-abs(length_ratio - 1.0) / 0.25))
            if np.isfinite(length_ratio)
            else 0.0
        )
        score = float(np.clip(confidence * length_consistency, 0.0, 1.0))
        return score, {
            "directional_confidence": confidence,
            "edge_length_consistency": length_consistency,
        }

    def _reacquisition_hypotheses(
        self,
        forward: _DirectionalPass,
        reverse: _DirectionalPass,
        fused: TrackingResult,
        quality: HolderQualityMaps,
        source_pts: np.ndarray,
        config: AdvancedKLTConfig,
        *,
        top_k: int,
        null_score: float,
    ) -> tuple[ReacquisitionHypothesisSet, ...]:
        output: list[ReacquisitionHypothesisSet] = []
        threshold = config.fusion_maximum_endpoint_disagreement_px
        for row, frame in enumerate(fused.frame_indices):
            for column, sensor_id in enumerate(fused.sensor_ids):
                if fused.valid[row, column]:
                    continue
                disagreement = quality.directional_disagreement_px[row, column]
                reason = (
                    "directional_disagreement"
                    if np.isfinite(disagreement) and disagreement > threshold
                    else "no_accepted_directional_observation"
                )
                candidates: list[ReacquisitionCandidate] = []
                for branch, directional in (("forward", forward), ("reverse", reverse)):
                    if not directional.valid[row, column]:
                        continue
                    quality_score, score_components = self._directional_candidate_quality(
                        directional, row, column
                    )
                    candidates.append(
                        ReacquisitionCandidate(
                            candidate_id=f"{int(frame)}:{sensor_id}:{branch}",
                            branch=cast(Literal["forward", "reverse"], branch),
                            frame_index=int(frame),
                            source_pts=int(source_pts[row]),
                            timestamp_s=float(fused.timestamps_s[row]),
                            sensor_id=sensor_id,
                            endpoints_xy=directional.endpoints_xy[row, column],
                            confidence=float(directional.confidence[row, column]),
                            quality_score=quality_score,
                            observation_source=str(directional.observation_source[row, column]),
                            anchor_frame=int(directional.anchor_frame[row, column]),
                            score_components=score_components,
                        )
                    )
                candidates.sort(key=lambda value: value.quality_score, reverse=True)
                candidates = candidates[:top_k]
                ranked_candidates = tuple(
                    replace(
                        candidate,
                        rank=(
                            candidate_index
                            + 1
                            + int(null_score >= candidate.quality_score)
                        ),
                    )
                    for candidate_index, candidate in enumerate(candidates)
                )
                null_rank = 1 + sum(
                    candidate.quality_score > null_score for candidate in candidates
                )
                output.append(
                    ReacquisitionHypothesisSet(
                        frame_index=int(frame),
                        source_pts=int(source_pts[row]),
                        timestamp_s=float(fused.timestamps_s[row]),
                        sensor_id=sensor_id,
                        missing_reason=reason,
                        candidates=ranked_candidates,
                        null_hypothesis=NullReacquisitionHypothesis(
                            reason="retain missing unless an investigator reviews a candidate",
                            score=null_score,
                            rank=null_rank,
                        ),
                    )
                )
        return tuple(output)

    def _template_updates(
        self,
        anchors: Mapping[int, tuple[HolderEdge, ...]],
        fused: TrackingResult,
        quality: HolderQualityMaps,
        source_pts: np.ndarray,
        config: AdvancedKLTConfig,
    ) -> tuple[TemplateUpdateRecord, ...]:
        output: list[TemplateUpdateRecord] = []
        row_by_frame = {int(frame): row for row, frame in enumerate(fused.frame_indices)}
        reviewed_pairs: set[tuple[int, str]] = set()
        for frame, edges in sorted(anchors.items()):
            row = row_by_frame[frame]
            for edge in edges:
                reviewed_pairs.add((frame, edge.sensor_id))
                output.append(
                    TemplateUpdateRecord(
                        frame_index=frame,
                        source_pts=int(source_pts[row]),
                        timestamp_s=float(fused.timestamps_s[row]),
                        sensor_id=edge.sensor_id,
                        evidence_kind="investigator_reviewed",
                        status="applied_reviewed_anchor",
                        confidence=1.0,
                        affects_current_tracking=True,
                        reason="investigator-reviewed holder edge initializes a directional segment",
                        template_sha256=self._template_sha256(
                            edge.endpoints_xy, frame, edge.sensor_id
                        ),
                    )
                )
        if not self.config.record_high_confidence_template_proposals:
            return tuple(output)

        last_proposal = {sensor_id: -10**12 for sensor_id in fused.sensor_ids}
        max_disagreement = (
            config.fusion_maximum_endpoint_disagreement_px
            * self.config.template_update_maximum_disagreement_fraction
        )
        for row, frame_value in enumerate(fused.frame_indices):
            frame = int(frame_value)
            for column, sensor_id in enumerate(fused.sensor_ids):
                if (frame, sensor_id) in reviewed_pairs or not fused.valid[row, column]:
                    continue
                if fused.confidence[row, column] < self.config.template_update_minimum_confidence:
                    continue
                disagreement = quality.directional_disagreement_px[row, column]
                if not np.isfinite(disagreement) or disagreement > max_disagreement:
                    continue
                image_quality_values = (
                    quality.texture_quality[row, column],
                    quality.edge_strength_quality[row, column],
                    quality.blur_quality[row, column],
                    quality.saturation_quality[row, column],
                )
                if not np.isfinite(image_quality_values).all() or min(
                    image_quality_values
                ) < self.config.template_update_minimum_image_quality:
                    continue
                clipping = quality.boundary_clipping_fraction[row, column]
                if (
                    not np.isfinite(clipping)
                    or clipping
                    > self.config.template_update_maximum_boundary_clipping_fraction
                ):
                    continue
                source = (
                    str(fused.observation_source[row, column])
                    if fused.observation_source is not None
                    else "unreported"
                )
                if "model" in source or "prediction" in source:
                    continue
                if frame - last_proposal[sensor_id] < self.config.template_update_minimum_interval_frames:
                    continue
                last_proposal[sensor_id] = frame
                output.append(
                    TemplateUpdateRecord(
                        frame_index=frame,
                        source_pts=int(source_pts[row]),
                        timestamp_s=float(fused.timestamps_s[row]),
                        sensor_id=sensor_id,
                        evidence_kind="high_confidence_proposal",
                        status="eligible_not_applied",
                        confidence=float(fused.confidence[row, column]),
                        affects_current_tracking=False,
                        reason=(
                            "high-confidence bidirectional agreement recorded for review; "
                            "not used to update the current pass"
                        ),
                        template_sha256=self._template_sha256(
                            fused.endpoints_xy[row, column], frame, sensor_id
                        ),
                    )
                )
        return tuple(output)

    @staticmethod
    def _template_sha256(
        endpoints_xy: np.ndarray,
        frame_index: int,
        sensor_id: str,
    ) -> str:
        digest = sha256()
        digest.update(np.asarray(endpoints_xy, dtype="<f8").tobytes())
        digest.update(int(frame_index).to_bytes(8, "little", signed=True))
        digest.update(sensor_id.encode("utf-8"))
        return digest.hexdigest()

    @staticmethod
    def _report(callback: Callable[..., None] | None, fraction: float, message: str) -> None:
        AdvancedKLTTracker._report(callback, fraction, message)


__all__ = [
    "BACKEND_ID",
    "HolderQualityMaps",
    "HolderScalePolicy",
    "NullReacquisitionHypothesis",
    "OfflineMultipassConfig",
    "OfflineMultipassKLTECCTracker",
    "OfflineMultipassResult",
    "RepresentationName",
    "ReacquisitionCandidate",
    "ReacquisitionHypothesisSet",
    "ScaledAdvancedConfig",
    "TemplateUpdateRecord",
    "scale_advanced_config_for_holder_size",
]
