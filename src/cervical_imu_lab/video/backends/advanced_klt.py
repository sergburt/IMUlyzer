"""Advanced, reviewable KLT tracking for the retained sagittal videos.

This backend deliberately remains separate from :mod:`.klt`.  It uses the
enhanced rigid-patch KLT implementation as its directional observation engine,
then adds three independently auditable stages:

* bounded area-based ECC refinement inside a holder-oriented image mask;
* per-sensor, investigator-reviewed keyframes with forward/backward tracking;
* an optional *derived* temporal representation that preserves every raw gap.

Neither directional tracking nor smoothing re-identifies a missing holder,
fills an unobserved interval, or imposes cervical anatomy.  Raw observations
remain the primary fields of :class:`~cervical_imu_lab.video.models.TrackingResult`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from cervical_imu_lab.video.backends.base import TrackingBackend, TrackingConfig
from cervical_imu_lab.video.backends.klt import KLTTracker, _HolderState
from cervical_imu_lab.video.edge_detection import grayscale_image
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult


@dataclass(frozen=True, slots=True)
class AdvancedKLTConfig:
    """Numerical settings unique to the independently selectable backend."""

    klt: TrackingConfig = field(default_factory=TrackingConfig)
    enable_ecc: bool = True
    ecc_motion_model: str = "euclidean"
    ecc_body_depth_px: int = 10
    ecc_back_margin_px: int = 3
    ecc_along_margin_px: int = 3
    ecc_mask_dilation_px: int = 3
    ecc_identity_guard_px: float = 0.75
    ecc_minimum_patch_radius_px: int = 14
    ecc_maximum_iterations: int = 50
    ecc_epsilon: float = 1e-5
    ecc_gaussian_filter_size: int = 3
    ecc_minimum_correlation: float = 0.55
    ecc_maximum_endpoint_shift_px: float = 2.0
    ecc_maximum_angle_change_deg: float = 10.0
    ecc_minimum_scale_ratio: float = 0.85
    ecc_maximum_scale_ratio: float = 1.15
    ecc_maximum_affine_anisotropy: float = 1.20
    fusion_maximum_endpoint_disagreement_px: float = 3.0
    fusion_anchor_decay_frames: float = 60.0
    reverse_decode_block_frames: int = 24
    temporal_smoothing_lambda: float = 8.0
    temporal_smoothing_minimum_run_frames: int = 5
    temporal_smoothing_keyframe_weight: float = 50.0

    def __post_init__(self) -> None:
        if self.ecc_motion_model not in {"euclidean", "affine"}:
            raise ValueError("Advanced KLT ECC motion model must be 'euclidean' or 'affine'")
        positive_integers = (
            self.ecc_body_depth_px,
            self.ecc_back_margin_px,
            self.ecc_along_margin_px,
            self.ecc_mask_dilation_px,
            self.ecc_minimum_patch_radius_px,
            self.ecc_maximum_iterations,
            self.reverse_decode_block_frames,
            self.temporal_smoothing_minimum_run_frames,
        )
        if any(value <= 0 for value in positive_integers):
            raise ValueError("Advanced KLT integer thresholds must be positive")
        if self.ecc_gaussian_filter_size < 1 or self.ecc_gaussian_filter_size % 2 == 0:
            raise ValueError("ECC Gaussian filter size must be a positive odd integer")
        if not 0.0 <= self.ecc_minimum_correlation <= 1.0:
            raise ValueError("ECC minimum correlation must lie in [0, 1]")
        positive = np.asarray(
            (
                self.ecc_epsilon,
                self.ecc_maximum_endpoint_shift_px,
                self.ecc_maximum_angle_change_deg,
                self.ecc_minimum_scale_ratio,
                self.ecc_maximum_scale_ratio,
                self.ecc_maximum_affine_anisotropy,
                self.fusion_maximum_endpoint_disagreement_px,
                self.fusion_anchor_decay_frames,
                self.temporal_smoothing_keyframe_weight,
            ),
            dtype=np.float64,
        )
        if not np.isfinite(positive).all() or np.any(positive <= 0.0):
            raise ValueError("Advanced KLT thresholds must be positive and finite")
        if self.ecc_minimum_scale_ratio >= self.ecc_maximum_scale_ratio:
            raise ValueError("ECC scale-ratio bounds must be ordered")
        if not np.isfinite(self.temporal_smoothing_lambda) or self.temporal_smoothing_lambda < 0:
            raise ValueError("temporal smoothing strength must be non-negative and finite")
        if not np.isfinite(self.ecc_identity_guard_px) or self.ecc_identity_guard_px < 0:
            raise ValueError("ECC identity guard must be non-negative and finite")


@dataclass(frozen=True, slots=True)
class _ECCOutcome:
    """One deterministic ECC proposal and its bounded acceptance decision."""

    accepted: bool
    correlation: float
    reason: str
    edge: HolderEdge
    maximum_endpoint_shift_px: float = float("nan")
    angle_change_deg: float = float("nan")
    scale_ratio: float = float("nan")
    affine_anisotropy: float = float("nan")
    mask_pixels_before_identity_clip: int = 0
    mask_pixels_after_identity_clip: int = 0


@dataclass(slots=True)
class _DirectionalPass:
    endpoints_xy: np.ndarray
    confidence: np.ndarray
    valid: np.ndarray
    forward_backward_error_px: np.ndarray
    support_point_count: np.ndarray
    edge_length_ratio: np.ndarray
    endpoint_observed: np.ndarray
    observation_source: np.ndarray
    anchor_frame: np.ndarray
    metadata: dict[str, Any]


class AdvancedKLTTracker(TrackingBackend):
    """Enhanced KLT plus bounded ECC, reviewed keyframes, and derived smoothing."""

    backend_id = "advanced_klt"
    display_name = "Advanced KLT"

    def __init__(
        self,
        config: AdvancedKLTConfig | TrackingConfig | HolderGeometryProfile | None = None,
        *,
        profile: HolderGeometryProfile | None = None,
    ) -> None:
        if isinstance(config, HolderGeometryProfile):
            if profile is not None:
                raise ValueError("holder profile cannot be supplied twice")
            profile = config
            config = None
        if isinstance(config, AdvancedKLTConfig):
            self.config = config
        elif isinstance(config, TrackingConfig):
            self.config = AdvancedKLTConfig(klt=config)
        elif config is None:
            self.config = AdvancedKLTConfig()
        else:
            raise TypeError("Advanced KLT config must be TrackingConfig or AdvancedKLTConfig")
        self.profile = profile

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
        """Compatibility path for non-seekable callers.

        Whole-holder ECC and reverse keyframe tracking require ``track_video``.
        This path still produces the separately reported gap-preserving
        temporal representation over Enhanced-KLT raw observations.
        """

        selected_profile = profile or self.profile
        if selected_profile is None:
            raise ValueError("Advanced KLT requires an investigator-verified holder profile")
        raw = KLTTracker(self.config.klt).track(
            frames,
            initial_edges,
            selected_profile,
            frame_indices=frame_indices,
            timestamps_s=timestamps_s,
            progress=progress,
            cancelled=cancelled,
        )
        reviewed = np.zeros(raw.valid.shape, dtype=np.bool_)
        reviewed[0, :] = raw.valid[0, :]
        observation_source = np.where(raw.valid, "klt_compatibility", "missing")
        observation_source[0, raw.valid[0]] = "reviewed_keyframe"
        smoothed = self._temporally_smooth(
            raw.endpoints_xy,
            raw.valid,
            raw.confidence,
            raw.frame_indices,
            raw.timestamps_s,
            reviewed,
            selected_profile,
        )
        metadata = dict(raw.metadata)
        metadata.update(
            {
                "implementation_version": "advanced_klt_v1",
                "tracking_config": self._config_metadata(),
                "tracking_algorithm": (
                    "Advanced KLT non-seekable compatibility path; ECC and reviewed "
                    "reverse tracking unavailable"
                ),
                "raw_observations_primary": True,
                "independent_ground_truth": False,
                "temporal_smoothing": smoothed[3],
            }
        )
        return self._result_from_raw(
            raw,
            selected_profile,
            smoothed_endpoints=smoothed[0],
            smoothed_centers=smoothed[1],
            smoothed_orientation=smoothed[2],
            observation_source=observation_source,
            metadata=metadata,
        )

    def track_video(
        self,
        reader: Any,
        initial_edges: Sequence[HolderEdge],
        profile: HolderGeometryProfile | None = None,
        *,
        start_frame: int,
        stop_frame: int,
        reviewed_keyframes: Mapping[int, Sequence[HolderEdge]] | None = None,
        progress: Callable[..., None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> TrackingResult:
        """Track a bounded frame interval through a seekable ``VideoReader``.

        Only investigator-supplied edges are anchors.  Forward and backward
        passes are fused when they agree inside the declared pixel bound;
        disagreement is reported as missing rather than replaced by a model.
        """

        selected_profile = profile or self.profile
        if selected_profile is None:
            raise ValueError("Advanced KLT requires an investigator-verified holder profile")
        start = int(start_frame)
        stop = int(stop_frame)
        frame_count = int(reader.frame_count)
        if start < 0 or stop < start or stop >= frame_count:
            raise ValueError(
                f"Advanced KLT frame range [{start}, {stop}] lies outside [0, {frame_count - 1}]"
            )
        edges = tuple(initial_edges)
        if not edges:
            raise ValueError("Advanced KLT requires at least one mapped initial holder edge")
        sensor_ids = tuple(edge.sensor_id for edge in edges)
        if len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("initial Advanced KLT holder identities must be unique")
        if not set(sensor_ids).issubset(selected_profile.sensor_ids):
            raise ValueError("initial holder identities must be declared by the geometry profile")
        mismatched = tuple(edge.sensor_id for edge in edges if edge.frame_index != start)
        if mismatched:
            raise ValueError(
                "initial Advanced KLT edges must be mapped on start_frame; mismatch for "
                + ", ".join(mismatched)
            )

        anchors = self._validated_anchors(edges, reviewed_keyframes, start, stop)
        timestamps = np.asarray(reader.timestamps()[start : stop + 1], dtype=np.float64)
        if timestamps.shape != (stop - start + 1,) or not np.isfinite(timestamps).all():
            raise ValueError("seekable video reader did not provide valid presentation timestamps")
        if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0.0):
            raise ValueError("video presentation timestamps must be strictly increasing")

        self._report(progress, 0.0, "Advanced KLT forward observations")
        forward = self._directional_pass(
            reader,
            sensor_ids,
            anchors,
            selected_profile,
            start,
            stop,
            direction=1,
            progress=progress,
            progress_start=0.0,
            progress_span=0.45,
            cancelled=cancelled,
        )
        self._report(progress, 0.45, "Advanced KLT backward observations")
        backward = self._directional_pass(
            reader,
            sensor_ids,
            anchors,
            selected_profile,
            start,
            stop,
            direction=-1,
            progress=progress,
            progress_start=0.45,
            progress_span=0.45,
            cancelled=cancelled,
        )
        self._report(progress, 0.90, "Fusing reviewed bidirectional observations")
        fused = self._fuse_directional_passes(
            forward,
            backward,
            sensor_ids,
            anchors,
            edges,
            start,
            stop,
        )
        frame_indices = np.arange(start, stop + 1, dtype=np.int64)
        centers, orientation = self._poses_from_endpoints(
            fused["endpoints_xy"], fused["valid"], selected_profile
        )
        reviewed_mask = self._reviewed_mask(sensor_ids, anchors, start, stop)
        smoothed = self._temporally_smooth(
            fused["endpoints_xy"],
            fused["valid"],
            fused["confidence"],
            frame_indices,
            timestamps,
            reviewed_mask,
            selected_profile,
        )
        metadata = {
            "implementation_version": "advanced_klt_v1",
            "tracking_config": self._config_metadata(),
            "tracking_algorithm": (
                "per-holder rigid-patch pyramidal KLT with bounded masked whole-holder ECC, "
                "investigator-reviewed per-sensor keyframes, and bounded bidirectional fusion"
            ),
            "reviewed_keyframes": {
                str(frame): tuple(edge.sensor_id for edge in frame_edges)
                for frame, frame_edges in sorted(anchors.items())
            },
            "directional_tracking": {
                "forward": forward.metadata,
                "backward": backward.metadata,
                "reverse_decode_block_frames": self.config.reverse_decode_block_frames,
                "bounded_memory_policy": (
                    "forward streaming plus bounded reverse blocks; RGB frames are never loaded "
                    "for the complete interval at once"
                ),
            },
            "ecc_refinement": {
                "enabled": self.config.enable_ecc,
                "method": "masked local whole-holder enhanced-correlation-coefficient alignment",
                "euclidean_mode_preserves_klt_edge_length": True,
                "identity_voronoi_clipping": True,
                "identity_guard_px": self.config.ecc_identity_guard_px,
                "raw_klt_retained_when_rejected": True,
                "forward": forward.metadata["ecc_refinement"],
                "backward": backward.metadata["ecc_refinement"],
            },
            "bidirectional_fusion": fused["metadata"],
            "temporal_smoothing": smoothed[3],
            "raw_observations_primary": True,
            "smoothed_representation_is_derived": True,
            "missing_holder_policy": (
                "explicit NaN and validity mask; no interpolation, anatomical constraint, "
                "identity reassignment, or automatic reacquisition"
            ),
            "metric_scale_evidence": (
                "investigator-verified holder rear-edge height; not camera calibration"
            ),
            "independent_ground_truth": False,
            "cancelled": self._is_cancelled(cancelled),
        }
        result = TrackingResult(
            backend_id=self.backend_id,
            sensor_ids=sensor_ids,
            frame_indices=frame_indices,
            timestamps_s=timestamps,
            endpoints_xy=fused["endpoints_xy"],
            centers_xy=centers,
            orientation_rad=orientation,
            confidence=fused["confidence"],
            valid=fused["valid"],
            profile=selected_profile,
            forward_backward_error_px=fused["forward_backward_error_px"],
            support_point_count=fused["support_point_count"],
            edge_length_ratio=fused["edge_length_ratio"],
            endpoint_observed=fused["endpoint_observed"],
            observation_source=fused["observation_source"],
            smoothed_endpoints_xy=smoothed[0],
            smoothed_centers_xy=smoothed[1],
            smoothed_orientation_rad=smoothed[2],
            metadata=metadata,
        )
        self._report(progress, 1.0, "Advanced KLT complete")
        return result

    def _validated_anchors(
        self,
        initial_edges: tuple[HolderEdge, ...],
        reviewed_keyframes: Mapping[int, Sequence[HolderEdge]] | None,
        start: int,
        stop: int,
    ) -> dict[int, tuple[HolderEdge, ...]]:
        allowed = {edge.sensor_id for edge in initial_edges}
        anchors: dict[int, tuple[HolderEdge, ...]] = {start: initial_edges}
        for raw_frame, raw_edges in sorted((reviewed_keyframes or {}).items()):
            frame = int(raw_frame)
            if not start < frame <= stop:
                raise ValueError(
                    f"reviewed keyframe {frame} must lie after start_frame and at or before stop_frame"
                )
            frame_edges = tuple(raw_edges)
            if not frame_edges:
                continue
            ids = tuple(edge.sensor_id for edge in frame_edges)
            if len(ids) != len(set(ids)) or not set(ids).issubset(allowed):
                raise ValueError("reviewed keyframes need unique initially mapped holder identities")
            if any(edge.frame_index != frame for edge in frame_edges):
                raise ValueError(f"reviewed holder edges must declare keyframe {frame}")
            if any(not edge.visible for edge in frame_edges):
                raise ValueError("only visibly reviewed holder edges may be used as keyframes")
            anchors[frame] = frame_edges
        return anchors

    def _directional_pass(
        self,
        reader: Any,
        sensor_ids: tuple[str, ...],
        anchors: Mapping[int, tuple[HolderEdge, ...]],
        profile: HolderGeometryProfile,
        start: int,
        stop: int,
        *,
        direction: int,
        progress: Callable[..., None] | None,
        progress_start: float,
        progress_span: float,
        cancelled: Callable[[], bool] | None,
    ) -> _DirectionalPass:
        count = stop - start + 1
        holders = len(sensor_ids)
        endpoints = np.full((count, holders, 2, 2), np.nan, dtype=np.float64)
        confidence = np.zeros((count, holders), dtype=np.float64)
        valid = np.zeros((count, holders), dtype=np.bool_)
        fb_error = np.full((count, holders), np.nan, dtype=np.float64)
        support_count = np.zeros((count, holders), dtype=np.int64)
        length_ratio = np.full((count, holders), np.nan, dtype=np.float64)
        endpoint_observed = np.zeros((count, holders, 2), dtype=np.bool_)
        observation_source = np.full((count, holders), "missing", dtype="<U40")
        anchor_frame = np.full((count, holders), -1, dtype=np.int64)
        sensor_index = {sensor_id: index for index, sensor_id in enumerate(sensor_ids)}

        directional_config = replace(self.config.klt, enable_reference_correction=False)
        engine = KLTTracker(directional_config)
        states: dict[str, _HolderState] = {}
        references: dict[str, tuple[np.ndarray, HolderEdge, int]] = {}
        previous_gray: np.ndarray | None = None
        losses: list[dict[str, Any]] = []
        ecc_counters = {
            sensor_id: {
                "attempts": 0,
                "accepted": 0,
                "rejected": 0,
                "reasons": {},
                "mask_pixels_before_identity_clip": 0,
                "mask_pixels_after_identity_clip": 0,
                "identity_clipped_pixels": 0,
            }
            for sensor_id in sensor_ids
        }
        visited = 0

        # A reverse observation cannot exist after the latest reviewed anchor.
        # Avoid decoding that unobservable suffix solely to produce NaNs.
        directional_stop = stop if direction > 0 else max(anchors)
        for frame in self._iter_frames(reader, start, directional_stop, direction):
            if self._is_cancelled(cancelled):
                break
            gray = grayscale_image(frame.image_rgb)
            diagnostics: dict[str, dict[str, Any]] = {}
            if previous_gray is not None and states:
                active_ids = tuple(sensor_id for sensor_id in sensor_ids if sensor_id in states)
                active_states = [states[sensor_id] for sensor_id in active_ids]
                advanced = self._advance_without_reference(
                    engine,
                    previous_gray,
                    gray,
                    active_states,
                    frame.index,
                    losses,
                )
                diagnostics.update(zip(active_ids, advanced, strict=True))

            frame_anchors = anchors.get(int(frame.index), ())
            if frame_anchors:
                fresh_states = engine._initial_states(
                    gray,
                    tuple(frame_anchors),
                    profile,
                    int(frame.index),
                )
                reference_gray = np.ascontiguousarray(gray.copy())
                reference_gray.setflags(write=False)
                for edge, fresh in zip(frame_anchors, fresh_states, strict=True):
                    self._exclude_other_holder_features(fresh, states, edge.sensor_id)
                    states[edge.sensor_id] = fresh
                    references[edge.sensor_id] = (reference_gray, edge, int(frame.index))
                    diagnostics[edge.sensor_id] = self._initial_diagnostic(fresh)

            for sensor_id, diagnostic in tuple(diagnostics.items()):
                state = states.get(sensor_id)
                if state is None or not diagnostic["valid"] or not state.active:
                    continue
                reference = references.get(sensor_id)
                if reference is None or int(frame.index) == reference[2] or not self.config.enable_ecc:
                    continue
                counter = ecc_counters[sensor_id]
                counter["attempts"] += 1
                predicted = state.edge
                outcome = self._refine_with_ecc(
                    reference[0],
                    gray,
                    reference[1],
                    predicted,
                    profile,
                    other_predicted_edges=tuple(
                        other.edge
                        for other_id, other in states.items()
                        if other_id != sensor_id and other.active
                    ),
                )
                counter["mask_pixels_before_identity_clip"] += int(
                    outcome.mask_pixels_before_identity_clip
                )
                counter["mask_pixels_after_identity_clip"] += int(
                    outcome.mask_pixels_after_identity_clip
                )
                counter["identity_clipped_pixels"] += int(
                    outcome.mask_pixels_before_identity_clip
                    - outcome.mask_pixels_after_identity_clip
                )
                if not outcome.accepted:
                    counter["rejected"] += 1
                    reasons = counter["reasons"]
                    reasons[outcome.reason] = int(reasons.get(outcome.reason, 0)) + 1
                    continue
                counter["accepted"] += 1
                correction = engine._edge_similarity_transform(
                    np.asarray(predicted.endpoints_xy, dtype=np.float64),
                    np.asarray(outcome.edge.endpoints_xy, dtype=np.float64),
                )
                if len(state.support_points):
                    state.support_points = np.ascontiguousarray(
                        np.asarray(state.support_points, dtype=np.float64) @ correction[:, :2].T
                        + correction[:, 2],
                        dtype=np.float32,
                    )
                state.edge = replace(
                    outcome.edge,
                    confidence=float(
                        np.clip(0.70 * diagnostic["confidence"] + 0.30 * outcome.correlation, 0, 1)
                    ),
                )
                diagnostic["confidence"] = state.edge.confidence
                # Area registration observes a rigid patch, not the two exact
                # annotated rear-edge endpoint pixels.
                diagnostic["endpoint_observed"] = np.asarray((False, False), dtype=np.bool_)
                diagnostic["length_ratio"] = state.edge.length_px / state.reference_edge_length_px
                diagnostic["observation_source"] = "ecc_refined"

            row = int(frame.index) - start
            for sensor_id, state in states.items():
                diagnostic = diagnostics.get(sensor_id)
                if diagnostic is None or not diagnostic["valid"] or not state.active:
                    continue
                column = sensor_index[sensor_id]
                endpoints[row, column] = state.edge.endpoints_xy
                confidence[row, column] = float(diagnostic["confidence"])
                valid[row, column] = True
                fb_error[row, column] = float(diagnostic["fb_error"])
                support_count[row, column] = int(diagnostic["support_count"])
                length_ratio[row, column] = float(diagnostic["length_ratio"])
                endpoint_observed[row, column] = diagnostic["endpoint_observed"]
                observation_source[row, column] = str(
                    diagnostic.get("observation_source", "klt_consensus")
                )
                anchor_frame[row, column] = references[sensor_id][2]

            previous_gray = gray
            visited += 1
            self._report(
                progress,
                progress_start + progress_span * visited / max(count, 1),
                f"Advanced KLT {'forward' if direction > 0 else 'backward'} frame {frame.index}",
            )

        metadata = {
            "direction": "forward" if direction > 0 else "backward",
            "visited_frames": visited,
            "holder_losses": tuple(losses),
            "reference_correction_disabled": True,
            "reviewed_keyframe_reinitialisation_only": True,
            "automatic_reacquisition_enabled": False,
            "ecc_refinement": ecc_counters,
        }
        return _DirectionalPass(
            endpoints,
            confidence,
            valid,
            fb_error,
            support_count,
            length_ratio,
            endpoint_observed,
            observation_source,
            anchor_frame,
            metadata,
        )

    @staticmethod
    def _advance_without_reference(
        engine: KLTTracker,
        previous: np.ndarray,
        current: np.ndarray,
        states: list[_HolderState],
        frame_index: int,
        losses: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        diagnostics = [engine._missing_diagnostics() for _ in states]
        active_points: list[np.ndarray] = []
        active_slices: dict[int, slice] = {}
        cursor = 0
        for index, state in enumerate(states):
            if not state.active:
                continue
            points = np.vstack(
                (np.asarray(state.edge.endpoints_xy, dtype=np.float32), state.support_points)
            )
            active_points.append(points)
            active_slices[index] = slice(cursor, cursor + len(points))
            cursor += len(points)
        if not active_points:
            return diagnostics
        source = np.ascontiguousarray(
            np.vstack(active_points).reshape(-1, 1, 2), dtype=np.float32
        )
        tracks = engine._bidirectional_lk(previous, current, source)
        for index, segment in active_slices.items():
            state = states[index]
            observation = None
            reason = "optical flow returned no bidirectionally verified features"
            if tracks is not None:
                source_flat, target_flat, reliable, fb_error = tracks
                observation = engine._fit_consensus(
                    source_flat[segment],
                    target_flat[segment],
                    reliable[segment],
                    fb_error[segment],
                    reference_edge_length_px=state.reference_edge_length_px,
                    reference_capacity=len(state.reference_points),
                )
                if observation is None:
                    reason = "robust rigid-holder consensus is not identifiable"
                else:
                    reason = engine._geometry_rejection_reason(state, observation) or ""
                    if reason:
                        observation = None
            if observation is None:
                engine._lose_holder(state, frame_index, reason, losses)
                continue
            diagnostics[index] = engine._commit_observation(
                current,
                states,
                index,
                state,
                observation,
                frame_index,
            )
            diagnostics[index]["observation_source"] = "klt_consensus"
        return diagnostics

    def _refine_with_ecc(
        self,
        reference_gray: np.ndarray,
        current_gray: np.ndarray,
        reference_edge: HolderEdge,
        predicted_edge: HolderEdge,
        profile: HolderGeometryProfile,
        *,
        other_predicted_edges: Sequence[HolderEdge] = (),
    ) -> _ECCOutcome:
        """Return a bounded local whole-holder ECC proposal.

        Rejection always returns ``predicted_edge`` unchanged, which makes raw
        KLT retention directly testable and prevents an optimiser failure from
        becoming an observation.
        """

        if not self.config.enable_ecc:
            return _ECCOutcome(False, float("nan"), "disabled", predicted_edge)
        reference = grayscale_image(reference_gray)
        current = grayscale_image(current_gray)
        if reference.shape != current.shape:
            return _ECCOutcome(False, float("nan"), "image_shape_mismatch", predicted_edge)

        reference_points = np.asarray(reference_edge.endpoints_xy, dtype=np.float64)
        predicted_points = np.asarray(predicted_edge.endpoints_xy, dtype=np.float64)
        reference_midpoint = np.mean(reference_points, axis=0)
        predicted_midpoint = np.mean(predicted_points, axis=0)
        maximum_extent = max(reference_edge.length_px, predicted_edge.length_px)
        radius = max(
            self.config.ecc_minimum_patch_radius_px,
            int(
                np.ceil(
                    0.5 * maximum_extent
                    + self.config.ecc_body_depth_px
                    + self.config.ecc_along_margin_px
                )
            ),
        )
        size = 2 * radius + 1
        patch_size = (size, size)
        reference_patch = cv2.getRectSubPix(
            reference, patch_size, tuple(reference_midpoint.astype(np.float32))
        )
        current_patch = cv2.getRectSubPix(
            current, patch_size, tuple(predicted_midpoint.astype(np.float32))
        )
        if reference_patch is None or current_patch is None:
            return _ECCOutcome(False, float("nan"), "patch_extraction_failed", predicted_edge)

        centre = np.asarray((radius, radius), dtype=np.float64)
        reference_local = reference_points - reference_midpoint + centre
        predicted_local = predicted_points - predicted_midpoint + centre
        initial = KLTTracker._edge_similarity_transform(reference_local, predicted_local)
        mask = self._holder_patch_mask(patch_size, predicted_local, profile.facing_sign)
        dilation = 2 * self.config.ecc_mask_dilation_px + 1
        mask = cv2.dilate(mask, np.ones((dilation, dilation), dtype=np.uint8))
        pixels_before_identity_clip = int(np.count_nonzero(mask))
        mask = self._clip_mask_to_identity_voronoi(
            mask,
            predicted_midpoint=predicted_midpoint,
            local_centre=centre,
            other_edges=other_predicted_edges,
            guard_px=self.config.ecc_identity_guard_px,
        )
        pixels_after_identity_clip = int(np.count_nonzero(mask))
        support_metrics = {
            "mask_pixels_before_identity_clip": pixels_before_identity_clip,
            "mask_pixels_after_identity_clip": pixels_after_identity_clip,
        }
        if int(np.count_nonzero(mask)) < 16:
            return _ECCOutcome(
                False,
                float("nan"),
                "insufficient_identity_bounded_mask_area",
                predicted_edge,
                **support_metrics,
            )
        masked_reference = reference_patch[mask > 0]
        masked_current = current_patch[mask > 0]
        if (
            float(np.std(masked_reference)) < 2.0
            or float(np.std(masked_current)) < 2.0
        ):
            return _ECCOutcome(
                False,
                float("nan"),
                "insufficient_patch_texture",
                predicted_edge,
                **support_metrics,
            )

        motion = (
            cv2.MOTION_AFFINE
            if self.config.ecc_motion_model == "affine"
            else cv2.MOTION_EUCLIDEAN
        )
        warp = np.asarray(initial, dtype=np.float32)
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            self.config.ecc_maximum_iterations,
            self.config.ecc_epsilon,
        )
        try:
            correlation, warp = cv2.findTransformECC(
                np.ascontiguousarray(reference_patch),
                np.ascontiguousarray(current_patch),
                warp,
                motion,
                criteria,
                np.ascontiguousarray(mask),
                self.config.ecc_gaussian_filter_size,
            )
        except cv2.error:
            return _ECCOutcome(
                False, float("nan"), "non_convergence", predicted_edge, **support_metrics
            )
        correlation = float(correlation)
        if not np.isfinite(correlation) or correlation < self.config.ecc_minimum_correlation:
            return _ECCOutcome(
                False, correlation, "low_correlation", predicted_edge, **support_metrics
            )
        if not np.isfinite(warp).all():
            return _ECCOutcome(
                False, correlation, "non_finite_transform", predicted_edge, **support_metrics
            )

        predicted_vector = predicted_points[1] - predicted_points[0]
        predicted_length = float(np.linalg.norm(predicted_vector))
        refined_local = reference_local @ warp[:, :2].T + warp[:, 2]
        refined_points = refined_local - centre + predicted_midpoint
        refined_vector = refined_points[1] - refined_points[0]
        refined_length = float(np.linalg.norm(refined_vector))
        if refined_length <= 1e-9 or predicted_length <= 1e-9:
            return _ECCOutcome(
                False, correlation, "degenerate_edge", predicted_edge, **support_metrics
            )
        if self.config.ecc_motion_model == "euclidean":
            # Euclidean ECC maps the anchor template with unit scale. Applying
            # that transform directly would silently reset the current edge to
            # its anchor length and erase apparent-length QC. Use ECC only for
            # midpoint and orientation while retaining KLT's observed length.
            refined_midpoint = np.mean(refined_points, axis=0)
            refined_tangent = refined_vector / refined_length
            refined_points = np.stack(
                (
                    refined_midpoint - 0.5 * predicted_length * refined_tangent,
                    refined_midpoint + 0.5 * predicted_length * refined_tangent,
                )
            )
            refined_vector = refined_points[1] - refined_points[0]
            refined_length = float(np.linalg.norm(refined_vector))
        shift = float(np.max(np.linalg.norm(refined_points - predicted_points, axis=1)))
        scale_ratio = refined_length / predicted_length
        angle_change = float(
            np.degrees(
                np.arctan2(
                    predicted_vector[0] * refined_vector[1]
                    - predicted_vector[1] * refined_vector[0],
                    float(predicted_vector @ refined_vector),
                )
            )
        )
        singular_values = np.linalg.svd(np.asarray(warp[:, :2], dtype=np.float64), compute_uv=False)
        anisotropy = float(singular_values[0] / max(singular_values[-1], 1e-12))
        metrics = {
            "maximum_endpoint_shift_px": shift,
            "angle_change_deg": angle_change,
            "scale_ratio": scale_ratio,
            "affine_anisotropy": anisotropy,
            **support_metrics,
        }
        reason = ""
        if shift > self.config.ecc_maximum_endpoint_shift_px:
            reason = "endpoint_shift_bound"
        elif abs(angle_change) > self.config.ecc_maximum_angle_change_deg:
            reason = "angle_change_bound"
        elif not (
            self.config.ecc_minimum_scale_ratio
            <= scale_ratio
            <= self.config.ecc_maximum_scale_ratio
        ):
            reason = "scale_ratio_bound"
        elif anisotropy > self.config.ecc_maximum_affine_anisotropy:
            reason = "affine_anisotropy_bound"
        if reason:
            return _ECCOutcome(False, correlation, reason, predicted_edge, **metrics)

        edge = HolderEdge(
            sensor_id=predicted_edge.sensor_id,
            lower_xy=tuple(refined_points[0]),
            upper_xy=tuple(refined_points[1]),
            frame_index=predicted_edge.frame_index,
            visible=predicted_edge.visible,
            confidence=predicted_edge.confidence,
        )
        return _ECCOutcome(True, correlation, "accepted", edge, **metrics)

    def _holder_patch_mask(
        self,
        patch_size: tuple[int, int],
        endpoints: np.ndarray,
        facing_sign: int,
    ) -> np.ndarray:
        vector = np.asarray(endpoints[1] - endpoints[0], dtype=np.float64)
        length = float(np.linalg.norm(vector))
        if length <= 1e-9:
            return np.zeros(patch_size[::-1], dtype=np.uint8)
        tangent = vector / length
        left_normal = np.asarray((-tangent[1], tangent[0]), dtype=np.float64)
        body_normal = int(facing_sign) * left_normal
        along = float(self.config.ecc_along_margin_px)
        back = float(self.config.ecc_back_margin_px)
        depth = float(self.config.ecc_body_depth_px)
        polygon = np.asarray(
            (
                endpoints[0] - along * tangent - back * body_normal,
                endpoints[1] + along * tangent - back * body_normal,
                endpoints[1] + along * tangent + depth * body_normal,
                endpoints[0] - along * tangent + depth * body_normal,
            ),
            dtype=np.float64,
        )
        mask = np.zeros(patch_size[::-1], dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 255)
        return mask

    @staticmethod
    def _clip_mask_to_identity_voronoi(
        mask: np.ndarray,
        *,
        predicted_midpoint: np.ndarray,
        local_centre: np.ndarray,
        other_edges: Sequence[HolderEdge],
        guard_px: float,
    ) -> np.ndarray:
        """Keep only pixels uniquely closer to this holder than another holder.

        The retained footage places neighbouring holders closer than the broad
        area-registration mask.  This current-frame Voronoi guard prevents a
        neighbouring holder from contributing intensity evidence to the ECC
        objective.  It does not infer identity where another holder is missing.
        """

        output = np.asarray(mask, dtype=np.uint8).copy()
        if not other_edges or not np.any(output):
            return output
        rows, columns = np.indices(output.shape, dtype=np.float64)
        global_x = columns - float(local_centre[0]) + float(predicted_midpoint[0])
        global_y = rows - float(local_centre[1]) + float(predicted_midpoint[1])
        distance_to_selected = np.hypot(
            global_x - float(predicted_midpoint[0]),
            global_y - float(predicted_midpoint[1]),
        )
        uniquely_selected = np.ones(output.shape, dtype=np.bool_)
        for edge in other_edges:
            other_midpoint = np.asarray(edge.midpoint_xy, dtype=np.float64)
            if other_midpoint.shape != (2,) or not np.isfinite(other_midpoint).all():
                continue
            distance_to_other = np.hypot(
                global_x - float(other_midpoint[0]),
                global_y - float(other_midpoint[1]),
            )
            uniquely_selected &= distance_to_selected + float(guard_px) <= distance_to_other
        output[~uniquely_selected] = 0
        return output

    def _fuse_directional_passes(
        self,
        forward: _DirectionalPass,
        backward: _DirectionalPass,
        sensor_ids: tuple[str, ...],
        anchors: Mapping[int, tuple[HolderEdge, ...]],
        initial_edges: tuple[HolderEdge, ...],
        start: int,
        stop: int,
    ) -> dict[str, Any]:
        shape = forward.valid.shape
        endpoints = np.full((*shape, 2, 2), np.nan, dtype=np.float64)
        confidence = np.zeros(shape, dtype=np.float64)
        valid = np.zeros(shape, dtype=np.bool_)
        fb_error = np.full(shape, np.nan, dtype=np.float64)
        support_count = np.zeros(shape, dtype=np.int64)
        length_ratio = np.full(shape, np.nan, dtype=np.float64)
        endpoint_observed = np.zeros((*shape, 2), dtype=np.bool_)
        observation_source = np.full(shape, "missing", dtype="<U40")
        index_by_sensor = {sensor_id: index for index, sensor_id in enumerate(sensor_ids)}
        reference_length = {edge.sensor_id: edge.length_px for edge in initial_edges}
        reviewed = {
            (frame, edge.sensor_id): edge
            for frame, frame_edges in anchors.items()
            for edge in frame_edges
        }
        counters = {
            "reviewed_exact": 0,
            "bounded_fusions": 0,
            "forward_only": 0,
            "backward_only": 0,
            "rejected_directional_disagreement": 0,
            "missing_both": 0,
        }
        disagreements: list[float] = []
        accepted_disagreements: list[float] = []
        decay = self.config.fusion_anchor_decay_frames

        for row, frame in enumerate(range(start, stop + 1)):
            for sensor_id, column in index_by_sensor.items():
                keyframe = reviewed.get((frame, sensor_id))
                if keyframe is not None:
                    endpoints[row, column] = keyframe.endpoints_xy
                    confidence[row, column] = 1.0
                    valid[row, column] = True
                    fb_error[row, column] = 0.0
                    endpoint_observed[row, column] = True
                    observation_source[row, column] = "reviewed_keyframe"
                    length_ratio[row, column] = keyframe.length_px / reference_length[sensor_id]
                    counters["reviewed_exact"] += 1
                    continue
                forward_valid = bool(forward.valid[row, column])
                backward_valid = bool(backward.valid[row, column])
                if forward_valid and backward_valid:
                    difference = float(
                        np.max(
                            np.linalg.norm(
                                forward.endpoints_xy[row, column]
                                - backward.endpoints_xy[row, column],
                                axis=1,
                            )
                        )
                    )
                    disagreements.append(difference)
                    if difference > self.config.fusion_maximum_endpoint_disagreement_px:
                        counters["rejected_directional_disagreement"] += 1
                        continue
                    accepted_disagreements.append(difference)
                    forward_age = abs(frame - int(forward.anchor_frame[row, column]))
                    backward_age = abs(frame - int(backward.anchor_frame[row, column]))
                    weight_forward = float(forward.confidence[row, column]) * np.exp(
                        -forward_age / decay
                    )
                    weight_backward = float(backward.confidence[row, column]) * np.exp(
                        -backward_age / decay
                    )
                    total_weight = weight_forward + weight_backward
                    if total_weight <= 1e-12:
                        weight_forward = weight_backward = 0.5
                        total_weight = 1.0
                    endpoints[row, column] = (
                        weight_forward * forward.endpoints_xy[row, column]
                        + weight_backward * backward.endpoints_xy[row, column]
                    ) / total_weight
                    agreement = np.exp(
                        -difference / self.config.fusion_maximum_endpoint_disagreement_px
                    )
                    confidence[row, column] = float(
                        np.clip(
                            agreement
                            * (
                                weight_forward * forward.confidence[row, column]
                                + weight_backward * backward.confidence[row, column]
                            )
                            / total_weight,
                            0,
                            1,
                        )
                    )
                    valid[row, column] = True
                    fb_error[row, column] = self._weighted_finite(
                        forward.forward_backward_error_px[row, column],
                        backward.forward_backward_error_px[row, column],
                        weight_forward,
                        weight_backward,
                    )
                    support_count[row, column] = max(
                        int(forward.support_point_count[row, column]),
                        int(backward.support_point_count[row, column]),
                    )
                    # Fused pose endpoints are derived from two independently
                    # observed patches, not direct observations of exact pixels.
                    endpoint_observed[row, column] = False
                    forward_source = str(forward.observation_source[row, column])
                    backward_source = str(backward.observation_source[row, column])
                    observation_source[row, column] = (
                        "bidirectional_fusion_with_ecc"
                        if "ecc" in forward_source or "ecc" in backward_source
                        else "bidirectional_fusion_klt"
                    )
                    counters["bounded_fusions"] += 1
                elif forward_valid or backward_valid:
                    source = forward if forward_valid else backward
                    endpoints[row, column] = source.endpoints_xy[row, column]
                    confidence[row, column] = source.confidence[row, column]
                    valid[row, column] = True
                    fb_error[row, column] = source.forward_backward_error_px[row, column]
                    support_count[row, column] = source.support_point_count[row, column]
                    endpoint_observed[row, column] = source.endpoint_observed[row, column]
                    source_kind = str(source.observation_source[row, column])
                    direction_label = "forward_only" if forward_valid else "backward_only"
                    observation_source[row, column] = (
                        f"{direction_label}_ecc"
                        if "ecc" in source_kind
                        else f"{direction_label}_klt"
                    )
                    counters["forward_only" if forward_valid else "backward_only"] += 1
                else:
                    counters["missing_both"] += 1
                    continue
                edge_length = float(
                    np.linalg.norm(endpoints[row, column, 1] - endpoints[row, column, 0])
                )
                length_ratio[row, column] = edge_length / reference_length[sensor_id]

        metadata = {
            **counters,
            "maximum_accepted_endpoint_disagreement_px": (
                self.config.fusion_maximum_endpoint_disagreement_px
            ),
            "accepted_disagreement_median_px": (
                float(np.median(accepted_disagreements))
                if accepted_disagreements
                else float("nan")
            ),
            "all_directional_disagreement_median_px": (
                float(np.median(disagreements)) if disagreements else float("nan")
            ),
            "directional_disagreement_is_missing": True,
            "fusion_is_not_gap_interpolation": True,
        }
        return {
            "endpoints_xy": endpoints,
            "confidence": confidence,
            "valid": valid,
            "forward_backward_error_px": fb_error,
            "support_point_count": support_count,
            "edge_length_ratio": length_ratio,
            "endpoint_observed": endpoint_observed,
            "observation_source": observation_source,
            "metadata": metadata,
        }

    def _temporally_smooth(
        self,
        endpoints: np.ndarray,
        valid: np.ndarray,
        confidence: np.ndarray,
        frame_indices: np.ndarray,
        timestamps: np.ndarray,
        reviewed: np.ndarray,
        profile: HolderGeometryProfile,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        smoothed = np.full_like(endpoints, np.nan, dtype=np.float64)
        run_counts: dict[str, int] = {}
        for holder in range(valid.shape[1]):
            runs = self._valid_runs(valid[:, holder], frame_indices)
            run_counts[str(holder)] = len(runs)
            for run in runs:
                raw = np.asarray(endpoints[run, holder], dtype=np.float64)
                midpoint = np.mean(raw, axis=1)
                vector = raw[:, 1] - raw[:, 0]
                length = np.linalg.norm(vector, axis=1)
                angle = np.unwrap(np.arctan2(vector[:, 1], vector[:, 0]))
                values = np.column_stack((midpoint, np.log(length), angle))
                if len(run) >= self.config.temporal_smoothing_minimum_run_frames:
                    weights = np.clip(confidence[run, holder], 0.05, 1.0)
                    weights = np.where(
                        reviewed[run, holder],
                        weights * self.config.temporal_smoothing_keyframe_weight,
                        weights,
                    )
                    values = np.column_stack(
                        [
                            self._smooth_scalar(
                                values[:, column], timestamps[run], weights
                            )
                            for column in range(values.shape[1])
                        ]
                    )
                reconstructed_length = np.exp(values[:, 2])
                tangent = np.column_stack((np.cos(values[:, 3]), np.sin(values[:, 3])))
                reconstructed = np.stack(
                    (
                        values[:, :2] - 0.5 * reconstructed_length[:, None] * tangent,
                        values[:, :2] + 0.5 * reconstructed_length[:, None] * tangent,
                    ),
                    axis=1,
                )
                reconstructed[reviewed[run, holder]] = raw[reviewed[run, holder]]
                smoothed[run, holder] = reconstructed
        centers, orientation = self._poses_from_endpoints(smoothed, valid, profile)
        metadata = {
            "computed": True,
            "method": (
                "confidence-weighted second-difference regularisation of midpoint, log edge "
                "length, and unwrapped orientation within each contiguous valid run"
            ),
            "lambda": self.config.temporal_smoothing_lambda,
            "minimum_run_frames": self.config.temporal_smoothing_minimum_run_frames,
            "reviewed_keyframe_weight": self.config.temporal_smoothing_keyframe_weight,
            "reviewed_keyframes_restored_exactly": True,
            "invalid_frames_remain_nan": True,
            "raw_observations_modified": False,
            "selected_for_analysis_by_backend": False,
            "valid_run_count_by_holder_index": run_counts,
        }
        return smoothed, centers, orientation, metadata

    def _smooth_scalar(
        self,
        values: np.ndarray,
        timestamps: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        count = len(values)
        if count < 3 or self.config.temporal_smoothing_lambda == 0.0:
            return np.asarray(values, dtype=np.float64).copy()
        times = np.asarray(timestamps, dtype=np.float64)
        dt = np.diff(times)
        median_dt = float(np.median(dt))
        rows: list[int] = []
        columns: list[int] = []
        data: list[float] = []
        for row in range(count - 2):
            left = float(dt[row])
            right = float(dt[row + 1])
            scale = 2.0 * median_dt**2 / (left + right)
            coefficients = (scale / left, -scale * (1.0 / left + 1.0 / right), scale / right)
            for offset, coefficient in enumerate(coefficients):
                rows.append(row)
                columns.append(row + offset)
                data.append(coefficient)
        derivative = sparse.csr_matrix((data, (rows, columns)), shape=(count - 2, count))
        weight_matrix = sparse.diags(np.asarray(weights, dtype=np.float64), format="csc")
        system = weight_matrix + self.config.temporal_smoothing_lambda * (
            derivative.T @ derivative
        )
        right_hand = np.asarray(weights, dtype=np.float64) * np.asarray(values, dtype=np.float64)
        solution = np.asarray(spsolve(system, right_hand), dtype=np.float64)
        return solution if np.isfinite(solution).all() else np.asarray(values, dtype=np.float64).copy()

    @staticmethod
    def _poses_from_endpoints(
        endpoints: np.ndarray,
        valid: np.ndarray,
        profile: HolderGeometryProfile,
    ) -> tuple[np.ndarray, np.ndarray]:
        centers = np.full(endpoints.shape[:2] + (2,), np.nan, dtype=np.float64)
        orientation = np.full(endpoints.shape[:2], np.nan, dtype=np.float64)
        if not np.any(valid):
            return centers, orientation
        vector = endpoints[..., 1, :] - endpoints[..., 0, :]
        length = np.linalg.norm(vector, axis=2)
        tangent = np.divide(
            vector,
            length[..., None],
            out=np.full_like(vector, np.nan),
            where=length[..., None] > 1e-9,
        )
        left_normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=2)
        centers_calculated = np.mean(endpoints, axis=2) + profile.centre_scale_length(length)[..., None] / (
            profile.edge_height_mm
        ) * (
            profile.center_offset_parallel_mm * tangent
            + profile.facing_sign * profile.center_offset_normal_mm * left_normal
        )
        centers[valid] = centers_calculated[valid]
        angle_calculated = np.arctan2(vector[..., 1], vector[..., 0])
        orientation[valid] = angle_calculated[valid]
        return centers, orientation

    @staticmethod
    def _valid_runs(valid: np.ndarray, frame_indices: np.ndarray) -> tuple[np.ndarray, ...]:
        indices = np.flatnonzero(valid)
        if not len(indices):
            return ()
        boundaries = np.flatnonzero(
            (np.diff(indices) != 1) | (np.diff(frame_indices[indices]) != 1)
        )
        return tuple(np.asarray(run, dtype=np.int64) for run in np.split(indices, boundaries + 1))

    @staticmethod
    def _reviewed_mask(
        sensor_ids: tuple[str, ...],
        anchors: Mapping[int, tuple[HolderEdge, ...]],
        start: int,
        stop: int,
    ) -> np.ndarray:
        result = np.zeros((stop - start + 1, len(sensor_ids)), dtype=np.bool_)
        sensor_index = {sensor_id: index for index, sensor_id in enumerate(sensor_ids)}
        for frame, edges in anchors.items():
            for edge in edges:
                result[frame - start, sensor_index[edge.sensor_id]] = True
        return result

    def _exclude_other_holder_features(
        self,
        fresh: _HolderState,
        existing: Mapping[str, _HolderState],
        sensor_id: str,
    ) -> None:
        other_points: list[np.ndarray] = []
        for other_id, state in existing.items():
            if other_id == sensor_id or not state.active:
                continue
            other_points.extend(np.asarray(state.edge.endpoints_xy, dtype=np.float32))
            other_points.extend(np.asarray(state.support_points, dtype=np.float32))
        if not other_points or not len(fresh.support_points):
            return
        other = np.asarray(other_points, dtype=np.float32)
        separation = np.min(
            np.linalg.norm(fresh.support_points[:, None, :] - other[None, :, :], axis=2),
            axis=1,
        )
        fresh.support_points = np.ascontiguousarray(
            fresh.support_points[
                separation >= self.config.klt.support_cross_holder_exclusion_px
            ],
            dtype=np.float32,
        )
        reference_points = np.ascontiguousarray(
            np.vstack(
                (
                    np.asarray(fresh.reference_edge.endpoints_xy, dtype=np.float32),
                    fresh.support_points,
                )
            ),
            dtype=np.float32,
        )
        reference_points.setflags(write=False)
        fresh.reference_points = reference_points

    @staticmethod
    def _initial_diagnostic(state: _HolderState) -> dict[str, Any]:
        return {
            "valid": state.active,
            "confidence": state.edge.confidence if state.active else 0.0,
            "fb_error": 0.0 if state.active else np.nan,
            "support_count": len(state.support_points),
            "length_ratio": 1.0 if state.active else np.nan,
            "endpoint_observed": np.asarray((state.active, state.active), dtype=np.bool_),
            "observation_source": "reviewed_keyframe",
        }

    def _iter_frames(self, reader: Any, start: int, stop: int, direction: int) -> Iterable[Any]:
        if direction > 0:
            yield from reader.iter_frames(start=start, stop=stop + 1)
            return
        block_end = stop + 1
        block_size = self.config.reverse_decode_block_frames
        while block_end > start:
            block_start = max(start, block_end - block_size)
            block = list(reader.iter_frames(start=block_start, stop=block_end))
            yield from reversed(block)
            block_end = block_start

    @staticmethod
    def _weighted_finite(first: float, second: float, first_weight: float, second_weight: float) -> float:
        first_finite = np.isfinite(first)
        second_finite = np.isfinite(second)
        if first_finite and second_finite:
            return float((first_weight * first + second_weight * second) / (first_weight + second_weight))
        if first_finite:
            return float(first)
        if second_finite:
            return float(second)
        return float("nan")

    def _config_metadata(self) -> dict[str, Any]:
        payload = asdict(self.config)
        payload["directional_klt_reference_correction_effective"] = False
        return payload

    def _result_from_raw(
        self,
        raw: TrackingResult,
        profile: HolderGeometryProfile,
        *,
        smoothed_endpoints: np.ndarray,
        smoothed_centers: np.ndarray,
        smoothed_orientation: np.ndarray,
        observation_source: np.ndarray,
        metadata: Mapping[str, Any],
    ) -> TrackingResult:
        return TrackingResult(
            backend_id=self.backend_id,
            sensor_ids=raw.sensor_ids,
            frame_indices=raw.frame_indices,
            timestamps_s=raw.timestamps_s,
            endpoints_xy=raw.endpoints_xy,
            centers_xy=raw.centers_xy,
            orientation_rad=raw.orientation_rad,
            confidence=raw.confidence,
            valid=raw.valid,
            profile=profile,
            forward_backward_error_px=raw.forward_backward_error_px,
            support_point_count=raw.support_point_count,
            edge_length_ratio=raw.edge_length_ratio,
            endpoint_observed=raw.endpoint_observed,
            observation_source=observation_source,
            smoothed_endpoints_xy=smoothed_endpoints,
            smoothed_centers_xy=smoothed_centers,
            smoothed_orientation_rad=smoothed_orientation,
            metadata=metadata,
        )

    @staticmethod
    def _report(callback: Callable[..., None] | None, fraction: float, message: str) -> None:
        if callback is None:
            return
        try:
            callback(float(np.clip(fraction, 0.0, 1.0)), message)
        except TypeError:
            callback(round(float(np.clip(fraction, 0.0, 1.0)) * 100.0))

    @staticmethod
    def _is_cancelled(callback: Callable[[], bool] | None) -> bool:
        if callback is None:
            return False
        if hasattr(callback, "is_set"):
            return bool(callback.is_set())
        return bool(callback())


__all__ = ["AdvancedKLTConfig", "AdvancedKLTTracker"]
