"""Rigid-patch Lucas--Kanade rear-edge tracking with explicit observability.

Every holder pose is estimated from robust consensus across its endpoint and
textured patch observations; independently drifting endpoint tracks never
override that consensus.  Immutable first-frame features provide a periodic,
bounded non-cumulative correction.  Lost holders stay missing: no temporal
prediction, interpolation, anatomical prior, or identity reassignment is
substituted for an observation.

The seekable-video API additionally accepts explicit investigator-reviewed
keyframes. A later keyframe bounds forward/backward observations; excessive
directional disagreement becomes missing data. Its optional temporal result is
stored separately and preserves the raw validity gaps exactly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import cv2
import numpy as np

from cervical_imu_lab.video.backends.base import TrackingBackend, TrackingConfig
from cervical_imu_lab.video.edge_detection import (
    grayscale_image,
    snap_holder_edge,
    support_points_for_edge,
)
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.rigid_holder import edge_to_pose


@dataclass(slots=True)
class _HolderState:
    edge: HolderEdge
    reference_edge: HolderEdge
    reference_edge_length_px: float
    support_points: np.ndarray
    reference_points: np.ndarray
    support_normal_side: int
    active: bool = True
    reference_attempts: int = 0
    reference_corrections: int = 0
    reference_rescues: int = 0
    reference_rejections: int = 0
    edge_refinement_attempts: int = 0
    edge_refinements: int = 0
    edge_refinement_rejections: int = 0


@dataclass(frozen=True, slots=True)
class _ConsensusObservation:
    endpoints: np.ndarray
    point_inliers: np.ndarray
    endpoint_observed: np.ndarray
    support_points: np.ndarray
    median_forward_backward_px: float
    median_reprojection_px: float
    inlier_fraction: float
    baseline_ratio: float


@dataclass(frozen=True, slots=True)
class _DecodedObservation:
    frame_index: int
    timestamp_s: float
    image: np.ndarray
    timestamp_evidence: str


class KLTTracker(TrackingBackend):
    """Track each rear edge as one robust rigid patch using pyramidal optical flow."""

    backend_id = "klt"
    display_name = "Enhanced KLT / rigid holder patch (OpenCV)"

    def __init__(
        self,
        config: TrackingConfig | HolderGeometryProfile | None = None,
        *,
        profile: HolderGeometryProfile | None = None,
    ) -> None:
        if isinstance(config, HolderGeometryProfile):
            if profile is not None:
                raise ValueError("holder profile cannot be supplied twice")
            profile = config
            config = None
        self.config = config or TrackingConfig()
        self.profile = profile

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
        """Track a seekable interval with optional reviewed keyframe bounds.

        With no later reviewed keyframe this preserves the original Enhanced
        KLT forward/reference-correction path and adds only a separately stored,
        gap-preserving temporal representation.  Once a later investigator-
        reviewed keyframe is supplied, the interval is evaluated in both
        temporal directions and fused only where the two observations agree.
        Excessive directional disagreement is therefore missing data, never a
        synthesized trajectory.  ECC remains disabled for this backend.
        """

        selected_profile = profile or self.profile
        if selected_profile is None:
            raise ValueError("KLT tracking requires an investigator-verified holder geometry profile")
        start = int(start_frame)
        stop = int(stop_frame)
        frame_count = int(reader.frame_count)
        if start < 0 or stop < start or stop >= frame_count:
            raise ValueError(
                f"Enhanced KLT frame range [{start}, {stop}] lies outside [0, {frame_count - 1}]"
            )
        edges = tuple(initial_edges)
        if not edges:
            raise ValueError("KLT tracking requires at least one individually mapped holder edge")
        if any(int(edge.frame_index) != start for edge in edges):
            raise ValueError("initial Enhanced KLT edges must be mapped on start_frame")

        # Imported lazily to avoid a module cycle: AdvancedKLTTracker uses the
        # public Enhanced KLT observation engine for each directional pass.
        from cervical_imu_lab.video.backends.advanced_klt import (
            AdvancedKLTConfig,
            AdvancedKLTTracker,
        )

        reviewed: dict[int, tuple[HolderEdge, ...]] = {}
        for frame, frame_edges in (reviewed_keyframes or {}).items():
            converted = tuple(frame_edges)
            if converted:
                reviewed[int(frame)] = converted
        runner = AdvancedKLTTracker(
            AdvancedKLTConfig(klt=self.config, enable_ecc=False),
            profile=selected_profile,
        )

        def relabel_progress(*values: object) -> None:
            if progress is None:
                return
            progress(
                *(
                    value.replace("Advanced KLT", "Enhanced KLT")
                    if isinstance(value, str)
                    else value
                    for value in values
                )
            )

        if reviewed:
            result = runner.track_video(
                reader,
                edges,
                selected_profile,
                start_frame=start,
                stop_frame=stop,
                reviewed_keyframes=reviewed,
                progress=relabel_progress,
                cancelled=cancelled,
            )
            mode = "reviewed_keyframe_bounded_bidirectional"
        else:
            timestamps = np.asarray(reader.timestamps()[start : stop + 1], dtype=np.float64)
            if timestamps.shape != (stop - start + 1,) or not np.isfinite(timestamps).all():
                raise ValueError("seekable video reader did not provide valid presentation timestamps")
            if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0.0):
                raise ValueError("video presentation timestamps must be strictly increasing")
            result = runner.track(
                reader.iter_frames(start=start, stop=stop + 1),
                edges,
                selected_profile,
                progress=relabel_progress,
                cancelled=cancelled,
            )
            mode = "original_forward_with_immutable_reference"

        metadata = dict(result.metadata)
        metadata.update(
            {
                "implementation_version": "enhanced_klt_v3",
                "tracking_algorithm": (
                    "per-holder rigid-patch pyramidal KLT with investigator-reviewed "
                    "keyframe-bounded bidirectional fusion when later keyframes are present; "
                    "masked ECC disabled"
                ),
                "enhanced_klt_reviewed_processing": {
                    "mode": mode,
                    "later_reviewed_keyframes_present": bool(reviewed),
                    "bounded_forward_backward_tracking": bool(reviewed),
                    "excessive_directional_disagreement_is_missing": True,
                    "temporal_smoothing_is_optional_derived_output": True,
                    "temporal_smoothing_fills_gaps": False,
                    "ecc_enabled": False,
                },
            }
        )
        ecc = dict(metadata.get("ecc_refinement", {}))
        ecc.update(
            {
                "enabled": False,
                "reason": "Enhanced KLT intentionally excludes Advanced KLT ECC refinement",
            }
        )
        metadata["ecc_refinement"] = ecc
        if not reviewed:
            metadata.setdefault(
                "reviewed_keyframes",
                {str(start): tuple(edge.sensor_id for edge in edges)},
            )
            metadata.setdefault(
                "bidirectional_fusion",
                {
                    "enabled": False,
                    "reason": "no later investigator-reviewed keyframe bounded a reverse pass",
                    "directional_disagreement_is_missing": True,
                },
            )
        return replace(result, backend_id=self.backend_id, metadata=metadata)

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
        selected_profile = profile or self.profile
        if selected_profile is None:
            raise ValueError("KLT tracking requires an investigator-verified holder geometry profile")
        edges = tuple(initial_edges)
        if not edges:
            raise ValueError("KLT tracking requires at least one individually mapped holder edge")
        ids = tuple(edge.sensor_id for edge in edges)
        if len(ids) != len(set(ids)) or not set(ids).issubset(selected_profile.sensor_ids):
            raise ValueError("initial holder edges must have unique, profile-declared identities")

        iterator = iter(frames)
        try:
            first_item = next(iterator)
        except StopIteration as exc:
            raise ValueError("KLT tracking requires at least one decoded video frame") from exc
        total = len(frames) if hasattr(frames, "__len__") else None
        default_start_index = edges[0].frame_index
        first = self._decode_item(
            first_item,
            0,
            frame_indices,
            timestamps_s,
            default_start_index=default_start_index,
        )
        mismatched_reference = tuple(
            edge.sensor_id for edge in edges if edge.frame_index != first.frame_index
        )
        if mismatched_reference:
            raise ValueError(
                "initial holder edges must be mapped on the first tracked frame; "
                f"frame mismatch for {', '.join(mismatched_reference)}"
            )
        first_gray = grayscale_image(first.image)
        reference_gray = first_gray.copy()
        reference_gray.setflags(write=False)
        states = self._initial_states(first_gray, edges, selected_profile, first.frame_index)
        observations: dict[str, list[Any]] = {
            "indices": [],
            "timestamps": [],
            "endpoints": [],
            "centres": [],
            "orientation": [],
            "confidence": [],
            "valid": [],
            "fb_error": [],
            "support_count": [],
            "length_ratio": [],
            "endpoint_observed": [],
        }
        losses: list[dict[str, Any]] = []
        timestamp_sources = {first.timestamp_evidence}
        self._append_initial(observations, states, selected_profile, first)
        self._progress(progress, 1, total)
        previous_gray = first_gray
        was_cancelled = False

        for sequence_index, item in enumerate(iterator, start=1):
            if self._is_cancelled(cancelled):
                was_cancelled = True
                break
            current = self._decode_item(
                item,
                sequence_index,
                frame_indices,
                timestamps_s,
                default_start_index=default_start_index,
            )
            timestamp_sources.add(current.timestamp_evidence)
            gray = grayscale_image(current.image)
            if gray.shape != previous_gray.shape:
                raise ValueError("all tracked video frames must share identical upright image dimensions")
            diagnostics = self._advance_states(
                reference_gray,
                previous_gray,
                gray,
                states,
                current.frame_index,
                sequence_index,
                losses,
            )
            self._append_frame(observations, states, selected_profile, current, diagnostics)
            previous_gray = gray
            if (sequence_index + 1) % self.config.progress_every_frames == 0:
                self._progress(progress, sequence_index + 1, total)

        validity = np.asarray(observations["valid"], dtype=np.bool_)
        endpoint_observations = np.asarray(observations["endpoint_observed"], dtype=np.bool_)
        endpoint_counts = np.sum(endpoint_observations, axis=2)
        fully_observed_edges = validity & (endpoint_counts == 2)
        partially_inferred_edges = validity & (endpoint_counts == 1)
        support_only_edges = validity & (endpoint_counts == 0)
        result = TrackingResult(
            backend_id=self.backend_id,
            sensor_ids=ids,
            frame_indices=np.asarray(observations["indices"], dtype=np.int64),
            timestamps_s=np.asarray(observations["timestamps"], dtype=np.float64),
            endpoints_xy=np.asarray(observations["endpoints"], dtype=np.float64),
            centers_xy=np.asarray(observations["centres"], dtype=np.float64),
            orientation_rad=np.asarray(observations["orientation"], dtype=np.float64),
            confidence=np.asarray(observations["confidence"], dtype=np.float64),
            valid=validity,
            profile=selected_profile,
            forward_backward_error_px=np.asarray(observations["fb_error"], dtype=np.float64),
            support_point_count=np.asarray(observations["support_count"], dtype=np.int64),
            edge_length_ratio=np.asarray(observations["length_ratio"], dtype=np.float64),
            endpoint_observed=endpoint_observations,
            metadata={
                "implementation_version": "rigid_patch_v2",
                "tracking_config": asdict(self.config),
                "tracking_algorithm": (
                    "bidirectional pyramidal Lucas-Kanade optical flow with per-holder "
                    "RANSAC similarity consensus and bounded immutable-reference correction"
                ),
                "holder_pose_model": (
                    "independently identified rigid rear edge transformed from endpoint/support "
                    "consensus; endpoint tracks are validation evidence, not authoritative pose"
                ),
                "timestamp_evidence": tuple(sorted(timestamp_sources)),
                "forward_backward_threshold_px": self.config.maximum_forward_backward_px,
                "maximum_photometric_error": self.config.maximum_photometric_error,
                "holder_losses": tuple(losses),
                "endpoint_observation": {
                    "fully_observed_edge_frames_per_sensor": {
                        sensor_id: int(np.count_nonzero(fully_observed_edges[:, holder_index]))
                        for holder_index, sensor_id in enumerate(ids)
                    },
                    "partially_inferred_edge_frames_per_sensor": {
                        sensor_id: int(np.count_nonzero(partially_inferred_edges[:, holder_index]))
                        for holder_index, sensor_id in enumerate(ids)
                    },
                    "support_only_edge_frames_per_sensor": {
                        sensor_id: int(np.count_nonzero(support_only_edges[:, holder_index]))
                        for holder_index, sensor_id in enumerate(ids)
                    },
                    "inferred_endpoint_policy": (
                        "rigid-consensus endpoints are never relabelled optically observed; "
                        "one-endpoint and support-only observations remain explicitly distinguished"
                    ),
                },
                "consensus": {
                    "model": "2-D similarity: translation, in-plane rotation, and uniform scale",
                    "minimum_inlier_fraction": self.config.minimum_consensus_inlier_fraction,
                    "minimum_baseline_ratio": self.config.minimum_consensus_baseline_ratio,
                    "minimum_support_only_inliers": self.config.minimum_support_only_inliers,
                    "support_only_pose_enabled": self.config.allow_support_only_pose,
                    "support_patch_side": "holder body side declared by profile facing_sign",
                    "support_points_are_a_maximum_not_a_quota": True,
                },
                "reference_correction": {
                    "enabled": self.config.enable_reference_correction,
                    "reference": "immutable first tracked frame and its original holder features",
                    "interval_frames": self.config.reference_correction_interval_frames,
                    "maximum_accepted_endpoint_shift_px": self.config.maximum_reference_correction_px,
                    "per_sensor": {
                        state.edge.sensor_id: {
                            "attempts": state.reference_attempts,
                            "accepted": state.reference_corrections,
                            "same_frame_rescues": state.reference_rescues,
                            "rejected": state.reference_rejections,
                        }
                        for state in states
                    },
                    "automatic_reacquisition_enabled": False,
                    "automatic_reacquisitions": 0,
                },
                "edge_refinement": {
                    "enabled": self.config.enable_edge_refinement,
                    "method": (
                        "bounded robust image-gradient line refinement after holder-patch consensus"
                    ),
                    "search_radius_px": self.config.edge_refinement_search_radius_px,
                    "maximum_accepted_endpoint_shift_px": (
                        self.config.maximum_edge_refinement_shift_px
                    ),
                    "maximum_accepted_angle_change_deg": (
                        self.config.maximum_edge_refinement_angle_deg
                    ),
                    "per_sensor": {
                        state.edge.sensor_id: {
                            "attempts": state.edge_refinement_attempts,
                            "accepted": state.edge_refinements,
                            "rejected": state.edge_refinement_rejections,
                        }
                        for state in states
                    },
                },
                "cancelled": was_cancelled,
                "missing_holder_policy": (
                    "explicit NaN and validity mask; no interpolation or hidden prediction"
                ),
                "metric_scale_evidence": (
                    "investigator-verified holder rear-edge height; not camera calibration"
                ),
                "independent_ground_truth": False,
            },
        )
        self._progress(progress, result.frame_count, total)
        return result

    def _decode_item(
        self,
        item: Any,
        sequence_index: int,
        explicit_indices: Sequence[int] | None,
        explicit_timestamps: Sequence[float] | None,
        *,
        default_start_index: int = 0,
    ) -> _DecodedObservation:
        if isinstance(item, np.ndarray):
            image = item
        elif hasattr(item, "image_rgb"):
            image = np.asarray(item.image_rgb)
        elif hasattr(item, "image_bgr"):
            image = cv2.cvtColor(np.asarray(item.image_bgr), cv2.COLOR_BGR2RGB)
        elif hasattr(item, "image"):
            image = np.asarray(item.image)
        else:
            raise TypeError("tracking frames must be image arrays or decoded objects exposing image_rgb")

        if explicit_indices is not None:
            index = int(explicit_indices[sequence_index])
        elif hasattr(item, "index"):
            index = int(item.index)
        elif hasattr(item, "frame_index"):
            index = int(item.frame_index)
        else:
            index = default_start_index + sequence_index

        if explicit_timestamps is not None:
            timestamp = float(explicit_timestamps[sequence_index])
            evidence = "explicit frame presentation timestamps"
        elif hasattr(item, "timestamp_s"):
            timestamp = float(item.timestamp_s)
            evidence = "decoded frame presentation timestamp"
        elif hasattr(item, "timestamp_seconds"):
            timestamp = float(item.timestamp_seconds)
            evidence = "decoded frame presentation timestamp"
        elif self.config.assumed_frame_rate_hz is not None:
            timestamp = index / self.config.assumed_frame_rate_hz
            evidence = "explicitly assumed constant frame rate; not original presentation timestamps"
        else:
            timestamp = float(index)
            evidence = "frame index only; values must not be interpreted as calibrated seconds"
        return _DecodedObservation(index, timestamp, image, evidence)

    def _initial_states(
        self,
        image: np.ndarray,
        edges: tuple[HolderEdge, ...],
        profile: HolderGeometryProfile,
        frame_index: int,
    ) -> list[_HolderState]:
        height, width = image.shape
        mapped_edges: list[HolderEdge] = []
        candidate_support: list[np.ndarray] = []
        for edge in edges:
            endpoints = np.asarray((edge.lower_xy, edge.upper_xy))
            if np.any(endpoints[:, 0] < 0) or np.any(endpoints[:, 0] >= width):
                raise ValueError(f"holder {edge.sensor_id} endpoints lie outside the decoded frame width")
            if np.any(endpoints[:, 1] < 0) or np.any(endpoints[:, 1] >= height):
                raise ValueError(f"holder {edge.sensor_id} endpoints lie outside the decoded frame height")
            mapped = HolderEdge(
                sensor_id=edge.sensor_id,
                lower_xy=edge.lower_xy,
                upper_xy=edge.upper_xy,
                frame_index=frame_index,
                visible=edge.visible,
                confidence=edge.confidence,
            )
            mapped_edges.append(mapped)
            candidate_support.append(
                support_points_for_edge(
                    image,
                    mapped,
                    maximum_points=self.config.support_points_per_holder,
                    search_radius_px=self.config.support_search_radius_px,
                    normal_side=profile.facing_sign,
                    back_margin_px=self.config.support_back_margin_px,
                    minimum_distance_px=self.config.support_minimum_distance_px,
                )
            )

        # Adjacent holders in the retained recordings can be only 8--12 px
        # apart.  A feature may therefore fall into more than one valid patch;
        # assigning it to multiple identities couples their motion.  Claim each
        # location once, favouring the holder whose mapped edge is closest in
        # edge-length-normalised coordinates.
        assigned_support = self._assign_unique_support(mapped_edges, candidate_support)
        states: list[_HolderState] = []
        for mapped, support in zip(mapped_edges, assigned_support, strict=True):
            reference_points = np.ascontiguousarray(
                np.vstack((np.asarray(mapped.endpoints_xy, dtype=np.float32), support)),
                dtype=np.float32,
            )
            reference_points.setflags(write=False)
            states.append(
                _HolderState(
                    edge=mapped,
                    reference_edge=mapped,
                    reference_edge_length_px=mapped.length_px,
                    support_points=support,
                    reference_points=reference_points,
                    support_normal_side=profile.facing_sign,
                    active=edge.visible,
                )
            )
        return states

    def _assign_unique_support(
        self,
        edges: Sequence[HolderEdge],
        candidates: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        if len(edges) == 1:
            # No cross-identity conflict exists; preserve detector order so
            # deterministic/backend tests and external diagnostics can retain
            # point correspondence exactly.
            return [np.ascontiguousarray(candidates[0], dtype=np.float32).reshape(-1, 2)]
        proposals: list[tuple[float, int, int, np.ndarray]] = []
        for holder_index, (edge, points) in enumerate(zip(edges, candidates, strict=True)):
            for point_index, point in enumerate(points):
                proposals.append(
                    (
                        self._normalised_edge_distance(point, edge),
                        holder_index,
                        point_index,
                        np.asarray(point, dtype=np.float32),
                    )
                )
        # Score owns identity; stable holder/point indices only break exact ties.
        proposals.sort(key=lambda item: (item[0], item[1], item[2]))
        selected: list[list[np.ndarray]] = [[] for _ in edges]
        globally_claimed: list[np.ndarray] = []
        for _, holder_index, _, point in proposals:
            if len(selected[holder_index]) >= self.config.support_points_per_holder:
                continue
            if globally_claimed and min(
                float(np.linalg.norm(point - other)) for other in globally_claimed
            ) < self.config.support_cross_holder_exclusion_px:
                continue
            selected[holder_index].append(point)
            globally_claimed.append(point)
        return [
            np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 2)
            if points
            else np.empty((0, 2), dtype=np.float32)
            for points in selected
        ]

    @staticmethod
    def _normalised_edge_distance(point: np.ndarray, edge: HolderEdge) -> float:
        lower = np.asarray(edge.lower_xy, dtype=np.float64)
        upper = np.asarray(edge.upper_xy, dtype=np.float64)
        vector = upper - lower
        length_squared = float(vector @ vector)
        fraction = float(np.clip((np.asarray(point) - lower) @ vector / length_squared, 0.0, 1.0))
        nearest = lower + fraction * vector
        midpoint = (lower + upper) * 0.5
        length = max(float(np.sqrt(length_squared)), 1.0)
        return float(
            np.linalg.norm(np.asarray(point) - nearest) / length
            + 0.05 * np.linalg.norm(np.asarray(point) - midpoint) / length
        )

    def _advance_states(
        self,
        reference: np.ndarray,
        previous: np.ndarray,
        current: np.ndarray,
        states: list[_HolderState],
        frame_index: int,
        sequence_index: int,
        losses: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        group_points: list[np.ndarray] = []
        group_slices: dict[int, slice] = {}
        cursor = 0
        for holder_index, state in enumerate(states):
            if not state.active:
                continue
            points = np.vstack((np.asarray(state.edge.endpoints_xy, dtype=np.float32), state.support_points))
            group_points.append(points)
            group_slices[holder_index] = slice(cursor, cursor + len(points))
            cursor += len(points)
        diagnostics = [self._missing_diagnostics() for _ in states]
        if not group_points:
            return diagnostics

        source = np.ascontiguousarray(np.vstack(group_points).reshape(-1, 1, 2), dtype=np.float32)
        local_tracks = self._bidirectional_lk(previous, current, source)

        for holder_index, segment in group_slices.items():
            state = states[holder_index]
            local_observation: _ConsensusObservation | None = None
            local_reason = "optical flow returned no bidirectionally verified features"
            if local_tracks is not None:
                source_flat, forward_flat, reliable, fb_error = local_tracks
                local_observation = self._fit_consensus(
                    source_flat[segment],
                    forward_flat[segment],
                    reliable[segment],
                    fb_error[segment],
                    reference_edge_length_px=state.reference_edge_length_px,
                    reference_capacity=len(state.reference_points),
                )
                if local_observation is None:
                    local_reason = "robust rigid-holder consensus is not identifiable"
                else:
                    local_reason = self._geometry_rejection_reason(state, local_observation) or ""
                    if local_reason:
                        local_observation = None

            # A failed local update is given one non-cumulative, same-frame
            # rescue from the immutable initial observations before the holder
            # becomes missing.  This is not a prediction and does not reactivate
            # a holder after a previously reported gap.
            if local_observation is None:
                reference_observation = self._reference_observation(
                    reference,
                    current,
                    state,
                    np.asarray(state.edge.endpoints_xy, dtype=np.float64),
                )
                accepted = self._accept_reference_candidate(
                    state,
                    reference_observation,
                    comparison_endpoints=np.asarray(state.edge.endpoints_xy, dtype=np.float64),
                )
                if accepted is None:
                    self._lose_holder(state, frame_index, local_reason, losses)
                    continue
                state.reference_rescues += 1
                observation = accepted
            else:
                observation = local_observation
                if (
                    self.config.enable_reference_correction
                    and sequence_index % self.config.reference_correction_interval_frames == 0
                ):
                    reference_observation = self._reference_observation(
                        reference,
                        current,
                        state,
                        local_observation.endpoints,
                    )
                    accepted = self._accept_reference_candidate(
                        state,
                        reference_observation,
                        comparison_endpoints=local_observation.endpoints,
                    )
                    if accepted is not None:
                        observation = accepted

            diagnostic = self._commit_observation(
                current,
                states,
                holder_index,
                state,
                observation,
                frame_index,
            )
            diagnostics[holder_index] = diagnostic
        return diagnostics

    def _bidirectional_lk(
        self,
        previous: np.ndarray,
        current: np.ndarray,
        source: np.ndarray,
        *,
        initial: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        options = self._lk_options()
        flags = 0
        initial_points = None
        if initial is not None:
            initial_points = np.ascontiguousarray(initial, dtype=np.float32).reshape(-1, 1, 2)
            flags = cv2.OPTFLOW_USE_INITIAL_FLOW
        forward, forward_status, photometric_error = cv2.calcOpticalFlowPyrLK(
            previous,
            current,
            source,
            initial_points,
            flags=flags,
            **options,
        )
        if forward is None or forward_status is None:
            return None
        backward_initial = np.ascontiguousarray(source, dtype=np.float32).copy()
        backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
            current,
            previous,
            forward,
            backward_initial,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            **options,
        )
        if backward is None or backward_status is None:
            return None
        source_flat = source.reshape(-1, 2).astype(np.float64)
        forward_flat = forward.reshape(-1, 2).astype(np.float64)
        backward_flat = backward.reshape(-1, 2).astype(np.float64)
        fb_error = np.linalg.norm(backward_flat - source_flat, axis=1)
        image_height, image_width = current.shape
        within_frame = (
            (forward_flat[:, 0] >= 0)
            & (forward_flat[:, 0] < image_width)
            & (forward_flat[:, 1] >= 0)
            & (forward_flat[:, 1] < image_height)
        )
        photometric = (
            np.asarray(photometric_error, dtype=np.float64).reshape(-1)
            if photometric_error is not None
            else np.zeros(len(source_flat), dtype=np.float64)
        )
        reliable = (
            forward_status.reshape(-1).astype(bool)
            & backward_status.reshape(-1).astype(bool)
            & np.isfinite(forward_flat).all(axis=1)
            & np.isfinite(fb_error)
            & (fb_error <= self.config.maximum_forward_backward_px)
            & np.isfinite(photometric)
            & (photometric <= self.config.maximum_photometric_error)
            & within_frame
        )
        return source_flat, forward_flat, reliable, fb_error

    def _lk_options(self) -> dict[str, Any]:
        return {
            "winSize": (self.config.window_size_px, self.config.window_size_px),
            "maxLevel": self.config.pyramid_levels,
            "criteria": (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                self.config.maximum_iterations,
                self.config.termination_epsilon,
            ),
            "minEigThreshold": self.config.minimum_eigenvalue,
        }

    def _fit_consensus(
        self,
        source_points: np.ndarray,
        target_points: np.ndarray,
        reliable: np.ndarray,
        forward_backward_error: np.ndarray,
        *,
        reference_edge_length_px: float,
        reference_capacity: int,
    ) -> _ConsensusObservation | None:
        reliable = np.asarray(reliable, dtype=np.bool_)
        reliable_count = int(np.count_nonzero(reliable))
        if reliable_count < self.config.minimum_valid_points:
            return None
        source_reliable = np.asarray(source_points[reliable], dtype=np.float64)
        target_reliable = np.asarray(target_points[reliable], dtype=np.float64)
        transform, compact_inliers = cv2.estimateAffinePartial2D(
            source_reliable,
            target_reliable,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.config.ransac_reprojection_px,
            maxIters=500,
            confidence=0.995,
            refineIters=15,
        )
        if transform is None or not np.isfinite(transform).all():
            return None
        compact_mask = (
            np.ones(reliable_count, dtype=np.bool_)
            if compact_inliers is None
            else np.asarray(compact_inliers).reshape(-1).astype(bool)
        )
        point_inliers = np.zeros(len(source_points), dtype=np.bool_)
        point_inliers[np.flatnonzero(reliable)] = compact_mask
        inlier_count = int(np.count_nonzero(point_inliers))
        required_inliers = max(
            self.config.minimum_valid_points,
            int(np.ceil(reliable_count * self.config.minimum_consensus_inlier_fraction)),
        )
        if inlier_count < required_inliers:
            return None

        endpoint_observed = point_inliers[:2].copy()
        support_inlier_count = int(np.count_nonzero(point_inliers[2:]))
        if np.count_nonzero(endpoint_observed) < self.config.minimum_observed_endpoints and not (
            self.config.allow_support_only_pose
            and support_inlier_count >= self.config.minimum_support_only_inliers
        ):
            return None
        inlier_source = np.asarray(source_points[point_inliers], dtype=np.float64)
        pairwise = np.linalg.norm(inlier_source[:, None, :] - inlier_source[None, :, :], axis=2)
        baseline_ratio = float(np.max(pairwise) / reference_edge_length_px)
        if baseline_ratio < self.config.minimum_consensus_baseline_ratio:
            return None

        predicted = np.asarray(source_points, dtype=np.float64) @ transform[:, :2].T + transform[:, 2]
        residual = np.linalg.norm(predicted - np.asarray(target_points, dtype=np.float64), axis=1)
        median_reprojection = float(np.median(residual[point_inliers]))
        median_fb = float(np.median(np.asarray(forward_backward_error)[point_inliers]))
        support = np.ascontiguousarray(target_points[point_inliers & (np.arange(len(point_inliers)) >= 2)])
        return _ConsensusObservation(
            endpoints=np.ascontiguousarray(predicted[:2], dtype=np.float64),
            point_inliers=point_inliers,
            endpoint_observed=endpoint_observed,
            support_points=np.ascontiguousarray(support, dtype=np.float32).reshape(-1, 2),
            median_forward_backward_px=median_fb,
            median_reprojection_px=median_reprojection,
            inlier_fraction=float(np.clip(inlier_count / max(reference_capacity, 1), 0.0, 1.0)),
            baseline_ratio=baseline_ratio,
        )

    def _reference_observation(
        self,
        reference: np.ndarray,
        current: np.ndarray,
        state: _HolderState,
        seed_endpoints: np.ndarray,
    ) -> _ConsensusObservation | None:
        if not self.config.enable_reference_correction:
            return None
        state.reference_attempts += 1
        seed_transform = self._edge_similarity_transform(
            np.asarray(state.reference_edge.endpoints_xy, dtype=np.float64),
            np.asarray(seed_endpoints, dtype=np.float64),
        )
        predicted = (
            np.asarray(state.reference_points, dtype=np.float64) @ seed_transform[:, :2].T
            + seed_transform[:, 2]
        )
        source = np.ascontiguousarray(state.reference_points.reshape(-1, 1, 2), dtype=np.float32)
        tracks = self._bidirectional_lk(reference, current, source, initial=predicted)
        if tracks is None:
            return None
        source_flat, forward_flat, reliable, fb_error = tracks
        return self._fit_consensus(
            source_flat,
            forward_flat,
            reliable,
            fb_error,
            reference_edge_length_px=state.reference_edge_length_px,
            reference_capacity=len(state.reference_points),
        )

    def _accept_reference_candidate(
        self,
        state: _HolderState,
        candidate: _ConsensusObservation | None,
        *,
        comparison_endpoints: np.ndarray,
    ) -> _ConsensusObservation | None:
        if not self.config.enable_reference_correction:
            return None
        if candidate is None or self._geometry_rejection_reason(state, candidate):
            state.reference_rejections += 1
            return None
        correction = float(
            np.max(
                np.linalg.norm(
                    candidate.endpoints - np.asarray(comparison_endpoints, dtype=np.float64), axis=1
                )
            )
        )
        if correction > self.config.maximum_reference_correction_px:
            state.reference_rejections += 1
            return None
        state.reference_corrections += 1
        return candidate

    @staticmethod
    def _edge_similarity_transform(source: np.ndarray, target: np.ndarray) -> np.ndarray:
        source_vector = source[1] - source[0]
        target_vector = target[1] - target[0]
        source_length = float(np.linalg.norm(source_vector))
        target_length = float(np.linalg.norm(target_vector))
        source_unit = source_vector / source_length
        target_unit = target_vector / target_length
        cosine = float(np.clip(source_unit @ target_unit, -1.0, 1.0))
        sine = float(source_unit[0] * target_unit[1] - source_unit[1] * target_unit[0])
        scale = target_length / source_length
        linear = scale * np.asarray(((cosine, -sine), (sine, cosine)), dtype=np.float64)
        translation = target[0] - linear @ source[0]
        return np.column_stack((linear, translation))

    def _geometry_rejection_reason(
        self,
        state: _HolderState,
        observation: _ConsensusObservation,
    ) -> str | None:
        length = float(np.linalg.norm(observation.endpoints[1] - observation.endpoints[0]))
        ratio = length / state.reference_edge_length_px
        displacement = float(
            np.linalg.norm(np.mean(observation.endpoints, axis=0) - state.edge.midpoint_xy)
        )
        if not self.config.minimum_edge_length_ratio <= ratio <= self.config.maximum_edge_length_ratio:
            return "apparent rigid-holder edge length is inconsistent"
        if displacement > self.config.maximum_frame_displacement_px:
            return "holder displacement between adjacent frames is implausible"
        return None

    def _commit_observation(
        self,
        current: np.ndarray,
        states: list[_HolderState],
        holder_index: int,
        state: _HolderState,
        observation: _ConsensusObservation,
        frame_index: int,
    ) -> dict[str, Any]:
        observation = self._refine_edge_from_gradients(current, state, observation, frame_index)
        endpoint_fraction = float(np.count_nonzero(observation.endpoint_observed) / 2.0)
        support_count = len(observation.support_points)
        if self.config.support_points_per_holder:
            support_fraction = min(
                support_count / max(self.config.minimum_support_only_inliers, 1), 1.0
            )
        else:
            support_fraction = 1.0
        coverage = min(observation.baseline_ratio, 1.0)
        evidence = (
            0.35 * endpoint_fraction
            + 0.35 * observation.inlier_fraction
            + 0.15 * support_fraction
            + 0.15 * coverage
        )
        quality = np.exp(
            -observation.median_forward_backward_px / self.config.maximum_forward_backward_px
            -observation.median_reprojection_px / self.config.ransac_reprojection_px
        )
        confidence = float(np.clip(evidence * quality, 0.0, 1.0))
        updated = HolderEdge(
            sensor_id=state.edge.sensor_id,
            lower_xy=tuple(observation.endpoints[0]),
            upper_xy=tuple(observation.endpoints[1]),
            frame_index=frame_index,
            confidence=confidence,
        )
        support = observation.support_points
        replenish_threshold = max(2, self.config.support_points_per_holder // 2)
        if (
            self.config.replenish_support_features
            and confidence >= self.config.minimum_confidence_for_replenishment
            and len(support) < replenish_threshold
        ):
            candidates = support_points_for_edge(
                current,
                updated,
                maximum_points=self.config.support_points_per_holder,
                search_radius_px=self.config.support_search_radius_px,
                normal_side=state.support_normal_side,
                back_margin_px=self.config.support_back_margin_px,
                minimum_distance_px=self.config.support_minimum_distance_px,
            )
            support = self._merge_support_points(
                support,
                candidates,
                states=states,
                holder_index=holder_index,
            )
        state.edge = updated
        state.support_points = support
        ratio = updated.length_px / state.reference_edge_length_px
        return {
            "valid": True,
            "confidence": confidence,
            "fb_error": observation.median_forward_backward_px,
            "support_count": support_count,
            "length_ratio": ratio,
            "endpoint_observed": observation.endpoint_observed.copy(),
        }

    def _refine_edge_from_gradients(
        self,
        current: np.ndarray,
        state: _HolderState,
        observation: _ConsensusObservation,
        frame_index: int,
    ) -> _ConsensusObservation:
        """Refine the consensus line with dense edge pixels under strict bounds.

        Patch consensus remains the identity and translation source. The local
        robust line fit may adjust midpoint and direction only; the consensus
        edge length is retained so line detection cannot silently rescale the
        known rigid holder or replace its tracked identity.
        """

        if not self.config.enable_edge_refinement:
            return observation
        state.edge_refinement_attempts += 1
        proposed = HolderEdge(
            sensor_id=state.edge.sensor_id,
            lower_xy=tuple(observation.endpoints[0]),
            upper_xy=tuple(observation.endpoints[1]),
            frame_index=frame_index,
        )
        result = snap_holder_edge(
            current,
            proposed,
            search_radius_px=self.config.edge_refinement_search_radius_px,
            return_result=True,
        )
        if (
            not result.matched
            or result.confidence < self.config.minimum_edge_refinement_confidence
            or result.support_count < self.config.minimum_edge_refinement_support
            or not np.isfinite(result.median_residual_px)
        ):
            state.edge_refinement_rejections += 1
            return observation

        original = np.asarray(observation.endpoints, dtype=np.float64)
        snapped = np.asarray((result.lower_xy, result.upper_xy), dtype=np.float64)
        if float(np.max(np.linalg.norm(snapped - original, axis=1))) > (
            self.config.maximum_edge_refinement_shift_px
        ):
            state.edge_refinement_rejections += 1
            return observation
        original_vector = original[1] - original[0]
        snapped_vector = snapped[1] - snapped[0]
        original_length = float(np.linalg.norm(original_vector))
        snapped_length = float(np.linalg.norm(snapped_vector))
        if original_length <= 1e-9 or snapped_length <= 1e-9:
            state.edge_refinement_rejections += 1
            return observation
        original_unit = original_vector / original_length
        snapped_unit = snapped_vector / snapped_length
        if float(original_unit @ snapped_unit) < 0.0:
            snapped_unit *= -1.0
        angle_change = float(
            np.degrees(
                np.arctan2(
                    original_unit[0] * snapped_unit[1] - original_unit[1] * snapped_unit[0],
                    np.clip(original_unit @ snapped_unit, -1.0, 1.0),
                )
            )
        )
        if abs(angle_change) > self.config.maximum_edge_refinement_angle_deg:
            state.edge_refinement_rejections += 1
            return observation
        midpoint = np.mean(snapped, axis=0)
        refined = np.asarray(
            (
                midpoint - 0.5 * original_length * snapped_unit,
                midpoint + 0.5 * original_length * snapped_unit,
            ),
            dtype=np.float64,
        )
        if float(np.max(np.linalg.norm(refined - original, axis=1))) > (
            self.config.maximum_edge_refinement_shift_px + 1e-9
        ):
            state.edge_refinement_rejections += 1
            return observation
        state.edge_refinements += 1
        return replace(observation, endpoints=refined)

    def _merge_support_points(
        self,
        existing: np.ndarray,
        candidates: np.ndarray,
        *,
        states: Sequence[_HolderState],
        holder_index: int,
    ) -> np.ndarray:
        selected = [np.asarray(point, dtype=np.float32) for point in existing]
        other_features: list[np.ndarray] = []
        for other_index, other_state in enumerate(states):
            if other_index == holder_index or not other_state.active:
                continue
            other_features.extend(
                np.asarray(other_state.edge.endpoints_xy, dtype=np.float32)
            )
            other_features.extend(np.asarray(other_state.support_points, dtype=np.float32))
        for point in candidates:
            if len(selected) >= self.config.support_points_per_holder:
                break
            if selected and min(
                float(np.linalg.norm(point - other)) for other in selected
            ) < self.config.support_minimum_distance_px:
                continue
            if other_features and min(
                float(np.linalg.norm(point - other)) for other in other_features
            ) < self.config.support_cross_holder_exclusion_px:
                continue
            selected.append(np.asarray(point, dtype=np.float32))
        if not selected:
            return np.empty((0, 2), dtype=np.float32)
        return np.asarray(selected, dtype=np.float32)

    @staticmethod
    def _lose_holder(
        state: _HolderState,
        frame_index: int,
        reason: str,
        losses: list[dict[str, Any]],
    ) -> None:
        state.active = False
        losses.append({"sensor_id": state.edge.sensor_id, "frame_index": frame_index, "reason": reason})

    @staticmethod
    def _missing_diagnostics() -> dict[str, Any]:
        return {
            "valid": False,
            "confidence": 0.0,
            "fb_error": np.nan,
            "support_count": 0,
            "length_ratio": np.nan,
            "endpoint_observed": np.asarray((False, False)),
        }

    def _append_initial(
        self,
        observations: dict[str, list[Any]],
        states: list[_HolderState],
        profile: HolderGeometryProfile,
        frame: _DecodedObservation,
    ) -> None:
        diagnostics = [
            {
                "valid": state.active,
                "confidence": state.edge.confidence if state.active else 0.0,
                "fb_error": 0.0 if state.active else np.nan,
                "support_count": len(state.support_points),
                "length_ratio": 1.0 if state.active else np.nan,
                "endpoint_observed": np.asarray((state.active, state.active)),
            }
            for state in states
        ]
        self._append_frame(observations, states, profile, frame, diagnostics)

    @staticmethod
    def _append_frame(
        observations: dict[str, list[Any]],
        states: list[_HolderState],
        profile: HolderGeometryProfile,
        frame: _DecodedObservation,
        diagnostics: list[dict[str, Any]],
    ) -> None:
        count = len(states)
        endpoints = np.full((count, 2, 2), np.nan, dtype=np.float64)
        centres = np.full((count, 2), np.nan, dtype=np.float64)
        angles = np.full(count, np.nan, dtype=np.float64)
        for index, (state, diagnostic) in enumerate(zip(states, diagnostics, strict=True)):
            if not diagnostic["valid"]:
                continue
            pose = edge_to_pose(state.edge, profile)
            endpoints[index] = (state.edge.lower_xy, state.edge.upper_xy)
            centres[index] = pose.center_xy
            angles[index] = pose.orientation_rad
        observations["indices"].append(frame.frame_index)
        observations["timestamps"].append(frame.timestamp_s)
        observations["endpoints"].append(endpoints)
        observations["centres"].append(centres)
        observations["orientation"].append(angles)
        observations["confidence"].append([item["confidence"] for item in diagnostics])
        observations["valid"].append([item["valid"] for item in diagnostics])
        observations["fb_error"].append([item["fb_error"] for item in diagnostics])
        observations["support_count"].append([item["support_count"] for item in diagnostics])
        observations["length_ratio"].append([item["length_ratio"] for item in diagnostics])
        observations["endpoint_observed"].append([item["endpoint_observed"] for item in diagnostics])

    @staticmethod
    def _progress(callback: Callable[[int, int | None], None] | None, done: int, total: int | None) -> None:
        if callback is None:
            return
        try:
            callback(done, total)
        except TypeError:
            # Existing Qt progress callbacks commonly accept a single integer.
            callback(done)  # type: ignore[call-arg]

    @staticmethod
    def _is_cancelled(callback: Callable[[], bool] | None) -> bool:
        if callback is None:
            return False
        if hasattr(callback, "is_set"):
            return bool(callback.is_set())
        return bool(callback())


__all__ = ["KLTTracker"]
