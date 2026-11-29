"""Coordinate-safe tracker access to declared preprocessed video frames.

The video backends continue to operate in their native algorithmic form.  This
adapter changes only the image representation supplied to them, and then maps
all geometric observations back to upright source-video pixels.  It is designed
for recorded-video, offline processing; a backend such as TAPNext remains its
own predictive model rather than being rewritten into a bidirectional filter.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from threading import RLock
from types import SimpleNamespace
from typing import Any

import numpy as np

from cervical_imu_lab.video.models import HolderEdge, TrackingResult
from cervical_imu_lab.video.preprocessing import (
    FramePreprocessor,
    PreparedFrameCache,
    PreprocessingConfig,
)

_CACHE_LOCK = RLock()
_SHARED_CACHE = PreparedFrameCache()


def shared_prepared_frame_cache() -> PreparedFrameCache:
    """Return the bounded process cache used by workbench tracking runs."""

    with _CACHE_LOCK:
        return _SHARED_CACHE


def clear_shared_prepared_frame_cache() -> int:
    """Replace the bounded cache and return the number of removed entries."""

    global _SHARED_CACHE
    with _CACHE_LOCK:
        removed = _SHARED_CACHE.item_count
        _SHARED_CACHE = PreparedFrameCache(max_bytes=_SHARED_CACHE.max_bytes)
    return int(removed)


@dataclass(frozen=True, slots=True)
class PreparedTrackingProvenance:
    source_sha256: str
    configuration_sha256: str
    configuration: dict[str, Any]
    cache_hits: int
    cache_misses: int
    cache_bytes: int


class PreparedTrackingReader:
    """Seekable reader exposing declared prepared images to any tracker.

    Frame indices, integer PTS and presentation times are copied from the
    source reader.  Images may be cropped, resized or single-channel, while the
    coordinate transform remains available for exact input/output conversion.
    """

    def __init__(
        self,
        source_reader: Any,
        config: PreprocessingConfig,
        *,
        cache: PreparedFrameCache | None = None,
    ) -> None:
        self.source_reader = source_reader
        self.config = config
        self.preprocessor = FramePreprocessor(source_reader.metadata, config)
        self.cache = cache
        self.metadata = source_reader.metadata
        self.frame_count = int(source_reader.frame_count)
        self._initial_hits = int(cache.hits) if cache is not None else 0
        self._initial_misses = int(cache.misses) if cache is not None else 0

    @property
    def coordinate_transform(self):
        return self.preprocessor.transform

    def timestamps(self) -> np.ndarray:
        return np.asarray(self.source_reader.timestamps(), dtype=np.float64)

    def frame(self, index: int) -> SimpleNamespace:
        prepared = self.preprocessor.prepare(
            self.source_reader.frame(int(index)), cache=self.cache
        )
        return SimpleNamespace(
            index=int(prepared.source_index),
            pts=int(prepared.source_pts),
            timestamp_s=float(prepared.timestamp_s),
            image_rgb=prepared.image,
            decode_representation=prepared.decode_representation,
            preprocessing_profile=prepared.preprocessing_profile,
            configuration_sha256=prepared.configuration_sha256,
        )

    def frame_at_time(self, seconds: float) -> SimpleNamespace:
        timestamps = self.timestamps()
        index = int(np.searchsorted(timestamps, float(seconds), side="left"))
        return self.frame(max(0, min(index, self.frame_count - 1)))

    def iter_frames(self, start: int = 0, stop: int | None = None, stride: int = 1):
        limit = self.frame_count if stop is None else min(int(stop), self.frame_count)
        for index in range(max(0, int(start)), limit, max(1, int(stride))):
            yield self.frame(index)

    def provenance(self) -> PreparedTrackingProvenance:
        cache = self.cache
        return PreparedTrackingProvenance(
            source_sha256=str(self.metadata.source_sha256),
            configuration_sha256=self.config.configuration_sha256,
            configuration=self.config.canonical_payload(),
            cache_hits=(int(cache.hits) - self._initial_hits) if cache is not None else 0,
            cache_misses=(int(cache.misses) - self._initial_misses) if cache is not None else 0,
            cache_bytes=int(cache.current_bytes) if cache is not None else 0,
        )


def map_edges_to_prepared(
    edges: tuple[HolderEdge, ...] | list[HolderEdge],
    reader: PreparedTrackingReader,
) -> tuple[HolderEdge, ...]:
    """Map investigator coordinates into the declared tracker-input pixels."""

    transform = reader.coordinate_transform
    output: list[HolderEdge] = []
    for edge in edges:
        endpoints = transform.upright_to_prepared(edge.endpoints_xy)
        output.append(
            HolderEdge(
                sensor_id=edge.sensor_id,
                lower_xy=tuple(float(value) for value in endpoints[0]),
                upper_xy=tuple(float(value) for value in endpoints[1]),
                frame_index=edge.frame_index,
                visible=edge.visible,
                confidence=edge.confidence,
            )
        )
    return tuple(output)


def _map_points_to_upright(array: np.ndarray, reader: PreparedTrackingReader) -> np.ndarray:
    points = np.asarray(array, dtype=np.float64)
    output = np.full_like(points, np.nan)
    finite = np.isfinite(points).all(axis=-1)
    if np.any(finite):
        output[finite] = reader.coordinate_transform.prepared_to_upright(points[finite])
    return output


def _derived_centres_and_angles(
    endpoints: np.ndarray,
    valid: np.ndarray,
    result: TrackingResult,
    profile=None,
) -> tuple[np.ndarray, np.ndarray]:
    vector = endpoints[..., 1, :] - endpoints[..., 0, :]
    length = np.linalg.norm(vector, axis=2)
    tangent = np.divide(
        vector,
        length[..., None],
        out=np.full_like(vector, np.nan),
        where=length[..., None] > 1.0e-12,
    )
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=2)
    profile = result.profile if profile is None else profile
    scale_length = profile.centre_scale_length(length)[..., None]
    centres = np.mean(endpoints, axis=2) + scale_length / profile.edge_height_mm * (
        profile.center_offset_parallel_mm * tangent
        + profile.facing_sign * profile.center_offset_normal_mm * normal
    )
    angles = np.arctan2(vector[..., 1], vector[..., 0])
    centres[~valid] = np.nan
    angles[~valid] = np.nan
    return centres, angles


def map_tracking_result_to_upright(
    result: TrackingResult,
    reader: PreparedTrackingReader,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> TrackingResult:
    """Return a source-upright-pixel result with full preprocessing provenance."""

    profile = result.profile
    if profile.reference_edge_length_px is not None:
        profile = replace(profile, reference_edge_length_px=profile.reference_edge_length_px /
                          common_reference_pixel_scale(reader))
    endpoints = _map_points_to_upright(result.endpoints_xy, reader)
    centres, angles = _derived_centres_and_angles(endpoints, result.valid, result, profile)
    smooth_endpoints = smooth_centres = smooth_angles = None
    if result.smoothed_endpoints_xy is not None:
        smooth_endpoints = _map_points_to_upright(result.smoothed_endpoints_xy, reader)
        smooth_centres, smooth_angles = _derived_centres_and_angles(
            smooth_endpoints, result.valid, result, profile
        )

    transform = reader.coordinate_transform
    crop_width, _crop_height = transform.crop_size
    prepared_width, _prepared_height = transform.prepared_size
    pixel_scale = float(prepared_width / crop_width)
    fb_error = result.forward_backward_error_px
    if fb_error is not None and pixel_scale > 0.0:
        fb_error = np.asarray(fb_error, dtype=np.float64) / pixel_scale

    provenance = reader.provenance()
    metadata = dict(result.metadata)
    metadata["review_image_size_wh"] = list(transform.upright_size)
    if "raw_model_tracks_xy" in metadata:
        metadata["raw_model_tracks_upright_xy"] = _map_points_to_upright(metadata["raw_model_tracks_xy"], reader)
    if result.backend_id == "tapnext" and metadata.get("tapnext_baseline_result"):
        # Preserve the worker's immutable input-space evidence and add separately
        # named source-space coordinates. Never label prepared pixels as source pixels.
        metadata["raw_model_coordinate_space"] = "prepared_tracker_input_pixels"
        metadata["raw_model_tracks_upright_xy"] = _map_points_to_upright(
            metadata["raw_model_tracks_xy"], reader
        )
        baseline = dict(metadata["tapnext_baseline_result"])
        baseline["endpoints_xy"] = _map_points_to_upright(baseline["endpoints_xy"], reader)
        baseline["centers_xy"], baseline["orientation_rad"] = _derived_centres_and_angles(
            baseline["endpoints_xy"], np.asarray(baseline["valid"], dtype=bool), result, profile
        )
        metadata["tapnext_baseline_result"] = baseline
        correction = dict(metadata["tapnext_corrections"])
        correction["anchor_coordinate_space"] = "upright_source_video_pixels"
        correction["agreement_threshold_coordinate_space"] = "prepared_tracker_input_pixels"
        correction["hash_coordinate_space"] = "prepared_tracker_input_pixels_before_upright_mapping"
        correction["anchors"] = tuple(
            dict(anchor) | {
                "endpoints_prepared_xy": np.asarray(anchor["endpoints_xy"]).copy(),
                "endpoints_xy": _map_points_to_upright(anchor["endpoints_xy"], reader),
            }
            for anchor in correction.get("anchors", ())
        )
        metadata["tapnext_corrections"] = correction
        metadata["tapnext_correction_passes"] = tuple(
            dict(item) | {
                "raw_model_coordinate_space": "prepared_tracker_input_pixels",
                "raw_model_tracks_upright_xy": _map_points_to_upright(item["raw_model_tracks_xy"], reader),
            }
            for item in metadata.get("tapnext_correction_passes", ())
        )
    metadata["tracker_input_preprocessing"] = {
        "source_sha256": provenance.source_sha256,
        "configuration_sha256": provenance.configuration_sha256,
        "configuration": provenance.configuration,
        "cache_hits": provenance.cache_hits,
        "cache_misses": provenance.cache_misses,
        "cache_bytes": provenance.cache_bytes,
        "result_coordinate_space": "upright_source_video_pixels",
        "input_coordinate_round_trip": "prepared_to_upright",
        "source_video_rewritten": False,
        "offline_primary": True,
        "predictive_backend_nature_preserved": True,
    }
    if extra_metadata:
        metadata["offline_workbench_run"] = dict(extra_metadata)

    return replace(
        result,
        profile=profile,
        endpoints_xy=endpoints,
        centers_xy=centres,
        orientation_rad=angles,
        forward_backward_error_px=fb_error,
        smoothed_endpoints_xy=smooth_endpoints,
        smoothed_centers_xy=smooth_centres,
        smoothed_orientation_rad=smooth_angles,
        metadata=metadata,
    )


def common_reference_pixel_scale(reader):
    transform = reader.coordinate_transform
    factors = np.asarray(transform.prepared_size) / np.asarray(transform.crop_size)
    if not np.isclose(factors[0], factors[1], rtol=0, atol=1e-9):
        raise ValueError("Common reference calibration requires aspect-preserving tracker input")
    return float(factors[0])


def map_offline_multipass_result_to_upright(
    result: Any,
    reader: PreparedTrackingReader,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> Any:
    """Map every Stage-F geometric evidence layer into upright source pixels.

    Point coordinates are transformed, pixel-distance diagnostics are divided by the deterministic
    prepared-input resize scale, dimensionless quality values and masks are unchanged, and source
    frame/PTS identity is preserved exactly.
    """

    forward = map_tracking_result_to_upright(
        result.forward,
        reader,
        extra_metadata=(extra_metadata or {}) | {"multipass_representation": "forward"},
    )
    reverse = map_tracking_result_to_upright(
        result.reverse,
        reader,
        extra_metadata=(extra_metadata or {}) | {"multipass_representation": "reverse"},
    )
    fused = map_tracking_result_to_upright(
        result.fused,
        reader,
        extra_metadata=(extra_metadata or {}) | {"multipass_representation": "fused"},
    )
    smoothed = (
        map_tracking_result_to_upright(
            result.smoothed,
            reader,
            extra_metadata=(extra_metadata or {})
            | {"multipass_representation": "smoothed_derived"},
        )
        if result.smoothed is not None
        else None
    )
    transform = reader.coordinate_transform
    crop_width, _crop_height = transform.crop_size
    prepared_width, _prepared_height = transform.prepared_size
    pixel_scale = float(prepared_width / crop_width)
    quality = result.quality_maps
    mapped_quality = replace(
        quality,
        forward_backward_error_px=(
            np.asarray(quality.forward_backward_error_px, dtype=np.float64) / pixel_scale
        ),
        directional_disagreement_px=(
            np.asarray(quality.directional_disagreement_px, dtype=np.float64) / pixel_scale
        ),
    )
    mapped_hypotheses = []
    for hypothesis in result.reacquisition_hypotheses:
        candidates = tuple(
            replace(
                candidate,
                endpoints_xy=_map_points_to_upright(candidate.endpoints_xy, reader),
            )
            for candidate in hypothesis.candidates
        )
        mapped_hypotheses.append(replace(hypothesis, candidates=candidates))
    metadata = dict(result.metadata)
    metadata["evidence_coordinate_mapping"] = {
        "input": "prepared_tracker_pixels",
        "output": "upright_source_video_pixels",
        "prepared_resize_scale": pixel_scale,
        "point_arrays_transformed": True,
        "pixel_distance_arrays_rescaled": True,
        "dimensionless_quality_unchanged": True,
        "source_frame_and_pts_unchanged": True,
        "missing_masks_unchanged": True,
    }
    return replace(
        result,
        forward=forward,
        reverse=reverse,
        fused=fused,
        smoothed=smoothed,
        quality_maps=mapped_quality,
        reacquisition_hypotheses=tuple(mapped_hypotheses),
        metadata=metadata,
    )


__all__ = [
    "PreparedTrackingReader",
    "PreparedTrackingProvenance",
    "clear_shared_prepared_frame_cache",
    "map_edges_to_prepared",
    "map_offline_multipass_result_to_upright",
    "map_tracking_result_to_upright",
    "shared_prepared_frame_cache",
]
