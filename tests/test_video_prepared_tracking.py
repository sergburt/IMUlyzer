from __future__ import annotations

from dataclasses import replace

import numpy as np

from cervical_imu_lab.video.backends.offline_multipass import (
    HolderQualityMaps,
    NullReacquisitionHypothesis,
    OfflineMultipassResult,
    ReacquisitionCandidate,
    ReacquisitionHypothesisSet,
)
from cervical_imu_lab.video.io import VideoFrame, VideoMetadata
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.prepared_tracking import (
    PreparedTrackingReader,
    clear_shared_prepared_frame_cache,
    map_edges_to_prepared,
    map_offline_multipass_result_to_upright,
    map_tracking_result_to_upright,
    shared_prepared_frame_cache,
)
from cervical_imu_lab.video.preprocessing import PreprocessingConfig, PreprocessingProfile


class _Reader:
    def __init__(self) -> None:
        self.metadata = VideoMetadata(
            source_path="immutable.MOV",
            width_px=20,
            height_px=12,
            frame_count=2,
            duration_s=0.04,
            rotation_deg=0,
            average_rate_hz=25.0,
            time_base_s=0.04,
            start_time_s=0.0,
            source_sha256="a" * 64,
            presentation_pts=(100, 101),
            presentation_timestamps_s=(0.0, 0.04),
        )
        image = np.zeros((12, 20, 3), dtype=np.uint8)
        self.frames = (
            VideoFrame(0, 100, 0.0, image),
            VideoFrame(1, 101, 0.04, image),
        )
        self.frame_count = 2

    def frame(self, index: int) -> VideoFrame:
        return self.frames[index]

    def timestamps(self) -> np.ndarray:
        return np.asarray((0.0, 0.04))


def _result(profile: HolderGeometryProfile, endpoints: np.ndarray) -> TrackingResult:
    vector = endpoints[..., 1, :] - endpoints[..., 0, :]
    length = np.linalg.norm(vector, axis=2)
    tangent = vector / length[..., None]
    centres = np.mean(endpoints, axis=2) + length[..., None] / profile.edge_height_mm * (
        profile.center_offset_parallel_mm * tangent
    )
    return TrackingResult(
        backend_id="klt",
        sensor_ids=("S1",),
        frame_indices=np.asarray((0, 1)),
        timestamps_s=np.asarray((0.0, 0.04)),
        endpoints_xy=endpoints,
        centers_xy=centres,
        orientation_rad=np.arctan2(vector[..., 1], vector[..., 0]),
        confidence=np.ones((2, 1)),
        valid=np.ones((2, 1), dtype=bool),
        profile=profile,
        forward_backward_error_px=np.full((2, 1), 2.0),
    )


def test_prepared_tracking_round_trip_returns_upright_source_pixels() -> None:
    source = _Reader()
    config = PreprocessingConfig.preset(
        PreprocessingProfile.CLASSICAL_GRAY_CLAHE,
        roi_upright_xywh=(2, 1, 10, 8),
        output_size_wh=(20, 16),
    )
    reader = PreparedTrackingReader(source, config)
    edge = HolderEdge("S1", (4.0, 3.0), (4.0, 7.0), frame_index=0)
    prepared_edge = map_edges_to_prepared([edge], reader)[0]
    np.testing.assert_allclose(
        reader.coordinate_transform.prepared_to_upright(prepared_edge.endpoints_xy),
        edge.endpoints_xy,
    )

    endpoints = np.stack(
        (
            np.asarray(prepared_edge.endpoints_xy, dtype=float),
            np.asarray(prepared_edge.endpoints_xy, dtype=float) + (2.0, 0.0),
        )
    )[:, None, :, :]
    profile = HolderGeometryProfile(
        "holder", 10.0, center_offset_parallel_mm=2.0, sensor_ids=("S1",)
    )
    mapped = map_tracking_result_to_upright(_result(profile, endpoints), reader)
    np.testing.assert_allclose(mapped.endpoints_xy[0, 0], edge.endpoints_xy)
    np.testing.assert_allclose(mapped.endpoints_xy[1, 0, :, 0], np.asarray((5.0, 5.0)))
    np.testing.assert_allclose(mapped.forward_backward_error_px, 1.0)
    assert mapped.metadata["tracker_input_preprocessing"]["result_coordinate_space"] == (
        "upright_source_video_pixels"
    )


def test_shared_cache_is_bounded_and_clearable() -> None:
    clear_shared_prepared_frame_cache()
    source = _Reader()
    config = PreprocessingConfig.preset(PreprocessingProfile.OFF_ORIGINAL)
    reader = PreparedTrackingReader(source, config, cache=shared_prepared_frame_cache())
    reader.frame(0)
    assert shared_prepared_frame_cache().item_count == 1
    assert clear_shared_prepared_frame_cache() == 1
    assert shared_prepared_frame_cache().item_count == 0


def test_offline_multipass_mapping_restores_candidates_and_pixel_quality() -> None:
    source = _Reader()
    config = PreprocessingConfig.preset(
        PreprocessingProfile.CLASSICAL_GRAY_CLAHE,
        roi_upright_xywh=(2, 1, 10, 8),
        output_size_wh=(20, 16),
    )
    reader = PreparedTrackingReader(source, config)
    edge = HolderEdge("S1", (4.0, 3.0), (4.0, 7.0), frame_index=0)
    prepared_edge = map_edges_to_prepared([edge], reader)[0]
    endpoints = np.stack(
        (
            np.asarray(prepared_edge.endpoints_xy, dtype=float),
            np.asarray(prepared_edge.endpoints_xy, dtype=float) + (2.0, 0.0),
        )
    )[:, None, :, :]
    profile = HolderGeometryProfile("holder", 10.0, sensor_ids=("S1",))
    prepared_result = replace(
        _result(profile, endpoints), backend_id="offline_multipass_klt_ecc"
    )
    shape = (2, 1)
    quality = HolderQualityMaps(
        sensor_ids=("S1",),
        frame_indices=np.asarray((0, 1)),
        source_pts=np.asarray((100, 101)),
        forward_valid=np.ones(shape, dtype=bool),
        reverse_valid=np.ones(shape, dtype=bool),
        fused_valid=np.ones(shape, dtype=bool),
        forward_confidence=np.ones(shape),
        reverse_confidence=np.ones(shape),
        fused_confidence=np.ones(shape),
        forward_anchor_frame=np.zeros(shape, dtype=int),
        reverse_anchor_frame=np.ones(shape, dtype=int),
        forward_backward_error_px=np.full(shape, 2.0),
        support_point_count=np.full(shape, 12, dtype=int),
        edge_length_residual=np.zeros(shape),
        directional_disagreement_px=np.full(shape, 4.0),
        endpoint_observed_count=np.full(shape, 2, dtype=int),
        texture_quality=np.full(shape, 0.8),
        edge_strength_quality=np.full(shape, 0.8),
        blur_quality=np.full(shape, 0.8),
        saturation_quality=np.full(shape, 0.8),
        visibility_evidence_score=np.ones(shape),
        boundary_clipping_fraction=np.zeros(shape),
        diagnostic_quality_score=np.full(shape, 0.8),
    )
    candidate = ReacquisitionCandidate(
        candidate_id="1:S1:forward",
        branch="forward",
        frame_index=1,
        source_pts=101,
        timestamp_s=0.04,
        sensor_id="S1",
        endpoints_xy=endpoints[1, 0],
        confidence=0.9,
        quality_score=0.8,
        observation_source="observed",
        anchor_frame=0,
        rank=1,
    )
    hypothesis = ReacquisitionHypothesisSet(
        frame_index=1,
        source_pts=101,
        timestamp_s=0.04,
        sensor_id="S1",
        missing_reason="directional_disagreement",
        candidates=(candidate,),
        null_hypothesis=NullReacquisitionHypothesis(
            reason="retain missing pending review", rank=2
        ),
    )
    bundle = OfflineMultipassResult(
        source_pts=np.asarray((100, 101)),
        forward=prepared_result,
        reverse=prepared_result,
        fused=prepared_result,
        smoothed=prepared_result,
        quality_maps=quality,
        reacquisition_hypotheses=(hypothesis,),
        template_updates=(),
    )

    mapped = map_offline_multipass_result_to_upright(bundle, reader)

    np.testing.assert_allclose(mapped.fused.endpoints_xy[0, 0], edge.endpoints_xy)
    np.testing.assert_allclose(
        mapped.reacquisition_hypotheses[0].candidates[0].endpoints_xy,
        ((5.0, 3.0), (5.0, 7.0)),
    )
    np.testing.assert_allclose(mapped.quality_maps.forward_backward_error_px, 1.0)
    np.testing.assert_allclose(mapped.quality_maps.directional_disagreement_px, 2.0)
    np.testing.assert_array_equal(mapped.source_pts, (100, 101))
    assert mapped.metadata["evidence_coordinate_mapping"]["missing_masks_unchanged"] is True
