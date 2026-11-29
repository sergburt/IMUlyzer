"""Focused scientific-contract tests for the optional Advanced KLT backend."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from cervical_imu_lab.video.backends.advanced_klt import (
    AdvancedKLTConfig,
    AdvancedKLTTracker,
    _DirectionalPass,
)
from cervical_imu_lab.video.backends.base import TrackingConfig
from cervical_imu_lab.video.backends.klt import KLTTracker
from cervical_imu_lab.video.backends.registry import get_backend, list_backends
from cervical_imu_lab.video.comparison import compare_angle_series
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.persistence import export_tracking_results


class _ArrayVideoReader:
    """Small seekable reader exercising Advanced KLT's real public API."""

    def __init__(self, images: list[np.ndarray], *, frame_rate_hz: float = 30.0) -> None:
        self._frames = tuple(
            SimpleNamespace(
                index=index,
                timestamp_s=index / frame_rate_hz,
                image_rgb=image,
            )
            for index, image in enumerate(images)
        )
        self.frame_count = len(self._frames)
        self._timestamps = np.arange(self.frame_count, dtype=np.float64) / frame_rate_hz

    def timestamps(self) -> np.ndarray:
        return self._timestamps.copy()

    def iter_frames(
        self,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
    ):
        limit = self.frame_count if stop is None else min(int(stop), self.frame_count)
        yield from self._frames[int(start) : limit : int(stride)]


def _advanced_motion_fixture() -> tuple[
    _ArrayVideoReader,
    tuple[HolderEdge, ...],
    HolderGeometryProfile,
    HolderEdge,
]:
    """Generate two textured rigid holders translating without anatomical priors."""

    sensor_ids = ("S1", "S8")
    images: list[np.ndarray] = []
    initial: list[HolderEdge] = []
    reviewed_s1: HolderEdge | None = None
    for frame in range(8):
        image = np.zeros((180, 220, 3), dtype=np.uint8)
        for holder, sensor_id in enumerate(sensor_ids):
            x = 55 + 90 * holder + 2 * frame
            y = 45 + 20 * holder + frame
            cv2.rectangle(image, (x, y - 3), (x + 16, y + 33), (80 + 50 * holder,) * 3, -1)
            cv2.line(image, (x, y + 30), (x, y), (245, 245, 245), 2)
            cv2.circle(image, (x + 6, y + 6), 2, (220, 180, 80), -1)
            cv2.circle(image, (x + 12, y + 18), 2, (160, 240, 190), -1)
            cv2.line(image, (x + 3, y + 25), (x + 13, y + 23), (130, 130, 250), 1)
            edge = HolderEdge(sensor_id, (x, y + 30), (x, y), frame_index=frame)
            if frame == 0:
                initial.append(edge)
            if frame == 5 and sensor_id == "S1":
                reviewed_s1 = edge
        # A high-contrast unrelated image outlier must not change either
        # holder identity because it is outside both identity-bounded masks.
        if frame == 3:
            cv2.circle(image, (105, 150), 8, (255, 255, 255), -1)
        images.append(image)
    assert reviewed_s1 is not None
    profile = HolderGeometryProfile(
        name="known synthetic 30 mm holders",
        edge_height_mm=30.0,
        center_offset_normal_mm=5.0,
        sensor_ids=sensor_ids,
    )
    return _ArrayVideoReader(images), tuple(initial), profile, reviewed_s1


def _center_and_angle(
    endpoints: np.ndarray,
    profile: HolderGeometryProfile,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive the model fields exactly as the rigid-holder contract requires."""

    vector = endpoints[..., 1, :] - endpoints[..., 0, :]
    length = np.linalg.norm(vector, axis=-1)
    tangent = np.divide(
        vector,
        length[..., None],
        out=np.full_like(vector, np.nan),
        where=length[..., None] > 1e-12,
    )
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
    center = np.mean(endpoints, axis=-2) + length[..., None] / profile.edge_height_mm * (
        profile.center_offset_parallel_mm * tangent
        + profile.facing_sign * profile.center_offset_normal_mm * normal
    )
    angle = np.arctan2(vector[..., 1], vector[..., 0])
    return center, angle


def _result_with_separate_temporal_representation() -> TrackingResult:
    """Build one raw result whose derived smoothing preserves an internal gap."""

    profile = HolderGeometryProfile(
        name="known synthetic holder",
        edge_height_mm=10.0,
        center_offset_parallel_mm=1.0,
        center_offset_normal_mm=3.0,
        sensor_ids=("S1", "S8"),
    )
    samples = 6
    holders = 2
    raw = np.full((samples, holders, 2, 2), np.nan, dtype=np.float64)
    valid = np.ones((samples, holders), dtype=bool)
    valid[3, 0] = False
    for frame in range(samples):
        for holder in range(holders):
            if not valid[frame, holder]:
                continue
            x = 20.0 + 12.0 * holder + frame + (1.4 if frame == 2 else 0.0)
            y = 40.0 + 2.0 * holder
            raw[frame, holder] = ((x, y + 10.0), (x, y))

    smoothed = raw.copy()
    # Deliberately different, weakly regularized translations on observed
    # samples.  The invalid sample remains NaN and cannot be bridged.
    smoothed[:, 1, :, 0] -= np.asarray((0.0, 0.1, -0.2, 0.2, -0.1, 0.0))[:, None]
    smoothed[:3, 0, :, 0] -= np.asarray((0.0, 0.3, 0.7))[:, None]
    smoothed[4:, 0, :, 0] -= np.asarray((0.2, 0.0))[:, None]

    raw_center, raw_angle = _center_and_angle(raw, profile)
    smooth_center, smooth_angle = _center_and_angle(smoothed, profile)
    confidence = np.where(valid, 0.8, 0.0)
    endpoint_observed = np.repeat(valid[..., None], 2, axis=-1)
    observation_source = np.where(valid, "bidirectional_fusion_klt", "missing")
    return TrackingResult(
        backend_id="advanced_klt",
        sensor_ids=profile.sensor_ids,
        frame_indices=np.arange(100, 100 + samples),
        timestamps_s=np.arange(samples, dtype=np.float64) / 30.0,
        endpoints_xy=raw,
        centers_xy=raw_center,
        orientation_rad=raw_angle,
        confidence=confidence,
        valid=valid,
        profile=profile,
        forward_backward_error_px=np.where(valid, 0.2, np.nan),
        support_point_count=np.where(valid, 12, 0),
        edge_length_ratio=np.where(valid, 1.0, np.nan),
        endpoint_observed=endpoint_observed,
        observation_source=observation_source,
        smoothed_endpoints_xy=smoothed,
        smoothed_centers_xy=smooth_center,
        smoothed_orientation_rad=smooth_angle,
        metadata={
            "algorithm": "advanced_klt",
            "raw_observations_preserved": True,
            "temporal_smoothing": {
                "derived_representation_only": True,
                "gap_preserving": True,
            },
        },
    )


def _ecc_images(shift_xy: tuple[int, int] = (3, 2)) -> tuple[np.ndarray, np.ndarray]:
    reference = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(reference, (45, 32), (58, 68), 80, -1)
    cv2.line(reference, (45, 65), (45, 35), 240, 2)
    for point, value in (
        ((50, 38), 220),
        ((55, 45), 160),
        ((49, 54), 200),
        ((56, 62), 130),
    ):
        cv2.circle(reference, point, 2, value, -1)
    transform = np.asarray(
        ((1.0, 0.0, shift_xy[0]), (0.0, 1.0, shift_xy[1])),
        dtype=np.float32,
    )
    current = cv2.warpAffine(reference, transform, reference.shape[::-1])
    return reference, current


def test_ecc_maps_reference_edge_in_the_observed_image_direction() -> None:
    reference, current = _ecc_images((3, 2))
    profile = HolderGeometryProfile(
        name="known ECC holder",
        edge_height_mm=30.0,
        sensor_ids=("S1",),
    )
    reference_edge = HolderEdge("S1", (45, 65), (45, 35), frame_index=0)
    # KLT is already close but one pixel short in x. ECC should refine from
    # (47, *) toward the actually observed current-image edge at (48, *).
    predicted_edge = HolderEdge("S1", (47, 67), (47, 37), frame_index=1)
    tracker = AdvancedKLTTracker(
        AdvancedKLTConfig(
            ecc_motion_model="euclidean",
            ecc_minimum_correlation=0.10,
            ecc_maximum_endpoint_shift_px=3.0,
        )
    )

    outcome = tracker._refine_with_ecc(
        reference,
        current,
        reference_edge,
        predicted_edge,
        profile,
    )

    assert outcome.accepted is True
    assert outcome.reason == "accepted"
    assert outcome.correlation > 0.99
    expected = reference_edge.endpoints_xy + np.asarray((3.0, 2.0))
    np.testing.assert_allclose(outcome.edge.endpoints_xy, expected, atol=0.08)
    assert np.mean(outcome.edge.endpoints_xy[:, 0]) > np.mean(predicted_edge.endpoints_xy[:, 0])


def test_ecc_rejects_out_of_bound_warp_and_retains_raw_klt_edge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference, current = _ecc_images((0, 0))
    profile = HolderGeometryProfile(
        name="known ECC holder",
        edge_height_mm=30.0,
        sensor_ids=("S1",),
    )
    reference_edge = HolderEdge("S1", (45, 65), (45, 35), frame_index=0)
    predicted_edge = HolderEdge("S1", (45, 65), (45, 35), frame_index=1)
    malicious_warp = np.asarray(((1.0, 0.0, 6.0), (0.0, 1.0, 0.0)), dtype=np.float32)
    monkeypatch.setattr(
        cv2,
        "findTransformECC",
        lambda *_args, **_kwargs: (0.999, malicious_warp.copy()),
    )
    tracker = AdvancedKLTTracker(
        AdvancedKLTConfig(ecc_maximum_endpoint_shift_px=1.5)
    )

    outcome = tracker._refine_with_ecc(
        reference,
        current,
        reference_edge,
        predicted_edge,
        profile,
    )

    assert outcome.accepted is False
    assert outcome.reason == "endpoint_shift_bound"
    assert outcome.maximum_endpoint_shift_px == pytest.approx(6.0)
    assert outcome.edge is predicted_edge
    np.testing.assert_array_equal(outcome.edge.endpoints_xy, predicted_edge.endpoints_xy)


def test_euclidean_ecc_preserves_the_current_klt_edge_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reference, current = _ecc_images((0, 0))
    profile = HolderGeometryProfile(
        name="known ECC holder",
        edge_height_mm=30.0,
        sensor_ids=("S1",),
    )
    reference_edge = HolderEdge("S1", (45.0, 65.0), (45.0, 35.0), frame_index=0)
    # KLT reports an apparent 10% scale increase. Euclidean ECC may refine
    # midpoint and direction, but must not silently reset this evidence to the
    # 30 px anchor length.
    predicted_edge = HolderEdge("S1", (45.0, 66.5), (45.0, 33.5), frame_index=1)
    identity_warp = np.asarray(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float32)
    monkeypatch.setattr(
        cv2,
        "findTransformECC",
        lambda *_args, **_kwargs: (0.999, identity_warp.copy()),
    )
    tracker = AdvancedKLTTracker(
        AdvancedKLTConfig(
            ecc_motion_model="euclidean",
            ecc_maximum_endpoint_shift_px=3.0,
        )
    )

    outcome = tracker._refine_with_ecc(
        reference,
        current,
        reference_edge,
        predicted_edge,
        profile,
    )

    assert outcome.accepted is True
    assert outcome.edge.length_px == pytest.approx(predicted_edge.length_px, abs=1.0e-9)
    assert outcome.edge.length_px != pytest.approx(reference_edge.length_px, abs=1.0e-9)
    assert outcome.scale_ratio == pytest.approx(1.0, abs=1.0e-9)


def test_ecc_identity_voronoi_mask_excludes_the_adjacent_holder() -> None:
    mask = np.full((21, 21), 255, dtype=np.uint8)
    selected_midpoint = np.asarray((50.0, 50.0))
    local_centre = np.asarray((10.0, 10.0))
    adjacent = HolderEdge("S2", (58.0, 55.0), (58.0, 45.0), frame_index=1)

    clipped = AdvancedKLTTracker._clip_mask_to_identity_voronoi(
        mask,
        predicted_midpoint=selected_midpoint,
        local_centre=local_centre,
        other_edges=(adjacent,),
        guard_px=0.75,
    )

    # Global x=53 is still uniquely closer to S1; x=54 lies inside the guard
    # region at the holder boundary and is therefore excluded.
    assert clipped[10, 13] == 255
    assert clipped[10, 14] == 0
    assert 0 < np.count_nonzero(clipped) < np.count_nonzero(mask)


def test_track_video_accepts_partial_reviewed_keyframes_and_fuses_real_directional_motion() -> None:
    reader, initial, profile, reviewed_s1 = _advanced_motion_fixture()
    tracker = AdvancedKLTTracker(
        AdvancedKLTConfig(
            klt=TrackingConfig(
                support_search_radius_px=10,
                support_points_per_holder=24,
            ),
            ecc_minimum_correlation=0.20,
            ecc_maximum_endpoint_shift_px=2.5,
            temporal_smoothing_minimum_run_frames=3,
        )
    )

    result = tracker.track_video(
        reader,
        initial,
        profile,
        start_frame=0,
        stop_frame=7,
        reviewed_keyframes={5: (reviewed_s1,)},
    )

    assert result.backend_id == "advanced_klt"
    assert result.valid.all()
    assert result.metadata["reviewed_keyframes"] == {
        "0": ("S1", "S8"),
        "5": ("S1",),
    }
    assert result.metadata["bidirectional_fusion"]["bounded_fusions"] > 0
    assert result.metadata["ecc_refinement"]["forward"]["S1"]["accepted"] > 0
    s1 = result.sensor_index("S1")
    s8 = result.sensor_index("S8")
    np.testing.assert_array_equal(result.endpoints_xy[5, s1], reviewed_s1.endpoints_xy)
    assert result.endpoint_observed[5, s1].all()
    # The partial keyframe fixes only S1; S8 remains a directional observation.
    assert result.valid[5, s8]
    assert result.has_temporal_smoothing
    np.testing.assert_array_equal(result.smoothed_endpoints_xy[5, s1], reviewed_s1.endpoints_xy)
    assert result.metadata["temporal_smoothing"]["raw_observations_modified"] is False
    assert result.metadata["independent_ground_truth"] is False
    assert result.observation_source is not None
    assert np.all(result.observation_source[result.valid] != "missing")


def test_enhanced_klt_uses_reviewed_bidirectional_bounds_without_ecc() -> None:
    reader, initial, profile, reviewed_s1 = _advanced_motion_fixture()
    tracker = KLTTracker(
        TrackingConfig(
            support_search_radius_px=10,
            support_points_per_holder=24,
        )
    )

    result = tracker.track_video(
        reader,
        initial,
        profile,
        start_frame=0,
        stop_frame=7,
        reviewed_keyframes={5: (reviewed_s1,)},
    )

    assert result.backend_id == "klt"
    assert result.metadata["implementation_version"] == "enhanced_klt_v3"
    contract = result.metadata["enhanced_klt_reviewed_processing"]
    assert contract == {
        "mode": "reviewed_keyframe_bounded_bidirectional",
        "later_reviewed_keyframes_present": True,
        "bounded_forward_backward_tracking": True,
        "excessive_directional_disagreement_is_missing": True,
        "temporal_smoothing_is_optional_derived_output": True,
        "temporal_smoothing_fills_gaps": False,
        "ecc_enabled": False,
    }
    assert result.metadata["ecc_refinement"]["enabled"] is False
    assert result.metadata["bidirectional_fusion"]["directional_disagreement_is_missing"] is True
    assert result.metadata["bidirectional_fusion"]["bounded_fusions"] > 0
    assert result.has_temporal_smoothing
    s1 = result.sensor_index("S1")
    np.testing.assert_array_equal(result.endpoints_xy[5, s1], reviewed_s1.endpoints_xy)
    np.testing.assert_array_equal(result.smoothed_endpoints_xy[5, s1], reviewed_s1.endpoints_xy)


def test_enhanced_klt_without_later_keyframe_preserves_forward_reference_mode() -> None:
    reader, initial, profile, _reviewed_s1 = _advanced_motion_fixture()

    result = KLTTracker(TrackingConfig()).track_video(
        reader,
        initial,
        profile,
        start_frame=0,
        stop_frame=7,
    )

    contract = result.metadata["enhanced_klt_reviewed_processing"]
    assert result.backend_id == "klt"
    assert contract["mode"] == "original_forward_with_immutable_reference"
    assert contract["later_reviewed_keyframes_present"] is False
    assert contract["bounded_forward_backward_tracking"] is False
    assert result.metadata["reference_correction"]["enabled"] is True
    assert result.metadata["bidirectional_fusion"]["enabled"] is False
    assert result.metadata["ecc_refinement"]["enabled"] is False
    assert result.has_temporal_smoothing


def _directional_fixture(
    endpoints: np.ndarray,
    valid: np.ndarray,
    *,
    anchor_frame: np.ndarray,
) -> _DirectionalPass:
    return _DirectionalPass(
        endpoints_xy=endpoints,
        confidence=np.where(valid, 0.9, 0.0),
        valid=valid,
        forward_backward_error_px=np.where(valid, 0.2, np.nan),
        support_point_count=np.where(valid, 8, 0),
        edge_length_ratio=np.where(valid, 1.0, np.nan),
        endpoint_observed=np.repeat(valid[..., None], 2, axis=-1),
        observation_source=np.where(valid, "klt_consensus", "missing"),
        anchor_frame=anchor_frame,
        metadata={"ecc_refinement": {}},
    )


def test_bidirectional_outlier_is_missing_while_partial_keyframe_is_exact() -> None:
    profile = HolderGeometryProfile(
        name="known fusion holders",
        edge_height_mm=10.0,
        sensor_ids=("S1", "S8"),
    )
    start, stop = 10, 14
    initial = (
        HolderEdge("S1", (20, 50), (20, 40), frame_index=start),
        HolderEdge("S8", (50, 50), (50, 40), frame_index=start),
    )
    reviewed_s1 = HolderEdge("S1", (24, 50), (24, 40), frame_index=stop)
    shape = (stop - start + 1, 2)
    forward_endpoints = np.full((*shape, 2, 2), np.nan, dtype=np.float64)
    backward_endpoints = np.full_like(forward_endpoints, np.nan)
    forward_valid = np.ones(shape, dtype=bool)
    backward_valid = np.ones(shape, dtype=bool)
    for row in range(shape[0]):
        forward_endpoints[row, 0] = ((20 + row, 50), (20 + row, 40))
        forward_endpoints[row, 1] = ((50 + row, 50), (50 + row, 40))
        backward_endpoints[row] = forward_endpoints[row] + (0.4, 0.0)
    # A directional identity/outlier disagreement larger than the declared
    # bound must become missing, never a plausible-looking averaged sample.
    backward_endpoints[3, 0] += (12.0, 0.0)
    forward_anchor = np.full(shape, start, dtype=np.int64)
    backward_anchor = np.full(shape, stop, dtype=np.int64)
    tracker = AdvancedKLTTracker(
        AdvancedKLTConfig(fusion_maximum_endpoint_disagreement_px=3.0)
    )
    fused = tracker._fuse_directional_passes(
        _directional_fixture(forward_endpoints, forward_valid, anchor_frame=forward_anchor),
        _directional_fixture(backward_endpoints, backward_valid, anchor_frame=backward_anchor),
        profile.sensor_ids,
        {start: initial, stop: (reviewed_s1,)},
        initial,
        start,
        stop,
    )

    assert fused["metadata"]["bounded_fusions"] > 0
    assert fused["metadata"]["rejected_directional_disagreement"] == 1
    assert not fused["valid"][3, 0]
    assert np.isnan(fused["endpoints_xy"][3, 0]).all()
    np.testing.assert_array_equal(fused["endpoints_xy"][-1, 0], reviewed_s1.endpoints_xy)
    # S8 has no reviewed endpoint at the partial keyframe and is still fused.
    assert fused["valid"][-1, 1]
    assert not fused["endpoint_observed"][-1, 1].any()

    reviewed_mask = tracker._reviewed_mask(
        profile.sensor_ids,
        {start: initial, stop: (reviewed_s1,)},
        start,
        stop,
    )
    smooth_endpoints, smooth_centers, smooth_angles, smooth_metadata = (
        tracker._temporally_smooth(
            fused["endpoints_xy"],
            fused["valid"],
            fused["confidence"],
            np.arange(start, stop + 1),
            np.arange(shape[0], dtype=np.float64) / 30.0,
            reviewed_mask,
            profile,
        )
    )
    assert np.isnan(smooth_endpoints[3, 0]).all()
    assert np.isnan(smooth_centers[3, 0]).all()
    assert np.isnan(smooth_angles[3, 0])
    assert smooth_metadata["invalid_frames_remain_nan"] is True


def test_enhanced_klt_rejects_excessive_directional_disagreement_as_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = HolderGeometryProfile(
        name="known enhanced fusion holders",
        edge_height_mm=10.0,
        sensor_ids=("S1", "S8"),
    )
    start, stop = 10, 14
    initial = (
        HolderEdge("S1", (20, 50), (20, 40), frame_index=start),
        HolderEdge("S8", (50, 50), (50, 40), frame_index=start),
    )
    reviewed_s1 = HolderEdge("S1", (24, 50), (24, 40), frame_index=stop)
    shape = (stop - start + 1, 2)
    forward_endpoints = np.full((*shape, 2, 2), np.nan, dtype=np.float64)
    backward_endpoints = np.full_like(forward_endpoints, np.nan)
    valid = np.ones(shape, dtype=bool)
    for row in range(shape[0]):
        forward_endpoints[row, 0] = ((20 + row, 50), (20 + row, 40))
        forward_endpoints[row, 1] = ((50 + row, 50), (50 + row, 40))
        backward_endpoints[row] = forward_endpoints[row] + (0.4, 0.0)
    backward_endpoints[3, 0] += (12.0, 0.0)
    passes = iter(
        (
            _directional_fixture(
                forward_endpoints,
                valid,
                anchor_frame=np.full(shape, start, dtype=np.int64),
            ),
            _directional_fixture(
                backward_endpoints,
                valid,
                anchor_frame=np.full(shape, stop, dtype=np.int64),
            ),
        )
    )
    monkeypatch.setattr(
        AdvancedKLTTracker,
        "_directional_pass",
        lambda *_args, **_kwargs: next(passes),
    )
    blank_video = _ArrayVideoReader(
        [np.zeros((80, 100, 3), dtype=np.uint8) for _ in range(stop + 1)]
    )

    result = KLTTracker().track_video(
        blank_video,
        initial,
        profile,
        start_frame=start,
        stop_frame=stop,
        reviewed_keyframes={stop: (reviewed_s1,)},
    )

    assert result.backend_id == "klt"
    assert result.metadata["bidirectional_fusion"]["rejected_directional_disagreement"] == 1
    assert not result.valid[3, 0]
    assert np.isnan(result.endpoints_xy[3, 0]).all()
    assert np.isnan(result.smoothed_endpoints_xy[3, 0]).all()
    assert result.observation_source[3, 0] == "missing"
    np.testing.assert_array_equal(result.endpoints_xy[-1, 0], reviewed_s1.endpoints_xy)


def test_temporal_representation_is_readonly_rigid_and_preserves_missing_gaps() -> None:
    result = _result_with_separate_temporal_representation()

    assert result.has_temporal_smoothing is True
    for array in (
        result.endpoints_xy,
        result.centers_xy,
        result.orientation_rad,
        result.smoothed_endpoints_xy,
        result.smoothed_centers_xy,
        result.smoothed_orientation_rad,
    ):
        assert array is not None
        assert array.flags.writeable is False

    assert np.isnan(result.endpoints_xy[3, 0]).all()
    assert np.isnan(result.smoothed_endpoints_xy[3, 0]).all()
    assert np.isnan(result.smoothed_centers_xy[3, 0]).all()
    assert np.isnan(result.smoothed_orientation_rad[3, 0])

    raw_length = np.linalg.norm(
        result.endpoints_xy[..., 1, :] - result.endpoints_xy[..., 0, :], axis=-1
    )
    smooth_length = np.linalg.norm(
        result.smoothed_endpoints_xy[..., 1, :]
        - result.smoothed_endpoints_xy[..., 0, :],
        axis=-1,
    )
    np.testing.assert_allclose(smooth_length[result.valid], raw_length[result.valid], atol=1e-12)

    with pytest.raises(ValueError):
        result.smoothed_centers_xy[0, 0, 0] = -1.0


def test_temporally_smoothed_view_never_mutates_or_relabels_raw_source() -> None:
    result = _result_with_separate_temporal_representation()
    raw_before = result.endpoints_xy.copy()
    raw_source_before = result.observation_source.copy()

    view = result.temporally_smoothed_view()

    np.testing.assert_allclose(result.endpoints_xy, raw_before, equal_nan=True)
    np.testing.assert_allclose(view.endpoints_xy, result.smoothed_endpoints_xy, equal_nan=True)
    assert not np.allclose(
        result.endpoints_xy[result.valid],
        view.endpoints_xy[result.valid],
    )
    assert view.backend_id == "advanced_klt"
    assert view.metadata["selected_representation"] == "temporally_smoothed_derived"
    assert view.metadata["raw_observations_preserved_in_source_result"] is True
    assert view.has_temporal_smoothing is False
    assert view.endpoint_observed is not None
    assert not view.endpoint_observed.any()
    assert view.observation_source is not None
    assert np.all(view.observation_source[view.valid] == "temporally_smoothed_derived")
    assert np.all(view.observation_source[~view.valid] == "missing")
    np.testing.assert_array_equal(result.observation_source, raw_source_before)


def test_temporal_smoothing_contract_rejects_filling_an_unobserved_gap() -> None:
    result = _result_with_separate_temporal_representation()
    smoothed = result.smoothed_endpoints_xy.copy()
    smoothed[3, 0] = ((23.0, 50.0), (23.0, 40.0))
    centers, angles = _center_and_angle(smoothed, result.profile)

    with pytest.raises(ValueError, match="preserve invalid holder frames as missing"):
        TrackingResult(
            backend_id=result.backend_id,
            sensor_ids=result.sensor_ids,
            frame_indices=result.frame_indices,
            timestamps_s=result.timestamps_s,
            endpoints_xy=result.endpoints_xy,
            centers_xy=result.centers_xy,
            orientation_rad=result.orientation_rad,
            confidence=result.confidence,
            valid=result.valid,
            profile=result.profile,
            smoothed_endpoints_xy=smoothed,
            smoothed_centers_xy=centers,
            smoothed_orientation_rad=angles,
        )


def test_advanced_export_keeps_raw_and_smoothed_arrays_columns_and_provenance_distinct(
    tmp_path: Path,
) -> None:
    result = _result_with_separate_temporal_representation()

    angle = compare_angle_series(
        result.timestamps_s,
        np.linspace(0.0, 5.0, result.frame_count),
        result.timestamps_s,
        np.linspace(0.0, 5.0, result.frame_count),
        video_visible=np.all(result.valid, axis=1),
        video_representation="temporally_smoothed_derived",
    )
    outputs = export_tracking_results(
        tmp_path,
        result,
        comparison=angle,
        include_figures=False,
    )

    with np.load(outputs["arrays"]) as payload:
        assert "endpoints_xy_px" in payload
        assert "smoothed_endpoints_xy_px" in payload
        assert "s8_relative_positions_mm" in payload
        assert "smoothed_s8_relative_positions_mm" in payload
        assert "observation_source" in payload
        np.testing.assert_allclose(payload["endpoints_xy_px"], result.endpoints_xy, equal_nan=True)
        np.testing.assert_allclose(
            payload["smoothed_endpoints_xy_px"],
            result.smoothed_endpoints_xy,
            equal_nan=True,
        )
        assert not np.shares_memory(
            payload["endpoints_xy_px"], payload["smoothed_endpoints_xy_px"]
        )
        np.testing.assert_array_equal(payload["observation_source"], result.observation_source)

    with outputs["observations"].open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
        fieldnames = tuple(rows[0])
    assert {
        "lower_x_px",
        "sensing_center_x_px",
        "smoothed_lower_x_px",
        "smoothed_sensing_center_x_px",
        "s8_relative_x_mm",
        "smoothed_s8_relative_x_mm",
        "observation_source",
    }.issubset(fieldnames)
    observed = next(row for row in rows if row["frame_index"] == "102" and row["sensor_id"] == "S1")
    assert float(observed["lower_x_px"]) != float(observed["smoothed_lower_x_px"])
    missing = next(row for row in rows if row["frame_index"] == "103" and row["sensor_id"] == "S1")
    assert missing["observed"] == "False"
    assert missing["lower_x_px"] == ""
    assert missing["smoothed_lower_x_px"] == ""
    assert missing["observation_source"] == "missing"

    with outputs["angle_disagreement"].open(newline="", encoding="utf-8") as stream:
        angle_rows = list(csv.DictReader(stream))
    assert {row["video_representation"] for row in angle_rows} == {
        "temporally_smoothed_derived"
    }

    provenance = json.loads(outputs["provenance"].read_text(encoding="utf-8"))
    assert provenance["backend_id"] == "advanced_klt"
    assert provenance["temporal_smoothing"] == {
        "available": True,
        "raw_observations_preserved": True,
        "derived_representation_only": True,
        "validity_mask_shared_with_raw": True,
        "metric_positions_available": True,
        "metric_positions_unavailable_reason": None,
    }
    assert provenance["tracking_metadata"]["raw_observations_preserved"] is True
    assert provenance["tracking_metadata"]["temporal_smoothing"]["gap_preserving"] is True
    assert provenance["comparison_scope"]["video_representation"] == (
        "temporally_smoothed_derived"
    )
    assert provenance["observation_source_counts_per_sensor"]["S1"]["missing"] == 1


def test_enhanced_klt_registry_identity_and_result_contract_remain_compatible() -> None:
    options = {option.id: option for option in list_backends()}
    assert options["klt"].display_name == "Enhanced KLT / rigid holder patch (OpenCV)"
    assert options["advanced_klt"].display_name == "Advanced KLT"
    assert options["advanced_klt"].available is True
    assert isinstance(get_backend("klt"), KLTTracker)
    assert isinstance(get_backend("advanced_klt"), AdvancedKLTTracker)
