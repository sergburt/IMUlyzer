"""Focused tests for native spatial ROI and scientific temporal markers."""

from __future__ import annotations

import numpy as np
import pytest

from cervical_imu_lab.video.selection import (
    FramePTS,
    FramePTSInterval,
    LockedSpatialSelection,
    PixelROI,
    SelectionProvenance,
    TemporalSelection,
)


def _timeline() -> tuple[np.ndarray, np.ndarray]:
    frames = np.arange(100, 200, dtype=np.int64)
    increments = np.where(np.arange(frames.size) % 2 == 0, 0.033, 0.034)
    timestamps = np.concatenate(([0.0], np.cumsum(increments[:-1])))
    return frames, timestamps


def _temporal_selection() -> TemporalSelection:
    frames, timestamps = _timeline()
    return TemporalSelection.from_timeline(
        frames,
        timestamps,
        analysis_start_frame=102,
        neutral_start_frame=104,
        neutral_reference_frame=105,
        neutral_end_frame=106,
        movement_onset_frame=110,
        movement_end_frame=190,
        analysis_stop_frame=195,
        source_video_sha256="a" * 64,
    )


def test_locked_native_roi_padding_fail_safe_expansion_and_round_trip() -> None:
    selection = LockedSpatialSelection(
        source_width=100,
        source_height=80,
        manual_roi=PixelROI(20, 10, 40, 30),
        padding_px=5,
        boundary_guard_px=4,
        fail_safe_padding_px=6,
        source_video_sha256="a" * 64,
    )
    assert selection.locked
    assert selection.manual_roi.xywh == (20, 10, 40, 30)
    assert selection.padded_roi.xywh == (15, 5, 50, 40)

    safe = selection.effective_roi(np.asarray([[30.0, 20.0], [50.0, 30.0]]))
    assert not safe.fail_safe_expanded
    assert safe.effective_roi == selection.padded_roi

    expanded = selection.effective_roi(np.asarray([[30.0, 20.0], [64.0, 30.0]]))
    assert expanded.fail_safe_expanded
    assert expanded.effective_roi.xywh == (15, 5, 60, 40)
    assert selection.manual_roi.xywh == (20, 10, 40, 30)  # locked source selection is unchanged

    coordinate_map = selection.coordinate_map(expanded, tracker_size_wh=(120, 80))
    source_points = np.asarray([[15.0, 5.0], [64.25, 30.75], [74.0, 44.0]])
    tracker_points = coordinate_map.source_to_tracker(source_points)
    np.testing.assert_allclose(coordinate_map.tracker_to_source(tracker_points), source_points)
    np.testing.assert_allclose(
        coordinate_map.roi_to_source(coordinate_map.source_to_roi(source_points)),
        source_points,
    )
    np.testing.assert_allclose(tracker_points[0], [0.5, 0.5])


def test_fail_safe_expansion_clips_to_source_and_rejects_invalid_observations() -> None:
    selection = LockedSpatialSelection(
        100,
        80,
        PixelROI(10, 10, 40, 30),
        boundary_guard_px=5,
        fail_safe_padding_px=10,
    )
    expanded = selection.effective_roi(np.asarray([[1.0, 20.0]]))
    assert expanded.fail_safe_expanded
    assert expanded.clipped_to_source
    assert expanded.effective_roi.x == 0
    with pytest.raises(ValueError, match="inside the native source frame"):
        selection.effective_roi(np.asarray([[-1.0, 20.0]]))


def test_cropping_returns_independent_pixels_and_does_not_rewrite_source() -> None:
    source = np.arange(8 * 10, dtype=np.uint16).reshape(8, 10)
    original = source.copy()
    selection = LockedSpatialSelection(10, 8, PixelROI(2, 3, 4, 3))
    cropped = selection.coordinate_map().crop_frame(source)
    cropped[:] = 0
    np.testing.assert_array_equal(source, original)
    assert cropped.shape == (3, 4)


def test_temporal_markers_use_actual_pts_are_independent_and_round_trip() -> None:
    frames, timestamps = _timeline()
    selection = _temporal_selection()
    selection.validate_against_timeline(frames, timestamps)
    assert selection.neutral_reference.frame_index == 105
    assert selection.neutral_reference.pts_s == timestamps[5]
    assert selection.analysis_start != selection.neutral_interval.start
    assert selection.analysis_stop != selection.movement_end
    assert np.count_nonzero(selection.analysis_mask(frames, timestamps)) == 94
    assert np.count_nonzero(selection.neutral_mask(frames, timestamps)) == 3
    selection.validate_minimum_margins(pre_motion_s=0.20, post_motion_s=0.15)

    restored = TemporalSelection.from_dict(selection.to_dict())
    assert restored == selection
    provenance = SelectionProvenance(
        LockedSpatialSelection(
            100,
            80,
            PixelROI(10, 10, 40, 30),
            source_video_sha256="a" * 64,
        ),
        selection,
    ).to_dict()
    assert provenance["transforms_are_independent"] is True
    assert provenance["spatial_transform"]["transform_kind"] == "spatial_native_pixel_roi"
    assert provenance["temporal_transform"]["transform_kind"] == "temporal_analysis_interval"


def test_temporal_validation_rejects_reordered_or_non_source_markers() -> None:
    frames, timestamps = _timeline()
    with pytest.raises(ValueError, match="temporal markers must follow"):
        TemporalSelection(
            analysis_start=FramePTS(102, timestamps[2]),
            neutral_interval=FramePTSInterval(
                FramePTS(104, timestamps[4]), FramePTS(106, timestamps[6])
            ),
            neutral_reference=FramePTS(105, timestamps[5]),
            movement_onset=FramePTS(110, timestamps[10]),
            movement_end=FramePTS(196, timestamps[96]),
            analysis_stop=FramePTS(195, timestamps[95]),
        )

    selection = _temporal_selection()
    altered_timestamps = timestamps.copy()
    altered_timestamps[5] += 0.001
    with pytest.raises(ValueError, match="differs from the source timeline"):
        selection.validate_against_timeline(frames, altered_timestamps)
    with pytest.raises(ValueError, match="post-motion margin"):
        selection.validate_minimum_margins(pre_motion_s=0.0, post_motion_s=1.0)


def test_spatial_and_temporal_provenance_cannot_silently_mix_sources() -> None:
    spatial = LockedSpatialSelection(
        100,
        80,
        PixelROI(10, 10, 40, 30),
        source_video_sha256="b" * 64,
    )
    with pytest.raises(ValueError, match="different source videos"):
        SelectionProvenance(spatial, _temporal_selection())

