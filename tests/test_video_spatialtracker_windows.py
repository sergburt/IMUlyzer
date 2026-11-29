"""Headless linkage tests: no model, GPU, video decoder, or network."""

import numpy as np
import pytest

from cervical_imu_lab.video.backends._spatialtracker_windows import (
    WINDOW_POLICY_ID,
    build_handoff,
    compare_overlap,
    plan_windows,
    stitch_windows,
)


def window(start=0, end=6):
    frames = np.arange(start, end, dtype=np.int64)
    xy = np.ones((len(frames), 16, 2), dtype=np.float64) * 20
    xy[:, :, 0] += frames[:, None]
    return {"frame_indices": frames, "timestamps_s": frames.astype(np.float64) / 30,
            "tracks_xy": xy, "valid": np.ones((len(frames), 16), dtype=bool),
            "endpoint_indices": np.arange(16, dtype=np.int64),
            "visibility_scores": np.ones((len(frames), 16)) * 0.9,
            "confidence": np.ones((len(frames), 16)) * 0.8}


def drop(data, row, endpoint):
    data["valid"][row, endpoint] = False
    data["tracks_xy"][row, endpoint] = np.nan


@pytest.mark.parametrize("count", range(3, 101))
def test_plan_coverage_and_tail(count):
    planned = plan_windows(count)
    assert planned[0][0] == 0 and planned[-1][1] == count
    assert all(3 <= end - start <= 6 for start, end in planned)
    for (start, end), (next_start, next_end) in zip(planned, planned[1:], strict=False):
        assert start < next_start < end < next_end
    assert set().union(*(set(range(start, end)) for start, end in planned)) == set(range(count))


def test_tail_shift_and_policy():
    assert plan_windows(11) == [(0, 6), (4, 10), (5, 11)]
    assert plan_windows(3) == [(0, 3)]
    assert plan_windows(30)[-1] == (24, 30)
    assert WINDOW_POLICY_ID == "overlap_predicted_handoff_no_recovery_v1"


@pytest.mark.parametrize("args", [(2,), (True,), (3.0,), (9, 17), (9, 2), (9, 6, 0),
                                  (9, 6, 6), (9, 6, False), (-1,), (9, 6, 1.5)])
def test_plan_invalid(args):
    with pytest.raises(ValueError):
        plan_windows(*args)


def test_handoff_exact_frame_missing_never_substituted_and_copies():
    data = window()
    drop(data, 4, 3)  # Valid on both adjacent frames: must not interpolate or recover.
    result = build_handoff(data, 4, width=100, height=100)
    assert result["source_frame_index"] == 4
    assert result["query_points_xy"].dtype == np.float64
    assert not result["active_endpoint_mask"][3]
    assert np.isnan(result["query_points_xy"][3]).all()
    assert result["query_origin"][3] == "missing"
    assert result["query_origin"][2] == "predicted_handoff"
    np.testing.assert_array_equal(result["query_points_xy"][2], data["tracks_xy"][4, 2])
    result["query_points_xy"][2] = 0
    assert data["tracks_xy"][4, 2, 0] == 24


def test_singleton_and_all_missing_handoff():
    data = window()
    drop(data, 4, slice(1, None))
    assert build_handoff(data, 4, width=100, height=100)["active_endpoint_mask"].sum() == 1
    drop(data, 4, 0)
    result = build_handoff(data, 4, width=100, height=100)
    assert not result["active_endpoint_mask"].any()
    assert np.isnan(result["query_points_xy"]).all()


def test_known_overlap_tail_loss_suppresses_reseeding_not_earlier_loss():
    data = window()
    drop(data, 5, 3)  # Present at seed frame 4, but lost in the known overlap tail.
    drop(data, 1, 2)  # An earlier loss outside the overlap does not suppress this handoff.
    result = build_handoff(data, 4, width=100, height=100)
    assert not result["active_endpoint_mask"][3]
    assert np.isnan(result["query_points_xy"][3]).all()
    assert result["active_endpoint_mask"][2]
    np.testing.assert_array_equal(result["query_points_xy"][2], data["tracks_xy"][4, 2])


@pytest.mark.parametrize("fault", ["ids", "shape", "valid_dtype", "nan_valid", "finite_missing",
                                   "duplicate_frame", "time_order", "time_nan", "frame_dtype",
                                   "negative_xy", "out_of_range"])
def test_handoff_rejects_invalid_contract(fault):
    data = window()
    if fault == "ids":
        data["endpoint_indices"] = data["endpoint_indices"][::-1]
    elif fault == "shape":
        data["tracks_xy"] = data["tracks_xy"][:, :1]
    elif fault == "valid_dtype":
        data["valid"] = data["valid"].astype(int)
    elif fault == "nan_valid":
        data["tracks_xy"][0, 0] = np.nan
    elif fault == "finite_missing":
        data["valid"][0, 0] = False
    elif fault == "duplicate_frame":
        data["frame_indices"][1] = 0
    elif fault == "time_order":
        data["timestamps_s"][1] = 0
    elif fault == "time_nan":
        data["timestamps_s"][0] = np.nan
    elif fault == "frame_dtype":
        data["frame_indices"] = data["frame_indices"].astype(float)
    elif fault == "negative_xy":
        data["tracks_xy"][0, 0] = -1
    elif fault == "out_of_range":
        data["tracks_xy"][0, 0] = 100
    with pytest.raises(ValueError):
        build_handoff(data, 4, width=100, height=100)


def test_handoff_requires_observed_frame():
    with pytest.raises(ValueError, match="exactly once"):
        build_handoff(window(), 6, width=100, height=100)


def test_seam_metrics_only_common_valid():
    old, new = window(), window(4, 10)
    new["tracks_xy"][:, 2] += [3, 4]
    drop(old, slice(None), 3)
    report = compare_overlap(old, new)
    assert report["common_frame_indices"] == [4, 5]
    assert report["common_valid_count"] == 30
    assert report["max_disagreement_px"] == 5
    assert report["per_endpoint_max_disagreement_px"][2] == 5
    assert report["per_endpoint_max_disagreement_px"][3] is None


def test_empty_seam_and_timestamp_disagreement():
    report = compare_overlap(window(), window(6, 12))
    assert report["common_valid_count"] == 0 and report["max_disagreement_px"] is None
    old, new = window(), window(4, 10)
    new["timestamps_s"] += 0.001
    with pytest.raises(ValueError, match="timestamps"):
        compare_overlap(old, new)


def test_stitch_first_wins_no_blending_or_gap_fill():
    old, new = window(), window(4, 10)
    drop(old, 4, 3)
    new["tracks_xy"] += 7
    expected = window(0, 10)
    result = stitch_windows([old, new], expected["frame_indices"], expected["timestamps_s"])
    np.testing.assert_array_equal(result["tracks_xy"][:6], old["tracks_xy"])
    np.testing.assert_array_equal(result["tracks_xy"][6:], new["tracks_xy"][2:])
    assert not result["valid"][4, 3]  # A later valid prediction does not replace missing first output.
    np.testing.assert_array_equal(result["source_window_index"], [0] * 6 + [1] * 4)
    result["tracks_xy"][0, 0] = 0
    assert old["tracks_xy"][0, 0, 0] == 20


def test_single_window_stitch():
    data = window()
    result = stitch_windows([data], data["frame_indices"], data["timestamps_s"])
    np.testing.assert_array_equal(result["confidence"], data["confidence"])


@pytest.mark.parametrize("fault", ["gap", "redundant", "reorder", "missing_end", "wrong_pts",
                                   "wrong_frames", "empty", "score_shape", "confidence_range"])
def test_stitch_rejects_bad_coverage_or_arrays(fault):
    expected = window(0, 10)
    windows = [window(), window(4, 10)]
    if fault == "gap":
        windows[1] = window(7, 10)
    elif fault == "redundant":
        windows.insert(1, window())
    elif fault == "reorder":
        windows.reverse()
    elif fault == "missing_end":
        windows.pop()
    elif fault == "wrong_pts":
        windows[1]["timestamps_s"] += 1e-8
    elif fault == "wrong_frames":
        windows[1]["frame_indices"][-1] = 10
    elif fault == "empty":
        windows = []
    elif fault == "score_shape":
        windows[1]["visibility_scores"] = np.ones(6)
    elif fault == "confidence_range":
        windows[1]["confidence"][0, 0] = 1.1
    with pytest.raises(ValueError):
        stitch_windows(windows, expected["frame_indices"], expected["timestamps_s"])
