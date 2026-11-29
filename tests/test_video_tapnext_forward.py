"""Causal, holder-local correction boundaries and exact incremental equivalence."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from test_video_tapnext_cache import scenario as _scenario, passes, assert_equal_results
from test_video_tapnext_corrections import profile

from cervical_imu_lab.video.backends.neural_protocol import PointTrackingPrediction
from cervical_imu_lab.video.backends.tapnext import TAPNextTracker, tapnext_baseline_view
from cervical_imu_lab.video.backends.tapnext_corrections import (
    BASELINE_FIELDS, build_correction_payload, correction_schedule, validate_correction_payload,
)

scenario = _scenario


def configure(s, reviewed=None):
    if reviewed is None:
        reviewed = {2: [replace(s.initial[0], frame_index=2), replace(s.initial[1], frame_index=2)],
                    4: [replace(s.initial[0], frame_index=4)],
                    6: [replace(s.initial[1], frame_index=6)]}
    s.reviewed = reviewed
    s.payload["tapnext_corrections"] = build_correction_payload(
        s.initial, reviewed, np.asarray(s.payload["frame_indices"]), s.frames.shape[1:3], 8.,
        mode="forward_only")
    return s


def fused(s, raw, mutate=None):
    metadata = {**raw[3], "tapnext_correction_passes": passes(s, raw)}
    if mutate:
        mutate(metadata)
    tracker = TAPNextTracker(predictor=lambda *a, **kw: PointTrackingPrediction(*raw[:3], metadata))
    return tracker.track(s.frames, s.initial, profile(), frame_indices=s.payload["frame_indices"],
                         timestamps_s=s.payload["timestamps_s"], reviewed_keyframes=s.reviewed,
                         correction_mode="forward_only")


def assert_fresh_equal(s, incremental):
    recorded = passes(s, incremental)
    cached_result = fused(s, incremental)
    s.payload["reuse_pass_cache"] = False
    fresh = s.run()
    assert_equal_results(incremental, fresh, recorded, passes(s, fresh))
    fresh_result = fused(s, fresh)
    for field in BASELINE_FIELDS:
        np.testing.assert_array_equal(getattr(cached_result, field), getattr(fresh_result, field))


def test_schedule_uses_only_current_coordinates_and_partitions_each_holder(scenario):
    s = configure(scenario)
    payload = s.payload["tapnext_corrections"]
    schedule = correction_schedule(payload, s.payload["frame_indices"])
    for holder in range(8):
        rows = [r for r in schedule if r["holder_index"] == holder]
        assert [f for row in rows for f in row["frame_indices"]] == list(range(8))
        assert all(row["direction"] == "forward" for row in rows)
        assert all(row["roi_anchor_points_xy"] == row["endpoints_xy"] for row in rows)
    old = deepcopy(schedule[0])
    for anchor in payload["anchors"]:
        if anchor["frame_index"] == 2 and anchor["holder_index"] == 0:
            anchor["endpoints_xy"][0][0] += 20
    assert correction_schedule(payload, s.payload["frame_indices"])[0] == old


def test_cold_warm_fresh_exact_and_all_anchors_honored(scenario):
    s = configure(scenario)
    cold = s.run()
    cold_passes = passes(s, cold)
    warm = s.run()
    assert warm[3]["pass_cache"]["computed_passes"] == 0
    assert warm[3]["pass_cache"]["loaded_model_count"] == 0
    assert_equal_results(cold, warm, cold_passes, passes(s, warm))
    result = fused(s, warm)
    for anchor in s.payload["tapnext_corrections"]["anchors"]:
        row, col = anchor["frame_index"], anchor["holder_index"]
        np.testing.assert_array_equal(result.endpoints_xy[row, col], anchor["endpoints_xy"])
        assert result.endpoint_observed[row, col].all()
    assert result.observation_source[3, 0] == "tapnext_corrected_forward_prediction"
    assert "no reverse" in result.metadata["tapnext_corrections"]["agreement_policy"]
    assert_fresh_equal(s, warm)


def test_edit_reference_recomputes_only_its_holder_outgoing_interval(scenario):
    s = configure(scenario)
    s.manifest.model_options.update(roi_enabled=True, roi_min_size_px=32, roi_margin_px=4)
    s.run()
    edited = deepcopy(s.reviewed)
    edited[2][0] = replace(edited[2][0], lower_xy=(13., 60.), upper_xy=(13., 40.))
    configure(s, edited)
    result = s.run()
    audit = result[3]["pass_cache"]
    computed = [p for p in audit["passes"] if not p["reused"]]
    assert [(p["holder"], p["first_frame"], p["last_frame"]) for p in computed] == [("S1", 2, 3)]
    assert all(p["execution_elapsed_s"] >= 0 for p in audit["passes"])
    assert_fresh_equal(s, result)


@pytest.mark.parametrize("change,count", [("add", 2), ("delete", 1), ("move", 2)])
def test_reference_topology_changes_only_affected_holder_intervals(scenario, change, count):
    s = configure(scenario)
    s.run()
    reviewed = deepcopy(s.reviewed)
    if change == "add":
        reviewed[3] = [replace(s.initial[0], frame_index=3)]
    else:
        reviewed[2] = [reviewed[2][1]]  # Keep S2 at the same reviewed frame.
        if change == "move":
            reviewed[3] = [replace(s.initial[0], frame_index=3)]
    configure(s, reviewed)
    result = s.run()
    computed = [p for p in result[3]["pass_cache"]["passes"] if not p["reused"]]
    assert len(computed) == count
    assert all(p["holder"] == "S1" and p["last_frame"] < 4 for p in computed)
    assert_fresh_equal(s, result)


def test_switch_mode_reuses_only_uncorrected_baseline(scenario):
    s = scenario
    old = s.run()
    configure(s)
    new = s.run()
    assert new[3]["pass_cache"]["reused_passes"] == 1
    for left, right in zip(old[:3], new[:3], strict=True):
        np.testing.assert_array_equal(left, right)
    baseline = tapnext_baseline_view(fused(s, new))
    for field in BASELINE_FIELDS:
        np.testing.assert_array_equal(getattr(baseline, field),
                                     fused(s, new).metadata["tapnext_baseline_result"][field])


@pytest.mark.parametrize("change", ["model", "preprocessing", "video", "crop"])
def test_settings_changes_invalidate_forward_passes(scenario, change):
    s = configure(scenario)
    s.run()
    if change == "model":
        s.manifest.model_options["resolution"] = 512
    elif change == "preprocessing":
        s.payload["cache_context"]["preprocessing"]["profile"] = "gray"
    elif change == "video":
        s.payload["cache_context"]["source_sha256"] = "c" * 64
    else:
        s.manifest.model_options.update(roi_enabled=True, roi_margin_px=5, roi_min_size_px=32)
    assert s.run()[3]["pass_cache"]["reused_passes"] == 0


def test_missing_observations_do_not_fall_back_to_valid_baseline(scenario):
    s = configure(scenario)
    raw = s.run()
    def missing(metadata):
        for row in metadata["tapnext_correction_passes"]:
            if row["holder_index"] == 0 and row["anchor_frame_index"] == 2:
                row["model_point_visibility"][1] = False
    result = fused(s, raw, missing)
    assert tapnext_baseline_view(result).valid[3, 0]
    assert not result.valid[3, 0]
    assert np.isnan(result.endpoints_xy[3, 0]).all()
    assert result.confidence[3, 0] == 0
    assert result.observation_source[3, 0] == "missing"
    assert result.valid[2, 0] and result.valid[4, 0]


def test_single_frame_tail_and_initial_only_holders(scenario):
    s = configure(scenario, {7: [replace(scenario.initial[0], frame_index=7)]})
    rows = correction_schedule(s.payload["tapnext_corrections"], s.payload["frame_indices"])
    assert rows[1]["frame_indices"] == [7]
    result = fused(s, s.run())
    np.testing.assert_array_equal(result.endpoints_xy[7, 0], s.reviewed[7][0].endpoints_xy)
    configure(s, {})
    result = fused(s, s.run())
    assert len(result.metadata["tapnext_correction_passes"]) == 8


def test_malformed_forward_mode_fails_closed(scenario):
    s = configure(scenario)
    payload = deepcopy(s.payload["tapnext_corrections"])
    payload["anchors"] = [a for a in payload["anchors"] if a["holder_index"] != 7]
    with pytest.raises(ValueError, match="eight"):
        validate_correction_payload(payload, "tapnext", s.payload["frame_indices"], s.frames.shape[1:3])
    payload["state_reset_policy"] = "carry_previous"
    with pytest.raises(ValueError, match="reset"):
        validate_correction_payload(payload, "tapnext", s.payload["frame_indices"], s.frames.shape[1:3])
