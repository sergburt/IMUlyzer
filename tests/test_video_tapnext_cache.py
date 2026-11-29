"""Exact raw-pass reuse must not change scientific arrays or skip changed inputs."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from test_video_tapnext_corrections import edges
from test_video_processing_handoff import mapped_tab as _mapped_tab
from cervical_imu_lab.video.backends import neural_worker as worker
from cervical_imu_lab.video.backends.tapnext_cache import PassCache, cache_root
from cervical_imu_lab.video.backends.tapnext_corrections import build_correction_payload, load_correction_passes

mapped_tab = _mapped_tab


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    stats = {"loads": 0, "frames": 0, "fail_after": None}

    class Model:
        def track_frame(self, image, *, query_points_xy, state, autocast):
            stats["frames"] += 1
            if stats["fail_after"] is not None and stats["frames"] > stats["fail_after"]:
                raise RuntimeError("synthetic interruption")
            state = np.asarray(query_points_xy).copy() if state is None else state + float(image[0, 0, 0]) * .001
            return state, np.ones(len(state), bool), state

    def load(*args, **kwargs):
        stats["loads"] += 1
        return Model()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "tapnet.tapnextpp.votsp2026.model",
                        SimpleNamespace(TAPNextPP=SimpleNamespace(from_checkpoint=load)))
    monkeypatch.setattr(worker, "_torch_device", lambda _: None)
    monkeypatch.setattr(worker, "_torch_runtime_metadata", lambda *_: {})
    repo = tmp_path / "source" / "tapnet"
    repo.mkdir(parents=True)
    (repo / "model.py").write_text("# test runtime identity\n")
    manifest = SimpleNamespace(model_options={"roi_enabled": False}, model_variant="tapnextpp",
        checkpoint_path=tmp_path / "checkpoint", repository_root=repo.parent)
    manifest.runtime_identity = lambda: {"checkpoint_sha256": "a" * 64, "model_options": manifest.model_options,
                                        "model_variant": manifest.model_variant}
    frames = np.zeros((8, 96, 128, 3), np.uint8)
    frames[:, :, :, 2] = np.arange(8)[:, None, None]
    initial = [replace(e, frame_index=0) for e in edges()]
    indices = np.arange(8)
    corrections = build_correction_payload(initial, {
        2: [replace(initial[0], frame_index=2)],
        4: [replace(initial[0], frame_index=4)]}, indices, frames.shape[1:3], 8.)
    payload = {"tapnext_corrections": corrections, "frame_indices": indices.tolist(),
               "timestamps_s": (indices * .1).tolist(), "output_directory": tmp_path,
               "request_id": "first-run", "cache_context": {"source_sha256": "b" * 64, "preprocessing": {}}}
    queries = np.concatenate([e.endpoints_xy for e in initial])

    def run():
        return worker._run_tapnext_corrected(frames, queries, manifest, payload)

    return SimpleNamespace(run=run, frames=frames, queries=queries, payload=payload, manifest=manifest,
                           stats=stats, repo=repo, initial=initial)


def assert_equal_results(first, second, first_passes, second_passes):
    for a, b in zip(first[:3], second[:3], strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(first_passes) == len(second_passes)
    for a, b in zip(first_passes, second_passes, strict=True):
        for key in ("raw_model_tracks_xy", "model_point_visibility", "model_point_confidence"):
            np.testing.assert_array_equal(a[key], b[key])


def passes(s, result):
    return load_correction_passes(s.payload["output_directory"], result[3], s.payload["tapnext_corrections"])


def test_cold_warm_and_forced_fresh_are_exact(scenario):
    s = scenario
    cold = s.run()
    cold_passes = passes(s, cold)
    assert cold[3]["pass_cache"]["computed_passes"] == 6
    assert s.stats["loads"] == 1
    before = s.stats["frames"]
    s.payload["request_id"] = "second-run"
    warm = s.run()
    assert s.stats["frames"] == before and s.stats["loads"] == 1
    assert warm[3]["pass_cache"]["reused_passes"] == 6
    assert warm[3]["tapnext_corrections"]["loaded_model_count"] == 0
    assert all(p["origin_request_id"] == "first-run" for p in warm[3]["pass_cache"]["passes"])
    assert_equal_results(cold, warm, cold_passes, passes(s, warm))
    s.payload["reuse_pass_cache"] = False
    fresh = s.run()
    assert fresh[3]["pass_cache"]["computed_passes"] == 6
    assert_equal_results(cold, fresh, cold_passes, passes(s, fresh))


def test_edit_one_review_reuses_only_identical_passes(scenario):
    s = scenario
    s.run()
    for anchor in s.payload["tapnext_corrections"]["anchors"]:
        if anchor["frame_index"] == 2:
            anchor["endpoints_xy"][0][0] += 1.
    cached = s.run()
    cached_passes = passes(s, cached)
    # ROI is disabled: changing a query only changes the two passes seeded there.
    assert cached[3]["pass_cache"]["reused_passes"] == 4
    assert cached[3]["pass_cache"]["computed_passes"] == 2
    s.payload["reuse_pass_cache"] = False
    fresh = s.run()
    assert_equal_results(cached, fresh, cached_passes, passes(s, fresh))


@pytest.mark.parametrize("change", ["pixels", "time", "source", "profile", "model", "source_code", "resolution"])
def test_changed_inputs_invalidate_matching_passes(scenario, change):
    s = scenario
    s.run()
    if change == "pixels":
        s.frames[:] += 1
    elif change == "time":
        s.payload["timestamps_s"] = [t + 1 for t in s.payload["timestamps_s"]]
    elif change == "source":
        s.payload["cache_context"]["source_sha256"] = "c" * 64
    elif change == "profile":
        s.payload["cache_context"]["preprocessing"]["profile"] = "changed"
    elif change == "source_code":
        (s.repo / "model.py").write_text("# changed runtime source\n")
    else:
        s.manifest.model_options[change] = 512
    result = s.run()
    assert result[3]["pass_cache"]["reused_passes"] == 0


def test_interruption_keeps_completed_passes_and_resumes(scenario):
    s = scenario
    s.stats["fail_after"] = 12  # baseline + first directional pass complete; next interrupted
    with pytest.raises(RuntimeError, match="interruption"):
        s.run()
    assert len(list(cache_root().rglob("*.npz"))) == 2
    s.stats["fail_after"] = None
    resumed = s.run()
    resumed_passes = passes(s, resumed)
    assert resumed[3]["pass_cache"]["reused_passes"] == 2
    s.payload["reuse_pass_cache"] = False
    fresh = s.run()
    assert_equal_results(resumed, fresh, resumed_passes, passes(s, fresh))


def test_corrupt_entry_is_recomputed_without_discarding_other_passes(scenario):
    s = scenario
    first = s.run()
    key = first[3]["pass_cache"]["passes"][0]["key"]
    path = cache_root() / key[:2] / (key + ".npz")
    path.write_bytes(b"incomplete interrupted record")
    result = s.run()
    assert result[3]["pass_cache"]["reused_passes"] == 5
    assert result[3]["pass_cache"]["computed_passes"] == 1
    assert s.run()[3]["pass_cache"]["reused_passes"] == 6


def test_cache_write_failure_does_not_fail_tracking(scenario, monkeypatch):
    s = scenario
    blocker = Path(s.payload["output_directory"]) / "blocked-cache"
    blocker.write_text("not a directory")
    monkeypatch.setenv("CERVICAL_IMU_TAPNEXT_CACHE_ROOT", str(blocker))
    result = s.run()
    assert result[3]["pass_cache"]["computed_passes"] == 6


def test_modified_numeric_array_fails_digest_and_is_recomputed(scenario):
    s = scenario
    first = s.run()
    key = first[3]["pass_cache"]["passes"][0]["key"]
    path = cache_root() / key[:2] / (key + ".npz")
    with np.load(path, allow_pickle=False) as archive:
        values = {name: archive[name].copy() for name in archive.files}
    values["tracks"][0, 0, 0] += 10.
    np.savez(path, **values)
    result = s.run()
    assert result[3]["pass_cache"]["reused_passes"] == 5
    np.testing.assert_array_equal(first[0], result[0])


def test_baseline_only_result_is_reused_when_reviews_are_added(scenario):
    s = scenario
    roi, queries, origin, _ = worker._prepare_roi(s.frames, s.queries, s.manifest)
    jobs = [dict(roi=roi, queries=queries, origin=origin, sequence=list(range(len(s.frames))),
                 holder="baseline", direction="forward", stage="baseline_inference", details={})]
    baseline, audit, _ = worker._run_tapnext_jobs(s.frames, s.manifest, s.payload, jobs)
    assert audit["computed_passes"] == 1
    corrected = s.run()
    assert corrected[3]["pass_cache"]["reused_passes"] == 1
    assert corrected[3]["pass_cache"]["passes"][0]["reused"]
    np.testing.assert_array_equal(baseline[0][0], corrected[0])


def test_no_verified_identity_never_reuses_cache(scenario):
    s = scenario
    s.run()
    s.payload.pop("cache_context")
    assert s.run()[3]["pass_cache"]["reused_passes"] == 0


def test_cold_plan_and_warm_plan_are_published(scenario):
    s = scenario
    s.run()
    s.run()
    status = json.loads((s.payload["output_directory"] / "pass-cache-status.json").read_text())
    assert status["reused_passes"] == 6 and status["pending_passes"] == 0
    assert status["estimated_inference_remaining_s"] == 0


def test_identity_uses_only_selected_frames_and_queries(scenario):
    s = scenario
    cache = PassCache(s.frames, s.payload, s.manifest, {})
    first = cache.identity([0, 1], s.queries[:2], (0, 0), (96, 128), holder="S1", direction="forward")
    s.frames[7] += 1
    other = PassCache(s.frames, s.payload, s.manifest, {})
    assert first == other.identity([0, 1], s.queries[:2], (0, 0), (96, 128), holder="S1", direction="forward")
    assert first != other.identity([1, 0], s.queries[:2], (0, 0), (96, 128), holder="S1", direction="reverse")


def test_warm_cache_preserves_fusion_validity_and_geometry(scenario):
    from test_video_tapnext_corrections import profile
    from cervical_imu_lab.video.backends.neural_protocol import PointTrackingPrediction
    from cervical_imu_lab.video.backends.tapnext import TAPNextTracker
    s = scenario

    def fused(raw):
        metadata = {**raw[3], "tapnext_correction_passes": passes(s, raw)}
        tracker = TAPNextTracker(predictor=lambda *args, **kwargs: PointTrackingPrediction(*raw[:3], metadata))
        reviewed = {i: [replace(s.initial[0], frame_index=i)] for i in (2, 4)}
        return tracker.track(s.frames, s.initial, profile(), frame_indices=s.payload["frame_indices"],
                             timestamps_s=s.payload["timestamps_s"], reviewed_keyframes=reviewed)

    cold = fused(s.run())
    warm = fused(s.run())
    for key in ("endpoints_xy", "centers_xy", "orientation_rad", "confidence", "valid",
                "observation_source", "endpoint_observed"):
        np.testing.assert_array_equal(getattr(cold, key), getattr(warm, key))


def test_add_review_keeps_unaffected_intervals(scenario):
    s = scenario
    s.run()
    reviewed = {i: [replace(s.initial[0], frame_index=i)] for i in (2, 3, 4)}
    s.payload["tapnext_corrections"] = build_correction_payload(s.initial, reviewed,
        np.asarray(s.payload["frame_indices"]), s.frames.shape[1:3], 8.)
    result = s.run()
    # Baseline, the first bidirectional interval and the tail are untouched.
    assert result[3]["pass_cache"]["reused_passes"] == 4
    assert result[3]["pass_cache"]["computed_passes"] == 4


def test_pass_cache_choice_roundtrip_and_applicability(qtbot, tmp_path, mapped_tab):
    from cervical_imu_lab.ui.video_backend_controls import refresh
    from cervical_imu_lab.ui.video_setup import save_video_setup, load_video_setup
    tab = mapped_tab
    assert tab.pass_cache_checkbox.isChecked()
    refresh(tab, "tapnext", reviewed=True, klt=False, smoothing=False)
    assert not tab.pass_cache_checkbox.isHidden()
    with qtbot.waitSignal(tab.annotationSessionChanged):
        tab.pass_cache_checkbox.setChecked(False)
    saved = save_video_setup(tab, tmp_path / "cache-choice.videosetup.json")
    tab.pass_cache_checkbox.setChecked(True)
    load_video_setup(tab, saved)
    assert not tab.pass_cache_checkbox.isChecked()
    refresh(tab, "klt", reviewed=True, klt=True, smoothing=True)
    assert tab.pass_cache_checkbox.isHidden()
    tab.shutdown()
