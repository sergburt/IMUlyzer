"""Reviewed TAPNext anchoring, raw evidence, identity and fresh-state worker tests."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.video.backends.neural_protocol import NeuralRuntimeManifest, PointTrackingPrediction
from cervical_imu_lab.video.backends.neural_worker import _run_tapnext_corrected, _tapnext_pass
from cervical_imu_lab.video.backends.tapnext import TAPNextTracker, tapnext_baseline_view
from cervical_imu_lab.video.backends.tapnext_corrections import (
    BASELINE_FIELDS,
    build_correction_payload,
    correction_schedule,
    load_correction_passes,
)
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile


def edges():
    return tuple(
        HolderEdge(f"S{i + 1}", (10.0 + i * 10, 60.0), (10.0 + i * 10, 40.0), frame_index=10)
        for i in range(8)
    )


def profile():
    return HolderGeometryProfile(
        name="test measured", edge_height_mm=20.0, center_offset_parallel_mm=1.0, center_offset_normal_mm=3.0
    )


def tracked(*, disagreement=False, invisible=False, reviewed=None, mutate=None):
    initial = edges()
    frames = [np.zeros((96, 128, 3), np.uint8) for _ in range(5)]
    captured = {}

    def runner(request, **kwargs):
        captured["request"] = request
        tracks = np.broadcast_to(request.query_points_xy, (5, 16, 2)).copy() + 1
        visible = np.ones((5, 16), bool)
        visible[2, 4] = False  # baseline missingness for an uncorrected holder
        metadata = {}
        if request.tapnext_corrections:
            passes = []
            for spec in correction_schedule(request.tapnext_corrections, request.frame_indices):
                xy = np.broadcast_to(
                    initial[spec["holder_index"]].endpoints_xy, (len(spec["frame_indices"]), 2, 2)
                ).copy()
                vis = np.ones(xy.shape[:2], bool)
                if disagreement and spec["direction"] == "reverse":
                    xy += 30
                if invisible and spec["direction"] == "reverse":
                    vis[:] = False
                passes.append(
                    dict(
                        spec,
                        raw_model_tracks_xy=xy,
                        model_point_visibility=vis,
                        model_point_confidence=vis.astype(float),
                    )
                )
            metadata = dict(tapnext_corrections=request.tapnext_corrections, tapnext_correction_passes=passes)
        if mutate:
            mutate(metadata)
        return PointTrackingPrediction(tracks, visible, visible.astype(float), metadata)

    correction = replace(initial[0], frame_index=40, lower_xy=(16.0, 60.0), upper_xy=(16.0, 40.0))
    result = TAPNextTracker(predictor=runner).track(
        frames,
        initial,
        profile(),
        frame_indices=[10, 20, 30, 40, 50],
        timestamps_s=[0, 0.1, 0.2, 0.3, 0.4],
        reviewed_keyframes={40: [correction]} if reviewed is None else reviewed,
    )
    return result, captured, correction


def test_correction_exact_anchors_raw_baseline_and_partial_holder_preservation():
    result, captured, correction = tracked()
    np.testing.assert_array_equal(result.endpoints_xy[3, 0], correction.endpoints_xy)
    assert result.observation_source[3, 0] == "investigator_reviewed_correction_keyframe"
    assert result.endpoint_observed[3, 0].all()
    assert not result.endpoint_observed[1:3].any()
    assert not result.endpoint_observed[3, 1:].any()
    assert result.observation_source[1, 0] == "tapnext_corrected_bidirectional_agreement"
    assert result.observation_source[4, 0] == "tapnext_corrected_forward_prediction"
    baseline = tapnext_baseline_view(result)
    assert baseline.metadata["tapnext_representation"] == "baseline"
    for key in BASELINE_FIELDS:
        np.testing.assert_array_equal(getattr(result, key)[:, 1:], getattr(baseline, key)[:, 1:])
    assert not baseline.valid[2, 2]
    np.testing.assert_array_equal(
        result.metadata["raw_model_tracks_xy"], baseline.metadata["raw_model_tracks_xy"]
    )
    assert baseline.observation_source[3, 0] != "investigator_reviewed_correction_keyframe"
    assert len(result.metadata["tapnext_correction_passes"]) == 3
    assert {a["sensor_id"] for a in captured["request"].tapnext_corrections["anchors"]} == {"S1"}


@pytest.mark.parametrize("mode", ["disagreement", "invisible"])
def test_disagreement_or_single_direction_invisibility_remains_missing(mode):
    result, _, correction = tracked(**{mode: True})
    assert not result.valid[1:3, 0].any()
    assert np.isnan(result.endpoints_xy[1:3, 0]).all()
    assert result.valid[3, 0]
    np.testing.assert_array_equal(result.endpoints_xy[3, 0], correction.endpoints_xy)


@pytest.mark.parametrize(
    "case",
    [
        "absent_frame",
        "wrong_frame",
        "unknown",
        "duplicate",
        "invisible",
        "outside",
        "conflict",
        "float_frame",
    ],
)
def test_invalid_reviewed_mapping_fails_before_prediction(case):
    initial = edges()
    edge = replace(initial[0], frame_index=30)
    reviewed = {30: [edge]}
    if case == "absent_frame":
        reviewed = {35: [replace(edge, frame_index=35)]}
    if case == "wrong_frame":
        reviewed = {40: [edge]}
    if case == "unknown":
        reviewed = {30: [replace(edge, sensor_id="unmapped")]}
    if case == "duplicate":
        reviewed = {30: [edge, edge]}
    if case == "invisible":
        reviewed = {30: [replace(edge, visible=False)]}
    if case == "outside":
        reviewed = {30: [replace(edge, lower_xy=(-1, 60))]}
    if case == "conflict":
        reviewed = {10: [replace(initial[0], lower_xy=(11, 60))]}
    if case == "float_frame":
        reviewed = {30.5: [edge]}
    with pytest.raises(ValueError):
        tracked(reviewed=reviewed)


def test_ignored_corrections_or_wrong_pass_identity_fail_closed():
    with pytest.raises(RuntimeError, match="acknowledge"):
        tracked(mutate=lambda metadata: metadata.clear())

    def swap(metadata):
        metadata["tapnext_correction_passes"][0]["point_indices"] = [2, 3]

    with pytest.raises(RuntimeError, match="identity"):
        tracked(mutate=swap)


def test_absent_reviewed_frame_is_rejected_even_for_empty_holder_selection():
    with pytest.raises(ValueError, match="absent"):
        tracked(reviewed={35: []})


def test_multi_anchor_schedule_identity_and_no_predicted_queries():
    initial = edges()
    reviewed = {
        30: [replace(initial[0], frame_index=30)],
        50: [replace(initial[0], frame_index=50), replace(initial[4], frame_index=50)],
    }
    indices = np.array([10, 20, 30, 40, 50, 60])
    payload = build_correction_payload(initial, reviewed, indices, (96, 128), 8)
    schedule = correction_schedule(payload, indices)
    assert len(schedule) == 8
    assert schedule[1]["frame_indices"] == [30, 20, 10]
    assert schedule[3]["frame_indices"] == [50, 40, 30]
    assert schedule[-1]["point_indices"] == [8, 9]
    assert {tuple(p["point_indices"]) for p in schedule} == {(0, 1), (8, 9)}


def test_worker_pass_fresh_state_partial_queries_rgb_bgr_and_copying():
    class Model:
        def __init__(self):
            self.calls = []
            self.buffer = np.zeros((2, 2))

        def track_frame(self, image, *, query_points_xy, state, autocast):
            self.calls.append((image.copy(), query_points_xy, state))
            if state is None:
                self.buffer[:] = query_points_xy
            else:
                self.buffer[:] += 1
            return self.buffer, np.ones(2, bool), len(self.calls)

    model = Model()
    frames = np.zeros((3, 20, 20, 3), np.uint8)
    frames[:, :, :, 0] = np.arange(3)[:, None, None] + 5
    queries = np.array([[2.0, 4.0], [2.0, 10.0]])
    manifest = SimpleNamespace(model_options={}, model_variant="tapnextpp")
    raw, visible, _, _ = _tapnext_pass(model, frames, queries, manifest)
    reverse, _, _, _ = _tapnext_pass(model, frames[::-1], queries + 3, manifest)
    assert model.calls[0][2] is None and model.calls[3][2] is None
    assert model.calls[1][1] is None and model.calls[4][1] is None
    assert model.calls[0][0][0, 0].tolist() == [0, 0, 5]
    assert model.calls[3][0][0, 0].tolist() == [0, 0, 7]
    np.testing.assert_array_equal(raw[0], queries)
    np.testing.assert_array_equal(raw[2], queries + 2)
    np.testing.assert_array_equal(reverse[0], queries + 3)
    assert visible.shape == (3, 2)


def test_disk_protocol_additive_payload_and_missing_evidence_fail_closed(tmp_path):
    result, captured, _ = tracked()
    request = captured["request"]
    path = request.write_json(tmp_path / "request.json")
    payload = json.loads(path.read_text())
    assert payload["tapnext_corrections"]["version"] == "tapnext_reviewed_bidirectional_v1"
    assert len(payload["query_points_xy"]) == 16
    with pytest.raises(RuntimeError, match="acknowledge"):
        load_correction_passes(tmp_path, {}, request.tapnext_corrections)
    with pytest.raises(RuntimeError, match="raw"):
        load_correction_passes(
            tmp_path, {"tapnext_corrections": request.tapnext_corrections}, request.tapnext_corrections
        )


def test_corrected_worker_loads_model_once_and_uses_memmap_views(tmp_path, monkeypatch):
    import cervical_imu_lab.video.backends.neural_worker as worker

    calls = []

    class Model:
        def track_frame(self, image, *, query_points_xy, state, autocast):
            if state is None:
                calls.append(np.asarray(query_points_xy).copy())
                state = np.asarray(query_points_xy).copy()
            return state, np.ones(len(state), bool), state

    loaded = []

    def from_checkpoint(*args, **kwargs):
        loaded.append(True)
        return Model()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "tapnet.tapnextpp.votsp2026.model",
        SimpleNamespace(TAPNextPP=SimpleNamespace(from_checkpoint=from_checkpoint)),
    )
    monkeypatch.setattr(worker, "_torch_device", lambda manifest: None)
    monkeypatch.setattr(worker, "_torch_runtime_metadata", lambda torch, device: {})
    original = worker._prepare_roi
    mapped = []

    def prepare(frames, queries, manifest):
        mapped.append(isinstance(frames, np.memmap))
        return original(frames, queries, manifest)

    monkeypatch.setattr(worker, "_prepare_roi", prepare)
    frames = np.memmap(tmp_path / "frames.bin", dtype=np.uint8, mode="w+", shape=(5, 96, 128, 3))
    frames[:] = 0
    initial = edges()
    indices = np.array([10, 20, 30, 40, 50])
    corrections = build_correction_payload(
        initial, {40: [replace(initial[0], frame_index=40)]}, indices, frames.shape[1:3], 8
    )
    payload = dict(tapnext_corrections=corrections, frame_indices=indices, output_directory=tmp_path)
    manifest = SimpleNamespace(
        model_options={"roi_enabled": False}, model_variant="tapnextpp", checkpoint_path=tmp_path / "unused"
    )
    baseline_xy, _, _, metadata = _run_tapnext_corrected(
        frames,
        np.concatenate([edge.endpoints_xy for edge in initial]),
        manifest,
        payload,
    )
    assert len(loaded) == 1
    assert [len(query) for query in calls] == [16, 2, 2, 2]
    assert mapped == [True, True, True, True]
    assert baseline_xy.shape == (5, 16, 2)
    passes = load_correction_passes(tmp_path, metadata, corrections)
    assert len(passes) == 3
    assert passes[1]["frame_indices"] == [40, 30, 20, 10]
    assert passes[1]["fresh_recurrent_state"]


def test_old_external_worker_cannot_silently_ignore_correction_request(tmp_path):
    initial = edges()
    np.save(
        tmp_path / "baseline_xy.npy",
        np.broadcast_to(np.concatenate([edge.endpoints_xy for edge in initial]), (3, 16, 2)),
    )
    np.save(tmp_path / "baseline_visible.npy", np.ones((3, 16), bool))
    np.save(tmp_path / "baseline_confidence.npy", np.ones((3, 16)))
    worker_path = tmp_path / "legacy_worker.py"
    worker_path.write_text(
        "import json, sys, pathlib, shutil\n"
        "p=json.loads(pathlib.Path(sys.argv[2]).read_text())\n"
        "o=pathlib.Path(p['output_directory'])\n"
        "shutil.copy('baseline_xy.npy',o/'tracks_xy.npy')\n"
        "shutil.copy('baseline_visible.npy',o/'visible.npy')\n"
        "shutil.copy('baseline_confidence.npy',o/'confidence.npy')\n"
        "(o/'response.json').write_text(json.dumps(dict(protocol_version=1,request_id=p['request_id'],"
        "status='ok',metadata={})))\n",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "checkpoint.bin"
    checkpoint.write_bytes(b"test")
    manifest = NeuralRuntimeManifest(
        backend_id="tapnext",
        model_variant="tapnextpp",
        python_executable=sys.executable,
        worker_script=worker_path,
        repository_root=tmp_path,
        repository_url="https://example.invalid/test",
        repository_commit="test",
        checkpoint_path=checkpoint,
        checkpoint_sha256=sha256(b"test").hexdigest(),
        device="cpu",
        validated=True,
        manifest_path=tmp_path / "unused_manifest.json",
    )
    initial = edges()
    with pytest.raises(RuntimeError, match="acknowledge"):
        TAPNextTracker(runtime=manifest).track(
            [np.zeros((96, 128, 3), np.uint8)] * 3,
            initial,
            profile(),
            reviewed_keyframes={12: [replace(initial[0], frame_index=12)]},
        )
