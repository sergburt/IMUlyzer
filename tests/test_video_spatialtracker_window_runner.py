"""Synthetic process-boundary integration tests; no GPU or model execution."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import probe_spatialtracker_windows as runner  # noqa: E402


@pytest.fixture
def chain(tmp_path):
    output = tmp_path / "chain"
    output.mkdir()
    frames = np.zeros((30, 64, 96, 3), dtype=np.uint8)
    indices = np.arange(212, 242, dtype=np.int64)
    times = indices.astype(np.float64) / 30
    queries = np.column_stack([np.arange(16) + 20, np.full(16, 20)]).astype(np.float64)
    origin = np.array([360., 400.])
    original = queries + origin
    annotation_path = tmp_path / "annotation.json"
    runner.save_json(annotation_path, {"annotation": {
        "source_video_sha256": "synthetic-video-hash", "reference_frame_index": 212,
        "reference_timestamp_s": float(times[0]),
        "holder_edges": {f"S{i+1}": {"lower_xy": original[2*i].tolist(),
                                     "upper_xy": original[2*i+1].tolist(),
                                     "visible": True, "source": "investigator_manual"} for i in range(8)},
    }})
    bundle = output / "input_frames.npz"
    np.savez_compressed(bundle, frames_rgb=frames, query_points_xy=queries,
                        frame_indices=indices, timestamps_s=times, crop_origin_xy=origin,
                        original_query_points_xy=original)
    request = {"request_id": "synthetic-chain", "window_policy": runner.WINDOW_POLICY_ID,
               "identity_policy": runner.POLICY_ID, "attention_policy": runner.ATTENTION_POLICY_ID,
               "frames_path": str(bundle), "input_frames_sha256": runner.digest(bundle),
               "output_directory": str(output), "windows": runner.plan_windows(30),
               "window_size": 6, "overlap": 2, "source_video": "synthetic.mp4",
               "source_video_sha256": "synthetic-video-hash",
               "annotation_path": str(annotation_path), "annotation_sha256": runner.digest(annotation_path),
               "frame_count": 30, "sensor_ids": [f"S{i}" for i in range(1, 9)],
               "endpoint_order": ["lower", "upper"],
               "crop_xywh": [360, 400, 96, 64],
               "model_settings": {"repository_root": "unused", "front_checkpoint_directory": "unused",
                                  "offline_checkpoint_directory": "unused"}}
    path = output / "request.json"
    runner.save_json(path, request)
    return path, output, queries, indices, times


def fake_worker(monkeypatch, *, failure=None, all_missing=False):
    calls = []

    def execute(request_path, _python, timeout):
        request = json.loads(request_path.read_text())
        output = Path(request["output_directory"])
        with np.load(request["frames_path"], allow_pickle=False) as archive:
            inputs = {key: archive[key].copy() for key in archive.files}
        calls.append({"request": request, "inputs": inputs, "timeout": timeout})
        number = len(calls) - 1
        if number == 1 and failure == "exception":
            raise RuntimeError("synthetic worker failure")
        runner.save_json(output / "execution.json", {
            "timed_out": number == 1 and failure == "timeout", "elapsed_s": 0.01,
            "request_id": request["request_id"],
            "exit_code": 1 if number == 1 and failure == "nonzero_exit" else 0,
        })
        if number == 1 and failure == "timeout":
            return 2
        frames, times = inputs["frame_indices"], inputs["timestamps_s"]
        active, queries = inputs["active_endpoint_mask"], inputs["query_points_xy"]
        count = len(frames)
        xy = np.broadcast_to(queries, (count, 16, 2)).copy()
        xy[:, active, 0] += np.arange(count)[:, None] * 0.25 + number * 0.1
        valid = np.broadcast_to(active, (count, 16)).copy()
        if number == 0:
            valid[:, 10:] = False  # Six preflight-rejected canonical slots.
            if all_missing:
                valid[4:] = False  # No handoff remains; don't call GPU again.
        if number == 1:
            valid[1:, 2] = False  # Late-overlap loss: the next handoff must drop ID2.
        xy[~valid] = np.nan
        scores = np.where(valid, 0.9, np.nan)
        confidence = np.where(valid, 0.8, np.nan)
        arrays = {"tracks_xy": xy, "valid": valid, "visibility_scores": scores,
                  "confidence": confidence, "endpoint_indices": np.arange(16, dtype=np.int64),
                  "frame_indices": frames, "timestamps_s": times, "query_points_xy": queries,
                  "active_endpoint_mask": active}
        accepted = active.copy()
        if number == 0:
            accepted[10:] = False
        arrays["accepted_endpoint_indices"] = np.flatnonzero(accepted).astype(np.int64)
        arrays["rejected_endpoints"] = ~accepted
        arrays["selection_scores"] = np.where(active, np.where(accepted, 0.9, 0.1), np.nan)
        if number == 1 and failure == "malformed_valid":
            arrays["valid"] = arrays["valid"].astype(int)
        np.savez_compressed(output / "arrays.npz", **arrays)
        np.savez_compressed(output / "identity_preflight.npz", active_endpoint_mask=active)
        runner.save_json(output / "response.json", {
            "request_id": request["request_id"], "status": "ok",
            "input_sha256": request["input_frames_sha256"],
            "output_sha256": runner.digest(output / "arrays.npz"),
            "identity_preflight_sha256": runner.digest(output / "identity_preflight.npz"),
        })
        return 1 if number == 1 and failure == "nonzero_exit" else 0

    monkeypatch.setattr(runner, "run_single_window", execute)
    return calls


def test_full_chain_identity_predicted_seeds_and_first_wins(chain, monkeypatch):
    path, output, original, indices, times = chain
    calls = fake_worker(monkeypatch)
    assert runner.run(path, Path(sys.executable), 60, 600) == 0
    assert len(calls) == 7
    response = json.loads((output / "response.json").read_text())
    assert response["status"] == "complete" and response["frame_count_completed"] == 30
    assert not response["backend_operational"]
    assert not response["predicted_handoffs_are_ground_truth"]
    assert len(response["overlap_disagreement"]) == 6
    for number in range(1, 7):
        with np.load(output / f"window_{number-1:03d}" / "arrays.npz") as old:
            new = calls[number]["inputs"]
            row = np.flatnonzero(old["frame_indices"] == new["frame_indices"][0])[0]
            active = new["active_endpoint_mask"]
            np.testing.assert_array_equal(new["query_points_xy"][active], old["tracks_xy"][row, active])
            assert np.isnan(new["query_points_xy"][~active]).all()
            assert not np.array_equal(new["query_points_xy"][active], original[active])
            assert not active[10:].any()
    assert not calls[2]["inputs"]["active_endpoint_mask"][2]
    with np.load(output / "arrays.npz") as merged, np.load(output / "window_000" / "arrays.npz") as first:
        np.testing.assert_array_equal(merged["frame_indices"], indices)
        np.testing.assert_array_equal(merged["timestamps_s"], times)
        np.testing.assert_array_equal(merged["endpoint_indices"], np.arange(16))
        np.testing.assert_array_equal(merged["tracks_xy"][:6], first["tracks_xy"])
        assert np.isnan(merged["tracks_xy"][:, 10:]).all()
        assert np.array_equal(merged["source_window_index"][:6], np.zeros(6))
        np.testing.assert_allclose(merged["tracks_xy_original_image"], merged["tracks_xy"] + [360, 400])


@pytest.mark.parametrize("failure", ["exception", "timeout", "nonzero_exit", "malformed_valid"])
def test_failed_worker_yields_partial_never_complete(chain, monkeypatch, failure):
    path, output, _, _, _ = chain
    calls = fake_worker(monkeypatch, failure=failure)
    assert runner.run(path, Path(sys.executable), 60, 600) == 2
    response = json.loads((output / "response.json").read_text())
    assert response["status"] == "partial_error"
    assert response["frame_count_completed"] == 6
    assert response["error"] is not None
    assert len(calls) == 2
    with np.load(output / "arrays.npz") as merged:
        assert len(merged["frame_indices"]) == 6


def test_all_missing_handoff_skips_rest_without_model(chain, monkeypatch):
    path, output, _, indices, _ = chain
    calls = fake_worker(monkeypatch, all_missing=True)
    assert runner.run(path, Path(sys.executable), 60, 600) == 0
    assert len(calls) == 1
    response = json.loads((output / "response.json").read_text())
    assert response["status"] == "complete_all_missing_tail"
    assert response["frame_count_completed"] == 30
    assert all(not receipt["gpu_run"] for receipt in response["windows"][1:])
    with np.load(output / "arrays.npz") as merged:
        np.testing.assert_array_equal(merged["frame_indices"], indices)
        assert not merged["valid"][4:].any()
        assert np.isnan(merged["tracks_xy"][4:]).all()


def test_second_attempt_does_not_overwrite_evidence(chain, monkeypatch):
    path, output, _, _, _ = chain
    calls = fake_worker(monkeypatch)
    runner.run(path, Path(sys.executable), 60, 600)
    before = (output / "response.json").read_bytes()
    with pytest.raises(ValueError, match="already attempted"):
        runner.run(path, Path(sys.executable), 60, 600)
    assert len(calls) == 7 and (output / "response.json").read_bytes() == before


@pytest.mark.parametrize("tamper", ["annotation", "bundle", "plan", "crop", "manual_source"])
def test_changed_source_binding_refuses_gpu(chain, monkeypatch, tamper):
    path, output, _, _, _ = chain
    request = json.loads(path.read_text())
    if tamper == "annotation":
        ann_path = Path(request["annotation_path"])
        ann = json.loads(ann_path.read_text())
        ann["annotation"]["holder_edges"]["S1"]["lower_xy"][0] += 1
        ann_path.write_text(json.dumps(ann))
    elif tamper == "bundle":
        with (output / "input_frames.npz").open("ab") as stream:
            stream.write(b"tamper")
    elif tamper == "plan":
        request["windows"][1][0] += 1
        path.write_text(json.dumps(request))
    elif tamper == "crop":
        request["crop_xywh"][0] += 1
        path.write_text(json.dumps(request))
    else:
        ann_path = Path(request["annotation_path"])
        ann = json.loads(ann_path.read_text())
        ann["annotation"]["holder_edges"]["S1"]["source"] = "model_prediction"
        ann_path.write_text(json.dumps(ann))
        request["annotation_sha256"] = runner.digest(ann_path)
        path.write_text(json.dumps(request))
    calls = fake_worker(monkeypatch)
    with pytest.raises(ValueError):
        runner.run(path, Path(sys.executable), 60, 600)
    assert not calls


def test_prepare_exact_decoded_frames_and_latest_manual_mapping(chain, monkeypatch, tmp_path):
    path, _, queries, indices, times = chain
    request = json.loads(path.read_text())
    state = {"unchanged_asserted": False}

    class Reader:
        def __init__(self, _path):
            self.metadata = SimpleNamespace(source_sha256="synthetic-video-hash", backend="pyav")

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def iter_frames(self, *, start, stop):
            assert start == 212 and stop == 242
            for index, timestamp in zip(indices, times, strict=True):
                yield SimpleNamespace(index=int(index), timestamp_s=float(timestamp),
                                      image_rgb=np.full((470, 460, 3), index - 212, dtype=np.uint8))

        def assert_source_unchanged(self):
            state["unchanged_asserted"] = True

    monkeypatch.setattr(runner, "VideoReader", Reader)
    model_path = tmp_path / "model.json"
    runner.save_json(model_path, request["model_settings"])
    args = SimpleNamespace(frames=30, window_size=6, overlap=2,
                           annotation=Path(request["annotation_path"]), model_request=model_path,
                           video=tmp_path / "synthetic.mp4", crop=[360, 400, 96, 64],
                           output=tmp_path / "prepared")
    prepared_path = runner.prepare(args)
    prepared = json.loads(prepared_path.read_text())
    assert state["unchanged_asserted"]
    assert len(prepared["windows"]) == 7
    assert prepared["annotation_sha256"] == request["annotation_sha256"]
    with np.load(prepared["frames_path"]) as bundle:
        np.testing.assert_array_equal(bundle["query_points_xy"], queries)
        np.testing.assert_array_equal(bundle["frame_indices"], indices)
        np.testing.assert_array_equal(bundle["timestamps_s"], times)
        assert bundle["frames_rgb"].shape == (30, 64, 96, 3)
        np.testing.assert_array_equal(bundle["frames_rgb"][:, 0, 0, 0], np.arange(30))
