"""Synthetic persisted-evidence tests for the independent readback validator."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "independent_chain_audit",
    Path(__file__).resolve().parents[1] / "tools/validate_spatialtracker_window_chain.py",
)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def chain(tmp_path):
    root = tmp_path / "chain"
    root.mkdir()
    window = root / "window_000"
    window.mkdir()
    video = tmp_path / "E1.MOV"
    video.write_bytes(b"synthetic-source-video")
    queries = np.column_stack((np.arange(16) + 0.25, np.arange(16) + 0.5))
    origin = np.array([10.0, 20.0])
    indices = np.arange(212, 215, dtype=np.int64)
    times = indices.astype(np.float64) / 30
    frames = np.zeros((3, 32, 48, 3), dtype=np.uint8)
    original = queries + origin
    annotation = tmp_path / "E1_holder_annotation_3.json"
    _json(
        annotation,
        {
            "annotation": {
                "source_video_sha256": audit.digest(video),
                "reference_frame_index": 212,
                "reference_timestamp_s": times[0],
                "holder_edges": {
                    f"S{i + 1}": {
                        "lower_xy": original[2 * i].tolist(),
                        "upper_xy": original[2 * i + 1].tolist(),
                        "source": "investigator_manual",
                        "visible": True,
                    }
                    for i in range(8)
                },
            }
        },
    )
    np.savez(
        root / "input_frames.npz",
        frames_rgb=frames,
        query_points_xy=queries,
        original_query_points_xy=original,
        frame_indices=indices,
        timestamps_s=times,
        crop_origin_xy=origin,
    )
    req = {
        "request_id": "chain-id",
        "output_directory": str(root),
        "frames_path": str(root / "input_frames.npz"),
        "input_frames_sha256": audit.digest(root / "input_frames.npz"),
        "frame_count": 3,
        "crop_xywh": [10, 20, 48, 32],
        "sensor_ids": [f"S{i}" for i in range(1, 9)],
        "endpoint_order": ["lower", "upper"],
        "annotation_path": str(annotation),
        "annotation_sha256": audit.digest(annotation),
        "source_video": str(video),
        "source_video_sha256": audit.digest(video),
        "window_size": 3,
        "overlap": 1,
        "windows": [[0, 3]],
        "window_policy": "policy",
        "identity_policy": "identity",
        "attention_policy": "attention",
        "model_settings": {},
    }
    _json(root / "request.json", req)
    _json(root / "harness_identity.json", {})
    active = np.ones(16, dtype=bool)
    np.savez(
        window / "input_frames.npz",
        frames_rgb=frames,
        query_points_xy=queries,
        frame_indices=indices,
        timestamps_s=times,
        active_endpoint_mask=active,
    )
    scales = np.array([518 / 48, (round(32 * (518 / 48) / 14) * 14) / 32])
    prepared = (queries + 0.5) * scales - 0.5
    recovered = (prepared + 0.5) / scales - 0.5
    data = {
        "tracks_xy": np.broadcast_to(recovered, (3, 16, 2)).copy(),
        "valid": np.ones((3, 16), dtype=bool),
        "visibility_scores": np.ones((3, 16)),
        "confidence": np.full((3, 16), 0.75),
        "frame_indices": indices,
        "timestamps_s": times,
        "endpoint_indices": np.arange(16, dtype=np.int64),
        "query_points_xy": queries,
        "active_endpoint_mask": active,
        "selection_scores": np.ones(16),
        "accepted_endpoint_indices": np.arange(16, dtype=np.int64),
        "rejected_endpoints": ~active,
        "raw_tracks_prepared_xyd": np.broadcast_to(
            np.column_stack((prepared, np.ones(16))), (3, 16, 3)
        ).copy(),
    }
    np.savez(window / "arrays.npz", **data)
    np.savez(window / "identity_preflight.npz", placeholder=np.zeros(1))
    provenance = ["manual_reference"] * 16
    sub = {
        key: req[key]
        for key in (
            "window_policy",
            "identity_policy",
            "attention_policy",
            "source_video",
            "source_video_sha256",
            "annotation_sha256",
            "crop_xywh",
        )
    }
    sub.update(
        request_id="window-id",
        parent_request_id="chain-id",
        window_number=0,
        handoff_source_window=None,
        handoff_source_output_sha256=None,
        handoff_source_frame_index=212,
        frames_path=str(window / "input_frames.npz"),
        output_directory=str(window),
        input_frames_sha256=audit.digest(window / "input_frames.npz"),
        query_origin=provenance,
    )
    _json(window / "request.json", sub)
    _json(
        window / "response.json",
        {
            "request_id": "window-id",
            "status": "ok",
            "input_sha256": sub["input_frames_sha256"],
            "output_sha256": audit.digest(window / "arrays.npz"),
            "identity_preflight_sha256": audit.digest(window / "identity_preflight.npz"),
        },
    )
    _json(window / "execution.json", {"request_id": "window-id", "timed_out": False, "exit_code": 0})
    receipt = {
        "window": 0,
        "gpu_run": True,
        "parent_exit_code": 0,
        "output_sha256": audit.digest(window / "arrays.npz"),
        "query_origin": provenance,
        "valid_observations": 48,
    }
    _json(window / "linkage_receipt.json", receipt)
    merged = audit.independent_merge([data])
    merged.update(
        endpoint_indices=data["endpoint_indices"],
        tracks_xy_original_image=data["tracks_xy"] + origin,
        initial_manual_query_points_xy=queries,
        crop_origin_xy=origin,
    )
    np.savez(root / "arrays.npz", **merged)
    _json(
        root / "response.json",
        {
            "request_id": "chain-id",
            "status": "complete",
            "backend_operational": False,
            "three_dimensional_geometry_stitched": False,
            "predicted_handoffs_are_ground_truth": False,
            "input_sha256": req["input_frames_sha256"],
            "frame_count_requested": 3,
            "frame_count_completed": 3,
            "window_policy": "policy",
            "harness_sha256": {},
            "windows": [receipt],
            "valid_observations": 48,
            "output_sha256": audit.digest(root / "arrays.npz"),
            "error": None,
        },
    )
    return root


def test_complete_synthetic_chain_passes_without_writing(chain):
    result = audit.validate_chain(chain)
    assert result["status"] == "PASS"
    assert result["frames_verified"] == 3
    assert not (chain / "validation.json").exists()


@pytest.mark.parametrize(
    "filename,key,value,match",
    [
        ("response.json", "request_id", "wrong", "response ID"),
        ("response.json", "predicted_handoffs_are_ground_truth", True, "scope"),
        ("request.json", "crop_xywh", [11, 20, 48, 32], "origin"),
        ("window_000/execution.json", "request_id", "wrong", "execution identity"),
        ("window_000/execution.json", "exit_code", 9, "exit/status"),
        ("window_000/request.json", "handoff_source_output_sha256", "wrong", "lineage"),
        ("window_000/request.json", "query_origin", ["predicted_handoff"] * 16, "provenance"),
    ],
)
def test_integrity_tampering_fails(chain, filename, key, value, match):
    path = chain / filename
    payload = audit.read_json(path)
    payload[key] = value
    _json(path, payload)
    with pytest.raises(audit.EvidenceError, match=match):
        audit.validate_chain(chain)


def test_partial_prefix_never_claims_full_pass(chain):
    data = audit.read_arrays(chain / "input_frames.npz")
    data["frames_rgb"] = np.zeros((7, 32, 48, 3), dtype=np.uint8)
    data["frame_indices"] = np.arange(212, 219, dtype=np.int64)
    data["timestamps_s"] = data["frame_indices"].astype(np.float64) / 30
    np.savez(chain / "input_frames.npz", **data)
    req = audit.read_json(chain / "request.json")
    req.update(
        frame_count=7,
        windows=[[0, 3], [2, 5], [4, 7]],
        input_frames_sha256=audit.digest(chain / "input_frames.npz"),
    )
    _json(chain / "request.json", req)
    res = audit.read_json(chain / "response.json")
    res.update(
        status="partial_error",
        input_sha256=req["input_frames_sha256"],
        frame_count_requested=7,
        error={"type": "TimeoutError", "message": "stopped"},
    )
    _json(chain / "response.json", res)
    result = audit.validate_chain(chain)
    assert result["status"] == "PARTIAL_PREFIX_VALID"
    assert result["full_chain_complete"] is False
    assert result["frames_verified"] == 3


def test_final_response_required(chain):
    (chain / "response.json").unlink()
    with pytest.raises(audit.EvidenceError, match="no final response"):
        audit.validate_chain(chain)


def test_all_rejected_window_and_explicit_skipped_tail(chain):
    bundle = audit.read_arrays(chain / "input_frames.npz")
    bundle["frames_rgb"] = np.zeros((5, 32, 48, 3), dtype=np.uint8)
    bundle["frame_indices"] = np.arange(212, 217, dtype=np.int64)
    bundle["timestamps_s"] = bundle["frame_indices"].astype(np.float64) / 30
    np.savez(chain / "input_frames.npz", **bundle)
    req = audit.read_json(chain / "request.json")
    req.update(
        frame_count=5, windows=[[0, 3], [2, 5]], input_frames_sha256=audit.digest(chain / "input_frames.npz")
    )
    _json(chain / "request.json", req)
    window = chain / "window_000"
    data = audit.read_arrays(window / "arrays.npz")
    data["valid"][:] = False
    data["selection_scores"][:] = 0
    data["accepted_endpoint_indices"] = np.empty(0, dtype=np.int64)
    data["rejected_endpoints"][:] = True
    for key in ("tracks_xy", "visibility_scores", "confidence", "raw_tracks_prepared_xyd"):
        data[key][:] = np.nan
    np.savez(window / "arrays.npz", **data)
    res = audit.read_json(window / "response.json")
    res.update(status="no_valid_endpoints", output_sha256=audit.digest(window / "arrays.npz"))
    _json(window / "response.json", res)
    execution = audit.read_json(window / "execution.json")
    execution["exit_code"] = 1
    _json(window / "execution.json", execution)
    receipt = audit.read_json(window / "linkage_receipt.json")
    receipt.update(parent_exit_code=2, valid_observations=0, output_sha256=res["output_sha256"])
    _json(window / "linkage_receipt.json", receipt)
    tail = chain / "window_001"
    tail.mkdir()
    skip = {"window": 1, "status": "skipped_no_active_endpoints", "gpu_run": False}
    _json(tail / "skip.json", skip)
    _json(tail / "linkage_receipt.json", skip)
    missing = {
        key: data[key].copy()
        for key in ("tracks_xy", "valid", "visibility_scores", "confidence", "frame_indices", "timestamps_s")
    }
    missing["frame_indices"] = bundle["frame_indices"][2:5]
    missing["timestamps_s"] = bundle["timestamps_s"][2:5]
    merged = audit.independent_merge([data, missing])
    merged.update(
        endpoint_indices=data["endpoint_indices"],
        tracks_xy_original_image=merged["tracks_xy"] + bundle["crop_origin_xy"],
        initial_manual_query_points_xy=bundle["query_points_xy"],
        crop_origin_xy=bundle["crop_origin_xy"],
    )
    np.savez(chain / "arrays.npz", **merged)
    final = audit.read_json(chain / "response.json")
    final.update(
        status="complete_all_missing_tail",
        frame_count_requested=5,
        frame_count_completed=5,
        input_sha256=req["input_frames_sha256"],
        windows=[receipt, skip],
        valid_observations=0,
        output_sha256=audit.digest(chain / "arrays.npz"),
    )
    _json(chain / "response.json", final)
    result = audit.validate_chain(chain)
    assert result["status"] == "PASS"
    assert result["frames_verified"] == 5
    assert result["valid_observations"] == 0


def test_handoff_latches_loss_in_remaining_overlap_tail():
    data = {
        "frame_indices": np.arange(212, 218),
        "valid": np.ones((6, 16), dtype=bool),
        "tracks_xy": np.arange(192, dtype=float).reshape(6, 16, 2),
    }
    data["valid"][5, 7] = False
    query, active = audit.expected_handoff(data, 216)
    assert not active[7]
    assert np.isnan(query[7]).all()
    np.testing.assert_array_equal(query[active], data["tracks_xy"][4, active])


def test_merge_preserves_earliest_missing_observation():
    def window(start, fill):
        return {
            "tracks_xy": np.full((3, 16, 2), fill),
            "valid": np.full((3, 16), np.isfinite(fill)),
            "visibility_scores": np.full((3, 16), fill),
            "confidence": np.full((3, 16), fill),
            "frame_indices": np.arange(start, start + 3, dtype=np.int64),
            "timestamps_s": np.arange(start, start + 3, dtype=float) / 30,
        }

    merged = audit.independent_merge([window(212, np.nan), window(214, 1.0)])
    assert np.isnan(merged["tracks_xy"][:3]).all()
    np.testing.assert_array_equal(merged["source_window_index"], [0, 0, 0, 1, 1])
