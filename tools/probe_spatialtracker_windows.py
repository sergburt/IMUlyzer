"""Bounded, sequential, overlapping 2D SpatialTracker experiment (not a backend).

No global 3D stitch, automatic point recovery, model downloads, UI launch or
production registration. Every model call has an independent process timeout.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT / "src"))
from probe_spatialtracker_endpoints import run_request as run_single_window  # noqa: E402

from cervical_imu_lab.video.backends._spatialtracker_attention import ATTENTION_POLICY_ID  # noqa: E402
from cervical_imu_lab.video.backends._spatialtracker_endpoint_probe import validate_inputs  # noqa: E402
from cervical_imu_lab.video.backends._spatialtracker_identity import POLICY_ID  # noqa: E402
from cervical_imu_lab.video.backends._spatialtracker_windows import (  # noqa: E402
    WINDOW_POLICY_ID,
    build_handoff,
    compare_overlap,
    plan_windows,
    stitch_windows,
)
from cervical_imu_lab.video.io import VideoReader  # noqa: E402


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)


def prepare(args: argparse.Namespace) -> Path:
    if not 3 <= args.frames <= 120:
        raise ValueError("experiment must have 3–120 consecutive real frames")
    windows = plan_windows(args.frames, args.window_size, args.overlap)
    annotation_bytes = args.annotation.read_bytes()
    ann = json.loads(annotation_bytes)["annotation"]
    sensors = [f"S{i}" for i in range(1, 9)]
    if set(ann["holder_edges"]) != set(sensors):
        raise ValueError("all eight identified holders are required")
    if not all(ann["holder_edges"][s].get("visible") for s in sensors):
        raise ValueError("initial mapping must explicitly identify visible holder edges")
    if not all(ann["holder_edges"][s].get("source") == "investigator_manual" for s in sensors):
        raise ValueError("this pilot requires investigator_manual initial endpoint sources")
    original = np.array([ann["holder_edges"][s][e] for s in sensors
                         for e in ("lower_xy", "upper_xy")], dtype=np.float64)
    model_request = json.loads(args.model_request.read_text(encoding="utf-8"))
    with VideoReader(args.video) as reader:
        if (reader.metadata.source_sha256 != ann["source_video_sha256"]
                or "opencv" in str(reader.metadata.backend).lower()):
            raise ValueError("source hash and exact decoded timestamps are required")
        start = int(ann["reference_frame_index"])
        decoded = list(reader.iter_frames(start=start, stop=start + args.frames))
        reader.assert_source_unchanged()
    if len(decoded) != args.frames:
        raise ValueError("incomplete source interval")
    frames = np.stack([f.image_rgb for f in decoded])
    indices = np.array([f.index for f in decoded], dtype=np.int64)
    times = np.array([f.timestamp_s for f in decoded], dtype=np.float64)
    if (not np.all(np.diff(indices) == 1) or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)
            or not np.isclose(times[0], ann["reference_timestamp_s"], atol=1e-6, rtol=0)):
        raise ValueError("source timeline differs from annotation or is not consecutive")
    x, y, width, height = args.crop
    if (min(x, y) < 0 or min(width, height) <= 0
            or x + width > frames.shape[2] or y + height > frames.shape[1]):
        raise ValueError("crop must be wholly inside source")
    origin = np.array([x, y], dtype=np.float64)
    queries = original - origin
    if (not np.isfinite(queries).all() or np.any(queries < 0)
            or np.any(queries[:, 0] > width - 1) or np.any(queries[:, 1] > height - 1)):
        raise ValueError("crop excludes an original annotated endpoint")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    bundle = output / "input_frames.npz"
    np.savez_compressed(bundle, frames_rgb=frames[:, y:y+height, x:x+width].copy(),
                        query_points_xy=queries, original_query_points_xy=original,
                        frame_indices=indices, timestamps_s=times, crop_origin_xy=origin)
    request = {
        "request_id": str(uuid4()), "window_policy": WINDOW_POLICY_ID,
        "model_settings": {key: model_request[key] for key in (
            "repository_root", "front_checkpoint_directory", "offline_checkpoint_directory")},
        "identity_policy": POLICY_ID, "attention_policy": ATTENTION_POLICY_ID,
        "frames_path": str(bundle), "input_frames_sha256": digest(bundle),
        "output_directory": str(output), "source_video": str(args.video.resolve()),
        "source_video_sha256": ann["source_video_sha256"],
        "annotation_path": str(args.annotation.resolve()),
        "annotation_sha256": sha256(annotation_bytes).hexdigest(),
        "frame_count": args.frames, "windows": windows, "window_size": args.window_size,
        "overlap": args.overlap, "crop_xywh": args.crop, "sensor_ids": sensors,
        "endpoint_order": ["lower", "upper"], "prepared_at_utc": datetime.now(UTC).isoformat(),
        "query_handoff_role": "model prediction, never manual ground truth",
        "handoff_loss_policy": "require validity throughout previous overlap tail; no reseeding",
        "overlap_merge_policy": "first window wins, including missing observations; no averaging",
        "geometry_policy": "stitch 2D only; inferred 3D stays in each window's independent gauge",
    }
    path = output / "request.json"
    save_json(path, request)
    return path


def read_verified_window(output: Path, expected: dict, indices: np.ndarray, times: np.ndarray) -> dict:
    response = json.loads((output / "response.json").read_text(encoding="utf-8"))
    if (response["request_id"] != expected["request_id"]
            or response.get("status") not in {"ok", "no_valid_endpoints", "no_valid_observations"}
            or response["input_sha256"] != expected["input_frames_sha256"]
            or digest(output / "arrays.npz") != response["output_sha256"]
            or digest(output / "identity_preflight.npz") != response["identity_preflight_sha256"]):
        raise ValueError("window response identity, status or evidence digest mismatch")
    with np.load(output / "arrays.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    with np.load(expected["frames_path"], allow_pickle=False) as archive:
        if (not np.array_equal(arrays["query_points_xy"], archive["query_points_xy"], equal_nan=True)
                or not np.array_equal(arrays["active_endpoint_mask"], archive["active_endpoint_mask"])):
            raise ValueError("window output changed query or active endpoint identity")
    if (not np.array_equal(arrays["frame_indices"], indices)
            or not np.array_equal(arrays["timestamps_s"], times)
            or not np.array_equal(arrays["endpoint_indices"], np.arange(16))):
        raise ValueError("window output timeline or canonical IDs changed")
    inactive = ~arrays["active_endpoint_mask"]
    if (arrays["active_endpoint_mask"].shape != (16,)
            or arrays["active_endpoint_mask"].dtype != np.bool_):
        raise ValueError("invalid output active mask")
    accepted = np.asarray(arrays["accepted_endpoint_indices"])
    scores = np.asarray(arrays["selection_scores"])
    rejected = np.asarray(arrays["rejected_endpoints"])
    if (accepted.dtype != np.int64 or scores.shape != (16,) or rejected.shape != (16,)
            or rejected.dtype != np.bool_ or not np.array_equal(accepted, np.flatnonzero(scores > 0.5))
            or not np.array_equal(rejected, ~np.isin(np.arange(16), accepted))
            or np.any(~rejected & inactive) or not np.isnan(scores[inactive]).all()):
        raise ValueError("output selection/identity contract mismatch")
    for key in ("tracks_xy", "visibility_scores", "confidence"):
        if not np.isnan(arrays[key][:, rejected]).all():
            raise ValueError("inactive endpoint was replaced with a synthetic observation")
    # Validate before entering the completed prefix, including singleton/final windows.
    stitch_windows([arrays], indices, times)
    if np.any(arrays["valid"] & ~(arrays["visibility_scores"] > 0.5)):
        raise ValueError("valid observation fails unchanged visibility threshold")
    with np.load(expected["frames_path"], allow_pickle=False) as archive:
        height, width = archive["frames_rgb"].shape[1:3]
    xy = arrays["tracks_xy"][arrays["valid"]]
    if np.any(xy < 0) or np.any(xy[:, 0] > width-1) or np.any(xy[:, 1] > height-1):
        raise ValueError("valid output coordinates outside crop")
    return arrays


def missing_window(indices: np.ndarray, times: np.ndarray) -> dict:
    count = len(indices)
    return {"tracks_xy": np.full((count, 16, 2), np.nan),
            "valid": np.zeros((count, 16), dtype=bool),
            "visibility_scores": np.full((count, 16), np.nan),
            "confidence": np.full((count, 16), np.nan),
            "endpoint_indices": np.arange(16, dtype=np.int64),
            "frame_indices": indices.copy(), "timestamps_s": times.copy()}


def run(request_path: Path, python: Path, window_timeout: float, total_timeout: float) -> int:
    if (not np.isfinite(window_timeout) or not np.isfinite(total_timeout)
            or min(window_timeout, total_timeout) <= 0):
        raise ValueError("finite positive time limits required")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    output = Path(request["output_directory"])
    if (output / "response.json").exists() or list(output.glob("window_*")):
        raise ValueError("chain already attempted; never overwrite prior window evidence")
    if (request["window_policy"] != WINDOW_POLICY_ID or request["identity_policy"] != POLICY_ID
            or request["attention_policy"] != ATTENTION_POLICY_ID
            or digest(Path(request["frames_path"])) != request["input_frames_sha256"]):
        raise ValueError("chain policy or input digest mismatch")
    with np.load(request["frames_path"], allow_pickle=False) as archive:
        frames = archive["frames_rgb"]
        initial_queries = archive["query_points_xy"]
        indices = archive["frame_indices"]
        times = archive["timestamps_s"]
        origin = archive["crop_origin_xy"]
        original_queries = archive["original_query_points_xy"]
    if (request["frame_count"] != len(frames) or not 3 <= len(frames) <= 120
            or request["sensor_ids"] != [f"S{i}" for i in range(1, 9)]
            or request["endpoint_order"] != ["lower", "upper"]):
        raise ValueError("invalid requested frame count or endpoint order")
    crop = request["crop_xywh"]
    if (len(crop) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in crop)
            or min(crop[:2]) < 0 or min(crop[2:]) <= 0
            or origin.dtype != np.float64 or origin.shape != (2,)
            or not np.array_equal(origin, crop[:2]) or tuple(frames.shape[1:3]) != (crop[3], crop[2])
            or original_queries.dtype != np.float64 or original_queries.shape != (16, 2)
            or not np.array_equal(initial_queries + origin, original_queries)):
        raise ValueError("crop metadata or original-coordinate binding mismatch")
    validate_inputs(frames[:3], initial_queries, indices[:3], times[:3])
    if (indices.shape != (len(frames),) or times.shape != (len(frames),)
            or not np.all(np.diff(indices) == 1) or not np.isfinite(times).all()
            or not np.all(np.diff(times) > 0)):
        raise ValueError("invalid complete decoded timeline")
    annotation_bytes = Path(request["annotation_path"]).read_bytes()
    ann = json.loads(annotation_bytes)["annotation"]
    manual = np.array([ann["holder_edges"][s][e] for s in request["sensor_ids"]
                       for e in ("lower_xy", "upper_xy")], dtype=np.float64)
    if (sha256(annotation_bytes).hexdigest() != request["annotation_sha256"]
            or ann["source_video_sha256"] != request["source_video_sha256"]
            or int(ann["reference_frame_index"]) != int(indices[0])
            or not np.isclose(ann["reference_timestamp_s"], times[0], atol=1e-6, rtol=0)
            or not np.array_equal(manual, original_queries)
            or not all(ann["holder_edges"][s].get("source") == "investigator_manual"
                       and ann["holder_edges"][s].get("visible") for s in request["sensor_ids"])):
        raise ValueError("initial manual annotation binding mismatch")
    windows = plan_windows(len(frames), request["window_size"], request["overlap"])
    if [list(pair) for pair in windows] != request["windows"]:
        raise ValueError("serialized window plan differs from verified plan")
    source_files = [Path(__file__).resolve(), APP_ROOT / "tools/probe_spatialtracker_endpoints.py"]
    source_files += [APP_ROOT / "src/cervical_imu_lab/video/backends" / name for name in (
        "_spatialtracker_endpoint_probe.py", "_spatialtracker_identity.py",
        "_spatialtracker_attention.py", "_spatialtracker_windows.py")]
    source_hashes = {str(path): digest(path) for path in source_files}
    save_json(output / "harness_identity.json", source_hashes)
    started = monotonic()
    completed, receipts, comparisons = [], [], []
    error = None
    no_active = False
    try:
        for number, (start, stop) in enumerate(windows):
            if any(digest(Path(path)) != fingerprint for path, fingerprint in source_hashes.items()):
                raise ValueError("harness source changed during the chain; new request required")
            remaining = total_timeout - (monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("global chain budget exhausted")
            if not completed:
                handoff = {"query_points_xy": initial_queries.copy(),
                           "active_endpoint_mask": np.ones(16, dtype=bool),
                           "query_origin": np.full(16, "manual_reference", dtype="U32")}
            else:
                handoff = build_handoff(completed[-1], int(indices[start]),
                                        width=frames.shape[2], height=frames.shape[1])
            active = handoff["active_endpoint_mask"]
            window_output = output / f"window_{number:03d}"
            window_output.mkdir(exist_ok=False)
            print(json.dumps({"stage": "window_start", "window": number,
                              "frames": [int(indices[start]), int(indices[stop-1])],
                              "active_endpoints": int(active.sum())}), flush=True)
            if no_active or not active.any():
                no_active = True
                result = missing_window(indices[start:stop], times[start:stop])
                receipt = {"window": number, "status": "skipped_no_active_endpoints", "gpu_run": False}
                save_json(window_output / "skip.json", receipt)
            else:
                bundle = window_output / "input_frames.npz"
                np.savez_compressed(bundle, frames_rgb=frames[start:stop],
                                    query_points_xy=handoff["query_points_xy"],
                                    active_endpoint_mask=active, frame_indices=indices[start:stop],
                                    timestamps_s=times[start:stop])
                subrequest = {
                    **request["model_settings"], "request_id": str(uuid4()),
                    "parent_request_id": request["request_id"], "window_policy": WINDOW_POLICY_ID,
                    "identity_policy": POLICY_ID, "attention_policy": ATTENTION_POLICY_ID,
                    "frames_path": str(bundle), "input_frames_sha256": digest(bundle),
                    "output_directory": str(window_output), "source_video": request["source_video"],
                    "source_video_sha256": request["source_video_sha256"],
                    "annotation_sha256": request["annotation_sha256"],
                    "query_origin": handoff["query_origin"].tolist(), "window_number": number,
                    "handoff_source_frame_index": int(indices[start]),
                    "handoff_source_window": number-1 if completed else None,
                    "handoff_source_output_sha256": (
                        receipts[-1].get("output_sha256") if completed else None),
                    "scientific_role": "predicted_handoff_window_not_independent_ground_truth",
                    "crop_xywh": request["crop_xywh"],
                }
                subpath = window_output / "request.json"
                save_json(subpath, subrequest)
                exit_code = run_single_window(subpath, python, min(window_timeout, remaining))
                execution = json.loads((window_output / "execution.json").read_text(encoding="utf-8"))
                if execution["timed_out"]:
                    raise TimeoutError(f"window {number} timed out; no automatic retry")
                response_status = json.loads((window_output / "response.json").read_text())["status"]
                expected_exit = 0 if response_status == "ok" else 1
                expected_parent_exit = 0 if response_status == "ok" else 2
                if (execution["request_id"] != subrequest["request_id"]
                        or execution["exit_code"] != expected_exit or exit_code != expected_parent_exit):
                    raise ValueError("window execution receipt disagrees with request/status")
                result = read_verified_window(
                    window_output, subrequest, indices[start:stop], times[start:stop],
                )
                receipt = {"window": number, "gpu_run": True, "parent_exit_code": exit_code,
                           "active_endpoints": int(active.sum()),
                           "valid_observations": int(result["valid"].sum()),
                           "elapsed_s": execution["elapsed_s"],
                           "output_sha256": digest(window_output / "arrays.npz"),
                           "query_origin": handoff["query_origin"].tolist()}
            if completed:
                comparisons.append({"window": number, **compare_overlap(completed[-1], result)})
            completed.append(result)
            receipts.append(receipt)
            save_json(window_output / "linkage_receipt.json", receipt)
            print(json.dumps({"stage": "window_verified", **receipt}), flush=True)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
    if completed:
        end_frame = int(completed[-1]["frame_indices"][-1])
        prefix = int(np.searchsorted(indices, end_frame)) + 1
        stitched = stitch_windows(completed, indices[:prefix], times[:prefix])
        stitched["tracks_xy_original_image"] = stitched["tracks_xy"] + origin
        stitched["initial_manual_query_points_xy"] = initial_queries.copy()
        stitched["crop_origin_xy"] = origin.copy()
        with (output / "arrays.npz").open("xb") as stream:
            np.savez_compressed(stream, **stitched)
        valid_count = int(stitched["valid"].sum())
    else:
        prefix, valid_count = 0, 0
    response = {
        "request_id": request["request_id"], "status": "partial_error" if error else
        "complete_all_missing_tail" if no_active else "complete",
        "backend_operational": False, "frame_count_requested": len(frames),
        "frame_count_completed": prefix, "valid_observations": valid_count,
        "windows": receipts, "overlap_disagreement": comparisons, "error": error,
        "elapsed_s": monotonic() - started, "window_timeout_s": window_timeout,
        "total_timeout_s": total_timeout, "input_sha256": request["input_frames_sha256"],
        "window_policy": WINDOW_POLICY_ID, "three_dimensional_geometry_stitched": False,
        "harness_sha256": source_hashes,
        "predicted_handoffs_are_ground_truth": False,
        "output_sha256": digest(output / "arrays.npz") if completed else None,
    }
    save_json(output / "response.json", response)
    print(json.dumps(response, indent=2), flush=True)
    return 2 if error else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--run-request", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--model-request", type=Path)
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--window-size", type=int, default=6)
    parser.add_argument("--overlap", type=int, default=2)
    parser.add_argument("--crop", nargs=4, type=int, default=[360, 400, 480, 270])
    parser.add_argument("--window-timeout", type=float, default=240)
    parser.add_argument("--total-timeout", type=float, default=2400)
    args = parser.parse_args()
    if not args.python.is_file():
        parser.error("existing isolated Python required")
    if args.run_request:
        if args.prepare_only:
            parser.error("--prepare-only cannot accompany --run-request")
        path = args.run_request
    else:
        if any(getattr(args, name) is None for name in ("model_request", "annotation", "video", "output")):
            parser.error("model-request, annotation, video and output required for preparation")
        path = prepare(args)
    print(f"Hash-bound window-chain request: {path}", flush=True)
    return 0 if args.prepare_only else run(path, args.python, args.window_timeout, args.total_timeout)


if __name__ == "__main__":
    raise SystemExit(main())
