"""Independent CPU readback audit; imports no tracker or linkage implementation.

Call only after the chain has stopped. The API is read-only; CLI exclusively
creates validation.json and never overwrites an earlier validation receipt.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np


class EvidenceError(ValueError):
    """A persisted evidence contract failed."""


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def same(actual, expected, message):
    require(np.array_equal(actual, expected, equal_nan=True), message)


def digest(path):
    result = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def check_observations(data, indices, times, width, height):
    count = len(indices)
    require(data["frame_indices"].dtype == np.int64, "frame index dtype changed")
    require(data["timestamps_s"].dtype == np.float64, "PTS dtype changed")
    require(data["endpoint_indices"].dtype == np.int64, "endpoint ID dtype changed")
    same(data["frame_indices"], indices, "frame indices changed")
    same(data["timestamps_s"], times, "PTS changed")
    same(data["endpoint_indices"], np.arange(16), "canonical endpoint IDs changed")
    xy, valid = data["tracks_xy"], data["valid"]
    require(xy.shape == (count, 16, 2) and xy.dtype.kind == "f", "invalid track shape/dtype")
    require(valid.shape == (count, 16) and valid.dtype == np.bool_, "invalid validity shape/dtype")
    require(
        np.isfinite(xy[valid]).all() and np.isnan(xy[~valid]).all(), "missing/finite coordinate violation"
    )
    require(
        not np.any(xy[valid] < 0)
        and not np.any(xy[valid, 0] > width - 1)
        and not np.any(xy[valid, 1] > height - 1),
        "valid point outside crop",
    )
    for name in ("visibility_scores", "confidence"):
        value = data[name]
        require(value.shape == (count, 16) and value.dtype.kind == "f", f"invalid {name} shape/dtype")
        require(not np.isinf(value).any() and np.isfinite(value[valid]).all(), f"nonfinite {name}")
    require(
        not np.any(data["confidence"] < 0) and not np.any(data["confidence"] > 1), "confidence out of range"
    )
    require(not np.any(valid & ~(data["visibility_scores"] > 0.5)), "visibility rule changed")


def expected_handoff(previous, frame_index):
    rows = np.flatnonzero(previous["frame_indices"] == frame_index)
    require(len(rows) == 1, "handoff source frame absent or ambiguous")
    row = int(rows[0])
    active = np.all(previous["valid"][row:], axis=0)
    query = np.full((16, 2), np.nan)
    query[active] = previous["tracks_xy"][row, active]
    return query, active


def independent_merge(windows):
    """Earliest window owns a frame, even when its observations are missing."""
    keys = ("tracks_xy", "valid", "visibility_scores", "confidence", "frame_indices", "timestamps_s")
    rows, sources = {}, {}
    for number, data in enumerate(windows):
        for row, frame in enumerate(data["frame_indices"]):
            if int(frame) not in rows:
                rows[int(frame)] = {key: data[key][row] for key in keys}
                sources[int(frame)] = number
    ordered = sorted(rows)
    result = {key: np.stack([rows[frame][key] for frame in ordered]) for key in keys}
    result["source_window_index"] = np.asarray([sources[frame] for frame in ordered], dtype=np.int64)
    return result


def validate_chain(chain_root: Path) -> dict:
    root = Path(chain_root).resolve(strict=True)
    request = read_json(root / "request.json")
    require((root / "response.json").is_file(), "chain has no final response; not complete")
    response = read_json(root / "response.json")
    require(response["request_id"] == request["request_id"], "chain response ID mismatch")
    require(
        response["status"] in {"complete", "complete_all_missing_tail", "partial_error"},
        "unknown chain status",
    )
    require(
        response["backend_operational"] is False
        and response["three_dimensional_geometry_stitched"] is False
        and response["predicted_handoffs_are_ground_truth"] is False,
        "scientific scope changed",
    )
    require(Path(request["output_directory"]).resolve() == root, "chain directory mismatch")
    require(Path(request["frames_path"]).resolve() == root / "input_frames.npz", "chain input path mismatch")
    require(
        digest(root / "input_frames.npz") == request["input_frames_sha256"] == response["input_sha256"],
        "chain input hash mismatch",
    )
    bundle = read_arrays(root / "input_frames.npz")
    frames, indices, times = (bundle[key] for key in ("frames_rgb", "frame_indices", "timestamps_s"))
    require(frames.dtype == np.uint8 and frames.ndim == 4 and frames.shape[-1] == 3, "invalid RGB bundle")
    require(
        3 <= len(frames) <= 120
        and len(frames) == request["frame_count"] == response["frame_count_requested"],
        "frame count mismatch",
    )
    require(
        indices.dtype == np.int64
        and indices.shape == (len(frames),)
        and indices[0] >= 0
        and np.all(np.diff(indices) == 1),
        "nonconsecutive source frame indices",
    )
    require(
        times.dtype == np.float64
        and times.shape == indices.shape
        and np.isfinite(times).all()
        and np.all(np.diff(times) > 0),
        "invalid source PTS",
    )
    crop = request["crop_xywh"]
    require(
        len(crop) == 4 and all(type(x) is int for x in crop) and min(crop[:2]) >= 0 and min(crop[2:]) > 0,
        "invalid crop",
    )
    origin = bundle["crop_origin_xy"]
    same(origin, crop[:2], "crop origin mismatch")
    require(frames.shape[1:3] == (crop[3], crop[2]), "crop dimensions mismatch")
    require(
        request["sensor_ids"] == [f"S{i}" for i in range(1, 9)]
        and request["endpoint_order"] == ["lower", "upper"],
        "annotation endpoint order changed",
    )
    annotation_path = Path(request["annotation_path"])
    require(
        annotation_path.name == "E1_holder_annotation_3.json",
        "pilot did not use requested annotation version 3",
    )
    require(digest(annotation_path) == request["annotation_sha256"], "annotation hash changed")
    annotation = read_json(annotation_path)["annotation"]
    require(
        annotation["source_video_sha256"] == request["source_video_sha256"], "annotation video hash mismatch"
    )
    require(
        digest(Path(request["source_video"])) == request["source_video_sha256"], "source video hash changed"
    )
    require(
        annotation["reference_frame_index"] == int(indices[0])
        and np.isclose(annotation["reference_timestamp_s"], times[0], rtol=0, atol=1e-6),
        "manual reference timeline mismatch",
    )
    edges = annotation["holder_edges"]
    require(
        all(
            edges[s]["source"] == "investigator_manual" and edges[s]["visible"] for s in request["sensor_ids"]
        ),
        "initial annotation is not visible manual evidence",
    )
    manual = np.asarray(
        [edges[s][e] for s in request["sensor_ids"] for e in ("lower_xy", "upper_xy")], dtype=np.float64
    )
    same(bundle["original_query_points_xy"], manual, "original annotation points changed")
    same(bundle["query_points_xy"], manual - origin, "crop-local manual points changed")
    require(response["window_policy"] == request["window_policy"], "window policy mismatch")
    harness = read_json(root / "harness_identity.json")
    require(harness == response["harness_sha256"], "harness receipt mismatch")
    for path, fingerprint in harness.items():
        require(digest(Path(path)) == fingerprint, f"harness file changed: {path}")
    size, overlap = request["window_size"], request["overlap"]
    require(
        type(size) is int and type(overlap) is int and 3 <= size <= 16 and 1 <= overlap < size,
        "invalid window geometry",
    )
    plan = [[0, min(size, len(frames))]]
    while plan[-1][1] < len(frames):
        start = min(plan[-1][1] - overlap, len(frames) - size)
        plan.append([start, start + size])
    require(request["windows"] == plan, "serialized window plan mismatch")
    receipts = response["windows"]
    require(len(receipts) <= len(plan), "too many completed windows")
    completed, prior_hash, skipped = [], None, False
    for number, receipt in enumerate(receipts):
        start, stop = plan[number]
        window = root / f"window_{number:03d}"
        require(
            receipt == read_json(window / "linkage_receipt.json") and receipt["window"] == number,
            "linkage receipt mismatch",
        )
        query, active = (
            (bundle["query_points_xy"].copy(), np.ones(16, dtype=bool))
            if number == 0
            else expected_handoff(completed[-1], indices[start])
        )
        if not receipt["gpu_run"]:
            require(
                not active.any() and receipt["status"] == "skipped_no_active_endpoints",
                "invalid no-active skip",
            )
            require(read_json(window / "skip.json") == receipt, "skip receipt changed")
            require(not (window / "execution.json").exists(), "skipped window has a GPU receipt")
            data = {
                "tracks_xy": np.full((stop - start, 16, 2), np.nan),
                "valid": np.zeros((stop - start, 16), dtype=bool),
                "visibility_scores": np.full((stop - start, 16), np.nan),
                "confidence": np.full((stop - start, 16), np.nan),
                "frame_indices": indices[start:stop],
                "timestamps_s": times[start:stop],
                "endpoint_indices": np.arange(16, dtype=np.int64),
            }
            skipped = True
        else:
            require(active.any() and not skipped, "GPU run after endpoint loss")
            sub = read_json(window / "request.json")
            res = read_json(window / "response.json")
            execution = read_json(window / "execution.json")
            require(
                sub["parent_request_id"] == request["request_id"] and sub["window_number"] == number,
                "window parent lineage mismatch",
            )
            require(
                sub["handoff_source_window"] == (number - 1 if number else None)
                and sub["handoff_source_output_sha256"] == prior_hash
                and sub["handoff_source_frame_index"] == int(indices[start]),
                "handoff lineage mismatch",
            )
            for key in (
                "window_policy",
                "identity_policy",
                "attention_policy",
                "source_video",
                "source_video_sha256",
                "annotation_sha256",
                "crop_xywh",
            ):
                require(sub[key] == request[key], f"window {key} mismatch")
            for key, value in request["model_settings"].items():
                require(sub[key] == value, f"model setting changed: {key}")
            require(
                Path(sub["frames_path"]).resolve() == window / "input_frames.npz"
                and Path(sub["output_directory"]).resolve() == window,
                "window path mismatch",
            )
            require(
                res["request_id"] == sub["request_id"] == execution["request_id"],
                "worker/execution identity mismatch",
            )
            require(
                res["status"] in {"ok", "no_valid_endpoints", "no_valid_observations"},
                "unsuccessful completed window",
            )
            require(
                execution["timed_out"] is False
                and execution["exit_code"] == (0 if res["status"] == "ok" else 1)
                and receipt["parent_exit_code"] == (0 if res["status"] == "ok" else 2),
                "process exit/status mismatch",
            )
            require(
                digest(window / "input_frames.npz") == sub["input_frames_sha256"] == res["input_sha256"],
                "window input hash mismatch",
            )
            prior_hash = digest(window / "arrays.npz")
            require(
                prior_hash == res["output_sha256"] == receipt["output_sha256"], "window output hash mismatch"
            )
            require(
                digest(window / "identity_preflight.npz") == res["identity_preflight_sha256"],
                "preflight hash mismatch",
            )
            inputs = read_arrays(window / "input_frames.npz")
            same(inputs["frames_rgb"], frames[start:stop], "window pixels differ from parent bundle")
            same(inputs["frame_indices"], indices[start:stop], "window input indices changed")
            same(inputs["timestamps_s"], times[start:stop], "window input PTS changed")
            same(inputs["query_points_xy"], query, "predicted seed differs from previous exact boundary")
            same(inputs["active_endpoint_mask"], active, "overlap-tail eligibility changed")
            provenance = (
                ["manual_reference"] * 16
                if number == 0
                else np.where(active, "predicted_handoff", "missing").tolist()
            )
            require(sub["query_origin"] == provenance == receipt["query_origin"], "query provenance changed")
            data = read_arrays(window / "arrays.npz")
            same(data["query_points_xy"], query, "output query changed")
            same(data["active_endpoint_mask"], active, "output active mask changed")
            selected = np.flatnonzero(
                np.isfinite(data["selection_scores"]) & (data["selection_scores"] > 0.5)
            )
            same(data["accepted_endpoint_indices"], selected, "accepted endpoint IDs changed")
            rejected = ~np.isin(np.arange(16), selected)
            same(data["rejected_endpoints"], rejected, "rejection mask changed")
            require(
                bool(np.all(active[selected])) and np.isnan(data["selection_scores"][~active]).all(),
                "inactive endpoint selected",
            )
            for key in ("tracks_xy", "visibility_scores", "confidence", "raw_tracks_prepared_xyd"):
                require(np.isnan(data[key][:, rejected]).all(), f"rejected endpoint not missing in {key}")
            # Reconstruct the pinned preprocessing independently from dimensions.
            resized_height = round(crop[3] * (518 / crop[2]) / 14) * 14
            crop_top = max(0, (resized_height - 518) // 2)
            raw = data["raw_tracks_prepared_xyd"]
            require(raw.shape == (stop - start, 16, 3), "raw prepared track shape changed")
            recovered = (raw[..., :2] + [0, crop_top] + 0.5) / [518 / crop[2], resized_height / crop[3]] - 0.5
            inside = (
                np.isfinite(recovered).all(axis=-1)
                & (raw[..., 0] >= 0)
                & (raw[..., 0] <= 517)
                & (raw[..., 1] >= 0)
                & (raw[..., 1] <= min(resized_height, 518) - 1)
                & (recovered[..., 0] >= 0)
                & (recovered[..., 0] <= crop[2] - 1)
                & (recovered[..., 1] >= 0)
                & (recovered[..., 1] <= crop[3] - 1)
            )
            expected_valid = inside & (data["visibility_scores"] > 0.5)
            same(
                data["valid"], expected_valid, "raw prepared coordinates/visibility imply different validity"
            )
            recovered[~expected_valid] = np.nan
            same(data["tracks_xy"], recovered, "prepared-to-crop transform changed")
            require(receipt["valid_observations"] == int(data["valid"].sum()), "window valid count mismatch")
        check_observations(data, indices[start:stop], times[start:stop], crop[2], crop[3])
        completed.append(data)
    prefix = plan[len(completed) - 1][1] if completed else 0
    require(response["frame_count_completed"] == prefix, "completed prefix count mismatch")
    if completed:
        require(digest(root / "arrays.npz") == response["output_sha256"], "stitched output hash mismatch")
        stitched = read_arrays(root / "arrays.npz")
        merged = independent_merge(completed)
        for key, value in merged.items():
            same(stitched[key], value, f"first-window-wins stitch differs: {key}")
        check_observations(stitched, indices[:prefix], times[:prefix], crop[2], crop[3])
        same(
            stitched["tracks_xy_original_image"],
            stitched["tracks_xy"] + origin,
            "original-image coordinate transform changed",
        )
        same(
            stitched["initial_manual_query_points_xy"],
            bundle["query_points_xy"],
            "manual mapping changed in stitch",
        )
        same(stitched["crop_origin_xy"], origin, "stitched crop origin changed")
        require(
            set(stitched)
            == set(merged)
            | {
                "endpoint_indices",
                "tracks_xy_original_image",
                "initial_manual_query_points_xy",
                "crop_origin_xy",
            },
            "unexpected stitched arrays (possible 3D geometry)",
        )
        count = int(stitched["valid"].sum())
    else:
        require(
            response["output_sha256"] is None and not (root / "arrays.npz").exists(),
            "unexpected output for empty prefix",
        )
        count = 0
    require(response["valid_observations"] == count, "chain valid observation count mismatch")
    complete = response["status"] != "partial_error"
    require(
        not complete or (len(receipts) == len(plan) and prefix == len(frames) and response["error"] is None),
        "incomplete chain labeled complete",
    )
    require(complete or response["error"] is not None, "partial run lacks error evidence")
    require(
        response["status"] != "complete_all_missing_tail" or skipped,
        "missing-tail status without skipped tail",
    )
    return {
        "status": "PASS" if complete else "PARTIAL_PREFIX_VALID",
        "request_id": request["request_id"],
        "full_chain_complete": complete,
        "frames_verified": prefix,
        "frames_requested": len(frames),
        "windows_verified": len(completed),
        "valid_observations": count,
        "annotation": str(annotation_path),
        "accuracy_validated": False,
        "three_dimensional_geometry_validated": False,
        "validator_sha256": digest(Path(__file__)),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chain_root", type=Path)
    args = parser.parse_args()
    target = args.chain_root / "validation.json"
    if target.exists():
        parser.error("validation.json already exists; never overwrite prior validation")
    try:
        result = validate_chain(args.chain_root)
    except Exception as exc:
        result = {
            "status": "FAIL",
            "full_chain_complete": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
