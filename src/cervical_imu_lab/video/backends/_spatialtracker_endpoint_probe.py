"""Bounded, isolated SpatialTrackerV2 RGB endpoint feasibility experiment.

This is not an operational tracking backend. Importing this module loads neither
PyTorch nor upstream model code, allowing its geometry/output seams to be tested
without a GPU. Only the explicitly invoked child process performs inference.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

if __package__:
    from ._spatialtracker_attention import ATTENTION_POLICY_ID, native_tensor_attention
    from ._spatialtracker_identity import (
        POLICY_ID,
        cpu_array,
        predict_with_endpoint_identity,
        scatter_endpoint_array,
    )
    from ._spatialtracker_windows import WINDOW_POLICY_ID
else:
    from _spatialtracker_attention import ATTENTION_POLICY_ID, native_tensor_attention
    from _spatialtracker_identity import (
        POLICY_ID,
        cpu_array,
        predict_with_endpoint_identity,
        scatter_endpoint_array,
    )
    from _spatialtracker_windows import WINDOW_POLICY_ID

REPOSITORY_SHA = "7e12274c52077860cebfe007a6290777db43b63c"
CHECKPOINT_SHA256 = {
    "front": "28c4377fd8bedfa1f43d4e486dfdce84813b8ce3af57ecce27a93f8a5f22b788",
    "offline": "f1236958b274867ca9a743303eb2cf48a9d217a7d005e163b45a9ab87ed2e723",
}
CONFIG_SHA256 = {
    "front": "a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855",
    "offline": "028d8e6295f6b360c824e375ec82beff58e57395b99b67fff7ccbe1a771aee9a",
}
DEPTH_LABEL = "model-inferred monocular depth diagnostic (not measured physical depth)"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def official_preprocess_transform(height: int, width: int) -> dict[str, Any]:
    """Describe pinned upstream default resize/crop, including pixel centres.

    See vggt4track/utils/load_fn.py:148-203. Interpolation uses
    align_corners=False, so the centre mapping is (coordinate + .5)*scale-.5.
    No alternative resolution or upstream preprocessing is introduced here.
    """
    if height <= 0 or width <= 0:
        raise ValueError("source dimensions must be positive")
    resized_width = 518
    resized_height = round(height * (resized_width / width) / 14) * 14
    if resized_height <= 0:
        raise ValueError("official preprocessing produces an empty image")
    crop_top = max(0, (resized_height - 518) // 2)
    return {
        "source_height": height, "source_width": width,
        "resized_height": resized_height, "resized_width": resized_width,
        "prepared_height": min(resized_height, 518), "prepared_width": resized_width,
        "scale_x": resized_width / width, "scale_y": resized_height / height,
        "crop_top": crop_top, "crop_left": 0,
        "coordinate_convention": "zero-based pixel centres; align_corners=False",
        "upstream_mode": "crop", "upstream_target_size": 518,
    }


def transform_points(
    points: np.ndarray, transform: dict[str, Any], *, inverse: bool = False,
) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64)
    if values.shape[-1:] != (2,):
        raise ValueError("points must have a final xy dimension of 2")
    scales = np.array([transform["scale_x"], transform["scale_y"]], dtype=np.float64)
    crop = np.array([transform["crop_left"], transform["crop_top"]], dtype=np.float64)
    if inverse:
        return (values + crop + 0.5) / scales - 0.5
    return (values + 0.5) * scales - 0.5 - crop


def validate_inputs(
    frames_rgb: np.ndarray, query_points_xy: np.ndarray,
    frame_indices: np.ndarray, timestamps_s: np.ndarray,
    *, active_endpoint_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    if (frames_rgb.dtype != np.uint8 or frames_rgb.ndim != 4
            or frames_rgb.shape[-1] != 3 or not 3 <= len(frames_rgb) <= 16
            or min(frames_rgb.shape[1:3]) <= 0):
        raise ValueError("frames_rgb must be uint8 [T,H,W,3] with 3 <= T <= 16 (temporal second difference)")
    count, height, width, _ = frames_rgb.shape
    if query_points_xy.dtype != np.float64 or query_points_xy.shape != (16, 2):
        raise ValueError("query_points_xy must be float64 [16,2], in endpoint order")
    active = (np.ones(16, dtype=bool) if active_endpoint_mask is None
              else np.asarray(active_endpoint_mask))
    if active.shape != (16,) or active.dtype != np.bool_ or not active.any():
        raise ValueError("active endpoint mask must be bool [16] with at least one active point")
    if not np.isfinite(query_points_xy[active]).all() or not np.isnan(query_points_xy[~active]).all():
        raise ValueError("active query points must be finite; inactive points must remain NaN")
    selected = query_points_xy[active]
    if (np.any(selected < 0) or np.any(selected[:, 0] > width - 1)
            or np.any(selected[:, 1] > height - 1)):
        raise ValueError("query points must lie within source pixel centres")
    if frame_indices.dtype != np.int64 or frame_indices.shape != (count,):
        raise ValueError("frame_indices must be int64 [T]")
    if frame_indices[0] < 0 or not np.all(np.diff(frame_indices) == 1):
        raise ValueError("frame indices must be nonnegative and consecutive")
    if timestamps_s.dtype != np.float64 or timestamps_s.shape != (count,):
        raise ValueError("timestamps_s must be float64 [T]")
    if not np.isfinite(timestamps_s).all() or not np.all(np.diff(timestamps_s) > 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    return {
        "frames_rgb": frames_rgb, "query_points_xy": query_points_xy,
        "frame_indices": frame_indices, "timestamps_s": timestamps_s,
        "active_endpoint_mask": active.copy(),
    }


def restore_active_identity(identity: dict[str, Any], active_indices: np.ndarray) -> dict[str, Any]:
    """Map a subset's local indices back to canonical S1–S8 endpoint slots."""
    ids = np.asarray(active_indices)
    if (ids.dtype != np.int64 or ids.ndim != 1 or not 1 <= len(ids) <= 16
            or np.any(ids < 0) or np.any(ids >= 16) or not np.all(np.diff(ids) > 0)):
        raise ValueError("active endpoint indices must be strictly ordered original IDs")
    local = np.asarray(identity["accepted_endpoint_indices"])
    if (local.dtype != np.int64 or local.ndim != 1 or np.any(local < 0)
            or np.any(local >= len(ids)) or not np.all(np.diff(local) > 0)):
        raise ValueError("invalid local accepted endpoint indices")
    scores = np.asarray(identity["selection_scores"])
    coords = np.asarray(identity["sampled_queries_internal_txy"])
    if scores.shape != (len(ids),) or coords.shape != (len(ids), 3):
        raise ValueError("active preflight shape mismatch")
    result = dict(identity)
    result["accepted_endpoint_indices"] = ids[local].copy()
    result["rejected_endpoints"] = ~np.isin(np.arange(16), ids[local])
    result["active_endpoint_mask"] = np.isin(np.arange(16), ids)
    result["selection_scores"] = np.full(16, np.nan, dtype=np.float64)
    result["selection_scores"][ids] = scores
    result["sampled_queries_internal_txy"] = np.full((16, 3), np.nan, dtype=np.float64)
    result["sampled_queries_internal_txy"][ids] = coords
    return result


def validate_query_provenance(request: dict[str, Any], active: np.ndarray) -> list[str]:
    origins = request.get("query_origin", ["manual_reference"] * 16)
    if (not isinstance(origins, list) or len(origins) != 16
            or any(value not in {"manual_reference", "predicted_handoff", "missing"} for value in origins)
            or any((value == "missing") == bool(enabled)
                   for value, enabled in zip(origins, active, strict=True))):
        raise ValueError("query provenance must distinguish active origins from missing endpoint slots")
    if (request.get("window_policy") is not None or not active.all() or "predicted_handoff" in origins):
        if request.get("window_policy") != WINDOW_POLICY_ID:
            raise ValueError("predicted/subset queries require explicit window linkage policy")
    return list(origins)


def validate_outputs(
    track2d: np.ndarray, visibility_scores: np.ndarray, confidence: np.ndarray,
    frame_indices: np.ndarray, timestamps_s: np.ndarray, transform: dict[str, Any],
    rejected_endpoints: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Validate pinned upstream [T,N,xyd] output; never fabricate missing points.

    Visibility is a raw score, not a calibrated probability: the pinned model
    adds 0.2 to sigmoid(logits). Its visualizer uses score > 0.5. Retain that raw
    score and threshold separately; exclude out-of-frame observations as missing.
    """
    count = len(frame_indices)
    raw = np.asarray(track2d)
    scores = np.asarray(visibility_scores)
    conf = np.asarray(confidence)
    if raw.shape != (count, 16, 3):
        raise ValueError("upstream track2d must have shape [T,16,3] (x,y,inferred depth)")
    if scores.shape != (count, 16, 1) or conf.shape != (count, 16, 1):
        raise ValueError("upstream visibility and confidence must have shape [T,16,1]")
    if timestamps_s.shape != (count,) or frame_indices.dtype != np.int64 or timestamps_s.dtype != np.float64:
        raise ValueError("output timeline must retain input int64 indices and float64 timestamps")
    rejected = np.zeros(16, dtype=bool) if rejected_endpoints is None else np.asarray(rejected_endpoints)
    if rejected.shape != (16,) or rejected.dtype != np.bool_:
        raise ValueError("rejected endpoints must be bool [16]")
    if (not np.isnan(raw[:, rejected]).all() or not np.isnan(scores[:, rejected]).all()
            or not np.isnan(conf[:, rejected]).all()):
        raise ValueError("rejected endpoint coordinates and scores must remain missing")
    if not np.isfinite(scores[:, ~rejected]).all() or not np.isfinite(conf[:, ~rejected]).all():
        raise ValueError("visibility and confidence must be finite")
    if np.any(conf < 0) or np.any(conf > 1):
        raise ValueError("upstream confidence must be within [0,1]")
    visible = scores[..., 0] > 0.5
    if not np.isfinite(raw[..., :2][visible]).all():
        raise ValueError("visible coordinates must be finite")
    tracks = transform_points(raw[..., :2], transform, inverse=True)
    finite = np.isfinite(tracks).all(axis=-1)
    prepared_in_bounds = ((raw[..., 0] >= 0) & (raw[..., 1] >= 0)
                          & (raw[..., 0] <= transform["prepared_width"] - 1)
                          & (raw[..., 1] <= transform["prepared_height"] - 1))
    in_bounds = (finite & prepared_in_bounds & (tracks[..., 0] >= 0) & (tracks[..., 1] >= 0)
                 & (tracks[..., 0] <= transform["source_width"] - 1)
                 & (tracks[..., 1] <= transform["source_height"] - 1))
    valid = visible & in_bounds
    tracks[~valid] = np.nan
    return {
        "tracks_xy": tracks, "raw_tracks_prepared_xyd": raw.copy(),
        "visibility_scores": scores[..., 0].copy(), "confidence": conf[..., 0].copy(),
        "visible": visible, "in_bounds": in_bounds, "valid": valid,
        "frame_indices": frame_indices.copy(), "timestamps_s": timestamps_s.copy(),
        "endpoint_indices": np.arange(16, dtype=np.int64),
        "rejected_endpoints": rejected.copy(),
    }


def _stage(name: str) -> None:
    print(json.dumps({"stage": name}), flush=True)


def _verify_repository(repository: Path) -> None:
    common = {"cwd": repository, "text": True, "capture_output": True, "timeout": 30, "check": True}
    revision = subprocess.run(["git", "rev-parse", "HEAD"], **common).stdout.strip()
    if revision != REPOSITORY_SHA:
        raise ValueError(f"upstream repository revision mismatch: {revision}")
    if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], **common).stdout.strip():
        raise ValueError("upstream tracked source has local modifications")


def run_probe(request: dict[str, Any]) -> dict[str, Any]:
    started = perf_counter()
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[name] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    repository = Path(request["repository_root"]).resolve(strict=True)
    output = Path(request["output_directory"]).resolve(strict=True)
    request_id = str(request["request_id"])
    if not request_id.strip() or len(request_id) > 200:
        raise ValueError("request_id must be a nonempty bounded identifier")
    if (output / "arrays.npz").exists():
        raise ValueError("refusing to overwrite existing probe arrays")
    _stage("verifying_source_and_checkpoints")
    _verify_repository(repository)
    checkpoint_dirs = {
        key: Path(request[f"{key}_checkpoint_directory"]).resolve(strict=True)
        for key in CHECKPOINT_SHA256
    }
    checkpoint_evidence: dict[str, Any] = {}
    for key, directory in checkpoint_dirs.items():
        weights = directory / "model.safetensors"
        actual = sha256_file(weights)
        if actual != CHECKPOINT_SHA256[key]:
            raise ValueError(f"{key} checkpoint SHA-256 mismatch")
        config_path = directory / "config.json"
        config_hash = sha256_file(config_path)
        if config_hash != CONFIG_SHA256[key]:
            raise ValueError(f"{key} checkpoint config SHA-256 mismatch")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if key == "offline" and config.get("args", {}).get("moge_as_base", False):
            raise ValueError("unexpected additional MoGe model requested by checkpoint config")
        checkpoint_evidence[key] = {
            "directory": str(directory), "sha256": actual, "bytes": weights.stat().st_size,
            "config_sha256": config_hash,
        }
    if request.get("identity_policy") != POLICY_ID:
        raise ValueError("request must explicitly select the approved identity policy")
    if request.get("attention_policy") != ATTENTION_POLICY_ID:
        raise ValueError("request must explicitly select the fail-closed attention policy")
    frames_path = Path(request["frames_path"]).resolve(strict=True)
    if sha256_file(frames_path) != request["input_frames_sha256"]:
        raise ValueError("prepared frame bundle changed before worker validation")
    with np.load(frames_path, allow_pickle=False) as archive:
        inputs = validate_inputs(*(archive[key] for key in (
            "frames_rgb", "query_points_xy", "frame_indices", "timestamps_s",
        )), active_endpoint_mask=(archive["active_endpoint_mask"]
                                 if "active_endpoint_mask" in archive.files else None))
    frames = inputs["frames_rgb"]
    query_origins = validate_query_provenance(request, inputs["active_endpoint_mask"])
    count, height, width, _ = frames.shape
    transform = official_preprocess_transform(height, width)
    prepared_queries = transform_points(inputs["query_points_xy"], transform)
    active_indices = np.flatnonzero(inputs["active_endpoint_mask"]).astype(np.int64)
    selected_queries = prepared_queries[active_indices]
    if (np.any(selected_queries < 0)
            or np.any(selected_queries[:, 0] > transform["prepared_width"] - 1)
            or np.any(selected_queries[:, 1] > transform["prepared_height"] - 1)):
        raise ValueError("official resize/crop excludes an endpoint; no crop workaround attempted")
    queries_txy = np.column_stack((np.zeros(len(active_indices)), selected_queries)).astype(np.float32)

    _stage("importing_official_models")
    sys.path.insert(0, str(repository))
    import torch
    from models.SpaTrackV2.models.predictor import Predictor
    from models.SpaTrackV2.models.vggt4track.models.vggt_moe import VGGT4Track
    from models.SpaTrackV2.models.vggt4track.utils.load_fn import preprocess_image

    if sys.version_info[:2] != (3, 11) or torch.__version__ != "2.4.1+cu124":
        raise ValueError("probe requires Python 3.11 and torch 2.4.1+cu124")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no CPU fallback attempted")
    # Only the probe-owned output directory receives any upstream relative I/O.
    os.chdir(output)
    torch.cuda.reset_peak_memory_stats()
    video = preprocess_image(torch.from_numpy(frames).permute(0, 3, 1, 2).float())
    expected_video_shape = (count, 3, transform["prepared_height"], transform["prepared_width"])
    if tuple(video.shape) != expected_video_shape:
        raise ValueError("official preprocessing shape disagrees with recorded coordinate transform")

    _stage("loading_front_checkpoint")
    front = VGGT4Track.from_pretrained(str(checkpoint_dirs["front"]), local_files_only=True)
    front.eval()
    front.to("cuda")
    _stage("front_rgb_inference")
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=torch.bfloat16):
        front_input = video[None].cuda() / 255
        predictions = front(front_input)
    torch.cuda.synchronize()
    # These are exactly the inputs passed from Front to Predictor in inference.py.
    depth = predictions["points_map"][..., 2].detach().float().cpu().numpy()
    extrinsics = predictions["poses_pred"].detach().float().cpu().numpy()[0]
    intrinsics = predictions["intrs"].detach().float().cpu().numpy()[0]
    front_mask_scores = predictions["unc_metric"].detach().float().cpu().numpy()
    uncertainty = front_mask_scores > 0.5
    hp, wp = video.shape[-2:]
    if (depth.shape != (count, hp, wp) or uncertainty.shape != depth.shape
            or extrinsics.shape != (count, 4, 4) or intrinsics.shape != (count, 3, 3)):
        raise ValueError("unexpected official Front output shape")
    if not (np.isfinite(depth).all() and np.isfinite(extrinsics).all() and np.isfinite(intrinsics).all()):
        raise ValueError("official Front returned nonfinite geometry")
    front_peak = int(torch.cuda.max_memory_allocated())
    del predictions, front_input, front
    gc.collect()
    torch.cuda.empty_cache()
    _stage("front_released_loading_offline_checkpoint")
    model = Predictor.from_pretrained(str(checkpoint_dirs["offline"]), local_files_only=True)
    model.spatrack.track_num = 756  # official inference.py --vo_points default
    model.eval()
    model.to("cuda")  # Upstream Predictor.to returns None; do not chain assignment.
    _stage("offline_identity_preflight")

    def persist_identity_evidence(evidence: dict[str, Any]) -> None:
        # Persist before tracking so a later kernel/runtime error cannot erase
        # the rejection mask or its explicit original endpoint mapping.
        evidence = restore_active_identity(evidence, active_indices)
        with (output / "identity_preflight.npz").open("xb") as stream:
            np.savez_compressed(stream, **{
                key: value for key, value in evidence.items() if isinstance(value, np.ndarray)
            }, query_points_xy=inputs["query_points_xy"],
                front_mask_scores=front_mask_scores, front_inferred_depth=depth)
        _stage("offline_tracking_accepted_endpoints" if len(evidence["accepted_endpoint_indices"])
               else "all_endpoints_rejected_no_tracking")

    from models.SpaTrackV2.models.tracker3D.co_tracker import utils as attention_module

    def persist_attention_failure(diagnostic, tensors):
        # Observe the failing call only; never alter tensors or continue tracking.
        byte_count = sum(value.numel() * 4 for value in tensors.values())
        diagnostic["tensor_snapshot_bytes_f32"] = byte_count
        diagnostic["tensor_snapshot_saved"] = byte_count <= 64 * 1024 * 1024
        if diagnostic["tensor_snapshot_saved"]:
            path = output / "attention_failure_tensors.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream, **{key: cpu_array(value) for key, value in tensors.items()})
            diagnostic["tensor_snapshot_sha256"] = sha256_file(path)
        with (output / "attention_failure.json").open("x", encoding="utf-8") as stream:
            json.dump(diagnostic, stream, indent=2, allow_nan=False)

    def persist_attention_policy(evidence):
        with (output / "attention_policy.json").open("x", encoding="utf-8") as stream:
            json.dump(evidence, stream, indent=2, allow_nan=False)

    with (torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16),
          native_tensor_attention(
              attention_module, on_failure=persist_attention_failure,
              layer_names={id(layer): name for name, layer in model.named_modules()},
              on_exit=persist_attention_policy,
          ) as attention_evidence):
        returned, identity = predict_with_endpoint_identity(
            model, sys.modules[type(model.spatrack).__module__], video,
            on_preflight=persist_identity_evidence,
            depth=depth, intrs=intrinsics, extrs=extrinsics,
            queries=queries_txy, fps=1, full_point=False, iters_track=4,
            query_no_BA=True, fixed_cam=False, stage=1, unc_metric=uncertainty,
            support_frame=count - 1, replace_ratio=0.2,
        )
    if returned is not None and attention_evidence["calls"] == 0:
        raise ValueError("tracking did not execute the declared attention policy")
    identity = restore_active_identity(identity, active_indices)
    torch.cuda.synchronize()
    _stage("validating_endpoint_results")
    accepted = identity["accepted_endpoint_indices"]
    geometry: dict[str, np.ndarray] = {}
    if returned is None:
        tracks2d = np.full((count, 16, 3), np.nan)
        visibility = np.full((count, 16, 1), np.nan)
        confidence = np.full((count, 16, 1), np.nan)
    else:
        if not isinstance(returned, tuple) or len(returned) != 9:
            raise ValueError("unexpected official Predictor return protocol")
        (
            cameras, intrinsics_out, point_map, depth_confidence,
            tracks3d, tracks2d, visibility, confidence, returned_video,
        ) = returned
        if tuple(returned_video.shape) != tuple(video.shape) or not torch.equal(returned_video.cpu(), video):
            raise ValueError("returned video does not preserve the prepared input frame sequence")
        tracks2d = scatter_endpoint_array(cpu_array(tracks2d), accepted)
        visibility = scatter_endpoint_array(cpu_array(visibility), accepted)
        confidence = scatter_endpoint_array(cpu_array(confidence), accepted)
        geometry = {
            "model_inferred_point_map": cpu_array(point_map),
            "model_inferred_depth_confidence": cpu_array(depth_confidence),
            "model_inferred_camera_to_world": cpu_array(cameras),
            "model_inferred_intrinsics": cpu_array(intrinsics_out),
            "model_inferred_tracks3d_rgb": scatter_endpoint_array(cpu_array(tracks3d), accepted),
        }
    arrays = validate_outputs(
        tracks2d, visibility, confidence,
        inputs["frame_indices"], inputs["timestamps_s"], transform,
        rejected_endpoints=identity["rejected_endpoints"],
    )
    arrays.update({
        "query_points_xy": inputs["query_points_xy"].copy(),
        "queries_prepared_txy": np.column_stack((np.zeros(16), prepared_queries)),
        "active_endpoint_mask": inputs["active_endpoint_mask"].copy(),
        "selection_scores": identity["selection_scores"], "accepted_endpoint_indices": accepted,
        **geometry,
    })
    raw_first_xy = transform_points(arrays["raw_tracks_prepared_xyd"][0, :, :2], transform, inverse=True)
    first_error = np.linalg.norm(raw_first_xy - inputs["query_points_xy"], axis=-1)
    finite_first_error = first_error[np.isfinite(first_error)]
    arrays_path = output / "arrays.npz"
    with arrays_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    status = ("no_valid_endpoints" if not len(accepted) else
              "ok" if arrays["valid"].any() else "no_valid_observations")
    return {
        "schema_version": 1, "status": status, "request_id": request_id,
        "backend_operational": False, "scope": "bounded endpoint inference feasibility only",
        "repository_sha": REPOSITORY_SHA, "checkpoints": checkpoint_evidence,
        "input_sha256": sha256_file(frames_path),
        "output_arrays": str(arrays_path), "output_sha256": sha256_file(arrays_path),
        "frame_count": count, "endpoint_count": 16, "coordinate_transform": transform,
        "active_query_count": len(active_indices),
        "query_origin": query_origins,
        "window_policy": request.get("window_policy"),
        "timestamps_preserved": True,
        "endpoint_order": "accepted original IDs scattered into fixed S1-S8 lower/upper slots",
        "identity_policy": POLICY_ID,
        "attention_policy": attention_evidence,
        "upstream_api_mode_changed": True,
        "rejected_endpoint_count": int(identity["rejected_endpoints"].sum()),
        "accepted_endpoint_count": len(accepted),
        "endpoint_tracking_executed": identity["tracking_executed"],
        "rejection_handling_completed": True,
        "endpoint_smoke_passed": status == "ok",
        "identity_preflight_sha256": sha256_file(output / "identity_preflight.npz"),
        "visibility_threshold": 0.5, "visibility_scores_are_probabilities": False,
        "valid_observations": int(arrays["valid"].sum()),
        "first_frame_query_residual_px_max": (
            float(finite_first_error.max()) if finite_first_error.size else None
        ),
        "query_alignment_is_accuracy_validation": False,
        "depth_label": DEPTH_LABEL, "depth_is_measured": False,
        "front_released_before_offline_load": True,
        "upstream_source_modified": False, "precision_or_resolution_workaround": False,
        "dependency_profile": (
            "inference-only with explicit identity and fail-closed native tensor attention policies"
        ),
        "torch_version": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "front_peak_vram_bytes": front_peak, "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "elapsed_s": perf_counter() - started,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request: dict[str, Any] = {}
    output: Path | None = None
    try:
        request = json.loads(Path(args.request).resolve(strict=True).read_text(encoding="utf-8"))
        output = Path(request["output_directory"]).resolve(strict=True)
        if not output.is_dir() or (output / "response.json").exists():
            raise ValueError("output must be an existing directory without a prior response.json")
        response = run_probe(request)
    except Exception as exc:
        response = {
            "schema_version": 1, "status": "error", "request_id": str(request.get("request_id", "")),
            "backend_operational": False, "error_type": type(exc).__name__, "error": str(exc),
            "traceback": traceback.format_exc(), "depth_is_measured": False,
        }
    if output is not None and output.is_dir() and not (output / "response.json").exists():
        with (output / "response.json").open("x", encoding="utf-8") as stream:
            json.dump(response, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(response, allow_nan=False), flush=True)
    return 0 if response["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
