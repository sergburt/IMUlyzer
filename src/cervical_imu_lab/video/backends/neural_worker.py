"""Standalone worker entry point for optional learned point trackers.

This file is launched by a backend-specific Python executable.  Keep imports
of PyTorch and upstream repositories inside the selected runner so the main
PySide6 process remains independent of those environments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from hashlib import sha256
from pathlib import Path
from typing import Any
from time import perf_counter

import numpy as np
from cervical_imu_lab.video.processing_log import CURRENT, ENV_DIRECTORY, ProcessingLog, event, measure, timed

from cervical_imu_lab.video.backends.neural_protocol import (
    PROTOCOL_VERSION,
    NeuralRuntimeManifest,
    verify_checkpoint_sha256,
    with_model_input_resolution,
)


@timed("worker_request_checkpoint_verification_and_memmap")
def _load_request(path: Path) -> tuple[dict[str, Any], NeuralRuntimeManifest, np.memmap]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("neural request must contain one JSON object")
    if int(payload.get("protocol_version", -1)) != PROTOCOL_VERSION:
        raise ValueError("neural request uses an incompatible protocol version")
    request_id = str(payload.get("request_id", "")).strip()
    if not request_id:
        raise ValueError("neural request id is required")
    backend_id = str(payload.get("backend_id", "")).strip().lower()
    expected_digest = payload.get("expected_runtime_manifest_sha256")
    manifest = NeuralRuntimeManifest.from_path(
        payload["manifest_path"], expected_backend_id=backend_id, expected_manifest_sha256=expected_digest,
    )
    if expected_digest is not None:
        # A bound snapshot already contains its resolved checkpoint. Never search
        # sibling registration files from a private per-request directory.
        resolution = payload.get("model_input_resolution")
        if resolution is not None and (
            type(resolution) is not int or resolution not in {256, 512}
            or int(manifest.model_options.get("resolution", 256)) != resolution
        ):
            raise ValueError("bound runtime manifest does not match the requested model resolution")
        manifest = with_model_input_resolution(manifest, resolution)
    else:
        # Legacy direct worker requests retain their resolution-selection API.
        manifest = with_model_input_resolution(manifest, payload.get("model_input_resolution"))
    verify_checkpoint_sha256(manifest)
    payload["_runtime_identity"] = manifest.runtime_identity()
    payload["_runtime_manifest_sha256"] = expected_digest or sha256(
        Path(payload["manifest_path"]).read_bytes()
    ).hexdigest()
    shape = tuple(int(value) for value in payload["frame_shape"])
    if len(shape) != 4 or shape[-1] != 3 or any(value <= 0 for value in shape):
        raise ValueError("neural frame spool shape is invalid")
    if payload.get("frame_dtype") != "uint8":
        raise ValueError("neural worker accepts only uint8 RGB frames")
    frames_path = Path(payload["frames_path"]).expanduser().resolve()
    expected_bytes = int(np.prod(shape, dtype=np.int64))
    if not frames_path.is_file() or frames_path.stat().st_size != expected_bytes:
        raise ValueError("neural frame spool size does not match its declared shape")
    queries = np.asarray(payload["query_points_xy"], dtype=np.float32)
    if queries.shape != (16, 2) or not np.isfinite(queries).all():
        raise ValueError("neural worker requires exactly 16 finite endpoint queries")
    indices = np.asarray(payload["frame_indices"], dtype=np.int64)
    timestamps = np.asarray(payload["timestamps_s"], dtype=np.float64)
    if indices.shape != (shape[0],) or timestamps.shape != indices.shape:
        raise ValueError("neural frame identity arrays do not match the frame spool")
    if np.any(indices < 0) or (len(indices) > 1 and np.any(np.diff(indices) <= 0)):
        raise ValueError("neural frame indices must be strictly increasing")
    if not np.isfinite(timestamps).all() or (len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0.0)):
        raise ValueError("neural presentation timestamps must be finite and increasing")
    if payload.get("tapnext_corrections") is not None:
        from cervical_imu_lab.video.backends.tapnext_corrections import validate_correction_payload

        if manifest.model_variant.lower() not in {"tapnextpp", "tapnext++"}:
            raise ValueError("reviewed correction passes require TAPNext++")
        validate_correction_payload(payload["tapnext_corrections"], backend_id, indices, shape[1:3])
    output = Path(payload["output_directory"]).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    payload["request_id"] = request_id
    payload["backend_id"] = backend_id
    payload["query_points_xy"] = queries
    payload["output_directory"] = output
    frames = np.memmap(frames_path, dtype=np.uint8, mode="c", shape=shape)
    return payload, manifest, frames


def _torch_device(manifest: NeuralRuntimeManifest):
    import torch

    if manifest.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("runtime manifest requests CUDA but PyTorch cannot access it")
    device = torch.device(manifest.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return device


def _torch_runtime_metadata(torch: Any, device: Any) -> dict[str, Any]:
    """Return JSON-safe hardware and peak-memory evidence after inference."""

    if device.type != "cuda":
        return {
            "device": str(device),
            "torch_version": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_name": "",
            "gpu_total_memory_bytes": 0,
            "gpu_free_memory_bytes_after_inference": 0,
            "gpu_peak_allocated_bytes": 0,
            "gpu_peak_reserved_bytes": 0,
        }
    torch.cuda.synchronize(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "cuda_available": True,
        "cuda_runtime_version": str(torch.version.cuda),
        "gpu_name": str(torch.cuda.get_device_name(device)),
        "gpu_compute_capability": list(torch.cuda.get_device_capability(device)),
        "gpu_total_memory_bytes": int(total_bytes),
        "gpu_free_memory_bytes_after_inference": int(free_bytes),
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }


def _expand_interval(
    lower: int,
    upper: int,
    *,
    minimum_size: int,
    limit: int,
) -> tuple[int, int]:
    size = upper - lower
    if size >= minimum_size or size >= limit:
        return max(0, lower), min(limit, upper)
    missing = minimum_size - size
    lower -= missing // 2
    upper += missing - missing // 2
    if lower < 0:
        upper = min(limit, upper - lower)
        lower = 0
    if upper > limit:
        lower = max(0, lower - (upper - limit))
        upper = limit
    return lower, upper


def _prepare_roi(
    frames: np.ndarray,
    queries_xy: np.ndarray,
    manifest: NeuralRuntimeManifest,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], dict[str, Any]]:
    """Crop around all 16 endpoints and express queries in ROI coordinates."""

    height, width = frames.shape[1:3]
    enabled = bool(manifest.model_options.get("roi_enabled", True))
    if not enabled:
        return (
            frames,
            queries_xy.copy(),
            (0, 0),
            {
                "enabled": False,
                "source_shape_hw": [int(height), int(width)],
                "bounds_xyxy": [0, 0, int(width), int(height)],
                "origin_xy": [0, 0],
                "inverse_transform": "source_xy = model_output_xy + origin_xy",
            },
        )
    margin = int(manifest.model_options.get("roi_margin_px", 128))
    minimum_size = int(manifest.model_options.get("roi_min_size_px", 256))
    if margin < 0:
        raise ValueError("ROI margin must be non-negative pixels")
    if minimum_size < 32:
        raise ValueError("ROI minimum size must be at least 32 pixels")
    minimum_width = min(width, minimum_size)
    minimum_height = min(height, minimum_size)
    x0 = max(0, int(np.floor(np.min(queries_xy[:, 0]))) - margin)
    y0 = max(0, int(np.floor(np.min(queries_xy[:, 1]))) - margin)
    x1 = min(width, int(np.ceil(np.max(queries_xy[:, 0]))) + margin + 1)
    y1 = min(height, int(np.ceil(np.max(queries_xy[:, 1]))) + margin + 1)
    x0, x1 = _expand_interval(x0, x1, minimum_size=minimum_width, limit=width)
    y0, y1 = _expand_interval(y0, y1, minimum_size=minimum_height, limit=height)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("deterministic neural ROI is empty")
    local_queries = queries_xy.copy()
    local_queries[:, 0] -= x0
    local_queries[:, 1] -= y0
    roi_frames = frames[:, y0:y1, x0:x1, :]
    return (
        roi_frames,
        local_queries,
        (x0, y0),
        {
            "enabled": True,
            "source_shape_hw": [int(height), int(width)],
            "bounds_xyxy": [int(x0), int(y0), int(x1), int(y1)],
            "origin_xy": [int(x0), int(y0)],
            "margin_px": margin,
            "minimum_size_px": minimum_size,
            "roi_shape_hw": [int(y1 - y0), int(x1 - x0)],
            "query_coordinate_transform": "roi_xy = source_xy - origin_xy",
            "inverse_transform": "source_xy = model_output_xy + origin_xy",
        },
    )


def _restore_source_coordinates(tracks: np.ndarray, origin_xy: tuple[int, int]) -> np.ndarray:
    restored = np.asarray(tracks, dtype=np.float64).copy()
    restored[..., 0] += origin_xy[0]
    restored[..., 1] += origin_xy[1]
    return restored


def _cotracker_online_windows(
    frame_count: int,
    window_length: int,
) -> tuple[tuple[int, int], ...]:
    """Return official half-window-overlap source slices ending exactly at T."""

    if frame_count <= 0:
        raise ValueError("CoTracker3 online scheduling requires at least one frame")
    if window_length < 4 or window_length % 2:
        raise ValueError("CoTracker3 online window length must be an even integer >= 4")
    step = window_length // 2
    start = 0
    windows: list[tuple[int, int]] = []
    while True:
        stop = min(frame_count, start + window_length)
        windows.append((start, stop))
        if stop == frame_count:
            break
        start += step
    return tuple(windows)


def _tapir_torch_options(manifest: NeuralRuntimeManifest) -> tuple[bool, bool, int, float]:
    """Reject mismatched model identities before importing an optional framework."""
    if manifest.backend_id not in {"tapir", "bootstapir", "bootstapir_online"}:
        raise ValueError("the PyTorch TAPIR runner needs a distinct supported variant")
    if manifest.model_variant.lower() != manifest.backend_id:
        raise ValueError("TAPIR model variant must match its selected backend")
    causal = manifest.backend_id == "bootstapir_online"
    boots = manifest.backend_id != "tapir"
    if causal and manifest.checkpoint_path.name != "causal_bootstapir_checkpoint.pt":
        raise ValueError("BootsTAPIR Online requires the official causal_bootstapir_checkpoint.pt asset")
    resolution = int(manifest.model_options.get("resolution", 256))
    if resolution not in {256, 512}:
        raise ValueError("TAPIR inference supports only validated 256 or 512 square input")
    threshold = float(manifest.model_options.get("visibility_threshold", 0.5))
    if not 0.0 < threshold < 1.0:
        raise ValueError("TAPIR visibility threshold must lie in (0, 1)")
    return causal, boots, resolution, threshold


def _tapir_torch_pyramid_level(state: dict[str, Any]) -> int:
    """Use the released checkpoint's correlation width, not constructor defaults."""
    weight = state.get("torch_pips_mixer.linear.weight")
    shape = getattr(weight, "shape", ())
    if len(shape) != 2 or shape[0] != 512 or (int(shape[1]) - 388) % 49:
        raise ValueError("TAPIR checkpoint has an unrecognized PIPs mixer input")
    level = (int(shape[1]) - 388) // 49 - 2
    if level not in {0, 1}:
        raise ValueError(f"unsupported TAPIR checkpoint pyramid level {level}")
    return level


def _run_tapir(
    frames: np.ndarray,
    queries_xy: np.ndarray,
    manifest: NeuralRuntimeManifest,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    causal, boots, resolution, threshold = _tapir_torch_options(manifest)
    import torch
    import torch.nn.functional as functional
    from tapnet.torch import tapir_model

    device = _torch_device(manifest)
    state = torch.load(manifest.checkpoint_path, map_location="cpu", weights_only=True)
    pyramid_level = _tapir_torch_pyramid_level(state)
    # The Torch constructor's upstream spelling really is use_casual_conv.
    # Plain TAPIR does not have the four additional Boots feature convolutions.
    model = tapir_model.TAPIR(pyramid_level=pyramid_level, extra_convs=boots, use_casual_conv=causal)
    model.load_state_dict(state)
    model = model.to(device).eval()

    def prepare_frames(selected):
        frame_tensor = torch.from_numpy(np.ascontiguousarray(selected)).to(device)
        frame_tensor = frame_tensor.permute(0, 3, 1, 2).float()
        frame_tensor = functional.interpolate(
            frame_tensor,
            size=(resolution, resolution),
            mode="bilinear",
            align_corners=False,
        )
        return frame_tensor.permute(0, 2, 3, 1).div_(127.5).sub_(1.0)[None]
    height, width = frames.shape[1:3]
    query_tyx = np.zeros((len(queries_xy), 3), dtype=np.float32)
    query_tyx[:, 1] = queries_xy[:, 1] * resolution / height
    query_tyx[:, 2] = queries_xy[:, 0] * resolution / width
    query_tensor = torch.from_numpy(query_tyx).to(device)
    with torch.inference_mode():
        if causal:
            from cervical_imu_lab.video.backends.tapir_online import causal_sequence

            def initialize(frame):
                grids = model.get_feature_grids(frame, is_training=False)
                features = model.get_query_features(
                    frame, is_training=False, query_points=query_tensor[None], feature_grids=grids
                )
                context = model.construct_initial_causal_state(
                    len(queries_xy), len(features.resolutions) - 1
                )
                context = [{key: value.to(device) for key, value in level.items()} for level in context]
                return features, context

            def predict(frame, features, context):
                grids = model.get_feature_grids(frame, is_training=False)
                output = model.estimate_trajectories(
                    frame.shape[-3:-1],
                    is_training=False,
                    feature_grids=grids,
                    query_features=features,
                    query_points_in_video=None,
                    query_chunk_size=64,
                    causal_context=context,
                    get_causal_context=True,
                )
                p = model.num_pips_iter
                xy = torch.mean(torch.stack(output["tracks"][p::p]), dim=0)
                occ = torch.mean(torch.stack(output["occlusion"][p::p]), dim=0)
                dist = torch.mean(torch.stack(output["expected_dist"][p::p]), dim=0)
                probability = (1 - torch.sigmoid(occ)) * (1 - torch.sigmoid(dist))
                return (
                    xy[0, :, 0].float().cpu().numpy(),
                    probability[0, :, 0].float().cpu().numpy(),
                    output["causal_context"],
                )

            tracks, confidence = causal_sequence(
                len(frames), lambda i: prepare_frames(frames[i : i + 1]), initialize, predict
            )
        else:
            output = model(prepare_frames(frames), query_tensor[None])
            probability = (1.0 - torch.sigmoid(output["occlusion"][0])) * (
                1.0 - torch.sigmoid(output["expected_dist"][0])
            )
            # Upstream TAPIR returns [queries, frames, (x, y)].
            tracks = output["tracks"][0].permute(1, 0, 2).float().cpu().numpy()
            confidence = probability.permute(1, 0).float().cpu().numpy()
    tracks[..., 0] *= width / resolution
    tracks[..., 1] *= height / resolution
    visible = confidence > threshold
    metadata = {
        "algorithm": manifest.model_variant,
        "input_resolution": [resolution, resolution],
        "temporal_mode": "online_causal" if causal else "offline_bidirectional",
        "future_frames_used": not causal,
        "query_feature_source": "first tracked frame only",
        "refinement_aggregation": "mean of final refinement per resolution",
        "extra_convs": boots,
        "pyramid_level": pyramid_level,
        "execution_mode": (
            "official PyTorch causal BootsTAPIR; one frame and previous causal context"
            if causal else "official PyTorch TAPIR full sequence"
        ),
        "confidence_semantics": (
            "(1-sigmoid(occlusion_logit))*(1-sigmoid(expected-distance logit)); "
            "model score, not calibrated probability"
        ),
        "visibility_threshold": threshold,
        "upstream_coordinate_format": "query t,y,x; output x,y",
    }
    metadata.update(_torch_runtime_metadata(torch, device))
    return tracks, visible, confidence, metadata


def _tapnext_support_points(
    queries_xy: np.ndarray,
    frame_shape: tuple[int, int],
    manifest: NeuralRuntimeManifest,
    source_origin_xy: tuple[int, int],
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Append optional support points while preserving endpoint order 0..15."""

    support: list[np.ndarray] = []
    explicit = np.asarray(
        manifest.model_options.get("tapnext_support_points_xy", []),
        dtype=np.float32,
    )
    if explicit.size:
        if explicit.ndim != 2 or explicit.shape[1] != 2 or not np.isfinite(explicit).all():
            raise ValueError("TAPNext support points must be a finite N x 2 source-pixel array")
        explicit = explicit.copy()
        explicit[:, 0] -= source_origin_xy[0]
        explicit[:, 1] -= source_origin_xy[1]
        support.append(explicit)
    grid_size = int(manifest.model_options.get("tapnext_support_grid_size", 0))
    if grid_size < 0 or grid_size > 16:
        raise ValueError("TAPNext support grid size must lie in [0, 16]")
    height, width = frame_shape
    if grid_size:
        x = np.linspace(0.0, width - 1.0, grid_size + 2, dtype=np.float32)[1:-1]
        y = np.linspace(0.0, height - 1.0, grid_size + 2, dtype=np.float32)[1:-1]
        grid_x, grid_y = np.meshgrid(x, y)
        support.append(np.stack((grid_x.ravel(), grid_y.ravel()), axis=1))
    if support:
        support_points = np.concatenate(support, axis=0)
        in_frame = (
            (support_points[:, 0] >= 0.0)
            & (support_points[:, 0] <= width - 1.0)
            & (support_points[:, 1] >= 0.0)
            & (support_points[:, 1] <= height - 1.0)
        )
        support_points = support_points[in_frame]
        all_queries = np.concatenate((queries_xy, support_points), axis=0)
    else:
        support_points = np.empty((0, 2), dtype=np.float32)
        all_queries = queries_xy
    return (
        all_queries,
        len(support_points),
        {
            "enabled": bool(len(support_points)),
            "support_point_count": int(len(support_points)),
            "endpoint_query_slice": [0, len(queries_xy)],
            "support_query_slice": [len(queries_xy), int(len(queries_xy) + len(support_points))],
            "endpoint_order_preserved": True,
            "support_points_are_not_exported_as_holders": True,
        },
    )


@timed("tapnext_baseline_total")
def _run_tapnext(
    frames: np.ndarray,
    queries_xy: np.ndarray,
    manifest: NeuralRuntimeManifest,
    *,
    source_origin_xy: tuple[int, int] = (0, 0),
    model: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    with measure("framework_import_and_device"):
        import torch
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        device = _torch_device(manifest)
    resolution = int(manifest.model_options.get("resolution", 256))
    if model is None:
        with measure("model_load", resolution=resolution, device=str(device)):
            model = TAPNextPP.from_checkpoint(
                manifest.checkpoint_path, device=device,
                half_precision=bool(manifest.model_options.get("half_precision", False)),
                compile_model=False, input_resolution=resolution,
            )
    return _tapnext_pass(
        model,
        frames,
        queries_xy,
        manifest,
        source_origin_xy,
        runtime_metadata=lambda: _torch_runtime_metadata(torch, device),
    )


def _run_tapnext_original(frames, queries_xy, manifest):
    from cervical_imu_lab.video.backends.tapnext_original import (
        run_original_tapnext,
        validate_original_runtime,
    )

    validate_original_runtime(manifest)
    import torch

    device = _torch_device(manifest)
    tracks, visible, confidence, metadata = run_original_tapnext(frames, queries_xy, manifest, device)
    metadata.update(_torch_runtime_metadata(torch, device))
    return tracks, visible, confidence, metadata


def _tapnext_pass(
    model, frames, queries_xy, manifest, source_origin_xy=(0, 0), *, runtime_metadata=lambda: {},
    pass_progress=None,
):
    """Fresh recurrent state, explicit query identity, one CPU frame at a time."""
    positions: list[np.ndarray] = []
    visibility: list[np.ndarray] = []
    state = None
    convert_s = model_s = copy_s = 0.
    pass_started = last_heartbeat = perf_counter()
    model_queries, support_count, support_metadata = _tapnext_support_points(
        queries_xy,
        frames.shape[1:3],
        manifest,
        source_origin_xy,
    )
    for index, frame_rgb in enumerate(frames):
        tick = perf_counter()
        frame_bgr = np.ascontiguousarray(np.asarray(frame_rgb)[..., ::-1])
        convert_s += perf_counter() - tick
        tick = perf_counter()
        point_xy, point_visible, state = model.track_frame(
            frame_bgr,
            query_points_xy=model_queries if index == 0 else None,
            state=state,
            autocast=bool(manifest.model_options.get("autocast", True)),
        )
        model_s += perf_counter() - tick
        tick = perf_counter()
        # Upstream buffers may be reused by subsequent calls: preserve raw output now.
        positions.append(np.asarray(point_xy[: len(queries_xy)], dtype=np.float64).copy())
        visibility.append(np.asarray(point_visible[: len(queries_xy)], dtype=np.bool_).copy())
        copy_s += perf_counter() - tick
        now = perf_counter()
        if now - last_heartbeat >= 5:
            event("tapnext_pass_progress", "progress", frames_done=index + 1, frames_total=len(frames),
                  elapsed_s=now - pass_started, model_call_s=model_s,
                  rgb_to_bgr_s=convert_s, output_copy_s=copy_s)
            last_heartbeat = now
            if pass_progress is not None:
                pass_progress(index + 1, now - pass_started)
    event("tapnext_frame_costs", frames=len(frames), query_points=len(queries_xy),
          roi_height=frames.shape[1], roi_width=frames.shape[2],
          elapsed_s=perf_counter() - pass_started, model_call_s=model_s,
          rgb_to_bgr_s=convert_s, output_copy_s=copy_s)
    tracks = np.stack(positions, axis=0)
    visible = np.stack(visibility, axis=0)
    confidence = visible.astype(np.float64)
    metadata = {
        "algorithm": manifest.model_variant,
        "input_resolution": [int(manifest.model_options.get("resolution", 256))] * 2,
        "confidence_semantics": (
            "binary upstream visible-logit decision exposed by TAPNextPP.track_frame; "
            "1/0 is not a calibrated probability"
        ),
        "visibility_threshold": "upstream visible logit > 0",
        "upstream_coordinate_format": "query t,y,x; wrapper output x,y",
        "support_points": support_metadata,
        "returned_endpoint_count": len(queries_xy),
        "discarded_support_track_count": int(support_count),
    }
    metadata.update(runtime_metadata())
    return tracks, visible, confidence, metadata


def _run_tapnext_jobs(frames, manifest, payload, jobs):
    """Plan exact cache hits before inference; one model, fresh state per miss."""
    from cervical_imu_lab.video.backends.tapnext_cache import PassCache, publish_status

    with measure("framework_import_and_device"):
        import torch
        from tapnet.tapnextpp.votsp2026.model import TAPNextPP
        device = _torch_device(manifest)
    observed = _torch_runtime_metadata(torch, device)
    execution = {key: value for key, value in observed.items()
                 if key in {"device", "torch_version", "cuda_runtime_version", "gpu_name", "gpu_compute_capability"}}
    execution["numpy_version"] = np.__version__
    if hasattr(torch, "backends"):
        import cv2
        execution.update(opencv_version=cv2.__version__,
                         deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                         matmul_precision=torch.get_float32_matmul_precision(),
                         cudnn_benchmark=torch.backends.cudnn.benchmark,
                         cudnn_deterministic=torch.backends.cudnn.deterministic,
                         cudnn_tf32=torch.backends.cudnn.allow_tf32,
                         matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                         cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""))
    cache = PassCache(frames, payload, manifest, execution)
    planned = []
    with measure("pass_cache_lookup", passes=len(jobs)):
        for job in jobs:
            identity = cache.identity(job["sequence"], job["queries"], job["origin"], job["roi"].shape[1:3],
                                      holder=job["holder"], direction=job["direction"],
                                      correction_policy=job.get("correction_policy"))
            planned.append((identity, cache.load(identity)))
    hits = sum(hit is not None for _, hit in planned)
    pending_frames = sum(len(job["sequence"]) for job, (_, hit) in zip(jobs, planned, strict=True) if hit is None)
    measured_frames = sum(len(job["sequence"]) for job, (_, hit) in zip(jobs, planned, strict=True) if hit is not None)
    measured_s = sum(hit[3]["elapsed_s"] for _, hit in planned if hit is not None)
    completed = computed = 0

    def status(job=None, frames_done=0, elapsed=0.):
        rate = (measured_s + elapsed) / (measured_frames + frames_done) if measured_frames + frames_done else None
        publish_status(payload, reused_passes=hits, total_passes=len(jobs), completed_passes=completed,
                       pending_passes=len(jobs) - hits - computed,
                       current_holder=job["holder"] if job else None,
                       current_direction=job["direction"] if job else None,
                       current_frames_done=frames_done,
                       remaining_frame_evaluations=max(0, pending_frames - frames_done),
                       estimated_inference_remaining_s=max(0, pending_frames - frames_done) * rate if rate else None,
                       cache_enabled=cache.enabled)

    status()
    results, audit, model = [], [], None
    for job, (identity, hit) in zip(jobs, planned, strict=True):
        job_started = perf_counter()
        if hit is not None:
            result = (*hit[:3], hit[3]["metadata"])
            record = hit[3]
            event("pass_cache_hit", holder=job["holder"], direction=job["direction"],
                  frames=len(job["sequence"]), key=record["key"], saved_inference_s=record["elapsed_s"])
        else:
            if model is None:
                with measure("model_load", resolution=int(manifest.model_options.get("resolution", 256)), device=str(device)):
                    model = TAPNextPP.from_checkpoint(
                        manifest.checkpoint_path, device=device,
                        half_precision=bool(manifest.model_options.get("half_precision", False)),
                        compile_model=False, input_resolution=int(manifest.model_options.get("resolution", 256)))
            status(job)
            started = perf_counter()
            with measure(job["stage"], **job["details"]):
                result = _tapnext_pass(model, job["roi"], job["queries"], manifest, job["origin"],
                                       pass_progress=lambda n, elapsed, j=job: status(j, n, elapsed))
            elapsed = perf_counter() - started
            with measure("pass_cache_write", holder=job["holder"], frames=len(job["sequence"])):
                record = cache.save(identity, result, elapsed)
            measured_s += elapsed
            measured_frames += len(job["sequence"])
            pending_frames -= len(job["sequence"])
            computed += 1
        results.append(result)
        audit.append({"key": record["key"] if record else None,
                      "reused": hit is not None, "holder": job["holder"], "direction": job["direction"],
                      "origin_request_id": record.get("origin_request_id") if record else payload.get("request_id"),
                      "array_sha256": record.get("array_sha256") if record else None,
                      "original_inference_s": record["elapsed_s"] if record else None})
        audit[-1].update(execution_elapsed_s=perf_counter() - job_started,
                         first_frame=int(payload["frame_indices"][job["sequence"][0]]),
                         last_frame=int(payload["frame_indices"][job["sequence"][-1]]),
                         correction_policy=job.get("correction_policy"))
        completed += 1
        status()
    return results, {"enabled": cache.enabled, "version": "tapnext_exact_raw_pass_v1",
                     "verification_identity": cache.common,
                     "reused_passes": hits, "computed_passes": computed, "passes": audit,
                     "loaded_model_count": int(model is not None)}, _torch_runtime_metadata(torch, device)


@timed("tapnext_corrected_total")
def _run_tapnext_corrected(frames, source_queries, manifest, payload):
    """One loaded model; baseline ROI unchanged; independently seeded offline passes."""
    from cervical_imu_lab.video.backends.tapnext_corrections import (
        RESET_POLICY, correction_mode, correction_schedule,
    )

    with measure("baseline_roi"):
        roi_frames, queries, origin, roi_metadata = _prepare_roi(frames, source_queries, manifest)
    jobs = [dict(roi=roi_frames, queries=queries, origin=origin, sequence=list(range(len(frames))),
                 holder="baseline", direction="forward", stage="baseline_inference", details={"frames": len(frames)})]
    schedule = correction_schedule(payload["tapnext_corrections"], payload["frame_indices"])
    transforms = []
    for i, spec in enumerate(schedule):
        holder = next((a.get("sensor_id", f"holder index {spec['holder_index']}")
                       for a in payload["tapnext_corrections"]["anchors"]
                       if a["holder_index"] == spec["holder_index"]), str(spec["holder_index"]))
        # Basic slices retain memmap backing, including reverse-time traversal.
        seq = spec["sequence_indices"]
        first, last = seq[0], seq[-1]
        selected = frames[first : last + 1] if first <= last else frames[last : first + 1][::-1]
        with measure("correction_roi", pass_index=i, holder=holder):
            roi, _, pass_origin, pass_roi = _prepare_roi(
                selected, np.asarray(spec["roi_anchor_points_xy"], dtype=np.float32), manifest,
            )
        anchor_queries = np.asarray(spec["endpoints_xy"], dtype=np.float32) - np.asarray(pass_origin)
        jobs.append(dict(roi=roi, queries=anchor_queries, origin=pass_origin, sequence=seq,
                         holder=holder, direction=spec["direction"], stage="correction_inference",
                         details=dict(pass_index=i, holder=holder, direction=spec["direction"], frames=len(seq),
                                      first_frame=spec["frame_indices"][0], last_frame=spec["frame_indices"][-1],
                                      roi_origin=list(pass_origin), roi_shape=list(roi.shape[1:3]))))
        jobs[-1]["correction_policy"] = {
            "correction_mode": correction_mode(payload["tapnext_corrections"]),
            "state_reset_policy": RESET_POLICY,
            "anchor_frame_index": spec["anchor_frame_index"], "endpoints_xy": spec["endpoints_xy"],
        }
        if spec.get("correction_mode") == "forward_only":
            jobs[-1]["details"].update(correction_mode="forward_only",
                                      state_reset_policy=spec["state_reset_policy"],
                                      next_reference_frame=spec["next_reference_frame_index"])
        transforms.append(pass_roi)
    results, cache_audit, runtime = _run_tapnext_jobs(frames, manifest, payload, jobs)
    tracks, visible, confidence, metadata = results[0]
    tracks = _restore_source_coordinates(tracks, origin)
    descriptors, arrays = [], {}
    for i, spec in enumerate(schedule):
        raw_xy, raw_visible, raw_confidence, pass_metadata = results[i + 1]
        pass_origin, pass_roi = jobs[i + 1]["origin"], transforms[i]
        descriptor = {
            k: spec[k]
            for k in ("holder_index", "point_indices", "anchor_frame_index", "direction", "frame_indices")
        }
        for key in ("correction_mode", "state_reset_policy", "next_reference_frame_index"):
            if key in spec:
                descriptor[key] = spec[key]
        descriptor.update(
            roi_transform=pass_roi,
            model_metadata=pass_metadata,
            fresh_recurrent_state=True,
            query_source="explicit investigator-reviewed holder endpoints",
            pass_cache=cache_audit["passes"][i + 1],
        )
        descriptors.append(descriptor)
        for key, array in (
            ("raw_model_tracks_xy", _restore_source_coordinates(raw_xy, pass_origin)),
            ("model_point_visibility", raw_visible),
            ("model_point_confidence", raw_confidence),
        ):
            arrays[f"pass_{i}_{key}"] = array
    with measure("write_correction_evidence", passes=len(descriptors)):
        np.savez(payload["output_directory"] / "tapnext_correction_passes.npz", **arrays)
    metadata = dict(metadata)
    metadata.update(runtime)
    metadata.update(
        tapnext_corrections=dict(payload["tapnext_corrections"], loaded_model_count=cache_audit["loaded_model_count"]),
        pass_cache=cache_audit,
        tapnext_correction_passes=descriptors,
        roi_transform=roi_metadata,
        prediction_coordinate_frame="request-frame pixel coordinates; worker ROI origin restored",
    )
    return tracks, visible, confidence, metadata


def _run_cotracker3(
    frames: np.ndarray,
    queries_xy: np.ndarray,
    manifest: NeuralRuntimeManifest,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    import torch
    from cotracker.predictor import CoTrackerOnlinePredictor

    if manifest.model_variant.lower() != "cotracker3_online":
        raise ValueError("the bounded Stage-18 adapter requires CoTracker3 scaled_online")
    device = _torch_device(manifest)
    window_length = int(manifest.model_options.get("window_length", 16))
    if window_length < 4 or window_length % 2:
        raise ValueError("CoTracker3 online window length must be an even integer >= 4")
    predictor = CoTrackerOnlinePredictor(
        checkpoint=str(manifest.checkpoint_path),
        v2=False,
        window_len=window_length,
    ).to(device)
    query_txy = np.zeros((1, len(queries_xy), 3), dtype=np.float32)
    query_txy[0, :, 1:] = queries_xy
    queries = torch.from_numpy(query_txy).to(device)
    frame_count = int(frames.shape[0])

    def make_chunk(start: int, stop: int):
        # Only the bounded overlapping online window is materialized on the
        # accelerator; the complete CPU sequence remains a read-only memmap/ROI.
        cpu = np.ascontiguousarray(frames[start:stop])
        return torch.from_numpy(cpu).permute(0, 3, 1, 2)[None].float().to(device)

    initialization = make_chunk(0, 1)
    with torch.inference_mode():
        predictor(
            initialization,
            is_first_step=True,
            queries=queries,
            grid_size=0,
            add_support_grid=False,
        )
        del initialization
        tracks = visible = None
        processed_windows: list[list[int]] = []
        for start, stop in _cotracker_online_windows(frame_count, window_length):
            chunk = make_chunk(start, stop)
            tracks, visible = predictor(
                chunk,
                is_first_step=False,
                grid_size=0,
                add_support_grid=False,
            )
            processed_windows.append([int(start), int(stop)])
            del chunk
            if int(tracks.shape[1]) != stop:
                raise RuntimeError(
                    "CoTracker3 online cumulative output lost frame identity: "
                    f"window [{start}, {stop}) returned {int(tracks.shape[1])} frames"
                )
    if tracks is None or visible is None or int(tracks.shape[1]) != frame_count:
        actual = 0 if tracks is None else int(tracks.shape[1])
        raise RuntimeError(f"CoTracker3 online returned {actual} frames for a {frame_count}-frame request")
    tracks_array = tracks[0, :, :16].float().cpu().numpy()
    visible_array = visible[0, :, :16].bool().cpu().numpy()
    confidence = visible_array.astype(np.float64)
    metadata = {
        "algorithm": manifest.model_variant,
        "input_resolution": list(predictor.interp_shape),
        "confidence_semantics": (
            "binary upstream CoTrackerPredictor visibility threshold; 1/0 is not a calibrated probability"
        ),
        "visibility_threshold": 0.6,
        "upstream_coordinate_format": "query t,x,y; output x,y",
        "execution_mode": "official CoTrackerOnlinePredictor; bounded overlapping windows",
        "window_length": window_length,
        "window_step": int(predictor.step),
        "processed_source_roi_windows_start_stop_exclusive": processed_windows,
        "all_16_endpoint_queries_initialized_jointly": True,
        "exact_output_frame_count": frame_count,
        "license_scope": "CC-BY-NC-4.0 non-commercial research",
    }
    metadata.update(_torch_runtime_metadata(torch, device))
    return tracks_array, visible_array, confidence, metadata


@timed("write_worker_result")
def _write_success(
    payload: dict[str, Any],
    tracks: np.ndarray,
    visible: np.ndarray,
    confidence: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    output = payload["output_directory"]
    tracks = np.asarray(tracks, dtype=np.float64)
    visible = np.asarray(visible, dtype=np.bool_)
    confidence = np.asarray(confidence, dtype=np.float64)
    expected = (int(payload["frame_shape"][0]), 16)
    if tracks.shape != (*expected, 2):
        raise ValueError(f"worker track output has shape {tracks.shape}, expected {(*expected, 2)}")
    if visible.shape != expected or confidence.shape != expected:
        raise ValueError("worker visibility/confidence shapes do not match point tracks")
    if not np.isfinite(confidence).all() or np.any((confidence < 0.0) | (confidence > 1.0)):
        raise ValueError("worker confidence must be finite and lie in [0, 1]")
    if not np.isfinite(tracks[visible]).all():
        raise ValueError("worker-visible tracks must be finite")
    np.save(output / "tracks_xy.npy", tracks, allow_pickle=False)
    np.save(output / "visible.npy", visible, allow_pickle=False)
    np.save(output / "confidence.npy", confidence, allow_pickle=False)
    response = {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": payload["request_id"],
        "status": "ok",
        "metadata": {
            **metadata,
            "runtime_identity": payload["_runtime_identity"],
            "runtime_manifest_sha256": payload["_runtime_manifest_sha256"],
            "checkpoint_sha256_verified": True,
        },
    }
    (output / "response.json").write_text(json.dumps(response, indent=2), encoding="utf-8")


def run_request(path: Path) -> None:
    payload, manifest, frames = _load_request(path)
    try:
        event("worker_identity", request_id=payload.get("request_id"),
              runtime=payload.get("_runtime_identity"), frame_shape=list(frames.shape))
        _run_loaded_request(payload, manifest, frames)
    finally:
        # Release the Windows file mapping on failure as well as success. ROI
        # slices share this mapping; all inference has unwound before closing it.
        frames._mmap.close()


def _run_loaded_request(payload, manifest, frames):
    source_queries = payload["query_points_xy"]
    if payload.get("tapnext_corrections") is not None:
        _write_success(payload, *_run_tapnext_corrected(frames, source_queries, manifest, payload))
        return
    roi_frames, roi_queries, origin_xy, roi_metadata = _prepare_roi(
        frames,
        source_queries,
        manifest,
    )
    if manifest.backend_id in {"tapir", "bootstapir", "bootstapir_online"}:
        result = _run_tapir(roi_frames, roi_queries, manifest)
    elif manifest.backend_id == "tapir_online":
        from cervical_imu_lab.video.backends.tapir_online import run_jax_tapir_online

        result = run_jax_tapir_online(roi_frames, roi_queries, manifest)
    elif manifest.backend_id in {"tapnext_base", "bootstapnext"}:
        result = _run_tapnext_original(roi_frames, roi_queries, manifest)
    elif manifest.backend_id == "tapnext":
        results, cache_audit, runtime = _run_tapnext_jobs(frames, manifest, payload, [dict(
            roi=roi_frames, queries=roi_queries, origin=origin_xy, sequence=list(range(len(frames))),
            holder="baseline", direction="forward", stage="baseline_inference", details={"frames": len(frames)})])
        tracks, visible, confidence, meta = results[0]
        result = tracks, visible, confidence, {**meta, **runtime, "pass_cache": cache_audit}
    elif manifest.backend_id == "cotracker3":
        result = _run_cotracker3(roi_frames, roi_queries, manifest)
    else:
        raise ValueError(f"unsupported isolated neural backend {manifest.backend_id!r}")
    tracks, visible, confidence, metadata = result
    metadata = dict(metadata)
    metadata["roi_transform"] = roi_metadata
    metadata["prediction_coordinate_frame"] = "upright source-video pixel coordinates"
    restored_tracks = _restore_source_coordinates(tracks, origin_xy)
    _write_success(payload, restored_tracks, visible, confidence, metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.request is None:
        parser.error("--request is required")
    try:
        directory = os.environ.get(ENV_DIRECTORY)
        log = ProcessingLog(directory, "worker") if directory else None
        token = CURRENT.set(log)
        try:
            with measure("worker_total"):
                run_request(arguments.request.resolve())
        finally:
            CURRENT.reset(token)
    except Exception as exc:  # worker boundary must serialize unexpected upstream failures
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
