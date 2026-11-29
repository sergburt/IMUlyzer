"""Single-frame TAPIR scheduling and the official JAX causal TAPIR runner.

The CPU frame spool is storage, not temporal model input: query features use
only frame zero, and each prediction sees exactly one frame plus past state.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def causal_sequence(
    frame_count: int,
    prepare_frame: Callable[[int], Any],
    initialize: Callable[[Any], tuple[Any, Any]],
    predict: Callable[[Any, Any, Any], tuple[np.ndarray, np.ndarray, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Copy CPU predictions immediately; never revise outputs using future frames."""

    if frame_count < 1:
        raise ValueError("causal TAPIR needs at least one frame")
    first_frame = prepare_frame(0)
    query_features, causal_state = initialize(first_frame)
    tracks, scores = [], []
    for index in range(frame_count):
        frame = first_frame if index == 0 else prepare_frame(index)
        xy, confidence, causal_state = predict(frame, query_features, causal_state)
        tracks.append(np.asarray(xy, dtype=np.float64).copy())
        scores.append(np.asarray(confidence, dtype=np.float64).copy())
    return np.stack(tracks), np.stack(scores)


def checkpoint_pyramid_level(params: dict[str, Any]) -> int:
    """Resolve the released checkpoint's mixer width, not a notebook's stale default."""

    # TAPIR concatenates 4 coordinates/logits, 128+256 appearance features and
    # (pyramid_level + 2) correlation patches of 7x7.  Haiku Linear stores [in,out].
    widths = [
        np.shape(value["w"])[0]
        for name, value in params.items()
        if name.endswith("pips_mlp_mixer/linear") and "w" in value
    ]
    if len(widths) != 1 or (widths[0] - 388) % 49:
        raise ValueError("causal TAPIR checkpoint has an unrecognized PIPs mixer input")
    level = (widths[0] - 388) // 49 - 2
    if level not in {0, 1}:
        raise ValueError(f"unsupported causal TAPIR checkpoint pyramid level {level}")
    return level


def run_jax_tapir_online(frames, queries_xy, manifest):
    """Official causal_tapir_checkpoint.npy, ParameterizedTAPIR and recurrent state."""

    import jax
    import jax.numpy as jnp
    from tapnet.models import tapir_model

    resolution = int(manifest.model_options.get("resolution", 256))
    if resolution not in {256, 512}:
        raise ValueError("TAPIR Online supports only validated 256 or 512 square input")
    if manifest.backend_id != "tapir_online" or manifest.model_variant.lower() != "tapir_online":
        raise ValueError("the JAX causal runner requires a distinct tapir_online manifest")
    if manifest.checkpoint_path.name != "causal_tapir_checkpoint.npy":
        raise ValueError("TAPIR Online requires the official causal_tapir_checkpoint.npy asset")
    threshold = float(manifest.model_options.get("visibility_threshold", 0.5))
    if not 0.0 < threshold < 1.0:
        raise ValueError("TAPIR visibility threshold must lie in (0, 1)")
    platform = "gpu" if manifest.device == "cuda" else "cpu"
    try:
        device = jax.devices(platform)[0]
    except RuntimeError as exc:
        raise RuntimeError(f"TAPIR Online requested unavailable JAX device {platform}") from exc
    # Released Haiku checkpoints are pickled numpy dictionaries. The isolated
    # client verifies the manifest SHA-256 before launching this worker.
    checkpoint = np.load(manifest.checkpoint_path, allow_pickle=True).item()
    params, state = checkpoint["params"], checkpoint["state"]
    pyramid_level = checkpoint_pyramid_level(params)
    kwargs = dict(
        use_causal_conv=True,
        bilinear_interp_with_depthwise_conv=False,
        pyramid_level=pyramid_level,
        extra_convs=False,
        softmax_temperature=20.0,
    )
    model = tapir_model.ParameterizedTAPIR(params, state, tapir_kwargs=kwargs)
    height, width = frames.shape[1:3]
    query_tyx = np.zeros((1, len(queries_xy), 3), dtype=np.float32)
    query_tyx[0, :, 1] = queries_xy[:, 1] * resolution / height
    query_tyx[0, :, 2] = queries_xy[:, 0] * resolution / width

    @jax.jit
    def initialize_features(frame):
        grids = model.get_feature_grids(frame, is_training=False)
        return model.get_query_features(
            frame, is_training=False, query_points=jnp.asarray(query_tyx), feature_grids=grids
        )

    @jax.jit
    def infer(frame, features, context):
        grids = model.get_feature_grids(frame, is_training=False)
        out = model.estimate_trajectories(
            frame.shape[-3:-1],
            is_training=False,
            feature_grids=grids,
            query_features=features,
            query_points_in_video=None,
            query_chunk_size=64,
            causal_context=context,
            get_causal_context=True,
        )
        # Match upstream offline aggregation: final refinement at each scale,
        # averaged across scales for 512; at 256 this is the single final scale.
        xy = jnp.mean(jnp.stack(out["tracks"][4::4]), axis=0)
        occ = jnp.mean(jnp.stack(out["occlusion"][4::4]), axis=0)
        dist = jnp.mean(jnp.stack(out["expected_dist"][4::4]), axis=0)
        score = (1 - jax.nn.sigmoid(occ)) * (1 - jax.nn.sigmoid(dist))
        return xy[0, :, 0], score[0, :, 0], out["causal_context"]

    def prepare(index):
        array = jax.device_put(np.asarray(frames[index], dtype=np.float32), device)
        resized = jax.image.resize(array, (resolution, resolution, 3), method="linear", antialias=False)
        return (resized / 127.5 - 1.0)[None, None]

    def initialize(frame):
        features = initialize_features(frame)
        context = model.construct_initial_causal_state(len(queries_xy), len(features.resolutions) - 1)
        return features, jax.device_put(context, device)

    def predict(frame, features, context):
        xy, score, context = infer(frame, features, context)
        return np.asarray(xy), np.asarray(score), context

    with jax.default_device(device):
        tracks, confidence = causal_sequence(len(frames), prepare, initialize, predict)
    tracks[..., 0] *= width / resolution
    tracks[..., 1] *= height / resolution
    metadata = {
        "algorithm": manifest.model_variant,
        "input_resolution": [resolution, resolution],
        "execution_mode": "official JAX causal TAPIR; one frame and previous causal context",
        "temporal_mode": "online_causal",
        "future_frames_used": False,
        "query_feature_source": "first tracked frame only",
        "refinement_aggregation": "mean of final refinement per resolution",
        "pyramid_level": pyramid_level,
        "extra_convs": False,
        "visibility_threshold": threshold,
        "confidence_semantics": (
            "(1-sigmoid(occlusion_logit))*(1-sigmoid(expected-distance logit)); "
            "model score, not calibrated probability"
        ),
        "upstream_coordinate_format": "query t,y,x; output x,y",
        "device": manifest.device,
        "jax_platform": device.platform,
        "jax_device": str(device),
        "jax_version": str(jax.__version__),
    }
    return tracks, confidence > threshold, confidence, metadata
