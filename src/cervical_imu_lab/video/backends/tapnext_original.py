"""Genuine original/Boots TAPNext NPZ loading and native-256 causal inference.

The official Torch checkpoint converter is used unchanged, but only after
complete parameter coverage and exact archive-key/shape checks.  TAPNext++
weights, spatial position-embedding interpolation and correction passes are
not substitutes for these two separately trained original-family models.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

ORIGINAL_VARIANTS = {
    "tapnext_base": ("tapnext", "tapnext_ckpt.npz"),
    "bootstapnext": ("bootstapnext", "bootstapnext_ckpt.npz"),
}
OFFICIAL_CHECKPOINT_SHA256 = {
    "tapnext_base": "7446dcec47ee561868a5cfbf3b306eb768a86d2e93680ad72eaa4cd04df73d5f",
    "bootstapnext": "19de6b1495555c2afb4b56e823a3f3c2fd7236eea05c53d98feab3cccd1b4a28",
}


def validate_original_runtime(manifest) -> None:
    expected = ORIGINAL_VARIANTS.get(manifest.backend_id)
    if expected is None or manifest.model_variant.lower() != expected[0]:
        raise ValueError("original TAPNext backend and checkpoint variant must match exactly")
    resolution = manifest.model_options.get("resolution", 256)
    if type(resolution) is not int or resolution != 256:
        raise ValueError("original TAPNext and BootsTAPNext support only their native 256 × 256 input")
    if any(bool(manifest.model_options.get(option, False)) for option in ("half_precision", "autocast")):
        raise ValueError("qualified original TAPNext runs use float32 without half_precision or autocast")
    support_points = manifest.model_options.get("tapnext_support_points_xy")
    if (manifest.model_options.get("tapnext_support_grid_size", 0) != 0
            or (support_points is not None and np.asarray(support_points).size)):
        raise ValueError(
            "qualified original TAPNext runs use only the sixteen mapped endpoints; no support points"
        )
    if float(manifest.model_options.get("visibility_threshold", 0.5)) != 0.5:
        raise ValueError("original TAPNext uses the fixed upstream visible-logit > 0 decision")
    if manifest.checkpoint_path.name != expected[1]:
        raise ValueError(f"{manifest.model_variant} requires its official {expected[1]} checkpoint")
    if manifest.checkpoint_sha256 != OFFICIAL_CHECKPOINT_SHA256[manifest.backend_id]:
        raise ValueError(
            f"{manifest.model_variant} requires its separately qualified official checkpoint SHA-256; "
            "custom or renamed weights require separate qualification"
        )


def original_checkpoint_schema(model) -> dict[str, tuple[int, ...]]:
    """Derive official NPZ layout while accounting for every trainable parameter."""
    parameters = dict(model.named_parameters())
    covered: set[str] = set()
    schema: dict[str, tuple[int, ...]] = {}

    def add(target, source, shape=None):
        if target not in parameters:
            raise ValueError(f"TAPNext checkpoint schema references absent parameter {target}")
        if source in schema:
            raise ValueError(f"duplicate TAPNext checkpoint source {source}")
        schema[source] = tuple(parameters[target].shape if shape is None else shape)
        covered.add(target)

    kernel = tuple(parameters["lin_proj.weight"].shape)
    if kernel != (768, 3, 8, 8) or len(model.blocks) != 12:
        raise ValueError("original TAPNext loader requires the official 12-layer 768-wide architecture")
    add("lin_proj.weight", "backbone/embedding/kernel", (1, kernel[2], kernel[3], kernel[1], kernel[0]))
    add("lin_proj.bias", "backbone/embedding/bias")
    for target, source in (
        ("mask_token", "backbone/mask_token"),
        ("point_query_token", "backbone/point_query_token"),
        ("unknown_token", "backbone/unknown_token"),
        ("image_pos_emb", "backbone/pos_embedding"),
        ("encoder_norm.weight", "backbone/Transformer/encoder_norm/scale"),
        ("encoder_norm.bias", "backbone/Transformer/encoder_norm/bias"),
    ):
        add(target, source)
    if schema["backbone/pos_embedding"] != (1, 1024, 768):
        raise ValueError("original TAPNext checkpoint must have its native 32 × 32 patch-position grid")

    for index, block in enumerate(model.blocks):
        prefix = f"backbone/Transformer/encoderblock_{index}"
        for name, parameter in block.ssm_block.named_parameters():
            shape = tuple(parameter.shape)
            if "weight" in name:
                shape = shape[::-1]
            add(
                f"blocks.{index}.ssm_block.{name}",
                f"{prefix}/ssm_block/{name.replace('.', '/').replace('weight', 'kernel')}",
                shape,
            )
        source_prefix = f"{prefix}/vit_block"
        target_prefix = f"blocks.{index}.vit_block"
        for target, source in (
            ("ln_1.weight", "LayerNorm_0/scale"), ("ln_1.bias", "LayerNorm_0/bias"),
            ("ln_2.weight", "LayerNorm_1/scale"), ("ln_2.bias", "LayerNorm_1/bias"),
            ("mlp.0.weight", "MlpBlock_0/Dense_0/kernel"), ("mlp.0.bias", "MlpBlock_0/Dense_0/bias"),
            ("mlp.3.weight", "MlpBlock_0/Dense_1/kernel"), ("mlp.3.bias", "MlpBlock_0/Dense_1/bias"),
        ):
            shape = tuple(parameters[f"{target_prefix}.{target}"].shape)
            if "/kernel" in source:
                shape = shape[::-1]
            add(f"{target_prefix}.{target}", f"{source_prefix}/{source}", shape)
        for projection in ("query", "key", "value"):
            add(
                f"{target_prefix}.self_attention.in_proj_weight",
                f"{source_prefix}/MultiHeadDotProductAttention_0/{projection}/kernel",
                (768, 12, 64),
            )
            add(
                f"{target_prefix}.self_attention.in_proj_bias",
                f"{source_prefix}/MultiHeadDotProductAttention_0/{projection}/bias", (12, 64),
            )
        add(
            f"{target_prefix}.self_attention.out_proj.weight",
            f"{source_prefix}/MultiHeadDotProductAttention_0/out/kernel", (12, 64, 768),
        )
        add(
            f"{target_prefix}.self_attention.out_proj.bias",
            f"{source_prefix}/MultiHeadDotProductAttention_0/out/bias",
        )
    for head in ("visible_head", "coordinate_head"):
        for index in (0, 1, 3, 4, 6):
            is_linear = index in (0, 3, 6)
            target = f"{head}.{index}.weight"
            shape = tuple(parameters[target].shape)
            if is_linear:
                shape = shape[::-1]
            add(target, f"{head}/layers_{index}/{'kernel' if is_linear else 'scale'}", shape)
            add(f"{head}.{index}.bias", f"{head}/layers_{index}/bias")
    if covered != set(parameters):
        raise ValueError(
            f"TAPNext checkpoint mapping leaves uncovered parameters: {sorted(set(parameters) - covered)}"
        )
    # This registered buffer is deterministically computed from the native 256
    # lattice; it is not learned and therefore absent from the released NPZ.
    buffers = set(dict(model.named_buffers()))
    if buffers != {"query_pos_embed"}:
        raise ValueError(f"TAPNext has unsupported unmapped state buffers: {sorted(buffers)}")
    return schema


def validate_original_checkpoint_arrays(
    arrays: Mapping[str, Any], schema: Mapping[str, tuple[int, ...]],
) -> dict[str, Any]:
    """Fail before the copy-based upstream loader can leave random parameters."""
    actual, expected = set(arrays), set(schema)
    if actual != expected:
        raise ValueError(
            f"TAPNext checkpoint keys mismatch; missing={sorted(expected - actual)}, "
            f"unexpected={sorted(actual - expected)}"
        )
    elements = 0
    for key, shape in schema.items():
        array = np.asarray(arrays[key])
        if array.shape != shape:
            raise ValueError(f"TAPNext checkpoint shape mismatch for {key}: {array.shape} != {shape}")
        if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all():
            raise ValueError(f"TAPNext checkpoint parameter {key} must contain finite floating-point weights")
        elements += array.size
    return {
        "checkpoint_key_shape_coverage": "complete; no missing or unexpected NPZ arrays",
        "checkpoint_array_count": len(expected),
        "checkpoint_parameter_elements": elements,
        "nonlearned_buffer_policy": (
            "native query_pos_embed deterministically computed; no checkpoint fallback"
        ),
    }


def original_causal_sequence(
    frame_count: int, prepare_frame: Callable, queries: Any, predict: Callable,
) -> tuple[np.ndarray, np.ndarray]:
    """Only the first frame receives queries; later frames receive preceding state."""
    if frame_count < 1:
        raise ValueError("original TAPNext requires at least one frame")
    state = None
    positions, logits = [], []
    for index in range(frame_count):
        frame = prepare_frame(index)
        xy, visible_logits, state = predict(frame, queries if index == 0 else None, state)
        positions.append(np.asarray(xy, dtype=np.float64).copy())
        logits.append(np.asarray(visible_logits, dtype=np.float64).copy())
    return np.stack(positions), np.stack(logits)


def original_query_points_tyx(queries_xy, frame_shape_hw):
    height, width = frame_shape_hw
    queries = np.asarray(queries_xy, dtype=np.float32)
    query_tyx = np.zeros((1, len(queries), 3), dtype=np.float32)
    query_tyx[0, :, 1] = queries[:, 1] * 256 / height
    query_tyx[0, :, 2] = queries[:, 0] * 256 / width
    return query_tyx


def original_tracks_to_source_xy(tracks_yx, frame_shape_hw):
    height, width = frame_shape_hw
    tracks = np.asarray(tracks_yx, dtype=np.float64)[..., ::-1].copy()
    tracks[..., 0] *= width / 256
    tracks[..., 1] *= height / 256
    return tracks


def run_original_tapnext(frames, queries_xy, manifest, device):
    """Official NPZ-to-Torch weight transfer, then one-frame recurrent inference."""
    validate_original_runtime(manifest)
    import torch
    import torch.nn.functional as functional
    from tapnet.tapnext.tapnext_torch import TAPNext
    from tapnet.tapnext.tapnext_torch_utils import restore_model_from_jax_checkpoint

    model = TAPNext(image_size=(256, 256))
    schema = original_checkpoint_schema(model)
    with np.load(manifest.checkpoint_path, allow_pickle=False) as checkpoint:
        audit = validate_original_checkpoint_arrays(checkpoint, schema)
    model = restore_model_from_jax_checkpoint(model, manifest.checkpoint_path).to(device).eval()
    query_tyx = original_query_points_tyx(queries_xy, frames.shape[1:3])
    queries = torch.from_numpy(query_tyx).to(device)

    def prepare(index):
        rgb = torch.from_numpy(np.ascontiguousarray(frames[index])).to(device).float()
        rgb = functional.interpolate(
            rgb.permute(2, 0, 1)[None], size=(256, 256), mode="bilinear", align_corners=False,
        )
        return (rgb.permute(0, 2, 3, 1) / 127.5 - 1.0)[None]

    def predict(frame, initial_queries, previous_state):
        tracks_yx, coordinate_logits, visible_logits, state = model(
            video=frame, query_points=initial_queries, state=previous_state,
        )
        expected_step = 1 if previous_state is None else int(previous_state.step) + 1
        if state is None or int(state.step) != expected_step:
            raise RuntimeError("original TAPNext did not advance its causal state by exactly one frame")
        expected = (1, 1, len(queries_xy))
        if (tuple(tracks_yx.shape) != (*expected, 2)
                or tuple(coordinate_logits.shape) != (*expected, 512)
                or tuple(visible_logits.shape) != (*expected, 1)):
            raise RuntimeError("original TAPNext returned incompatible native-resolution point identities")
        yx = tracks_yx[0, 0].float().cpu().numpy()
        logits = visible_logits[0, 0, :, 0].float().cpu().numpy()
        return yx, logits, state

    with torch.inference_mode():
        tracks_yx, logits = original_causal_sequence(len(frames), prepare, queries, predict)
    tracks = original_tracks_to_source_xy(tracks_yx, frames.shape[1:3])
    confidence = np.exp(-np.logaddexp(0.0, -logits))
    visible = logits > 0.0
    metadata = {
        **audit,
        "algorithm": manifest.model_variant,
        "input_resolution": [256, 256],
        "native_checkpoint_resolution": [256, 256],
        "position_embedding_interpolated": False,
        "checkpoint_loader": "official restore_model_from_jax_checkpoint after complete key/shape audit",
        "temporal_mode": "online_causal",
        "future_frames_used": False,
        "execution_mode": "official original TAPNext Torch; one frame and preceding recurrent state",
        "query_feature_source": "first tracked frame only",
        "query_order": "all sixteen holder endpoints jointly; input order retained",
        "upstream_coordinate_format": "query t,y,x; model output y,x explicitly reversed to x,y",
        "input_color_contract": "RGB float32 in [-1,1]; no BGR conversion",
        "inference_precision": "float32",
        "autocast_enabled": False,
        "half_precision": False,
        "support_points": {"enabled": False, "support_point_count": 0, "endpoint_order_preserved": True},
        "visibility_threshold": "upstream visible logit > 0; no certainty gate",
        "confidence_semantics": "sigmoid(upstream visibility logit); model score, not calibrated probability",
        "certainty_gate_enabled": False,
        "reviewed_correction_passes": False,
    }
    return tracks, visible, confidence, metadata
