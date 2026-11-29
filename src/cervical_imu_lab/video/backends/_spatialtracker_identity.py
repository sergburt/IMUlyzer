"""Single-window, identity-preserving policy around pinned SpatialTrackerV2.

No torch/model import at module load. Hooks are scoped to an isolated worker,
restored in finally, and bound to the exact upstream source digest. The
preflight stops at the original mask sampler, before destructive query
filtering. Only survivors reach tracking; rejected slots are never duplicated.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

SPATRACK_SOURCE_SHA256 = "f3ad316db84d0dee086398999c096cbc539d74f1c1429661c53ec71c87cdfc73"
POLICY_ID = "single_window_prefilter_and_scatter_v1"


def cpu_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value).copy()


def accepted_endpoint_indices(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.ndim != 1 or not 1 <= len(scores) <= 16:
        raise ValueError("selection scores must contain 1–16 ordered endpoints")
    return np.flatnonzero(np.isfinite(scores) & (scores > 0.5)).astype(np.int64)


def scatter_endpoint_array(values: np.ndarray, accepted: np.ndarray, total: int = 16) -> np.ndarray:
    """Restore [T,accepted,...] into original IDs, with NaN for every rejection."""
    values = np.asarray(values)
    accepted = np.asarray(accepted)
    if (values.ndim < 2 or accepted.dtype != np.int64 or accepted.ndim != 1
            or values.shape[1] != len(accepted) or not 1 <= total <= 16
            or np.any(accepted < 0) or np.any(accepted >= total)
            or len(np.unique(accepted)) != len(accepted)):
        raise ValueError("invalid endpoint scatter mapping")
    result = np.full((values.shape[0], total, *values.shape[2:]), np.nan, dtype=np.float64)
    result[:, accepted] = values
    return result


class _MaskCaptured(Exception):
    """Internal preflight stop; not a failed model-inference retry."""


def predict_with_endpoint_identity(
    predictor: Any, upstream_module: Any, video: Any, *, on_preflight: Any = None,
    **forward_kwargs: Any,
) -> tuple[Any | None, dict[str, Any]]:
    """Preflight once, then at most one actual tracking call on accepted IDs.

    Restricted to stage1 supplied geometry, first-frame queries, <=16 frames
    and one upstream window. Under these restrictions full_point=True only
    bypasses query removal/padding; the alternative depth-estimation branch
    using that flag is unreachable. The tracking call must reproduce exactly
    the preflight mask before it can generate support points.
    """
    source = Path(upstream_module.__file__).read_bytes()
    if hashlib.sha256(source).hexdigest() != SPATRACK_SOURCE_SHA256:
        raise ValueError("identity policy requires the exact pinned SpaTrack.py")
    queries = np.asarray(forward_kwargs.get("queries"))
    if (queries.ndim != 2 or queries.shape[1] != 3 or not 1 <= len(queries) <= 16
            or not np.isfinite(queries).all() or np.any(queries[:, 0] != 0)
            or len(video.shape) != 4 or not 2 <= video.shape[0] <= 16
            or video.shape[0] > predictor.S_wind or predictor.training
            or forward_kwargs.get("stage") != 1
            or forward_kwargs.get("full_point") is not False
            or forward_kwargs.get("query_no_BA") is not True
            or forward_kwargs.get("queries_3d") is not None
            or forward_kwargs.get("track2d_gt") is not None
            or any(forward_kwargs.get(key) is None for key in ("depth", "intrs", "extrs", "unc_metric"))):
        raise ValueError("identity policy only supports first-frame single-window stage1 supplied geometry")
    # Upstream sorts queries internally; explicitly undo that sort for the mask
    # evidence before selecting IDs from the original holder order.
    order = np.argsort(queries[:, 0])
    count = len(queries)
    original_sampler = upstream_module.sample_features5d
    original_support = upstream_module.get_track_points
    captured: dict[str, Any] = {}
    sample_calls = 0
    support_calls = 0

    def capture_sampler(mask: Any, coords: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal sample_calls
        sample_calls += 1
        mask_values = cpu_array(mask)
        coordinate_values = cpu_array(coords)
        if (sample_calls != 1 or mask_values.ndim != 5 or mask_values.shape[:3] != (1, video.shape[0], 1)
                or coordinate_values.shape != (1, 1, count, 3)):
            raise ValueError("unexpected upstream mask/query sampling contract")
        expected = queries[order].astype(np.float64).copy()
        expected[:, 1] *= mask_values.shape[-1] / video.shape[-1]
        expected[:, 2] *= mask_values.shape[-2] / video.shape[-2]
        if not np.allclose(coordinate_values[0, 0], expected, rtol=1e-6, atol=1e-4):
            raise ValueError("upstream query identity/coordinate ordering changed")
        sampled = cpu_array(original_sampler(mask, coords, *args, **kwargs))
        if sampled.shape != (1, 1, count, 1):
            raise ValueError("unexpected upstream sampled-mask shape")
        captured.update({
            "selection_scores": sampled[0, 0, :, 0][np.argsort(order)],
            "sampled_queries_internal_txy": coordinate_values[0, 0][np.argsort(order)],
            "combined_validity_mask": mask_values[0, :, 0],
        })
        raise _MaskCaptured

    def cloned_call(selected: np.ndarray, *, full_point: bool) -> Any:
        # Upstream can rescale query/depth tensors in place. Never let preflight
        # mutate the frame bundle or the second call's inputs.
        kwargs = {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in forward_kwargs.items()
        }
        kwargs.update(queries=queries[selected].copy(), full_point=full_point)
        copied_video = video.clone() if hasattr(video, "clone") else video.copy()
        return predictor.forward(copied_video, **kwargs)

    upstream_module.sample_features5d = capture_sampler
    try:
        try:
            cloned_call(np.arange(count), full_point=False)
        except _MaskCaptured:
            pass
        else:
            raise ValueError("preflight did not reach the required query-mask guard")
    finally:
        upstream_module.sample_features5d = original_sampler
    accepted = accepted_endpoint_indices(captured["selection_scores"])
    captured.update({
        "accepted_endpoint_indices": accepted,
        "rejected_endpoints": ~np.isin(np.arange(count), accepted),
        "preflight_completed": True, "tracking_executed": False,
        "policy_id": POLICY_ID,
    })
    if on_preflight is not None:
        on_preflight(captured)
    if not len(accepted):
        return None, captured

    def guarded_support(*args: Any, **kwargs: Any) -> Any:
        nonlocal support_calls
        support_calls += 1
        mask = cpu_array(kwargs.get("unc_metric"))
        expected = captured["combined_validity_mask"]
        if (support_calls != 1 or mask.shape != (video.shape[0], 1, *expected.shape[-2:])
                or not np.array_equal(mask[:, 0], expected, equal_nan=True)):
            raise ValueError("tracking validity mask differs from identity preflight")
        return original_support(*args, **kwargs)

    def forbidden_resampling(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("tracking unexpectedly reached destructive query filtering")

    upstream_module.get_track_points = guarded_support
    upstream_module.sample_features5d = forbidden_resampling
    try:
        returned = cloned_call(accepted, full_point=True)
        if support_calls != 1:
            raise ValueError("tracking did not verify its mask before support generation")
    finally:
        upstream_module.get_track_points = original_support
        upstream_module.sample_features5d = original_sampler
    captured["tracking_executed"] = True
    return returned, captured
