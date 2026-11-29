"""Pure NumPy experimental window linkage; predictions never become annotations.

Overlap disagreements describe repeatability, not tracking accuracy. Display
stitching uses the earliest window verbatim, without blending or gap filling.
"""

from __future__ import annotations

from typing import Any

import numpy as np

WINDOW_POLICY_ID = "overlap_predicted_handoff_no_recovery_v1"


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def plan_windows(frame_count: int, window_size: int = 6, overlap: int = 2) -> list[tuple[int, int]]:
    """Half-open windows of 3–16 frames; shift a short tail back to full size."""
    count = _integer(frame_count, "frame_count", 3)
    size = _integer(window_size, "window_size", 3)
    shared = _integer(overlap, "overlap", 1)
    if size > 16 or shared >= size:
        raise ValueError("window_size must be <=16 and overlap < window_size")
    if count <= size:
        return [(0, count)]
    result = [(0, size)]
    while result[-1][1] < count:
        start = min(result[-1][1] - shared, count - size)
        result.append((start, start + size))
    return result


def _timeline(indices: Any, timestamps: Any) -> tuple[np.ndarray, np.ndarray]:
    frames = np.asarray(indices)
    times = np.asarray(timestamps)
    if (frames.ndim != 1 or len(frames) == 0 or frames.dtype != np.int64
            or times.shape != frames.shape or times.dtype != np.float64
            or np.any(frames < 0) or not np.isfinite(times).all()
            or np.any(times < 0) or np.any(np.diff(frames) <= 0) or np.any(np.diff(times) <= 0)):
        raise ValueError("timeline must be increasing nonnegative int64 indices and finite float64 PTS")
    return frames, times


def _validated(arrays: dict, *, scores: bool = False) -> dict[str, np.ndarray]:
    required = {"tracks_xy", "valid", "endpoint_indices", "frame_indices", "timestamps_s"}
    if scores:
        required |= {"visibility_scores", "confidence"}
    if not required.issubset(arrays):
        raise ValueError(f"missing window arrays: {sorted(required - arrays.keys())}")
    data = {key: np.asarray(arrays[key]) for key in required}
    frames, _ = _timeline(data["frame_indices"], data["timestamps_s"])
    ids, xy, valid = data["endpoint_indices"], data["tracks_xy"], data["valid"]
    if ids.dtype != np.int64 or not np.array_equal(ids, np.arange(16, dtype=np.int64)):
        raise ValueError("endpoint_indices must preserve exact int64 IDs 0..15")
    if xy.shape != (len(frames), 16, 2) or xy.dtype.kind != "f":
        raise ValueError("tracks_xy must be floating [T,16,2]")
    if valid.shape != (len(frames), 16) or valid.dtype != np.bool_:
        raise ValueError("valid must be bool [T,16]")
    if not np.isfinite(xy[valid]).all() or not np.isnan(xy[~valid]).all():
        raise ValueError("valid coordinates must be finite; missing coordinates must be NaN")
    if scores:
        for key in ("visibility_scores", "confidence"):
            values = data[key]
            if (values.shape != valid.shape or values.dtype.kind != "f" or np.isinf(values).any()
                    or not np.isfinite(values[valid]).all()):
                raise ValueError(f"{key} must be floating [T,16], finite on valid observations")
        if np.any(data["confidence"] < 0) or np.any(data["confidence"] > 1):
            raise ValueError("confidence must be within [0,1] where present")
    return data


def build_handoff(previous_arrays: dict, next_frame_index: int, *, width: int, height: int) -> dict:
    """Use exact boundary predictions; known overlap-tail loss suppresses reseeding.

    Eligibility requires validity throughout the remaining previous-window tail,
    but eligible coordinates still come only from the exact requested frame.
    No recovery, interpolation, or original-point fallback is permitted.
    """
    data = _validated(previous_arrays)
    frame = _integer(next_frame_index, "next_frame_index", 0)
    w, h = _integer(width, "width", 1), _integer(height, "height", 1)
    valid_xy = data["tracks_xy"][data["valid"]]
    if np.any(valid_xy < 0) or np.any(valid_xy[:, 0] > w - 1) or np.any(valid_xy[:, 1] > h - 1):
        raise ValueError("valid coordinates lie outside the supplied image bounds")
    rows = np.flatnonzero(data["frame_indices"] == frame)
    if len(rows) != 1:
        raise ValueError("next window start must occur exactly once in the previous window")
    row = int(rows[0])
    active = data["valid"][row:].all(axis=0)
    query = np.full((16, 2), np.nan, dtype=np.float64)
    query[active] = data["tracks_xy"][row, active]
    return {"query_points_xy": query, "active_endpoint_mask": active,
            "query_origin": np.where(active, "predicted_handoff", "missing"), "source_frame_index": frame}


def compare_overlap(previous_arrays: dict, new_arrays: dict) -> dict:
    """Measure common-valid seam disagreement; never interpret it as accuracy."""
    old, new = _validated(previous_arrays), _validated(new_arrays)
    common, old_rows, new_rows = np.intersect1d(
        old["frame_indices"], new["frame_indices"], return_indices=True,
    )
    if not np.array_equal(old["timestamps_s"][old_rows], new["timestamps_s"][new_rows]):
        raise ValueError("overlap timestamps differ")
    joint = old["valid"][old_rows] & new["valid"][new_rows]
    distances = np.full(joint.shape, np.nan)
    distances[joint] = np.linalg.norm(
        old["tracks_xy"][old_rows][joint] - new["tracks_xy"][new_rows][joint], axis=-1,
    )
    return {
        "common_frame_indices": common.tolist(),
        "per_endpoint_max_disagreement_px": [
            float(distances[:, endpoint][joint[:, endpoint]].max()) if joint[:, endpoint].any() else None
            for endpoint in range(16)
        ],
        "common_valid_count": int(joint.sum()),
        "max_disagreement_px": float(distances[joint].max()) if joint.any() else None,
    }


def stitch_windows(windows: list[dict], expected_frame_indices: np.ndarray,
                   expected_timestamps_s: np.ndarray) -> dict:
    """First-window-wins merge, requiring exact expected index/PTS coverage."""
    expected, times = _timeline(expected_frame_indices, expected_timestamps_s)
    if not windows:
        raise ValueError("at least one window is required")
    keys = ("tracks_xy", "valid", "visibility_scores", "confidence", "frame_indices", "timestamps_s")
    chunks: dict[str, list[np.ndarray]] = {key: [] for key in keys}
    source = []
    covered, last_start = 0, -1
    for number, window in enumerate(windows):
        data = _validated(window, scores=True)
        frames = data["frame_indices"]
        start = int(np.searchsorted(expected, frames[0]))
        end = start + len(frames)
        if (end > len(expected) or not np.array_equal(frames, expected[start:end])
                or not np.array_equal(data["timestamps_s"], times[start:end])):
            raise ValueError("window does not match exact expected contiguous index/PTS segment")
        if start <= last_start or start > covered or end <= covered:
            raise ValueError("windows must advance without gaps or redundant windows")
        take = covered - start
        for key in keys:
            chunks[key].append(data[key][take:].copy())
        source.append(np.full(end - covered, number, dtype=np.int64))
        covered, last_start = end, start
    if covered != len(expected):
        raise ValueError("windows do not cover the full expected timeline")
    result = {key: np.concatenate(parts, axis=0) for key, parts in chunks.items()}
    result["endpoint_indices"] = np.arange(16, dtype=np.int64)
    result["source_window_index"] = np.concatenate(source)
    return result
