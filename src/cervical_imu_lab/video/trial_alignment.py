"""One unit-rate trial/video clock, captured independently of geometry frames.

Native IMU timestamps may have a nonzero origin. Retained RUN trajectories use
elapsed trial seconds. Both clocks are explicit here; neither is normalized phase.
"""

from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

from cervical_imu_lab.persistence.hashing import canonicalize, hash_object
from cervical_imu_lab.video.synchronization import SynchronizationModel

SCHEMA = "cervical_imu_lab.trial_video_alignment.v1"
LIMITATIONS = (
    "Manual registration is not hardware synchronization.",
    "Coverage validates timestamp support, not independently measured timing accuracy.",
    "Time scale is fixed at one; missing observations are never stretched or filled.",
)


def timeline_identity(times):
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Alignment requires finite, strictly increasing sample timestamps")
    return {
        "first_s": float(times[0]), "last_s": float(times[-1]),
        "duration_s": float(times[-1] - times[0]), "sample_count": len(times),
        "timestamps_sha256": hash_object(times.tolist()),
        "elapsed_timestamps_sha256": hash_object(np.round(times - times[0], 9).tolist()),
    }


def capture_alignment(trial_id, native_times, source_sha256, start_s, video, *, legacy=None):
    """Capture a new record, including unavailable coverage without changing its bounds."""
    start_s = float(start_s)
    if not np.isfinite(start_s) or start_s < 0:
        raise ValueError("Segment start must be a finite, nonnegative video timestamp")
    imu = timeline_identity(native_times)
    end_s = start_s + imu["duration_s"]
    coverage = video.get("timeline")
    covered = bool(coverage and coverage["first_s"] <= start_s
                   and end_s <= coverage["last_s"] + 1e-9)
    record = {
        "schema": SCHEMA, "trial_id": trial_id, "imu_source_sha256": source_sha256,
        "imu_timeline": imu, "video_source": deepcopy(video),
        "segment_start_s": start_s, "segment_end_s": end_s, "scale": 1.0,
        "native_offset_s": start_s - imu["first_s"],
        "relative_offset_s": start_s,
        "status": "covered" if covered else "unavailable",
        "reason": "" if covered else video.get("error", "Video does not cover both trial endpoints"),
        "limitations": list(LIMITATIONS),
    }
    if legacy:
        record["legacy_segment"] = deepcopy(legacy)
    return {**record, "alignment_sha256": hash_object(record)}


def validate_alignment(record, *, trial_id=None, video_sha256=None, native_times=None,
                       source_sha256=None, require_coverage=True):
    if not isinstance(record, Mapping) or record.get("schema") != SCHEMA:
        raise ValueError("Selected RUN has no shared trial/video alignment; reprocess this trial")
    payload = {k: v for k, v in record.items() if k != "alignment_sha256"}
    if hash_object(payload) != record.get("alignment_sha256"):
        raise ValueError("Shared trial/video alignment digest mismatch")
    required = {"imu_timeline", "segment_start_s", "segment_end_s", "scale", "native_offset_s",
                "relative_offset_s", "trial_id", "video_source", "imu_source_sha256", "status", "reason"}
    if not required.issubset(record):
        raise ValueError("Shared trial/video alignment is incomplete; reprocess this trial")
    imu = record["imu_timeline"]
    if (not isinstance(imu, Mapping) or not {"first_s", "last_s", "duration_s", "sample_count",
            "timestamps_sha256", "elapsed_timestamps_sha256"}.issubset(imu)):
        raise ValueError("Shared alignment has no complete native IMU timeline")
    numeric = [record["segment_start_s"], record["segment_end_s"], imu["first_s"],
               imu["last_s"], imu["duration_s"]]
    if (not all(isinstance(value, (int, float)) and np.isfinite(value) for value in numeric)
            or record["segment_start_s"] < 0 or imu["duration_s"] <= 0
            or imu["sample_count"] < 2
            or not np.isclose(imu["last_s"] - imu["first_s"], imu["duration_s"], rtol=0, atol=1e-9)):
        raise ValueError("Shared trial/video alignment has invalid timing bounds")
    if (record["scale"] != 1.0 or not np.isclose(
            record["segment_end_s"] - record["segment_start_s"], imu["duration_s"], rtol=0, atol=1e-9)
            or record["relative_offset_s"] != record["segment_start_s"]
            or record["native_offset_s"] != record["segment_start_s"] - imu["first_s"]):
        raise ValueError("Trial/video timing is inconsistent; time scaling is not permitted")
    if trial_id is not None and record["trial_id"] != trial_id:
        raise ValueError("Shared alignment belongs to a different trial")
    if video_sha256 is not None and record["video_source"].get("sha256") != video_sha256:
        raise ValueError("Video source differs from the frozen RUN alignment")
    if source_sha256 is not None and record["imu_source_sha256"] != source_sha256:
        raise ValueError("IMU source differs from the frozen RUN alignment")
    if native_times is not None and timeline_identity(native_times) != imu:
        raise ValueError("Aligned IMU timeline differs from the frozen RUN alignment")
    if require_coverage and record["status"] != "covered":
        raise ValueError(record["reason"] or "Video coverage is unavailable")
    if require_coverage:
        coverage = record["video_source"].get("timeline", {})
        digest = record["video_source"].get("sha256", "")
        if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or not coverage or coverage["first_s"] > record["segment_start_s"]
                or coverage["last_s"] + 1e-9 < record["segment_end_s"]):
            raise ValueError("Video source/coverage does not support the mapped trial endpoints")
    return record


def synchronization(record, *, native=False):
    validate_alignment(record)
    return SynchronizationModel(
        scale=1.0, offset_s=record["native_offset_s" if native else "relative_offset_s"],
        method="shared_trial_segment_start", diagnostics={
            "alignment": canonicalize(record), "time_basis": "native" if native else "trial_relative",
            "hardware_synchronized": False, "independent_timing_validation": False,
        },
    )


def resolve_segment_paths(draft, root):
    """Resolve portable locators against their workspace for both session restore paths."""
    sources = {series: str((root / path).resolve()) if path else ""
               for series, path in draft.get("sources", {}).items()}
    trials = {}
    for trial, entries in draft.get("segments", {}).items():
        bounds = {}
        for path, value in entries.items():
            key = str((root / path).resolve()).casefold() if path else ""
            if key in bounds and bounds[key] != value:
                raise ValueError(f"Conflicting video segment settings for {trial}")
            bounds[key] = value
        trials[trial] = bounds
    return dict(draft, sources=sources, segments=trials)


def draft_segment(draft, trial_id):
    """Resolve only this trial and this video's start, never another trial's bounds."""
    # Selectors can be empty while session restoration populates inventories.
    # Missing selection means unavailable evidence, never a default trial.
    if trial_id is None or (isinstance(trial_id, str) and not trial_id.strip()):
        return None
    if not isinstance(trial_id, str):
        raise ValueError("Trial identity must be a string")
    source = draft.get("sources", {}).get(trial_id.split("_", 1)[0])
    if not source:
        return None
    key = str(Path(source).resolve()).casefold()
    bounds = draft.get("segments", {}).get(trial_id, {}).get(key, {})
    return source, float(bounds.get("start_s", 0.0)), bounds


@lru_cache(maxsize=8)
def _inspect_video(path, size, mtime):
    from cervical_imu_lab.video.io import VideoReader

    reader = VideoReader(path, cache_size=1)
    try:
        return {"path": str(reader.path), "sha256": reader.metadata.source_sha256,
                "timeline": timeline_identity(reader.timestamps())}
    finally:
        reader.close()


def inspect_video(path):
    """Decoded PTS coverage, cached by source stat; call off the GUI thread."""
    path = Path(path).resolve()
    try:
        stat = path.stat()
        return deepcopy(_inspect_video(str(path), stat.st_size, stat.st_mtime_ns))
    except (ImportError, OSError, ValueError) as exc:
        return {"path": str(path), "error": str(exc)}


def trial_tracking_view(tracking, record, relative_times):
    """Derived poses at corresponding IMU times, not a new tracking observation.

    Every holder is interpolated only within contiguous visible video support.
    Missing start/end samples stay missing. Original tracks/frame IDs are untouched.
    """
    model = synchronization(record)
    target = model.imu_to_video(relative_times)
    if (len(target) < 2 or not np.isclose(target[0], record["segment_start_s"], rtol=0, atol=1e-9)
            or not np.isclose(target[-1], record["segment_end_s"], rtol=0, atol=1e-9)):
        raise ValueError("Retained IMU endpoints differ from the frozen trial/video mapping")
    if (len(target) != record["imu_timeline"]["sample_count"] or
            timeline_identity(relative_times)["elapsed_timestamps_sha256"] !=
            record["imu_timeline"]["elapsed_timestamps_sha256"]):
        raise ValueError("Comparison requires the frozen native IMU samples, not a phase/display grid")
    view = tracked_pose_at_times(tracking, target)
    view.metadata["alignment_sha256"] = record["alignment_sha256"]
    return view


def tracked_pose_at_times(tracking, target):
    """One gap-preserving rigid-edge sampler for trial initialization and comparison."""
    from types import SimpleNamespace

    from cervical_imu_lab.video.synchronization import interpolate_visible

    target = np.asarray(target, dtype=float)
    times = np.asarray(tracking.timestamps_s, dtype=float)
    # A missed video frame breaks support; normal variable-rate cadence is retained.
    max_gap = 1.5 * float(np.median(np.diff(times))) if len(times) > 1 else None
    edges = np.stack([
        interpolate_visible(times, tracking.endpoints_xy[:, col], target,
                            visible=tracking.valid[:, col], max_gap_s=max_gap)
        for col in range(len(tracking.sensor_ids))
    ], axis=1)
    vector = edges[..., 1, :] - edges[..., 0, :]
    length = np.linalg.norm(vector, axis=-1)
    valid = np.isfinite(edges).all(axis=(-1, -2)) & (length > 1e-9)
    tangent = np.divide(vector, length[..., None], out=np.full_like(vector, np.nan),
                        where=length[..., None] > 1e-9)
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
    profile = tracking.profile
    scale_length = profile.centre_scale_length(length)[..., None]
    centers = edges.mean(axis=-2) + scale_length / profile.edge_height_mm * (
        profile.center_offset_parallel_mm * tangent
        + profile.facing_sign * profile.center_offset_normal_mm * normal)
    return SimpleNamespace(
        timestamps_s=target, sensor_ids=tracking.sensor_ids, endpoints_xy=edges,
        centers_xy=centers, orientation_rad=np.arctan2(vector[..., 1], vector[..., 0]),
        valid=valid, profile=profile,
        metadata={"derived_trial_view": True, "max_interpolation_gap_s": max_gap},
    )
