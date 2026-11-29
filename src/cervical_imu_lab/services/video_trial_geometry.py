"""Freeze actual tracked trial-start poses, never substitute the tracking seed."""

from pathlib import Path

import numpy as np

from cervical_imu_lab.estimation.geometry_providers import VideoHolderGeometryProvider
from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services.processing_geometry import capture_geometry, restore_geometry
from cervical_imu_lab.video.measurement_dataset import tracking_from_dataset
from cervical_imu_lab.video.geometry_policy import POLICY as GEOMETRY_POLICY, effective_profile, revision_uses_offsets
from cervical_imu_lab.video.shared_comparison import _video_positions
from cervical_imu_lab.video.trial_alignment import (
    synchronization,
    tracked_pose_at_times,
    validate_alignment,
)

POLICY = "tracked_at_aligned_segment_start"
MIXED_POLICY = "video_preferred_workbook_for_untracked_experiments"
SEGMENT_FALLBACK_POLICY = "video_preferred_workbook_for_untracked_experiments_or_missing_segment_start_v1"
FALLBACK_POLICIES = (MIXED_POLICY, SEGMENT_FALLBACK_POLICY)


class MissingTrialStartGeometry(ValueError):
    """Valid measurement evidence lacks the observations needed at this start."""


def trial_start_geometry(dataset, alignment, *, direction="unknown"):
    """Use the same fixed scale, edge interpolation and coordinates as quick views."""
    tracking = tracking_from_dataset(dataset)
    trial = alignment.get("trial_id")
    validate_alignment(alignment, video_sha256=dataset["video_identity"]["sha256"])
    if dataset["video_identity"].get("timeline") != alignment["video_source"].get("timeline"):
        raise ValueError(f"{trial}: tracking and Processing use different original video timelines; "
                         "review alignment")
    expected = {f"S{i}" for i in range(1, 9)}
    if (set(tracking.sensor_ids) != expected or len(tracking.sensor_ids) != 8
            or dataset["sensor_holder_correspondence"] != {sensor: sensor for sensor in expected}):
        raise ValueError(f"{trial}: tracked geometry requires exact S1–S8 holder identities")
    profile = tracking.profile
    if dataset["coordinate_conventions"].get("output") != "X_anterior_Y_cranial":
        raise ValueError(f"{trial}: tracked geometry coordinate conventions are unavailable")
    mapped = dataset.get("initial_geometry") or {}
    mapped = mapped.get("metadata", mapped)
    if not mapped.get("profile", {}).get("dimensions_verified") or profile.edge_height_mm <= 0:
        raise ValueError(f"{trial}: tracked geometry requires verified metric holder dimensions and offsets")
    applied = revision_uses_offsets(dataset["tracking"].get("metadata", {}), mapped)
    reviewed_profile = effective_profile(mapped["profile"], applied)
    for key in ("edge_height_mm", "center_offset_parallel_mm", "center_offset_normal_mm", "facing_sign",
                "reference_edge_length_px"):
        if reviewed_profile.get(key) != getattr(profile, key):
            raise ValueError(f"{trial}: tracked holder profile differs from the reviewed mapping "
                             f"({key}); retrack")
    frame = mapped.get("reference_frame", mapped.get("frame_index"))
    timestamp = mapped.get("reference_timestamp_s", mapped.get("timestamp_s"))
    if (not isinstance(frame, int) or frame < 0 or timestamp is None
            or not np.isfinite(timestamp) or timestamp < 0
            or not mapped.get("investigator_reviewed", False)):
        raise ValueError(f"{trial}: exact reviewed tracking-initialization frame is unavailable; retrack")
    if frame != int(tracking.frame_indices[0]) or not np.isclose(
            timestamp, tracking.timestamps_s[0], rtol=0, atol=1e-9):
        raise ValueError(f"{trial}: tracking does not begin at its declared mapping frame; retrack")
    scale = dataset["scale"].get("mm_per_px")
    if scale is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"{trial}: valid fixed metric video scale is required")
    start = alignment["segment_start_s"]
    if timestamp > start + 1e-9:
        raise MissingTrialStartGeometry(f"{trial}: tracking initialization at {timestamp:g} s follows Segment start "
                         f"{start:g} s; map an earlier frame and track forward")
    pose = tracked_pose_at_times(tracking, [start])
    invalid = [sensor for i, sensor in enumerate(tracking.sensor_ids) if not pose.valid[0, i]]
    if invalid:
        raise MissingTrialStartGeometry(f"{trial}: no valid tracked geometry at Segment start {start:g} s for "
                         + ", ".join(invalid) + "; missing/occluded/gapped observations are not replaced")
    points = _video_positions(dataset, pose, "base_translated_gravity_aligned")[0]
    centres = {sensor: tuple(points[i]) for i, sensor in enumerate(tracking.sensor_ids)}
    times = np.asarray(tracking.timestamps_s)
    right = int(np.searchsorted(times, start, side="left"))
    support = [right] if right < len(times) and np.isclose(times[right], start, atol=1e-10, rtol=0) else [
        right - 1, right]
    model = synchronization(alignment)
    metadata = {
        "initialization_policy": POLICY, "source_video_sha256": dataset["video_identity"]["sha256"],
        "reference_frame": int(tracking.frame_indices[support[0]]), "reference_timestamp_s": start,
        "reference_trial": trial, "reference_direction": direction,
        "reference_role": "tracked_pose_at_aligned_start_no_posture_assumption",
        "tracking_initialization_frame": frame, "tracking_initialization_timestamp_s": timestamp,
        "tracking_support_frames": [int(tracking.frame_indices[i]) for i in support],
        "tracking_support_timestamps_s": [float(times[i]) for i in support],
        "geometry_time_sampling": ("exact_original_frame" if len(support) == 1 else
                                   "linear_rigid_edge_interpolation_with_contiguous_valid_support"),
        "reference_frame_role": "left_support_frame; exact geometry time is reference_timestamp_s",
        "tracking_dataset_sha256": dataset["dataset_sha256"],
        "tracking_provenance": dataset["tracking"]["metadata"],
        "alignment_sha256": alignment["alignment_sha256"],
        "annotation_sha256": hash_object(mapped),
        "holder_profile_sha256": hash_object(dataset["tracking"]["profile"]),
        "profile": {**dataset["tracking"]["profile"], "dimensions_verified": True},
        "measured_profile": mapped["profile"],
        "sensor_center_offset_applied": applied,
        "geometry_policy": GEOMETRY_POLICY,
        "scale": dataset["scale"],
        "camera_anterior_x_sign": dataset["coordinate_conventions"]["camera_anterior_x_sign"],
        "coordinate_conventions": dataset["coordinate_conventions"],
        "reference_timing": {"trial_id": trial, "scale": 1.0, "offset_s": model.offset_s,
                             "method": model.method, "diagnostics": model.diagnostics},
        "independent_ground_truth": False,
    }
    if dataset.get("draft_calculations"):
        from cervical_imu_lab.video.draft_predictions import support_summary

        metadata["draft_calculations"] = support_summary(dataset, [start])
        metadata["yellow_geometry_at_initialization"] = metadata["draft_calculations"]["yellow_at_requested_times"][0]
    return capture_geometry(VideoHolderGeometryProvider.from_centers_mm(centres, source_metadata=metadata))


def freeze_trial_geometries(context, trials, directions):
    """Resolve once before estimator branches; dataset revisions remain in RUN context."""
    snapshot = context.get("processing_geometry")
    if not snapshot or snapshot["source_kind"] != "video_holder_geometry":
        return context
    provider = restore_geometry(snapshot)
    if provider.describe().get("initialization_policy") != POLICY:
        return context  # Explicit historical/programmatic snapshots retain their original interpretation.
    datasets = context.get("processing_video_datasets", {})
    fallback = context.get("processing_workbook_geometry")
    policy = context.get("processing_geometry_policy")
    mixed = policy in FALLBACK_POLICIES
    if mixed and (not fallback or restore_geometry(fallback).source_kind != "workbook"):
        raise ValueError("Mixed geometry requires a frozen workbook geometry snapshot")
    geometries = {}
    sources = {}
    for trial in trials:
        alignment = context.get("trial_video_alignments", {}).get(trial)
        candidates = ([item for item in datasets.values()
                       if item["video_identity"]["sha256"] == alignment["video_source"]["sha256"]]
                      if alignment is not None else [])
        # Lack of alignment for an already tracked experiment is not missing video
        # evidence: it needs review, rather than silently switching geometry.
        series = context.get("processing_trial_series", {}).get(trial)
        experiment_tracked = any(
            Path(item["video_identity"].get("path", "")).stem == series
            or ((item.get("initial_geometry") or {}).get("source_video_sha256") ==
                snapshot.get("metadata", {}).get("source_video_sha256")
                and snapshot.get("metadata", {}).get("reference_trial", "").split("_")[0] == series)
            for item in datasets.values()) if series else False
        if mixed and not candidates and not experiment_tracked:
            reason = f"{series or trial}: no tracked video dataset available; using workbook coordinates"
            geometries[trial] = fallback
            sources[trial] = {"source_kind": "workbook", "fallback_reason": reason,
                              "snapshot_sha256": fallback["snapshot_sha256"]}
            continue
        if alignment is None:
            raise ValueError(f"{trial}: shared Processing video alignment is unavailable")
        if not candidates:
            raise ValueError(f"{trial}: tracked geometry is unavailable; complete Video tracking first")
        # Never substitute an older tracking revision when the current one has gaps.
        if len(candidates) != 1:
            raise ValueError(f"{trial}: select one current tracking revision for this video")
        try:
            geometries[trial] = trial_start_geometry(candidates[0], alignment, direction=directions[trial])
        except MissingTrialStartGeometry as exc:
            if policy != SEGMENT_FALLBACK_POLICY:
                raise
            geometries[trial] = fallback
            sources[trial] = {
                "source_kind": "workbook", "fallback_reason": f"{exc}; using workbook coordinates for this segment",
                "snapshot_sha256": fallback["snapshot_sha256"],
                "tracking_dataset_sha256": candidates[0]["dataset_sha256"],
                "alignment_sha256": alignment["alignment_sha256"],
            }
            continue
        sources[trial] = {"source_kind": "video_holder_geometry", "fallback_reason": None,
                          "snapshot_sha256": geometries[trial]["snapshot_sha256"]}
    return {**context, "processing_geometry_by_trial": geometries,
            **({"processing_geometry_sources": sources} if mixed else {})}


def geometry_for_trial(context, trial, fallback):
    snapshots = context.get("processing_geometry_by_trial")
    if snapshots is not None:
        if trial not in snapshots:
            raise ValueError(f"{trial}: frozen trial-start video geometry is unavailable; reprocess")
        return restore_geometry(snapshots[trial])
    return fallback
