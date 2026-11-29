"""Frozen first-mapping-frame inputs for the read-only model alignment UI."""

from collections.abc import Mapping

import numpy as np

from cervical_imu_lab.video.models import HolderEdge
from cervical_imu_lab.video.rigid_holder import edge_to_pose


def first_mapping_reference(tracking, video_sha256, timestamps):
    if tracking is None:
        raise ValueError("Select a saved tracking revision.")
    revision = tracking.metadata.get("tracking_revision") or {}
    inputs = revision.get("inputs") or {}
    profile = inputs.get("profile") or {}
    for name in ("edge_height_mm", "facing_sign"):
        if profile.get(name) is None or not np.isclose(
            float(profile[name]), getattr(tracking.profile, name), rtol=0, atol=1e-9
        ):
            raise ValueError(f"Saved mapping {name} differs from the tracking revision's geometry.")
    applied = inputs.get(
        "sensor_center_offset_applied",
        tracking.metadata.get("offline_workbench_run", {}).get("sensor_center_offset_applied"),
    )
    if not isinstance(applied, bool):
        raise ValueError("Selected revision has no saved sensor-centre offset policy.")
    for name in ("center_offset_parallel_mm", "center_offset_normal_mm"):
        expected = profile.get(name) if applied else 0.0
        if expected is None or not np.isclose(
            float(expected), getattr(tracking.profile, name), rtol=0, atol=1e-9
        ):
            raise ValueError(f"Saved mapping {name} differs from the tracking revision's offset policy.")
    claimed_video = tracking.metadata.get("source_video_sha256")
    if claimed_video and claimed_video != video_sha256:
        raise ValueError("Tracking revision belongs to another video.")
    reference = profile.get("common_reference_edge")
    if not isinstance(reference, Mapping):
        raise ValueError("Selected revision has no saved common reference edge.")
    frame = inputs.get("reference_frame")
    if not isinstance(frame, int) or not 0 <= frame < len(timestamps):
        raise ValueError("Selected revision's first mapping frame is unavailable in this video.")
    if not revision.get("id"):
        raise ValueError("Selected tracking revision has no exact revision identity.")
    timestamp = float(timestamps[frame])
    if (
        reference.get("frame_index") != frame
        or reference.get("video_sha256") != video_sha256
        or reference.get("timestamp_s") is None
        or not np.isclose(float(reference["timestamp_s"]), timestamp, rtol=0, atol=1e-9)
    ):
        raise ValueError("Common reference edge does not match the first mapping video frame.")
    points = np.asarray(reference.get("endpoints_xy"), float)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError("Saved common reference endpoints are unavailable.")
    length = float(np.linalg.norm(points[1] - points[0]))
    if (
        length <= 1e-9
        or tracking.profile.reference_edge_length_px is None
        or not np.isclose(length, tracking.profile.reference_edge_length_px, rtol=0, atol=1e-9)
    ):
        raise ValueError("Saved common reference length differs from the tracking revision's scale.")
    if not profile.get("dimensions_verified"):
        raise ValueError("Selected revision's metric holder dimensions have not been verified.")
    edges = inputs.get("initial_edges")
    if isinstance(edges, (list, tuple)):
        names = [row["sensor_id"] for row in edges if isinstance(row, Mapping)]
        if len(names) != len(set(names)):
            raise ValueError("Saved initial mapping contains duplicate holder identities.")
        edges = {row["sensor_id"]: row for row in edges if isinstance(row, Mapping)}
    if not isinstance(edges, Mapping) or not edges:
        raise ValueError("Selected revision has no saved initial mapped holder edges.")
    mapped = {}
    for sensor, value in edges.items():
        if sensor not in tracking.sensor_ids:
            raise ValueError(f"Mapped holder {sensor} is not present in the selected tracking revision.")
        if isinstance(value, Mapping):
            if not value.get("visible", True):
                continue
            value = [value.get("lower_xy"), value.get("upper_xy")]
        pair = np.asarray(value, float)
        if pair.shape != (2, 2) or not np.isfinite(pair).all() or np.linalg.norm(pair[1] - pair[0]) <= 1e-9:
            continue  # Missing/degenerate mapping never acquires a made-up model pose.
        pose = edge_to_pose(HolderEdge(sensor, pair[0], pair[1], frame_index=frame), tracking.profile)
        mapped[sensor] = (pair, np.asarray(pose.center_xy))
    if not mapped:
        raise ValueError("No usable mapped holder edges at the first mapping frame.")
    identity = {
        "frame_index": frame,
        "timestamp_s": timestamp,
        "video_sha256": video_sha256,
        "tracking_revision_id": str(revision["id"]),
        "mm_per_px": float(tracking.profile.edge_height_mm / length),
    }
    return identity, mapped
