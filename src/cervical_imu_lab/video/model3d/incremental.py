"""Exact, versioned reuse of immutable sidecar calculations (never interpolation)."""

import hashlib
import json
from dataclasses import asdict
from itertools import combinations

import cv2
import numpy as np

from cervical_imu_lab.persistence.hashing import hash_object

# Bump when pose/overlap numerical semantics or dependencies change.
ENGINE = "model3d-incremental-v1"
POSE_ARRAYS = (
    "model_matrices", "projected_edge_endpoints_xy", "translation_xy_px",
    "in_plane_orientation_rad", "apparent_scale_px_per_mm", "pose_available",
    "measurement_valid", "model_only", "evidence",
)


def pose_input_keys(tracking, asset, registration, configuration, source, pts, time_base, start_pts):
    common = hash_object({
        "engine": ENGINE, "numpy": np.__version__, "asset": asset.asset_sha256,
        "registration": registration.to_dict(), "configuration": configuration.to_dict(),
        "source": source, "profile": asdict(tracking.profile),
        "time_base": time_base, "start_pts": start_pts,
    })
    keys = []
    for row, frame in enumerate(tracking.frame_indices):
        values = []
        for col, sensor in enumerate(tracking.sensor_ids):
            digest = hashlib.sha256(common.encode())
            digest.update(str(sensor).encode())
            digest.update(np.asarray([frame, pts[row]], dtype="<i8").tobytes())
            for value in (tracking.timestamps_s[row], tracking.endpoints_xy[row, col],
                          tracking.centers_xy[row, col], tracking.valid[row, col]):
                digest.update(np.asarray(value, dtype="<f8").tobytes())
            source_label = (
                "" if tracking.observation_source is None else str(tracking.observation_source[row, col])
            )
            digest.update(source_label.encode())
            values.append(digest.hexdigest())
        keys.append(values)
    return keys


def previous_pose_cells(previous):
    if previous is None:
        return {}
    try:
        keys = json.loads(previous.metadata.get("incremental_pose_keys", "null"))
        if not isinstance(keys, list) or len(keys) != len(previous.frame_indices):
            return {}
        if any(not isinstance(row, list) or len(row) != len(previous.sensor_ids) for row in keys):
            return {}
        return {key: (row, col) for row, values in enumerate(keys) for col, key in enumerate(values)
                if isinstance(key, str) and len(key) == 64}
    except (ValueError, TypeError):
        return {}


def overlap_signature(series, mesh, thresholds, sensitivity, image_size, common_scale, holder_models):
    return hash_object({
        "engine": ENGINE, "numpy": np.__version__, "opencv": cv2.__version__,
        "source": series.source_video_sha256,
        "mesh": mesh.mesh_sha256, "cad": series.cad_asset_sha256,
        "configuration": series.configuration.to_dict(), "registration": series.registration.to_dict(),
        "sensors": list(series.sensor_ids), "thresholds": asdict(thresholds),
        "sensitivity": asdict(sensitivity), "image_size": image_size, "common_scale": common_scale,
        "time_base": series.presentation_time_base_s, "start_pts": series.presentation_start_pts,
        "models": None if holder_models is None else {
            sensor: {"mesh": model.mesh.mesh_sha256, "asset": model.asset.asset_sha256,
                     "configuration": model.configuration.to_dict(),
                     "registration": model.registration.to_dict()}
            for sensor, model in holder_models.items()
        },
    })


def reusable_overlap_rows(series, previous, signature):
    """Compare every downstream pose input; frame IDs alone are never sufficient."""
    if previous is None:
        return {}
    old, report = previous.poses, previous.overlap
    if (report.metadata.get("incremental_signature") != signature
            or report.pose_series_sha256 != old.pose_series_sha256
            or old.sensor_ids != series.sensor_ids
            or report.sensor_pairs != tuple(combinations(series.sensor_ids, 2))
            or report.projected_overlap_depth_mm is None
            or not np.array_equal(report.frame_indices, old.frame_indices)
            or not np.array_equal(report.timestamps_s, old.timestamps_s)):
        return {}
    indices = {int(frame): row for row, frame in enumerate(old.frame_indices)}
    reused = {}
    for row, frame in enumerate(series.frame_indices):
        prior = indices.get(int(frame))
        if prior is None or series.timestamps_s[row] != old.timestamps_s[prior] or (
                series.presentation_pts[row] != old.presentation_pts[prior]):
            continue
        same = True
        for name in POSE_ARRAYS:
            a, b = getattr(series, name)[row], getattr(old, name)[prior]
            if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
                same = False
                break
        if same:
            reused[row] = prior
    return reused
