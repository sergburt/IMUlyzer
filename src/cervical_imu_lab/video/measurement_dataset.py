"""Versioned, content-addressed video observations shared by all workspaces.

Records are detached JSON values. Consumers validate their digest before use;
an edit therefore creates a new identity, never updates historical evidence.
Static mapped geometry is provenance, not a substitute for tracked motion.
"""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path

import numpy as np

from cervical_imu_lab.persistence.hashing import hash_object

from .models import HolderEdge, HolderGeometryProfile, TrackingResult

SCHEMA = "cervical_imu_lab.video_measurement_dataset.v1"


def json_safe(value):
    """Preserve missing numeric values as JSON null, not non-standard NaN."""
    if is_dataclass(value):
        return {item.name: json_safe(getattr(value, item.name)) for item in fields(value)
                if not (isinstance(value, HolderGeometryProfile)
                        and item.name == "reference_edge_length_px"
                        and value.reference_edge_length_px is None)}
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [json_safe(item) for item in sorted(value, key=str)]
    if isinstance(value, Enum):
        return json_safe(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _fixed_scale(tracking, geometry):
    metadata = geometry.get("metadata", geometry) if geometry else {}
    supplied = metadata.get("scale_mm_per_px", metadata.get("mm_per_px"))
    frame = metadata.get(
        "reference_frame", metadata.get("reference_frame_index", metadata.get("frame_index"))
    )
    timestamp = metadata.get("reference_timestamp_s", metadata.get("timestamp_s"))
    if tracking.profile.reference_edge_length_px is not None:
        return {
            "mm_per_px": tracking.profile.edge_height_mm / tracking.profile.reference_edge_length_px,
            "source": "single_common_reference_line",
            "reference_frame": frame, "reference_timestamp_s": timestamp,
            "reference_edge_length_px": tracking.profile.reference_edge_length_px,
            "edge_height_mm": tracking.profile.edge_height_mm,
        }
    if supplied is not None:
        scale = float(supplied)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Mapped physical scale must be positive finite mm/px")
        return {
            "mm_per_px": scale,
            "source": "mapped_geometry",
            "reference_frame": frame,
            "reference_timestamp_s": timestamp,
        }
    from .scale_estimation import estimate_holder_scale

    mapped_edges = metadata.get("endpoints_xy")
    if mapped_edges is not None:
        if frame is None or timestamp is None:
            raise ValueError("Mapped scale edges require their exact frame index and timestamp")
        ids = metadata.get("sensor_ids", tracking.sensor_ids)
        if isinstance(mapped_edges, Mapping):
            ids = tuple(mapped_edges)
            mapped_edges = [mapped_edges[sensor] for sensor in ids]
        edge_array = np.asarray(mapped_edges, dtype=float)
        if edge_array.shape != (len(ids), 2, 2):
            raise ValueError("Mapped scale edge identities and coordinates do not match")
        edges = [
            HolderEdge(sensor, tuple(pair[0]), tuple(pair[1]))
            for sensor, pair in zip(ids, edge_array, strict=True)
        ]
        scale = estimate_holder_scale(edges, tracking.profile).mm_per_px
        return {
            "mm_per_px": float(scale),
            "source": "exact_mapped_edges_holder_profile",
            "reference_frame": int(frame),
            "reference_timestamp_s": float(timestamp),
            "edge_height_mm": tracking.profile.edge_height_mm,
        }
    if frame is not None:
        matches = np.flatnonzero(tracking.frame_indices == frame)
        if not len(matches):
            return {
                "mm_per_px": None,
                "source": "mapped_geometry_reference_unavailable",
                "reference_frame": frame,
                "reason": "Exact scale-reference frame is not tracked",
            }
        index = int(matches[0])
    else:
        # This is an explicit, frozen tracking scale reference, NOT a neutral or
        # alignment baseline. Changing trial start never estimates scale again.
        rows = np.flatnonzero(np.any(tracking.valid, axis=1))
        if not len(rows):
            return {"mm_per_px": None, "source": "unavailable", "reason": "No valid scale observation"}
        index = int(rows[0])
    try:
        scale = estimate_holder_scale(tracking.edges_at(index), tracking.profile).mm_per_px
    except ValueError as exc:
        return {"mm_per_px": None, "source": "unavailable", "reason": str(exc)}
    return {
        "mm_per_px": float(scale),
        "source": "mapped_frame_holder_profile"
        if frame is not None
        else "fixed_tracking_frame_holder_profile",
        "reference_frame": int(tracking.frame_indices[index]),
        "reference_timestamp_s": float(tracking.timestamps_s[index]),
        "edge_height_mm": tracking.profile.edge_height_mm,
    }


def dataset_from_tracking(
    tracking, video_identity, *, initial_geometry=None, review=None, coordinate_conventions=None
):
    if not isinstance(tracking, TrackingResult):
        raise ValueError("Tracked motion observations are required; initial geometry is not motion")
    if tracking.metadata.get("draft_calculations", {}).get("enabled"):
        raise ValueError("A draft calculation view is not strict tracking evidence; retain its source dataset")
    geometry = json_safe(initial_geometry) if initial_geometry is not None else None
    conventions = {
        "input": "image_pixels_X_right_Y_down",
        "output": "X_anterior_Y_cranial",
        "camera_anterior_x_sign": 1,
        **json_safe(coordinate_conventions or {}),
    }
    metadata = geometry.get("metadata", geometry) if geometry else {}
    if coordinate_conventions is None and "camera_anterior_x_sign" in metadata:
        conventions["camera_anterior_x_sign"] = metadata["camera_anterior_x_sign"]
    record = json_safe(
        {
            "schema": SCHEMA,
            "measurement_kind": "tracked_holder_motion",
            "video_identity": video_identity,
            "tracking": tracking,
            "sensor_holder_correspondence": {sensor: sensor for sensor in tracking.sensor_ids},
            "coordinate_conventions": conventions,
            "scale": _fixed_scale(tracking, geometry),
            "initial_geometry": geometry,
            "review": review or {"status": "unreviewed"},
            "limitations": [
                "External holder-centre motion, not vertebral geometry.",
                "Manual alignment is not independent hardware synchronization.",
                "Initial geometry and tracked motion are separate evidence.",
            ],
        }
    )
    record["dataset_sha256"] = hash_object(record)
    validate_dataset(record)
    return record


def validate_dataset(record):
    if not isinstance(record, Mapping) or record.get("schema") != SCHEMA:
        raise ValueError("Shared tracked video measurement dataset is unavailable")
    if hash_object({key: value for key, value in record.items() if key != "dataset_sha256"}) != record.get(
        "dataset_sha256"
    ):
        raise ValueError("Video measurement dataset digest mismatch")
    if record.get("measurement_kind") != "tracked_holder_motion" or not record.get("tracking"):
        raise ValueError("Initial geometry cannot substitute for tracked motion measurements")
    digest = record.get("video_identity", {}).get("sha256", "")
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("Video measurements require the original video content identity")
    if record["coordinate_conventions"].get("camera_anterior_x_sign") not in (-1, 1):
        raise ValueError("Video camera anterior direction must be explicit")
    tracking = record["tracking"]
    metadata = tracking.get("metadata", {})
    for source in (metadata, metadata.get("preprocessing", {}), metadata.get("source_identity", {})):
        for key in ("source_video_sha256", "video_sha256", "source_sha256"):
            if source.get(key) and source[key] != digest:
                raise ValueError("Tracked observations belong to a different video source")
    geometry = record.get("initial_geometry") or {}
    geometry = geometry.get("metadata", geometry)
    if geometry.get("source_video_sha256") and geometry["source_video_sha256"] != digest:
        raise ValueError("Initial geometry belongs to a different video source")
    times = np.asarray(tracking["timestamps_s"], dtype=float)
    indices = np.asarray(tracking["frame_indices"], dtype=int)
    if (
        times.ndim != 1
        or not len(times)
        or times.shape != indices.shape
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
        or np.any(indices < 0)
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError("Original video frame indices and timestamps are invalid")
    source_times = record["video_identity"].get("timestamps_s")
    if source_times is not None:
        source_times = np.asarray(source_times, dtype=float)
        if indices[-1] >= len(source_times) or not np.array_equal(times, source_times[indices]):
            raise ValueError(
                "Tracking frame timestamps differ from the original video presentation timestamps"
            )
    timeline = record["video_identity"].get("timeline")
    if timeline:
        if (
            times[0] < timeline["first_s"]
            or times[-1] > timeline["last_s"] + 1e-9
            or indices[-1] >= timeline["sample_count"]
        ):
            raise ValueError("Tracked observations exceed the original video timeline")
        if len(times) == timeline["sample_count"]:
            from .trial_alignment import timeline_identity

            if timeline_identity(times) != timeline:
                raise ValueError("Tracking timeline differs from the original video timeline identity")
    return record


def tracking_from_dataset(record, *, strict=False):
    validate_dataset(record)
    payload = dict(record["tracking"])
    payload["profile"] = HolderGeometryProfile(**payload["profile"])
    for item in fields(TrackingResult):
        if (
            item.name not in {"backend_id", "sensor_ids", "profile", "metadata"}
            and payload.get(item.name) is not None
        ):
            dtype = (
                str
                if item.name == "observation_source"
                else (
                    bool
                    if item.name in {"valid", "endpoint_observed"}
                    else (int if item.name in {"frame_indices", "support_point_count"} else float)
                )
            )
            payload[item.name] = np.asarray(payload[item.name], dtype=dtype)
    result = TrackingResult(**payload)
    if strict:
        return result
    from .draft_predictions import calculation_view

    return calculation_view(result, record.get("draft_calculations"))


def with_draft_predictions(record, *, enabled=False, image_size_wh=None):
    """Return a distinct shared calculation identity; never rewrite strict data."""
    from .draft_predictions import draft_payload

    if not enabled and "draft_calculations" not in record:
        return record  # Strict path and its content identity are unchanged.
    result = {key: value for key, value in record.items()
              if key not in {"dataset_sha256", "draft_calculations"}}
    if enabled:
        tracking = tracking_from_dataset(record, strict=True)
        size = (image_size_wh or tracking.metadata.get("review_image_size_wh")
                or record.get("draft_calculations", {}).get("image_size_wh"))
        if not size:
            raise ValueError("Draft inclusion requires the exact upright source-frame dimensions")
        result["draft_calculations"] = draft_payload(tracking, size)
    result["dataset_sha256"] = hash_object(result)
    validate_dataset(result)
    return result
