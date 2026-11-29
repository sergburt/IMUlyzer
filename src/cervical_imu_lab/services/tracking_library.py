"""Reusable, content-addressed tracking evidence, independent of experiment RUNs.

Descriptors include frozen correction provenance; numerical archives are read
only when selected. Call disk operations off the GUI thread. An interrupted
write never exposes a descriptor.
"""

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.persistence.shared_measurements_bundle import (
    load_shared_measurements,
    save_shared_measurements,
)
from cervical_imu_lab.services.processing_geometry import capture_geometry, validate_video_mapping
from cervical_imu_lab.services.tracking_chronology import revision_sort_key
from cervical_imu_lab.video.measurement_dataset import json_safe, validate_dataset, with_draft_predictions

SCHEMA = "cervical_imu_lab.tracking_library.v1"
# Reviewed revisions embed manual references in their frozen geometry metadata.
# Use the same bounded allowance on publication and reading, including legacy
# descriptors already written above the former 128 KiB reader-only limit.
MAX_DESCRIPTOR_BYTES = 16 * 1024**2


def _check_descriptor_size(size):
    if size > MAX_DESCRIPTOR_BYTES:
        raise ValueError("Oversized tracking library descriptor")


def digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Invalid tracking library identity")
    return value


def validate_selections(value):
    if not isinstance(value, dict):
        raise ValueError("Invalid Processing tracking selections")
    return {digest(video): digest(key) for video, key in value.items()}


def seed_snapshot(dataset):
    """Selection seed only; every trial still uses its actual aligned tracked pose."""
    from cervical_imu_lab.estimation.geometry_providers import VideoHolderGeometryProvider

    tracking = dataset["tracking"]
    mapped = dataset.get("initial_geometry") or {}
    mapped = mapped.get("metadata", mapped)
    profile = mapped.get("profile", {})
    ids = tracking["sensor_ids"]
    if set(ids) != {f"S{i}" for i in range(1, 9)} or len(ids) != 8:
        raise ValueError("Tracking requires exact S1–S8 holder identities")
    if dataset["sensor_holder_correspondence"] != {sensor: sensor for sensor in ids}:
        raise ValueError("Tracking holder correspondence is incompatible")
    for key in (
        "edge_height_mm",
        "center_offset_parallel_mm",
        "center_offset_normal_mm",
        "facing_sign",
        "reference_edge_length_px",
    ):
        if profile.get(key) != tracking["profile"].get(key):
            raise ValueError(f"Tracking and frozen mapping differ: {key}")
    frame = mapped.get("reference_frame", mapped.get("frame_index"))
    timestamp = mapped.get("reference_timestamp_s", mapped.get("timestamp_s"))
    if (
        not mapped.get("investigator_reviewed")
        or not profile.get("dimensions_verified")
        or frame != tracking["frame_indices"][0]
        or timestamp != tracking["timestamps_s"][0]
    ):
        raise ValueError("Reviewed mapping frame or verified scale is unavailable")
    if dataset["coordinate_conventions"].get("output") != "X_anterior_Y_cranial":
        raise ValueError("Tracking coordinate convention is incompatible")
    points = np.asarray(tracking["centers_xy"][0], dtype=float)
    scale = dataset["scale"].get("mm_per_px")
    if (
        not all(tracking["valid"][0])
        or not np.isfinite(points).all()
        or scale is None
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Tracking initialization requires valid metric geometry")
    points = points - points[ids.index("S8")]
    points[:, 0] *= scale * dataset["coordinate_conventions"]["camera_anterior_x_sign"]
    points[:, 1] *= -scale
    metadata = {
        "source_video_sha256": dataset["video_identity"]["sha256"],
        "annotation_sha256": hash_object(mapped),
        "holder_profile_sha256": hash_object(profile),
        "reference_frame": frame,
        "reference_timestamp_s": timestamp,
        "profile": profile,
        "initialization_policy": "tracked_at_aligned_segment_start",
        "tracking_dataset_sha256": dataset["dataset_sha256"],
        "tracking_revision": tracking.get("metadata", {}).get("tracking_revision", {}),
        "reference_role": "tracking_initialization_mapping",
        "investigator_reviewed": True,
        "camera_anterior_x_sign": dataset["coordinate_conventions"]["camera_anterior_x_sign"],
        "independent_ground_truth": False,
    }
    provider = VideoHolderGeometryProvider.from_centers_mm(
        dict(zip(ids, map(tuple, points), strict=True)), source_metadata=metadata
    )
    return json_safe(capture_geometry(validate_video_mapping(provider)))


def describe_tracking_dataset(dataset, *, indexed_utc=None):
    """Build ordinary selector metadata without importing or rewriting evidence."""
    validate_dataset(dataset)
    key = dataset["dataset_sha256"]
    try:
        geometry, reason = seed_snapshot(dataset), ""
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        geometry, reason = None, str(exc)
    tracking = dataset["tracking"]
    metadata = tracking.get("metadata", {})
    revision = metadata.get("tracking_revision", {})
    row = {
        "schema": SCHEMA,
        "dataset_sha256": key,
        "video_identity": {k: v for k, v in dataset["video_identity"].items() if k != "timestamps_s"},
        "backend": tracking["backend_id"],
        "revision_id": revision.get("id", key),
        "mode": revision.get(
            "mode",
            metadata.get("tapnext_corrections", {}).get(
                "correction_mode", "forward_backward" if tracking["backend_id"] == "tapnext" else ""
            ),
        ),
        "created_utc": revision.get("created_utc", ""),
        "indexed_utc": datetime.now(UTC).isoformat() if indexed_utc is None else indexed_utc,
        "start_s": tracking["timestamps_s"][0],
        "end_s": tracking["timestamps_s"][-1],
        "geometry": geometry,
        "unavailable_reason": reason,
    }
    row["descriptor_sha256"] = hash_object(row)
    return row


class TrackingLibrary:
    def __init__(self, root):
        self.root = Path(root)

    def _path(self, key, suffix):
        return self.root / (digest(key) + suffix)

    def add(self, dataset):
        # Draft inclusion is a RUN policy, not a new tracking revision.
        dataset = with_draft_predictions(dataset, enabled=False)
        validate_dataset(dataset)
        key = dataset["dataset_sha256"]
        descriptor_path = self._path(key, ".json")
        if descriptor_path.exists():
            return self.descriptor(key)
        row = describe_tracking_dataset(dataset)
        descriptor_bytes = json.dumps(row, allow_nan=False).encode("utf-8")
        _check_descriptor_size(len(descriptor_bytes))
        self.root.mkdir(parents=True, exist_ok=True)
        archive_fd, archive_tmp = tempfile.mkstemp(prefix=".tracking-", suffix=".zip", dir=self.root)
        json_fd, json_tmp = tempfile.mkstemp(prefix=".tracking-", suffix=".json", dir=self.root)
        os.close(archive_fd)
        os.close(json_fd)
        try:
            save_shared_measurements(dataset, archive_tmp)
            # Verify before publication; keep byte/node safety limits intact.
            restored = load_shared_measurements(archive_tmp)
            validate_dataset(restored)
            Path(json_tmp).write_bytes(descriptor_bytes)
            os.replace(archive_tmp, self._path(key, ".zip"))
            os.replace(json_tmp, descriptor_path)
        finally:
            Path(archive_tmp).unlink(missing_ok=True)
            Path(json_tmp).unlink(missing_ok=True)
        return row

    def descriptor(self, key):
        path = self._path(key, ".json")
        _check_descriptor_size(path.stat().st_size)
        with path.open("rb") as stream:
            raw = stream.read(MAX_DESCRIPTOR_BYTES + 1)
        _check_descriptor_size(len(raw))
        row = json.loads(raw.decode("utf-8"))
        if (
            row.get("schema") != SCHEMA
            or row.get("dataset_sha256") != key
            or hash_object({k: v for k, v in row.items() if k != "descriptor_sha256"})
            != row.get("descriptor_sha256")
        ):
            raise ValueError("Tracking library descriptor identity mismatch")
        digest(row["video_identity"]["sha256"])
        return row

    def list(self):
        rows, errors = [], []
        for path in self.root.glob("*.json"):
            if path.name.startswith("."):
                continue
            try:
                rows.append(self.descriptor(path.stem))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"{path.name}: {exc}")
        return sorted(rows, key=revision_sort_key, reverse=True), errors

    def load(self, key, video_sha256):
        row = self.descriptor(key)
        if row["video_identity"]["sha256"] != digest(video_sha256):
            raise ValueError("Tracking revision belongs to another video")
        dataset = load_shared_measurements(self._path(key, ".zip"))
        validate_dataset(dataset)
        if dataset["dataset_sha256"] != key or dataset["video_identity"]["sha256"] != video_sha256:
            raise ValueError("Tracking library archive identity mismatch")
        if hash_object(row["geometry"]) != hash_object(seed_snapshot(dataset)):
            raise ValueError("Tracking library frozen geometry mismatch")
        return dataset
