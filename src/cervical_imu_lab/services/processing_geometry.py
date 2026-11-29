"""Serializable geometry snapshots used by every branch of one Processing RUN."""

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from cervical_imu_lab.domain import SensorCoordinate, SensorGeometry
from cervical_imu_lab.persistence.hashing import canonical_json, hash_object


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True)
class GeometrySnapshot:
    geometry: SensorGeometry
    source_kind: str
    cache_identity: str
    metadata: Mapping[str, Any]
    hashes: Mapping[str, str]

    def __post_init__(self):
        object.__setattr__(self, "metadata", _freeze(self.metadata))
        object.__setattr__(self, "hashes", _freeze(self.hashes))

    def get_geometry(self, *, base_sensor_id="S8"):
        if base_sensor_id != self.geometry.base_sensor_id:
            raise ValueError("Geometry snapshot base does not match the request")
        return self.geometry

    def describe(self):
        return json.loads(canonical_json(self.metadata))

    def source_hashes(self):
        return dict(self.hashes)


def capture_geometry(provider):
    payload = {"schema": 1, "geometry": asdict(provider.get_geometry(base_sensor_id="S8")),
               "source_kind": provider.source_kind, "cache_identity": provider.cache_identity,
               "metadata": provider.describe(), "hashes": provider.source_hashes()}
    return {**payload, "snapshot_sha256": hash_object(payload)}


def restore_geometry(payload):
    if not isinstance(payload, Mapping) or payload.get("schema") != 1:
        raise ValueError("Unsupported Processing geometry snapshot")
    content = {key: value for key, value in payload.items() if key != "snapshot_sha256"}
    if hash_object(content) != payload.get("snapshot_sha256"):
        raise ValueError("Processing geometry snapshot digest mismatch")
    fields = dict(payload["geometry"])
    fields["coordinates"] = tuple(SensorCoordinate(**row) for row in fields["coordinates"])
    geometry = SensorGeometry(**fields)
    points = np.array([(row.x_mm, row.y_mm) for row in geometry.coordinates], dtype=float)
    if (set(geometry.sensor_ids) != {f"S{i}" for i in range(1, 9)} or len(geometry.sensor_ids) != 8
            or geometry.base_sensor_id != "S8" or geometry.units != "mm"
            or not np.isfinite(points).all() or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) <= 0)):
        raise ValueError("Processing geometry needs eight distinct, finite metric sensor centres and S8 base")
    return GeometrySnapshot(geometry, payload["source_kind"], payload["cache_identity"],
                            payload["metadata"], payload["hashes"])


def validate_video_mapping(provider):
    """Require measured-holder scale and explicit mapping provenance, not just mm labels."""
    if provider.source_kind != "video_holder_geometry":
        raise ValueError("No video mapping is available")
    restore_geometry(capture_geometry(provider))
    metadata = provider.describe()
    profile = metadata.get("profile", {})
    height = profile.get("edge_height_mm", 0)
    if (not profile.get("dimensions_verified") or not isinstance(height, (float, int))
            or not np.isfinite(height) or height <= 0):
        raise ValueError("Video mapping requires verified measured-holder dimensions for metric scale")
    for key in ("source_video_sha256", "annotation_sha256", "holder_profile_sha256"):
        digest = metadata.get(key, "")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError(f"Video mapping is missing valid {key}")
    frame = metadata.get("reference_frame")
    timestamp = metadata.get("reference_timestamp_s")
    if (not isinstance(frame, int) or isinstance(frame, bool) or frame < 0
            or not isinstance(timestamp, (float, int)) or not np.isfinite(timestamp) or timestamp < 0):
        raise ValueError("Video mapping requires an exact reference frame and timestamp")
    return provider


def bind_geometry_alignment(snapshot, records):
    """Preserve the annotation frame, replacing only its trial-clock interpretation."""
    from dataclasses import replace

    from cervical_imu_lab.video.trial_alignment import synchronization, validate_alignment

    provider = restore_geometry(snapshot)
    metadata = provider.describe()
    if metadata.get("initialization_policy") == "tracked_at_aligned_segment_start":
        return snapshot  # The tracking seed is independent; per-trial poses are frozen separately.
    trial = metadata.get("reference_trial")
    record = validate_alignment(records.get(trial), trial_id=trial,
                                video_sha256=metadata.get("source_video_sha256"))
    model = synchronization(record)
    metadata["reference_timing"] = {
        "trial_id": trial, "scale": 1.0, "offset_s": model.offset_s,
        "method": model.method, "diagnostics": model.diagnostics, "hardware_synchronized": False,
    }
    bound = replace(provider, metadata=metadata,
                    cache_identity=hash_object({"geometry": snapshot, "alignment": record}))
    mapped_trial_reference(bound, trial)
    return capture_geometry(bound)


def mapped_trial_reference(provider, trial_id):
    """Convert a captured video-frame PTS to its explicitly matched trial clock."""
    metadata = provider.describe()
    if metadata.get("initialization_policy") == "tracked_at_aligned_segment_start":
        if metadata.get("reference_trial") != trial_id or not metadata.get("tracking_dataset_sha256"):
            raise ValueError(f"{trial_id}: valid tracked trial-start geometry is required; reprocess")
    timing = metadata.get("reference_timing", {})
    if metadata.get("reference_trial") != trial_id or timing.get("trial_id") != trial_id:
        raise ValueError(f"{trial_id}: video geometry has no exact mapped frame/time for this trial; "
                         "map this trial in Video or select Workbook coordinates")
    scale, offset = timing.get("scale"), timing.get("offset_s")
    timestamp = metadata.get("reference_timestamp_s")
    if (not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                and np.isfinite(value) for value in (scale, offset, timestamp)) or scale <= 0
            or not timing.get("method")):
        raise ValueError(
            f"{trial_id}: video mapping requires an explicit finite Video-to-IMU timing alignment")
    target = (timestamp - offset) / scale
    record = timing.get("diagnostics", {}).get("alignment")
    if record is not None:
        from cervical_imu_lab.video.trial_alignment import validate_alignment

        validate_alignment(record, trial_id=trial_id,
                           video_sha256=metadata.get("source_video_sha256"))
        if scale != 1.0 or offset != record["segment_start_s"]:
            raise ValueError("Geometry timing differs from the shared trial alignment")
        if target > record["imu_timeline"]["duration_s"]:
            raise ValueError(f"{trial_id}: mapped geometry frame follows the IMU trial "
                             f"({timestamp:.3f} s; aligned video interval "
                             f"{record['segment_start_s']:.3f}–{record['segment_end_s']:.3f} s). "
                             "Review a geometry frame within that interval.")
    if target < 0:
        raise ValueError(f"{trial_id}: mapped video reference precedes the IMU trial "
                         f"({timestamp:.3f} s; Segment start {offset:.3f} s). "
                         "Review a geometry frame within the aligned trial; timing was not changed.")
    return float(target)
