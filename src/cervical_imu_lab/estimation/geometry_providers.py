"""Explicit, source-aware initial-geometry providers for the cervical estimator.

The estimator intentionally keeps the historic image-style/native convention:
positive native Y points downward.  Published/video-derived physiological
coordinates instead use positive Y cranially.  The conversion belongs at this
input boundary, not in the reconstruction or in individual presentation views.

Video-derived metric coordinates are holder-geometry-referenced estimates.  They
are not a calibrated optical ground truth, vertebral anatomy, or independently
measured accuracy evidence.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import numpy as np

from cervical_imu_lab.domain import SensorCoordinate, SensorGeometry
from cervical_imu_lab.io.coordinates import load_sensor_geometry
from cervical_imu_lab.persistence.hashing import canonical_json, hash_file, hash_object

EXPECTED_SENSOR_IDS = tuple(f"S{number}" for number in range(1, 9))
_PHYSIOLOGICAL_FRAMES = frozenset(
    {"physiological", "physiological_sagittal", "c7_phys", "y_up", "cranial_positive"}
)
_NATIVE_FRAMES = frozenset(
    {"native", "image", "image_y_down", "native_workbook", "y_down", "caudal_positive"}
)
_SHA256_LENGTH = 64


def _frozen_metadata(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise TypeError("geometry source metadata must be a mapping")
    try:
        normalized = json.loads(canonical_json(value))
    except (TypeError, ValueError) as exc:
        raise ValueError("geometry source metadata must contain finite JSON-compatible values") from exc

    def freeze(item: Any) -> Any:
        if isinstance(item, dict):
            return MappingProxyType({key: freeze(child) for key, child in item.items()})
        if isinstance(item, list):
            return tuple(freeze(child) for child in item)
        return item

    return freeze(normalized)


def _metadata_dict(value: Mapping[str, Any]) -> dict[str, Any]:
    return json.loads(canonical_json(value))


def _validated_sensor_ids(geometry: SensorGeometry) -> None:
    observed = frozenset(geometry.sensor_ids)
    expected = frozenset(EXPECTED_SENSOR_IDS)
    if observed != expected or len(geometry.sensor_ids) != len(EXPECTED_SENSOR_IDS):
        missing = sorted(expected - observed)
        unexpected = sorted(observed - expected)
        raise ValueError(
            "initial geometry requires exactly the eight explicitly identified "
            f"sensors S1-S8 (missing={missing}, unexpected={unexpected})"
        )
    if geometry.base_sensor_id != "S8":
        raise ValueError("the cervical corpus requires S8/C7 as its explicit base sensor")
    if geometry.units != "mm":
        raise ValueError("initial geometry must be physically scaled in millimetres")


def _valid_sha256(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) != _SHA256_LENGTH:
        return None
    try:
        int(value, 16)
    except ValueError:
        return None
    return value.lower()


def _source_video_hash(metadata: Mapping[str, Any]) -> str | None:
    for key in ("source_video_sha256", "video_sha256", "source_sha256"):
        digest = _valid_sha256(metadata.get(key))
        if digest is not None:
            return digest
    for key in ("source_video_path", "video_path", "source_video"):
        candidate = metadata.get(key)
        if isinstance(candidate, str) and candidate:
            try:
                path = Path(candidate).expanduser()
            except (OSError, ValueError):
                continue
            if path.is_file():
                return hash_file(path)
    return None


def _snapshot_source_metadata(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Freeze the video identity once instead of re-hashing a mutable path later."""

    payload = _metadata_dict(_frozen_metadata(value))
    declared: set[str] = set()
    for key in ("source_video_sha256", "video_sha256", "source_sha256"):
        if key not in payload:
            continue
        digest = _valid_sha256(payload[key])
        if digest is None:
            raise ValueError(f"{key} must be a valid SHA-256 digest when supplied")
        declared.add(digest)
    if len(declared) > 1:
        raise ValueError("conflicting source-video SHA-256 digests were supplied")

    observed: str | None = None
    for key in ("source_video_path", "video_path", "source_video"):
        candidate = payload.get(key)
        if not isinstance(candidate, str) or not candidate:
            continue
        try:
            path = Path(candidate).expanduser()
        except (OSError, ValueError):
            continue
        if path.is_file():
            observed = hash_file(path)
            break
    declared_digest = next(iter(declared), None)
    if observed is not None and declared_digest is not None and observed != declared_digest:
        raise ValueError("declared source-video SHA-256 differs from the referenced local file")
    snapshot = observed or declared_digest
    if snapshot is not None:
        payload["source_video_sha256"] = snapshot
    return _frozen_metadata(payload)


def _component_hash(metadata: Mapping[str, Any], names: tuple[str, ...]) -> str | None:
    for name in names:
        value = metadata.get(name)
        digest = _valid_sha256(value)
        if digest is not None:
            return digest
        if isinstance(value, Mapping):
            return hash_object(value)
    return None


@runtime_checkable
class GeometryProvider(Protocol):
    """One immutable, auditable source of metric estimator input geometry."""

    @property
    def source_kind(self) -> str: ...

    @property
    def cache_identity(self) -> str: ...

    def get_geometry(self, *, base_sensor_id: str = "S8") -> SensorGeometry: ...

    def describe(self) -> dict[str, Any]: ...

    def source_hashes(self) -> dict[str, str]: ...


@dataclass(frozen=True, slots=True)
class WorkbookGeometryProvider:
    """Immutable snapshot of the investigator's existing millimetre workbook."""

    path: str | Path
    base_sensor_id: str = "S8"
    _sensor_geometry: SensorGeometry = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        resolved = Path(self.path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"coordinate workbook is missing: {resolved}")
        object.__setattr__(self, "path", resolved)
        object.__setattr__(
            self,
            "_sensor_geometry",
            load_sensor_geometry(resolved, base_sensor_id=self.base_sensor_id),
        )

    @property
    def source_kind(self) -> str:
        return "workbook"

    @property
    def cache_identity(self) -> str:
        return hash_object(
            {
                "source_kind": self.source_kind,
                "source_path": str(self.path),
                "source_sha256": self._sensor_geometry.source_sha256,
                "base_sensor_id": self.base_sensor_id,
            }
        )

    def get_geometry(self, *, base_sensor_id: str = "S8") -> SensorGeometry:
        if base_sensor_id != self._sensor_geometry.base_sensor_id:
            raise ValueError(
                f"requested base {base_sensor_id!r} differs from the workbook "
                f"provider base {self._sensor_geometry.base_sensor_id!r}"
            )
        return self._sensor_geometry

    def describe(self) -> dict[str, Any]:
        return {
            "source_kind": self.source_kind,
            "source_path": str(self.path),
            "source_sha256": self._sensor_geometry.source_sha256,
            "units": "mm",
            "base_sensor_id": self._sensor_geometry.base_sensor_id,
            "sensor_ids": list(self._sensor_geometry.sensor_ids),
            "input_frame": "native workbook/image-style +Y downward",
            "output_frame": "physiological sagittal +X anterior, +Y cranial",
            "video_role": "none",
            "independent_ground_truth": False,
        }

    def source_hashes(self) -> dict[str, str]:
        # Preserve legacy committed-run source identity and deterministic IDs.
        return {"initial_coordinates.xlsx": self._sensor_geometry.source_sha256}


@dataclass(frozen=True, slots=True)
class DirectGeometryProvider:
    """An explicit external SensorGeometry without an invented video origin."""

    sensor_geometry: SensorGeometry
    source_metadata: Mapping[str, Any] = field(default_factory=dict)
    _origin_source_path: str = field(init=False, repr=False, compare=False)
    _origin_source_sha256: str | None = field(init=False, repr=False, compare=False)
    _origin_file_sha256: str | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_geometry, SensorGeometry):
            raise TypeError("direct initial geometry must be an explicit SensorGeometry")
        _validated_sensor_ids(self.sensor_geometry)
        metadata = _frozen_metadata(self.source_metadata)
        original = self.sensor_geometry
        original_path = str(original.source_path)
        original_digest = _valid_sha256(original.source_sha256)
        if original.source_sha256 and original_digest is None:
            raise ValueError("a direct geometry source SHA-256 must be valid when supplied")
        file_digest: str | None = None
        if original_path:
            try:
                origin_file = Path(original_path).expanduser()
                if origin_file.is_file():
                    file_digest = hash_file(origin_file)
            except (OSError, ValueError):
                pass

        geometry_digest = hash_object(
            {
                "schema": "cervical-imu-lab.direct-external-initial-geometry/1",
                "base_sensor_id": original.base_sensor_id,
                "coordinates_mm": [
                    (item.sensor_id, item.sensor_number, item.x_mm, item.y_mm)
                    for item in original.coordinates
                ],
                "original_source_path": original_path,
                "original_source_sha256": original_digest,
                "original_file_sha256": file_digest,
                "source_metadata": metadata,
            }
        )
        geometry = SensorGeometry(
            coordinates=original.coordinates,
            base_sensor_id=original.base_sensor_id,
            # Do not present modified in-memory workbook coordinates as though
            # they were the coordinates loaded from the workbook itself.
            source_path="direct-external-geometry://investigator-supplied",
            source_sha256=geometry_digest,
        )
        object.__setattr__(self, "sensor_geometry", geometry)
        object.__setattr__(self, "source_metadata", metadata)
        object.__setattr__(self, "_origin_source_path", original_path)
        object.__setattr__(self, "_origin_source_sha256", original_digest)
        object.__setattr__(self, "_origin_file_sha256", file_digest)

    @property
    def source_kind(self) -> str:
        return "direct_external_geometry"

    @property
    def cache_identity(self) -> str:
        return hash_object(
            {
                "source_kind": self.source_kind,
                "initial_geometry_sha256": self.sensor_geometry.source_sha256,
                "source_metadata": self.source_metadata,
            }
        )

    def get_geometry(self, *, base_sensor_id: str = "S8") -> SensorGeometry:
        if base_sensor_id != self.sensor_geometry.base_sensor_id:
            raise ValueError(
                f"requested base {base_sensor_id!r} differs from the direct "
                f"geometry base {self.sensor_geometry.base_sensor_id!r}"
            )
        return self.sensor_geometry

    def describe(self) -> dict[str, Any]:
        payload = _metadata_dict(self.source_metadata)
        payload.update(
            {
                "source_kind": self.source_kind,
                "source_path": self._origin_source_path,
                "source_sha256": self.sensor_geometry.source_sha256,
                "declared_original_source_sha256": self._origin_source_sha256,
                "original_source_file_sha256": self._origin_file_sha256,
                "units": "mm",
                "base_sensor_id": self.sensor_geometry.base_sensor_id,
                "sensor_ids": list(self.sensor_geometry.sensor_ids),
                "input_frame": "native metric +Y downward",
                "output_frame": "physiological sagittal +X anterior, +Y cranial",
                "video_role": "none",
                "source_role": "explicit investigator-supplied initial SensorGeometry",
                "reference_posture": str(payload.get("reference_posture", "unknown")),
                "independent_ground_truth": False,
            }
        )
        return payload

    def source_hashes(self) -> dict[str, str]:
        hashes = {
            "initial_geometry": self.sensor_geometry.source_sha256,
            "direct_geometry_metadata": hash_object(self.source_metadata),
        }
        if self._origin_file_sha256 is not None:
            hashes["direct_source_file"] = self._origin_file_sha256
        return hashes


def sensor_geometry_from_centers(
    centers_by_id: Mapping[str, Sequence[float] | np.ndarray],
    mm_per_px: float | None = None,
    *,
    base: str = "S8",
    source_metadata: Mapping[str, Any] | None = None,
) -> SensorGeometry:
    """Convert eight explicitly identified centers into native metric geometry.

    Pixel inputs require an explicit strictly positive ``mm_per_px`` scale.
    Pre-scaled inputs must explicitly declare ``source_metadata['units']='mm'``.
    Physiological +Y-cranial input is reflected once to the estimator's native
    +Y-downward frame.  The requested base is exactly the origin by definition;
    this is not evidence that the corresponding holder is immobile in the world.
    """

    if not isinstance(centers_by_id, Mapping):
        raise TypeError("sensor centres must be an explicit sensor-id-to-coordinate mapping")
    expected = frozenset(EXPECTED_SENSOR_IDS)
    observed = frozenset(centers_by_id)
    if observed != expected or len(centers_by_id) != len(EXPECTED_SENSOR_IDS):
        raise ValueError(
            "video-derived geometry requires exactly S1-S8 without missing or additional identities "
            f"(missing={sorted(expected - observed)}, unexpected={sorted(observed - expected)})"
        )
    if base != "S8":
        raise ValueError("the cervical corpus requires S8/C7 as the base sensor")

    metadata = _metadata_dict(_frozen_metadata(source_metadata))
    declared_units = str(metadata.get("units", "")).strip().casefold()
    if mm_per_px is None:
        if declared_units not in {"mm", "millimetre", "millimetres", "millimeter", "millimeters"}:
            raise ValueError(
                "an explicit positive mm_per_px or source_metadata units='mm' is required; "
                "pixel coordinates cannot be promoted to physical millimetres"
            )
        scale = 1.0
    else:
        if isinstance(mm_per_px, bool):
            raise ValueError("mm_per_px must be a finite, strictly positive physical scale")
        try:
            scale = float(mm_per_px)
        except (TypeError, ValueError) as exc:
            raise ValueError("mm_per_px must be a finite, strictly positive physical scale") from exc
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError("mm_per_px must be a finite, strictly positive physical scale")
        if declared_units in {"mm", "millimetre", "millimetres", "millimeter", "millimeters"}:
            raise ValueError("a mm_per_px scale cannot be applied to inputs already declared as millimetres")
        if declared_units and declared_units not in {"px", "pixel", "pixels"}:
            raise ValueError(f"unsupported input coordinate units: {declared_units!r}")

    frame = str(metadata.get("frame", "physiological" if mm_per_px is None else "image"))
    frame = frame.strip().casefold().replace("-", "_").replace(" ", "_")
    if frame not in _PHYSIOLOGICAL_FRAMES | _NATIVE_FRAMES:
        raise ValueError(
            "input coordinate frame must explicitly be physiological +Y cranial "
            "or native/image +Y downward"
        )

    points: dict[str, np.ndarray] = {}
    for sensor_id in EXPECTED_SENSOR_IDS:
        try:
            point = np.asarray(centers_by_id[sensor_id], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{sensor_id}: expected exactly two finite coordinates") from exc
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError(f"{sensor_id}: expected exactly two finite coordinates")
        points[sensor_id] = point

    base_point = points[base].copy()
    coordinates: list[SensorCoordinate] = []
    for number, sensor_id in enumerate(EXPECTED_SENSOR_IDS, start=1):
        point_mm = (points[sensor_id] - base_point) * scale
        if frame in _PHYSIOLOGICAL_FRAMES:
            point_mm[1] = -point_mm[1]
        point_mm = np.where(point_mm == 0.0, 0.0, point_mm)
        coordinates.append(
            SensorCoordinate(
                sensor_number=number,
                sensor_id=sensor_id,
                vertebrae_placement=f"C{number - 1}",
                x_mm=float(point_mm[0]),
                y_mm=float(point_mm[1]),
                description=(
                    "rigid-holder-geometry-referenced video sensing centre; "
                    "intended surface label, not imaging-verified anatomy"
                ),
            )
        )

    source_path = str(
        metadata.get("source_video_path")
        or metadata.get("video_path")
        or metadata.get("source_video")
        or "video-holder-geometry://investigator-derived-centres"
    )
    digest = hash_object(
        {
            "schema": "cervical-imu-lab.video-holder-initial-geometry/1",
            "base_sensor_id": base,
            "native_frame": "+X anterior, +Y downward",
            "coordinates_mm": [
                {"sensor_id": item.sensor_id, "x_mm": item.x_mm, "y_mm": item.y_mm}
                for item in coordinates
            ],
            "source_metadata": metadata,
            "mm_per_px": scale if mm_per_px is not None else None,
        }
    )
    return SensorGeometry(
        coordinates=tuple(coordinates),
        base_sensor_id=base,
        source_path=source_path,
        source_sha256=digest,
    )


@dataclass(frozen=True, slots=True)
class VideoHolderGeometryProvider:
    """Immutable holder-geometry-referenced metric sensor-center input."""

    sensor_geometry: SensorGeometry
    source_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_geometry, SensorGeometry):
            raise TypeError("video-holder geometry must be an explicit SensorGeometry")
        _validated_sensor_ids(self.sensor_geometry)
        metadata = _snapshot_source_metadata(self.source_metadata)
        object.__setattr__(self, "source_metadata", metadata)
        digest = _valid_sha256(self.sensor_geometry.source_sha256)
        if digest is None:
            geometry = SensorGeometry(
                coordinates=self.sensor_geometry.coordinates,
                base_sensor_id=self.sensor_geometry.base_sensor_id,
                source_path=(
                    self.sensor_geometry.source_path
                    or str(metadata.get("source_video", "video-holder-geometry://investigator-derived"))
                ),
                source_sha256=hash_object(
                    {
                        "sensor_ids": self.sensor_geometry.sensor_ids,
                        "coordinates_mm": [
                            (item.sensor_id, item.x_mm, item.y_mm)
                            for item in self.sensor_geometry.coordinates
                        ],
                        "source_metadata": metadata,
                    }
                ),
            )
            object.__setattr__(self, "sensor_geometry", geometry)

    @classmethod
    def from_centers_mm(
        cls,
        centers_by_id: Mapping[str, Sequence[float] | np.ndarray],
        *,
        base_sensor_id: str = "S8",
        source_metadata: Mapping[str, Any] | None = None,
    ) -> VideoHolderGeometryProvider:
        metadata = dict(source_metadata or {})
        units = str(metadata.get("units", "mm")).strip().casefold()
        if units not in {"mm", "millimetre", "millimetres", "millimeter", "millimeters"}:
            raise ValueError("from_centers_mm requires genuinely metric millimetre coordinates")
        metadata["units"] = "mm"
        metadata.setdefault("frame", "physiological")
        metadata.setdefault("reference_posture", "unknown")
        reference_posture = str(metadata["reference_posture"]).strip().casefold()
        if reference_posture not in {"extension", "flexion", "unknown"}:
            raise ValueError(
                "video-holder reference_posture must be explicitly declared as "
                "extension, flexion, or unknown"
            )
        metadata["reference_posture"] = reference_posture
        geometry = sensor_geometry_from_centers(
            centers_by_id,
            base=base_sensor_id,
            source_metadata=metadata,
        )
        return cls(geometry, metadata)

    @property
    def source_kind(self) -> str:
        return "video_holder_geometry"

    @property
    def cache_identity(self) -> str:
        return hash_object(
            {
                "source_kind": self.source_kind,
                "initial_geometry_sha256": self.sensor_geometry.source_sha256,
                "source_metadata": self.source_metadata,
            }
        )

    def get_geometry(self, *, base_sensor_id: str = "S8") -> SensorGeometry:
        if base_sensor_id != self.sensor_geometry.base_sensor_id:
            raise ValueError(
                f"requested base {base_sensor_id!r} differs from video-holder "
                f"provider base {self.sensor_geometry.base_sensor_id!r}"
            )
        return self.sensor_geometry

    def describe(self) -> dict[str, Any]:
        metadata = _metadata_dict(self.source_metadata)
        input_units = str(metadata.get("units", "mm"))
        reference_posture = str(metadata.get("reference_posture", "unknown")).strip().casefold()
        metadata.update(
            {
                "source_kind": self.source_kind,
                "source_path": self.sensor_geometry.source_path,
                "source_sha256": self.sensor_geometry.source_sha256,
                "units": "mm",
                "input_units": input_units,
                "base_sensor_id": self.sensor_geometry.base_sensor_id,
                "sensor_ids": list(self.sensor_geometry.sensor_ids),
                "input_frame": str(metadata.get("frame", "physiological")),
                "estimator_frame": "native +X anterior, +Y downward",
                "output_frame": "physiological sagittal +X anterior, +Y cranial",
                "video_role": "initial_geometry_initializer",
                "metric_evidence": "investigator-specified rigid holder geometry; not camera-calibrated",
                "independent_ground_truth": False,
                "reference_posture_agreement_independent": False,
                "reference_posture": reference_posture,
                "reference_posture_declared": reference_posture in {"extension", "flexion"},
                "reference_posture_independently_verified": False,
                "independence_note": (
                    "The same video initializes the IMU geometry; matching at the reference "
                    "posture is imposed and cannot establish independent accuracy."
                ),
            }
        )
        return metadata

    def source_hashes(self) -> dict[str, str]:
        hashes = {
            "initial_geometry": self.sensor_geometry.source_sha256,
            "geometry_source_metadata": hash_object(self.source_metadata),
        }
        video_hash = _source_video_hash(self.source_metadata)
        if video_hash is not None:
            hashes["source_video"] = video_hash
        profile_hash = _component_hash(
            self.source_metadata,
            ("holder_profile_sha256", "holder_profile_hash", "holder_profile", "profile"),
        )
        if profile_hash is not None:
            hashes["holder_profile"] = profile_hash
        annotation_hash = _component_hash(
            self.source_metadata,
            ("annotation_sha256", "annotation_hash", "annotations", "annotation"),
        )
        if annotation_hash is not None:
            hashes["annotation"] = annotation_hash
        return hashes


__all__ = [
    "DirectGeometryProvider",
    "EXPECTED_SENSOR_IDS",
    "GeometryProvider",
    "VideoHolderGeometryProvider",
    "WorkbookGeometryProvider",
    "sensor_geometry_from_centers",
]
