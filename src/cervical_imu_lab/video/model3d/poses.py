"""Video-driven planar 2.5-D holder poses with explicit component provenance."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..models import TrackingResult
from .alignment import planar_alignment_matrix, projection_rotation
from .assets import HolderCadAsset

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]
StringArray = NDArray[np.str_]

_POSE_SCHEMA_VERSION = "video-driven-model-pose-v2"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _readonly(value: Any, *, dtype: Any, ndim: int, label: str) -> NDArray[Any]:
    output = np.asarray(value, dtype=dtype).copy()
    if output.ndim != ndim:
        raise ValueError(f"{label} must have {ndim} dimensions")
    output.setflags(write=False)
    return output


def _sha_array(digest: Any, value: NDArray[Any], *, dtype: str) -> None:
    array = np.ascontiguousarray(value, dtype=dtype)
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes(order="C"))


def tracking_result_sha256(result: TrackingResult) -> str:
    """Hash the immutable scientific content consumed by this sidecar."""

    digest = hashlib.sha256()
    digest.update(b"tracking-result-model3d-input-v1\0")
    digest.update(result.backend_id.encode("utf-8"))
    digest.update(b"\0".join(item.encode("utf-8") for item in result.sensor_ids))
    _sha_array(digest, result.frame_indices, dtype="<i8")
    _sha_array(digest, result.timestamps_s, dtype="<f8")
    _sha_array(digest, result.endpoints_xy, dtype="<f8")
    _sha_array(digest, result.centers_xy, dtype="<f8")
    _sha_array(digest, result.orientation_rad, dtype="<f8")
    _sha_array(digest, result.confidence, dtype="<f8")
    _sha_array(digest, result.valid, dtype=np.bool_)
    profile_payload = {
        "name": result.profile.name,
        **({"reference_edge_length_px": result.profile.reference_edge_length_px}
           if result.profile.reference_edge_length_px is not None else {}),
        "edge_height_mm": result.profile.edge_height_mm,
        "center_offset_parallel_mm": result.profile.center_offset_parallel_mm,
        "center_offset_normal_mm": result.profile.center_offset_normal_mm,
        "holder_pitch_mm": result.profile.holder_pitch_mm,
        "facing_sign": result.profile.facing_sign,
        "sensor_ids": list(result.profile.sensor_ids),
    }
    digest.update(_canonical_json(profile_payload).encode("utf-8"))
    if result.endpoint_observed is not None:
        _sha_array(digest, result.endpoint_observed, dtype=np.bool_)
    if result.observation_source is not None:
        digest.update("\0".join(result.observation_source.ravel().tolist()).encode("utf-8"))
    return digest.hexdigest()


def tracking_revision_provenance(result: TrackingResult) -> dict[str, str]:
    """Freeze revision identity separately from the historical numerical digest."""
    metadata = result.metadata
    revision = metadata.get("tracking_revision") or {}
    correction = metadata.get("tapnext_corrections") or {}
    offline = metadata.get("offline_workbench_run") or {}
    identifier = str(revision.get("id") or "")
    mode = str(revision.get("mode") or correction.get("correction_mode") or
               offline.get("tapnext_correction_mode",
                           "forward_backward" if result.backend_id == "tapnext" else "") or "")
    return {
        "tracking_revision_id": identifier,
        "tracking_revision_mode": mode,
        "tracking_revision_inputs_sha256": str(revision.get("inputs_sha256") or ""),
        "tracking_revision_binding": "exact_revision" if identifier else "legacy_numerical_only",
    }


def assert_tracking_revision_binding(poses: object, tracking: TrackingResult) -> None:
    """Reject claimed revision mismatches, while preserving legacy numeric binding."""
    claimed = getattr(poses, "metadata", {})
    if not any(claimed.get(key) for key in (
        "tracking_revision_id", "tracking_revision_mode", "tracking_revision_inputs_sha256",
        "tracking_revision_binding",
    )):
        return
    actual = tracking_revision_provenance(tracking)
    if claimed.get("tracking_revision_binding") == "exact_revision" and not claimed.get(
        "tracking_revision_id"
    ):
        raise ValueError("model3d exact tracking revision identity is missing")
    for key in ("tracking_revision_id", "tracking_revision_mode", "tracking_revision_inputs_sha256"):
        if claimed.get(key) and str(claimed[key]) != actual[key]:
            raise ValueError("model3d sidecar belongs to another exact tracking revision")


class PoseEvidence(StrEnum):
    """Evidence class for a rendered model pose, never an accuracy label."""

    OBSERVED = "observed"
    TRACKER_DERIVED = "tracker_derived"
    MODEL_ONLY = "model_only"
    MISSING = "missing"


@dataclass(frozen=True, slots=True)
class CadPoseRegistration:
    """Reviewed correspondence between a visible rear edge and STEP landmarks."""

    rear_edge_lower_landmark: str
    rear_edge_upper_landmark: str
    sensor_center_landmark: str | None = None
    facing_side: str = "unknown"
    reviewed: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.rear_edge_lower_landmark.strip() or not self.rear_edge_upper_landmark.strip():
            raise ValueError("both reviewed CAD rear-edge landmarks are required")
        if self.rear_edge_lower_landmark == self.rear_edge_upper_landmark:
            raise ValueError("CAD rear-edge landmarks must be distinct")
        if self.facing_side not in {"camera_facing", "camera_away", "unknown"}:
            raise ValueError("CAD facing side must be camera_facing, camera_away, or unknown")

    def validate_asset(self, asset: HolderCadAsset) -> None:
        if not self.reviewed:
            raise ValueError("CAD pose registration must be investigator reviewed")
        if self.facing_side == "unknown":
            raise ValueError("reviewed CAD pose registration requires an explicit facing side")
        lower = np.asarray(asset.landmark(self.rear_edge_lower_landmark).point_mm)
        upper = np.asarray(asset.landmark(self.rear_edge_upper_landmark).point_mm)
        if np.linalg.norm(upper - lower) <= 1e-9:
            raise ValueError("registered CAD rear edge has zero length")
        if self.sensor_center_landmark is not None:
            asset.landmark(self.sensor_center_landmark)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rear_edge_lower_landmark": self.rear_edge_lower_landmark,
            "rear_edge_upper_landmark": self.rear_edge_upper_landmark,
            "sensor_center_landmark": self.sensor_center_landmark,
            "facing_side": self.facing_side,
            "reviewed": self.reviewed,
            "notes": self.notes,
        }


@dataclass(frozen=True, slots=True)
class Planar25DConfiguration:
    """Explicit hypotheses that remain unobservable from one tracked rear edge."""

    fixed_pitch_rad: float = 0.0
    fixed_yaw_rad: float = 0.0
    default_depth_px: float = 0.0
    image_y_down: bool = True
    mode: str = "planar_2_5d"
    # None preserves the exact historical edge-fitting behavior and hashes.
    projection_plane: str | None = None
    mapped_model_edge_mm: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    forward_back_offset_mm: float = 0.0
    reference_frame_index: int | None = None
    reference_timestamp_s: float | None = None
    reference_video_sha256: str | None = None
    rotation_offset_deg: float = 0.0
    model_snap_point: str = "centers"

    def __post_init__(self) -> None:
        values = np.asarray((self.fixed_pitch_rad, self.fixed_yaw_rad, self.default_depth_px))
        if not np.isfinite(values).all():
            raise ValueError("2.5-D pose hypotheses must be finite")
        if not np.isfinite(self.rotation_offset_deg):
            raise ValueError("alignment rotation must be finite degrees")
        if self.projection_plane is None and self.rotation_offset_deg != 0:
            raise ValueError("alignment rotation requires a selected projection plane")
        if self.model_snap_point not in {"centers", "edges"}:
            raise ValueError("model snapping point must be centers or edges")
        if self.projection_plane is None and self.model_snap_point != "centers":
            raise ValueError("edge snapping requires a selected projection plane")
        if self.mode != "planar_2_5d":
            raise ValueError("two-point video poses must remain labelled planar_2_5d")
        if not self.image_y_down:
            raise ValueError(
                "stored 2.5-D matrices must remain in upright acquisition-image pixels "
                "(x right, y down); a renderer may apply one labelled display-only y flip"
            )
        if self.projection_plane is not None:
            projection = projection_rotation(self.projection_plane)
            edge = np.asarray(self.mapped_model_edge_mm, dtype=float)
            if edge.shape != (2, 3) or not np.isfinite(edge).all():
                raise ValueError("model alignment requires finite selected CAD edge endpoints")
            if np.linalg.norm((projection @ (edge[1] - edge[0]))[:2]) <= 1e-9:
                raise ValueError("selected CAD edge is degenerate in the selected projection")
            object.__setattr__(self, "mapped_model_edge_mm", tuple(tuple(float(v) for v in p) for p in edge))
            if self.fixed_pitch_rad != 0 or self.fixed_yaw_rad != 0 or self.default_depth_px != 0:
                raise ValueError("simplified alignment requires zero additional pitch, yaw and legacy depth")
            if not np.isfinite(self.forward_back_offset_mm):
                raise ValueError("forward/back offset must be finite millimetres")
            if self.reference_frame_index is None or self.reference_frame_index < 0:
                raise ValueError("model alignment requires the first mapping frame index")
            if self.reference_timestamp_s is None or not np.isfinite(self.reference_timestamp_s):
                raise ValueError("model alignment requires the first mapping frame timestamp")
            if self.reference_video_sha256 is None or len(self.reference_video_sha256) != 64:
                raise ValueError("model alignment requires the mapping video SHA-256")
            try:
                int(self.reference_video_sha256, 16)
            except ValueError as error:
                raise ValueError("mapping video SHA-256 must be hexadecimal") from error

    def to_dict(self) -> dict[str, Any]:
        result = {
            "fixed_pitch_rad": self.fixed_pitch_rad,
            "fixed_yaw_rad": self.fixed_yaw_rad,
            "default_depth_px": self.default_depth_px,
            "image_y_down": self.image_y_down,
            "mode": self.mode,
        }
        if self.projection_plane is not None:
            result.update({
                "projection_plane": self.projection_plane,
                "mapped_model_edge_mm": self.mapped_model_edge_mm,
                "forward_back_offset_mm": self.forward_back_offset_mm,
                "reference_frame_index": self.reference_frame_index,
                "reference_timestamp_s": self.reference_timestamp_s,
                "reference_video_sha256": self.reference_video_sha256,
            })
            # Missing means zero: retain hashes of existing simplified sidecars.
            if self.rotation_offset_deg != 0:
                result["rotation_offset_deg"] = self.rotation_offset_deg
            # Older sidecars implicitly use sensor-centre snapping; preserve their hashes.
            if self.model_snap_point != "centers":
                result["model_snap_point"] = self.model_snap_point
        return result


def _freeze_mapping(value: Mapping[str, str]) -> Mapping[str, str]:
    return MappingProxyType({str(key): str(item) for key, item in value.items()})


@dataclass(frozen=True, slots=True, eq=False)
class VideoDrivenModelPoseSeries:
    """A separate diagnostic transform series; primary observations stay untouched."""

    sensor_ids: tuple[str, ...]
    frame_indices: IntArray
    presentation_pts: IntArray
    timestamps_s: FloatArray
    presentation_time_base_s: float
    presentation_start_pts: int
    model_matrices: FloatArray
    projected_edge_endpoints_xy: FloatArray
    translation_xy_px: FloatArray
    in_plane_orientation_rad: FloatArray
    apparent_scale_px_per_mm: FloatArray
    pose_available: BoolArray
    measurement_valid: BoolArray
    model_only: BoolArray
    evidence: StringArray
    source_video_sha256: str
    tracking_result_sha256: str
    cad_asset_sha256: str
    registration: CadPoseRegistration
    configuration: Planar25DConfiguration
    component_provenance: Mapping[str, str]
    schema_version: str = _POSE_SCHEMA_VERSION
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sensor_ids = tuple(str(item) for item in self.sensor_ids)
        if not sensor_ids or len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("model-pose series requires unique sensor identifiers")
        indices = _readonly(self.frame_indices, dtype=np.int64, ndim=1, label="frame indices")
        presentation_pts = _readonly(
            self.presentation_pts,
            dtype=np.int64,
            ndim=1,
            label="presentation PTS",
        )
        timestamps = _readonly(self.timestamps_s, dtype=np.float64, ndim=1, label="timestamps")
        matrices = _readonly(self.model_matrices, dtype=np.float64, ndim=4, label="model matrices")
        edges = _readonly(
            self.projected_edge_endpoints_xy,
            dtype=np.float64,
            ndim=4,
            label="projected rear edges",
        )
        translations = _readonly(
            self.translation_xy_px,
            dtype=np.float64,
            ndim=3,
            label="translation",
        )
        orientations = _readonly(
            self.in_plane_orientation_rad,
            dtype=np.float64,
            ndim=2,
            label="orientation",
        )
        scales = _readonly(
            self.apparent_scale_px_per_mm,
            dtype=np.float64,
            ndim=2,
            label="apparent scale",
        )
        available = _readonly(self.pose_available, dtype=np.bool_, ndim=2, label="pose availability")
        measured = _readonly(
            self.measurement_valid,
            dtype=np.bool_,
            ndim=2,
            label="measurement validity",
        )
        model_only = _readonly(self.model_only, dtype=np.bool_, ndim=2, label="model-only flag")
        evidence = _readonly(self.evidence, dtype=np.str_, ndim=2, label="pose evidence")
        expected = (len(indices), len(sensor_ids))
        if not len(indices) or timestamps.shape != indices.shape or presentation_pts.shape != indices.shape:
            raise ValueError("model-pose frames, integer PTS and timestamps must be non-empty and aligned")
        if np.any(indices < 0) or (len(indices) > 1 and np.any(np.diff(indices) <= 0)):
            raise ValueError("model-pose frame indices must be strictly increasing")
        if len(presentation_pts) > 1 and np.any(np.diff(presentation_pts) <= 0):
            raise ValueError("model-pose presentation PTS must be strictly increasing")
        if not np.isfinite(timestamps).all() or (len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0)):
            raise ValueError("model-pose timestamps must be finite and strictly increasing")
        time_base = float(self.presentation_time_base_s)
        start_pts = int(self.presentation_start_pts)
        if not np.isfinite(time_base) or time_base <= 0.0:
            raise ValueError("model-pose presentation time base must be positive and finite")
        expected_timestamps = (presentation_pts - start_pts).astype(np.float64) * time_base
        if not np.allclose(timestamps, expected_timestamps, rtol=1.0e-9, atol=1.0e-12):
            raise ValueError("model-pose timestamps do not match integer PTS and time base")
        if matrices.shape != (*expected, 4, 4):
            raise ValueError(f"model matrices must have shape {(*expected, 4, 4)}")
        if edges.shape != (*expected, 2, 2):
            raise ValueError(f"projected rear edges must have shape {(*expected, 2, 2)}")
        if translations.shape != (*expected, 2):
            raise ValueError(f"translation must have shape {(*expected, 2)}")
        for label, value in (
            ("orientation", orientations),
            ("scale", scales),
            ("pose availability", available),
            ("measurement validity", measured),
            ("model-only flag", model_only),
            ("evidence", evidence),
        ):
            if value.shape != expected:
                raise ValueError(f"{label} must have shape {expected}")
        if np.any(measured & model_only):
            raise ValueError("a model-only pose cannot be a measured video pose")
        if np.any(measured & ~available) or np.any(model_only & ~available):
            raise ValueError("measured and model-only evidence require an available pose")
        expected_available = measured | model_only
        if np.any(available != expected_available):
            raise ValueError("available poses must be exactly measured or explicitly model-only")
        allowed_evidence = {item.value for item in PoseEvidence}
        if any(str(item) not in allowed_evidence for item in evidence.ravel()):
            raise ValueError("pose evidence contains an unsupported class")
        if np.any((evidence == PoseEvidence.MODEL_ONLY.value) != model_only):
            raise ValueError("model-only evidence and flags must agree")
        if np.any((evidence == PoseEvidence.MISSING.value) != ~available):
            raise ValueError("unavailable poses must remain explicitly missing")
        measurement_classes = np.isin(
            evidence,
            (PoseEvidence.OBSERVED.value, PoseEvidence.TRACKER_DERIVED.value),
        )
        if np.any(measurement_classes != measured):
            raise ValueError("measured pose flags and evidence classes must agree")
        if not np.isfinite(matrices[available]).all():
            raise ValueError("available model matrices must be finite")
        if not np.isfinite(edges[available]).all() or not np.isfinite(translations[available]).all():
            raise ValueError("available projected geometry must be finite")
        if not np.isfinite(orientations[available]).all() or not np.isfinite(scales[available]).all():
            raise ValueError("available orientations and scales must be finite")
        if np.any(scales[available] <= 0.0):
            raise ValueError("available apparent scales must be positive")
        if (
            np.isfinite(matrices[~available]).any()
            or np.isfinite(edges[~available]).any()
            or np.isfinite(translations[~available]).any()
            or np.isfinite(orientations[~available]).any()
            or np.isfinite(scales[~available]).any()
        ):
            raise ValueError("missing model poses must not contain invented numeric continuations")
        for label, value in (
            ("source-video SHA-256", self.source_video_sha256),
            ("tracking-result SHA-256", self.tracking_result_sha256),
            ("CAD-asset SHA-256", self.cad_asset_sha256),
        ):
            if len(value) != 64:
                raise ValueError(f"{label} must contain 64 hexadecimal characters")
            int(value, 16)
        object.__setattr__(self, "sensor_ids", sensor_ids)
        for name, value in (
            ("frame_indices", indices),
            ("presentation_pts", presentation_pts),
            ("timestamps_s", timestamps),
            ("model_matrices", matrices),
            ("projected_edge_endpoints_xy", edges),
            ("translation_xy_px", translations),
            ("in_plane_orientation_rad", orientations),
            ("apparent_scale_px_per_mm", scales),
            ("pose_available", available),
            ("measurement_valid", measured),
            ("model_only", model_only),
            ("evidence", evidence),
        ):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "component_provenance", _freeze_mapping(self.component_provenance))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))
        object.__setattr__(self, "presentation_time_base_s", time_base)
        object.__setattr__(self, "presentation_start_pts", start_pts)

    @property
    def pose_series_sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.schema_version.encode("utf-8"))
        digest.update(self.source_video_sha256.encode("ascii"))
        digest.update(self.tracking_result_sha256.encode("ascii"))
        digest.update(self.cad_asset_sha256.encode("ascii"))
        digest.update(b"\0".join(item.encode("utf-8") for item in self.sensor_ids))
        for array, dtype in (
            (self.frame_indices, "<i8"),
            (self.presentation_pts, "<i8"),
            (self.timestamps_s, "<f8"),
            (self.model_matrices, "<f8"),
            (self.projected_edge_endpoints_xy, "<f8"),
            (self.translation_xy_px, "<f8"),
            (self.in_plane_orientation_rad, "<f8"),
            (self.apparent_scale_px_per_mm, "<f8"),
            (self.pose_available, np.bool_),
            (self.measurement_valid, np.bool_),
            (self.model_only, np.bool_),
        ):
            _sha_array(digest, array, dtype=dtype)
        digest.update("\0".join(self.evidence.ravel().tolist()).encode("utf-8"))
        digest.update(_canonical_json(self.registration.to_dict()).encode("utf-8"))
        digest.update(_canonical_json(self.configuration.to_dict()).encode("utf-8"))
        digest.update(np.asarray((self.presentation_time_base_s,), dtype="<f8").tobytes())
        digest.update(np.asarray((self.presentation_start_pts,), dtype="<i8").tobytes())
        digest.update(_canonical_json(dict(self.component_provenance)).encode("utf-8"))
        digest.update(_canonical_json(dict(self.metadata)).encode("utf-8"))
        return digest.hexdigest()

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        output: dict[str, Any] = {
            "schema_version": self.schema_version,
            "pose_series_sha256": self.pose_series_sha256,
            "tracking_result_sha256": self.tracking_result_sha256,
            "source_video_sha256": self.source_video_sha256,
            "cad_asset_sha256": self.cad_asset_sha256,
            "sensor_ids": list(self.sensor_ids),
            "presentation_time_base_s": self.presentation_time_base_s,
            "presentation_start_pts": self.presentation_start_pts,
            "registration": self.registration.to_dict(),
            "configuration": self.configuration.to_dict(),
            "component_provenance": dict(self.component_provenance),
            "metadata": dict(self.metadata),
            "frame_count": len(self.frame_indices),
        }
        if include_arrays:
            output.update(
                {
                    "frame_indices": self.frame_indices.tolist(),
                    "presentation_pts": self.presentation_pts.tolist(),
                    "timestamps_s": self.timestamps_s.tolist(),
                    "model_matrices": self.model_matrices.tolist(),
                    "projected_edge_endpoints_xy": self.projected_edge_endpoints_xy.tolist(),
                    "translation_xy_px": self.translation_xy_px.tolist(),
                    "in_plane_orientation_rad": self.in_plane_orientation_rad.tolist(),
                    "apparent_scale_px_per_mm": self.apparent_scale_px_per_mm.tolist(),
                    "pose_available": self.pose_available.tolist(),
                    "measurement_valid": self.measurement_valid.tolist(),
                    "model_only": self.model_only.tolist(),
                    "evidence": self.evidence.tolist(),
                }
            )
        return output


def _rotation_x(angle: float) -> FloatArray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray(((1.0, 0.0, 0.0), (0.0, cosine, -sine), (0.0, sine, cosine)))


def _rotation_y(angle: float) -> FloatArray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray(((cosine, 0.0, sine), (0.0, 1.0, 0.0), (-sine, 0.0, cosine)))


def _rotation_z(angle: float) -> FloatArray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray(((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)))


def _observation_evidence(result: TrackingResult, frame: int, sensor: int) -> PoseEvidence:
    if not result.valid[frame, sensor]:
        return PoseEvidence.MISSING
    source = "" if result.observation_source is None else str(result.observation_source[frame, sensor])
    source = source.strip().lower()
    direct_sources = {
        "manual",
        "manual_reviewed",
        "reviewed",
        "reviewed_keyframe",
        "investigator_reviewed_initial_keyframe",
    }
    if source in direct_sources:
        return PoseEvidence.OBSERVED
    return PoseEvidence.TRACKER_DERIVED


def build_video_driven_pose_series(
    tracking: TrackingResult,
    asset: HolderCadAsset,
    registration: CadPoseRegistration,
    *,
    source_video_sha256: str,
    presentation_pts: NDArray[np.int64] | tuple[int, ...] | list[int],
    presentation_time_base_s: float,
    presentation_start_pts: int,
    configuration: Planar25DConfiguration | None = None,
    previous: VideoDrivenModelPoseSeries | None = None,
) -> VideoDrivenModelPoseSeries:
    """Fit STEP geometry to each valid video rear edge without filling gaps."""

    asset.verify_source()
    source_video_sha256 = source_video_sha256.strip().lower()
    if len(source_video_sha256) != 64:
        raise ValueError("source-video SHA-256 must contain 64 hexadecimal characters")
    try:
        int(source_video_sha256, 16)
    except ValueError as error:
        raise ValueError("source-video SHA-256 must be hexadecimal") from error
    registration.validate_asset(asset)
    configuration = Planar25DConfiguration() if configuration is None else configuration
    simplified = configuration.projection_plane is not None
    if simplified:
        if configuration.reference_video_sha256 != source_video_sha256:
            raise ValueError("model alignment mapping-frame video differs from the selected tracking video")
        if tracking.profile.reference_edge_length_px is None:
            raise ValueError(
                "model alignment requires the saved common reference edge and metric holder height"
            )
        if registration.sensor_center_landmark is None:
            raise ValueError("model alignment requires a reviewed CAD sensor-centre landmark")
        sensor_cad = np.asarray(asset.landmark(registration.sensor_center_landmark).point_mm)
        fixed_scale = tracking.profile.reference_edge_length_px / tracking.profile.edge_height_mm
    source_pts = np.asarray(presentation_pts, dtype=np.int64)
    if source_pts.shape != tracking.frame_indices.shape:
        raise ValueError("model pose requires one integer presentation PTS per tracked frame")
    if len(source_pts) > 1 and np.any(np.diff(source_pts) <= 0):
        raise ValueError("model pose presentation PTS must be strictly increasing")
    expected_timestamps = (
        source_pts - int(presentation_start_pts)
    ).astype(np.float64) * float(presentation_time_base_s)
    if not np.allclose(tracking.timestamps_s, expected_timestamps, rtol=1.0e-9, atol=1.0e-12):
        raise ValueError("tracking timestamps do not match the supplied source PTS timeline")
    lower_cad = np.asarray(asset.landmark(registration.rear_edge_lower_landmark).point_mm)
    upper_cad = np.asarray(asset.landmark(registration.rear_edge_upper_landmark).point_mm)
    if simplified:
        lower_cad, upper_cad = np.asarray(configuration.mapped_model_edge_mm, dtype=float)
    native_axes = np.column_stack(
        (
            np.asarray(asset.model_frame.x_axis, dtype=np.float64),
            np.asarray(asset.model_frame.y_axis, dtype=np.float64),
            np.asarray(asset.model_frame.z_axis, dtype=np.float64),
        )
    )
    native_to_model = native_axes.T
    # Acquisition-camera +Z points away from the camera.  A camera-facing
    # declared model +Z therefore uses the explicit 180-degree ambiguity branch
    # around the model cranial (+Y) axis, which preserves the mapped rear edge.
    facing_rotation = (
        _rotation_y(np.pi)
        if registration.facing_side == "camera_facing"
        else np.eye(3, dtype=np.float64)
    )
    hypothesis_rotation = (
        _rotation_y(configuration.fixed_yaw_rad)
        @ _rotation_x(configuration.fixed_pitch_rad)
        @ facing_rotation
    )
    cad_to_hypothesis = hypothesis_rotation @ native_to_model
    if simplified:
        cad_to_hypothesis = projection_rotation(configuration.projection_plane)
    tilted_edge = cad_to_hypothesis @ (upper_cad - lower_cad)
    projected_cad_length = float(np.linalg.norm(tilted_edge[:2]))
    if projected_cad_length <= 1e-9:
        raise ValueError("configured CAD rear edge has a degenerate acquisition-camera projection")
    frame_count, holder_count = tracking.valid.shape
    shape = (frame_count, holder_count)
    matrices = np.full((*shape, 4, 4), np.nan, dtype=np.float64)
    projected_edges = np.full((*shape, 2, 2), np.nan, dtype=np.float64)
    translations = np.full((*shape, 2), np.nan, dtype=np.float64)
    orientations = np.full(shape, np.nan, dtype=np.float64)
    scales = np.full(shape, np.nan, dtype=np.float64)
    available = tracking.valid.copy()
    measured = tracking.valid.copy()
    model_only = np.zeros(shape, dtype=np.bool_)
    evidence = np.full(shape, PoseEvidence.MISSING.value, dtype="<U16")
    from .incremental import POSE_ARRAYS, pose_input_keys, previous_pose_cells

    input_keys = pose_input_keys(tracking, asset, registration, configuration,
                                 source_video_sha256, source_pts,
                                 float(presentation_time_base_s), int(presentation_start_pts))
    prior_cells = previous_pose_cells(previous)
    outputs = (matrices, projected_edges, translations, orientations, scales,
               available, measured, model_only, evidence)
    for frame_index in range(frame_count):
        for sensor_index in range(holder_count):
            prior = prior_cells.get(input_keys[frame_index][sensor_index])
            if prior is not None:
                for output, name in zip(outputs, POSE_ARRAYS, strict=True):
                    output[frame_index, sensor_index] = getattr(previous, name)[prior]
                continue
            evidence[frame_index, sensor_index] = _observation_evidence(
                tracking,
                frame_index,
                sensor_index,
            ).value
            if not tracking.valid[frame_index, sensor_index]:
                continue
            observed_lower = tracking.endpoints_xy[frame_index, sensor_index, 0]
            observed_upper = tracking.endpoints_xy[frame_index, sensor_index, 1]
            observed_edge = observed_upper - observed_lower
            observed_length = float(np.linalg.norm(observed_edge))
            observed_angle = float(np.arctan2(observed_edge[1], observed_edge[0]))
            cad_angle = float(np.arctan2(tilted_edge[1], tilted_edge[0]))
            in_plane = observed_angle - cad_angle
            scale = float(tracking.profile.centre_scale_length(observed_length)) / projected_cad_length
            rotation = _rotation_z(in_plane) @ cad_to_hypothesis
            linear = scale * rotation
            image_anchor = observed_lower
            cad_anchor = lower_cad
            if tracking.profile.reference_edge_length_px is not None:
                image_anchor = (observed_lower + observed_upper) * .5
                cad_anchor = (lower_cad + upper_cad) * .5
            translation = (
                np.asarray(
                    (
                        image_anchor[0],
                        image_anchor[1],
                        configuration.default_depth_px,
                    )
                )
                - linear @ cad_anchor
            )
            matrix = np.eye(4, dtype=np.float64)
            matrix[:3, :3] = linear
            matrix[:3, 3] = translation
            if simplified:
                matrix = planar_alignment_matrix(
                    tracking.centers_xy[frame_index, sensor_index],
                    tracking.endpoints_xy[frame_index, sensor_index],
                    sensor_cad,
                    configuration,
                    fixed_scale,
                )
                linear = matrix[:3, :3]
                translation = matrix[:3, 3]
                scale = fixed_scale
            projected_lower = (linear @ lower_cad + translation)[:2]
            projected_upper = (linear @ upper_cad + translation)[:2]
            matrices[frame_index, sensor_index] = matrix
            projected_edges[frame_index, sensor_index] = (
                projected_lower,
                projected_upper,
            )
            translations[frame_index, sensor_index] = tracking.centers_xy[
                frame_index,
                sensor_index,
            ]
            orientations[frame_index, sensor_index] = observed_angle
            scales[frame_index, sensor_index] = scale
    driving_edges = tracking.endpoints_xy[measured]
    if tracking.profile.reference_edge_length_px is not None:
        midpoints = driving_edges.mean(axis=1, keepdims=True)
        lengths = np.linalg.norm(driving_edges[:, 1] - driving_edges[:, 0], axis=1)
        driving_edges = midpoints + (driving_edges - midpoints) * (
            tracking.profile.reference_edge_length_px / lengths
        )[:, None, None]
    if not simplified and not np.allclose(
        projected_edges[measured],
        driving_edges,
        rtol=0.0,
        atol=1e-7,
    ):
        raise RuntimeError("2.5-D CAD registration failed to reproduce its driving rear edge")
    return VideoDrivenModelPoseSeries(
        sensor_ids=tracking.sensor_ids,
        frame_indices=tracking.frame_indices,
        presentation_pts=source_pts,
        timestamps_s=tracking.timestamps_s,
        presentation_time_base_s=float(presentation_time_base_s),
        presentation_start_pts=int(presentation_start_pts),
        model_matrices=matrices,
        projected_edge_endpoints_xy=projected_edges,
        translation_xy_px=translations,
        in_plane_orientation_rad=orientations,
        apparent_scale_px_per_mm=scales,
        pose_available=available,
        measurement_valid=measured,
        model_only=model_only,
        evidence=evidence,
        source_video_sha256=source_video_sha256,
        tracking_result_sha256=tracking_result_sha256(tracking),
        cad_asset_sha256=asset.asset_sha256,
        registration=registration,
        configuration=configuration,
        component_provenance={
            "translation_xy": "tracking_result.centers_xy",
            "in_plane_rotation": "tracking_result.endpoints_xy",
            "apparent_scale": (
                "single_common_reference_edge_px / measured_holder_height_mm; never local edge length"
                if simplified else
                "single_common_reference_edge + reviewed_cad_rear_edge; local segment midpoint/direction"
                if tracking.profile.reference_edge_length_px is not None else
                "tracking_result.endpoints_xy + reviewed_cad_rear_edge"
            ),
            "depth": "configured_unobserved_hypothesis",
            "pitch": "configured_unobserved_hypothesis",
            "yaw": "configured_unobserved_hypothesis",
            "cad_model_frame": "investigator_reviewed_axis_mapping",
            "facing_side": "investigator_reviewed_two_point_pose_ambiguity_branch",
            "cad_geometry": "hash_bound_step_asset",
            "scientific_role": "diagnostic_sidecar_no_write_back",
            **({
                "registration_anchor": (
                    "selected_cad_edge_midpoint_to_tracking_result.endpoints_xy_midpoint"
                    if configuration.model_snap_point == "edges"
                    else "reviewed_cad_sensor_center_to_tracking_result.centers_xy"
                ),
                "depth": "signed_forward_back_mm_along_selected_projection_normal_unobserved",
                "pitch": "assumed_zero",
                "yaw": "assumed_zero",
                "cad_model_frame": "selected_CAD_native_projection_plane",
                "facing_side": "selected_projection_right_handed_axes_no_additional_facing_rotation",
            } if simplified else {}),
            **({
                "model_registration_rotation": (
                    "user_configured_in_plane_offset_clockwise_about_edge_midpoint"
                    if configuration.model_snap_point == "edges"
                    else "user_configured_in_plane_offset_clockwise_about_sensor_center"
                ),
            } if configuration.rotation_offset_deg != 0 else {}),
        },
        metadata={
            "incremental_pose_keys": json.dumps(input_keys, separators=(",", ":")),
            **tracking_revision_provenance(tracking),
            "coordinate_space": "upright_acquisition_image_pixels_x_right_y_down_with_assumed_z",
            "matrix_direction": "cad_native_mm_to_upright_acquisition_image_pixel_world",
            "camera_depth_axis": "+z_away_from_camera",
            "camera_facing_branch": "declared_model_plus_z_toward_camera_via_pi_about_model_y",
            "renderer_axis_policy": "apply_at_most_one_display_only_y_flip_for_y_up_renderers",
            "translation_xy_field_semantics": (
                "tracked_sensing_center_xy_px_not_homogeneous_matrix_translation"
            ),
            "homogeneous_translation_semantics": "model_matrices[...,0:3,3]",
            "missingness_policy": "preserved_no_fill",
            "model_correction_policy": "prohibited",
            **({
                "model_snap_point": "edges",
                "depth_anchor": "selected_cad_edge_midpoint",
            } if configuration.model_snap_point == "edges" else {}),
            **({
                "rotation_offset_deg": str(configuration.rotation_offset_deg),
                "rotation_offset_policy": "clockwise_in_acquisition_image_after_edge_alignment",
                "in_plane_orientation_field_semantics": "tracked_edge_angle_excludes_registration_offset",
            } if configuration.rotation_offset_deg != 0 else {}),
            "metric_view_policy": "any_s8_relative_mm_view_is_holder_scaled_model_derived",
            **({
                "model_interpretation": "planar_video_driven_model_not_measured_3d_motion",
                "projection_plane": configuration.projection_plane,
                "camera_facing_branch": "selected_projection_axes_no_additional_facing_rotation",
                "depth_interpretation": (
                    "positive_away_from_acquisition_camera_not_observable_from_orthographic_contour"
                ),
                "mapping_reference_frame_index": str(configuration.reference_frame_index),
                "mapping_reference_timestamp_s": str(configuration.reference_timestamp_s),
                "mapping_reference_video_sha256": str(configuration.reference_video_sha256),
                "common_reference_edge_length_px": str(tracking.profile.reference_edge_length_px),
                "measured_holder_height_mm": str(tracking.profile.edge_height_mm),
            } if simplified else {}),
        },
    )
