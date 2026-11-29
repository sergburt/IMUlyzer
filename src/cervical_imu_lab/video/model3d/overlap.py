"""Acquisition-camera projected overlap and separate model-consistency evidence."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType, SimpleNamespace
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from .alignment import projection_rotation
from .assets import HolderMesh
from .poses import PoseEvidence, VideoDrivenModelPoseSeries

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]
StringArray = NDArray[np.str_]

_OVERLAP_SCHEMA_VERSION = "model-overlap-report-v1"


def _readonly(value: Any, *, dtype: Any, ndim: int, label: str) -> NDArray[Any]:
    output = np.asarray(value, dtype=dtype).copy()
    if output.ndim != ndim:
        raise ValueError(f"{label} must have {ndim} dimensions")
    output.setflags(write=False)
    return output


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _frame_weights(timestamps_s: FloatArray) -> FloatArray:
    if len(timestamps_s) == 1:
        return np.zeros(1, dtype=np.float64)
    weights = np.empty(len(timestamps_s), dtype=np.float64)
    differences = np.diff(timestamps_s)
    weights[0] = differences[0] * 0.5
    weights[-1] = differences[-1] * 0.5
    if len(timestamps_s) > 2:
        weights[1:-1] = (differences[:-1] + differences[1:]) * 0.5
    return weights


class OverlapStatus(StrEnum):
    CLEAR = "clear"
    NEAR_OVERLAP = "near_overlap"
    PROJECTED_OVERLAP_ORDER_UNKNOWN = "projected_overlap_order_unknown"
    HIGH_SUSCEPTIBILITY_ORDER_UNKNOWN = "high_susceptibility_order_unknown"
    MODEL_ONLY_INDETERMINATE = "model_only_indeterminate"
    MISSING = "missing"
    RASTER_LIMIT_INDETERMINATE = "raster_limit_indeterminate"


class ModelConsistencyState(StrEnum):
    NO_BROAD_PHASE_INTERSECTION = "no_broad_phase_intersection"
    AABB_CANDIDATE_NOT_CONFIRMED = "aabb_candidate_not_confirmed"
    NOT_EVALUATED_MISSING = "not_evaluated_missing"


@dataclass(frozen=True, slots=True)
class OverlapThresholds:
    """Provisional diagnostic bands; not accuracy or validated probability."""

    near_boundary_separation_px: float = 5.0
    high_covered_edge_fraction: float = 0.25
    minimum_measured_pair_coverage: float = 0.8
    susceptible_trial_fraction: float = 0.1
    raster_supersampling: int = 2
    maximum_raster_pixels: int = 16_000_000
    validation_state: str = "provisional_unvalidated"

    def __post_init__(self) -> None:
        floats = np.asarray(
            (
                self.near_boundary_separation_px,
                self.high_covered_edge_fraction,
                self.minimum_measured_pair_coverage,
                self.susceptible_trial_fraction,
            )
        )
        if not np.isfinite(floats).all() or np.any(floats < 0.0):
            raise ValueError("overlap thresholds must be finite and non-negative")
        if self.near_boundary_separation_px <= 0.0:
            raise ValueError("near-overlap separation must be positive")
        if not 0.0 < self.high_covered_edge_fraction <= 1.0:
            raise ValueError("high covered-edge threshold must be in (0, 1]")
        if not 0.0 < self.minimum_measured_pair_coverage <= 1.0:
            raise ValueError("minimum measured-pair coverage must be in (0, 1]")
        if not 0.0 <= self.susceptible_trial_fraction <= 1.0:
            raise ValueError("susceptible-trial fraction must be in [0, 1]")
        if self.raster_supersampling < 1 or self.maximum_raster_pixels < 1:
            raise ValueError("raster controls must be positive integers")
        if self.validation_state not in {"provisional_unvalidated", "validated_frozen"}:
            raise ValueError("overlap threshold validation state is unsupported")

    def to_dict(self) -> dict[str, Any]:
        return {
            "near_boundary_separation_px": self.near_boundary_separation_px,
            "high_covered_edge_fraction": self.high_covered_edge_fraction,
            "minimum_measured_pair_coverage": self.minimum_measured_pair_coverage,
            "susceptible_trial_fraction": self.susceptible_trial_fraction,
            "raster_supersampling": self.raster_supersampling,
            "maximum_raster_pixels": self.maximum_raster_pixels,
            "validation_state": self.validation_state,
        }


@dataclass(frozen=True, slots=True)
class OverlapSensitivityConfiguration:
    """Deterministic sensitivity envelope, explicitly not a calibrated probability."""

    enabled: bool = False
    endpoint_sigma_px: float = 1.0
    cad_landmark_tolerance_mm: float = 0.25
    pitch_envelope_rad: float = np.deg2rad(5.0)
    yaw_envelope_rad: float = np.deg2rad(5.0)
    sample_count: int = 64
    seed: int = 20260829
    lower_quantile: float = 0.025
    upper_quantile: float = 0.975
    interpretation: str = "deterministic_sensitivity_not_probability"

    def __post_init__(self) -> None:
        values = np.asarray(
            (
                self.endpoint_sigma_px,
                self.cad_landmark_tolerance_mm,
                self.pitch_envelope_rad,
                self.yaw_envelope_rad,
            )
        )
        if not np.isfinite(values).all() or np.any(values < 0.0):
            raise ValueError("overlap sensitivity magnitudes must be finite and non-negative")
        if self.sample_count < 1:
            raise ValueError("overlap sensitivity requires at least one deterministic sample")
        if not 0.0 <= self.lower_quantile < self.upper_quantile <= 1.0:
            raise ValueError("overlap sensitivity quantiles must be ordered inside [0, 1]")
        if self.interpretation != "deterministic_sensitivity_not_probability":
            raise ValueError("overlap sensitivity must not be represented as probability")

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "endpoint_sigma_px": self.endpoint_sigma_px,
            "cad_landmark_tolerance_mm": self.cad_landmark_tolerance_mm,
            "pitch_envelope_rad": self.pitch_envelope_rad,
            "yaw_envelope_rad": self.yaw_envelope_rad,
            "sample_count": self.sample_count,
            "seed": self.seed,
            "lower_quantile": self.lower_quantile,
            "upper_quantile": self.upper_quantile,
            "interpretation": self.interpretation,
        }


@dataclass(frozen=True, slots=True)
class ModelOverlapEvent:
    sensor_a: str
    sensor_b: str
    start_frame_index: int
    end_frame_index: int
    start_pts_s: float
    end_pts_s: float
    duration_s: float
    sample_count: int
    maximum_covered_edge_fraction: float
    maximum_silhouette_iou: float
    evidence_class: str
    depth_order: str = "unknown_2_5d"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_a": self.sensor_a,
            "sensor_b": self.sensor_b,
            "start_frame_index": self.start_frame_index,
            "end_frame_index": self.end_frame_index,
            "start_pts_s": self.start_pts_s,
            "end_pts_s": self.end_pts_s,
            "duration_s": self.duration_s,
            "sample_count": self.sample_count,
            "maximum_covered_edge_fraction": self.maximum_covered_edge_fraction,
            "maximum_silhouette_iou": self.maximum_silhouette_iou,
            "evidence_class": self.evidence_class,
            "depth_order": self.depth_order,
        }


@dataclass(frozen=True, slots=True)
class ModelOverlapTrialSummary:
    sensor_a: str
    sensor_b: str
    total_selected_frames: int
    measured_pair_frames: int
    model_only_pair_frames: int
    missing_pair_frames: int
    near_overlap_frames: int
    projected_overlap_frames: int
    measured_pair_coverage_fraction: float
    susceptible_fraction_of_measured: float | None
    overlap_duration_s: float
    longest_event_duration_s: float
    classification: str
    threshold_validation_state: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sensor_a": self.sensor_a,
            "sensor_b": self.sensor_b,
            "total_selected_frames": self.total_selected_frames,
            "measured_pair_frames": self.measured_pair_frames,
            "model_only_pair_frames": self.model_only_pair_frames,
            "missing_pair_frames": self.missing_pair_frames,
            "near_overlap_frames": self.near_overlap_frames,
            "projected_overlap_frames": self.projected_overlap_frames,
            "measured_pair_coverage_fraction": self.measured_pair_coverage_fraction,
            "susceptible_fraction_of_measured": self.susceptible_fraction_of_measured,
            "overlap_duration_s": self.overlap_duration_s,
            "longest_event_duration_s": self.longest_event_duration_s,
            "classification": self.classification,
            "threshold_validation_state": self.threshold_validation_state,
        }


@dataclass(frozen=True, slots=True, eq=False)
class ModelOverlapReport:
    """Diagnostic projection report with no path back to primary trajectories."""

    sensor_pairs: tuple[tuple[str, str], ...]
    frame_indices: IntArray
    timestamps_s: FloatArray
    pair_available: BoolArray
    measured_pair: BoolArray
    model_only_pair: BoolArray
    evidence_class: StringArray
    status: StringArray
    silhouette_area_a_px2: FloatArray
    silhouette_area_b_px2: FloatArray
    intersection_area_px2: FloatArray
    covered_fraction_a: FloatArray
    covered_fraction_b: FloatArray
    silhouette_iou: FloatArray
    boundary_separation_px: FloatArray
    covered_edge_fraction_a: FloatArray
    covered_edge_fraction_b: FloatArray
    sensitivity_covered_edge_low: FloatArray
    sensitivity_covered_edge_high: FloatArray
    sensitivity_classification: StringArray
    model_consistency_state: StringArray
    events: tuple[ModelOverlapEvent, ...]
    trial_summaries: tuple[ModelOverlapTrialSummary, ...]
    pose_series_sha256: str
    mesh_sha256: str
    thresholds: OverlapThresholds
    sensitivity_configuration: OverlapSensitivityConfiguration = field(
        default_factory=OverlapSensitivityConfiguration
    )
    acquisition_image_size_px: tuple[int, int] | None = None
    schema_version: str = _OVERLAP_SCHEMA_VERSION
    metadata: dict[str, str] = field(default_factory=dict)
    projected_overlap_depth_mm: FloatArray | None = None

    def __post_init__(self) -> None:
        pairs = tuple((str(a), str(b)) for a, b in self.sensor_pairs)
        if not pairs or len(pairs) != len(set(pairs)) or any(a == b for a, b in pairs):
            raise ValueError("overlap report requires unique holder pairs")
        indices = _readonly(self.frame_indices, dtype=np.int64, ndim=1, label="frame indices")
        timestamps = _readonly(self.timestamps_s, dtype=np.float64, ndim=1, label="timestamps")
        expected = (len(indices), len(pairs))
        if self.projected_overlap_depth_mm is not None:
            depth = _readonly(
                self.projected_overlap_depth_mm, dtype=np.float64, ndim=2,
                label="projected overlap depth",
            )
            if depth.shape != expected or np.isinf(depth).any() or np.any(depth < 0):
                raise ValueError("projected overlap depth must be nonnegative mm or unavailable")
            if np.isfinite(depth[~np.asarray(self.measured_pair, dtype=bool)]).any():
                raise ValueError("projected depth requires measured pair observations")
            object.__setattr__(self, "projected_overlap_depth_mm", depth)
        arrays: dict[str, NDArray[Any]] = {}
        for name in ("pair_available", "measured_pair", "model_only_pair"):
            arrays[name] = _readonly(getattr(self, name), dtype=np.bool_, ndim=2, label=name)
        for name in (
            "evidence_class",
            "status",
            "sensitivity_classification",
            "model_consistency_state",
        ):
            arrays[name] = _readonly(getattr(self, name), dtype=np.str_, ndim=2, label=name)
        for name in (
            "silhouette_area_a_px2",
            "silhouette_area_b_px2",
            "intersection_area_px2",
            "covered_fraction_a",
            "covered_fraction_b",
            "silhouette_iou",
            "boundary_separation_px",
            "covered_edge_fraction_a",
            "covered_edge_fraction_b",
            "sensitivity_covered_edge_low",
            "sensitivity_covered_edge_high",
        ):
            arrays[name] = _readonly(getattr(self, name), dtype=np.float64, ndim=2, label=name)
        if timestamps.shape != indices.shape or not len(indices):
            raise ValueError("overlap report frames and timestamps must align")
        for name, value in arrays.items():
            if value.shape != expected:
                raise ValueError(f"{name} must have shape {expected}")
        if np.any(arrays["measured_pair"] & arrays["model_only_pair"]):
            raise ValueError("overlap evidence cannot be measured and model-only")
        if np.any(arrays["pair_available"] != (arrays["measured_pair"] | arrays["model_only_pair"])):
            raise ValueError("pair availability must preserve measured/model-only separation")
        numeric_names = (
            "silhouette_area_a_px2",
            "silhouette_area_b_px2",
            "intersection_area_px2",
            "covered_fraction_a",
            "covered_fraction_b",
            "silhouette_iou",
            "boundary_separation_px",
            "covered_edge_fraction_a",
            "covered_edge_fraction_b",
            "sensitivity_covered_edge_low",
            "sensitivity_covered_edge_high",
        )
        unavailable = ~arrays["pair_available"]
        if any(np.isfinite(arrays[name][unavailable]).any() for name in numeric_names):
            raise ValueError("unavailable holder pairs must not contain invented overlap metrics")
        if len(self.pose_series_sha256) != 64 or len(self.mesh_sha256) != 64:
            raise ValueError("overlap report inputs must be SHA-256 bound")
        int(self.pose_series_sha256, 16)
        int(self.mesh_sha256, 16)
        if self.acquisition_image_size_px is not None:
            width, height = self.acquisition_image_size_px
            if width <= 0 or height <= 0:
                raise ValueError("acquisition image size must be positive")
        object.__setattr__(self, "sensor_pairs", pairs)
        object.__setattr__(self, "frame_indices", indices)
        object.__setattr__(self, "timestamps_s", timestamps)
        for name, value in arrays.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "trial_summaries", tuple(self.trial_summaries))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def report_sha256(self) -> str:
        digest = hashlib.sha256()
        digest.update(self.schema_version.encode("ascii"))
        digest.update(self.pose_series_sha256.encode("ascii"))
        digest.update(self.mesh_sha256.encode("ascii"))
        digest.update(_canonical_json(self.thresholds.to_dict()).encode("utf-8"))
        digest.update(_canonical_json(self.sensitivity_configuration.to_dict()).encode("utf-8"))
        digest.update(
            _canonical_json(
                None if self.acquisition_image_size_px is None else list(self.acquisition_image_size_px)
            ).encode("utf-8")
        )
        for pair in self.sensor_pairs:
            digest.update(b"\0".join(item.encode("utf-8") for item in pair))
        for value, dtype in (
            (self.frame_indices, "<i8"),
            (self.timestamps_s, "<f8"),
            (self.pair_available, np.bool_),
            (self.measured_pair, np.bool_),
            (self.model_only_pair, np.bool_),
            (self.silhouette_area_a_px2, "<f8"),
            (self.silhouette_area_b_px2, "<f8"),
            (self.intersection_area_px2, "<f8"),
            (self.covered_fraction_a, "<f8"),
            (self.covered_fraction_b, "<f8"),
            (self.silhouette_iou, "<f8"),
            (self.boundary_separation_px, "<f8"),
            (self.covered_edge_fraction_a, "<f8"),
            (self.covered_edge_fraction_b, "<f8"),
            (self.sensitivity_covered_edge_low, "<f8"),
            (self.sensitivity_covered_edge_high, "<f8"),
        ):
            array = np.ascontiguousarray(value, dtype=dtype)
            digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
            digest.update(array.tobytes(order="C"))
        for value in (
            self.evidence_class,
            self.status,
            self.sensitivity_classification,
            self.model_consistency_state,
        ):
            digest.update("\0".join(value.ravel().tolist()).encode("utf-8"))
        digest.update(_canonical_json([item.to_dict() for item in self.events]).encode("utf-8"))
        digest.update(_canonical_json([item.to_dict() for item in self.trial_summaries]).encode("utf-8"))
        digest.update(_canonical_json(dict(self.metadata)).encode("utf-8"))
        if self.projected_overlap_depth_mm is not None:
            digest.update(b"projected_overlap_depth_mm:v1")
            digest.update(np.ascontiguousarray(self.projected_overlap_depth_mm, dtype="<f8").tobytes())
        return digest.hexdigest()

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        output: dict[str, Any] = {
            "schema_version": self.schema_version,
            "report_sha256": self.report_sha256,
            "pose_series_sha256": self.pose_series_sha256,
            "mesh_sha256": self.mesh_sha256,
            "sensor_pairs": [list(pair) for pair in self.sensor_pairs],
            "thresholds": self.thresholds.to_dict(),
            "sensitivity_configuration": self.sensitivity_configuration.to_dict(),
            "acquisition_image_size_px": (
                None if self.acquisition_image_size_px is None else list(self.acquisition_image_size_px)
            ),
            "events": [item.to_dict() for item in self.events],
            "trial_summaries": [item.to_dict() for item in self.trial_summaries],
            "metadata": dict(self.metadata),
        }
        if include_arrays:
            if self.projected_overlap_depth_mm is not None:
                output["projected_overlap_depth_mm"] = self.projected_overlap_depth_mm.tolist()
            for name in (
                "frame_indices",
                "timestamps_s",
                "pair_available",
                "measured_pair",
                "model_only_pair",
                "evidence_class",
                "status",
                "silhouette_area_a_px2",
                "silhouette_area_b_px2",
                "intersection_area_px2",
                "covered_fraction_a",
                "covered_fraction_b",
                "silhouette_iou",
                "boundary_separation_px",
                "covered_edge_fraction_a",
                "covered_edge_fraction_b",
                "sensitivity_covered_edge_low",
                "sensitivity_covered_edge_high",
                "sensitivity_classification",
                "model_consistency_state",
            ):
                output[name] = getattr(self, name).tolist()
        return output


def _transform_vertices(mesh: HolderMesh, matrix: FloatArray) -> FloatArray:
    homogeneous = np.column_stack((mesh.vertices_mm, np.ones(len(mesh.vertices_mm))))
    return (matrix @ homogeneous.T).T[:, :3]


@dataclass(frozen=True, slots=True)
class _CanonicalProjectedSilhouette:
    """STEP-derived camera-plane silhouette cached in tilted CAD millimetres.

    Planar 2.5-D changes only similarity-transform this fixed projection.  The
    expensive triangle union can therefore be calculated once per diagnostic
    run instead of once for every holder pair and frame.  This is a numerical
    acceleration only; it does not replace the STEP mesh with a primitive.
    """

    contours_xy_mm: tuple[FloatArray, ...]
    is_hole: tuple[bool, ...]
    tilt: FloatArray
    raster_pixels_per_mm: float


def _planar_tilt(series: VideoDrivenModelPoseSeries) -> FloatArray:
    if series.configuration.projection_plane is not None:
        return projection_rotation(series.configuration.projection_plane)
    pitch = float(series.configuration.fixed_pitch_rad)
    yaw = float(series.configuration.fixed_yaw_rad)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rotation_x = np.asarray(
        ((1.0, 0.0, 0.0), (0.0, cp, -sp), (0.0, sp, cp)),
        dtype=np.float64,
    )
    rotation_y = np.asarray(
        ((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)),
        dtype=np.float64,
    )
    return rotation_y @ rotation_x


def _build_canonical_projected_silhouette(
    mesh: HolderMesh,
    series: VideoDrivenModelPoseSeries,
    *,
    raster_pixels_per_mm: float = 8.0,
    cancelled: Callable[[], bool] | None = None,
) -> _CanonicalProjectedSilhouette:
    """Rasterize the real STEP triangle union once and retain its contours."""

    if not np.isfinite(raster_pixels_per_mm) or raster_pixels_per_mm <= 0.0:
        raise ValueError("canonical silhouette resolution must be positive")
    tilt = _planar_tilt(series)
    projected_mm = (tilt @ mesh.vertices_mm.T).T[:, :2]
    lower = np.floor(projected_mm.min(axis=0) * raster_pixels_per_mm - 2.0)
    upper = np.ceil(projected_mm.max(axis=0) * raster_pixels_per_mm + 2.0)
    size = np.maximum(upper - lower + 1.0, 1.0).astype(np.int64)
    # Fail closed before allocating an implausibly large cache.  The current
    # Holder.STEP produces about 0.13 megapixels at 8 px/mm.
    if int(size[0]) * int(size[1]) > 32_000_000:
        raise ValueError("STEP projected-silhouette cache exceeds the safety limit")
    raster = np.zeros((int(size[1]), int(size[0])), dtype=np.uint8)
    projected_px = np.rint(projected_mm * raster_pixels_per_mm - lower).astype(np.int32)
    for face_index, face in enumerate(mesh.faces):
        if face_index % 256 == 0 and cancelled is not None and cancelled():
            raise RuntimeError("projected-overlap diagnostic cancelled")
        cv2.fillConvexPoly(raster, projected_px[face], 1, lineType=cv2.LINE_8)
    contours, hierarchy = cv2.findContours(
        raster,
        cv2.RETR_CCOMP,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours or hierarchy is None:
        raise ValueError("STEP mesh has no finite projected silhouette")
    converted = tuple(
        (contour.reshape(-1, 2).astype(np.float64) + lower) / raster_pixels_per_mm for contour in contours
    )
    holes = tuple(bool(item[3] >= 0) for item in hierarchy[0])
    return _CanonicalProjectedSilhouette(
        contours_xy_mm=converted,
        is_hole=holes,
        tilt=tilt,
        raster_pixels_per_mm=float(raster_pixels_per_mm),
    )


def _transform_silhouette_contours(
    silhouette: _CanonicalProjectedSilhouette,
    matrix: FloatArray,
) -> tuple[FloatArray, ...]:
    # matrix = scale * Rz * tilt, so post-multiplying by tilt.T recovers the
    # similarity mapping from tilted CAD XY into upright acquisition pixels.
    untilted = matrix[:2, :3] @ silhouette.tilt.T
    mapping = untilted[:, :2]
    translation = matrix[:2, 3]
    return tuple(contour @ mapping.T + translation for contour in silhouette.contours_xy_mm)


def _transform_mesh_bounds(mesh: HolderMesh, matrix: FloatArray) -> FloatArray:
    """Conservative transformed AABB corners for a separate model warning."""

    lower, upper = (np.asarray(item, dtype=np.float64) for item in mesh.bounds_mm)
    corners = np.asarray(tuple(itertools.product(*zip(lower, upper, strict=True))))
    homogeneous = np.column_stack((corners, np.ones(len(corners))))
    return (matrix @ homogeneous.T).T[:, :3]


def _fill_contour_mask(
    shape: tuple[int, int],
    contours: tuple[FloatArray, ...],
    holes: tuple[bool, ...],
    lower: FloatArray,
    supersampling: int,
) -> NDArray[np.uint8]:
    mask = np.zeros(shape, dtype=np.uint8)
    converted = tuple(
        np.rint((contour - lower) * supersampling).astype(np.int32).reshape(-1, 1, 2) for contour in contours
    )
    external = [item for item, is_hole in zip(converted, holes, strict=True) if not is_hole]
    internal = [item for item, is_hole in zip(converted, holes, strict=True) if is_hole]
    if external:
        cv2.drawContours(mask, external, -1, 1, thickness=cv2.FILLED, lineType=cv2.LINE_8)
    if internal:
        cv2.drawContours(mask, internal, -1, 0, thickness=cv2.FILLED, lineType=cv2.LINE_8)
    return mask


def _mask_pair_metrics(
    mask_a: NDArray[np.uint8],
    mask_b: NDArray[np.uint8],
    edge_a: FloatArray,
    edge_b: FloatArray,
    lower: FloatArray,
    supersampling: int,
) -> dict[str, float]:
    area_a_count = int(np.count_nonzero(mask_a))
    area_b_count = int(np.count_nonzero(mask_b))
    intersection_mask = mask_a & mask_b
    intersection_count = int(np.count_nonzero(intersection_mask))
    union_count = int(np.count_nonzero(mask_a | mask_b))
    area_scale = float(supersampling * supersampling)

    def boundary(mask: NDArray[np.uint8]) -> FloatArray:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return np.empty((0, 2), dtype=np.float64)
        return np.vstack([item.reshape(-1, 2) for item in contours]).astype(np.float64)

    if intersection_count:
        separation = 0.0
        # Largest inscribed disk in the projected intersection, sampled on the
        # supersampled raster. Subtract one boundary sample so touching outlines
        # (one filled pixel wide) have zero thickness. This is NOT 3D penetration.
        x, y, width, height = cv2.boundingRect(intersection_mask)
        crop = np.pad(intersection_mask[y:y + height, x:x + width], 1)
        distance = cv2.distanceTransform(crop, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        overlap_depth = 2.0 * max(0.0, float(distance.max()) - 1.0) / supersampling
    else:
        overlap_depth = 0.0
        boundary_a = boundary(mask_a)
        boundary_b = boundary(mask_b)
        separation = np.inf
        for start in range(0, len(boundary_a), 512):
            difference = boundary_a[start : start + 512, None, :] - boundary_b[None, :, :]
            if difference.size:
                separation = min(
                    separation,
                    float(np.sqrt(np.square(difference).sum(axis=2)).min()),
                )
        separation = separation / supersampling if np.isfinite(separation) else np.nan

    def edge_covered_fraction(edge: FloatArray, other_mask: NDArray[np.uint8]) -> float:
        length = float(np.linalg.norm(edge[1] - edge[0]))
        sample_count = max(2, int(np.ceil(length * supersampling)) + 1)
        samples = np.linspace(edge[0], edge[1], sample_count)
        indices = np.rint((samples - lower) * supersampling).astype(np.int64)
        inside = (
            (indices[:, 0] >= 0)
            & (indices[:, 0] < other_mask.shape[1])
            & (indices[:, 1] >= 0)
            & (indices[:, 1] < other_mask.shape[0])
        )
        covered = np.zeros(sample_count, dtype=np.bool_)
        covered[inside] = other_mask[indices[inside, 1], indices[inside, 0]] > 0
        return float(np.mean(covered))

    return {
        "area_a": area_a_count / area_scale,
        "area_b": area_b_count / area_scale,
        "intersection": intersection_count / area_scale,
        "covered_a": 0.0 if area_a_count == 0 else intersection_count / area_a_count,
        "covered_b": 0.0 if area_b_count == 0 else intersection_count / area_b_count,
        "iou": 0.0 if union_count == 0 else intersection_count / union_count,
        "separation": separation,
        "covered_edge_a": edge_covered_fraction(edge_a, mask_b),
        "covered_edge_b": edge_covered_fraction(edge_b, mask_a),
        "overlap_depth_px": overlap_depth,
    }


def _rasterize_contour_pair(
    contours_a: tuple[FloatArray, ...],
    contours_b: tuple[FloatArray, ...],
    holes: tuple[bool, ...],
    edge_a: FloatArray,
    edge_b: FloatArray,
    thresholds: OverlapThresholds,
    image_size: tuple[int, int] | None,
    holes_b: tuple[bool, ...] | None = None,
) -> dict[str, float] | None:
    points = np.vstack((*contours_a, *contours_b))
    lower = np.floor(points.min(axis=0) - 1.0)
    upper = np.ceil(points.max(axis=0) + 1.0)
    if image_size is not None:
        width, height = image_size
        lower = np.maximum(lower, (0.0, 0.0))
        upper = np.minimum(upper, (float(width), float(height)))
    pixel_width = int(max(0.0, upper[0] - lower[0]))
    pixel_height = int(max(0.0, upper[1] - lower[1]))
    supersampling = thresholds.raster_supersampling
    if pixel_width < 1 or pixel_height < 1:
        return None
    raster_pixels = pixel_width * pixel_height * supersampling * supersampling
    if raster_pixels > thresholds.maximum_raster_pixels:
        return None
    shape = (pixel_height * supersampling + 1, pixel_width * supersampling + 1)
    mask_a = _fill_contour_mask(shape, contours_a, holes, lower, supersampling)
    mask_b = _fill_contour_mask(
        shape, contours_b, holes if holes_b is None else holes_b, lower, supersampling
    )
    return _mask_pair_metrics(mask_a, mask_b, edge_a, edge_b, lower, supersampling)


def _rasterize_pair(
    vertices_a: FloatArray,
    vertices_b: FloatArray,
    faces: IntArray,
    edge_a: FloatArray,
    edge_b: FloatArray,
    thresholds: OverlapThresholds,
    image_size: tuple[int, int] | None,
    faces_b: IntArray | None = None,
) -> dict[str, float] | None:
    points = np.vstack((vertices_a[:, :2], vertices_b[:, :2]))
    lower = np.floor(points.min(axis=0) - 1.0)
    upper = np.ceil(points.max(axis=0) + 1.0)
    if image_size is not None:
        width, height = image_size
        lower = np.maximum(lower, (0.0, 0.0))
        upper = np.minimum(upper, (float(width), float(height)))
    pixel_width = int(max(0.0, upper[0] - lower[0]))
    pixel_height = int(max(0.0, upper[1] - lower[1]))
    supersampling = thresholds.raster_supersampling
    if pixel_width < 1 or pixel_height < 1:
        return None
    raster_pixels = pixel_width * pixel_height * supersampling * supersampling
    if raster_pixels > thresholds.maximum_raster_pixels:
        return None
    shape = (pixel_height * supersampling + 1, pixel_width * supersampling + 1)
    masks: list[NDArray[np.uint8]] = []
    for transformed, triangles in ((vertices_a, faces), (vertices_b, faces if faces_b is None else faces_b)):
        mask = np.zeros(shape, dtype=np.uint8)
        projected = (transformed[:, :2] - lower) * supersampling
        for face in triangles:
            polygon = np.rint(projected[face]).astype(np.int32)
            cv2.fillConvexPoly(mask, polygon, 1, lineType=cv2.LINE_8)
        masks.append(mask)
    mask_a, mask_b = masks
    area_a_count = int(np.count_nonzero(mask_a))
    area_b_count = int(np.count_nonzero(mask_b))
    intersection_count = int(np.count_nonzero(mask_a & mask_b))
    union_count = int(np.count_nonzero(mask_a | mask_b))
    area_scale = float(supersampling * supersampling)

    def boundary(mask: NDArray[np.uint8]) -> FloatArray:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return np.empty((0, 2), dtype=np.float64)
        return np.vstack([item.reshape(-1, 2) for item in contours]).astype(np.float64)

    if intersection_count:
        separation = 0.0
    else:
        boundary_a = boundary(mask_a)
        boundary_b = boundary(mask_b)
        separation = np.inf
        for start in range(0, len(boundary_a), 512):
            difference = boundary_a[start : start + 512, None, :] - boundary_b[None, :, :]
            if difference.size:
                separation = min(separation, float(np.sqrt(np.square(difference).sum(axis=2)).min()))
        separation = separation / supersampling if np.isfinite(separation) else np.nan

    def edge_covered_fraction(edge: FloatArray, other_mask: NDArray[np.uint8]) -> float:
        length = float(np.linalg.norm(edge[1] - edge[0]))
        sample_count = max(2, int(np.ceil(length * supersampling)) + 1)
        samples = np.linspace(edge[0], edge[1], sample_count)
        indices = np.rint((samples - lower) * supersampling).astype(np.int64)
        inside = (
            (indices[:, 0] >= 0)
            & (indices[:, 0] < other_mask.shape[1])
            & (indices[:, 1] >= 0)
            & (indices[:, 1] < other_mask.shape[0])
        )
        covered = np.zeros(sample_count, dtype=np.bool_)
        covered[inside] = other_mask[indices[inside, 1], indices[inside, 0]] > 0
        return float(np.mean(covered))

    return {
        "area_a": area_a_count / area_scale,
        "area_b": area_b_count / area_scale,
        "intersection": intersection_count / area_scale,
        "covered_a": 0.0 if area_a_count == 0 else intersection_count / area_a_count,
        "covered_b": 0.0 if area_b_count == 0 else intersection_count / area_b_count,
        "iou": 0.0 if union_count == 0 else intersection_count / union_count,
        "separation": separation,
        "covered_edge_a": edge_covered_fraction(edge_a, mask_b),
        "covered_edge_b": edge_covered_fraction(edge_b, mask_a),
    }


def _pair_evidence(series: VideoDrivenModelPoseSeries, frame: int, a: int, b: int) -> str:
    if not series.pose_available[frame, a] or not series.pose_available[frame, b]:
        return PoseEvidence.MISSING.value
    if series.model_only[frame, a] or series.model_only[frame, b]:
        return PoseEvidence.MODEL_ONLY.value
    if (
        series.evidence[frame, a] == PoseEvidence.OBSERVED.value
        and series.evidence[frame, b] == PoseEvidence.OBSERVED.value
    ):
        return PoseEvidence.OBSERVED.value
    return PoseEvidence.TRACKER_DERIVED.value


def _model_consistency(vertices_a: FloatArray, vertices_b: FloatArray) -> str:
    overlap_extent = np.minimum(vertices_a.max(axis=0), vertices_b.max(axis=0)) - np.maximum(
        vertices_a.min(axis=0),
        vertices_b.min(axis=0),
    )
    if np.all(overlap_extent > 0.0):
        return ModelConsistencyState.AABB_CANDIDATE_NOT_CONFIRMED.value
    return ModelConsistencyState.NO_BROAD_PHASE_INTERSECTION.value


def _local_hypothesis_perturbation(
    mesh: HolderMesh,
    rng: np.random.Generator,
    configuration: OverlapSensitivityConfiguration,
) -> tuple[FloatArray, FloatArray, float]:
    bounds_low = mesh.vertices_mm.min(axis=0)
    bounds_high = mesh.vertices_mm.max(axis=0)
    center = (bounds_low + bounds_high) * 0.5
    characteristic_length = max(float(np.linalg.norm(bounds_high - bounds_low)), 1e-9)
    scale_sigma = configuration.cad_landmark_tolerance_mm / characteristic_length
    scale = max(1e-6, 1.0 + float(np.clip(rng.normal(0.0, scale_sigma), -3 * scale_sigma, 3 * scale_sigma)))
    pitch = float(rng.uniform(-configuration.pitch_envelope_rad, configuration.pitch_envelope_rad))
    yaw = float(rng.uniform(-configuration.yaw_envelope_rad, configuration.yaw_envelope_rad))
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rotation_x = np.asarray(((1.0, 0.0, 0.0), (0.0, cp, -sp), (0.0, sp, cp)))
    rotation_y = np.asarray(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)))
    local = np.eye(4, dtype=np.float64)
    local[:3, :3] = scale * (rotation_y @ rotation_x)
    local[:3, 3] = center - local[:3, :3] @ center
    image_translation = rng.normal(0.0, configuration.endpoint_sigma_px, size=2)
    return local, np.asarray(image_translation, dtype=np.float64), scale


def _perturb_world_matrix(base: FloatArray, local: FloatArray, translation_xy: FloatArray) -> FloatArray:
    image_translation = np.eye(4, dtype=np.float64)
    image_translation[0, 3] = translation_xy[0]
    image_translation[1, 3] = translation_xy[1]
    return image_translation @ base @ local


def _perturb_projected_edge(
    edge: FloatArray,
    translation_xy: FloatArray,
    scale: float,
) -> FloatArray:
    midpoint = edge.mean(axis=0)
    return midpoint + scale * (edge - midpoint) + translation_xy


def _sensitivity_interval(
    *,
    series: VideoDrivenModelPoseSeries,
    mesh: HolderMesh,
    frame: int,
    sensor_a: int,
    sensor_b: int,
    pair_index: int,
    thresholds: OverlapThresholds,
    configuration: OverlapSensitivityConfiguration,
    image_size: tuple[int, int] | None,
    cancelled: Callable[[], bool] | None = None,
    mesh_b: HolderMesh | None = None,
) -> tuple[float, float, str]:
    # Pair-local deterministic RNG makes the result invariant to loop scheduling.
    seed = (int(configuration.seed) + 1_000_003 * int(series.frame_indices[frame]) + 10_007 * pair_index) % (
        2**63 - 1
    )
    rng = np.random.default_rng(seed)
    mesh_b = mesh if mesh_b is None else mesh_b
    maximum_edge_fractions: list[float] = []
    states: set[str] = set()
    for sample_index in range(configuration.sample_count):
        if sample_index % 8 == 0 and cancelled is not None and cancelled():
            raise RuntimeError("projected-overlap diagnostic cancelled")
        local_a, shift_a, scale_a = _local_hypothesis_perturbation(mesh, rng, configuration)
        local_b, shift_b, scale_b = _local_hypothesis_perturbation(mesh_b, rng, configuration)
        matrix_a = _perturb_world_matrix(
            series.model_matrices[frame, sensor_a],
            local_a,
            shift_a,
        )
        matrix_b = _perturb_world_matrix(
            series.model_matrices[frame, sensor_b],
            local_b,
            shift_b,
        )
        metrics = _rasterize_pair(
            _transform_vertices(mesh, matrix_a),
            _transform_vertices(mesh_b, matrix_b),
            mesh.faces,
            _perturb_projected_edge(series.projected_edge_endpoints_xy[frame, sensor_a], shift_a, scale_a),
            _perturb_projected_edge(series.projected_edge_endpoints_xy[frame, sensor_b], shift_b, scale_b),
            thresholds,
            image_size,
            faces_b=mesh_b.faces,
        )
        if metrics is None:
            continue
        maximum_edge = max(metrics["covered_edge_a"], metrics["covered_edge_b"])
        maximum_edge_fractions.append(maximum_edge)
        if metrics["intersection"] <= 0.0:
            states.add("clear")
        elif maximum_edge >= thresholds.high_covered_edge_fraction:
            states.add("high_susceptibility")
        else:
            states.add("projected_overlap")
    if not maximum_edge_fractions:
        return np.nan, np.nan, "indeterminate"
    values = np.asarray(maximum_edge_fractions, dtype=np.float64)
    low, high = np.quantile(
        values,
        (configuration.lower_quantile, configuration.upper_quantile),
    )
    if len(states) > 1:
        classification = "model_dependent"
    elif states == {"high_susceptibility"}:
        classification = "stable_high_susceptibility"
    elif states == {"projected_overlap"}:
        classification = "stable_projected_overlap"
    else:
        classification = "stable_clear"
    return float(low), float(high), classification


def _build_events(
    pairs: tuple[tuple[str, str], ...],
    series: VideoDrivenModelPoseSeries,
    status: StringArray,
    evidence: StringArray,
    covered_edge_a: FloatArray,
    covered_edge_b: FloatArray,
    iou: FloatArray,
) -> tuple[ModelOverlapEvent, ...]:
    target = {
        OverlapStatus.PROJECTED_OVERLAP_ORDER_UNKNOWN.value,
        OverlapStatus.HIGH_SUSCEPTIBILITY_ORDER_UNKNOWN.value,
    }
    events: list[ModelOverlapEvent] = []
    for pair_index, (sensor_a, sensor_b) in enumerate(pairs):
        active = np.asarray([item in target for item in status[:, pair_index]], dtype=np.bool_)
        start: int | None = None
        for frame in range(len(active) + 1):
            contiguous = (
                frame < len(active)
                and active[frame]
                and (start is None or series.frame_indices[frame] == series.frame_indices[frame - 1] + 1)
            )
            if start is None and frame < len(active) and active[frame]:
                start = frame
            elif start is not None and not contiguous:
                end = frame - 1
                segment = slice(start, end + 1)
                evidence_values = set(evidence[segment, pair_index].tolist())
                evidence_class = (
                    PoseEvidence.OBSERVED.value
                    if evidence_values == {PoseEvidence.OBSERVED.value}
                    else PoseEvidence.TRACKER_DERIVED.value
                )
                events.append(
                    ModelOverlapEvent(
                        sensor_a=sensor_a,
                        sensor_b=sensor_b,
                        start_frame_index=int(series.frame_indices[start]),
                        end_frame_index=int(series.frame_indices[end]),
                        start_pts_s=float(series.timestamps_s[start]),
                        end_pts_s=float(series.timestamps_s[end]),
                        duration_s=float(series.timestamps_s[end] - series.timestamps_s[start]),
                        sample_count=end - start + 1,
                        maximum_covered_edge_fraction=float(
                            np.nanmax(
                                np.maximum(
                                    covered_edge_a[segment, pair_index],
                                    covered_edge_b[segment, pair_index],
                                )
                            )
                        ),
                        maximum_silhouette_iou=float(np.nanmax(iou[segment, pair_index])),
                        evidence_class=evidence_class,
                    )
                )
                start = frame if frame < len(active) and active[frame] else None
    return tuple(events)


def _build_summaries(
    pairs: tuple[tuple[str, str], ...],
    series: VideoDrivenModelPoseSeries,
    thresholds: OverlapThresholds,
    measured: BoolArray,
    model_only: BoolArray,
    status: StringArray,
    events: tuple[ModelOverlapEvent, ...],
) -> tuple[ModelOverlapTrialSummary, ...]:
    weights = _frame_weights(series.timestamps_s)
    summaries: list[ModelOverlapTrialSummary] = []
    projected_statuses = {
        OverlapStatus.PROJECTED_OVERLAP_ORDER_UNKNOWN.value,
        OverlapStatus.HIGH_SUSCEPTIBILITY_ORDER_UNKNOWN.value,
    }
    for pair_index, pair in enumerate(pairs):
        measured_mask = measured[:, pair_index]
        model_only_mask = model_only[:, pair_index]
        projected = np.asarray(
            [item in projected_statuses for item in status[:, pair_index]],
            dtype=np.bool_,
        )
        near = status[:, pair_index] == OverlapStatus.NEAR_OVERLAP.value
        measured_count = int(np.count_nonzero(measured_mask))
        coverage = measured_count / len(series.frame_indices)
        susceptible_fraction = (
            None
            if measured_count == 0
            else float(np.count_nonzero(projected & measured_mask) / measured_count)
        )
        if coverage < thresholds.minimum_measured_pair_coverage:
            classification = "insufficient_measured_coverage"
        elif susceptible_fraction is not None and (
            susceptible_fraction >= thresholds.susceptible_trial_fraction
        ):
            classification = "susceptible_visual_overlap"
        elif np.any(projected & measured_mask):
            classification = "some_projected_overlap"
        else:
            classification = "clear_with_observable_coverage"
        pair_events = [item for item in events if (item.sensor_a, item.sensor_b) == pair]
        summaries.append(
            ModelOverlapTrialSummary(
                sensor_a=pair[0],
                sensor_b=pair[1],
                total_selected_frames=len(series.frame_indices),
                measured_pair_frames=measured_count,
                model_only_pair_frames=int(np.count_nonzero(model_only_mask)),
                missing_pair_frames=int(np.count_nonzero(~(measured_mask | model_only_mask))),
                near_overlap_frames=int(np.count_nonzero(near & measured_mask)),
                projected_overlap_frames=int(np.count_nonzero(projected & measured_mask)),
                measured_pair_coverage_fraction=coverage,
                susceptible_fraction_of_measured=susceptible_fraction,
                overlap_duration_s=float(np.sum(weights[projected & measured_mask])),
                longest_event_duration_s=max(
                    (item.duration_s for item in pair_events),
                    default=0.0,
                ),
                classification=classification,
                threshold_validation_state=thresholds.validation_state,
            )
        )
    return tuple(summaries)


def build_model_overlap_report(
    series: VideoDrivenModelPoseSeries,
    mesh: HolderMesh,
    *,
    thresholds: OverlapThresholds | None = None,
    sensitivity_configuration: OverlapSensitivityConfiguration | None = None,
    acquisition_image_size_px: tuple[int, int] | None = None,
    cancelled: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
    holder_models: dict | None = None,
    previous=None,
    reuse_progress: Callable[[int, int], None] | None = None,
) -> ModelOverlapReport:
    """Project STEP triangles in the acquisition camera and report susceptibility.

    Mesh intersection is deliberately not inferred from 2-D overlap.  Only a
    separate transformed-AABB broad-phase model-consistency flag is emitted.
    """

    thresholds = OverlapThresholds() if thresholds is None else thresholds
    sensitivity_configuration = (
        OverlapSensitivityConfiguration() if sensitivity_configuration is None else sensitivity_configuration
    )
    if series.cad_asset_sha256 != mesh.asset_sha256:
        raise ValueError("model poses and holder mesh must refer to the same CAD asset")
    silhouette = _build_canonical_projected_silhouette(
        mesh,
        series,
        cancelled=cancelled,
    )
    meshes = [mesh] * len(series.sensor_ids)
    silhouettes = [silhouette] * len(series.sensor_ids)
    if holder_models is not None:
        if set(holder_models) != set(series.sensor_ids):
            raise ValueError("Overlap needs an exact CAD model for every sensor")
        cache = {}
        for column, sensor in enumerate(series.sensor_ids):
            model = holder_models[sensor]
            key = (model.mesh.mesh_sha256, json.dumps(model.configuration.to_dict(), sort_keys=True))
            if key not in cache:
                cache[key] = _build_canonical_projected_silhouette(
                    model.mesh, SimpleNamespace(configuration=model.configuration), cancelled=cancelled)
            silhouettes[column], meshes[column] = cache[key], model.mesh
    pair_indices = tuple(itertools.combinations(range(len(series.sensor_ids)), 2))
    pairs = tuple((series.sensor_ids[a], series.sensor_ids[b]) for a, b in pair_indices)
    shape = (len(series.frame_indices), len(pairs))
    depth_mm = np.full(shape, np.nan, dtype=np.float64)
    scales = np.asarray(series.apparent_scale_px_per_mm)[series.pose_available]
    common_scale = None
    if (getattr(series.configuration, "projection_plane", None) is not None
            and scales.size and np.isfinite(scales).all() and np.all(scales > 0)
            and np.allclose(scales, scales[0], rtol=1e-9, atol=1e-9)):
        common_scale = float(scales[0])
    available = np.zeros(shape, dtype=np.bool_)
    measured = np.zeros(shape, dtype=np.bool_)
    model_only = np.zeros(shape, dtype=np.bool_)
    evidence = np.full(shape, PoseEvidence.MISSING.value, dtype="<U24")
    status = np.full(shape, OverlapStatus.MISSING.value, dtype="<U48")
    consistency = np.full(
        shape,
        ModelConsistencyState.NOT_EVALUATED_MISSING.value,
        dtype="<U40",
    )
    sensitivity_low = np.full(shape, np.nan, dtype=np.float64)
    sensitivity_high = np.full(shape, np.nan, dtype=np.float64)
    sensitivity_classification = np.full(shape, "not_requested", dtype="<U40")
    numeric = {
        name: np.full(shape, np.nan, dtype=np.float64)
        for name in (
            "area_a",
            "area_b",
            "intersection",
            "covered_a",
            "covered_b",
            "iou",
            "separation",
            "covered_edge_a",
            "covered_edge_b",
        )
    }
    from .incremental import overlap_signature, reusable_overlap_rows

    signature = overlap_signature(series, mesh, thresholds, sensitivity_configuration,
                                  acquisition_image_size_px, common_scale, holder_models)
    reused = reusable_overlap_rows(series, previous, signature)
    if reuse_progress is not None:
        reuse_progress(len(reused), shape[0])
    saved_fields = {
        "pair_available": available, "measured_pair": measured, "model_only_pair": model_only,
        "evidence_class": evidence, "status": status, "model_consistency_state": consistency,
        "sensitivity_covered_edge_low": sensitivity_low, "sensitivity_covered_edge_high": sensitivity_high,
        "sensitivity_classification": sensitivity_classification, "projected_overlap_depth_mm": depth_mm,
        "silhouette_area_a_px2": numeric["area_a"], "silhouette_area_b_px2": numeric["area_b"],
        "intersection_area_px2": numeric["intersection"], "covered_fraction_a": numeric["covered_a"],
        "covered_fraction_b": numeric["covered_b"], "silhouette_iou": numeric["iou"],
        "boundary_separation_px": numeric["separation"],
        "covered_edge_fraction_a": numeric["covered_edge_a"],
        "covered_edge_fraction_b": numeric["covered_edge_b"],
    }
    for frame in range(shape[0]):
        if cancelled is not None and cancelled():
            raise RuntimeError("projected-overlap diagnostic cancelled")
        if frame in reused:
            for name, output in saved_fields.items():
                output[frame] = getattr(previous.overlap, name)[reused[frame]]
            if progress is not None:
                progress(frame + 1, shape[0])
            continue
        transformed_contours: dict[int, tuple[FloatArray, ...]] = {}
        transformed_bounds: dict[int, FloatArray] = {}
        for sensor in range(len(series.sensor_ids)):
            if series.pose_available[frame, sensor]:
                transformed_contours[sensor] = _transform_silhouette_contours(
                    silhouettes[sensor],
                    series.model_matrices[frame, sensor],
                )
                transformed_bounds[sensor] = _transform_mesh_bounds(
                    meshes[sensor],
                    series.model_matrices[frame, sensor],
                )
        for pair_index, (a, b) in enumerate(pair_indices):
            evidence_value = _pair_evidence(series, frame, a, b)
            evidence[frame, pair_index] = evidence_value
            if evidence_value == PoseEvidence.MISSING.value:
                if sensitivity_configuration.enabled:
                    sensitivity_classification[frame, pair_index] = "indeterminate_missing"
                continue
            available[frame, pair_index] = True
            if evidence_value == PoseEvidence.MODEL_ONLY.value:
                model_only[frame, pair_index] = True
                status[frame, pair_index] = OverlapStatus.MODEL_ONLY_INDETERMINATE.value
            else:
                measured[frame, pair_index] = True
            vertices_a, vertices_b = transformed_bounds[a], transformed_bounds[b]
            consistency[frame, pair_index] = _model_consistency(vertices_a, vertices_b)
            metrics = _rasterize_contour_pair(
                transformed_contours[a],
                transformed_contours[b],
                silhouettes[a].is_hole,
                series.projected_edge_endpoints_xy[frame, a],
                series.projected_edge_endpoints_xy[frame, b],
                thresholds,
                acquisition_image_size_px,
                holes_b=silhouettes[b].is_hole,
            )
            if metrics is None:
                if model_only[frame, pair_index]:
                    # Still model-only; never upgrade it to a measured diagnostic.
                    continue
                status[frame, pair_index] = OverlapStatus.RASTER_LIMIT_INDETERMINATE.value
                if sensitivity_configuration.enabled:
                    sensitivity_classification[frame, pair_index] = "indeterminate"
                continue
            for name, value in metrics.items():
                if name in numeric:
                    numeric[name][frame, pair_index] = value
            if model_only[frame, pair_index]:
                sensitivity_classification[frame, pair_index] = "indeterminate_model_only"
                continue
            if common_scale is not None:
                depth_mm[frame, pair_index] = metrics["overlap_depth_px"] / common_scale
            maximum_edge_coverage = max(metrics["covered_edge_a"], metrics["covered_edge_b"])
            if metrics["intersection"] > 0.0:
                status[frame, pair_index] = (
                    OverlapStatus.HIGH_SUSCEPTIBILITY_ORDER_UNKNOWN.value
                    if maximum_edge_coverage >= thresholds.high_covered_edge_fraction
                    else OverlapStatus.PROJECTED_OVERLAP_ORDER_UNKNOWN.value
                )
            elif metrics["separation"] <= thresholds.near_boundary_separation_px:
                status[frame, pair_index] = OverlapStatus.NEAR_OVERLAP.value
            else:
                status[frame, pair_index] = OverlapStatus.CLEAR.value
            if sensitivity_configuration.enabled:
                low, high, sensitivity_state = _sensitivity_interval(
                    series=series,
                    mesh=meshes[a],
                    mesh_b=meshes[b],
                    frame=frame,
                    sensor_a=a,
                    sensor_b=b,
                    pair_index=pair_index,
                    thresholds=thresholds,
                    configuration=sensitivity_configuration,
                    image_size=acquisition_image_size_px,
                    cancelled=cancelled,
                )
                sensitivity_low[frame, pair_index] = low
                sensitivity_high[frame, pair_index] = high
                sensitivity_classification[frame, pair_index] = sensitivity_state
        if progress is not None:
            progress(frame + 1, shape[0])
    events = _build_events(
        pairs,
        series,
        status,
        evidence,
        numeric["covered_edge_a"],
        numeric["covered_edge_b"],
        numeric["iou"],
    )
    summaries = _build_summaries(
        pairs,
        series,
        thresholds,
        measured,
        model_only,
        status,
        events,
    )
    return ModelOverlapReport(
        sensor_pairs=pairs,
        frame_indices=series.frame_indices,
        timestamps_s=series.timestamps_s,
        pair_available=available,
        measured_pair=measured,
        model_only_pair=model_only,
        evidence_class=evidence,
        status=status,
        silhouette_area_a_px2=numeric["area_a"],
        silhouette_area_b_px2=numeric["area_b"],
        intersection_area_px2=numeric["intersection"],
        covered_fraction_a=numeric["covered_a"],
        covered_fraction_b=numeric["covered_b"],
        silhouette_iou=numeric["iou"],
        boundary_separation_px=numeric["separation"],
        covered_edge_fraction_a=numeric["covered_edge_a"],
        covered_edge_fraction_b=numeric["covered_edge_b"],
        sensitivity_covered_edge_low=sensitivity_low,
        sensitivity_covered_edge_high=sensitivity_high,
        sensitivity_classification=sensitivity_classification,
        model_consistency_state=consistency,
        events=events,
        trial_summaries=summaries,
        pose_series_sha256=series.pose_series_sha256,
        mesh_sha256=mesh.mesh_sha256,
        thresholds=thresholds,
        sensitivity_configuration=sensitivity_configuration,
        acquisition_image_size_px=acquisition_image_size_px,
        projected_overlap_depth_mm=depth_mm,
        metadata={
            "incremental_signature": signature,
            "projected_overlap_depth_definition": (
                "v1: twice maximum raster inscribed radius of silhouette intersection; "
                "one boundary sample removed; not physical penetration"
            ),
            "projected_overlap_depth_scale": (
                "frozen common reference px/mm; unavailable without a uniform planar metric scale"
            ),
            "scientific_role": "visual_tracking_susceptibility_not_accuracy",
            "projection_space": "upright_acquisition_camera_pixels",
            "depth_order": "unknown_for_planar_2_5d",
            "mesh_intersection_semantics": "aabb_broad_phase_model_consistency_only",
            "correction_policy": "no_write_back_to_video_or_imu",
            "sensitivity_semantics": "deterministic_envelope_not_probability",
            "denominator_policy": "selected_measured_and_model_only_reported_separately",
            "silhouette_acceleration": (
                "step_triangle_union_cached_once_then_similarity_transformed_per_frame"
            ),
            "silhouette_cache_raster_pixels_per_mm": silhouette.raster_pixels_per_mm,
            "silhouette_cache_is_primitive_substitution": False,
        },
    )
