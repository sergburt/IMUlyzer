"""Deterministic synthetic 2-D holder evidence for tracker validation.

The generated frames are an engineering test fixture with exact simulated
truth.  They are not anatomical, camera, participant, or clinical evidence.
Fault-injected initialization data are kept separate from the immutable truth
manifest so an endpoint-order or facing-sign error can never rewrite truth.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from cervical_imu_lab.video.models import DEFAULT_SENSOR_IDS, HolderEdge

FloatArray = NDArray[np.float64]
UInt8Array = NDArray[np.uint8]
PointXY = tuple[float, float]


class SyntheticConditionKind(StrEnum):
    """Named, auditable synthetic perturbations."""

    MOTION_BLUR = "motion_blur"
    GAUSSIAN_NOISE = "gaussian_noise"
    HDR_TONE_TRANSFORM = "hdr_tone_transform"
    PARTIAL_OCCLUSION = "partial_occlusion"
    FULL_OCCLUSION = "full_occlusion"
    GAP = "gap"
    CROSSING = "crossing"
    IDENTITY_AMBIGUITY = "identity_ambiguity"
    ENDPOINT_ORDER_ERROR = "endpoint_order_error"
    FACING_SIGN_ERROR = "facing_sign_error"


class SyntheticVisibility(StrEnum):
    VISIBLE = "visible"
    PARTIALLY_OCCLUDED = "partially_occluded"
    FULLY_OCCLUDED = "fully_occluded"


def _finite_point(value: object, *, label: str) -> PointXY:
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{label} must contain two finite coordinates")
    return float(point[0]), float(point[1])


def _canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SyntheticMotionKeyframe:
    frame_index: int
    translation_xy: PointXY = (0.0, 0.0)
    rotation_deg: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("synthetic motion keyframe cannot precede frame zero")
        translation = _finite_point(self.translation_xy, label="synthetic translation")
        if not np.isfinite((self.rotation_deg, self.scale)).all() or self.scale <= 0.0:
            raise ValueError("synthetic rotation and scale must be finite and scale positive")
        object.__setattr__(self, "translation_xy", translation)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "translation_xy": list(self.translation_xy),
            "rotation_deg": self.rotation_deg,
            "scale": self.scale,
        }


@dataclass(frozen=True, slots=True)
class SyntheticConditionWindow:
    kind: SyntheticConditionKind
    start_frame: int
    stop_frame: int
    sensor_ids: tuple[str, ...] = ()
    magnitude: float = 1.0

    def __post_init__(self) -> None:
        kind = SyntheticConditionKind(self.kind)
        sensors = tuple(str(sensor).strip() for sensor in self.sensor_ids)
        if self.start_frame < 0 or self.stop_frame < self.start_frame:
            raise ValueError("synthetic condition window has invalid frame bounds")
        if len(sensors) != len(set(sensors)) or any(not sensor for sensor in sensors):
            raise ValueError("synthetic condition holder identities must be unique and non-empty")
        if not np.isfinite(self.magnitude) or self.magnitude < 0.0:
            raise ValueError("synthetic condition magnitude must be finite and non-negative")
        if kind is SyntheticConditionKind.CROSSING and len(sensors) != 2:
            raise ValueError("a synthetic crossing requires exactly two holder identities")
        if kind is SyntheticConditionKind.CROSSING and self.magnitude > 1.0:
            raise ValueError("synthetic crossing magnitude must lie between zero and one")
        if kind is SyntheticConditionKind.PARTIAL_OCCLUSION and not 0.0 < self.magnitude <= 1.0:
            raise ValueError("partial-occlusion magnitude must lie in (0, 1]")
        if kind in {
            SyntheticConditionKind.MOTION_BLUR,
            SyntheticConditionKind.GAUSSIAN_NOISE,
            SyntheticConditionKind.HDR_TONE_TRANSFORM,
        } and sensors:
            raise ValueError(f"{kind.value} is a frame-wide transform and cannot target holders")
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "sensor_ids", sensors)

    def applies(self, frame_index: int, sensor_id: str | None = None) -> bool:
        if not self.start_frame <= frame_index <= self.stop_frame:
            return False
        return sensor_id is None or not self.sensor_ids or sensor_id in self.sensor_ids

    def phase(self, frame_index: int) -> float:
        if self.stop_frame == self.start_frame:
            return 1.0
        return float((frame_index - self.start_frame) / (self.stop_frame - self.start_frame))

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "start_frame": self.start_frame,
            "stop_frame": self.stop_frame,
            "sensor_ids": list(self.sensor_ids),
            "magnitude": self.magnitude,
        }


@dataclass(frozen=True, slots=True)
class SyntheticValidationConfig:
    width_px: int = 640
    height_px: int = 480
    frame_count: int = 60
    sensor_ids: tuple[str, ...] = DEFAULT_SENSOR_IDS
    base_sensor_id: str = "S8"
    seed: int = 1729
    pts_start: int = 0
    pts_step: int = 1001
    time_base_s: float = 1.0 / 30_000.0
    edge_height_px: float = 18.0
    edge_height_mm: float = 20.0
    holder_spacing_px: float = 40.0
    holder_body_depth_px: float = 12.0
    chain_curve_px: float = 8.0
    center_offset_parallel_mm: float = 0.0
    center_offset_normal_mm: float = 4.0
    true_facing_sign: int = 1
    reference_frame_index: int = 0
    motion_keyframes: tuple[SyntheticMotionKeyframe, ...] = ()
    conditions: tuple[SyntheticConditionWindow, ...] = ()

    def __post_init__(self) -> None:
        sensor_ids = tuple(str(sensor).strip() for sensor in self.sensor_ids)
        if self.width_px < 64 or self.height_px < 64 or self.frame_count < 2:
            raise ValueError("synthetic sequence needs at least 64x64 pixels and two frames")
        if len(sensor_ids) < 2 or len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("synthetic sequence needs unique holder identities")
        if self.base_sensor_id not in sensor_ids:
            raise ValueError("synthetic base holder must be present in the holder order")
        if self.pts_step <= 0 or not np.isfinite(self.time_base_s) or self.time_base_s <= 0.0:
            raise ValueError("synthetic PTS step and time base must be positive")
        physical = (
            self.edge_height_px,
            self.edge_height_mm,
            self.holder_spacing_px,
            self.holder_body_depth_px,
            self.chain_curve_px,
            self.center_offset_parallel_mm,
            self.center_offset_normal_mm,
        )
        if not np.isfinite(physical).all() or min(physical[:4]) <= 0.0:
            raise ValueError("synthetic holder dimensions must be finite and positive")
        if self.true_facing_sign not in {-1, 1}:
            raise ValueError("synthetic true facing sign must be -1 or +1")
        if not 0 <= self.reference_frame_index < self.frame_count:
            raise ValueError("synthetic reference frame lies outside the sequence")
        keyframes = tuple(sorted(self.motion_keyframes, key=lambda row: row.frame_index))
        if len({row.frame_index for row in keyframes}) != len(keyframes):
            raise ValueError("synthetic motion keyframe indices must be unique")
        if keyframes and keyframes[-1].frame_index >= self.frame_count:
            raise ValueError("synthetic motion keyframe lies outside the sequence")
        conditions = tuple(self.conditions)
        for condition in conditions:
            if condition.stop_frame >= self.frame_count:
                raise ValueError("synthetic condition window lies outside the sequence")
            unknown = set(condition.sensor_ids) - set(sensor_ids)
            if unknown:
                raise ValueError(f"synthetic condition references unknown holders: {sorted(unknown)}")
        object.__setattr__(self, "sensor_ids", sensor_ids)
        object.__setattr__(self, "motion_keyframes", keyframes)
        object.__setattr__(self, "conditions", conditions)

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.synthetic_validation_config.v1",
            "width_px": self.width_px,
            "height_px": self.height_px,
            "frame_count": self.frame_count,
            "sensor_ids": list(self.sensor_ids),
            "base_sensor_id": self.base_sensor_id,
            "seed": self.seed,
            "pts_start": self.pts_start,
            "pts_step": self.pts_step,
            "time_base_s": self.time_base_s,
            "edge_height_px": self.edge_height_px,
            "edge_height_mm": self.edge_height_mm,
            "holder_spacing_px": self.holder_spacing_px,
            "holder_body_depth_px": self.holder_body_depth_px,
            "chain_curve_px": self.chain_curve_px,
            "center_offset_parallel_mm": self.center_offset_parallel_mm,
            "center_offset_normal_mm": self.center_offset_normal_mm,
            "true_facing_sign": self.true_facing_sign,
            "reference_frame_index": self.reference_frame_index,
            "motion_keyframes": [row.canonical_payload() for row in self.motion_keyframes],
            "conditions": [row.canonical_payload() for row in self.conditions],
            "scientific_scope": "deterministic_2d_engineering_fixture_not_biological_evidence",
        }

    @property
    def configuration_sha256(self) -> str:
        return _canonical_sha256(self.canonical_payload())


@dataclass(frozen=True, slots=True)
class SyntheticHolderTruth:
    sensor_id: str
    source_frame_index: int
    pts: int
    presentation_time_s: float
    ordered_lower_xy: PointXY
    ordered_upper_xy: PointXY
    midpoint_xy: PointXY
    angle_rad: float
    sensor_center_xy: PointXY
    transform_scale: float
    local_scale_mm_per_px: float
    s8_relative_xy_px: PointXY
    s8_relative_xy_mm: PointXY
    visibility: SyntheticVisibility
    identity_ambiguous: bool
    active_conditions: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.sensor_id.strip() or self.source_frame_index < 0 or not isinstance(self.pts, int):
            raise ValueError("synthetic truth requires a holder, source frame, and integer PTS")
        scalars = (
            self.presentation_time_s,
            self.angle_rad,
            self.transform_scale,
            self.local_scale_mm_per_px,
        )
        if not np.isfinite(scalars).all() or self.presentation_time_s < 0.0:
            raise ValueError("synthetic truth scalars must be finite and time non-negative")
        if self.transform_scale <= 0.0 or self.local_scale_mm_per_px <= 0.0:
            raise ValueError("synthetic truth scales must be positive")
        object.__setattr__(self, "sensor_id", self.sensor_id.strip())
        object.__setattr__(self, "visibility", SyntheticVisibility(self.visibility))
        for name in (
            "ordered_lower_xy",
            "ordered_upper_xy",
            "midpoint_xy",
            "sensor_center_xy",
            "s8_relative_xy_px",
            "s8_relative_xy_mm",
        ):
            object.__setattr__(self, name, _finite_point(getattr(self, name), label=name))
        object.__setattr__(self, "active_conditions", tuple(sorted(set(self.active_conditions))))

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "source_frame_index": self.source_frame_index,
            "pts": self.pts,
            "presentation_time_s": self.presentation_time_s,
            "ordered_lower_xy": list(self.ordered_lower_xy),
            "ordered_upper_xy": list(self.ordered_upper_xy),
            "midpoint_xy": list(self.midpoint_xy),
            "angle_rad": self.angle_rad,
            "sensor_center_xy": list(self.sensor_center_xy),
            "transform_scale": self.transform_scale,
            "local_scale_mm_per_px": self.local_scale_mm_per_px,
            "s8_relative_xy_px": list(self.s8_relative_xy_px),
            "s8_relative_xy_mm": list(self.s8_relative_xy_mm),
            "visibility": self.visibility.value,
            "identity_ambiguous": self.identity_ambiguous,
            "active_conditions": list(self.active_conditions),
        }


@dataclass(frozen=True, slots=True)
class SyntheticGroundTruthManifest:
    source_sha256: str
    configuration_sha256: str
    sensor_ids: tuple[str, ...]
    base_sensor_id: str
    frame_indices: tuple[int, ...]
    pts: tuple[int, ...]
    presentation_times_s: tuple[float, ...]
    records: tuple[SyntheticHolderTruth, ...]
    conditions: tuple[SyntheticConditionWindow, ...]
    manifest_sha256: str = ""
    coordinate_frame: str = "upright synthetic image pixels; S8-relative mm uses +X right, +Y up"
    independent_ground_truth_scope: str = "synthetic_fixture_only"

    def __post_init__(self) -> None:
        frame_count = len(self.frame_indices)
        if not frame_count or len(self.pts) != frame_count or len(self.presentation_times_s) != frame_count:
            raise ValueError("synthetic manifest frame, PTS, and time axes must have equal lengths")
        if tuple(sorted(self.frame_indices)) != self.frame_indices:
            raise ValueError("synthetic manifest source frames must be strictly ordered")
        if len(set(self.frame_indices)) != frame_count or len(set(self.pts)) != frame_count:
            raise ValueError("synthetic manifest frame and PTS axes must be unique")
        expected_keys = {
            (frame_index, sensor_id)
            for frame_index in self.frame_indices
            for sensor_id in self.sensor_ids
        }
        record_keys = {(row.source_frame_index, row.sensor_id) for row in self.records}
        if record_keys != expected_keys or len(record_keys) != len(self.records):
            raise ValueError("synthetic manifest must contain exactly one truth record per frame/holder")
        for label, digest in (
            ("source", self.source_sha256),
            ("configuration", self.configuration_sha256),
        ):
            if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
                raise ValueError(f"synthetic {label} SHA-256 is invalid")
        expected_hash = _canonical_sha256(self.canonical_payload(include_manifest_hash=False))
        if not self.manifest_sha256:
            object.__setattr__(self, "manifest_sha256", expected_hash)
        elif self.manifest_sha256 != expected_hash:
            raise ValueError("synthetic truth manifest hash does not match its canonical content")

    def canonical_payload(self, *, include_manifest_hash: bool = True) -> dict[str, Any]:
        payload = {
            "schema": "cervical_imu_lab.synthetic_ground_truth_manifest.v1",
            "source_sha256": self.source_sha256,
            "configuration_sha256": self.configuration_sha256,
            "sensor_ids": list(self.sensor_ids),
            "base_sensor_id": self.base_sensor_id,
            "frame_indices": list(self.frame_indices),
            "pts": list(self.pts),
            "presentation_times_s": list(self.presentation_times_s),
            "records": [row.canonical_payload() for row in self.records],
            "conditions": [row.canonical_payload() for row in self.conditions],
            "coordinate_frame": self.coordinate_frame,
            "independent_ground_truth_scope": self.independent_ground_truth_scope,
            "anatomical_or_clinical_truth": False,
        }
        if include_manifest_hash:
            payload["manifest_sha256"] = self.manifest_sha256
        return payload

    def record(self, frame_index: int, sensor_id: str) -> SyntheticHolderTruth:
        for row in self.records:
            if row.source_frame_index == frame_index and row.sensor_id == sensor_id:
                return row
        raise KeyError(f"no synthetic truth for frame {frame_index}, holder {sensor_id!r}")


@dataclass(frozen=True, slots=True)
class SyntheticInitializationFault:
    frame_index: int
    sensor_id: str
    kind: SyntheticConditionKind
    truth_preserved: bool = True


@dataclass(frozen=True, slots=True, eq=False)
class SyntheticValidationSequence:
    frames_rgb: UInt8Array
    manifest: SyntheticGroundTruthManifest
    initialization_edges: tuple[HolderEdge, ...]
    declared_facing_sign_by_sensor: Mapping[str, int]
    initialization_faults: tuple[SyntheticInitializationFault, ...]

    def __post_init__(self) -> None:
        frames = np.asarray(self.frames_rgb, dtype=np.uint8).copy()
        expected = (len(self.manifest.frame_indices),)
        if frames.ndim != 4 or frames.shape[0:1] != expected or frames.shape[-1] != 3:
            raise ValueError("synthetic RGB frames must have shape (frame, height, width, 3)")
        digest = hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()
        if digest != self.manifest.source_sha256:
            raise ValueError("synthetic frame bytes do not match the immutable truth manifest")
        facing = {str(key): int(value) for key, value in self.declared_facing_sign_by_sensor.items()}
        if set(facing) != set(self.manifest.sensor_ids) or any(
            value not in {-1, 1} for value in facing.values()
        ):
            raise ValueError("declared synthetic facing signs must cover every holder")
        immutable_frames = np.frombuffer(frames.tobytes(), dtype=np.uint8).reshape(frames.shape)
        object.__setattr__(self, "frames_rgb", immutable_frames)
        object.__setattr__(self, "declared_facing_sign_by_sensor", MappingProxyType(facing))

    def frame(self, frame_index: int) -> UInt8Array:
        return self.frames_rgb[frame_index]


def _motion_at(config: SyntheticValidationConfig, frame_index: int) -> tuple[FloatArray, float, float]:
    keyframes = config.motion_keyframes
    if not keyframes:
        return np.zeros(2, dtype=np.float64), 0.0, 1.0
    if frame_index <= keyframes[0].frame_index:
        row = keyframes[0]
        return np.asarray(row.translation_xy), row.rotation_deg, row.scale
    if frame_index >= keyframes[-1].frame_index:
        row = keyframes[-1]
        return np.asarray(row.translation_xy), row.rotation_deg, row.scale
    for first, second in zip(keyframes[:-1], keyframes[1:], strict=True):
        if first.frame_index <= frame_index <= second.frame_index:
            fraction = (frame_index - first.frame_index) / (second.frame_index - first.frame_index)
            translation = (1.0 - fraction) * np.asarray(first.translation_xy) + fraction * np.asarray(
                second.translation_xy
            )
            rotation = (1.0 - fraction) * first.rotation_deg + fraction * second.rotation_deg
            scale = (1.0 - fraction) * first.scale + fraction * second.scale
            return translation, float(rotation), float(scale)
    raise RuntimeError("synthetic motion interpolation failed")


def _base_edges(config: SyntheticValidationConfig) -> dict[str, FloatArray]:
    base_index = config.sensor_ids.index(config.base_sensor_id)
    base_midpoint = np.asarray((config.width_px * 0.46, config.height_px - 45.0))
    output: dict[str, FloatArray] = {}
    denominator = max(1, len(config.sensor_ids) - 1)
    for index, sensor_id in enumerate(config.sensor_ids):
        cranial_level = base_index - index
        curve_fraction = cranial_level / denominator
        midpoint = base_midpoint + np.asarray(
            (config.chain_curve_px * curve_fraction**2, -config.holder_spacing_px * cranial_level)
        )
        output[sensor_id] = np.asarray(
            (
                midpoint + (0.0, 0.5 * config.edge_height_px),
                midpoint - (0.0, 0.5 * config.edge_height_px),
            ),
            dtype=np.float64,
        )
    return output


def _global_transform(
    points: FloatArray,
    *,
    pivot: FloatArray,
    translation: FloatArray,
    rotation_deg: float,
    scale: float,
) -> FloatArray:
    angle = np.deg2rad(rotation_deg)
    rotation = np.asarray(((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))))
    return pivot + translation + scale * ((points - pivot) @ rotation.T)


def _crossing_offsets(
    config: SyntheticValidationConfig,
    frame_index: int,
    endpoints: dict[str, FloatArray],
) -> dict[str, FloatArray]:
    adjusted = {sensor: points.copy() for sensor, points in endpoints.items()}
    for condition in config.conditions:
        if condition.kind is not SyntheticConditionKind.CROSSING or not condition.applies(frame_index):
            continue
        first, second = condition.sensor_ids
        phase = np.sin(np.pi * condition.phase(frame_index)) * condition.magnitude
        first_midpoint = np.mean(endpoints[first], axis=0)
        second_midpoint = np.mean(endpoints[second], axis=0)
        displacement = second_midpoint - first_midpoint
        adjusted[first] += phase * displacement
        adjusted[second] -= phase * displacement
    return adjusted


def _pose_from_edge(
    endpoints: FloatArray,
    config: SyntheticValidationConfig,
) -> tuple[FloatArray, float, FloatArray, float]:
    vector = endpoints[1] - endpoints[0]
    length = float(np.linalg.norm(vector))
    tangent = vector / length
    normal = np.asarray((-tangent[1], tangent[0]))
    midpoint = np.mean(endpoints, axis=0)
    px_per_mm = length / config.edge_height_mm
    center = midpoint + px_per_mm * (
        config.center_offset_parallel_mm * tangent
        + config.true_facing_sign * config.center_offset_normal_mm * normal
    )
    return midpoint, float(np.arctan2(vector[1], vector[0])), center, config.edge_height_mm / length


def _active_conditions(
    config: SyntheticValidationConfig,
    frame_index: int,
    sensor_id: str,
) -> tuple[SyntheticConditionWindow, ...]:
    return tuple(row for row in config.conditions if row.applies(frame_index, sensor_id))


def _draw_holder(
    image: UInt8Array,
    endpoints: FloatArray,
    *,
    config: SyntheticValidationConfig,
    color: tuple[int, int, int],
) -> None:
    vector = endpoints[1] - endpoints[0]
    tangent = vector / np.linalg.norm(vector)
    normal = np.asarray((-tangent[1], tangent[0])) * config.true_facing_sign
    body = endpoints + config.holder_body_depth_px * normal
    polygon = np.rint((endpoints[0], endpoints[1], body[1], body[0])).astype(np.int32)
    cv2.fillConvexPoly(image, polygon, color)
    lower = tuple(np.rint(endpoints[0]).astype(int))
    upper = tuple(np.rint(endpoints[1]).astype(int))
    cv2.line(image, lower, upper, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.circle(image, lower, 2, (245, 245, 245), -1, cv2.LINE_AA)
    cv2.circle(image, upper, 2, (245, 245, 245), -1, cv2.LINE_AA)


def _occlude_holder(
    image: UInt8Array,
    endpoints: FloatArray,
    condition: SyntheticConditionWindow,
) -> None:
    midpoint = np.mean(endpoints, axis=0)
    length = float(np.linalg.norm(endpoints[1] - endpoints[0]))
    width = max(12, int(round(length * 1.6)))
    if condition.kind is SyntheticConditionKind.PARTIAL_OCCLUSION:
        height = max(4, int(round(length * condition.magnitude)))
        center = 0.65 * endpoints[1] + 0.35 * endpoints[0]
    else:
        height = max(12, int(round(length * 2.0)))
        center = midpoint
    x0, y0 = np.rint(center - (0.5 * width, 0.5 * height)).astype(int)
    x1, y1 = np.rint(center + (0.5 * width, 0.5 * height)).astype(int)
    cv2.rectangle(image, (x0, y0), (x1, y1), (112, 118, 124), -1)


def _apply_frame_transforms(
    image: UInt8Array,
    config: SyntheticValidationConfig,
    frame_index: int,
) -> UInt8Array:
    output = image
    global_conditions = [row for row in config.conditions if row.applies(frame_index)]
    for condition in global_conditions:
        if condition.kind is SyntheticConditionKind.MOTION_BLUR and condition.magnitude > 0.0:
            length = max(3, int(round(2.0 * condition.magnitude + 1.0)))
            if length % 2 == 0:
                length += 1
            kernel = np.zeros((length, length), dtype=np.float32)
            kernel[length // 2] = 1.0 / length
            output = cv2.filter2D(output, -1, kernel, borderType=cv2.BORDER_REFLECT101)
        elif condition.kind is SyntheticConditionKind.HDR_TONE_TRANSFORM:
            linear = np.asarray(output, dtype=np.float32) / 255.0
            gain = float(2.0**condition.magnitude)
            output = np.rint(255.0 * np.clip((linear * gain) ** (1.0 / 1.2), 0.0, 1.0)).astype(
                np.uint8
            )
        elif condition.kind is SyntheticConditionKind.GAUSSIAN_NOISE and condition.magnitude > 0.0:
            rng = np.random.default_rng(config.seed + 104_729 * frame_index)
            noise = rng.normal(0.0, condition.magnitude, size=output.shape)
            output = np.rint(np.clip(np.asarray(output, dtype=np.float64) + noise, 0.0, 255.0)).astype(
                np.uint8
            )
    return output


def generate_synthetic_validation_sequence(
    config: SyntheticValidationConfig | None = None,
) -> SyntheticValidationSequence:
    """Generate immutable frames, exact truth, and separate initialization faults."""

    selected = config or SyntheticValidationConfig()
    base_edges = _base_edges(selected)
    pivot = np.mean(base_edges[selected.base_sensor_id], axis=0)
    frame_indices = tuple(range(selected.frame_count))
    pts = tuple(selected.pts_start + selected.pts_step * index for index in frame_indices)
    timestamps = tuple(float(value * selected.time_base_s) for value in pts)
    frames: list[UInt8Array] = []
    preliminary: list[dict[str, Any]] = []
    colors = tuple(
        (int(70 + 18 * (index % 5)), int(130 + 12 * (index % 7)), int(190 - 11 * (index % 6)))
        for index in range(len(selected.sensor_ids))
    )

    for frame_index in frame_indices:
        translation, rotation_deg, scale = _motion_at(selected, frame_index)
        transformed = {
            sensor: _global_transform(
                edge,
                pivot=pivot,
                translation=translation,
                rotation_deg=rotation_deg,
                scale=scale,
            )
            for sensor, edge in base_edges.items()
        }
        transformed = _crossing_offsets(selected, frame_index, transformed)
        poses: dict[str, tuple[FloatArray, float, FloatArray, float]] = {
            sensor: _pose_from_edge(edge, selected) for sensor, edge in transformed.items()
        }
        base_center = poses[selected.base_sensor_id][2]
        base_scale = poses[selected.base_sensor_id][3]

        y_gradient = np.linspace(0.0, 18.0, selected.height_px, dtype=np.float64)[:, None, None]
        background = np.asarray((96.0, 102.0, 108.0))[None, None, :] + y_gradient
        image = np.broadcast_to(background, (selected.height_px, selected.width_px, 3)).copy()
        image = np.rint(np.clip(image, 0.0, 255.0)).astype(np.uint8)
        for sensor, color in zip(selected.sensor_ids, colors, strict=True):
            _draw_holder(image, transformed[sensor], config=selected, color=color)
        for sensor in selected.sensor_ids:
            conditions = _active_conditions(selected, frame_index, sensor)
            for condition in conditions:
                if condition.kind in {
                    SyntheticConditionKind.PARTIAL_OCCLUSION,
                    SyntheticConditionKind.FULL_OCCLUSION,
                    SyntheticConditionKind.GAP,
                }:
                    _occlude_holder(image, transformed[sensor], condition)
        image = _apply_frame_transforms(image, selected, frame_index)
        frames.append(image)

        for sensor in selected.sensor_ids:
            endpoints = transformed[sensor]
            midpoint, angle, center, local_scale = poses[sensor]
            conditions = _active_conditions(selected, frame_index, sensor)
            kinds = {row.kind for row in conditions}
            visibility = SyntheticVisibility.VISIBLE
            if kinds & {SyntheticConditionKind.FULL_OCCLUSION, SyntheticConditionKind.GAP}:
                visibility = SyntheticVisibility.FULLY_OCCLUDED
            elif SyntheticConditionKind.PARTIAL_OCCLUSION in kinds:
                visibility = SyntheticVisibility.PARTIALLY_OCCLUDED
            ambiguity = SyntheticConditionKind.IDENTITY_AMBIGUITY in kinds
            ambiguity = ambiguity or any(
                row.kind is SyntheticConditionKind.CROSSING
                and row.applies(frame_index, sensor)
                and abs(row.phase(frame_index) - 0.5) <= 0.20
                for row in selected.conditions
            )
            relative_px = center - base_center
            relative_mm = np.asarray((relative_px[0], -relative_px[1])) * base_scale
            preliminary.append(
                {
                    "sensor_id": sensor,
                    "source_frame_index": frame_index,
                    "pts": pts[frame_index],
                    "presentation_time_s": timestamps[frame_index],
                    "ordered_lower_xy": tuple(endpoints[0]),
                    "ordered_upper_xy": tuple(endpoints[1]),
                    "midpoint_xy": tuple(midpoint),
                    "angle_rad": angle,
                    "sensor_center_xy": tuple(center),
                    "transform_scale": scale,
                    "local_scale_mm_per_px": local_scale,
                    "s8_relative_xy_px": tuple(relative_px),
                    "s8_relative_xy_mm": tuple(relative_mm),
                    "visibility": visibility,
                    "identity_ambiguous": ambiguity,
                    "active_conditions": tuple(sorted(row.kind.value for row in conditions)),
                }
            )

    frames_array = np.stack(frames, axis=0)
    source_sha256 = hashlib.sha256(np.ascontiguousarray(frames_array).tobytes()).hexdigest()
    records = tuple(SyntheticHolderTruth(**row) for row in preliminary)
    manifest = SyntheticGroundTruthManifest(
        source_sha256=source_sha256,
        configuration_sha256=selected.configuration_sha256,
        sensor_ids=selected.sensor_ids,
        base_sensor_id=selected.base_sensor_id,
        frame_indices=frame_indices,
        pts=pts,
        presentation_times_s=timestamps,
        records=records,
        conditions=selected.conditions,
    )

    reference_records = {
        sensor: manifest.record(selected.reference_frame_index, sensor) for sensor in selected.sensor_ids
    }
    faults: list[SyntheticInitializationFault] = []
    initialization_edges: list[HolderEdge] = []
    declared_facing = {sensor: selected.true_facing_sign for sensor in selected.sensor_ids}
    for sensor in selected.sensor_ids:
        truth = reference_records[sensor]
        lower, upper = truth.ordered_lower_xy, truth.ordered_upper_xy
        conditions = _active_conditions(selected, selected.reference_frame_index, sensor)
        if any(row.kind is SyntheticConditionKind.ENDPOINT_ORDER_ERROR for row in conditions):
            lower, upper = upper, lower
            faults.append(
                SyntheticInitializationFault(
                    selected.reference_frame_index,
                    sensor,
                    SyntheticConditionKind.ENDPOINT_ORDER_ERROR,
                )
            )
        if any(row.kind is SyntheticConditionKind.FACING_SIGN_ERROR for row in conditions):
            declared_facing[sensor] = -selected.true_facing_sign
            faults.append(
                SyntheticInitializationFault(
                    selected.reference_frame_index,
                    sensor,
                    SyntheticConditionKind.FACING_SIGN_ERROR,
                )
            )
        initialization_edges.append(
            HolderEdge(
                sensor_id=sensor,
                lower_xy=lower,
                upper_xy=upper,
                frame_index=selected.reference_frame_index,
            )
        )
    return SyntheticValidationSequence(
        frames_rgb=frames_array,
        manifest=manifest,
        initialization_edges=tuple(initialization_edges),
        declared_facing_sign_by_sensor=declared_facing,
        initialization_faults=tuple(faults),
    )


__all__ = [
    "SyntheticConditionKind",
    "SyntheticConditionWindow",
    "SyntheticGroundTruthManifest",
    "SyntheticHolderTruth",
    "SyntheticInitializationFault",
    "SyntheticMotionKeyframe",
    "SyntheticValidationConfig",
    "SyntheticValidationSequence",
    "SyntheticVisibility",
    "generate_synthetic_validation_sequence",
]
