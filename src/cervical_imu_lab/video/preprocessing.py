"""Deterministic, provenance-first preparation of recorded video frames.

The primary execution model is offline processing of immutable recorded
sources. This module prepares observations without changing the selected model's
temporal contract or converting full-sequence inference into causal inference.
It never uses IMU agreement to choose an image representation.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
from threading import RLock
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from cervical_imu_lab.video.io import DecodeRepresentation, VideoFrame, VideoMetadata, VideoReader
from cervical_imu_lab.video.transforms import ImageTransform

type JsonScalar = str | int | float | bool | None


class ProcessingMode(StrEnum):
    OFFLINE_FULL_SEQUENCE = "offline_full_sequence"
    CAUSAL_DIAGNOSTIC = "causal_diagnostic"


class PreprocessingProfile(StrEnum):
    OFF_ORIGINAL = "off_original"
    CUSTOM_DECLARED = "custom_declared"
    LEARNED_RGB_IDENTITY = "learned_rgb_identity"
    CLASSICAL_GRAY = "classical_gray"
    CLASSICAL_GRAY_CLAHE = "classical_gray_clahe"
    CLASSICAL_DENOISE_CLAHE = "classical_denoise_clahe"
    CLASSICAL_SCHARR = "classical_scharr_magnitude"
    CLASSICAL_EDGE_DISTANCE = "classical_edge_distance"
    EXPERIMENTAL_HLG_TO_SRGB = "experimental_hlg_bt2020_to_srgb_fixed_relative"


class ResizeInterpolation(StrEnum):
    AREA = "area"
    LINEAR = "linear"
    CUBIC = "cubic"
    NEAREST = "nearest"


_INTERPOLATION = {
    ResizeInterpolation.AREA: cv2.INTER_AREA,
    ResizeInterpolation.LINEAR: cv2.INTER_LINEAR,
    ResizeInterpolation.CUBIC: cv2.INTER_CUBIC,
    ResizeInterpolation.NEAREST: cv2.INTER_NEAREST,
}
_LEARNED_BACKEND_PREFIXES = (
    "tapir", "bootstapir", "tapnext", "bootstapnext", "cotracker", "spatialtracker"
)
MODEL_INPUT_RESOLUTIONS_BY_BACKEND = {
    backend: frozenset({256, 512})
    for backend in ("tapir", "bootstapir", "tapir_online", "bootstapir_online", "tapnext")
} | {backend: frozenset({256}) for backend in ("tapnext_base", "bootstapnext")}
MODEL_INPUT_RESOLUTION_BACKENDS = frozenset(MODEL_INPUT_RESOLUTIONS_BY_BACKEND)
_CLASSICAL_BACKEND_PREFIXES = (
    "klt",
    "enhanced_klt",
    "advanced_klt",
    "offline_multipass_klt_ecc",
    "ecc",
)


@dataclass(frozen=True, slots=True)
class PreprocessingStep:
    """One named, serializable image operation."""

    name: str
    parameters: tuple[tuple[str, JsonScalar], ...] = ()

    @classmethod
    def create(cls, name: str, **parameters: JsonScalar) -> PreprocessingStep:
        return cls(str(name), tuple(sorted(parameters.items())))

    def params(self) -> dict[str, JsonScalar]:
        return dict(self.parameters)


def _preset_steps(profile: PreprocessingProfile) -> tuple[PreprocessingStep, ...]:
    match profile:
        case (
            PreprocessingProfile.OFF_ORIGINAL
            | PreprocessingProfile.CUSTOM_DECLARED
            | PreprocessingProfile.LEARNED_RGB_IDENTITY
        ):
            return ()
        case PreprocessingProfile.CLASSICAL_GRAY:
            return (PreprocessingStep.create("rgb_to_gray"),)
        case PreprocessingProfile.CLASSICAL_GRAY_CLAHE:
            return (
                PreprocessingStep.create("rgb_to_gray"),
                PreprocessingStep.create("clahe", clip_limit=2.0, tile_grid=8),
            )
        case PreprocessingProfile.CLASSICAL_DENOISE_CLAHE:
            return (
                PreprocessingStep.create("rgb_to_gray"),
                PreprocessingStep.create("gaussian_denoise", kernel=3, sigma=0.8),
                PreprocessingStep.create("clahe", clip_limit=2.0, tile_grid=8),
            )
        case PreprocessingProfile.CLASSICAL_SCHARR:
            return (
                PreprocessingStep.create("rgb_to_gray"),
                PreprocessingStep.create("scharr_magnitude", scale=0.25),
            )
        case PreprocessingProfile.CLASSICAL_EDGE_DISTANCE:
            return (
                PreprocessingStep.create("rgb_to_gray"),
                PreprocessingStep.create("edge_distance", low_threshold=50, high_threshold=150, sigma=3.0),
            )
        case PreprocessingProfile.EXPERIMENTAL_HLG_TO_SRGB:
            return (PreprocessingStep.create("hlg_bt2020_to_srgb", system_gamma=1.2),)


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Complete analytical input configuration for one tracker run."""

    profile: PreprocessingProfile = PreprocessingProfile.OFF_ORIGINAL
    steps: tuple[PreprocessingStep, ...] = ()
    roi_upright_xywh: tuple[int, int, int, int] | None = None
    output_size_wh: tuple[int, int] | None = None
    interpolation: ResizeInterpolation = ResizeInterpolation.AREA
    mode: ProcessingMode = ProcessingMode.OFFLINE_FULL_SEQUENCE
    decode_representation: DecodeRepresentation = DecodeRepresentation.UPRIGHT_RGB24_NATIVE_TRANSFER
    allow_learned_contract_deviation: bool = False
    schema_version: str = "1.0.0"
    # Inference square, independent of prepared-frame resize and source ROI.
    model_input_resolution: int | None = None

    def __post_init__(self) -> None:
        if self.model_input_resolution is not None and (
            type(self.model_input_resolution) is not int or self.model_input_resolution not in (256, 512)
        ):
            raise ValueError("model input resolution must be runtime default, 256 or 512")
        if self.roi_upright_xywh is not None:
            x, y, width, height = self.roi_upright_xywh
            if min(x, y) < 0 or min(width, height) <= 0:
                raise ValueError("ROI origin must be non-negative and ROI dimensions positive")
        if self.output_size_wh is not None and min(self.output_size_wh) <= 0:
            raise ValueError("prepared output dimensions must be positive")
        if not self.steps:
            object.__setattr__(self, "steps", _preset_steps(self.profile))
        if self.profile in {PreprocessingProfile.OFF_ORIGINAL, PreprocessingProfile.LEARNED_RGB_IDENTITY}:
            if self.steps:
                raise ValueError(f"{self.profile.value} must not contain intensity transformations")
        elif self.profile == PreprocessingProfile.CUSTOM_DECLARED:
            if not self.steps:
                raise ValueError("custom_declared requires at least one named processing step")
        elif not self.steps:
            raise ValueError(f"{self.profile.value} requires explicit named processing steps")
        elif self.steps != _preset_steps(self.profile):
            raise ValueError("modified preset steps must use the custom_declared profile")

    @classmethod
    def preset(
        cls,
        profile: PreprocessingProfile | str,
        *,
        roi_upright_xywh: tuple[int, int, int, int] | None = None,
        output_size_wh: tuple[int, int] | None = None,
        interpolation: ResizeInterpolation | str = ResizeInterpolation.AREA,
        mode: ProcessingMode | str = ProcessingMode.OFFLINE_FULL_SEQUENCE,
        allow_learned_contract_deviation: bool = False,
        model_input_resolution: int | None = None,
    ) -> PreprocessingConfig:
        resolved = PreprocessingProfile(profile)
        return cls(
            profile=resolved,
            steps=_preset_steps(resolved),
            roi_upright_xywh=roi_upright_xywh,
            output_size_wh=output_size_wh,
            interpolation=ResizeInterpolation(interpolation),
            mode=ProcessingMode(mode),
            allow_learned_contract_deviation=allow_learned_contract_deviation,
            model_input_resolution=model_input_resolution,
        )

    @classmethod
    def from_canonical_payload(cls, payload: Mapping[str, Any]) -> PreprocessingConfig:
        """Reconstruct one exactly recorded tracker-input configuration."""

        if not isinstance(payload, Mapping):
            raise TypeError("preprocessing configuration payload must be a mapping")
        steps_payload = payload.get("steps", ())
        if not isinstance(steps_payload, (list, tuple)):
            raise ValueError("preprocessing steps must be an ordered sequence")
        steps: list[PreprocessingStep] = []
        for entry in steps_payload:
            if not isinstance(entry, Mapping) or not str(entry.get("name", "")).strip():
                raise ValueError("each preprocessing step requires a declared name")
            parameters = entry.get("parameters", {})
            if not isinstance(parameters, Mapping):
                raise ValueError("preprocessing step parameters must be a mapping")
            steps.append(
                PreprocessingStep.create(
                    str(entry["name"]),
                    **{str(key): value for key, value in parameters.items()},
                )
            )

        def optional_integers(name: str, length: int) -> tuple[int, ...] | None:
            raw = payload.get(name)
            if raw is None:
                return None
            values = tuple(int(value) for value in raw)
            if len(values) != length:
                raise ValueError(f"{name} must contain {length} integer values")
            return values

        roi = optional_integers("roi_upright_xywh", 4)
        output = optional_integers("output_size_wh", 2)
        return cls(
            profile=PreprocessingProfile(str(payload.get("profile", ""))),
            steps=tuple(steps),
            roi_upright_xywh=(
                (int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3]))
                if roi is not None
                else None
            ),
            output_size_wh=(
                (int(output[0]), int(output[1])) if output is not None else None
            ),
            interpolation=ResizeInterpolation(str(payload.get("interpolation", "area"))),
            mode=ProcessingMode(
                str(payload.get("mode", ProcessingMode.OFFLINE_FULL_SEQUENCE.value))
            ),
            decode_representation=DecodeRepresentation(
                str(
                    payload.get(
                        "decode_representation",
                        DecodeRepresentation.UPRIGHT_RGB24_NATIVE_TRANSFER.value,
                    )
                )
            ),
            allow_learned_contract_deviation=bool(
                payload.get("allow_learned_contract_deviation", False)
            ),
            schema_version=str(payload.get("schema_version", "1.0.0")),
            model_input_resolution=payload.get("model_input_resolution"),
        )

    def canonical_payload(self) -> dict[str, Any]:
        payload = {
            "schema_version": self.schema_version,
            "profile": self.profile.value,
            "steps": [
                {"name": step.name, "parameters": dict(step.parameters)} for step in self.steps
            ],
            "roi_upright_xywh": self.roi_upright_xywh,
            "output_size_wh": self.output_size_wh,
            "interpolation": self.interpolation.value,
            "mode": self.mode.value,
            "decode_representation": self.decode_representation.value,
            "allow_learned_contract_deviation": self.allow_learned_contract_deviation,
        }
        # Existing sessions/cache identities remain byte-for-byte compatible.
        if self.model_input_resolution is not None:
            payload["model_input_resolution"] = self.model_input_resolution
        return payload

    @property
    def configuration_sha256(self) -> str:
        encoded = json.dumps(
            self.canonical_payload(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return sha256(encoded).hexdigest()

    def validate_backend(self, backend_id: str) -> None:
        backend = backend_id.strip().casefold().replace("-", "_")
        learned = backend.startswith(_LEARNED_BACKEND_PREFIXES)
        classical = backend.startswith(_CLASSICAL_BACKEND_PREFIXES)
        if self.model_input_resolution is not None and self.model_input_resolution not in (
            MODEL_INPUT_RESOLUTIONS_BY_BACKEND.get(backend, ())
        ):
            if backend in {"tapnext_base", "bootstapnext"}:
                raise ValueError(
                    f"{backend_id} supports only Runtime default or 256 × 256; "
                    "no supported 512 checkpoint is configured for this model variant"
                )
            raise ValueError(
                f"{backend_id} does not support the explicit model input resolution override; "
                "select Runtime default"
            )
        if learned and self.profile not in {
            PreprocessingProfile.OFF_ORIGINAL,
            PreprocessingProfile.LEARNED_RGB_IDENTITY,
        }:
            if not self.allow_learned_contract_deviation:
                raise ValueError(
                    "learned trackers require their official RGB input contract unless an "
                    "experimental contract deviation is explicitly enabled"
                )
        if classical and self.profile == PreprocessingProfile.LEARNED_RGB_IDENTITY:
            raise ValueError("learned RGB identity is not a declared classical-tracker profile")


@dataclass(frozen=True, slots=True, eq=False)
class PreparedFrame:
    source_index: int
    source_pts: int
    timestamp_s: float
    image: NDArray[np.uint8]
    coordinate_transform: ImageTransform
    source_sha256: str
    configuration_sha256: str
    decode_representation: str
    preprocessing_profile: str
    observation_validity: NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        # Cached tracker inputs must not share writable storage with immutable
        # decoded-source observations.
        image = np.ascontiguousarray(self.image, dtype=np.uint8).copy()
        if image.ndim not in {2, 3} or (image.ndim == 3 and image.shape[2] != 3):
            raise ValueError("prepared image must be grayscale or RGB uint8")
        image.setflags(write=False)
        object.__setattr__(self, "image", image)
        if self.observation_validity is not None:
            validity = np.asarray(self.observation_validity, dtype=np.bool_).copy()
            validity.setflags(write=False)
            object.__setattr__(self, "observation_validity", validity)

    def provenance(self) -> dict[str, Any]:
        return {
            "source_index": self.source_index,
            "source_pts": self.source_pts,
            "timestamp_s": self.timestamp_s,
            "source_sha256": self.source_sha256,
            "configuration_sha256": self.configuration_sha256,
            "decode_representation": self.decode_representation,
            "preprocessing_profile": self.preprocessing_profile,
            "coordinate_transform": asdict(self.coordinate_transform),
            "observation_validity_preserved": self.observation_validity is not None,
        }


def _validity_digest(validity: NDArray[np.bool_] | None) -> str:
    if validity is None:
        return "none"
    array = np.ascontiguousarray(validity, dtype=np.bool_)
    return sha256(array.tobytes()).hexdigest()


class PreparedFrameCache:
    """Bounded process-local LRU cache keyed by source content, PTS and config."""

    def __init__(self, max_bytes: int = 256 * 1024 * 1024) -> None:
        if max_bytes <= 0:
            raise ValueError("prepared frame cache capacity must be positive")
        self.max_bytes = int(max_bytes)
        self._items: OrderedDict[tuple[str, int, str, str], PreparedFrame] = OrderedDict()
        self._bytes = 0
        self._lock = RLock()
        self.hits = 0
        self.misses = 0

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._bytes

    @property
    def item_count(self) -> int:
        with self._lock:
            return len(self._items)

    def key(
        self,
        source_sha256: str,
        source_pts: int,
        configuration_sha256: str,
        validity: NDArray[np.bool_] | None,
    ) -> tuple[str, int, str, str]:
        return source_sha256, int(source_pts), configuration_sha256, _validity_digest(validity)

    def get(self, key: tuple[str, int, str, str]) -> PreparedFrame | None:
        with self._lock:
            frame = self._items.get(key)
            if frame is None:
                self.misses += 1
                return None
            self.hits += 1
            self._items.move_to_end(key)
            return frame

    def put(self, key: tuple[str, int, str, str], frame: PreparedFrame) -> None:
        size = int(frame.image.nbytes)
        if frame.observation_validity is not None:
            size += int(frame.observation_validity.nbytes)
        if size > self.max_bytes:
            return
        with self._lock:
            old = self._items.pop(key, None)
            if old is not None:
                self._bytes -= int(old.image.nbytes)
                if old.observation_validity is not None:
                    self._bytes -= int(old.observation_validity.nbytes)
            self._items[key] = frame
            self._bytes += size
            while self._bytes > self.max_bytes:
                _, removed = self._items.popitem(last=False)
                self._bytes -= int(removed.image.nbytes)
                if removed.observation_validity is not None:
                    self._bytes -= int(removed.observation_validity.nbytes)


def _hlg_bt2020_to_srgb(image_rgb: NDArray[np.uint8], *, system_gamma: float) -> NDArray[np.uint8]:
    """Fixed, experimental relative HLG/BT.2020 to display-sRGB transform.

    This is an explicit A/B representation, not a calibrated reconstruction of
    camera radiance.  It uses the ARIB STD-B67 inverse OETF, a fixed HLG system
    gamma, BT.2020-to-sRGB primaries conversion and clipping.
    """

    if image_rgb.ndim != 3:
        raise ValueError("HLG conversion requires an RGB image")
    encoded = image_rgb.astype(np.float32) / 255.0
    a = 0.17883277
    b = 1.0 - 4.0 * a
    c = 0.5 - a * np.log(4.0 * a)
    scene = np.where(
        encoded <= 0.5,
        (encoded * encoded) / 3.0,
        (np.exp((encoded - c) / a) + b) / 12.0,
    )
    luminance = np.maximum(
        0.2627 * scene[..., 0] + 0.6780 * scene[..., 1] + 0.0593 * scene[..., 2],
        1e-8,
    )
    display_2020 = scene * np.power(luminance[..., None], float(system_gamma) - 1.0)
    bt2020_to_srgb = np.asarray(
        (
            (1.660491, -0.587641, -0.072850),
            (-0.124550, 1.132900, -0.008349),
            (-0.018151, -0.100579, 1.118730),
        ),
        dtype=np.float32,
    )
    linear_srgb = np.clip(display_2020 @ bt2020_to_srgb.T, 0.0, 1.0)
    encoded_srgb = np.where(
        linear_srgb <= 0.0031308,
        12.92 * linear_srgb,
        1.055 * np.power(linear_srgb, 1.0 / 2.4) - 0.055,
    )
    return np.asarray(np.rint(np.clip(encoded_srgb, 0.0, 1.0) * 255.0), dtype=np.uint8)


def _apply_step(image: NDArray[np.uint8], step: PreprocessingStep) -> NDArray[np.uint8]:
    params = step.params()
    match step.name:
        case "rgb_to_gray":
            if image.ndim != 3:
                raise ValueError("rgb_to_gray requires an RGB input")
            return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        case "gaussian_denoise":
            kernel = int(params.get("kernel", 3))
            sigma = float(params.get("sigma", 0.8))
            if kernel <= 0 or kernel % 2 == 0:
                raise ValueError("Gaussian kernel must be a positive odd number")
            return cv2.GaussianBlur(image, (kernel, kernel), sigmaX=sigma, sigmaY=sigma)
        case "clahe":
            if image.ndim != 2:
                raise ValueError("CLAHE profile requires a grayscale input")
            tile = int(params.get("tile_grid", 8))
            clip = float(params.get("clip_limit", 2.0))
            return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(image)
        case "scharr_magnitude":
            if image.ndim != 2:
                raise ValueError("Scharr profile requires a grayscale input")
            dx = cv2.Scharr(image, cv2.CV_32F, 1, 0)
            dy = cv2.Scharr(image, cv2.CV_32F, 0, 1)
            magnitude = cv2.magnitude(dx, dy) * float(params.get("scale", 0.25))
            return np.asarray(np.rint(np.clip(magnitude, 0.0, 255.0)), dtype=np.uint8)
        case "edge_distance":
            if image.ndim != 2:
                raise ValueError("edge-distance profile requires a grayscale input")
            edges = cv2.Canny(
                image,
                int(params.get("low_threshold", 50)),
                int(params.get("high_threshold", 150)),
            )
            distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
            sigma = float(params.get("sigma", 3.0))
            proximity = np.exp(-distance / max(sigma, 1e-6)) * 255.0
            return np.asarray(np.rint(np.clip(proximity, 0.0, 255.0)), dtype=np.uint8)
        case "hlg_bt2020_to_srgb":
            return _hlg_bt2020_to_srgb(
                image, system_gamma=float(params.get("system_gamma", 1.2))
            )
        case _:
            raise ValueError(f"unknown preprocessing step: {step.name}")


def _peak_process_memory_bytes() -> int | None:
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        ):
            return int(counters.PeakWorkingSetSize)
    except (AttributeError, OSError):
        return None
    return None


def _peak_vram_bytes() -> int | None:
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
    except (AttributeError, RuntimeError):
        return None
    return None


@dataclass(frozen=True, slots=True)
class PreprocessingRunSummary:
    source_sha256: str
    configuration_sha256: str
    mode: str
    frame_count: int
    first_pts: int | None
    last_pts: int | None
    elapsed_s: float
    output_bytes: int
    cache_hits: int
    cache_misses: int
    peak_cache_bytes: int
    peak_process_memory_bytes: int | None
    peak_vram_bytes: int | None
    cancelled: bool
    pts_preserved: bool = True
    frame_count_preserved: bool = True
    missing_labels_preserved: bool = True


@dataclass(frozen=True, slots=True)
class PreprocessingRun:
    summary: PreprocessingRunSummary
    retained_frames: tuple[PreparedFrame, ...] = ()


class FramePreprocessor:
    """Apply a declared configuration without modifying the source frame."""

    def __init__(self, metadata: VideoMetadata, config: PreprocessingConfig) -> None:
        if metadata.decode_representation != config.decode_representation.value:
            raise ValueError("preprocessing config does not match the reader decode representation")
        self.metadata = metadata
        self.config = config
        self.transform = ImageTransform(
            raw_width=metadata.width_px,
            raw_height=metadata.height_px,
            rotation_degrees=metadata.rotation_deg,
            crop_xywh=config.roi_upright_xywh,
            resize_wh=config.output_size_wh,
        )

    def prepare(
        self,
        frame: VideoFrame,
        *,
        observation_validity: NDArray[np.bool_] | None = None,
        cache: PreparedFrameCache | None = None,
    ) -> PreparedFrame:
        if frame.decode_representation != self.config.decode_representation.value:
            raise ValueError("frame decoder representation differs from preprocessing config")
        cache_key = None
        if cache is not None:
            cache_key = cache.key(
                self.metadata.source_sha256,
                frame.pts,
                self.config.configuration_sha256,
                observation_validity,
            )
            cached = cache.get(cache_key)
            if cached is not None:
                return cached

        image = frame.image_rgb
        if self.config.roi_upright_xywh is not None:
            x, y, width, height = self.config.roi_upright_xywh
            if x + width > image.shape[1] or y + height > image.shape[0]:
                raise ValueError("configured native-pixel ROI lies outside the upright source frame")
            image = image[y : y + height, x : x + width]
        image = np.ascontiguousarray(image)
        for step in self.config.steps:
            image = _apply_step(image, step)
        if self.config.output_size_wh is not None:
            image = cv2.resize(
                image,
                self.config.output_size_wh,
                interpolation=_INTERPOLATION[self.config.interpolation],
            )
        prepared = PreparedFrame(
            source_index=frame.index,
            source_pts=frame.pts,
            timestamp_s=frame.timestamp_s,
            image=image,
            coordinate_transform=self.transform,
            source_sha256=self.metadata.source_sha256,
            configuration_sha256=self.config.configuration_sha256,
            decode_representation=frame.decode_representation,
            preprocessing_profile=self.config.profile.value,
            observation_validity=observation_validity,
        )
        if cache is not None and cache_key is not None:
            cache.put(cache_key, prepared)
        return prepared


def iter_prepared_frames(
    reader: VideoReader,
    config: PreprocessingConfig,
    *,
    frame_indices: Iterable[int] | None = None,
    validity_by_frame: Mapping[int, NDArray[np.bool_]] | None = None,
    cache: PreparedFrameCache | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Iterator[PreparedFrame]:
    """Stream prepared frames for offline processing with bounded memory."""

    preprocessor = FramePreprocessor(reader.metadata, config)
    indices = range(reader.frame_count) if frame_indices is None else frame_indices
    for index_value in indices:
        if cancelled is not None and cancelled():
            break
        index = int(index_value)
        validity = None if validity_by_frame is None else validity_by_frame.get(index)
        yield preprocessor.prepare(reader.frame(index), observation_validity=validity, cache=cache)


def run_preprocessing(
    reader: VideoReader,
    config: PreprocessingConfig,
    *,
    frame_indices: Iterable[int] | None = None,
    validity_by_frame: Mapping[int, NDArray[np.bool_]] | None = None,
    cache: PreparedFrameCache | None = None,
    retain_frames: bool = False,
    consumer: Callable[[PreparedFrame], None] | None = None,
    progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> PreprocessingRun:
    """Run a bounded-memory offline preparation pass with resource provenance."""

    if frame_indices is None:
        indices = tuple(range(reader.frame_count))
    else:
        indices = tuple(int(value) for value in frame_indices)
    cache = cache or PreparedFrameCache()
    initial_hits, initial_misses = cache.hits, cache.misses
    retained: list[PreparedFrame] = []
    observed_pts: list[int] = []
    output_bytes = 0
    peak_cache = cache.current_bytes
    was_cancelled = False
    started = time.perf_counter()
    preprocessor = FramePreprocessor(reader.metadata, config)
    total = len(indices)
    for offset, index in enumerate(indices):
        if cancelled is not None and cancelled():
            was_cancelled = True
            break
        validity = None if validity_by_frame is None else validity_by_frame.get(index)
        frame = preprocessor.prepare(
            reader.frame(index), observation_validity=validity, cache=cache
        )
        observed_pts.append(frame.source_pts)
        output_bytes += int(frame.image.nbytes)
        peak_cache = max(peak_cache, cache.current_bytes)
        if consumer is not None:
            consumer(frame)
        if retain_frames:
            retained.append(frame)
        if progress is not None:
            progress((offset + 1) / max(1, total))
    elapsed = time.perf_counter() - started
    expected_pts = tuple(reader.metadata.presentation_pts[index] for index in indices[: len(observed_pts)])
    if tuple(observed_pts) != expected_pts:
        raise RuntimeError("preprocessing changed source PTS ordering")
    if not was_cancelled and len(observed_pts) != len(indices):
        raise RuntimeError("preprocessing changed the selected frame count")
    summary = PreprocessingRunSummary(
        source_sha256=reader.metadata.source_sha256,
        configuration_sha256=config.configuration_sha256,
        mode=config.mode.value,
        frame_count=len(observed_pts),
        first_pts=observed_pts[0] if observed_pts else None,
        last_pts=observed_pts[-1] if observed_pts else None,
        elapsed_s=float(elapsed),
        output_bytes=output_bytes,
        cache_hits=cache.hits - initial_hits,
        cache_misses=cache.misses - initial_misses,
        peak_cache_bytes=peak_cache,
        peak_process_memory_bytes=_peak_process_memory_bytes(),
        peak_vram_bytes=_peak_vram_bytes(),
        cancelled=was_cancelled,
        frame_count_preserved=was_cancelled or len(observed_pts) == len(indices),
    )
    return PreprocessingRun(summary=summary, retained_frames=tuple(retained))


def iter_ab_prepared_frames(
    reader: VideoReader,
    config_a: PreprocessingConfig,
    config_b: PreprocessingConfig,
    *,
    frame_indices: Iterable[int] | None = None,
    validity_by_frame: Mapping[int, NDArray[np.bool_]] | None = None,
    cache: PreparedFrameCache | None = None,
) -> Iterator[tuple[PreparedFrame, PreparedFrame]]:
    """Yield paired inputs from the same source observations for tracker A/B tests."""

    indices = tuple(range(reader.frame_count)) if frame_indices is None else tuple(frame_indices)
    processor_a = FramePreprocessor(reader.metadata, config_a)
    processor_b = FramePreprocessor(reader.metadata, config_b)
    cache = cache or PreparedFrameCache()
    for index_value in indices:
        index = int(index_value)
        source = reader.frame(index)
        validity = None if validity_by_frame is None else validity_by_frame.get(index)
        a = processor_a.prepare(source, observation_validity=validity, cache=cache)
        b = processor_b.prepare(source, observation_validity=validity, cache=cache)
        if (a.source_index, a.source_pts, a.timestamp_s) != (
            b.source_index,
            b.source_pts,
            b.timestamp_s,
        ):
            raise RuntimeError("A/B preparation did not preserve identical source observations")
        if a.observation_validity is None and b.observation_validity is not None:
            raise RuntimeError("A/B preparation changed missing-data labels")
        if a.observation_validity is not None and b.observation_validity is None:
            raise RuntimeError("A/B preparation changed missing-data labels")
        if a.observation_validity is not None:
            if not np.array_equal(a.observation_validity, b.observation_validity):
                raise RuntimeError("A/B preparation changed missing-data labels")
        yield a, b


__all__ = [
    "FramePreprocessor",
    "PreparedFrame",
    "PreparedFrameCache",
    "PreprocessingConfig",
    "PreprocessingProfile",
    "PreprocessingRun",
    "PreprocessingRunSummary",
    "PreprocessingStep",
    "ProcessingMode",
    "ResizeInterpolation",
    "iter_ab_prepared_frames",
    "iter_prepared_frames",
    "run_preprocessing",
]
