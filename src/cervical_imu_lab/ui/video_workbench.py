"""Scientific video digitisation, holder tracking and IMU-comparison workbench.

Video supplies a documented holder-geometry-referenced 2-D observation.  It is
neither anatomically calibrated ground truth nor an independent comparator when
its initial geometry has also initialized the IMU estimator.
"""

from __future__ import annotations

import json
import traceback
from collections.abc import Mapping, Sequence
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from hashlib import sha256
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, sleep
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab import __version__
from cervical_imu_lab.services.models import RunResult, TrialRecord

from .paired_video_review import PairedVideoReviewWidget
from .plotting import ChainSeries, PlotSeries, ScientificPlotWidget
from .style import (
    COLORS,
    PLOT_COLORS,
    CollapsibleCard,
    badge,
    make_card,
    muted_label,
    section_label,
)
from .video_canvas import SENSOR_IDS, VideoAnnotationCanvas
from .video_observation_status import (
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_PREDICTION_SOURCES,
    NEURAL_BACKENDS,
    REVIEWED_SOURCES,
    observation_display,
)

_BACKEND_FALLBACK = (
    (
        "klt",
        "Enhanced KLT / rigid holder patch",
        True,
        "Rigid-patch consensus, reviewed bidirectional keyframes and separate smoothing.",
    ),
    (
        "advanced_klt",
        "Advanced KLT",
        True,
        "Masked whole-holder ECC, reviewed bidirectional keyframes and separate smoothing.",
    ),
    (
        "offline_multipass_klt_ecc",
        "Offline Multipass KLT/ECC",
        True,
        "Full-sequence forward/reverse tracking, explicit fusion, quality gating and null hypotheses.",
    ),
    (
        "tapir",
        "TAPIR Offline",
        False,
        "Advanced model and isolated PyTorch environment are not installed.",
    ),
    ("bootstapir", "BootsTAPIR Offline", False, "BootsTAPIR runtime is not installed."),
    ("tapir_online", "TAPIR Online / causal", False, "Causal TAPIR runtime is not installed."),
    ("bootstapir_online", "BootsTAPIR Online / causal", False, "Causal BootsTAPIR runtime is not installed."),
    ("tapnext_base", "TAPNext Online / causal", False, "Original causal TAPNext runtime is not installed."),
    ("bootstapnext", "BootsTAPNext Online / causal", False, "Causal BootsTAPNext runtime is not installed."),
    (
        "tapnext",
        "TAPNext++",
        False,
        "Advanced model and isolated PyTorch environment are not installed.",
    ),
    (
        "cotracker3",
        "CoTracker3",
        False,
        "Model is not installed; non-commercial checkpoint terms require review.",
    ),
    (
        "spatialtrackerv2",
        "SpatialTrackerV2",
        False,
        "Separate Python 3.11 model environment is not installed; inferred depth is not measured.",
    ),
)

_OFFLINE_MULTIPASS_BACKEND_ID = "offline_multipass_klt_ecc"
_REVIEWED_KLT_BACKEND_IDS = frozenset({"klt", "advanced_klt", _OFFLINE_MULTIPASS_BACKEND_ID})
_REVIEWED_KEYFRAME_BACKEND_IDS = _REVIEWED_KLT_BACKEND_IDS | {"tapnext"}
_SEEKABLE_TRACK_VIDEO_BACKEND_IDS = _REVIEWED_KLT_BACKEND_IDS
_LEGACY_SMOOTHING_BACKEND_IDS = frozenset({"klt", "advanced_klt"})


class _OpenCVReader:
    """Display-only fallback when the timestamp-preserving reader is unavailable."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            raise ValueError(f"cannot decode video file: {self.path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.metadata = SimpleNamespace(
            source_path=self.path,
            width_px=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height_px=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=frame_count,
            duration_s=frame_count / fps,
            rotation_deg=float(capture.get(cv2.CAP_PROP_ORIENTATION_META)),
            average_rate_hz=fps,
            time_base_s=1.0 / fps,
            start_time_s=0.0,
            backend="opencv_approximate_timestamps",
        )
        self._capture = capture
        self._next_index = 0

    def frame(self, index: int) -> SimpleNamespace:
        if self._capture is None:
            self._capture = cv2.VideoCapture(str(self.path))
            if not self._capture.isOpened():
                raise ValueError(f"cannot decode video file: {self.path}")
            self._next_index = 0
        index = max(0, min(int(index), self.metadata.frame_count - 1))
        if index != self._next_index:
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self._capture.read()
        if not ok:
            raise ValueError(f"cannot decode frame {index} in {self.path.name}")
        self._next_index = index + 1
        return SimpleNamespace(
            index=index,
            pts=index,
            timestamp_s=index / self.metadata.average_rate_hz,
            image_rgb=cv2.cvtColor(image, cv2.COLOR_BGR2RGB),
        )

    def frame_at_time(self, seconds: float) -> SimpleNamespace:
        return self.frame(round(seconds * self.metadata.average_rate_hz))

    def timestamps(self) -> np.ndarray:
        return np.arange(self.metadata.frame_count, dtype=float) / self.metadata.average_rate_hz

    def iter_frames(self, start: int = 0, stop: int | None = None, stride: int = 1):
        limit = self.metadata.frame_count if stop is None else min(stop, self.metadata.frame_count)
        for index in range(max(0, start), limit, max(1, stride)):
            yield self.frame(index)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


class _TrackingWorkerSignals(QObject):
    progress = Signal(int, str)
    result = Signal(object)
    failed = Signal(str, str)
    finished = Signal()


class _Model3DWorkerSignals(QObject):
    progress = Signal(int, str)
    result = Signal(object)
    failed = Signal(str, str)
    finished = Signal()


@dataclass(frozen=True, slots=True)
class _Model3DPreviewResult:
    asset: object
    mesh: object


@dataclass(frozen=True, slots=True)
class _Model3DDiagnosticResult:
    bundle: object
    archive_path: Path
    input_tracking_sha256: str
    request_sha256: str
    reuse_summary: str = ""


class _Model3DPreviewWorker(QRunnable):
    """Tessellate the immutable STEP for reviewed landmark picking off the GUI thread."""

    def __init__(self, *, step_path: Path, cache_directory: Path, cancel_event: Event) -> None:
        super().__init__()
        self.signals = _Model3DWorkerSignals()
        self.step_path = step_path
        self.cache_directory = cache_directory
        self.cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            from cervical_imu_lab.video.model3d import (
                ingest_holder_step,
                tessellate_holder_asset,
            )

            self.signals.progress.emit(5, "Hashing and registering Holder.STEP")
            asset = ingest_holder_step(self.step_path)
            if self.cancel_event.is_set():
                return
            self.signals.progress.emit(20, "Tessellating the real STEP model with FreeCAD")
            mesh = tessellate_holder_asset(
                asset,
                self.cache_directory,
                cancelled=self.cancel_event.is_set,
            )
            if self.cancel_event.is_set():
                return
            self.signals.progress.emit(100, "Hash-bound STEP preview ready")
            self.signals.result.emit(_Model3DPreviewResult(asset=asset, mesh=mesh))
        except Exception as exc:
            if not self.cancel_event.is_set():
                self.signals.failed.emit(str(exc), traceback.format_exc())
        finally:
            self.signals.finished.emit()


class _Model3DDiagnosticWorker(QRunnable):
    """Build and persist the diagnostic sidecar while proving input immutability."""

    def __init__(
        self,
        *,
        tracking_result: object,
        workflow_request: object,
        archive_path: Path,
        cancel_event: Event,
        previous_sidecar: tuple[Path, str] | None = None,
    ) -> None:
        super().__init__()
        self.signals = _Model3DWorkerSignals()
        self.tracking_result = tracking_result
        self.workflow_request = workflow_request
        self.archive_path = archive_path
        self.cancel_event = cancel_event
        self.previous_sidecar = previous_sidecar

    @Slot()
    def run(self) -> None:
        try:
            from cervical_imu_lab.video.model3d import (
                run_model3d_diagnostic_workflow,
                save_model3d_bundle_zip,
                tracking_result_sha256,
            )

            self.signals.progress.emit(0, "Checking tracking inputs")
            input_hash = tracking_result_sha256(self.tracking_result)
            previous_bundle = None
            reuse_note = ""
            reuse_unavailable = "no previous model" if self.previous_sidecar is None else ""
            if self.previous_sidecar is not None:
                from zipfile import BadZipFile

                from cervical_imu_lab.video.model3d import load_model3d_bundle_zip

                self.signals.progress.emit(0, "Verifying previous sidecar for incremental reuse")
                try:
                    previous_bundle = load_model3d_bundle_zip(self.previous_sidecar[0])
                    if previous_bundle.bundle_sha256 != self.previous_sidecar[1]:
                        raise ValueError("Previous sidecar identity changed")
                except (OSError, ValueError, RuntimeError, KeyError, TypeError, BadZipFile) as exc:
                    previous_bundle = None
                    reuse_unavailable = (
                        "previous model file missing" if isinstance(exc, FileNotFoundError)
                        else "previous model could not be read or verified"
                    )
                    self.signals.progress.emit(0, "Previous sidecar unavailable or invalid; full rebuild")
            if self.cancel_event.is_set():
                return

            def progress(stage: str, completed: int, total: int, message: str) -> None:
                nonlocal reuse_note
                if stage == "reuse":
                    reuse_note = f"{completed:,} reused / {total - completed:,} recalculated"
                    if reuse_unavailable:
                        reuse_note += " · " + reuse_unavailable
                    self.signals.progress.emit(35, "Overlap · " + reuse_note)
                    return
                if stage == "overlap_frames":
                    fraction = 0.0 if total <= 0 else completed / total
                    percentage = 35 + round(58 * max(0.0, min(1.0, fraction)))
                    detail = f"Overlap · {completed:,}/{total:,} frames"
                    if reuse_note:
                        detail += " · " + reuse_note
                else:
                    percentage = {
                        "discover": 5,
                        "ingest": 12,
                        "tessellate": 27,
                        "pose": 35,
                        "overlap": 94,
                    }.get(stage, 0)
                    # Workflow callbacks mark a completed step; name the work that follows.
                    detail = {
                        "discover": "Registering CAD",
                        "ingest": "Preparing CAD mesh",
                        "tessellate": "Calculating holder poses",
                        "pose": "Preparing overlap analysis",
                        "overlap": "Checking results",
                    }.get(stage, str(message))
                self.signals.progress.emit(percentage, detail)

            bundle = run_model3d_diagnostic_workflow(
                self.tracking_result,
                self.workflow_request,
                cancelled=self.cancel_event.is_set,
                progress=progress,
                previous_bundle=previous_bundle,
            )
            if self.cancel_event.is_set():
                return
            if tracking_result_sha256(self.tracking_result) != input_hash:
                raise RuntimeError("primary tracking evidence changed while the diagnostic sidecar was built")
            self.signals.progress.emit(96, "Saving sidecar")
            archive = save_model3d_bundle_zip(
                bundle,
                self.archive_path,
                cancelled=self.cancel_event.is_set,
            )
            if self.cancel_event.is_set():
                return
            self.signals.progress.emit(100, "Completed" + (" · " + reuse_note if reuse_note else ""))
            self.signals.result.emit(
                _Model3DDiagnosticResult(
                    bundle=bundle,
                    archive_path=archive,
                    input_tracking_sha256=input_hash,
                    request_sha256=str(self.workflow_request.request_sha256),
                    reuse_summary=reuse_note,
                )
            )
        except Exception as exc:
            if not self.cancel_event.is_set():
                self.signals.failed.emit(str(exc), traceback.format_exc())
        finally:
            self.signals.finished.emit()


@dataclass(frozen=True, slots=True)
class _PairedABResult:
    result_a: object | None
    result_b: object | None
    profile_a: str
    profile_b: str
    metrics: Mapping[str, object]
    run_id: str
    descriptor: Mapping[str, object]
    review: object | None = None
    geometry_evidence_a: object | None = None
    geometry_evidence_b: object | None = None
    multipass_evidence_a: object | None = None
    multipass_evidence_b: object | None = None


def _paired_branch_label(paired: _PairedABResult, suffix: str) -> str:
    profile = paired.profile_a if suffix == "a" else paired.profile_b
    config = dict(paired.descriptor.get(f"configuration_{suffix}", {}))
    other = dict(paired.descriptor.get(f"configuration_{'b' if suffix == 'a' else 'a'}", {}))
    if "model_input_resolution" not in config and "model_input_resolution" not in other:
        return profile
    resolution = config.get("model_input_resolution")
    window = f"{resolution} × {resolution}" if resolution is not None else "runtime default"
    return f"{profile} · window {window}"


def _resolve_saved_backend_identity(
    payload: Mapping[str, object], envelope: Mapping[str, object] | None = None,
) -> tuple[str, str, str]:
    """Resolve legacy selection without changing saved trajectories or A/B hashes."""
    backend = str(payload.get("tracking_backend", ""))
    identity = dict(payload.get("tracking_backend_identity") or {})
    if identity.get("schema") == "separate_tracker_choices.v1":
        note = str(identity.get("compatibility_note", ""))
        return backend, note, str(identity.get("resolution", "explicit_selection"))
    if backend != "tapir":
        return backend, "", "explicit_selection"
    variants: set[str] = set()

    def inspect_evidence(record: object) -> None:
        if not isinstance(record, Mapping):
            return
        declared_id = str(record.get("backend_id", "tapir"))
        if declared_id not in {"tapir", "bootstapir"}:
            return
        runtime = record.get("runtime", record)
        if isinstance(runtime, Mapping):
            variant = str(runtime.get("model_variant", "")).casefold()
            if "bootstapir" in variant:
                variants.add("bootstapir")
            elif "tapir" in variant:
                variants.add("tapir")
        metadata = record.get("metadata")
        if isinstance(metadata, Mapping):
            inspect_evidence(metadata)

    for source in (payload, envelope or {}):
        for key in ("tracking_backend_runtime", "runtime", "tracking_result", "tracking_summary"):
            inspect_evidence(source.get(key))
    if variants == {"bootstapir"}:
        return "bootstapir", (
            "Legacy TAPIR / BootsTAPIR selection restored as BootsTAPIR Offline from saved identity "
            "evidence. Saved result identities and A/B provenance are unchanged."
        ), "legacy_bootstapir_resolved"
    if variants == {"tapir"}:
        return (
            "tapir", "Legacy TAPIR selection confirmed by saved plain-TAPIR runtime evidence.",
            "legacy_tapir_resolved",
        )
    return "tapir", (
        "Legacy 'tapir' selection has ambiguous TAPIR / BootsTAPIR identity. Choose the intended "
        "algorithm explicitly before rerunning; exact algorithm replay is unverified. "
        "Saved results and A/B provenance are unchanged."
    ), "ambiguous_legacy"


def _paired_factor_classification(descriptor: Mapping[str, object]) -> dict[str, object]:
    config_a = dict(descriptor.get("configuration_a") or {})
    config_b = dict(descriptor.get("configuration_b") or {})
    window_differs = (
        config_a.pop("model_input_resolution", None) != config_b.pop("model_input_resolution", None)
    )
    configuration_differs = (
        descriptor.get("configuration_sha256_a") != descriptor.get("configuration_sha256_b")
    )
    preparation_differs = config_a != config_b
    if not config_a and not config_b and not window_differs:
        preparation_differs = configuration_differs
    geometry_differs = (
        descriptor.get("geometry_configuration_sha256_a") !=
        descriptor.get("geometry_configuration_sha256_b")
    )
    checkpoint_differs = bool(descriptor.get("model_checkpoint_factor_differs", False))
    changes = [name for name, changed in (
        ("input_preprocessing", preparation_differs),
        ("model_input_resolution", window_differs),
        ("geometry_assistance", geometry_differs),
        ("model_checkpoint", checkpoint_differs),
    ) if changed]
    return {
        "preprocessing_factor_differs": bool(configuration_differs),
        "input_preprocessing_factor_differs": bool(preparation_differs),
        "model_input_resolution_factor_differs": bool(window_differs),
        "geometry_factor_differs": bool(geometry_differs),
        "model_checkpoint_factor_differs": checkpoint_differs,
        "changed_factor_names": changes,
        "one_factor_at_a_time": len(changes) == 1,
        "comparison_confounded_by_multiple_changed_factors": len(changes) > 1,
    }


class _RuntimeResourceSampler:
    """Measure per-run process RSS and CUDA peaks without inventing missing values."""

    def __init__(self) -> None:
        self._stop = Event()
        self._thread: Thread | None = None
        self._peak_rss_bytes: int | None = None
        self._torch: Any = None

    def start(self) -> None:
        try:
            import psutil

            process = psutil.Process()
            self._peak_rss_bytes = int(process.memory_info().rss)

            def sample() -> None:
                while not self._stop.is_set():
                    try:
                        current = int(process.memory_info().rss)
                    except (AttributeError, OSError):
                        return
                    self._peak_rss_bytes = max(self._peak_rss_bytes or current, current)
                    sleep(0.01)

            self._thread = Thread(target=sample, name="tracking-rss-sampler", daemon=True)
            self._thread.start()
        except (ImportError, AttributeError, OSError):
            self._peak_rss_bytes = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                self._torch = torch
        except (ImportError, AttributeError, RuntimeError):
            self._torch = None

    def finish(self) -> dict[str, int | None | bool]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        peak_vram: int | None = None
        if self._torch is not None:
            try:
                peak_vram = int(self._torch.cuda.max_memory_allocated())
            except (AttributeError, RuntimeError):
                peak_vram = None
        return {
            "peak_rss_bytes": self._peak_rss_bytes,
            "peak_vram_bytes": peak_vram,
            "rss_peak_measured": self._peak_rss_bytes is not None,
            "vram_peak_measured": peak_vram is not None,
            "sampling_interval_s": 0.01,
        }


def _stable_ab_value(value: object) -> object:
    """Return a deterministic JSON value for immutable A/B run identity."""

    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: _stable_ab_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {
            str(key): _stable_ab_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, np.ndarray):
        return _stable_ab_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [_stable_ab_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_stable_ab_value(item) for item in value)
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, str | int | float | bool):
        return enum_value
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def _ab_payload_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        _stable_ab_value(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


class _TrackingWorker(QRunnable):
    def __init__(
        self,
        *,
        path: Path,
        edges: Sequence[object],
        profile: object,
        backend_id: str,
        start_frame: int,
        stop_frame: int,
        cancel_event: Event,
        tracking_config: object | None = None,
        reviewed_keyframes: Mapping[int, Sequence[object]] | None = None,
        preprocessing_config: object | None = None,
        use_prepared_cache: bool = True,
        reuse_pass_cache: bool = True,
        processing_mode: str = "offline_full_sequence",
        tapnext_correction_mode: str = "forward_backward",
        sensor_center_offset_applied: bool = True,
        plausibility_configuration: Mapping[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.signals = _TrackingWorkerSignals()
        self.path = path
        self.edges = tuple(edges)
        self.profile = profile
        self.backend_id = backend_id
        self.start_frame = start_frame
        self.stop_frame = stop_frame
        self.cancel_event = cancel_event
        self.tracking_config = tracking_config
        self.reviewed_keyframes = {
            int(frame): tuple(edges) for frame, edges in (reviewed_keyframes or {}).items()
        }
        self.preprocessing_config = preprocessing_config
        self.use_prepared_cache = bool(use_prepared_cache)
        self.reuse_pass_cache = bool(reuse_pass_cache)
        self.processing_mode = str(processing_mode)
        self.tapnext_correction_mode = str(tapnext_correction_mode)
        self.sensor_center_offset_applied = bool(sensor_center_offset_applied)
        from cervical_imu_lab.video.plausibility import config_from_payload

        self.plausibility_configuration = config_from_payload(plausibility_configuration).payload()
        self.offline_multipass_result: Any = None
        self.geometry_assisted_tracking: Any = None

    @Slot()
    def run(self) -> None:
        reader: Any = None
        from cervical_imu_lab.video.processing_log import CURRENT, ProcessingLog, measure
        timing_log = ProcessingLog.create(backend=self.backend_id, source=str(self.path),
                                         first_frame=self.start_frame, last_frame=self.stop_frame,
                                         reviewed_frames=sorted(self.reviewed_keyframes))
        timing_token = CURRENT.set(timing_log)
        outcome = "failed"
        resource_sampler = _RuntimeResourceSampler()
        resources: dict[str, int | None | bool | float] | None = None
        try:
            from cervical_imu_lab.video.io import VideoReader
            from cervical_imu_lab.video.prepared_tracking import (
                PreparedTrackingReader,
                map_edges_to_prepared,
                map_offline_multipass_result_to_upright,
                map_tracking_result_to_upright,
                shared_prepared_frame_cache,
            )
            from cervical_imu_lab.video.preprocessing import (
                PreprocessingConfig,
                PreprocessingProfile,
            )

            with measure("video_open_identity_and_timestamps"):
                reader = VideoReader(self.path)
            if "opencv" in str(getattr(reader.metadata, "backend", "")).lower():
                raise ValueError(
                    "scientific tracking requires true video presentation timestamps; "
                    "frame-index/FPS fallback is display-only"
                )

            preprocessing = self.preprocessing_config
            if preprocessing is None:
                preprocessing = PreprocessingConfig.preset(PreprocessingProfile.OFF_ORIGINAL)
            from cervical_imu_lab.video.preprocessing import ProcessingMode
            from cervical_imu_lab.video.tracking_execution import execution_plan

            execution = execution_plan(self.backend_id, self.reviewed_keyframes,
                                      tapnext_correction_mode=self.tapnext_correction_mode)
            if execution["blocked_reason"]:
                raise ValueError(execution["blocked_reason"])
            for frame, edges in self.reviewed_keyframes.items():
                if (not self.start_frame < frame <= self.stop_frame or not edges
                        or any(not edge.visible or edge.frame_index != frame for edge in edges)):
                    raise ValueError(
                        f"Reviewed frame {frame} is outside the interval or lacks visible matching anchors; "
                        "reviewed corrections will not be silently ignored")
            requested_mode = self.processing_mode
            self.processing_mode = execution["processing_mode"]
            preprocessing = replace(preprocessing, mode=ProcessingMode(self.processing_mode))
            preprocessing.validate_backend(self.backend_id)
            timing_log.event("input_configuration", source_video_sha256=str(getattr(reader.metadata, "source_sha256", "")),
                             preprocessing=preprocessing.canonical_payload(),
                             prepared_cache=self.use_prepared_cache, execution=execution)
            cache = shared_prepared_frame_cache() if self.use_prepared_cache else None
            prepared_reader = PreparedTrackingReader(reader, preprocessing, cache=cache)
            tracking_profile = self.profile
            if self.profile.reference_edge_length_px is not None:
                from cervical_imu_lab.video.prepared_tracking import common_reference_pixel_scale

                tracking_profile = replace(
                    self.profile, reference_edge_length_px=self.profile.reference_edge_length_px *
                    common_reference_pixel_scale(prepared_reader))
            prepared_edges = map_edges_to_prepared(list(self.edges), prepared_reader)
            prepared_keyframes = {
                frame: map_edges_to_prepared(list(edges), prepared_reader)
                for frame, edges in self.reviewed_keyframes.items()
            }

            from cervical_imu_lab.video.backends.klt import KLTTracker
            from cervical_imu_lab.video.backends.neural import (
                NeuralPointTrackerBackend,
                NeuralTrackingProgress,
            )

            if self.backend_id not in ("klt", "opencv_klt", "lucas_kanade"):
                from cervical_imu_lab.video.backends.registry import get_backend

                candidate = get_backend(self.backend_id, config=self.tracking_config)
                tracker = candidate() if isinstance(candidate, type) else candidate
            else:
                tracker = KLTTracker(config=self.tracking_config)

            frame_total = max(1, self.stop_frame - self.start_frame + 1)
            started = perf_counter()
            resource_sampler.start()

            def report(*values: object) -> None:
                numeric = next((value for value in values if isinstance(value, int | float)), 0)
                if isinstance(numeric, int):
                    fraction = numeric / frame_total
                else:
                    numeric = float(numeric)
                    fraction = numeric if numeric <= 1.0 else numeric / frame_total
                message = next((value for value in values if isinstance(value, str)), "Tracking holder edges")
                # Completion belongs to the GUI after it accepts and displays results.
                self.signals.progress.emit(min(99, round(max(0.0, min(1.0, fraction)) * 100.0)), str(message))

            def report_stage(event: NeuralTrackingProgress) -> None:
                if event.stage == "preparing":
                    total = event.total if event.total is not None else frame_total
                    message = (
                        f"{event.backend_name} · Preparing video frames: "
                        f"{event.completed:,} / {total:,}"
                    )
                elif event.stage == "inference":
                    message = f"{event.backend_name} inference running…"
                    if event.detail:
                        message += f" {event.detail}"
                else:
                    message = f"{event.backend_name} · Finalizing tracking results…"
                # There is no measured mapping from stage counts to total runtime.
                self.signals.progress.emit(-1, message)

            if self.backend_id in _SEEKABLE_TRACK_VIDEO_BACKEND_IDS and hasattr(tracker, "track_video"):
                result = tracker.track_video(
                    prepared_reader,
                    prepared_edges,
                    tracking_profile,
                    start_frame=self.start_frame,
                    stop_frame=self.stop_frame,
                    reviewed_keyframes=prepared_keyframes,
                    progress=report,
                    cancelled=self.cancel_event.is_set,
                )
            else:
                frames = prepared_reader.iter_frames(start=self.start_frame, stop=self.stop_frame + 1)
                neural = isinstance(tracker, NeuralPointTrackerBackend)
                result = tracker.track(
                    frames,
                    prepared_edges,
                    tracking_profile,
                    progress=None if neural else report,
                    cancelled=self.cancel_event.is_set,
                    **({"stage_progress": report_stage,
                        "model_input_resolution": preprocessing.model_input_resolution,
                        "reuse_pass_cache": self.reuse_pass_cache,
                        "cache_context": {"source_sha256": str(getattr(reader.metadata, "source_sha256", "")),
                                          "preprocessing": preprocessing.canonical_payload(),
                                          "sensor_ids": [edge.sensor_id for edge in self.edges]}} if neural else {}),
                    **({"reviewed_keyframes": prepared_keyframes,
                        "correction_mode": self.tapnext_correction_mode} if self.backend_id == "tapnext" else {}),
                )
            self.signals.progress.emit(-1, "Finalizing tracking results…")
            elapsed_s = float(perf_counter() - started)
            timing_log.event("backend_tracking_inclusive", "end", elapsed_s=elapsed_s, status="complete")
            finalization_started = perf_counter()
            resources = resource_sampler.finish()
            run_metadata = {
                "processing_log_directory": str(timing_log.directory),
                "shared_initial_geometry": getattr(self, "shared_initial_geometry", None),
                "requested_tracking_scope": getattr(self, "shared_tracking_scope", None),
                "processing_mode": self.processing_mode,
                "execution_plan": execution,
                "tapnext_correction_mode": execution["tapnext_correction_mode"],
                "legacy_requested_processing_mode": requested_mode,
                "elapsed_s": elapsed_s,
                "sensor_center_offset_applied": self.sensor_center_offset_applied,
                "measured_2d_geometry_assistance": False,
                "resources": resources,
                "analysis_start_frame": self.start_frame,
                "analysis_stop_frame": self.stop_frame,
                "stage_k_execution_configuration": {
                    "backend_id": self.backend_id,
                    "preprocessing_profile_id": str(preprocessing.profile.value),
                    "software_version": __version__,
                    "settings": {
                        "tracking": _stable_ab_value(self.tracking_config),
                        "preprocessing": preprocessing.canonical_payload(),
                        "sensor_center_offset_applied": self.sensor_center_offset_applied,
                        "rigid_geometry_assistance": False,
                        "tapnext_correction_mode": execution["tapnext_correction_mode"],
                    },
                },
            }
            if self.backend_id == _OFFLINE_MULTIPASS_BACKEND_ID and hasattr(result, "fused"):
                self.offline_multipass_result = map_offline_multipass_result_to_upright(
                    result,
                    prepared_reader,
                    extra_metadata=run_metadata,
                )
                result = self.offline_multipass_result.fused
            else:
                result = map_tracking_result_to_upright(
                    result,
                    prepared_reader,
                    extra_metadata=run_metadata,
                )
            if self.backend_id in NEURAL_BACKENDS:
                from cervical_imu_lab.video.plausibility import apply_plausibility

                result = apply_plausibility(result, self.plausibility_configuration)
            reader.assert_source_unchanged(verify_content=False)
            timing_log.event("map_and_finalize_result", "end",
                             elapsed_s=perf_counter() - finalization_started, status="complete")
            if not self.cancel_event.is_set():
                outcome = "complete"
                self.signals.result.emit(result)
        except Exception as exc:
            timing_log.event("tracking_error", "failed", error=str(exc), traceback=traceback.format_exc())
            if not self.cancel_event.is_set():
                self.signals.failed.emit(str(exc), traceback.format_exc())
        finally:
            try:
                if resources is None:
                    resource_sampler.finish()
                if reader is not None and hasattr(reader, "close"):
                    with measure("close_video_reader"):
                        reader.close()
            finally:
                timing_log.event("attempt", "end", elapsed_s=perf_counter() - timing_log.started,
                                 status="cancelled" if self.cancel_event.is_set() else outcome)
                CURRENT.reset(timing_token)
                self.signals.finished.emit()


def _paired_tracking_metrics(first: object, second: object) -> dict[str, object]:
    first_indices = np.asarray(first.frame_indices, dtype=np.int64)
    second_indices = np.asarray(second.frame_indices, dtype=np.int64)
    first_times = np.asarray(first.timestamps_s, dtype=np.float64)
    second_times = np.asarray(second.timestamps_s, dtype=np.float64)
    if not np.array_equal(first_indices, second_indices) or not np.allclose(
        first_times, second_times, rtol=0.0, atol=1.0e-12
    ):
        raise ValueError("paired A/B tracking did not retain identical frames and PTS")
    if tuple(first.sensor_ids) != tuple(second.sensor_ids):
        raise ValueError("paired A/B tracking changed holder identities")
    estimand_fields = (
        "edge_height_mm",
        "center_offset_parallel_mm",
        "center_offset_normal_mm",
        "facing_sign",
    )
    estimand_a = tuple(getattr(first.profile, field) for field in estimand_fields)
    estimand_b = tuple(getattr(second.profile, field) for field in estimand_fields)
    if estimand_a != estimand_b:
        raise ValueError("paired A/B branches do not report the same declared sensor-centre estimand")
    valid_a = np.asarray(first.valid, dtype=bool)
    valid_b = np.asarray(second.valid, dtype=bool)
    common = valid_a & valid_b
    centre_delta = np.linalg.norm(np.asarray(first.centers_xy) - np.asarray(second.centers_xy), axis=2)
    endpoint_delta = np.mean(
        np.linalg.norm(np.asarray(first.endpoints_xy) - np.asarray(second.endpoints_xy), axis=3),
        axis=2,
    )

    def distribution(values: np.ndarray, mask: np.ndarray) -> dict[str, float | int | None]:
        selected = np.asarray(values[mask], dtype=np.float64)
        selected = selected[np.isfinite(selected)]
        if not selected.size:
            return {"n": 0, "median": None, "p95": None, "maximum": None}
        return {
            "n": int(selected.size),
            "median": float(np.median(selected)),
            "p95": float(np.percentile(selected, 95.0)),
            "maximum": float(np.max(selected)),
        }

    preprocessing_a = dict(first.metadata.get("tracker_input_preprocessing", {}))
    preprocessing_b = dict(second.metadata.get("tracker_input_preprocessing", {}))
    source_sha256_a = str(preprocessing_a.get("source_sha256", ""))
    source_sha256_b = str(preprocessing_b.get("source_sha256", ""))
    if len(source_sha256_a) != 64 or source_sha256_a != source_sha256_b:
        raise ValueError("paired A/B tracking did not retain one immutable source identity")
    return {
        "scientific_scope": "paired_video_method_disagreement_not_accuracy",
        "frame_count": int(first_indices.size),
        "holder_count": len(first.sensor_ids),
        "common_valid_holder_frames": int(np.count_nonzero(common)),
        "centre_disagreement_px": distribution(centre_delta, common),
        "edge_disagreement_px": distribution(endpoint_delta, common),
        "missing_rate_a": float(1.0 - np.mean(valid_a)) if valid_a.size else 1.0,
        "missing_rate_b": float(1.0 - np.mean(valid_b)) if valid_b.size else 1.0,
        "validity_disagreement_rate": float(np.mean(valid_a != valid_b)) if valid_a.size else 0.0,
        "uses_imu_for_selection": False,
        "source_sha256": source_sha256_a,
        "same_source_sha256": True,
        "same_output_estimand": True,
        "output_estimand": {
            field: _stable_ab_value(value) for field, value in zip(estimand_fields, estimand_a, strict=True)
        },
        "source_frames_and_pts_identical": True,
        "configuration_sha256_a": preprocessing_a.get("configuration_sha256"),
        "configuration_sha256_b": preprocessing_b.get("configuration_sha256"),
        "configuration_a": dict(preprocessing_a.get("configuration", {})),
        "configuration_b": dict(preprocessing_b.get("configuration", {})),
    }


def _tracking_disagreement_review_candidates(
    first: object,
    second: object,
    *,
    endpoint_threshold_px: float = 5.0,
) -> tuple[dict[str, object], ...]:
    """Schedule human review from disagreement; never fuse trackers or call either truth."""

    if str(first.backend_id) == str(second.backend_id):
        return ()
    if not np.array_equal(first.frame_indices, second.frame_indices):
        return ()
    if not np.allclose(first.timestamps_s, second.timestamps_s, rtol=0.0, atol=1.0e-12):
        return ()
    if tuple(first.sensor_ids) != tuple(second.sensor_ids):
        return ()
    profile_fields = (
        "edge_height_mm",
        "center_offset_parallel_mm",
        "center_offset_normal_mm",
        "facing_sign",
    )
    if any(getattr(first.profile, field) != getattr(second.profile, field) for field in profile_fields):
        return ()
    valid_a = np.asarray(first.valid, dtype=bool)
    valid_b = np.asarray(second.valid, dtype=bool)
    delta = np.max(
        np.linalg.norm(np.asarray(first.endpoints_xy) - np.asarray(second.endpoints_xy), axis=3),
        axis=2,
    )
    output: list[dict[str, object]] = []
    for row, frame_index in enumerate(first.frame_indices):
        for column, sensor_id in enumerate(first.sensor_ids):
            validity_mismatch = bool(valid_a[row, column] != valid_b[row, column])
            finite_delta = float(delta[row, column])
            excessive = (
                bool(valid_a[row, column] and valid_b[row, column])
                and np.isfinite(finite_delta)
                and finite_delta > endpoint_threshold_px
            )
            if not validity_mismatch and not excessive:
                continue
            output.append(
                {
                    "frame_index": int(frame_index),
                    "presentation_time_s": float(first.timestamps_s[row]),
                    "sensor_id": str(sensor_id),
                    "backend_a": str(first.backend_id),
                    "backend_b": str(second.backend_id),
                    "reason": (
                        "validity_disagreement" if validity_mismatch else "endpoint_disagreement_threshold"
                    ),
                    "maximum_endpoint_disagreement_px": (finite_delta if np.isfinite(finite_delta) else None),
                    "threshold_px": float(endpoint_threshold_px),
                    "action": "investigator_review_requested",
                    "trackers_averaged": False,
                    "accuracy_claimed": False,
                }
            )
    return tuple(output)


class _ABTrackingWorker(QRunnable):
    """Run two declared configurations against identical source observations."""

    def __init__(
        self,
        worker_a: _TrackingWorker,
        worker_b: _TrackingWorker,
        *,
        run_id: str,
        descriptor: Mapping[str, object],
    ) -> None:
        super().__init__()
        self.signals = _TrackingWorkerSignals()
        self.worker_a = worker_a
        self.worker_b = worker_b
        self.path = worker_a.path
        self.start_frame = worker_a.start_frame
        self.stop_frame = worker_a.stop_frame
        self.profile = worker_a.profile
        self.run_id = str(run_id)
        self.descriptor = dict(descriptor)

    @staticmethod
    def _run_direct(worker: _TrackingWorker, progress_slot: object) -> object:
        results: list[object] = []
        failures: list[tuple[str, str]] = []
        worker.signals.result.connect(results.append, Qt.ConnectionType.DirectConnection)
        worker.signals.failed.connect(
            lambda message, details: failures.append((message, details)),
            Qt.ConnectionType.DirectConnection,
        )
        worker.signals.progress.connect(progress_slot, Qt.ConnectionType.DirectConnection)
        worker.run()
        if failures:
            raise RuntimeError(failures[0][0])
        if not results:
            raise RuntimeError("paired tracking produced no result (cancelled or unavailable)")
        return results[0]

    @Slot()
    def run(self) -> None:
        try:

            def progress_a(value: int, message: str) -> None:
                self.signals.progress.emit(-1 if value < 0 else min(99, round(value * 0.5)), f"A · {message}")

            def progress_b(value: int, message: str) -> None:
                self.signals.progress.emit(
                    -1 if value < 0 else min(99, 50 + round(value * 0.5)), f"B · {message}",
                )

            result_a = self._run_direct(self.worker_a, progress_a)
            if self.worker_a.cancel_event.is_set():
                return
            result_b = self._run_direct(self.worker_b, progress_b)
            if self.worker_b.cancel_event.is_set():
                return
            self.signals.progress.emit(-1, "Finalizing paired A/B tracking results…")
            profile_a = str(
                result_a.metadata.get("tracker_input_preprocessing", {})
                .get("configuration", {})
                .get("profile", "unknown")
            )
            profile_b = str(
                result_b.metadata.get("tracker_input_preprocessing", {})
                .get("configuration", {})
                .get("profile", "unknown")
            )
            metrics = _paired_tracking_metrics(result_a, result_b)
            geometry_hash_a = self.descriptor.get("geometry_configuration_sha256_a")
            geometry_hash_b = self.descriptor.get("geometry_configuration_sha256_b")
            metrics |= {
                "geometry_configuration_sha256_a": geometry_hash_a,
                "geometry_configuration_sha256_b": geometry_hash_b,
                "geometry_configuration_a": self.descriptor.get("geometry_configuration_a", {}),
                "geometry_configuration_b": self.descriptor.get("geometry_configuration_b", {}),
                **_paired_factor_classification(self.descriptor),
            }
            self.signals.result.emit(
                _PairedABResult(
                    result_a=result_a,
                    result_b=result_b,
                    profile_a=profile_a,
                    profile_b=profile_b,
                    metrics=metrics,
                    run_id=self.run_id,
                    descriptor=self.descriptor,
                    geometry_evidence_a=self.worker_a.geometry_assisted_tracking,
                    geometry_evidence_b=self.worker_b.geometry_assisted_tracking,
                    multipass_evidence_a=self.worker_a.offline_multipass_result,
                    multipass_evidence_b=self.worker_b.offline_multipass_result,
                )
            )
        except Exception as exc:
            if not self.worker_a.cancel_event.is_set():
                self.signals.failed.emit(str(exc), traceback.format_exc())
        finally:
            self.signals.finished.emit()


class VideoTrackingWorkbench(QWidget):
    """Holder-edge tracking and optical/IMU comparison workbench."""

    geometryProviderChanged = Signal(object)
    mappingAvailabilityChanged = Signal()
    statusMessage = Signal(str)
    trackingCompleted = Signal(object)
    draftCalculationsChanged = Signal()
    annotationSessionChanged = Signal()
    trialSelectionRequested = Signal(str)
    cadSourceSelected = Signal(str)
    cadRegistrationChanged = Signal(object)
    cadPickRequested = Signal(str)
    cadRegistrationSaveRequested = Signal(object)
    cadRegistrationReviewRequested = Signal(object)
    # Notification/audit seam only. The workbench owns the single internal dispatch.
    model3dSidecarBuildRequested = Signal(object)

    def __init__(
        self,
        repo_root: Path | str,
        adapter: object | None = None,
        trials: Sequence[TrialRecord] = (),
        parent: QWidget | None = None,
        *,
        open_default_source: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("videoTrackingWorkbench")
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.adapter = adapter
        self._trials = tuple(trials)
        self._reader: Any = None
        self._video_path: Path | None = None
        self._video_sha256: str | None = None
        self._timestamps = np.array([], dtype=float)
        self._frame_index = 0
        self._annotation_frame_index: int | None = None
        self._posture_confirmation_frame: int | None = None
        self._tracking_result: Any = None
        self._backend_identity_note = ""
        self._backend_identity_resolution = "explicit_selection"
        self._offline_multipass_result: Any = None
        self._geometry_assisted_tracking: Any = None
        self._tracking_results_by_backend: dict[str, Any] = {}
        self._tapnext_result_revisions: list[Any] = []
        self._tapnext_mode_history: dict[str, list[Any]] = {}
        self._tapnext_selected_revisions: dict[str, str] = {}
        self._cross_backend_review_candidates: tuple[dict[str, object], ...] = ()
        self._imu_result: RunResult | None = None
        self._imu_run = None
        self._imu_branches = {}
        self._imu_identity = None
        self._imu_branch_identities = {}
        self._latest_branch_agreements = {}
        self._comparison_binding = None
        self._latest_angle_agreement: Any = None
        self._latest_spatial_agreement: Any = None
        self._latest_orientation_agreement: Any = None
        self._synchronization_model: Any = None
        self._updating_synchronization = False
        self._corrections: dict[int, dict[str, dict[str, object]]] = {}
        self._marker_syncing = False
        self._analysis_markers: dict[str, int | None] = {
            "analysis_start": None,
            "neutral_start": None,
            "neutral_reference": None,
            "neutral_end": None,
            "movement_onset": None,
            "movement_end": None,
            "analysis_stop": None,
        }
        self._neutral_analysis: Any = None
        self._cycle_analysis: Any = None
        self._neutral_candidates: tuple[Any, ...] = ()
        self._confirmed_neutral_ids: set[str] = set()
        self._rejected_neutral_ids: set[str] = set()
        self._ab_results: dict[str, Any] = {}
        self._model3d_context_available = False
        self._model3d_bundle: Any = None
        self._model3d_bundle_path: Path | None = None
        self._model3d_preview_asset: Any = None
        self._model3d_preview_mesh: Any = None
        self._setting_model3d_configuration = False
        self._corpus_sources: dict[str, Any] = {}
        self._indexed_source_ids: set[str] = set()
        self._validation_panel: QWidget | None = None
        self._validation_annotation_mode = False
        self._validation_drafts: dict[int, dict[str, dict[str, object]]] = {}
        self._validation_reviews: list[Any] = []
        self._validation_review_metadata: list[dict[str, object]] = []
        self._canvas_before_validation: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._candidate_windows = self._read_candidate_windows()
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._cancel_event = Event()
        self._active_worker: _TrackingWorker | _ABTrackingWorker | None = None
        self._model3d_pool = QThreadPool(self)
        self._model3d_pool.setMaxThreadCount(1)
        self._model3d_cancel_event = Event()
        self._active_model3d_worker: _Model3DPreviewWorker | _Model3DDiagnosticWorker | None = None
        self._updating = False
        self._smoothing_selection_by_backend = {"klt": False, "advanced_klt": True}
        self._active_backend_id_for_smoothing: str | None = None
        self._play_started_wall_s = 0.0
        self._play_started_video_s = 0.0
        self._play_timer = QTimer(self)
        self._play_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._play_timer.setInterval(20)
        self._play_timer.timeout.connect(self._advance_playback)

        self._build_ui()
        self._default_source_pending = not open_default_source
        self._discover_sources(open_default=open_default_source)
        self._refresh_backend_choices()
        self._update_action_state()

    @property
    def video_path(self) -> Path | None:
        return self._video_path

    @property
    def tracking_result(self) -> object | None:
        return self._tracking_result

    @property
    def current_frame_index(self) -> int:
        return self._frame_index

    @property
    def annotation_frame_index(self) -> int | None:
        return self._annotation_frame_index

    def _model3d_tracking_result(self) -> object | None:
        """Resolve the dedicated workspace's frozen input without changing Video."""
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            return workspace.selected_tracking_result()
        return self._analysis_tracking_result()

    def set_model3d_context(
        self,
        provider: object | None,
        *,
        meshes: Mapping[str, object] | None = None,
        pose_assumptions_summary: str = "",
        source_sha256: str | None = None,
        show: bool = True,
    ) -> None:
        """Attach a read-only model sidecar to the paired B display.

        The provider must implement the structural ``frame_for`` protocol from
        :mod:`cervical_imu_lab.ui.model3d_viewer`.  The source hash is required
        whenever a video is active and checked before any model state is displayed; no result is
        written back into tracking, synchronization or IMU data.
        """

        if provider is not None and self._video_sha256 is not None and source_sha256 is None:
            raise ValueError("3-D model context must be bound to the active source-video SHA-256")
        if source_sha256 is not None:
            expected = str(source_sha256).strip().lower()
            if len(expected) != 64:
                raise ValueError("3-D model context requires a full source SHA-256")
            if self._video_sha256 is not None and expected != str(self._video_sha256).lower():
                raise ValueError("3-D model sidecar belongs to another source video")
        self.paired_review.set_model_pose_provider(provider)
        self.paired_review.set_model_meshes(meshes)
        self.paired_review.set_model_pose_assumptions_summary(pose_assumptions_summary)
        self._model3d_context_available = True
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.refresh_sidecar()
            if show:
                workspace.show_frame(getattr(workspace, "_frame_index", self._frame_index), fit=True)
            self._update_action_state()
            return
        self.paired_review.set_b_view_mode("model3d")
        self.model3d_review_checkbox.setEnabled(True)
        if show:
            self.model3d_review_checkbox.setChecked(True)
            self.video_view_stack.setCurrentWidget(self.paired_review)
            if self._reader is not None and self._timestamps.size:
                self.show_frame(self._frame_index, fit=True)
        self._update_action_state()

    def set_model3d_series_context(
        self,
        pose_series: object,
        holder_mesh: object,
        *,
        overlap_report: object | None = None,
        cad_asset: object | None = None,
        sensor_meshes: Mapping | None = None,
        source_sha256: str | None = None,
        show: bool = True,
    ) -> None:
        """Attach the canonical immutable model3d sidecars to the UI adapter."""

        from .model3d_viewer import Model3DSeriesPoseProvider

        if source_sha256 is None:
            source_sha256 = getattr(pose_series, "source_video_sha256", None)
        provider = Model3DSeriesPoseProvider(pose_series, overlap_report, cad_asset=cad_asset)
        self.paired_review.model_viewer.set_overlap_report(overlap_report)
        sensor_ids = tuple(str(value) for value in pose_series.sensor_ids)
        if cad_asset is not None:
            registration = pose_series.registration
            divisor = 1000.0 if str(cad_asset.units) == "m" else 1.0
            payload: dict[str, object] = {
                "step_path": str(cad_asset.source_path),
                "step_sha256": str(cad_asset.source_sha256),
                "units": str(cad_asset.units),
                "rear_edge_lower_xyz": tuple(
                    value / divisor
                    for value in cad_asset.landmark(registration.rear_edge_lower_landmark).point_mm
                ),
                "rear_edge_upper_xyz": tuple(
                    value / divisor
                    for value in cad_asset.landmark(registration.rear_edge_upper_landmark).point_mm
                ),
                "facing_side": {
                    "camera_facing": "front_to_camera",
                    "camera_away": "back_to_camera",
                }.get(str(registration.facing_side), "unknown"),
                "anterior_axis": self._axis_name(cad_asset.model_frame.x_axis),
                "cranial_axis": self._axis_name(cad_asset.model_frame.y_axis),
                "review_state": "reviewed" if registration.reviewed else "unreviewed",
            }
            if registration.sensor_center_landmark is not None:
                payload["sensing_centre_xyz"] = tuple(
                    value / divisor
                    for value in cad_asset.landmark(registration.sensor_center_landmark).point_mm
                )
            self._setting_model3d_configuration = True
            try:
                self.paired_review.model_viewer.set_cad_registration(payload, embedded_mesh=True)
            finally:
                self._setting_model3d_configuration = False
        configuration = getattr(pose_series, "configuration", None)
        if configuration is not None:
            self._setting_model3d_configuration = True
            try:
                self.paired_review.model_viewer.set_pose_configuration(
                    {
                        "mode": str(configuration.mode),
                        "fixed_pitch_deg": float(np.rad2deg(configuration.fixed_pitch_rad)),
                        "fixed_yaw_deg": float(np.rad2deg(configuration.fixed_yaw_rad)),
                        "default_depth_px": float(configuration.default_depth_px),
                    }
                )
            finally:
                self._setting_model3d_configuration = False
        self.set_model3d_context(
            provider,
            meshes=sensor_meshes or {sensor_id: holder_mesh for sensor_id in sensor_ids},
            pose_assumptions_summary=(
                "Canonical model3d pose-series adapter · scientific component provenance "
                "is displayed per synchronized frame."
            ),
            source_sha256=source_sha256,
            show=show,
        )

    @Slot()
    def prepare_model3d_viewer(self) -> None:
        """Expose CAD registration before pose/tessellation providers are ready."""

        registration = self.paired_review.model_viewer.cad_registration_payload()
        step_path = registration.get("step_path")
        if step_path is None:
            self.statusMessage.emit(
                "No Holder.STEP source is registered; use Load STEP in the registration panel."
            )
        elif self._model3d_preview_mesh is None and self._active_model3d_worker is None:
            self._start_model3d_preview(Path(str(step_path)))
        elif self._model3d_preview_mesh is not None and self._model3d_bundle is None:
            self.paired_review.model_viewer.set_registration_mesh(self._model3d_preview_mesh)
        self._model3d_context_available = True
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.refresh_sources()
            workspace.refresh_sidecar()
            workspace.show_frame(getattr(workspace, "_frame_index", self._frame_index), fit=True)
            self._update_action_state()
            return
        self.paired_review.set_b_view_mode("model3d")
        self.model3d_review_checkbox.setEnabled(True)
        self.model3d_review_checkbox.setChecked(True)
        self.video_view_stack.setCurrentWidget(self.paired_review)
        if self._reader is not None and self._timestamps.size:
            self.show_frame(self._frame_index, fit=True)
        self.statusMessage.emit(
            "STEP registration viewer opened · pose/overlap sidecar not yet required · "
            "no video or IMU correction"
        )
        self._update_action_state()

    @Slot()
    def request_model3d_sidecar_build(self) -> None:
        """Request the offline core operation without running it on the GUI thread."""

        tracking = self._model3d_tracking_result()
        registration = self._model3d_registration_payload()
        if tracking is None:
            self.statusMessage.emit("Track the holder edges before building the offline model sidecar.")
            return
        if registration.get("step_path") is None:
            self.statusMessage.emit("Register Holder.STEP before building the model sidecar.")
            return
        request = {
            "tracking_result": tracking,
            "source_video_sha256": self._video_sha256,
            "cad_registration": registration,
            "offline_processing_required": True,
            "write_back_to_tracking_or_imu": False,
            "notification_only_do_not_dispatch": True,
        }
        started = self._start_model3d_sidecar_build(request)
        self.model3dSidecarBuildRequested.emit({**request, "internal_start_accepted": started})
        if started:
            self.statusMessage.emit(
                "Offline STEP pose/overlap sidecar started · primary video and IMU remain unchanged"
            )

    def set_model3d_processing_status(self, message: str, *, running: bool = False) -> None:
        """Expose model-sidecar state without changing any primary analysis state."""

        self.paired_review.model_viewer.frame_status.setText(str(message))
        if hasattr(self, "model3d_progress"):
            self.model3d_progress.setVisible(running or self.model3d_progress.value() > 0)
        if hasattr(self, "cancel_model3d_button"):
            self.cancel_model3d_button.setVisible(running)
            self.cancel_model3d_button.setEnabled(running)
        self._refresh_model3d_build_action()
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.refresh_sidecar()
            if running:
                workspace.alignment_panel.set_build_progress(message)

    def clear_model3d_context(self) -> None:
        self._remember_model3d_baseline()
        self._model3d_bundle = None
        self._model3d_bundle_path = None
        self._model3d_context_available = False
        self.paired_review.clear_model_context()
        if hasattr(self, "model3d_review_checkbox"):
            self.model3d_review_checkbox.blockSignals(True)
            self.model3d_review_checkbox.setChecked(False)
            self.model3d_review_checkbox.setEnabled(False)
            self.model3d_review_checkbox.blockSignals(False)
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.refresh_sidecar()

    def _invalidate_model3d_result(self, reason: str) -> None:
        if self._model3d_bundle is None:
            return
        self._remember_model3d_baseline()
        retained_mesh = self._model3d_bundle.mesh
        self._model3d_bundle = None
        self._model3d_bundle_path = None
        self.paired_review.model_viewer.set_pose_provider(None)
        self.paired_review.model_viewer.set_overlap_report(None)
        registration_mesh = (
            self._model3d_preview_mesh
            if self._model3d_preview_mesh is not None
            else retained_mesh
        )
        self.paired_review.model_viewer.set_registration_mesh(registration_mesh)
        self.set_model3d_processing_status(reason)
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.refresh_sidecar()

    def _remember_model3d_baseline(self) -> None:
        """Retain only a verified-file candidate, never keep a stale sidecar active."""
        bundle = self._model3d_bundle
        path = self._model3d_bundle_path
        if bundle is not None and path is not None:
            if not hasattr(self, "_model3d_incremental_baselines"):
                self._model3d_incremental_baselines = {}
            self._model3d_incremental_baselines[bundle.source_video_sha256] = (
                Path(path), bundle.bundle_sha256,
            )

    def _model3d_cache_directory(self) -> Path:
        return self.repo_root / "local app" / "artifacts" / "model3d_cache"

    def _start_model3d_preview(self, step_path: Path) -> bool:
        source = step_path.expanduser().resolve()
        if self._active_model3d_worker is not None:
            self.statusMessage.emit("A STEP/model diagnostic operation is already running.")
            return False
        if not source.is_file():
            self.statusMessage.emit(f"Holder STEP source is unavailable: {source}")
            return False
        self._model3d_cancel_event = Event()
        worker = _Model3DPreviewWorker(
            step_path=source,
            cache_directory=self._model3d_cache_directory(),
            cancel_event=self._model3d_cancel_event,
        )
        worker.signals.progress.connect(self._model3d_progress_changed)
        worker.signals.result.connect(self._model3d_preview_completed)
        worker.signals.failed.connect(self._model3d_failed)
        worker.signals.finished.connect(self._model3d_finished)
        self._active_model3d_worker = worker
        self.model3d_progress.setValue(0)
        self.set_model3d_processing_status("Preparing real Holder.STEP preview…", running=True)
        self._update_action_state()
        self._model3d_pool.start(worker)
        return True

    @staticmethod
    def _axis_vector(axis: object) -> np.ndarray:
        values = {
            "+X": (1.0, 0.0, 0.0),
            "-X": (-1.0, 0.0, 0.0),
            "+Y": (0.0, 1.0, 0.0),
            "-Y": (0.0, -1.0, 0.0),
            "+Z": (0.0, 0.0, 1.0),
            "-Z": (0.0, 0.0, -1.0),
        }
        if str(axis) not in values:
            raise ValueError("reviewed anterior and cranial CAD axes are required")
        return np.asarray(values[str(axis)], dtype=float)

    def _model3d_workflow_request(self, registration: Mapping[str, object]) -> object:
        if registration.get("holder_models") is not None:
            from cervical_imu_lab.video.model3d.multi_model import MultiModelRequest

            return MultiModelRequest(
                {key: self._model3d_aligned_workflow_request(value)
                 for key, value in registration["holder_models"].items()},
                dict(registration["sensor_assignments"]))
        if registration.get("model_alignment") is not None:
            return self._model3d_aligned_workflow_request(registration)
        from cervical_imu_lab.video.model3d import (
            CadLandmark,
            CadModelFrame,
            CadPoseRegistration,
            Model3DWorkflowRequest,
            Planar25DConfiguration,
        )

        if str(registration.get("review_state")) != "reviewed":
            raise ValueError(
                "mark the STEP identity, units, rear edge, sensing centre, facing and axes "
                "as investigator reviewed before building the sidecar"
            )
        step_path = Path(str(registration.get("step_path") or "")).expanduser().resolve()
        if not step_path.is_file():
            raise FileNotFoundError("the reviewed Holder.STEP source is unavailable")
        expected_step_hash = str(registration.get("step_sha256") or "").lower()
        if self._source_sha256(step_path) != expected_step_hash:
            raise ValueError("Holder.STEP changed after its investigator review")
        if self._video_sha256 is None or self._reader is None:
            raise ValueError("open the hash-bound source video before building the model sidecar")

        units = str(registration.get("units"))
        if units not in {"mm", "m"}:
            raise ValueError("reviewed CAD units must be millimetres or metres")
        multiplier = 1000.0 if units == "m" else 1.0

        def point(name: str) -> tuple[float, float, float]:
            values = np.asarray(registration.get(name), dtype=float)
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError(f"{name} must be a reviewed finite CAD XYZ point")
            return tuple(float(value * multiplier) for value in values)

        lower = point("rear_edge_lower_xyz")
        upper = point("rear_edge_upper_xyz")
        centre = point("sensing_centre_xyz")
        anterior = self._axis_vector(registration.get("anterior_axis"))
        cranial = self._axis_vector(registration.get("cranial_axis"))
        if abs(float(np.dot(anterior, cranial))) > 1e-12:
            raise ValueError("reviewed anterior and cranial CAD axes must be orthogonal")
        normal = np.cross(anterior, cranial)
        normal /= np.linalg.norm(normal)
        model_frame = CadModelFrame(
            origin_mm=centre,
            x_axis=tuple(float(value) for value in anterior),
            y_axis=tuple(float(value) for value in cranial),
            z_axis=tuple(float(value) for value in normal),
            label="investigator_reviewed_physiological_cad_frame",
        )
        landmarks = (
            CadLandmark("rear_edge_lower", lower, "visible_rear_edge_lower", reviewed=True),
            CadLandmark("rear_edge_upper", upper, "visible_rear_edge_upper", reviewed=True),
            CadLandmark("sensor_center", centre, "imu_sensing_center", reviewed=True),
        )
        facing_side = {
            "front_to_camera": "camera_facing",
            "back_to_camera": "camera_away",
        }.get(str(registration.get("facing_side")), "unknown")
        cad_registration = CadPoseRegistration(
            rear_edge_lower_landmark="rear_edge_lower",
            rear_edge_upper_landmark="rear_edge_upper",
            sensor_center_landmark="sensor_center",
            facing_side=facing_side,
            reviewed=True,
            notes="Investigator-reviewed STEP-to-visible-holder registration from the UI.",
        )
        pose = self.paired_review.model_viewer.pose_configuration_payload()
        configuration = Planar25DConfiguration(
            fixed_pitch_rad=float(np.deg2rad(float(pose["fixed_pitch_deg"]))),
            fixed_yaw_rad=float(np.deg2rad(float(pose["fixed_yaw_deg"]))),
            default_depth_px=float(pose["default_depth_px"]),
        )
        metadata = self._reader.metadata
        width = int(getattr(metadata, "upright_width_px", 0) or 0)
        height = int(getattr(metadata, "upright_height_px", 0) or 0)
        if width <= 0 or height <= 0:
            image = self.canvas.image_rgb
            if image is None:
                raise ValueError("no decoded upright source frame is available")
            height, width = (int(value) for value in image.shape[:2])
        tracking = self._model3d_tracking_result()
        if tracking is None:
            raise ValueError("a completed holder tracking result is required")
        frame_indices = np.asarray(tracking.frame_indices, dtype=np.int64)
        source_pts = tuple(int(value) for value in metadata.presentation_pts)
        if not source_pts or np.any(frame_indices < 0) or np.any(frame_indices >= len(source_pts)):
            raise ValueError("tracking frames cannot be bound to the source-video PTS timeline")
        presentation_pts = tuple(source_pts[int(index)] for index in frame_indices)
        time_base_s = float(metadata.time_base_s)
        if not np.isfinite(time_base_s) or time_base_s <= 0.0:
            raise ValueError("source video has no valid presentation time base")
        presentation_start_pts = int(round(float(metadata.start_time_s) / time_base_s))
        return Model3DWorkflowRequest(
            step_path=str(step_path),
            model_directory=str(step_path.parent),
            cache_directory=str(self._model3d_cache_directory()),
            source_video_sha256=self._video_sha256,
            presentation_pts=presentation_pts,
            presentation_time_base_s=time_base_s,
            presentation_start_pts=presentation_start_pts,
            acquisition_image_size_px=(width, height),
            model_frame=model_frame,
            landmarks=landmarks,
            registration=cad_registration,
            expected_step_sha256=expected_step_hash,
            planar_configuration=configuration,
        )

    def _model3d_registration_payload(self):
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        controller = getattr(workspace, "alignment_controller", None)
        if controller is not None:
            return controller.registration_payload()
        return self.paired_review.model_viewer.cad_registration_payload()

    def _model3d_aligned_workflow_request(self, registration):
        from dataclasses import replace

        from .model3d_alignment_binding import first_mapping_reference
        from .model3d_alignment_controller import configuration_from_state

        if registration.get("review_state") != "reviewed":
            raise ValueError("Review the first mapping-frame contour and confirm Model alignment.")
        state = registration["model_alignment"]
        reference, _ = first_mapping_reference(
            self._model3d_tracking_result(), self._video_sha256, self._timestamps
        )
        if state.get("reference_identity") != reference:
            raise ValueError("Model alignment belongs to another mapping frame or tracking revision.")
        plane = state["projection_plane"]
        axes = {"XY": ("+X", "+Y"), "XZ": ("+X", "+Z"), "YZ": ("+Y", "+Z")}
        config = configuration_from_state(state)
        edge = np.asarray(state["mapped_model_edge_mm"], float)
        centre = np.asarray(state["sensor_center_mm"], float)
        divisor = 1000.0 if registration["units"] == "m" else 1.0
        compatible = {key: value for key, value in registration.items() if key != "model_alignment"}
        compatible.update(
            rear_edge_lower_xyz=tuple(edge[0] / divisor),
            rear_edge_upper_xyz=tuple(edge[1] / divisor),
            sensing_centre_xyz=tuple(centre / divisor),
            facing_side="back_to_camera",
            anterior_axis=axes[plane][0],
            cranial_axis=axes[plane][1],
        )
        legacy = self._model3d_workflow_request(compatible)
        return replace(
            legacy,
            planar_configuration=config,
            registration=replace(
                legacy.registration,
                notes="Planar, video-driven model; not measured 3D motion. "
                f"Reviewed projected CAD edge vertices {state.get('cad_edge_vertex_indices')}.",
            ),
        )

    def _start_model3d_sidecar_build(self, payload: Mapping[str, object]) -> bool:
        if self._active_model3d_worker is not None:
            self.statusMessage.emit("A STEP/model diagnostic operation is already running.")
            return False
        try:
            workflow_request = self._model3d_workflow_request(dict(payload.get("cad_registration") or {}))
            tracking = payload["tracking_result"]
            from cervical_imu_lab.video.model3d import tracking_result_sha256, tracking_revision_provenance
            from cervical_imu_lab.persistence.hashing import hash_object

            tracking_hash = tracking_result_sha256(tracking)
            revision = tracking_revision_provenance(tracking)
            workspace = getattr(self, "_dedicated_model3d_workspace", None)
            if workspace is not None and (
                tracking_hash != workspace._selected_hash
                or revision["tracking_revision_id"] != str(workspace._selected_revision or "")
            ):
                raise ValueError("Selected tracking revision changed; reload its exact saved source before building")
            revision_hash = hash_object(revision)
        except Exception as exc:
            self.set_model3d_processing_status(f"Model sidecar not started: {exc}")
            self.statusMessage.emit(f"Model sidecar not started: {exc}")
            return False
        video_stem = self._video_path.stem if self._video_path is not None else "video"
        archive = (
            self.repo_root
            / "local app"
            / "artifacts"
            / "model3d_sidecars"
            / (
                f"{video_stem}_{workflow_request.request_sha256[:12]}_"
                f"{tracking_hash[:12]}_{revision_hash[:12]}_inc1.zip"
            )
        )
        self._model3d_cancel_event = Event()
        self._remember_model3d_baseline()
        worker = _Model3DDiagnosticWorker(
            tracking_result=tracking,
            workflow_request=workflow_request,
            archive_path=archive,
            cancel_event=self._model3d_cancel_event,
            previous_sidecar=getattr(self, "_model3d_incremental_baselines", {}).get(self._video_sha256),
        )
        worker.signals.progress.connect(self._model3d_progress_changed)
        worker.signals.result.connect(self._model3d_diagnostic_completed)
        worker.signals.failed.connect(self._model3d_failed)
        worker.signals.finished.connect(self._model3d_finished)
        self._active_model3d_worker = worker
        self.model3d_progress.setValue(0)
        self.set_model3d_processing_status(
            "Checking tracking inputs",
            running=True,
        )
        self._update_action_state()
        self._model3d_pool.start(worker)
        return True

    @Slot()
    def cancel_model3d_processing(self) -> None:
        if self._active_model3d_worker is None:
            return
        self._model3d_cancel_event.set()
        self.set_model3d_processing_status(
            "Cancelling at safe checkpoint",
            running=True,
        )

    @Slot(int, str)
    def _model3d_progress_changed(self, percentage: int, message: str) -> None:
        self.model3d_progress.setVisible(True)
        self.model3d_progress.setValue(max(0, min(100, int(percentage))))
        self.set_model3d_processing_status(str(message), running=True)

    @Slot(object)
    def _model3d_preview_completed(self, result: object) -> None:
        if not isinstance(result, _Model3DPreviewResult):
            return
        registered = self.paired_review.model_viewer.cad_registration_payload()
        if (
            str(registered.get("step_sha256") or "") != str(result.asset.source_sha256)
            or Path(str(registered.get("step_path") or "")).expanduser().resolve()
            != Path(result.asset.source_path).resolve()
        ):
            self.set_model3d_processing_status(
                "Discarded stale STEP preview because the selected CAD source changed."
            )
            return
        self._model3d_preview_asset = result.asset
        self._model3d_preview_mesh = result.mesh
        viewer = self.paired_review.model_viewer
        viewer.set_registration_mesh(result.mesh)
        current = viewer.cad_registration_payload()
        viewer.set_cad_source(
            result.asset.source_path,
            units=str(result.asset.units),
            review_state="unreviewed",
            source_sha256=str(result.asset.source_sha256),
        )
        self.statusMessage.emit(
            f"Real STEP preview ready: {len(result.mesh.vertices_mm):,} vertices, "
            f"{len(result.mesh.faces):,} faces · registration remains unreviewed"
        )
        draft_points = tuple(
            np.asarray(current.get(name, (0.0, 0.0, 0.0)), dtype=float)
            for name in (
                "rear_edge_lower_xyz",
                "rear_edge_upper_xyz",
                "sensing_centre_xyz",
            )
        )
        draft_has_mapping = any(np.any(np.abs(point) > 1.0e-12) for point in draft_points) or any(
            str(current.get(name, "unknown")) != "unknown"
            for name in ("facing_side", "anterior_axis", "cranial_axis")
        )
        # Preserve a meaningful prior draft only when it still belongs to the
        # same STEP bytes.  The detected STEP units remain authoritative; an
        # initial UI placeholder must not overwrite them with "unknown".
        if (
            draft_has_mapping
            and str(current.get("step_sha256") or "") == str(result.asset.source_sha256)
        ):
            viewer.set_cad_registration(
                {
                    **current,
                    "units": str(result.asset.units),
                    "review_state": "unreviewed",
                }
            )
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.alignment_controller.add_model(result.asset, result.mesh)

    @Slot(object)
    def _model3d_diagnostic_completed(self, result: object) -> None:
        if not isinstance(result, _Model3DDiagnosticResult):
            return
        if self._model3d_cancel_event.is_set():
            self.set_model3d_processing_status(
                "Discarded model diagnostic because cancellation was requested."
            )
            return
        bundle = result.bundle
        from cervical_imu_lab.video.model3d import assert_tracking_revision_binding, tracking_result_sha256

        active_tracking = self._model3d_tracking_result()
        try:
            if active_tracking is not None:
                assert_tracking_revision_binding(bundle.poses, active_tracking)
            current_request = self._model3d_workflow_request(
                self._model3d_registration_payload()
            )
        except Exception:
            current_request = None
        if (
            active_tracking is None
            or tracking_result_sha256(active_tracking) != result.input_tracking_sha256
            or str(bundle.source_video_sha256) != str(self._video_sha256)
            or current_request is None
            or str(current_request.request_sha256) != result.request_sha256
        ):
            self.set_model3d_processing_status(
                "Discarded stale model diagnostic because its video or tracking input changed."
            )
            return
        self.set_model3d_series_context(
            bundle.poses,
            bundle.mesh,
            sensor_meshes=getattr(bundle, "sensor_meshes", None),
            overlap_report=bundle.overlap,
            cad_asset=bundle.cad_asset,
            source_sha256=bundle.source_video_sha256,
            show=True,
        )
        self._model3d_bundle = bundle
        self._model3d_bundle_path = result.archive_path
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.refresh_sidecar()
            workspace.show_frame(getattr(workspace, "_frame_index", self._frame_index))
        susceptible = sum(
            str(summary.classification) == "susceptible_visual_overlap"
            for summary in bundle.overlap.trial_summaries
        )
        self.set_model3d_processing_status(
            f"Model diagnostic ready · {len(bundle.overlap.events):,} overlap event(s) · "
            f"{susceptible:,} susceptible holder pair(s) · thresholds "
            f"{bundle.overlap.thresholds.validation_state} · saved {result.archive_path.name}"
            + (" · overlap frames: " + result.reuse_summary if result.reuse_summary else "")
        )
        self.statusMessage.emit(
            "STEP diagnostic attached to synchronized playback; video and IMU evidence were not corrected"
        )

    @Slot(str, str)
    def _model3d_failed(self, message: str, details: str) -> None:
        self.model3d_progress.setVisible(False)
        self.set_model3d_processing_status(f"Model diagnostic failed: {message}")
        self.statusMessage.emit(f"Model diagnostic failed: {message}")
        if details:
            self.paired_review.model_viewer.frame_status.setToolTip(details)

    @Slot()
    def _model3d_finished(self) -> None:
        cancelled = self._model3d_cancel_event.is_set()
        self._active_model3d_worker = None
        self.cancel_model3d_button.setVisible(False)
        self.cancel_model3d_button.setEnabled(False)
        if cancelled:
            self.model3d_progress.setVisible(False)
            self.set_model3d_processing_status("Model diagnostic cancelled; no partial result used.")
        self._update_action_state()
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.refresh_sidecar()

    @Slot(str)
    def _handle_cad_pick_requested(self, target: str) -> None:
        if target != "auto_bbox_preset" or self._model3d_preview_mesh is None:
            return
        vertices = np.asarray(self._model3d_preview_mesh.vertices_mm, dtype=float)
        minimum = vertices.min(axis=0)
        maximum = vertices.max(axis=0)
        axis = int(np.argmax(maximum - minimum))
        lower = (minimum + maximum) / 2.0
        upper = lower.copy()
        lower[axis] = minimum[axis]
        upper[axis] = maximum[axis]
        centre = (minimum + maximum) / 2.0
        viewer = self.paired_review.model_viewer
        current = viewer.cad_registration_payload()
        units = str(current.get("units"))
        divisor = 1000.0 if units == "m" else 1.0
        viewer.set_cad_registration(
            {
                **current,
                "rear_edge_lower_xyz": tuple(lower / divisor),
                "rear_edge_upper_xyz": tuple(upper / divisor),
                "sensing_centre_xyz": tuple(centre / divisor),
                "review_state": "unreviewed",
            }
        )
        viewer.frame_status.setText(
            "Unreviewed bounding-box landmark proposal loaded. Verify the real rear edge and "
            "sensor centre on the STEP mesh before marking reviewed."
        )

    @Slot(object)
    def _model3d_pose_assumptions_changed(self, _payload: object) -> None:
        if self._setting_model3d_configuration or self._model3d_bundle is None:
            return
        self._invalidate_model3d_result(
            "Pose assumptions changed; rebuild the diagnostic before interpreting overlap."
        )

    @Slot(object)
    def _model3d_registration_changed(self, payload: object) -> None:
        if not self._setting_model3d_configuration and self._model3d_bundle is not None:
            self._invalidate_model3d_result(
                "CAD registration changed; rebuild the diagnostic before interpreting overlap."
            )
        self._update_action_state()
        if isinstance(payload, Mapping) and payload.get("review_state") == "reviewed":
            blockers = self._model3d_build_blockers()
            if blockers:
                self.paired_review.model_viewer.frame_status.setText(
                    "CAD registration reviewed. Build remains unavailable until: "
                    + "; ".join(blockers)
                    + "."
                )
            else:
                self.paired_review.model_viewer.frame_status.setText(
                    "CAD registration reviewed and saved. Build model sidecar is ready."
                )

    def load_model3d_sidecar(self, path: Path | str, *, show: bool = True) -> object:
        from cervical_imu_lab.video.model3d import (
            assert_tracking_revision_binding,
            load_model3d_bundle_zip,
            tracking_result_sha256,
        )

        if self._video_sha256 is None:
            raise ValueError("open the source video before loading its model diagnostic")
        source = Path(path).expanduser().resolve()
        bundle = load_model3d_bundle_zip(
            source,
            expected_source_video_sha256=self._video_sha256,
        )
        active_tracking = self._model3d_tracking_result()
        if active_tracking is None and getattr(self, "_dedicated_model3d_workspace", None) is not None:
            raise ValueError("select the exact tracking revision before loading its model diagnostic")
        if active_tracking is not None and (
            tracking_result_sha256(active_tracking) != str(bundle.poses.tracking_result_sha256)
        ):
            raise ValueError("model3d sidecar belongs to another holder-tracking result")
        if active_tracking is not None:
            assert_tracking_revision_binding(bundle.poses, active_tracking)
        self.set_model3d_series_context(
            bundle.poses,
            bundle.mesh,
            sensor_meshes=getattr(bundle, "sensor_meshes", None),
            overlap_report=bundle.overlap,
            cad_asset=bundle.cad_asset,
            source_sha256=bundle.source_video_sha256,
            show=show,
        )
        self._model3d_bundle = bundle
        self._model3d_bundle_path = source
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.refresh_sidecar()
            if show:
                workspace.show_frame(getattr(workspace, "_frame_index", self._frame_index))
        self.set_model3d_processing_status(f"Loaded verified model diagnostic: {source.name}")
        return bundle

    @Slot()
    def _choose_load_model3d_sidecar(self) -> None:
        filename, _filter = QFileDialog.getOpenFileName(
            self,
            "Load STEP pose / overlap diagnostic",
            str(self.repo_root / "local app" / "artifacts" / "model3d_sidecars"),
            "Model diagnostic bundle (*.zip)",
        )
        if not filename:
            return
        try:
            self.load_model3d_sidecar(filename)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot load model diagnostic", str(exc))

    @staticmethod
    def _source_sha256(path: Path) -> str:
        from cervical_imu_lab.loading_diagnostics import loading_call
        from cervical_imu_lab.persistence.hashing import hash_file

        from .session_load_io import load_data

        # Only byte I/O crosses this boundary; widget updates stay on the GUI.
        label = "Verify video/model source bytes"
        return load_data(label, loading_call, label, hash_file, path)

    @staticmethod
    def _axis_name(vector: object) -> str:
        values = np.asarray(vector, dtype=float)
        basis = {
            "+X": np.asarray((1.0, 0.0, 0.0)),
            "-X": np.asarray((-1.0, 0.0, 0.0)),
            "+Y": np.asarray((0.0, 1.0, 0.0)),
            "-Y": np.asarray((0.0, -1.0, 0.0)),
            "+Z": np.asarray((0.0, 0.0, 1.0)),
            "-Z": np.asarray((0.0, 0.0, -1.0)),
        }
        return next(
            (name for name, candidate in basis.items() if np.allclose(values, candidate)),
            "unknown",
        )

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 9, 10, 9)
        layout.setSpacing(8)
        layout.addWidget(self._build_source_bar())

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setObjectName("scientificVideoMainSplitter")
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(9)

        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setMinimumWidth(355)
        controls_scroll.setMaximumWidth(540)
        controls_scroll.setFrameShape(QFrame.Shape.NoFrame)
        controls_scroll.setWidget(self._build_controls())
        self.main_splitter.addWidget(controls_scroll)

        self.video_splitter = QSplitter(Qt.Orientation.Vertical)
        self.video_splitter.setObjectName("scientificVideoCanvasSplitter")
        self.video_splitter.setChildrenCollapsible(False)
        self.video_splitter.setHandleWidth(9)
        self.video_splitter.addWidget(self._build_video_card())
        self.video_splitter.addWidget(self._build_analysis_card())
        self.video_section.bind_splitter(
            self.video_splitter,
            section_index=0,
            expansion_index=1,
        )
        self.analysis_section.bind_splitter(
            self.video_splitter,
            section_index=1,
            expansion_index=0,
        )
        self.video_splitter.setStretchFactor(0, 3)
        self.video_splitter.setStretchFactor(1, 2)
        self.video_splitter.setSizes([610, 320])
        self.video_splitter.handle(1).setToolTip(
            "Drag vertically to resize the scientific video and comparison plots."
        )
        self.main_splitter.addWidget(self.video_splitter)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([390, 1150])
        self.main_splitter.handle(1).setToolTip(
            "Drag horizontally to resize holder controls and the scientific video."
        )
        layout.addWidget(self.main_splitter, 1)

    def _build_source_bar(self) -> QWidget:
        card, layout = make_card(margins=8, spacing=6)
        row = QHBoxLayout()
        row.addWidget(section_label("Video tracking / IMU comparison"))
        row.addSpacing(12)
        row.addWidget(QLabel("Series"))
        self.source_combo = QComboBox()
        self.source_combo.setMinimumWidth(100)
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        row.addWidget(self.source_combo)
        self.open_video_button = QPushButton("Open video…")
        self.open_video_button.clicked.connect(self._choose_video)
        row.addWidget(self.open_video_button)
        row.addWidget(QLabel("Trial"))
        self.trial_combo = QComboBox()
        self.trial_combo.setMinimumWidth(130)
        self.trial_combo.currentIndexChanged.connect(self._trial_changed)
        row.addWidget(self.trial_combo)
        self.seek_trial_button = QPushButton("Align")
        self.seek_trial_button.setToolTip(
            "Pause and seek to the current Processing Segment start. "
            "Saved comparisons retain the selected RUN's frozen alignment."
        )
        self.seek_trial_button.clicked.connect(self.seek_candidate_event)
        row.addWidget(self.seek_trial_button)
        self.alignment_badge = badge("Not Aligned", "videoAlignmentBadge")
        row.addWidget(self.alignment_badge)
        row.addStretch(1)
        layout.addLayout(row)
        self.video_metadata_label = muted_label(
            "Choose a retained E1/E2/E3 video, then enter measured holder dimensions."
        )
        layout.addWidget(self.video_metadata_label)
        return card

    def set_shared_video_registry(self, registry):
        from .shared_video_views import QuickViewTitleLabel, SharedVideoPlots

        self.shared_video_registry = registry
        self._mapping_publish_timer = QTimer(self)
        self._mapping_publish_timer.setSingleShot(True)
        self._mapping_publish_timer.setInterval(100)
        self._mapping_publish_timer.timeout.connect(self._publish_video_mapping)
        self.annotationSessionChanged.connect(lambda: self._mapping_publish_timer.start())
        self.shared_plots = SharedVideoPlots()
        self.shared_plots.message.hide()
        quality = self.shared_plots.plots[3]
        quality.source_note.hide()
        quality.key.hide()
        self.analysis_section.content_layout.addWidget(self.shared_plots)
        previous_title = self.analysis_section.title_label
        self.analysis_section.title_label = QuickViewTitleLabel(previous_title.text(), self.analysis_section)
        self.analysis_section.header_layout.replaceWidget(previous_title, self.analysis_section.title_label)
        previous_title.hide()
        self.imu_estimator_selector.setAccessibleName("Estimator trajectories")
        self.imu_estimator_selector.setMinimumWidth(180)
        self.imu_estimator_selector.setMaximumWidth(360)
        self.imu_estimator_selector.setMinimumContentsLength(33)
        self.imu_estimator_selector.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.imu_estimator_selector.lineEdit().textChanged.connect(
            lambda: self.imu_estimator_selector.lineEdit().setCursorPosition(0))
        self.analysis_section.add_header_widget(self.imu_estimator_selector)
        self.imu_estimator_selector.show()
        self.analysis_tabs.hide()  # Historical numerical objects remain serializable.
        self._simplify_shared_video_ui()
        self._refresh_comparison()

    def _publish_video_mapping(self):
        """Expose reviewed geometry without selecting it for IMU computation."""
        from cervical_imu_lab.services.processing_geometry import capture_geometry

        try:
            snapshot = capture_geometry(self.video_geometry_provider())
            self.shared_video_registry.register_geometry_mapping(snapshot)
        except (AttributeError, TypeError, ValueError):
            pass  # Incomplete setup is retained, but cannot become available geometry.
        self.mappingAvailabilityChanged.emit()

    def _simplify_shared_video_ui(self):
        # Keep detached controls solely for old annotation serializers. They are
        # not live timing inputs and never enter the shared comparison calculator.
        fields = [spin.parentWidget() for spin in self.marker_spins.values()]
        fields += [self.stationary_margin_spin]
        for field in fields:
            for form in self.findChildren(QFormLayout):
                label = form.labelForField(field)
                if label is not None:
                    label.hide()
            field.hide()
        for widget in (self.propose_neutral_button, self.temporal_status, self.crop_start_input,
                       self.crop_end_input, self.confirm_crop_button, self.reset_crop_button):
            widget.hide()
        for label in self.video_section.findChildren(QLabel):
            if label.text() in {"Keep frames", "to"}:
                label.hide()
        for spin in (self.start_frame_spin, self.stop_frame_spin):
            spin.valueChanged.disconnect()
        from .video_tracking_scope import range_edited

        self.start_frame_spin.valueChanged.connect(lambda: range_edited(self, "start"))
        self.stop_frame_spin.valueChanged.connect(lambda: range_edited(self, "end"))
        self.use_temporal_smoothing_checkbox.setText("Temporal smoothing (video preview only)")
        self.use_temporal_smoothing_checkbox.setToolTip(
            "Local preview only. Shared measurement comparisons use completed tracked observations.")

    def _build_controls(self) -> QWidget:
        controls = QWidget()
        layout = QVBoxLayout(controls)
        layout.setContentsMargins(0, 4, 5, 4)
        layout.setSpacing(8)
        # Preserve construction dependencies while arranging the visible workflow.
        selection = self._build_selection_group()
        preprocessing = self._build_preprocessing_group()
        validation = self._build_validation_annotation_group()
        validation.setParent(controls)
        validation.hide()  # Historical annotations are retained, not a mandatory workflow.
        self.validation_mode_checkbox.setProperty("sessionTransient", True)
        geometry = self._build_geometry_group()
        annotation = self._build_annotation_group()
        tracking = self._build_tracking_group()
        self._legacy_alignment_controls = self._build_synchronization_group()
        self._legacy_alignment_controls.setParent(controls)
        self._legacy_alignment_controls.hide()  # Restore compatibility, not a setup card.
        session = self._build_session_group()
        from .parameter_panel import SETUP_GROUP_STYLE

        for group in (selection, geometry, annotation, preprocessing, tracking,
                      self.ab_comparison_group, session):
            # Match Processing's inset headings and setup-card spacing.
            group.setStyleSheet(SETUP_GROUP_STYLE)
            group.layout().setContentsMargins(10, 4, 10, 10)
            group.layout().setSpacing(7)
            for form in group.findChildren(QFormLayout):
                form.setHorizontalSpacing(10)
                form.setVerticalSpacing(7)
            layout.addWidget(group)
        layout.addStretch(1)
        return controls

    def _build_selection_group(self) -> QWidget:
        group = QGroupBox("Video preparation")
        layout = QVBoxLayout(group)

        roi_actions = QHBoxLayout()
        self.draw_roi_button = QPushButton("Draw holder ROI")
        self.draw_roi_button.setCheckable(True)
        self.draw_roi_button.setToolTip(
            "Drag a fixed rectangle in the upright source frame. Coordinates remain linked "
            "to immutable native pixels and are separate from temporal trimming."
        )
        self.draw_roi_button.toggled.connect(self._roi_drawing_toggled)
        self.clear_roi_button = QPushButton("Clear ROI")
        self.clear_roi_button.clicked.connect(self._clear_spatial_roi)
        roi_actions.addWidget(self.draw_roi_button, 1)
        roi_actions.addWidget(self.clear_roi_button)
        layout.addLayout(roi_actions)

        roi_form = QFormLayout()
        self.preview_scope_combo = QComboBox()
        self.preview_scope_combo.addItem("Full upright frame", "full")
        self.preview_scope_combo.addItem("Selected ROI in source context", "roi")
        self.preview_scope_combo.currentIndexChanged.connect(self._preprocessing_changed)
        roi_form.addRow("Preview scope", self.preview_scope_combo)
        self.roi_lock_checkbox = QCheckBox("Lock reviewed ROI")
        self.roi_lock_checkbox.toggled.connect(self._roi_lock_changed)
        roi_form.addRow(self.roi_lock_checkbox)
        self.roi_padding_spin = QSpinBox()
        self.roi_padding_spin.setRange(0, 512)
        self.roi_padding_spin.setValue(24)
        self.roi_padding_spin.setSuffix(" px")
        self.roi_padding_spin.setToolTip("Deterministic source-pixel padding around the reviewed ROI.")
        self.roi_padding_spin.valueChanged.connect(self._selection_changed)
        roi_form.addRow("ROI padding", self.roi_padding_spin)
        self.roi_fail_safe_checkbox = QCheckBox("Expand if reviewed holders approach boundary")
        self.roi_fail_safe_checkbox.setChecked(True)
        self.roi_fail_safe_checkbox.setToolTip(
            "Only expands the fixed ROI to retain reviewed holder geometry; it never follows "
            "tracker predictions or silently changes the search region."
        )
        self.roi_fail_safe_checkbox.toggled.connect(self._selection_changed)
        roi_form.addRow(self.roi_fail_safe_checkbox)
        layout.addLayout(roi_form)
        self.roi_status = muted_label("Spatial ROI: full upright source frame (no crop).")
        self.roi_status.setWordWrap(True)
        layout.addWidget(self.roi_status)

        marker_form = QFormLayout()
        self.marker_spins: dict[str, QSpinBox] = {}
        self.marker_buttons: list[QPushButton] = []
        marker_labels = (
            ("analysis_start", "Analysis start"),
            ("neutral_start", "Neutral interval start"),
            ("neutral_reference", "Neutral reference"),
            ("neutral_end", "Neutral interval end"),
            ("movement_onset", "Movement onset"),
            ("movement_end", "Movement end"),
            ("analysis_stop", "Analysis stop"),
        )
        for marker_id, label in marker_labels:
            spin = QSpinBox()
            spin.setRange(-1, -1)
            spin.setSpecialValueText("Not set")
            spin.setAccessibleName(label)
            spin.valueChanged.connect(lambda value, marker=marker_id: self._marker_changed(marker, value))
            button = QPushButton("Use frame")
            button.setToolTip(f"Set {label.lower()} to the currently displayed source frame.")
            button.clicked.connect(
                lambda _checked=False, marker=marker_id: self._set_marker_from_current(marker)
            )
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(5)
            row_layout.addWidget(spin, 1)
            row_layout.addWidget(button)
            marker_form.addRow(label, row)
            self.marker_spins[marker_id] = spin
            self.marker_buttons.append(button)
        layout.addLayout(marker_form)

        self.stationary_margin_spin = QSpinBox()
        self.stationary_margin_spin.setRange(0, 600)
        self.stationary_margin_spin.setValue(5)
        self.stationary_margin_spin.setSuffix(" frames")
        self.stationary_margin_spin.setToolTip(
            "Required retained stationary evidence before onset and after movement end."
        )
        self.stationary_margin_spin.valueChanged.connect(self._selection_changed)
        margin_form = QFormLayout()
        margin_form.addRow("Stationary margin", self.stationary_margin_spin)
        layout.addLayout(margin_form)

        marker_actions = QHBoxLayout()
        self.propose_neutral_button = QPushButton("Propose neutral / cycles")
        self.propose_neutral_button.clicked.connect(self._propose_neutral_and_cycles)
        marker_actions.addWidget(self.propose_neutral_button, 1)
        layout.addLayout(marker_actions)
        self.temporal_status = muted_label(
            "Analysis interval uses the full source. Neutral and movement events are not yet reviewed."
        )
        self.temporal_status.setWordWrap(True)
        layout.addWidget(self.temporal_status)
        return group

    def _build_preprocessing_group(self) -> QWidget:
        group = QGroupBox("Tracking input")
        layout = QVBoxLayout(group)
        form = QFormLayout()
        self.preprocessing_profile_combo = QComboBox()
        profiles = (
            ("off", "Native input — no additional preprocessing"),
            ("classical_gray", "Classical · controlled luminance only"),
            ("classical_clahe", "Classical · controlled luminance + CLAHE"),
            ("classical_denoise_clahe", "Classical · mild denoise + CLAHE"),
            ("classical_gradient", "Classical · Scharr gradient magnitude"),
            ("classical_edge_distance", "Classical · edge-distance representation"),
            ("hlg_luma_experimental", "Experimental · fixed HLG/BT.2020 → sRGB"),
        )
        for profile_id, label in profiles:
            self.preprocessing_profile_combo.addItem(label, profile_id)
        self.preprocessing_profile_combo.currentIndexChanged.connect(self._preprocessing_changed)
        form.addRow("Current profile", self.preprocessing_profile_combo)

        self.preview_representation_combo = QComboBox()
        self.preview_representation_combo.addItem("Original decoded frame", "original")
        self.preview_representation_combo.addItem("Processed tracker representation", "processed")
        self.preview_representation_combo.currentIndexChanged.connect(self._preprocessing_changed)
        form.addRow("Preview", self.preview_representation_combo)

        self.correction_mode_combo = QComboBox()
        self.correction_mode_combo.addItem("Forward/backward corrections", "forward_backward")
        self.correction_mode_combo.addItem("Forward-only corrections", "forward_only")
        self.correction_mode_combo.setToolTip(
            "Correction strategy, not model selection. Forward-only restarts each holder at its "
            "reviewed anchors without future-coordinate crops or reverse agreement checks.")
        from .video_tracking_history import mode_changed, revision_changed

        self.correction_mode_combo.currentIndexChanged.connect(lambda: mode_changed(self))
        form.addRow("Processing mode", self.correction_mode_combo)
        self.tracking_revision_combo = QComboBox()
        self.tracking_revision_combo.addItem("Not processed.", None)
        self.tracking_revision_combo.currentIndexChanged.connect(lambda: revision_changed(self))
        form.addRow("Tracking result", self.tracking_revision_combo)
        from .video_tracking_library import choose as choose_library_tracking

        self.load_library_tracking_button = QPushButton("Load from Tracking Library…")
        self.load_library_tracking_button.setToolTip(
            "Add an existing result for this exact video to the session's tracking history. "
            "No retracking; saved RUNs remain unchanged."
        )
        self.load_library_tracking_button.clicked.connect(lambda: choose_library_tracking(self))
        form.addRow(self.load_library_tracking_button)
        from .video_plausibility import settings as plausibility_settings, check_saved

        self._plausibility_configuration = None
        self.plausibility_settings_button = QPushButton("Plausibility settings…")
        self.plausibility_settings_button.clicked.connect(lambda: plausibility_settings(self))
        self.check_predictions_button = QPushButton("Check saved predictions")
        self.check_predictions_button.setToolTip(
            "Create a checked TAPNext++ revision without inference. Original results are retained. "
            "Flags appear as yellow predictions and are excluded even from draft calculations."
        )
        self.check_predictions_button.clicked.connect(lambda: check_saved(self))
        form.addRow(self.plausibility_settings_button, self.check_predictions_button)
        from .video_prediction_review import draft_changed

        self.allow_yellow_predictions = QCheckBox("Allow yellow predictions in calculations — draft only")
        self.allow_yellow_predictions.setChecked(False)
        self.allow_yellow_predictions.toggled.connect(lambda: draft_changed(self))
        form.addRow(self.allow_yellow_predictions)
        self.yellow_prediction_warning = muted_label("")
        self.yellow_prediction_warning.setWordWrap(True)
        self.yellow_prediction_warning.hide()
        form.addRow(self.yellow_prediction_warning)
        self.processing_mode_status = muted_label(
            "Automatic — determined by Tracking backend and reviewed frames")
        self.processing_mode_status.setWordWrap(True)
        form.addRow("Execution", self.processing_mode_status)

        self.preprocessing_scale_combo = QComboBox()
        self.preprocessing_scale_combo.addItem("Native resolution (1×)", 1.0)
        self.preprocessing_scale_combo.addItem("Deterministic bicubic diagnostic (2×)", 2.0)
        self.preprocessing_scale_combo.currentIndexChanged.connect(self._preprocessing_changed)
        form.addRow("Tracker-input scale", self.preprocessing_scale_combo)

        self.model_input_resolution_combo = self._model_input_resolution_selector()
        form.addRow("Model input window", self.model_input_resolution_combo)

        self.geometry_assistance_checkbox = QCheckBox("Use measured sensor-centre offset")
        self.geometry_assistance_checkbox.setChecked(True)
        self.geometry_assistance_checkbox.setToolTip(
            "When off, the reported proxy is the visible rear-edge midpoint rather than the "
            "entered physical sensing-centre offset. Keep this on for same-estimand geometry A/B."
        )
        self.geometry_assistance_checkbox.toggled.connect(self._preprocessing_changed)
        self.geometry_assistance_checkbox.toggled.connect(self._refresh_centers)

        self.prepared_cache_checkbox = QCheckBox("Cache deterministic prepared frames")
        self.prepared_cache_checkbox.setChecked(True)
        self.prepared_cache_checkbox.toggled.connect(self._preprocessing_changed)
        form.addRow(self.prepared_cache_checkbox)
        self.pass_cache_checkbox = QCheckBox("Reuse unchanged TAPNext++ passes")
        self.pass_cache_checkbox.setChecked(True)
        self.pass_cache_checkbox.setToolTip(
            "Reuse exact baseline/directional results, including completed passes from interrupted runs. "
            "Uncheck to force fresh inference without deleting saved results or cached passes.")
        self.pass_cache_checkbox.toggled.connect(lambda _checked: self.annotationSessionChanged.emit())
        form.addRow(self.pass_cache_checkbox)

        self.custom_preprocessing_checkbox = QCheckBox(
            "Advanced: override selected classical preset parameters"
        )
        self.custom_preprocessing_checkbox.toggled.connect(self._preprocessing_changed)
        form.addRow(self.custom_preprocessing_checkbox)
        self.clahe_clip_spin = QDoubleSpinBox()
        self.clahe_clip_spin.setRange(0.1, 10.0)
        self.clahe_clip_spin.setDecimals(2)
        self.clahe_clip_spin.setValue(2.0)
        self.clahe_clip_spin.valueChanged.connect(self._preprocessing_changed)
        form.addRow("Advanced CLAHE clip", self.clahe_clip_spin)
        self.clahe_tile_spin = QSpinBox()
        self.clahe_tile_spin.setRange(2, 32)
        self.clahe_tile_spin.setValue(8)
        self.clahe_tile_spin.valueChanged.connect(self._preprocessing_changed)
        form.addRow("Advanced CLAHE grid", self.clahe_tile_spin)
        self.denoise_sigma_spin = QDoubleSpinBox()
        self.denoise_sigma_spin.setRange(0.1, 5.0)
        self.denoise_sigma_spin.setDecimals(2)
        self.denoise_sigma_spin.setValue(0.8)
        self.denoise_sigma_spin.valueChanged.connect(self._preprocessing_changed)
        form.addRow("Advanced denoise σ", self.denoise_sigma_spin)
        self.allow_learned_deviation_checkbox = QCheckBox(
            "Allow experimental preprocessing for neural trackers"
        )
        self.allow_learned_deviation_checkbox.setToolTip(
            "Off by default. Learned trackers retain their official RGB/channel/resize contract."
        )
        self.allow_learned_deviation_checkbox.toggled.connect(self._preprocessing_changed)
        form.addRow(self.allow_learned_deviation_checkbox)
        layout.addLayout(form)
        self.input_permission_note = muted_label("")
        self.input_permission_note.setWordWrap(True)
        layout.addWidget(self.input_permission_note)
        self.preprocessing_status = muted_label("Native input — no additional preprocessing.")
        self.preprocessing_status.setWordWrap(True)
        layout.addWidget(self.preprocessing_status)

        self.ab_comparison_group = QGroupBox("A/B Comparison")
        ab_layout = QVBoxLayout(self.ab_comparison_group)
        ab_form = QFormLayout()
        self.ab_profile_a_combo = QComboBox()
        self.ab_profile_b_combo = QComboBox()
        for profile_id, label in profiles:
            self.ab_profile_a_combo.addItem(label, profile_id)
            self.ab_profile_b_combo.addItem(label, profile_id)
        self.ab_profile_a_combo.setCurrentIndex(self.ab_profile_a_combo.findData("off"))
        self.ab_profile_b_combo.setCurrentIndex(self.ab_profile_b_combo.findData("classical_clahe"))
        self.ab_profile_a_combo.currentIndexChanged.connect(self._preprocessing_changed)
        self.ab_profile_b_combo.currentIndexChanged.connect(self._preprocessing_changed)
        ab_form.addRow("A configuration", self.ab_profile_a_combo)
        ab_form.addRow("B configuration", self.ab_profile_b_combo)
        self.ab_model_input_resolution_a_combo = self._model_input_resolution_selector()
        self.ab_model_input_resolution_b_combo = self._model_input_resolution_selector()
        ab_form.addRow("A model input window", self.ab_model_input_resolution_a_combo)
        ab_form.addRow("B model input window", self.ab_model_input_resolution_b_combo)
        self.ab_spatial_mode_combo = QComboBox()
        self.ab_spatial_mode_combo.addItem("A/B use same selected spatial scope", "same")
        self.ab_spatial_mode_combo.addItem("A full frame / B locked ROI", "full_vs_roi")
        self.ab_spatial_mode_combo.currentIndexChanged.connect(self._preprocessing_changed)
        ab_form.addRow("Spatial comparison", self.ab_spatial_mode_combo)
        ab_layout.addLayout(ab_form)
        ab_actions = QHBoxLayout()
        self.run_ab_button = QPushButton("Run paired A/B")
        self.run_ab_button.clicked.connect(self.start_ab_comparison)
        self.clear_prepared_cache_button = QPushButton("Clear cache")
        self.clear_prepared_cache_button.clicked.connect(self._clear_prepared_cache)
        ab_actions.addWidget(self.run_ab_button, 1)
        layout.addWidget(self.clear_prepared_cache_button)
        ab_layout.addLayout(ab_actions)
        self.ab_input_permission_note = muted_label("")
        self.ab_input_permission_note.setWordWrap(True)
        ab_layout.addWidget(self.ab_input_permission_note)
        self.ab_status = muted_label("No paired A/B run yet.")
        self.ab_status.setWordWrap(True)
        ab_layout.addWidget(self.ab_status)
        return group

    def _model_input_resolution_selector(self) -> QComboBox:
        combo = QComboBox()
        combo.addItem("Runtime default", None)
        combo.addItem("256 × 256", 256)
        combo.addItem("512 × 512", 512)
        combo.setToolTip(
            "Learned-model inference window, not the source ROI or the 2× preprocessing scale. "
            "Explicit sizes require backend support; 512 × 512 can require more GPU memory. "
            "A and B may use the same profile with different model windows."
            " TAPNext Online / causal and BootsTAPNext Online / causal support only "
            "Runtime default or 256 × 256; no 512 checkpoint is configured for those variants."
            " TAPNext++ 512 uses a separate 512-finetuned checkpoint: 256 versus 512 "
            "changes both resolution and checkpoint, not resolution alone."
        )
        combo.currentIndexChanged.connect(self._preprocessing_changed)
        return combo

    def _build_validation_annotation_group(self) -> QWidget:
        """Build a deliberately separate, blinded Stage E annotation surface.

        These controls never write tracker corrections or reviewed tracking
        keyframes.  A holder without two reviewed endpoints is stored as
        ambiguous/missing evidence, not as an inferred edge.
        """

        group = QGroupBox("Exploratory blinded annotations / candidate screening")
        layout = QVBoxLayout(group)
        boundary = muted_label(
            "Exploratory annotations preserve reviewed endpoints and missingness. "
            "They do not establish independent accuracy or clinical validity."
        )
        boundary.setWordWrap(True)
        layout.addWidget(boundary)
        self.validation_mode_checkbox = QCheckBox("Blinded annotation mode (hide tracker output)")
        self.validation_mode_checkbox.setToolTip(
            "Isolates manual validation annotations from initialization, correction and "
            "method tuning. Unmapped holders are saved as ambiguous, never invented."
        )
        self.validation_mode_checkbox.toggled.connect(self._validation_mode_changed)
        layout.addWidget(self.validation_mode_checkbox)

        form = QFormLayout()
        self.validation_reviewer_edit = QLineEdit()
        self.validation_reviewer_edit.setPlaceholderText("e.g. reviewer-A")
        form.addRow("Reviewer ID", self.validation_reviewer_edit)
        self.validation_session_edit = QLineEdit()
        self.validation_session_edit.setPlaceholderText("blinded session ID")
        form.addRow("Review session", self.validation_session_edit)
        self.validation_repeat_spin = QSpinBox()
        self.validation_repeat_spin.setRange(0, 99)
        self.validation_repeat_spin.setToolTip(
            "Use a new blinded session and repeat index for repeated single-reviewer evidence."
        )
        form.addRow("Repeat index", self.validation_repeat_spin)
        self.validation_stratum_combo = QComboBox()
        for value, label in (
            ("clean_visible", "Clean visibility"),
            ("motion_blur", "Motion blur"),
            ("holder_overlap", "Holder overlap"),
            ("partial_occlusion", "Partial occlusion"),
            ("movement_extreme", "Movement extreme"),
        ):
            self.validation_stratum_combo.addItem(label, value)
        form.addRow("Prespecified stratum", self.validation_stratum_combo)
        layout.addLayout(form)

        actions = QHBoxLayout()
        self.save_validation_frame_button = QPushButton("Save current held-out frame")
        self.save_validation_frame_button.clicked.connect(self._save_validation_frame)
        self.clear_validation_frame_button = QPushButton("Clear frame draft")
        self.clear_validation_frame_button.clicked.connect(self._clear_validation_frame)
        actions.addWidget(self.save_validation_frame_button, 1)
        actions.addWidget(self.clear_validation_frame_button)
        layout.addLayout(actions)
        self.validation_annotation_status = muted_label(
            "Off. Tracker output remains visible; no held-out annotation is being collected."
        )
        self.validation_annotation_status.setWordWrap(True)
        layout.addWidget(self.validation_annotation_status)
        return group

    @Slot(bool)
    def _validation_mode_changed(self, enabled: bool) -> None:
        if enabled:
            series_id = self.source_combo.currentText().strip().upper()
            registered = self._corpus_sources.get(series_id)
            scientific_mov = bool(
                self._reader is not None
                and self._video_path is not None
                and self._video_path.suffix.lower() == ".mov"
                and "opencv" not in str(getattr(self._reader.metadata, "backend", "")).lower()
                and series_id in {"E1", "E2", "E3"}
                and registered is not None
                and Path(registered.path).resolve() == self._video_path
                and registered.identity is not None
                and registered.identity.sha256 == self._video_sha256
            )
            if not scientific_mov:
                self.validation_mode_checkbox.blockSignals(True)
                self.validation_mode_checkbox.setChecked(False)
                self.validation_mode_checkbox.blockSignals(False)
                self.validation_annotation_status.setText(
                    "Blinded validation requires the registered original timestamp-indexed "
                    "E1, E2 or E3 MOV source with matching SHA-256."
                )
                return
            self.pause_playback()
            self.ab_review_checkbox.setChecked(False)
            self._canvas_before_validation = self.canvas.annotation_edges()
            self._validation_annotation_mode = True
            self.canvas.set_mapping_target(None)
            self._load_validation_draft(self._frame_index)
            self.validation_annotation_status.setText(
                "Blinded mode active: tracker overlays and chain plots are hidden. Map only "
                "image-observed edges; unmapped holders will remain ambiguous/missing."
            )
        else:
            self._validation_annotation_mode = False
            self.canvas.set_mapping_target(None)
            self.canvas.clear_annotations(emit=False)
            return_frame = (
                int(self._annotation_frame_index)
                if self._tracking_result is None and self._annotation_frame_index is not None
                else self._frame_index
            )
            self.show_frame(return_frame)
            if self._tracking_result is None and self._canvas_before_validation:
                self._updating = True
                try:
                    self.canvas.set_edges(self._canvas_before_validation, emit=False)
                finally:
                    self._updating = False
                self._refresh_annotation_table()
            self.validation_annotation_status.setText(
                f"Blinded mode off · {len(self._validation_reviews):,} holder reviews retained "
                "separately from tracker corrections."
            )
            self._canvas_before_validation = {}
        self._refresh_validation_panel()
        self._update_action_state()

    def _load_validation_draft(self, frame_index: int) -> None:
        if not self._validation_annotation_mode:
            return
        draft = self._validation_drafts.get(int(frame_index), {})
        edges = {
            sensor_id: (entry["lower_xy"], entry["upper_xy"])
            for sensor_id, entry in draft.items()
            if sensor_id in SENSOR_IDS
            and entry.get("lower_xy") is not None
            and entry.get("upper_xy") is not None
        }
        self._updating = True
        try:
            self.canvas.set_edges(edges, emit=False)
            for sensor_id in edges:
                self.canvas.set_holder_visible(sensor_id, True)
        finally:
            self._updating = False
        self._refresh_annotation_table()

    @Slot()
    def _clear_validation_frame(self) -> None:
        if not self._validation_annotation_mode:
            return
        self._validation_drafts.pop(self._frame_index, None)
        self.canvas.clear_annotations(emit=False)
        self._refresh_annotation_table()
        self.validation_annotation_status.setText(
            f"Cleared the unsaved blinded draft at frame {self._frame_index}."
        )

    @Slot()
    def _save_validation_frame(self) -> None:
        if not self._validation_annotation_mode or self._reader is None or self._video_path is None:
            return
        reviewer = self.validation_reviewer_edit.text().strip()
        session_id = self.validation_session_edit.text().strip()
        if not reviewer or not session_id:
            self.validation_annotation_status.setText(
                "Reviewer ID and blinded review-session ID are required before saving."
            )
            return
        try:
            from cervical_imu_lab.video.validation_evidence import (
                AnnotationReview,
                FrameKey,
                ReferenceVisibility,
            )

            frame = self._reader.frame(self._frame_index)
            series_id = self.source_combo.currentText().strip().upper()
            trial_id = str(self.trial_combo.currentData() or f"{series_id}_screening_pending")
            repeat_index = int(self.validation_repeat_spin.value())
            frame_key = FrameKey(
                series_id=series_id,
                trial_id=trial_id,
                source_video_sha256=str(self._video_sha256 or ""),
                frame_index=self._frame_index,
            )
            identity = (frame_key.canonical(), reviewer, session_id, repeat_index)
            self._validation_reviews = [
                review
                for review in self._validation_reviews
                if (
                    review.frame_key.canonical(),
                    review.reviewer_id,
                    review.review_session_id,
                    review.repeat_index,
                )
                != identity
            ]
            draft = self._validation_drafts.get(self._frame_index, {})
            for sensor_id in SENSOR_IDS:
                entry = draft.get(sensor_id)
                visible = bool(
                    entry is not None
                    and entry.get("lower_xy") is not None
                    and entry.get("upper_xy") is not None
                )
                self._validation_reviews.append(
                    AnnotationReview(
                        frame_key=frame_key,
                        pts=int(frame.pts),
                        presentation_time_s=float(frame.timestamp_s),
                        sensor_id=sensor_id,
                        reviewer_id=reviewer,
                        review_session_id=session_id,
                        repeat_index=repeat_index,
                        visibility=(
                            ReferenceVisibility.VISIBLE if visible else ReferenceVisibility.AMBIGUOUS
                        ),
                        lower_xy=(tuple(float(value) for value in entry["lower_xy"]) if visible else None),
                        upper_xy=(tuple(float(value) for value in entry["upper_xy"]) if visible else None),
                        blinded_to_method_output=True,
                        notes=("MOV-native held-out manual review; unmapped means ambiguous/missing"),
                    )
                )
            self._validation_review_metadata = [
                row
                for row in self._validation_review_metadata
                if not (
                    tuple(row.get("frame_key", ())) == frame_key.canonical()
                    and str(row.get("reviewer_id", "")) == reviewer
                    and str(row.get("review_session_id", "")) == session_id
                    and int(row.get("repeat_index", -1)) == repeat_index
                )
            ]
            self._validation_review_metadata.append(
                {
                    "frame_key": frame_key.canonical(),
                    "reviewer_id": reviewer,
                    "review_session_id": session_id,
                    "repeat_index": repeat_index,
                    "source_video_name": self._video_path.name,
                    "stratum": str(self.validation_stratum_combo.currentData()),
                    "evidence_use": "held_out_validation",
                    "method_output_visible": False,
                    "imu_used": False,
                }
            )
            visible_count = len(draft)
            self.validation_annotation_status.setText(
                f"Saved frame {self._frame_index} / PTS {int(frame.pts)}: "
                f"{visible_count}/8 visible edges, {8 - visible_count}/8 explicit ambiguous "
                f"records · {len(self._validation_reviews):,} holder reviews total."
            )
            self._refresh_validation_panel()
            self.annotationSessionChanged.emit()
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            self.validation_annotation_status.setText(f"Validation frame rejected: {exc}")

    @Slot(bool)
    def _roi_drawing_toggled(self, enabled: bool) -> None:
        if not hasattr(self, "canvas"):
            return
        if enabled and self.roi_lock_checkbox.isChecked():
            self.draw_roi_button.blockSignals(True)
            self.draw_roi_button.setChecked(False)
            self.draw_roi_button.blockSignals(False)
            self.roi_status.setText("Unlock the reviewed ROI before drawing a replacement.")
            return
        self.canvas.set_roi_drawing_enabled(bool(enabled))
        if enabled:
            self.roi_status.setText(
                "Drag the holder region in the upright source frame; review it before locking."
            )

    @Slot(object)
    def _roi_drawing_finished(self, _roi: object) -> None:
        self.draw_roi_button.blockSignals(True)
        self.draw_roi_button.setChecked(False)
        self.draw_roi_button.blockSignals(False)
        self._roi_changed(self.canvas.roi_rect())

    @Slot(object)
    def _roi_changed(self, roi: object) -> None:
        if roi is None:
            self.roi_status.setText("Spatial ROI: full upright source frame (no crop).")
            self.roi_lock_checkbox.blockSignals(True)
            self.roi_lock_checkbox.setChecked(False)
            self.roi_lock_checkbox.blockSignals(False)
        else:
            x, y, width, height = (float(value) for value in roi)
            lock = "locked" if self.roi_lock_checkbox.isChecked() else "not locked"
            self.roi_status.setText(
                f"Upright native-pixel ROI: x={x:.0f}, y={y:.0f}, w={width:.0f}, h={height:.0f} · {lock}."
            )
        self.annotationSessionChanged.emit()
        self._preprocessing_changed()

    @Slot(bool)
    def _roi_lock_changed(self, locked: bool) -> None:
        if hasattr(self, "canvas"):
            self.canvas.set_roi_locked(bool(locked))
        if locked:
            self.draw_roi_button.blockSignals(True)
            self.draw_roi_button.setChecked(False)
            self.draw_roi_button.blockSignals(False)
        self._roi_changed(self.canvas.roi_rect() if hasattr(self, "canvas") else None)

    @Slot()
    def _clear_spatial_roi(self) -> None:
        if hasattr(self, "canvas"):
            self.canvas.clear_roi()

    def _selection_changed(self, *_args: object) -> None:
        self.annotationSessionChanged.emit()
        self._preprocessing_changed()

    def _set_marker_from_current(self, marker: str) -> None:
        if marker not in self.marker_spins or not self._timestamps.size:
            return
        self.marker_spins[marker].setValue(self._frame_index)

    def _tracking_range_changed(self, marker: str, value: int) -> None:
        if self._marker_syncing or marker not in getattr(self, "marker_spins", {}):
            return
        self._marker_syncing = True
        try:
            self.marker_spins[marker].setValue(int(value))
        finally:
            self._marker_syncing = False
        self._marker_changed(marker, int(value))

    def _marker_changed(self, marker: str, value: int) -> None:
        if marker not in self._analysis_markers:
            return
        resolved = int(value) if int(value) >= 0 else None
        self._analysis_markers[marker] = resolved
        self._neutral_analysis = None
        self._cycle_analysis = None
        self._neutral_candidates = ()
        self._confirmed_neutral_ids.clear()
        self._rejected_neutral_ids.clear()
        if hasattr(self, "neutral_candidate_table"):
            self.neutral_candidate_table.setRowCount(0)
        if hasattr(self, "neutral_angle_plot"):
            self._refresh_neutral_plots()
        if not self._marker_syncing and resolved is not None:
            self._marker_syncing = True
            try:
                if marker == "analysis_start" and hasattr(self, "start_frame_spin"):
                    self.start_frame_spin.setValue(resolved)
                elif marker == "analysis_stop" and hasattr(self, "stop_frame_spin"):
                    self.stop_frame_spin.setValue(resolved)
            finally:
                self._marker_syncing = False
        self._refresh_temporal_status()
        self.annotationSessionChanged.emit()
        self._update_action_state()

    def _reset_analysis_markers(self, maximum: int) -> None:
        self._marker_syncing = True
        try:
            for spin in self.marker_spins.values():
                spin.setRange(-1, int(maximum))
                spin.setValue(-1)
            self.marker_spins["analysis_start"].setValue(0)
            self.marker_spins["analysis_stop"].setValue(int(maximum))
            self._analysis_markers = {
                key: (0 if key == "analysis_start" else int(maximum) if key == "analysis_stop" else None)
                for key in self._analysis_markers
            }
        finally:
            self._marker_syncing = False
        self._neutral_analysis = None
        self._cycle_analysis = None
        self._neutral_candidates = ()
        self._confirmed_neutral_ids.clear()
        self._rejected_neutral_ids.clear()
        if hasattr(self, "neutral_candidate_table"):
            self.neutral_candidate_table.setRowCount(0)
            self._refresh_neutral_plots()
        self._refresh_temporal_status()

    def _temporal_selection_payload(self) -> dict[str, object]:
        markers: dict[str, dict[str, object] | None] = {}
        presentation_pts = (
            tuple(int(value) for value in self._reader.metadata.presentation_pts)
            if self._reader is not None
            else ()
        )
        for marker, frame_index in self._analysis_markers.items():
            markers[marker] = (
                {
                    "frame_index": int(frame_index),
                    "presentation_pts": (
                        presentation_pts[frame_index] if frame_index < len(presentation_pts) else None
                    ),
                    "presentation_time_s": float(self._timestamps[frame_index]),
                    "pts_s": float(self._timestamps[frame_index]),
                }
                if frame_index is not None
                and self._timestamps.size
                and 0 <= frame_index < len(self._timestamps)
                else None
            )
        return {
            "coordinate_space": "source_presentation_timeline",
            "markers": markers,
            "stationary_margin_frames": self.stationary_margin_spin.value(),
            "neutral_candidate_status": "investigator_review_required",
            "spatial_transform_independent": True,
        }

    def _analysis_bounds(self) -> tuple[int, int]:
        if not self._timestamps.size:
            return (0, 0)
        if hasattr(self, "shared_video_registry"):
            # Preparation must still reach a geometry reference outside the trial.
            # The shared measurement interval is independently enforced by the calculator.
            return (0, len(self._timestamps) - 1)
        maximum = len(self._timestamps) - 1
        start = self._analysis_markers.get("analysis_start")
        stop = self._analysis_markers.get("analysis_stop")
        first = max(0, min(int(start) if start is not None else 0, maximum))
        last = max(first, min(int(stop) if stop is not None else maximum, maximum))
        return first, last

    def _refresh_temporal_status(self) -> None:
        self._sync_video_crop_fields()
        if not hasattr(self, "temporal_status"):
            return
        start = self._analysis_markers.get("analysis_start")
        stop = self._analysis_markers.get("analysis_stop")
        ordered = [
            self._analysis_markers.get(name)
            for name in (
                "analysis_start",
                "neutral_start",
                "neutral_reference",
                "neutral_end",
                "movement_onset",
                "movement_end",
                "analysis_stop",
            )
        ]
        finite = [value for value in ordered if value is not None]
        if start is None or stop is None or start >= stop:
            self.temporal_status.setText(
                "Set an ordered analysis start and stop; temporal trimming is currently invalid."
            )
            return
        if finite != sorted(finite):
            self.temporal_status.setText(
                "Temporal markers are not chronological. Each marker remains independent; review them."
            )
            return
        neutral_complete = all(
            self._analysis_markers.get(name) is not None
            for name in ("neutral_start", "neutral_reference", "neutral_end")
        )
        movement_complete = all(
            self._analysis_markers.get(name) is not None for name in ("movement_onset", "movement_end")
        )
        if neutral_complete and movement_complete:
            try:
                self._temporal_selection()
            except (ImportError, TypeError, ValueError) as exc:
                self.temporal_status.setText(f"Temporal selection requires review: {exc}")
                return
        duration = (
            float(self._timestamps[stop] - self._timestamps[start])
            if self._timestamps.size and stop < len(self._timestamps)
            else float("nan")
        )
        self.temporal_status.setText(
            f"Analysis frames {start:,}–{stop:,} ({duration:.3f} s PTS span) · "
            f"neutral {'reviewed' if neutral_complete else 'not set'} · "
            f"movement {'reviewed' if movement_complete else 'not set'} · "
            "offline interval remains linked to the immutable full source."
        )

    @Slot()
    def _propose_neutral_and_cycles(self) -> None:
        if self._tracking_result is None:
            self.temporal_status.setText(
                "Track the selected offline interval first; neutral and cycle candidates need "
                "observed motion."
            )
            return
        self.temporal_status.setText(
            "Computing neutral dwell/crossing and cycle candidates; every candidate remains unconfirmed."
        )
        try:
            from cervical_imu_lab.video.comparison import (
                external_angle_from_positions,
                holder_relative_positions,
            )
            from cervical_imu_lab.video.neutral_cycles import (
                detect_offline_cycles,
                estimate_neutral_reference,
                neutral_reference_outputs,
                propose_neutral_events,
                review_neutral_candidates,
            )

            temporal = self._temporal_selection()
            result = self._analysis_tracking_result()
            if temporal is None or result is None:
                raise ValueError("all seven independently reviewed temporal markers are required")
            frames = np.asarray(result.frame_indices, dtype=np.int64)
            times = np.asarray(result.timestamps_s, dtype=np.float64)
            reference_frame = int(self._analysis_markers["neutral_reference"])
            matches = np.flatnonzero(frames == reference_frame)
            if not matches.size:
                raise ValueError("neutral reference frame is outside the tracked interval")
            reference_index = int(matches[0])
            positions = holder_relative_positions(
                result,
                result.profile,
                reference_index=reference_index,
                x_anterior_sign=int(self.camera_anterior_sign.currentData()),
            )
            external = external_angle_from_positions(
                positions,
                sensor_ids=tuple(result.sensor_ids),
                reference_index=reference_index,
            )
            raw_orientation = np.asarray(result.orientation_rad, dtype=float)
            x_sign = int(self.camera_anterior_sign.currentData())
            physiological_orientation = np.arctan2(-np.sin(raw_orientation), x_sign * np.cos(raw_orientation))
            if "S8" in tuple(result.sensor_ids):
                base_column = tuple(result.sensor_ids).index("S8")
                physiological_orientation = np.arctan2(
                    np.sin(physiological_orientation - physiological_orientation[:, base_column, None]),
                    np.cos(physiological_orientation - physiological_orientation[:, base_column, None]),
                )
            neutral = estimate_neutral_reference(
                frames,
                times,
                positions,
                physiological_orientation,
                external,
                temporal,
                sensor_ids=tuple(result.sensor_ids),
                holder_valid=np.asarray(result.valid, dtype=bool),
                external_valid=np.isfinite(external),
                min_valid_samples=max(1, min(3, int(np.count_nonzero(temporal.neutral_mask(frames, times))))),
            )
            outputs = neutral_reference_outputs(
                frames,
                times,
                positions,
                physiological_orientation,
                external,
                neutral,
                holder_valid=np.asarray(result.valid, dtype=bool),
                external_valid=np.isfinite(external),
            )
            candidates = tuple(
                candidate
                for candidate in propose_neutral_events(frames, times, outputs.external_angle_delta_deg)
                if candidate.representative_frame_index > int(self._analysis_markers["neutral_end"])
            )
            reviewed = review_neutral_candidates(
                candidates,
                accepted_ids=self._confirmed_neutral_ids & {item.candidate_id for item in candidates},
                rejected_ids=self._rejected_neutral_ids & {item.candidate_id for item in candidates},
            )
            cycles = detect_offline_cycles(
                frames,
                times,
                outputs.external_angle_delta_deg,
                reviewed_neutral_events=reviewed,
            )
            self._neutral_analysis = outputs
            self._neutral_candidates = reviewed
            self._cycle_analysis = cycles
            self._refresh_neutral_plots()
            self.temporal_status.setText(
                f"Robust neutral uses {len(neutral.sample_frame_indices)} reviewed frame(s); "
                f"proposed {len(reviewed)} later neutral event(s) and {len(cycles)} offline cycle(s). "
                "Candidates remain non-scientific until investigator confirmation."
            )
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            self.temporal_status.setText(f"Neutral/cycle proposal unavailable: {exc}")

    def _temporal_selection(self) -> object | None:
        required = (
            "analysis_start",
            "neutral_start",
            "neutral_reference",
            "neutral_end",
            "movement_onset",
            "movement_end",
            "analysis_stop",
        )
        if not self._timestamps.size or any(self._analysis_markers.get(key) is None for key in required):
            return None
        from cervical_imu_lab.video.selection import TemporalSelection

        frames = np.arange(len(self._timestamps), dtype=np.int64)
        margin = int(self.stationary_margin_spin.value())
        if (
            int(self._analysis_markers["movement_onset"]) - int(self._analysis_markers["analysis_start"])
            < margin
        ):
            raise ValueError("analysis start does not retain the requested pre-motion margin")
        if (
            int(self._analysis_markers["analysis_stop"]) - int(self._analysis_markers["movement_end"])
            < margin
        ):
            raise ValueError("analysis stop does not retain the requested post-motion margin")
        return TemporalSelection.from_timeline(
            frames,
            self._timestamps,
            analysis_start_frame=int(self._analysis_markers["analysis_start"]),
            neutral_start_frame=int(self._analysis_markers["neutral_start"]),
            neutral_reference_frame=int(self._analysis_markers["neutral_reference"]),
            neutral_end_frame=int(self._analysis_markers["neutral_end"]),
            movement_onset_frame=int(self._analysis_markers["movement_onset"]),
            movement_end_frame=int(self._analysis_markers["movement_end"]),
            analysis_stop_frame=int(self._analysis_markers["analysis_stop"]),
            source_video_sha256=str(self._video_sha256 or ""),
        )

    def _refresh_neutral_plots(self) -> None:
        outputs = self._neutral_analysis
        if outputs is None:
            for plot in (
                self.neutral_angle_plot,
                self.neutral_position_plot,
                self.neutral_orientation_plot,
            ):
                plot.clear()
            return
        times = np.asarray(outputs.timestamps_s, dtype=float)
        self.neutral_angle_plot.set_series(
            (
                PlotSeries(
                    times,
                    np.asarray(outputs.external_angle_delta_deg, dtype=float),
                    "Video endpoint-chain angle relative to reviewed neutral",
                    COLORS["teal"],
                    2.0,
                ),
            )
        )
        position_series = []
        orientation_series = []
        for column, sensor_id in enumerate(outputs.neutral.sensor_ids):
            delta = np.asarray(outputs.position_delta_xy[:, column], dtype=float)
            position_series.append(PlotSeries(times, np.linalg.norm(delta, axis=1), sensor_id, width=1.25))
            orientation_series.append(
                PlotSeries(
                    times,
                    np.rad2deg(outputs.holder_orientation_delta_rad[:, column]),
                    sensor_id,
                    width=1.25,
                )
            )
        self.neutral_position_plot.set_series(position_series)
        self.neutral_orientation_plot.set_series(orientation_series)
        self.neutral_candidate_table.setRowCount(len(self._neutral_candidates))
        for row, candidate in enumerate(self._neutral_candidates):
            values = (
                candidate.candidate_id,
                candidate.kind,
                f"{candidate.representative_frame_index} / {candidate.representative_pts_s:.3f} s",
                f"{candidate.score:.3f}",
                candidate.review_status,
            )
            for column, value in enumerate(values):
                self.neutral_candidate_table.setItem(row, column, QTableWidgetItem(str(value)))
        self.neutral_candidate_table.resizeColumnsToContents()
        confirmed = sum(item.review_status == "confirmed" for item in self._neutral_candidates)
        mode_counts: dict[str, int] = {}
        for cycle in self._cycle_analysis or ():
            mode_counts[cycle.boundary_mode] = mode_counts.get(cycle.boundary_mode, 0) + 1
        self.neutral_summary_label.setText(
            f"Neutral={len(outputs.neutral.sample_frame_indices)} reviewed frame(s), robust median; "
            f"later candidates={len(self._neutral_candidates)}, confirmed={confirmed}; "
            f"cycles={len(self._cycle_analysis or ())} ({mode_counts or {'none': 0}}). "
            "Missing holder observations remain missing and no cycle is forced through neutral."
        )

    def _review_neutral_candidate(self, accepted: bool) -> None:
        row = self.neutral_candidate_table.currentRow()
        if row < 0 or row >= len(self._neutral_candidates):
            self.neutral_summary_label.setText("Select a proposed neutral candidate row first.")
            return
        candidate_id = self._neutral_candidates[row].candidate_id
        if accepted:
            self._confirmed_neutral_ids.add(candidate_id)
            self._rejected_neutral_ids.discard(candidate_id)
        else:
            self._rejected_neutral_ids.add(candidate_id)
            self._confirmed_neutral_ids.discard(candidate_id)
        self._propose_neutral_and_cycles()

    def _preprocessing_changed(self, *_args: object) -> None:
        if not hasattr(self, "ab_input_permission_note"):
            return
        from .video_tracking_input import refresh, selected_profiles

        refresh(self)
        roi = self.canvas.roi_rect() if hasattr(self, "canvas") else None
        crop = "locked ROI" if roi is not None and self.roi_lock_checkbox.isChecked() else "full frame"
        custom_allowed = bool(selected_profiles(self) & {
            "classical_clahe",
            "classical_denoise_clahe",
            "classical_gradient",
        })
        self.custom_preprocessing_checkbox.setEnabled(custom_allowed and self._active_worker is None)
        custom_enabled = custom_allowed and self.custom_preprocessing_checkbox.isChecked()
        for control in (self.clahe_clip_spin, self.clahe_tile_spin, self.denoise_sigma_spin):
            control.setEnabled(custom_enabled and self._active_worker is None)
        try:
            config = self._preprocessing_config()
            effective = self._effective_roi()
            expansion = (
                " · fail-safe expanded"
                if effective is not None and bool(effective[1].fail_safe_expanded)
                else ""
            )
            self.preprocessing_status.setText(
                f"Profile={config.profile.value} · {crop}{expansion} · mode={config.mode.value} · "
                f"scale={float(self.preprocessing_scale_combo.currentData() or 1.0):g}× · "
                f"model window={config.model_input_resolution or 'runtime default'} · "
                f"config {config.configuration_sha256[:12]}…. Backend temporal behaviour is preserved."
            )
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            self.preprocessing_status.setText(f"Invalid preprocessing configuration: {exc}")
        if self._reader is not None and self._timestamps.size:
            self.show_frame(self._frame_index)
        self.annotationSessionChanged.emit()
        self._update_action_state()

    def _automatic_execution_plan(self):
        from .video_tracking_input import plan

        return plan(self)

    def _preprocessing_payload(self, *, profile_id: str | None = None) -> dict[str, object]:
        roi = self.canvas.roi_rect() if hasattr(self, "canvas") else None
        payload = {
            "profile_id": str(profile_id or self.preprocessing_profile_combo.currentData() or "off"),
            "enabled": str(profile_id or self.preprocessing_profile_combo.currentData() or "off") != "off",
            "preview_representation": str(self.preview_representation_combo.currentData() or "original"),
            "preview_scope": str(self.preview_scope_combo.currentData() or "full"),
            "processing_mode": self._automatic_execution_plan()["processing_mode"],
            "execution_plan": self._automatic_execution_plan(),
            "legacy_processing_mode": getattr(self, "_legacy_processing_mode", None),
            "tapnext_correction_mode": self.correction_mode_combo.currentData(),
            "allow_yellow_predictions": self.allow_yellow_predictions.isChecked(),
            "plausibility_configuration": self._plausibility_configuration,
            "scale": float(self.preprocessing_scale_combo.currentData() or 1.0),
            "model_input_resolution": self.model_input_resolution_combo.currentData(),
            "ab_model_input_resolution_a": self.ab_model_input_resolution_a_combo.currentData(),
            "ab_model_input_resolution_b": self.ab_model_input_resolution_b_combo.currentData(),
            "ab_profile_a": str(self.ab_profile_a_combo.currentData() or "off"),
            "ab_profile_b": str(self.ab_profile_b_combo.currentData() or "classical_clahe"),
            "spatial_roi_upright_native_xywh": list(roi) if roi is not None else None,
            "roi_locked": bool(self.roi_lock_checkbox.isChecked()),
            "roi_padding_px": int(self.roi_padding_spin.value()),
            "roi_fail_safe_expansion": bool(self.roi_fail_safe_checkbox.isChecked()),
            "geometry_assistance": bool(self.geometry_assistance_checkbox.isChecked()),
            "rigid_geometry_assistance": False,
            "ab_geometry_a": "unassisted",
            "ab_geometry_b": "unassisted",
            "prepared_cache": bool(self.prepared_cache_checkbox.isChecked()),
            "reuse_pass_cache": bool(self.pass_cache_checkbox.isChecked()),
            "ab_spatial_mode": str(self.ab_spatial_mode_combo.currentData() or "same"),
            "source_is_immutable": True,
            "offline_primary": True,
            "predictive_backend_nature_preserved": True,
            "advanced_override": bool(self.custom_preprocessing_checkbox.isChecked()),
            "advanced_parameters": {
                "clahe_clip_limit": float(self.clahe_clip_spin.value()),
                "clahe_tile_grid": int(self.clahe_tile_spin.value()),
                "denoise_sigma": float(self.denoise_sigma_spin.value()),
                "learned_contract_deviation_explicit": bool(
                    self.allow_learned_deviation_checkbox.isChecked()
                ),
            },
        }
        try:
            config = self._preprocessing_config(profile_id=profile_id)
            payload["effective_config"] = config.canonical_payload()
            payload["configuration_sha256"] = config.configuration_sha256
            effective = self._effective_roi()
            payload["effective_spatial_selection"] = effective[1].to_dict() if effective is not None else None
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            payload["configuration_error"] = str(exc)
        return payload

    def _reviewed_roi_points(self) -> np.ndarray | None:
        points: list[np.ndarray] = []
        for lower, upper in self._reference_holder_edges().values():
            points.extend((np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)))
        if ((self.backend_combo.currentData() or {}).get("id") == "tapnext"
                and self.correction_mode_combo.currentData() == "forward_only"):
            # The fixed preprocessing crop may expand around initial mapping,
            # but never use later reference coordinates to choose earlier crops.
            return np.asarray(points, dtype=np.float64) if points else None
        first = (self._annotation_frame_index if hasattr(self, "shared_video_registry")
                 and self._annotation_frame_index is not None else self.start_frame_spin.value())
        for frame, entries in self._corrections.items():
            if not (first <= int(frame) <= self.stop_frame_spin.value()):
                continue
            for entry in entries.values():
                if not bool(entry.get("visible", False)):
                    continue
                for key in ("lower_xy", "upper_xy"):
                    point = np.asarray(entry.get(key, ()), dtype=float)
                    if point.shape == (2,) and np.isfinite(point).all():
                        points.append(point)
        return np.asarray(points, dtype=np.float64) if points else None

    def _effective_roi(self) -> tuple[object, object] | None:
        if (
            self._reader is None
            or not hasattr(self, "roi_lock_checkbox")
            or not self.roi_lock_checkbox.isChecked()
        ):
            return None
        roi = self.canvas.roi_rect()
        if roi is None:
            return None
        from cervical_imu_lab.video.selection import LockedSpatialSelection, PixelROI

        metadata = self._reader.metadata
        width = int(getattr(metadata, "upright_width_px", metadata.width_px))
        height = int(getattr(metadata, "upright_height_px", metadata.height_px))
        x, y, roi_width, roi_height = (float(value) for value in roi)
        x0 = max(0, min(int(np.floor(x)), width - 1))
        y0 = max(0, min(int(np.floor(y)), height - 1))
        x1 = max(x0 + 1, min(int(np.ceil(x + roi_width)), width))
        y1 = max(y0 + 1, min(int(np.ceil(y + roi_height)), height))
        padding = int(self.roi_padding_spin.value())
        selection = LockedSpatialSelection(
            source_width=width,
            source_height=height,
            manual_roi=PixelROI(x0, y0, x1 - x0, y1 - y0),
            padding_px=padding,
            boundary_guard_px=max(2, padding // 2),
            fail_safe_padding_px=padding,
            source_video_sha256=str(self._video_sha256 or ""),
        )
        observations = self._reviewed_roi_points() if self.roi_fail_safe_checkbox.isChecked() else None
        return selection, selection.effective_roi(observations)

    def _preprocessing_config(
        self,
        *,
        profile_id: str | None = None,
        force_full_frame: bool = False,
        model_input_resolution: int | None | str = "selected",
    ) -> object:
        from cervical_imu_lab.video.preprocessing import (
            PreprocessingConfig,
            PreprocessingProfile,
            PreprocessingStep,
            ProcessingMode,
            ResizeInterpolation,
        )

        selected = str(profile_id or self.preprocessing_profile_combo.currentData() or "off")
        profile_lookup = {
            "off": PreprocessingProfile.OFF_ORIGINAL,
            "classical_gray": PreprocessingProfile.CLASSICAL_GRAY,
            "classical_clahe": PreprocessingProfile.CLASSICAL_GRAY_CLAHE,
            "classical_denoise_clahe": PreprocessingProfile.CLASSICAL_DENOISE_CLAHE,
            "classical_gradient": PreprocessingProfile.CLASSICAL_SCHARR,
            "classical_edge_distance": PreprocessingProfile.CLASSICAL_EDGE_DISTANCE,
            "hlg_luma_experimental": PreprocessingProfile.EXPERIMENTAL_HLG_TO_SRGB,
            "learned_native_rgb": PreprocessingProfile.LEARNED_RGB_IDENTITY,
        }
        if selected not in profile_lookup:
            raise ValueError(f"unknown preprocessing profile: {selected}")
        effective = None if force_full_frame else self._effective_roi()
        roi = None if effective is None else effective[1].effective_roi.xywh
        scale = float(self.preprocessing_scale_combo.currentData() or 1.0)
        if self._reader is None:
            output_size = None
        else:
            metadata = self._reader.metadata
            width = int(getattr(metadata, "upright_width_px", metadata.width_px))
            height = int(getattr(metadata, "upright_height_px", metadata.height_px))
            base_width, base_height = (roi[2], roi[3]) if roi is not None else (width, height)
            output_size = (
                (max(1, round(base_width * scale)), max(1, round(base_height * scale)))
                if not np.isclose(scale, 1.0)
                else None
            )
        mode = ProcessingMode(self._automatic_execution_plan()["processing_mode"])
        allow_deviation = bool(self.allow_learned_deviation_checkbox.isChecked())
        profile = profile_lookup[selected]
        custom_enabled = bool(self.custom_preprocessing_checkbox.isChecked()) and selected in {
            "classical_clahe",
            "classical_denoise_clahe",
            "classical_gradient",
        }
        common = {
            "roi_upright_xywh": roi,
            "output_size_wh": output_size,
            "model_input_resolution": (
                self.model_input_resolution_combo.currentData()
                if model_input_resolution == "selected" else model_input_resolution
            ),
            "interpolation": ResizeInterpolation.CUBIC,
            "mode": mode,
            "allow_learned_contract_deviation": allow_deviation,
        }
        if not custom_enabled:
            return PreprocessingConfig.preset(profile, **common)
        steps = [PreprocessingStep.create("rgb_to_gray")]
        if selected == "classical_denoise_clahe":
            steps.append(
                PreprocessingStep.create(
                    "gaussian_denoise", kernel=3, sigma=float(self.denoise_sigma_spin.value())
                )
            )
        if selected in {"classical_clahe", "classical_denoise_clahe"}:
            steps.append(
                PreprocessingStep.create(
                    "clahe",
                    clip_limit=float(self.clahe_clip_spin.value()),
                    tile_grid=int(self.clahe_tile_spin.value()),
                )
            )
        else:
            steps.append(PreprocessingStep.create("scharr_magnitude", scale=0.25))
        return PreprocessingConfig(
            profile=PreprocessingProfile.CUSTOM_DECLARED,
            steps=tuple(steps),
            **common,
        )

    @Slot()
    def _clear_prepared_cache(self) -> None:
        try:
            from cervical_imu_lab.video.prepared_tracking import (
                clear_shared_prepared_frame_cache,
            )

            removed = int(clear_shared_prepared_frame_cache())
            self.preprocessing_status.setText(
                f"Cleared {removed:,} deterministic prepared-frame cache "
                f"entr{'y' if removed == 1 else 'ies'}."
            )
        except (ImportError, AttributeError, OSError, TypeError, ValueError):
            self.preprocessing_status.setText(
                "No persistent prepared-frame cache is currently available; source video was unchanged."
            )

    @Slot()
    def start_ab_comparison(self) -> bool:
        if self._active_worker is not None or self._tracking_result is None:
            self.ab_status.setText(
                "Run and review one baseline trajectory first; paired A/B uses identical source evidence."
            )
            return False
        baseline = self._tracking_result
        preprocessing = dict(getattr(baseline, "metadata", {}).get("tracker_input_preprocessing", {}))
        baseline_frames = np.asarray(getattr(baseline, "frame_indices", ()), dtype=np.int64)
        seed = self._initial_tracking_edges()
        if (
            str(preprocessing.get("source_sha256", "")) != str(self._video_sha256 or "")
            or baseline_frames.size == 0
            or not seed or int(baseline_frames[0]) != int(seed[0].frame_index)
            or int(baseline_frames[-1]) != int(self.stop_frame_spin.value())
            or tuple(getattr(baseline, "sensor_ids", ())) != SENSOR_IDS
        ):
            self.ab_status.setText(
                "The reviewed baseline does not match the active source, holder identities or "
                "analysis interval. Run and review a new baseline before paired A/B."
            )
            return False
        self.ab_status.setText(
            "Paired offline A/B requested; configurations will reuse the same source, interval, "
            "holder identities and reviewed keyframes."
        )
        return self._start_ab_worker()

    def _ab_run_descriptor(
        self,
        *,
        backend_id: str,
        initial_edges: Sequence[object],
        reviewed_keyframes: Mapping[int, Sequence[object]],
        profile: object,
        tracking_config: object,
        config_a: object,
        config_b: object,
        geometry_config_a: object,
        geometry_config_b: object,
    ) -> dict[str, object]:
        if self._video_path is None or self._video_sha256 is None or not self._timestamps.size:
            raise ValueError("paired A/B run identity requires one immutable PTS-indexed source")
        start = int(initial_edges[0].frame_index)
        stop = int(self.stop_frame_spin.value())
        frames = np.arange(start, stop + 1, dtype=np.int64)
        timestamps = np.asarray(self._timestamps[start : stop + 1], dtype=np.float64)
        timeline_digest = sha256(frames.tobytes() + timestamps.tobytes()).hexdigest()
        info = dict(self.backend_combo.currentData() or {})
        payload: dict[str, object] = {
            "schema": "cervical_imu_lab.paired_ab_run_descriptor.v1",
            "source_video": str(self._video_path),
            "source_sha256": self._video_sha256,
            "timeline": {
                "start_frame": start,
                "stop_frame": stop,
                "start_pts_s": float(timestamps[0]),
                "stop_pts_s": float(timestamps[-1]),
                "frame_count": int(frames.size),
                "frame_pts_digest_sha256": timeline_digest,
            },
            "annotation_reference_frame": self._annotation_frame_index,
            "initial_edges": _stable_ab_value(initial_edges),
            "reviewed_keyframes": _stable_ab_value(reviewed_keyframes),
            "tapnext_correction_mode": self.correction_mode_combo.currentData(),
            "holder_geometry_profile": _stable_ab_value(profile),
            "backend": {
                "id": backend_id,
                "display_name": info.get("name", self.backend_combo.currentText()),
                "availability_reason": info.get("reason", ""),
            },
            "tracking_config": _stable_ab_value(tracking_config),
            "configuration_a": config_a.canonical_payload(),
            "configuration_b": config_b.canonical_payload(),
            "configuration_sha256_a": config_a.configuration_sha256,
            "configuration_sha256_b": config_b.configuration_sha256,
            "ab_spatial_mode": str(self.ab_spatial_mode_combo.currentData() or "same"),
            "sensor_center_offset_applied": bool(self.geometry_assistance_checkbox.isChecked()),
            "geometry_configuration_a": geometry_config_a.canonical_payload(),
            "geometry_configuration_b": geometry_config_b.canonical_payload(),
            "geometry_configuration_sha256_a": geometry_config_a.configuration_sha256,
            "geometry_configuration_sha256_b": geometry_config_b.configuration_sha256,
            "trajectory_representation": "raw_observations_missingness_preserved",
            "offline_primary": True,
            "imu_used_for_selection": False,
        }
        if backend_id == "tapnext" and (
            config_a.model_input_resolution or 256
        ) != (config_b.model_input_resolution or 256):
            payload["model_checkpoint_factor_differs"] = True
            payload["model_window_comparison_note"] = (
                "TAPNext++ 512 uses a separate 512-finetuned checkpoint; "
                "this comparison changes resolution and checkpoint together."
            )
        payload["run_id"] = _ab_payload_sha256(payload)
        return payload

    def _start_ab_worker(self) -> bool:
        if self._video_path is None or self._active_worker is not None:
            return False
        info = self.backend_combo.currentData() or {}
        backend_id = str(info.get("id", "klt"))
        execution = self._automatic_execution_plan()
        if execution["blocked_reason"]:
            self.ab_status.setText(execution["blocked_reason"])
            return False
        initial_edges = self._initial_tracking_edges()
        if len(initial_edges) != len(SENSOR_IDS):
            self.ab_status.setText("Paired A/B requires all eight reviewed initial holder edges.")
            return False
        tracking_config = self._tracking_config_for_prepared_input()
        try:
            from cervical_imu_lab.video.geometry_assistance import GeometryAssistanceConfig

            split_spatial = str(self.ab_spatial_mode_combo.currentData() or "same") == "full_vs_roi"
            if split_spatial and self._effective_roi() is None:
                raise ValueError("A full-frame / B ROI comparison requires a locked reviewed ROI")
            config_a = self._preprocessing_config(
                profile_id=str(self.ab_profile_a_combo.currentData() or "off"),
                force_full_frame=split_spatial,
                model_input_resolution=self.ab_model_input_resolution_a_combo.currentData(),
            )
            config_b = self._preprocessing_config(
                profile_id=str(self.ab_profile_b_combo.currentData() or "classical_clahe"),
                model_input_resolution=self.ab_model_input_resolution_b_combo.currentData(),
            )
            config_a.validate_backend(backend_id)
            config_b.validate_backend(backend_id)
            # Retain the descriptor schema for historical A/B records, not an active option.
            geometry_config_a = GeometryAssistanceConfig(enabled=False)
            geometry_config_b = GeometryAssistanceConfig(enabled=False)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            self.ab_status.setText(f"Paired A/B rejected: {exc}")
            return False
        if (
            config_a.configuration_sha256 == config_b.configuration_sha256
            and geometry_config_a.configuration_sha256 == geometry_config_b.configuration_sha256
        ):
            self.ab_status.setText(
                "A and B tracking input configurations are identical; "
                "select at least one controlled difference."
            )
            return False
        profile = self.effective_holder_profile()
        reviewed_keyframes = self._reviewed_tracking_keyframes()
        descriptor = self._ab_run_descriptor(
            backend_id=backend_id,
            initial_edges=initial_edges,
            reviewed_keyframes=reviewed_keyframes,
            profile=profile,
            tracking_config=tracking_config,
            config_a=config_a,
            config_b=config_b,
            geometry_config_a=geometry_config_a,
            geometry_config_b=geometry_config_b,
        )
        self._cancel_event = Event()

        def make_worker(config: object) -> _TrackingWorker:
            return _TrackingWorker(
                path=self._video_path,
                edges=initial_edges,
                profile=profile,
                backend_id=backend_id,
                start_frame=initial_edges[0].frame_index,
                stop_frame=self.stop_frame_spin.value(),
                cancel_event=self._cancel_event,
                tracking_config=tracking_config,
                reviewed_keyframes=(reviewed_keyframes if reviewed_keyframes else None),
                preprocessing_config=config,
                use_prepared_cache=self.prepared_cache_checkbox.isChecked(),
                reuse_pass_cache=self.pass_cache_checkbox.isChecked(),
                processing_mode=str(config.mode.value),
                tapnext_correction_mode=str(self.correction_mode_combo.currentData()),
                sensor_center_offset_applied=self.geometry_assistance_checkbox.isChecked(),
                plausibility_configuration=self._plausibility_configuration,
            )

        worker = _ABTrackingWorker(
            make_worker(config_a),
            make_worker(config_b),
            run_id=str(descriptor["run_id"]),
            descriptor=descriptor,
        )
        worker.signals.progress.connect(self._tracking_progress_changed)
        worker.signals.result.connect(self._ab_tracking_completed)
        worker.signals.failed.connect(self._tracking_failed)
        worker.signals.finished.connect(self._tracking_finished)
        self._active_worker = worker
        self.tracking_progress.setRange(0, 100)
        self.tracking_progress.setValue(0)
        self.tracking_progress.setVisible(True)
        self.cancel_tracking_button.setEnabled(True)
        self.ab_status.setText(
            f"Running paired offline A/B: {config_a.profile.value}/"
            f"{geometry_config_a.mode}/window {config_a.model_input_resolution or 'default'} "
            f"versus {config_b.profile.value}/{geometry_config_b.mode}/"
            f"window {config_b.model_input_resolution or 'default'}; no IMU signal is used for selection."
            + (" TAPNext++: resolution and 512-finetuned checkpoint change together."
               if descriptor.get("model_checkpoint_factor_differs") else "")
        )
        self._update_action_state()
        self._pool.start(worker)
        return True

    def _tracking_config_for_prepared_input(self) -> object:
        from cervical_imu_lab.video.backends.base import TrackingConfig

        config = TrackingConfig(
            support_points_per_holder=self.patch_feature_spin.value(),
            support_search_radius_px=self.patch_depth_spin.value(),
            enable_reference_correction=self.reference_lock_checkbox.isChecked(),
            reference_correction_interval_frames=self.reference_interval_spin.value(),
            enable_edge_refinement=self.dense_edge_refinement_checkbox.isChecked(),
        )
        if self._offline_multipass_selected():
            # Stage F derives its realized pixel parameters once from the mapped holder edge in
            # prepared-input coordinates. Applying the UI resize multiplier here would double-scale.
            return config
        scale = float(self.preprocessing_scale_combo.currentData() or 1.0)
        if np.isclose(scale, 1.0):
            return config
        scaled_window = max(5, int(round(config.window_size_px * scale)))
        if scaled_window % 2 == 0:
            scaled_window += 1
        return replace(
            config,
            window_size_px=scaled_window,
            maximum_forward_backward_px=config.maximum_forward_backward_px * scale,
            support_search_radius_px=max(1, round(config.support_search_radius_px * scale)),
            support_back_margin_px=max(0, round(config.support_back_margin_px * scale)),
            support_minimum_distance_px=config.support_minimum_distance_px * scale,
            support_cross_holder_exclusion_px=config.support_cross_holder_exclusion_px * scale,
            ransac_reprojection_px=config.ransac_reprojection_px * scale,
            maximum_frame_displacement_px=config.maximum_frame_displacement_px * scale,
            maximum_reference_correction_px=config.maximum_reference_correction_px * scale,
            edge_refinement_search_radius_px=max(1, round(config.edge_refinement_search_radius_px * scale)),
            maximum_edge_refinement_shift_px=config.maximum_edge_refinement_shift_px * scale,
        )

    def _build_geometry_group(self) -> QWidget:
        group = QGroupBox("Holder geometry")
        form = QFormLayout(group)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        self.profile_name = QLineEdit("Investigator-measured holder")
        self.profile_name.textChanged.connect(self._profile_changed)
        form.addRow("Profile", self.profile_name)

        self.edge_height_mm = self._dimension_spin(0.0, 200.0, " mm")
        self.edge_height_mm.setSpecialValueText("Enter measured height")
        self.edge_height_mm.setAccessibleName("Measured holder rear-edge height")
        self.edge_height_mm.setToolTip("Measured physical height of the visible holder rear edge.")
        form.addRow("Rear-edge height H", self.edge_height_mm)
        from .video_reference_edge import install

        install(self, form)

        self.offset_parallel_mm = self._dimension_spin(-150.0, 150.0, " mm")
        self.offset_parallel_mm.setAccessibleName("Sensing centre offset along rear edge")
        form.addRow("Centre offset ∥", self.offset_parallel_mm)
        self.offset_normal_mm = self._dimension_spin(-150.0, 150.0, " mm")
        self.offset_normal_mm.setAccessibleName("Sensing centre offset normal to rear edge")
        form.addRow("Centre offset ⟂", self.offset_normal_mm)
        self.geometry_assistance_checkbox.setParent(group)
        form.addRow(self.geometry_assistance_checkbox)

        self.holder_pitch_mm = self._dimension_spin(0.0, 200.0, " mm")
        self.holder_pitch_mm.setSpecialValueText("Not specified")
        self.holder_pitch_mm.setToolTip(
            "Nominal initial vertical pitch; never silently imposed as a moving-chain constraint."
        )
        # Retain historical metadata without presenting an equal-spacing input.
        self.holder_pitch_mm.setParent(group)
        self.holder_pitch_mm.hide()

        self.facing_combo = QComboBox()
        self.facing_combo.addItem("Edge Right", 1)
        self.facing_combo.addItem("Edge Left", -1)
        self.facing_combo.currentIndexChanged.connect(self._profile_changed)
        self.facing_combo.setToolTip(
            "Relative to the directed lower-to-upper edge: Right = clockwise normal (+n), "
            "Left = counterclockwise normal (−n), with image +X right and +Y down. "
            "A negative perpendicular offset reverses the direction; not anatomical left/right."
        )
        form.addRow("⟂ offset direction", self.facing_combo)

        self.camera_anterior_sign = QComboBox()
        self.camera_anterior_sign.addItem("Image right (+X) is anterior", 1)
        self.camera_anterior_sign.addItem("Image left (−X) is anterior", -1)
        self.camera_anterior_sign.setToolTip(
            "Declare which upright camera-image direction points anatomically anterior. "
            "This coordinate sign is independent of which side of a holder contains its sensor."
        )
        self.camera_anterior_sign.currentIndexChanged.connect(self._profile_changed)
        form.addRow("Anterior direction", self.camera_anterior_sign)

        self.geometry_verified = QCheckBox("Dimensions and offsets independently measured")
        self.geometry_verified.setToolTip(
            "Confirm holder height and both sensing-centre offsets are known; zero is not "
            "assumed physically valid without investigator confirmation."
        )
        self.geometry_verified.toggled.connect(self._profile_changed)
        form.addRow(self.geometry_verified)

        self.reference_posture = QComboBox()
        self.reference_posture.addItem("Not reviewed / unknown", "unknown")
        self.reference_posture.addItem("Confirmed extension reference", "extension")
        self.reference_posture.addItem("Observed flexion posture", "flexion")
        self.reference_posture.setToolTip(
            "The existing direction-aware estimator assumes its input geometry is the extension "
            "reference. Applying a flexion or unreviewed frame would impose the wrong posture."
        )
        self.reference_posture.currentIndexChanged.connect(self._reference_posture_changed)
        self.reference_posture.setParent(group)
        self.reference_posture.hide()  # Historical annotation metadata only; never an acceptance gate.
        self.endpoint_sigma_px = QDoubleSpinBox()
        self.endpoint_sigma_px.setDecimals(2)
        self.endpoint_sigma_px.setRange(0.01, 50.0)
        self.endpoint_sigma_px.setSingleStep(0.1)
        self.endpoint_sigma_px.setValue(1.0)
        self.endpoint_sigma_px.setSuffix(" px · assumed")
        self.endpoint_sigma_px.setToolTip(
            "Assumed one-sigma endpoint digitization error; 1 px is a disclosed assumption, "
            "not an independently measured precision. Applied independently per image coordinate "
            "to local segment endpoints and to the separate shared reference-line endpoints."
        )
        self.endpoint_sigma_px.valueChanged.connect(self._profile_changed)
        form.addRow("Endpoint uncertainty", self.endpoint_sigma_px)

        self.edge_height_sigma_mm = self._dimension_spin(0.0, 50.0, " mm")
        self.edge_height_sigma_mm.setSpecialValueText("Unknown / not entered")
        self.edge_height_sigma_mm.setToolTip(
            "Documented one-sigma physical holder-height uncertainty. Zero denotes unknown "
            "and is excluded from the partial reported budget, never claimed as exact certainty."
        )
        form.addRow("Holder-height σ", self.edge_height_sigma_mm)
        self.offset_parallel_sigma_mm = self._dimension_spin(0.0, 50.0, " mm")
        self.offset_parallel_sigma_mm.setSpecialValueText("Unknown / not entered")
        self.offset_parallel_sigma_mm.setToolTip(
            "Documented one-sigma uncertainty of the sensor-centre offset along the rear edge."
        )
        form.addRow("Centre offset ∥ σ", self.offset_parallel_sigma_mm)
        self.offset_normal_sigma_mm = self._dimension_spin(0.0, 50.0, " mm")
        self.offset_normal_sigma_mm.setSpecialValueText("Unknown / not entered")
        self.offset_normal_sigma_mm.setToolTip(
            "Documented one-sigma uncertainty of the sensor-centre offset normal to the rear edge."
        )
        form.addRow("Centre offset ⟂ σ", self.offset_normal_sigma_mm)
        self.holder_symmetry_combo = QComboBox()
        self.holder_symmetry_combo.addItem(
            "Directed rear edge · lower/upper endpoints distinct", "directed_edge"
        )
        self.holder_symmetry_combo.addItem(
            "180° edge ambiguity · reviewed orientation required", "edge_180_ambiguous"
        )
        self.holder_symmetry_combo.setToolTip(
            "Records the measured holder's relevant 2-D symmetry. Ambiguity never authorizes "
            "automatic identity or orientation reversal."
        )
        # Keep saved annotations readable; new setups use directed lower/upper endpoints.
        self.holder_symmetry_combo.setParent(group)
        self.holder_symmetry_combo.hide()
        self.uncertainty_diagnostic = muted_label(
            "Partial first-order uncertainty: enter measured geometry and map holder edges."
        )
        self.uncertainty_diagnostic.setWordWrap(True)
        form.addRow(self.uncertainty_diagnostic)
        return group

    def _build_annotation_group(self) -> QWidget:
        group = QGroupBox("Holders edges mapping")
        layout = QVBoxLayout(group)
        instructions = muted_label(
            "For each holder click LOWER then UPPER visible rear-edge endpoint. "
            "Drag an endpoint to correct it; hidden holders must remain invalid."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)

        self.holder_table = QTableWidget(len(SENSOR_IDS), 3)
        self.holder_table.setObjectName("holderAnnotationTable")
        self.holder_table.setHorizontalHeaderLabels(["Holder", "Source / visibility / review", "Confidence"])
        self.holder_table.verticalHeader().setVisible(False)
        self.holder_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.holder_table.setWordWrap(False)
        self.holder_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.holder_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.holder_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.holder_table.setFixedHeight(224)
        for row, sensor_id in enumerate(SENSOR_IDS):
            level = f"C{row}"
            self.holder_table.setItem(row, 0, QTableWidgetItem(f"{sensor_id} / {level}"))
            self.holder_table.setItem(row, 1, QTableWidgetItem("Not mapped"))
            self.holder_table.setItem(row, 2, QTableWidgetItem("—"))
        self.holder_table.currentCellChanged.connect(self._selected_holder_changed)
        layout.addWidget(self.holder_table)

        row = QHBoxLayout()
        self.mapping_status = QLabel("Map S1 lower endpoint")
        self.mapping_status.setWordWrap(True)
        row.addWidget(self.mapping_status, 1)
        self.snap_edge_button = QPushButton("Snap edge")
        self.snap_edge_button.setToolTip(
            "Fit the currently selected holder edge to nearby image gradients; review the result."
        )
        self.snap_edge_button.clicked.connect(self.snap_selected_edge)
        row.addWidget(self.snap_edge_button)
        layout.addLayout(row)
        buttons = QHBoxLayout()
        self.reference_frame_button = QPushButton("Use current frame")
        self.reference_frame_button.setToolTip(
            "Declare the displayed frame as the investigator-reviewed annotation reference."
        )
        self.reference_frame_button.clicked.connect(self.use_current_reference_frame)
        self.clear_annotations_button = QPushButton("Clear map")
        self.clear_annotations_button.clicked.connect(self.clear_annotations)
        buttons.addWidget(self.reference_frame_button)
        buttons.addWidget(self.clear_annotations_button)
        layout.addLayout(buttons)
        self.reference_frame_label = muted_label("Tracking initialization frame: not selected")
        layout.addWidget(self.reference_frame_label)
        return group

    def _build_tracking_group(self) -> QWidget:
        group = QGroupBox("Tracking backend")
        layout = QVBoxLayout(group)
        form = QFormLayout()
        self.backend_combo = QComboBox()
        self.backend_combo.currentIndexChanged.connect(self._backend_changed)
        self.backend_combo.activated.connect(self._backend_changed)
        form.addRow("Backend", self.backend_combo)
        from .imu_comparison_workspace import _CheckableComboBox

        self.tracking_trial_selector = _CheckableComboBox(noun="trials")
        self.tracking_trial_selector.setMinimumContentsLength(18)
        self.tracking_trial_selector.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tracking_trial_selector.setAccessibleName("Tracking trials")
        self.tracking_trial_selector.selectionChanged.connect(self._tracking_scope_changed)
        form.addRow("Tracking trials", self.tracking_trial_selector)
        self.tracking_scope_note = muted_label("")
        self.tracking_scope_note.setWordWrap(True)
        form.addRow(self.tracking_scope_note)
        self.start_frame_spin = QSpinBox()
        self.start_frame_spin.setRange(0, 0)
        self.start_frame_spin.setAccessibleName("Tracking start frame")
        self.start_frame_spin.valueChanged.connect(self._update_action_state)
        self.start_frame_spin.valueChanged.connect(
            lambda value: self._tracking_range_changed("analysis_start", value)
        )
        form.addRow("Start frame", self.start_frame_spin)
        self.stop_frame_spin = QSpinBox()
        self.stop_frame_spin.setRange(0, 0)
        self.stop_frame_spin.setAccessibleName("Tracking stop frame")
        self.stop_frame_spin.valueChanged.connect(self._update_action_state)
        self.stop_frame_spin.valueChanged.connect(
            lambda value: self._tracking_range_changed("analysis_stop", value)
        )
        form.addRow("End frame", self.stop_frame_spin)
        self.patch_feature_spin = QSpinBox()
        self.patch_feature_spin.setRange(4, 48)
        self.patch_feature_spin.setValue(24)
        self.patch_feature_spin.setToolTip(
            "Maximum distinct holder-patch corners. This is a cap, not a quota; "
            "raising it cannot manufacture texture and may not improve tracking."
        )
        form.addRow("Max patch features", self.patch_feature_spin)
        self.patch_depth_spin = QSpinBox()
        self.patch_depth_spin.setRange(3, 14)
        self.patch_depth_spin.setValue(7)
        self.patch_depth_spin.setSuffix(" px")
        self.patch_depth_spin.setToolTip(
            "Holder-body patch depth measured from the mapped rear edge. Keep it narrow "
            "enough to avoid neighbouring holders."
        )
        form.addRow("Holder patch depth", self.patch_depth_spin)
        self.reference_lock_checkbox = QCheckBox("Correct against immutable first-frame features")
        self.reference_lock_checkbox.setChecked(True)
        self.reference_lock_checkbox.toggled.connect(self._update_action_state)
        self.reference_lock_checkbox.setToolTip(
            "Periodically test a bounded direct reference-to-current alignment to limit "
            "cumulative frame-to-frame drift."
        )
        form.addRow(self.reference_lock_checkbox)
        self.reference_interval_spin = QSpinBox()
        self.reference_interval_spin.setRange(1, 60)
        self.reference_interval_spin.setValue(12)
        self.reference_interval_spin.setSuffix(" frames")
        self.reference_interval_spin.setToolTip(
            "How often to test the immutable first-frame reference. Rejected corrections "
            "remain recorded as QC evidence."
        )
        form.addRow("Reference check every", self.reference_interval_spin)
        self.dense_edge_refinement_checkbox = QCheckBox("Experimental dense rear-edge refinement")
        self.dense_edge_refinement_checkbox.setChecked(False)
        self.dense_edge_refinement_checkbox.setToolTip(
            "Fit dense local image-gradient pixels after patch consensus. Disabled by default: "
            "nearby high-contrast holder edges can worsen identity-localisation disagreement."
        )
        form.addRow(self.dense_edge_refinement_checkbox)
        self.use_temporal_smoothing_checkbox = QCheckBox("Use temporal smoothing for display/comparison")
        self.use_temporal_smoothing_checkbox.setChecked(False)
        self.use_temporal_smoothing_checkbox.toggled.connect(self._smoothing_selection_changed)
        self.use_temporal_smoothing_checkbox.setToolTip(
            "Both OpenCV KLT backends always preserve and export their raw observations. This switch selects "
            "the separately derived gap-preserving temporal representation for playback and "
            "comparison; it never fills an unobserved holder frame."
        )
        form.addRow(self.use_temporal_smoothing_checkbox)
        self.multipass_representation_combo = QComboBox()
        self.multipass_representation_combo.addItem("Fused observations (primary)", "fused")
        self.multipass_representation_combo.addItem("Forward pass", "forward")
        self.multipass_representation_combo.addItem("Reverse pass", "reverse")
        self.multipass_representation_combo.addItem(
            "Temporally smoothed (derived; gaps preserved)", "smoothed"
        )
        self.multipass_representation_combo.setToolTip(
            "Select one explicitly labelled Offline Multipass representation. All available "
            "representations remain exported; smoothing never fills a missing holder frame."
        )
        self.multipass_representation_combo.currentIndexChanged.connect(
            self._multipass_representation_changed
        )
        form.addRow("Multipass result", self.multipass_representation_combo)
        self.tapnext_representation_combo = QComboBox()
        self.tapnext_representation_combo.addItem("Corrected trajectory (primary)", "corrected")
        self.tapnext_representation_combo.addItem("Same-run original model baseline (read-only)", "baseline")
        self.tapnext_representation_combo.setToolTip(
            "Compare the corrected TAPNext++ trajectory with the original first-frame-only "
            "model run retained in this result. Baseline viewing never applies manual overlays. "
            "Exports retain both trajectories and raw correction-pass evidence."
        )
        self.tapnext_representation_combo.currentIndexChanged.connect(self._tapnext_representation_changed)
        form.addRow("TAPNext++ result", self.tapnext_representation_combo)
        layout.addLayout(form)
        keyframe_actions = QHBoxLayout()
        self.add_keyframe_button = QPushButton("Add/update reviewed keyframe")
        self.add_keyframe_button.clicked.connect(self._store_reviewed_keyframe)
        self.remove_keyframe_button = QPushButton("Remove keyframe")
        self.remove_keyframe_button.clicked.connect(self._remove_reviewed_keyframe)
        keyframe_actions.addWidget(self.add_keyframe_button, 1)
        keyframe_actions.addWidget(self.remove_keyframe_button)
        layout.addLayout(keyframe_actions)
        from .video_prediction_review import navigate

        review_actions = QHBoxLayout()
        self.previous_review_button = QPushButton("Previous needing review")
        self.next_review_button = QPushButton("Next needing review")
        self.previous_review_button.clicked.connect(lambda: navigate(self, -1))
        self.next_review_button.clicked.connect(lambda: navigate(self, 1))
        review_actions.addWidget(self.previous_review_button)
        review_actions.addWidget(self.next_review_button)
        layout.addLayout(review_actions)
        legend = muted_label("Green: automatic checks passed (not accuracy) · Yellow: review needed · "
                             "Hollow yellow: invisible prediction · Red ×: missing · Blue: reviewed reference")
        legend.setWordWrap(True)
        layout.addWidget(legend)
        self.keyframe_status = muted_label("Reviewed keyframes: initial reviewed frame only.")
        self.keyframe_status.setWordWrap(True)
        layout.addWidget(self.keyframe_status)
        self.backend_note = muted_label(
            "Enhanced KLT runs locally through OpenCV: oriented holder patches, robust "
            "similarity consensus, reviewed bidirectional bounds and separate smoothing."
        )
        self.backend_note.setWordWrap(True)
        layout.addWidget(self.backend_note)
        actions = QHBoxLayout()
        self.track_button = QPushButton("Track holder edges")
        self.track_button.setProperty("primary", True)
        self.track_button.clicked.connect(self.start_tracking)
        self.cancel_tracking_button = QPushButton("Cancel")
        self.cancel_tracking_button.setEnabled(False)
        self.cancel_tracking_button.clicked.connect(self.cancel_tracking)
        actions.addWidget(self.track_button, 1)
        actions.addWidget(self.cancel_tracking_button)
        layout.addLayout(actions)
        self.tracking_block_reason = QLabel()
        self.tracking_block_reason.setWordWrap(True)
        self.tracking_block_reason.setStyleSheet("color: #a33b24;")
        self.tracking_block_reason.hide()
        layout.addWidget(self.tracking_block_reason)
        self.tracking_progress = QProgressBar()
        self.tracking_progress.setRange(0, 100)
        self.tracking_progress.setValue(0)
        self.tracking_progress.setVisible(False)
        layout.addWidget(self.tracking_progress)
        self.tracking_status = muted_label("No tracked trajectory yet.")
        self.tracking_status.setWordWrap(True)
        layout.addWidget(self.tracking_status)
        from .video_processing_log import install as install_processing_log
        install_processing_log(self, layout)
        return group

    def _build_synchronization_group(self) -> QWidget:
        group = QWidget()
        form = QFormLayout(group)
        from .imu_comparison_workspace import _CheckableComboBox

        self.imu_estimator_selector = _CheckableComboBox(noun="estimator trajectories")
        self.imu_estimator_selector.setObjectName("videoEstimatorBranches")
        self.imu_estimator_selector.setToolTip(
            "Exact selected RUN branches; video tracking is reused unchanged."
        )
        self.imu_estimator_selector.selectionChanged.connect(self._estimator_visibility_changed)
        # Reparented into the shared quick-view header after construction.
        self.imu_estimator_selector.setParent(group)
        self.imu_estimator_selector.hide()
        self.imu_run_label = muted_label("No IMU RUN selected; video tracking is independent.")
        self.imu_run_label.setWordWrap(True)
        form.addRow(self.imu_run_label)
        self.sync_scale = QDoubleSpinBox()
        self.sync_scale.setDecimals(7)
        self.sync_scale.setRange(0.90, 1.10)
        self.sync_scale.setSingleStep(0.0001)
        self.sync_scale.setValue(1.0)
        self.sync_scale.valueChanged.connect(self._synchronization_changed)
        self.sync_scale.setParent(group)
        self.sync_scale.hide()  # Legacy restore only; shared alignment has unit scale.
        self.sync_offset_s = QDoubleSpinBox()
        self.sync_offset_s.setDecimals(4)
        self.sync_offset_s.setRange(-10000.0, 10000.0)
        self.sync_offset_s.setSuffix(" s")
        self.sync_offset_s.setSingleStep(0.01)
        self.sync_offset_s.valueChanged.connect(self._synchronization_changed)
        self.sync_offset_s.setParent(group)
        self.sync_offset_s.hide()  # Segment start in Processing is the only clock input.
        self.estimate_sync_button = QPushButton("Estimate alignment")
        self.estimate_sync_button.clicked.connect(self.estimate_synchronization)
        self.estimate_sync_button.setParent(group)
        self.estimate_sync_button.hide()
        self.sync_status = muted_label(
            "Candidate windows are coarse review aids; no shared hardware clock exists."
        )
        self.sync_status.setWordWrap(True)
        form.addRow(self.sync_status)
        return group

    def _current_synchronization_model(self) -> object:
        """Keep estimated-alignment provenance until the investigator changes it."""

        from cervical_imu_lab.video.synchronization import SynchronizationModel

        if getattr(self, "_imu_run", None) is not None:
            from cervical_imu_lab.video.trial_alignment import synchronization

            return synchronization(self._shared_trial_alignment())
        if getattr(self, "shared_alignment_provider", None) is not None:
            from cervical_imu_lab.video.trial_alignment import synchronization

            return synchronization(self._draft_trial_alignment())
        model = self._synchronization_model
        if (
            model is not None
            and np.isclose(float(model.scale), self.sync_scale.value(), rtol=0.0, atol=5.0e-8)
            and np.isclose(float(model.offset_s), self.sync_offset_s.value(), rtol=0.0, atol=5.0e-5)
        ):
            return model
        return SynchronizationModel(
            scale=self.sync_scale.value(),
            offset_s=self.sync_offset_s.value(),
            confidence=0.0,
            residual_s=float("nan"),
            method="investigator_manual_offset_unverified",
            diagnostics={
                "hardware_synchronized": False,
                "independent_timing_validation": False,
                "timing_residual_identifiable": False,
                "manual_offset_verified": False,
            },
        )

    def _shared_trial_alignment(self):
        from cervical_imu_lab.video.trial_alignment import validate_alignment

        trial = self.trial_combo.currentData()
        record = self._imu_run.context.get("trial_video_alignments", {}).get(trial)
        source = self._imu_run.source_hashes.get(trial) or self._imu_run.source_hashes.get(f"trial:{trial}")
        return validate_alignment(record, trial_id=trial, video_sha256=self._video_sha256,
                                  source_sha256=source)

    def _draft_trial_alignment(self):
        from cervical_imu_lab.video.trial_alignment import timeline_identity, validate_alignment

        provider = getattr(self, "shared_alignment_provider", None)
        if provider is None or self._video_path is None:
            raise ValueError("Set this trial's Segment start in Processing")
        trial = self.trial_combo.currentData()
        if not isinstance(trial, str) or not trial.strip():
            raise ValueError("Select a matching trial to use its Processing alignment")
        record = provider(trial, {
            "path": str(self._video_path), "sha256": self._video_sha256,
            "timeline": timeline_identity(self._timestamps),
        })
        return validate_alignment(record, trial_id=trial,
                                  video_sha256=self._video_sha256)

    def _comparison_tracking_result(self):
        tracking = self._analysis_tracking_result()
        if tracking is None or getattr(self, "_imu_run", None) is None:
            return tracking
        if self._imu_result is None:
            return None
        from cervical_imu_lab.video.trial_alignment import trial_tracking_view

        try:
            record = self._shared_trial_alignment()
            key = (id(tracking), record["alignment_sha256"], id(self._imu_result.time_s))
            cached = getattr(self, "_trial_tracking_view_cache", None)
            if cached is None or cached[0] != key:
                cached = (key, trial_tracking_view(tracking, record, self._imu_result.time_s))
                self._trial_tracking_view_cache = cached
            return cached[1]
        except ValueError:
            return None

    def _session_synchronization_model(self):
        """Missing comparison evidence must not prevent saving independent video work."""
        try:
            return self._current_synchronization_model()
        except ValueError as exc:
            from cervical_imu_lab.video.synchronization import SynchronizationModel

            return SynchronizationModel(method="shared_alignment_unavailable",
                                        diagnostics={"available": False, "reason": str(exc)})

    @Slot()
    def _synchronization_changed(self, *_args: object) -> None:
        if self._updating_synchronization or not hasattr(self, "sync_offset_s"):
            return
        previous = self._synchronization_model
        self._synchronization_model = None
        self._synchronization_model = self._session_synchronization_model()
        if previous is not None and getattr(previous, "method", "").startswith("signal"):
            self.sync_status.setText(
                "Clock alignment manually edited; previous signal-fit confidence is invalid. "
                "Timing uncertainty remains independently unidentified."
            )
        self._refresh_comparison()

    def _build_session_group(self) -> QWidget:
        group = QGroupBox("Session")
        group.setToolTip(
            "Reusable Video setup only; full experiment sessions are saved from the main toolbar.")
        layout = QVBoxLayout(group)
        self.apply_geometry_button = QPushButton("Use video-derived IMU geometry")
        self.apply_geometry_button.setProperty("primary", True)
        self.apply_geometry_button.clicked.connect(self.apply_video_geometry)
        self.apply_geometry_button.setParent(group)
        self.apply_geometry_button.hide()  # Compatibility only; Processing owns geometry selection.
        self.restore_workbook_button = QPushButton("Restore workbook geometry")
        self.restore_workbook_button.clicked.connect(self.restore_workbook_geometry)
        self.restore_workbook_button.setParent(group)
        self.restore_workbook_button.hide()
        row = QHBoxLayout()
        self.save_session_button = QPushButton("Save session…")
        self.save_session_button.setToolTip("Save all configured E-series Video and 3D setups in one file; no results.")
        self.save_session_button.clicked.connect(self._choose_save_session)
        self.load_session_button = QPushButton("Load session…")
        self.load_session_button.setToolTip("Restore all saved E-series Video and 3D setups; older single-video setups are also supported.")
        self.load_session_button.clicked.connect(self._choose_load_session)
        row.addWidget(self.save_session_button)
        row.addWidget(self.load_session_button)
        layout.addLayout(row)
        self.export_video_button = QPushButton("Export tracking / disagreement…")
        self.export_video_button.clicked.connect(self._choose_export)
        self.export_video_button.setParent(group)
        self.export_video_button.hide()  # Numerical data use the shared File-menu export.
        self.geometry_source_label = muted_label("Estimator geometry: existing workbook")
        self.geometry_source_label.setWordWrap(True)
        self.geometry_source_label.setParent(group)
        self.geometry_source_label.hide()
        return group

    def _build_video_card(self) -> QWidget:
        self.video_section = CollapsibleCard(
            "Video",
            margins=8,
            spacing=7,
        )
        layout = self.video_section.content_layout
        # Keep model actions on a separate row: the single-line header made
        # this pane's minimum width exceed smaller/high-DPI windows.
        self.video_model_toolbar = QWidget()
        model_toolbar_layout = QHBoxLayout(self.video_model_toolbar)
        model_toolbar_layout.setContentsMargins(0, 0, 0, 0)
        model_toolbar_layout.setSpacing(6)
        layout.addWidget(self.video_model_toolbar)
        self.fit_button = QPushButton("Fit")
        self.video_section.add_header_widget(self.fit_button)
        for key, title in (
            ("edges", "Edges"),
            ("centers", "Centres"),
            ("chain", "Chain"),
            ("holder_contours", "Holder contours"),
            ("labels", "Labels"),
        ):
            checkbox = QCheckBox(title)
            checkbox.setChecked(True)
            checkbox.toggled.connect(lambda checked, name=key: self._toggle_overlay(name, checked))
            setattr(self, f"show_{key}", checkbox)
            self.video_section.add_header_widget(checkbox)
        self.show_holder_contours.setToolTip(
            "Show holder outlines from the 3D CAD alignment for the same tracking revision. "
            "Requires a mapped holder model in 3D. Display only; does not change tracking."
        )
        self.ab_review_checkbox = QCheckBox("Dual A/B review")
        self.ab_review_checkbox.setEnabled(False)
        self.ab_review_checkbox.setToolTip(
            "Show the two retained paired results side by side under one source-PTS timeline."
        )
        self.ab_review_checkbox.toggled.connect(self._ab_review_toggled)
        self.video_section.add_header_widget(self.ab_review_checkbox)
        self.model3d_review_checkbox = QCheckBox("Video + 3-D model")
        self.model3d_review_checkbox.setEnabled(False)
        self.model3d_review_checkbox.setToolTip(
            "Show the immutable source video beside the read-only STEP-model diagnostic. "
            "This does not require a preprocessing A/B run and never corrects video or IMU."
        )
        self.model3d_review_checkbox.toggled.connect(self._model3d_review_toggled)
        self.video_section.add_header_widget(self.model3d_review_checkbox)
        self.prepare_model3d_button = QPushButton("Prepare STEP viewer")
        self.prepare_model3d_button.setToolTip(
            "Open the read-only STEP registration/viewer before a pose sidecar exists. "
            "No model computation or correction is performed by this button."
        )
        self.prepare_model3d_button.clicked.connect(self.prepare_model3d_viewer)
        model_toolbar_layout.addWidget(self.prepare_model3d_button)
        self.build_model3d_sidecar_button = QPushButton("Build model sidecar")
        self.build_model3d_sidecar_button.setEnabled(False)
        self.build_model3d_sidecar_button.setToolTip(
            "Request offline pose and overlap sidecars from the completed tracking result. "
            "The request cannot modify or replace that result."
        )
        self.build_model3d_sidecar_button.clicked.connect(self.request_model3d_sidecar_build)
        model_toolbar_layout.addWidget(self.build_model3d_sidecar_button)
        self.load_model3d_sidecar_button = QPushButton("Load model sidecar…")
        self.load_model3d_sidecar_button.setToolTip(
            "Load a hash-verified saved STEP pose/overlap diagnostic for the active source video."
        )
        self.load_model3d_sidecar_button.clicked.connect(self._choose_load_model3d_sidecar)
        model_toolbar_layout.addWidget(self.load_model3d_sidecar_button)
        self.ab_result_combo = QComboBox()
        self.ab_result_combo.setMinimumWidth(120)
        self.ab_result_combo.setMinimumContentsLength(14)
        self.ab_result_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.ab_result_combo.setEnabled(False)
        self.ab_result_combo.addItem("No paired result", None)
        self.ab_result_combo.currentIndexChanged.connect(self._ab_result_changed)
        model_toolbar_layout.addWidget(self.ab_result_combo, 1)

        self.video_view_stack = QStackedWidget()
        single_page = QWidget()
        single_layout = QVBoxLayout(single_page)
        single_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas = VideoAnnotationCanvas()
        from .video_reference_edge import clicked

        self.canvas.imagePointClicked.connect(lambda point: clicked(self, point))
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.canvas.edgeChanged.connect(self._edge_edited)
        self.canvas.annotationChanged.connect(self._annotations_changed)
        self.canvas.mappingCompleted.connect(self._mapping_completed)
        self.canvas.roiChanged.connect(self._roi_changed)
        self.canvas.roiDrawingFinished.connect(self._roi_drawing_finished)
        single_layout.addWidget(self.canvas, 1)
        self.video_view_stack.addWidget(single_page)

        self.paired_review = PairedVideoReviewWidget()
        discovered_cad = self.paired_review.model_viewer.discover_cad_source(self.repo_root)
        self.prepare_model3d_button.setEnabled(discovered_cad is not None)
        self.paired_review.cadSourceSelected.connect(self.cadSourceSelected)
        self.paired_review.cadRegistrationChanged.connect(self.cadRegistrationChanged)
        self.paired_review.cadRegistrationChanged.connect(self._model3d_registration_changed)
        self.paired_review.cadPickRequested.connect(self.cadPickRequested)
        self.paired_review.cadPickRequested.connect(self._handle_cad_pick_requested)
        self.paired_review.cadRegistrationSaveRequested.connect(self.cadRegistrationSaveRequested)
        self.paired_review.cadRegistrationReviewRequested.connect(self.cadRegistrationReviewRequested)
        self.paired_review.sharedSeekRequested.connect(self.show_frame)
        self.paired_review.sharedStepRequested.connect(self.step_frame)
        self.paired_review.sharedPlaybackRequested.connect(
            lambda playing: self.start_playback() if playing else self.pause_playback()
        )
        self.paired_review.bViewModeChanged.connect(self._model3d_view_mode_changed)
        self.paired_review.model_viewer.poseAssumptionsChanged.connect(self._model3d_pose_assumptions_changed)
        self.video_view_stack.addWidget(self.paired_review)
        self.video_view_stack.setCurrentWidget(single_page)
        self.single_video_page = single_page
        self.fit_button.clicked.connect(self._fit_active_video)
        layout.addWidget(self.video_view_stack, 1)

        model_progress = QHBoxLayout()
        self.model3d_progress = QProgressBar()
        self.model3d_progress.setRange(0, 100)
        self.model3d_progress.setTextVisible(True)
        self.model3d_progress.setVisible(False)
        model_progress.addWidget(self.model3d_progress, 1)
        self.cancel_model3d_button = QPushButton("Cancel model processing")
        self.cancel_model3d_button.setVisible(False)
        self.cancel_model3d_button.clicked.connect(self.cancel_model3d_processing)
        model_progress.addWidget(self.cancel_model3d_button)
        layout.addLayout(model_progress)

        playback = QHBoxLayout()
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self.toggle_playback)
        playback.addWidget(self.play_button)
        previous = QPushButton("−1 frame")
        previous.clicked.connect(lambda: self.step_frame(-1))
        playback.addWidget(previous)
        following = QPushButton("+1 frame")
        following.clicked.connect(lambda: self.step_frame(1))
        playback.addWidget(following)
        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        self.frame_slider.valueChanged.connect(self.show_frame)
        playback.addWidget(self.frame_slider, 1)
        self.frame_time_label = QLabel("Frame — · — s")
        playback.addWidget(self.frame_time_label)
        self.speed_combo = QComboBox()
        for speed in (0.25, 0.5, 1.0, 2.0, 4.0):
            self.speed_combo.addItem(f"{speed:g}×", speed)
        self.speed_combo.setCurrentIndex(2)
        playback.addWidget(self.speed_combo)
        self.loop_checkbox = QCheckBox("Loop")
        self.loop_checkbox.setChecked(True)
        playback.addWidget(self.loop_checkbox)
        layout.addLayout(playback)
        crop_row = QHBoxLayout()
        crop_row.addWidget(QLabel("Keep frames"))
        self.crop_start_input = QLineEdit("0")
        self.crop_start_input.setAccessibleName("Video crop start frame")
        self.crop_start_input.setFixedWidth(60)
        self.crop_start_input.setToolTip("First source frame (0-based, inclusive)")
        self.crop_end_input = QLineEdit("0")
        self.crop_end_input.setAccessibleName("Video crop end frame")
        self.crop_end_input.setFixedWidth(60)
        self.crop_end_input.setToolTip("Last source frame (0-based, inclusive)")
        crop_row.addWidget(self.crop_start_input)
        crop_row.addWidget(QLabel("to"))
        crop_row.addWidget(self.crop_end_input)
        self.confirm_crop_button = QPushButton("Confirm crop")
        self.confirm_crop_button.clicked.connect(self._confirm_video_crop)
        self.reset_crop_button = QPushButton("Reset crop")
        self.reset_crop_button.clicked.connect(self._reset_video_crop)
        crop_row.addWidget(self.confirm_crop_button)
        crop_row.addWidget(self.reset_crop_button)
        crop_row.addSpacing(8)
        self.jump_frame_input = QLineEdit()
        self.jump_frame_input.setAccessibleName("Jump to source frame")
        self.jump_frame_input.setFixedWidth(60)
        self.jump_frame_input.setToolTip("Source frame to jump to")
        self.jump_frame_button = QPushButton("Jump")
        self.jump_frame_button.clicked.connect(self._jump_to_source_frame)
        self.jump_frame_input.returnPressed.connect(self._jump_to_source_frame)
        crop_row.addWidget(self.jump_frame_input)
        crop_row.addWidget(self.jump_frame_button)
        crop_row.addStretch(1)
        layout.addLayout(crop_row)
        return self.video_section

    def _sync_video_crop_fields(self) -> None:
        if not hasattr(self, "crop_start_input") or not self._timestamps.size:
            return
        bounds = self._analysis_bounds()
        if bounds != getattr(self, "_last_crop_bounds", None):
            self._last_crop_bounds = bounds
            self.crop_start_input.setText(str(bounds[0]))
            self.crop_end_input.setText(str(bounds[1]))
            self.frame_slider.blockSignals(True)
            self.frame_slider.setRange(*bounds)
            self.frame_slider.setValue(self._frame_index)
            self.frame_slider.blockSignals(False)

    def _crop_edit_allowed(self) -> bool:
        return (self._reader is not None and bool(self._timestamps.size)
                and self._active_worker is None and self._active_model3d_worker is None
                and not self._validation_annotation_mode)

    @Slot()
    def _confirm_video_crop(self) -> None:
        if not self._crop_edit_allowed():
            self.statusMessage.emit(
                "Load a video and finish active tracking/review before changing its crop."
            )
            return
        try:
            start, end = int(self.crop_start_input.text()), int(self.crop_end_input.text())
        except ValueError:
            self.statusMessage.emit("Enter whole-number start and end source frames.")
            return
        if not 0 <= start < end < len(self._timestamps):
            self.statusMessage.emit(
                f"Use 0 ≤ start < end ≤ {len(self._timestamps) - 1}; both ends are included."
            )
            return
        self.pause_playback()
        # Use the existing analysis/tracking interval so session persistence and
        # reference-frame acceptance remain governed by the existing workflow.
        self.start_frame_spin.setValue(start)
        self.stop_frame_spin.setValue(end)
        self._sync_video_crop_fields()
        self.show_frame(start)
        self.statusMessage.emit(
            f"Keeping source frames {start}–{end} ({end - start + 1} frames). Original file unchanged. "
            "Tracking requires a reviewed reference at the start frame."
        )

    @Slot()
    def _reset_video_crop(self) -> None:
        if not self._crop_edit_allowed():
            return
        self.crop_start_input.setText("0")
        self.crop_end_input.setText(str(len(self._timestamps) - 1))
        self._confirm_video_crop()

    @Slot()
    def _jump_to_source_frame(self) -> None:
        if self._reader is None or not self._timestamps.size or self._validation_annotation_mode:
            return
        try:
            frame = int(self.jump_frame_input.text())
        except ValueError:
            self.statusMessage.emit("Enter a whole-number source frame to jump to.")
            return
        first, last = self._analysis_bounds()
        if not first <= frame <= last:
            self.statusMessage.emit(
                f"Jump frame must be within {first}–{last}. Reset crop to access other frames."
            )
            return
        self.pause_playback()
        self.show_frame(frame)
        self.statusMessage.emit(
            f"Showing source frame {self._frame_index}; crop and annotations unchanged."
        )

    def _build_analysis_card(self) -> QWidget:
        self.analysis_section = CollapsibleCard(
            "Tracking Analysis",
            margins=6,
            spacing=5,
        )
        layout = self.analysis_section.content_layout
        self.analysis_tabs = QTabWidget()

        chain_page = QWidget()
        chain_layout = QVBoxLayout(chain_page)
        chain_layout.setContentsMargins(0, 3, 0, 0)
        self.chain_plot = ScientificPlotWidget(
            title="S8/C7-relative holder sensing-centre chain",
            x_label="Posterior (−X) / anterior (+X) position (mm)",
            y_label="Cranial (+Y) position (mm)",
            minimum_height=175,
        )
        chain_layout.addWidget(self.chain_plot)
        self.analysis_tabs.addTab(chain_page, "Holder chain / IMU overlay")

        angle_page = QWidget()
        angle_layout = QVBoxLayout(angle_page)
        angle_layout.setContentsMargins(0, 3, 0, 0)
        self.angle_plot = ScientificPlotWidget(
            title="External-angle comparison · synchronized review only",
            x_label="IMU time (s)",
            y_label="External-angle change (degrees)",
            minimum_height=175,
        )
        angle_layout.addWidget(self.angle_plot)
        self.angle_metrics_label = muted_label("No matched visible video / IMU trajectory.")
        angle_layout.addWidget(self.angle_metrics_label)
        self.analysis_tabs.addTab(angle_page, "External angle / disagreement")

        displacement_page = QWidget()
        displacement_layout = QVBoxLayout(displacement_page)
        displacement_layout.setContentsMargins(0, 3, 0, 0)
        self.displacement_plot = ScientificPlotWidget(
            title="Per-sensor video / IMU displacement agreement",
            x_label="IMU time (s)",
            y_label="Sensing-centre displacement magnitude (mm)",
            minimum_height=175,
        )
        displacement_layout.addWidget(self.displacement_plot)
        self.displacement_metrics_label = muted_label(
            "S8 is structurally anchored and is not independent agreement evidence."
        )
        displacement_layout.addWidget(self.displacement_metrics_label)
        self.analysis_tabs.addTab(displacement_page, "Per-sensor displacement")

        orientation_page = QWidget()
        orientation_layout = QVBoxLayout(orientation_page)
        orientation_layout.setContentsMargins(0, 3, 0, 0)
        self.orientation_plot = ScientificPlotWidget(
            title="Holder rear-edge rotation / IMU smoothed-tangent proxy disagreement",
            x_label="IMU time (s)",
            y_label="Signed distinct-proxy orientation disagreement (degrees)",
            minimum_height=175,
        )
        orientation_layout.addWidget(self.orientation_plot)
        self.orientation_metrics_label = muted_label(
            "Video rear-edge rotation and IMU smoothed tangent are distinct physical estimands; "
            "their disagreement is not accuracy."
        )
        self.orientation_metrics_label.setWordWrap(True)
        orientation_layout.addWidget(self.orientation_metrics_label)
        self.analysis_tabs.addTab(orientation_page, "Holder orientation proxies")

        quality_page = QWidget()
        quality_layout = QVBoxLayout(quality_page)
        quality_layout.setContentsMargins(0, 3, 0, 0)
        self.quality_plot = ScientificPlotWidget(
            title="Per-holder tracking confidence / missingness",
            x_label="Video presentation timestamp (s)",
            y_label="Tracking confidence (0–1)",
            minimum_height=175,
        )
        quality_layout.addWidget(self.quality_plot)
        self.quality_summary_label = muted_label(
            "Invalid, occluded or identity-ambiguous holders remain missing; no invented tracks."
        )
        self.quality_summary_label.setWordWrap(True)
        quality_layout.addWidget(self.quality_summary_label)
        self.analysis_tabs.addTab(quality_page, "Tracking confidence / visibility")

        neutral_page = QWidget()
        neutral_layout = QVBoxLayout(neutral_page)
        neutral_layout.setContentsMargins(0, 3, 0, 0)
        self.neutral_output_tabs = QTabWidget()
        self.neutral_angle_plot = ScientificPlotWidget(
            title="External angle relative to reviewed neutral interval",
            x_label="Video presentation timestamp (s)",
            y_label="Neutral-referenced angle (degrees)",
            minimum_height=155,
        )
        self.neutral_output_tabs.addTab(self.neutral_angle_plot, "External angle")
        self.neutral_position_plot = ScientificPlotWidget(
            title="Per-holder position relative to reviewed neutral interval",
            x_label="Video presentation timestamp (s)",
            y_label="Neutral-referenced displacement (mm)",
            minimum_height=155,
        )
        self.neutral_output_tabs.addTab(self.neutral_position_plot, "Positions")
        self.neutral_orientation_plot = ScientificPlotWidget(
            title="Rear-edge orientation relative to reviewed neutral interval",
            x_label="Video presentation timestamp (s)",
            y_label="Neutral-referenced orientation (degrees)",
            minimum_height=155,
        )
        self.neutral_output_tabs.addTab(self.neutral_orientation_plot, "Holder orientations")
        neutral_layout.addWidget(self.neutral_output_tabs)
        self.neutral_candidate_table = QTableWidget(0, 5)
        self.neutral_candidate_table.setHorizontalHeaderLabels(
            ("Candidate", "Kind", "Frame / PTS", "Score", "Review")
        )
        self.neutral_candidate_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.neutral_candidate_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.neutral_candidate_table.setMaximumHeight(115)
        neutral_layout.addWidget(self.neutral_candidate_table)
        neutral_actions = QHBoxLayout()
        self.confirm_neutral_button = QPushButton("Confirm selected neutral")
        self.reject_neutral_button = QPushButton("Reject selected candidate")
        self.confirm_neutral_button.clicked.connect(lambda: self._review_neutral_candidate(True))
        self.reject_neutral_button.clicked.connect(lambda: self._review_neutral_candidate(False))
        neutral_actions.addWidget(self.confirm_neutral_button)
        neutral_actions.addWidget(self.reject_neutral_button)
        neutral_actions.addStretch(1)
        neutral_layout.addLayout(neutral_actions)
        self.neutral_summary_label = muted_label(
            "Define and review a stationary neutral interval, then track the selected offline range."
        )
        self.neutral_summary_label.setWordWrap(True)
        neutral_layout.addWidget(self.neutral_summary_label)
        self.analysis_tabs.addTab(neutral_page, "Neutral reference / cycles")

        ab_page = QWidget()
        ab_layout = QVBoxLayout(ab_page)
        ab_layout.setContentsMargins(0, 3, 0, 0)
        self.ab_overlay_tabs = QTabWidget()

        ab_summary_page = QWidget()
        ab_summary_layout = QVBoxLayout(ab_summary_page)
        ab_summary_layout.setContentsMargins(0, 0, 0, 0)
        self.ab_plot = ScientificPlotWidget(
            title="Paired preprocessing A/B centre disagreement",
            x_label="Video presentation timestamp (s)",
            y_label="Median common-valid holder disagreement (source px)",
            minimum_height=175,
        )
        ab_summary_layout.addWidget(self.ab_plot)
        self.ab_missingness_plot = ScientificPlotWidget(
            title="Per-frame paired validity composition",
            x_label="Video presentation timestamp (s)",
            y_label="Holder count",
            minimum_height=125,
        )
        ab_summary_layout.addWidget(self.ab_missingness_plot)
        self.ab_plot_label = muted_label(
            "Run two declared configurations on identical frames and reviewed initial geometry."
        )
        self.ab_plot_label.setWordWrap(True)
        ab_summary_layout.addWidget(self.ab_plot_label)
        self.ab_overlay_tabs.addTab(ab_summary_page, "Disagreement / missingness")

        self.ab_chain_plot = ScientificPlotWidget(
            title="Paired S8/C7-relative holder chains at the synchronized frame",
            x_label="Posterior (−X) / anterior (+X) position (mm)",
            y_label="Cranial (+Y) position (mm)",
            minimum_height=175,
        )
        self.ab_overlay_tabs.addTab(self.ab_chain_plot, "Holder chains")
        self.ab_angle_overlay_plot = ScientificPlotWidget(
            title="Paired video-derived external-angle traces",
            x_label="Video presentation timestamp (s)",
            y_label="External angle (degrees)",
            minimum_height=175,
        )
        self.ab_overlay_tabs.addTab(self.ab_angle_overlay_plot, "External angle")
        self.ab_displacement_overlay_plot = ScientificPlotWidget(
            title="Paired per-holder displacement from reviewed neutral",
            x_label="Video presentation timestamp (s)",
            y_label="Displacement magnitude (mm)",
            minimum_height=175,
        )
        self.ab_overlay_tabs.addTab(self.ab_displacement_overlay_plot, "Per-sensor displacement")
        self.ab_orientation_overlay_plot = ScientificPlotWidget(
            title="Paired holder rear-edge orientation relative to neutral",
            x_label="Video presentation timestamp (s)",
            y_label="Orientation change (degrees)",
            minimum_height=175,
        )
        self.ab_overlay_tabs.addTab(self.ab_orientation_overlay_plot, "Holder orientations")
        self.ab_confidence_overlay_plot = ScientificPlotWidget(
            title="Paired backend confidence with missing observations retained",
            x_label="Video presentation timestamp (s)",
            y_label="Backend confidence (0–1)",
            minimum_height=175,
        )
        self.ab_overlay_tabs.addTab(self.ab_confidence_overlay_plot, "Confidence / visibility")
        ab_layout.addWidget(self.ab_overlay_tabs)
        self.analysis_tabs.addTab(ab_page, "Preprocessing A/B")

        self.validation_page = QWidget()
        self.validation_layout = QVBoxLayout(self.validation_page)
        self.validation_layout.setContentsMargins(0, 3, 0, 0)
        self.validation_placeholder = muted_label(
            "Registering immutable E1/E2/E3 MOV evidence and Stage E readiness…"
        )
        self.validation_layout.addWidget(self.validation_placeholder)
        self.analysis_tabs.addTab(self.validation_page, "Stage E validation")
        layout.addWidget(self.analysis_tabs)
        return self.analysis_section

    def _dimension_spin(self, minimum: float, maximum: float, suffix: str) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(3)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(0.1)
        spin.setSuffix(suffix)
        spin.setValue(0.0)
        spin.valueChanged.connect(self._profile_changed)
        return spin

    def _read_candidate_windows(self) -> dict[str, tuple[float, float]]:
        candidates = (
            self.repo_root / "local app" / "config" / "trials.json",
            self.repo_root / "config" / "trials.json",
            Path(__file__).resolve().parents[3] / "config" / "trials.json",
        )
        for path in candidates:
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                output = {}
                for trial in payload.get("trials", ()):
                    window = trial.get("video_association", {}).get("candidate_active_transition_pts_s", {})
                    if "start_s" in window and "end_s" in window:
                        output[trial["trial_id"]] = (
                            float(window["start_s"]),
                            float(window["end_s"]),
                        )
                return output
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return {}

    def _discover_sources(self, *, open_default: bool = True) -> None:
        try:
            from cervical_imu_lab.video.io import discover_corpus_sources

            self._corpus_sources = discover_corpus_sources(self.repo_root, hash_sources=open_default)
            discovered = {series: source.path for series, source in self._corpus_sources.items()}
        except ImportError:
            folder = self.repo_root / "measurments" / "video"
            discovered = {
                series: folder / "Public" / f"{series}.MOV"
                for series in ("E1", "E2", "E3")
                if (folder / "Public" / f"{series}.MOV").is_file()
            }

        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        if not discovered:
            self.source_combo.addItem("No video", None)
        for name, path in sorted(discovered.items()):
            self.source_combo.addItem(name, str(path))
        self.source_combo.blockSignals(False)
        self._populate_trials()
        self._refresh_validation_panel()
        if discovered and open_default:
            self._source_changed(self.source_combo.currentIndex())

    def finish_pending_source_discovery(self, *, restored: bool) -> None:
        """Release startup-only default opening; saved restore selects its exact movie."""
        pending = getattr(self, "_default_source_pending", False)
        self._default_source_pending = False
        if pending and not restored and self._video_path is None:
            self._discover_sources()

    def _verify_registered_review_sources(self, series_ids) -> None:
        """Resolve only required unverified source identities, outside Qt work."""
        from dataclasses import replace

        from cervical_imu_lab.persistence.hashing import hash_file
        from cervical_imu_lab.video.io import VideoSourceIdentity

        from .session_load_io import load_data

        pending = {key: value for key, value in self._corpus_sources.items()
                   if key in series_ids and value.identity is None}
        if not pending:
            return

        def identities():
            result = {}
            for key, source in pending.items():
                digest = hash_file(source.path)
                stat = source.path.stat()
                result[key] = replace(source, identity=VideoSourceIdentity(
                    str(source.path), stat.st_size, stat.st_mtime_ns, digest))
            return result

        self._corpus_sources.update(load_data("Verify reviewed video source identities", identities))

    def _stage_e_state(self) -> object | None:
        try:
            from cervical_imu_lab.ui.validation_panel import (
                MovSourceReadiness,
                StageEPanelState,
            )
        except ImportError:
            return None
        sources = []
        for series in ("E1", "E2", "E3"):
            source = self._corpus_sources.get(series)
            if source is None or source.identity is None or source.path.suffix.lower() != ".mov":
                return None
            trials = tuple(
                trial.trial_id for trial in self._trials if str(trial.series).upper() == series
            ) or (f"{series}_screening_pending",)
            sources.append(
                MovSourceReadiness(
                    series_id=series,
                    source_video_name=source.path.name,
                    source_video_sha256=source.identity.sha256,
                    trial_ids=trials,
                    source_registered=True,
                    presentation_timestamps_indexed=series in self._indexed_source_ids,
                    candidate_screening_complete=False,
                )
            )
        return StageEPanelState(
            sources=tuple(sources),
            schedule=self._validation_annotation_schedule(),
            manual_reviews=tuple(self._validation_reviews),
            notes=(
                f"Collected {len(self._validation_reviews)} blinded holder reviews. "
                "Complete prespecified MOV-native screening, two-reviewer evidence and "
                "numerical go/no-go criteria before method tuning."
            ),
        )

    def _validation_annotation_schedule(self) -> object | None:
        """Return a schedule only after all prespecified strata are complete.

        Partial investigator work remains an explicit incomplete template.  It
        is never padded with easier frames and repeated reviews do not create
        duplicate schedule candidates.
        """

        if not self._validation_reviews:
            return None
        try:
            from cervical_imu_lab.video.validation_evidence import (
                MovFrameCandidate,
                ValidationStratum,
                build_mov_annotation_schedule,
            )

            metadata_by_frame = {
                tuple(row.get("frame_key", ())): row
                for row in self._validation_review_metadata
                if len(tuple(row.get("frame_key", ()))) == 4
            }
            unique: dict[tuple[str, str, str, int], object] = {}
            for review in self._validation_reviews:
                canonical = review.frame_key.canonical()
                if canonical in unique:
                    continue
                row = metadata_by_frame.get(canonical, {})
                source = self._corpus_sources.get(review.frame_key.series_id)
                source_name = str(
                    row.get(
                        "source_video_name",
                        source.path.name if source is not None else "",
                    )
                )
                unique[canonical] = MovFrameCandidate(
                    frame_key=review.frame_key,
                    source_video_name=source_name,
                    pts=int(review.pts),
                    presentation_time_s=float(review.presentation_time_s),
                    stratum=ValidationStratum(str(row.get("stratum", ValidationStratum.CLEAN_VISIBLE.value))),
                )
            return build_mov_annotation_schedule(tuple(unique.values()))
        except (ImportError, AttributeError, KeyError, TypeError, ValueError):
            return None

    def _refresh_validation_panel(self) -> None:
        if not hasattr(self, "validation_layout"):
            return
        state = self._stage_e_state()
        if state is None:
            pending = [key for key, source in self._corpus_sources.items()
                       if key in {"E1", "E2", "E3"} and source.identity is None]
            self.validation_placeholder.setText(
                ("Stage E source verification pending: " + ", ".join(sorted(pending))
                 + ". Open each source before evaluating readiness.") if pending else
                "Stage E requires registered original E1, E2 and E3 MOV sources."
            )
            return
        from cervical_imu_lab.ui.validation_panel import StageEValidationPanel

        if self._validation_panel is None:
            self.validation_placeholder.hide()
            panel = StageEValidationPanel(state)
            # Read-only/no-selection readiness is reconstructed from verified
            # source evidence, not persisted as a duplicate widget cursor.
            panel.sources_table.setProperty("sessionTransient", True)
            panel.scheduleTemplateRequested.connect(
                lambda payload: self._export_validation_payload(payload, "stage_e_schedule_template")
            )
            panel.validationManifestRequested.connect(
                lambda payload: self._export_validation_payload(payload, "stage_e_validation_manifest")
            )
            self.validation_layout.addWidget(panel)
            self._validation_panel = panel
        else:
            self._validation_panel.set_state(state)

    def _export_validation_payload(self, payload: object, stem: str) -> None:
        filename, _filter = QFileDialog.getSaveFileName(
            self,
            "Export Stage E evidence artifact",
            str(self.repo_root / "local app" / "artifacts" / f"{stem}.json"),
            "JSON (*.json)",
        )
        if not filename:
            return
        try:
            from cervical_imu_lab.ui.validation_panel import export_json_payload

            destination = export_json_payload(filename, dict(payload))
            self.statusMessage.emit(f"Exported Stage E artifact: {destination}")
        except (ImportError, OSError, TypeError, ValueError) as exc:
            QMessageBox.critical(self, "Cannot export Stage E artifact", str(exc))

    def _populate_trials(self) -> None:
        selected = self.trial_combo.currentData()
        series = self.source_combo.currentText()
        matching = [trial for trial in self._trials if trial.series == series]
        self.trial_combo.blockSignals(True)
        self.trial_combo.clear()
        if not matching:
            self.trial_combo.addItem("No matching trial", None)
        for trial in matching:
            self.trial_combo.addItem(f"{trial.trial_id} · {trial.direction}", trial.trial_id)
        previous = self.trial_combo.findData(selected)
        if previous >= 0:
            self.trial_combo.setCurrentIndex(previous)
        self.trial_combo.blockSignals(False)
        if hasattr(self, "tracking_trial_selector"):
            from .video_tracking_scope import populate_scope

            populate_scope(self, matching)
        self._trial_changed(self.trial_combo.currentIndex())

    def _tracking_scope_changed(self):
        from .video_tracking_scope import refresh_scope

        refresh_scope(self, reset=True)
        self._update_action_state()
        self.annotationSessionChanged.emit()

    def _refresh_backend_choices(self) -> None:
        options: list[tuple[str, str, bool, str]] = []
        try:
            from cervical_imu_lab.video.backends.registry import list_backends

            for info in list_backends():
                backend_id = str(getattr(info, "id", getattr(info, "backend_id", "")))
                if backend_id:
                    options.append(
                        (
                            backend_id,
                            str(getattr(info, "display_name", backend_id)),
                            bool(getattr(info, "available", False)),
                            str(getattr(info, "reason", "")),
                        )
                    )
        except (ImportError, AttributeError, TypeError):
            options = list(_BACKEND_FALLBACK)
        if not options:
            options = list(_BACKEND_FALLBACK)

        self.backend_combo.blockSignals(True)
        self.backend_combo.clear()
        for backend_id, name, available, reason in options:
            if not available and backend_id in {"cotracker3", "spatialtrackerv2"}:
                text = f"{name} · Requires local installation"
                reason = (
                    "Not bundled in the public release. Install separately under the upstream "
                    "code/model licences; local installation does not remove their restrictions. "
                    + reason
                )
            else:
                text = name if available else f"{name} · unavailable"
            self.backend_combo.addItem(text, {"id": backend_id, "available": available, "reason": reason})
        self.backend_combo.blockSignals(False)
        self._backend_changed(self.backend_combo.currentIndex())

    @Slot(int)
    def _source_changed(self, _index: int) -> None:
        from .video_session_sources import sync_session_sources

        sync_session_sources(self)
        source = self.source_combo.currentData()
        if source:
            if not self.open_video(Path(source)) and self._video_path is not None:
                from PySide6.QtCore import QSignalBlocker

                with QSignalBlocker(self.source_combo):
                    self.source_combo.setCurrentIndex(self.source_combo.findData(str(self._video_path)))

    @Slot(int)
    def _trial_changed(self, _index: int) -> None:
        trial = self.trial_combo.currentData()
        previous_trial = getattr(self, "_comparison_trial_id", None)
        if previous_trial is not None and previous_trial != trial:
            self._synchronization_model = None
        self._comparison_trial_id = trial
        if trial:
            self.trialSelectionRequested.emit(str(trial))
        if trial in self._candidate_windows:
            start, stop = self._candidate_windows[trial]
            self.sync_status.setText(
                f"{trial}: candidate event {start:.2f}–{stop:.2f} s; "
                "coarse association only; review alignment."
            )
        self._refresh_comparison()
        self._align_trial(update_tracking_bounds=False)

    def select_processing_trial(self, trial_id: str) -> bool:
        """Follow Processing on tab entry, without emitting intermediate trial choices."""
        from PySide6.QtCore import QSignalBlocker
        from .video_session_sources import sync_session_sources

        sync_session_sources(self)

        if self._active_worker is not None or self._active_model3d_worker is not None:
            return False
        trial = next((item for item in self._trials if item.trial_id == trial_id), None)
        if trial is None:
            return False
        source_index = self.source_combo.findText(trial.series)
        if source_index < 0 or not self.source_combo.itemData(source_index):
            return False
        # A series change first populates its initial trial; do not bounce that
        # temporary choice back into Processing or alter its active trial.
        with QSignalBlocker(self):
            self.pause_playback()
            if self.source_combo.currentIndex() != source_index:
                self.source_combo.setCurrentIndex(source_index)
            elif self._video_path != Path(self.source_combo.itemData(source_index)).resolve():
                if not self.open_video(self.source_combo.itemData(source_index)):
                    return False
            index = self.trial_combo.findData(trial_id)
            if index < 0:
                return False
            if self.trial_combo.currentIndex() != index:
                self.trial_combo.setCurrentIndex(index)
            else:
                self._align_trial(update_tracking_bounds=False)
        return True

    def _choose_video(self) -> None:
        filename, _filter = QFileDialog.getOpenFileName(
            self,
            "Choose sagittal experiment video",
            str(self.repo_root / "measurments" / "video"),
            "Video (*.mp4 *.mov *.avi *.mkv);;All files (*)",
        )
        if filename:
            path = Path(filename)
            existing = self.source_combo.findData(str(path))
            if existing < 0:
                self.source_combo.addItem(path.stem, str(path))
                existing = self.source_combo.count() - 1
            self.source_combo.setCurrentIndex(existing)

    def open_video(self, path: Path | str, *, restore_saved=True) -> bool:
        from .video_session_sources import sync_session_sources

        sync_session_sources(self)
        if getattr(self, "_switching_video", False):
            return False
        self._switching_video = True
        try:
            return self._open_video(path, restore_saved=restore_saved)
        finally:
            self._switching_video = False

    def _open_video(self, path: Path | str, *, restore_saved=True) -> bool:
        if self._active_worker is not None or self._active_model3d_worker is not None:
            self.statusMessage.emit(
                "Cannot switch video while tracking or STEP diagnostics are active; "
                "cancel or wait for completion."
            )
            return False
        self.pause_playback()
        source = Path(path).expanduser().resolve()
        if self._reader is not None and source == self._video_path:
            return True
        from .video_source_sessions import restore_current, retain_current

        try:
            if not getattr(self, "_restoring_shared_evidence", False):
                retain_current(self)  # A failed save must never discard the live annotations.
            try:
                from cervical_imu_lab.video.io import VideoReader
            except ImportError:
                VideoReader = _OpenCVReader
            from .session_load_io import load_data
            from .video_source_preparation import prepare_video_source

            reader, timestamps, source_digest = load_data(
                "Index exact video source and presentation timestamps",
                prepare_video_source, source, VideoReader,
            )
        except CancelledError:
            raise
        except Exception as exc:
            self.statusMessage.emit(f"Scientific video could not be opened: {exc}")
            self._update_action_state()
            return False

        if self._reader is not None and hasattr(self._reader, "close"):
            self._reader.close()
        self._reader = reader
        self._video_path = source
        from PySide6.QtCore import QSignalBlocker

        with QSignalBlocker(self.source_combo):
            selected_source = self.source_combo.findData(str(source))
            if selected_source < 0:
                self.source_combo.addItem(source.stem, str(source))
                selected_source = self.source_combo.count() - 1
            self.source_combo.setCurrentIndex(selected_source)
        self._reference_edge_calibration = None
        self._reference_edge_clicks = None
        self.canvas._reference_scale_line = None
        self.canvas._reference_edge_drawing = False
        self._video_sha256 = source_digest
        self._timestamps = timestamps
        self._tracking_result = None
        self._offline_multipass_result = None
        self._geometry_assisted_tracking = None
        self._tracking_results_by_backend.clear()
        self._tapnext_result_revisions.clear()
        self._session_tracking_catalogue = None
        self._tapnext_mode_history.clear()
        self._tapnext_selected_revisions.clear()
        self._cross_backend_review_candidates = ()
        self._latest_angle_agreement = None
        self._latest_spatial_agreement = None
        self._latest_orientation_agreement = None
        self._synchronization_model = None
        self._annotation_frame_index = None
        self._geometry_reference_trial_id = None
        self._setup_alignment_review = ""
        self._posture_confirmation_frame = None
        self._mapped_reference_edges = {}
        self._corrections = {}
        self.clear_model3d_context()
        self._clear_ab_results()
        self._validation_drafts = {}
        self.reference_posture.setCurrentIndex(self.reference_posture.findData("unknown"))
        self.canvas.clear_annotations(emit=False)
        self.canvas.clear_roi(emit=False)
        self.roi_lock_checkbox.blockSignals(True)
        self.roi_lock_checkbox.setChecked(False)
        self.roi_lock_checkbox.blockSignals(False)
        maximum = len(timestamps) - 1
        self._last_crop_bounds = None
        self.jump_frame_input.clear()
        self.frame_slider.setRange(0, maximum)
        self.start_frame_spin.setRange(0, maximum)
        self.stop_frame_spin.setRange(0, maximum)
        self._reset_analysis_markers(maximum)
        self.start_frame_spin.setValue(0)
        self.stop_frame_spin.setValue(maximum)
        metadata = reader.metadata
        for series, registered in self._corpus_sources.items():
            if Path(registered.path).resolve() == source:
                if registered.identity is None:
                    from dataclasses import replace

                    from cervical_imu_lab.video.io import VideoSourceIdentity

                    stat = source.stat()
                    self._corpus_sources[series] = replace(registered, identity=VideoSourceIdentity(
                        str(source), stat.st_size, stat.st_mtime_ns, self._video_sha256))
                self._indexed_source_ids.add(series)
                break
        self._refresh_validation_panel()
        backend = str(getattr(metadata, "backend", "unknown"))
        qualifier = (
            "PTS-indexed scientific playback"
            if "opencv" not in backend.lower()
            else "DISPLAY FALLBACK · timestamps approximate"
        )
        self.video_metadata_label.setText(
            f"{source.name} · {metadata.width_px}×{metadata.height_px} px · "
            f"{len(timestamps):,} frames · {metadata.duration_s:.2f} s · "
            f"rotation {metadata.rotation_deg:g}° · {qualifier} · "
            f"{getattr(metadata, 'codec_name', 'unknown')} "
            f"{getattr(metadata, 'codec_profile', '')} / {getattr(metadata, 'bit_depth', 0)}-bit · "
            f"{getattr(metadata, 'colour_primaries', 'unspecified')} / "
            f"{getattr(metadata, 'colour_transfer', 'unspecified')} · "
            f"decode={getattr(metadata, 'decode_representation', 'unnamed')}"
        )
        self.video_metadata_label.setToolTip(
            f"SHA-256 {getattr(metadata, 'source_sha256', self._video_sha256 or '')}"
        )
        if "opencv" in backend.lower():
            self.tracking_status.setText(
                "Display only: scientific tracking, comparison and export are disabled because "
                "real presentation timestamps are unavailable."
            )
        self.show_frame(0, fit=True)
        self._refresh_keyframe_status()
        self._populate_trials()
        self._update_action_state()
        if restore_saved:
            restore_current(self)
        self.statusMessage.emit(
            f"Opened timestamp-indexed sagittal video {source.name}"
            if "opencv" not in backend.lower()
            else f"Opened display-only video {source.name}; scientific tracking disabled without PTS"
        )
        return True

    def migrate_control_state(self, state: Mapping) -> dict:
        """Drop only a legacy cursor for the derived, nonselectable Stage-E table.

        The table is intentionally absent until all required source identities
        are verified. Its cells/readiness are reconstructed from domain evidence,
        never historical widget text. Unexpected saved cell content stays visible
        to normal restore warnings instead of being silently discarded.
        """
        migrated = dict(state)
        key = "_validation_panel.sources_table"
        value = migrated.get(key)
        if isinstance(value, Mapping) and value.get("kind") == "table" and value.get("cells") == []:
            migrated.pop(key)
        return migrated

    def _clear_ab_results(self) -> None:
        self._ab_results.clear()
        if not hasattr(self, "ab_result_combo"):
            return
        self.ab_review_checkbox.blockSignals(True)
        self.ab_result_combo.blockSignals(True)
        try:
            self.ab_review_checkbox.setChecked(False)
            self.ab_review_checkbox.setEnabled(False)
            self.ab_result_combo.clear()
            self.ab_result_combo.addItem("No paired result", None)
            self.ab_result_combo.setEnabled(False)
            model_active = bool(
                self._model3d_context_available
                and hasattr(self, "model3d_review_checkbox")
                and self.model3d_review_checkbox.isChecked()
            )
            self.video_view_stack.setCurrentWidget(
                self.paired_review if model_active else self.single_video_page
            )
            self.paired_review.set_branch_frames(None, None)
        finally:
            self.ab_result_combo.blockSignals(False)
            self.ab_review_checkbox.blockSignals(False)
        if hasattr(self, "ab_plot"):
            self._refresh_ab_overlay_plots(None)
            self.ab_plot_label.setText("No paired A/B result for the active source.")

    def _register_ab_result(self, paired: _PairedABResult, *, select: bool = True) -> None:
        key = str(paired.run_id)
        if len(key) != 64:
            raise ValueError("paired A/B result has no immutable run identifier")
        self._ab_results[key] = paired
        hash_a = str(paired.metrics.get("configuration_sha256_a", ""))[:8]
        hash_b = str(paired.metrics.get("configuration_sha256_b", ""))[:8]
        timeline = dict(paired.descriptor.get("timeline", {}))
        backend = dict(paired.descriptor.get("backend", {}))
        spatial_mode = str(paired.descriptor.get("ab_spatial_mode", "same"))
        label = (
            f"{key[:8]} · A {_paired_branch_label(paired, 'a')} [{hash_a}] ↔ "
            f"B {_paired_branch_label(paired, 'b')} [{hash_b}] · "
            f"{backend.get('display_name', backend.get('id', 'tracker'))} · {spatial_mode} · "
            f"{timeline.get('start_frame', '?')}–{timeline.get('stop_frame', '?')}"
        )
        self.ab_result_combo.blockSignals(True)
        try:
            index = self.ab_result_combo.findData(key)
            if index < 0:
                if self.ab_result_combo.count() == 1 and self.ab_result_combo.itemData(0) is None:
                    self.ab_result_combo.clear()
                self.ab_result_combo.addItem(label, key)
                index = self.ab_result_combo.count() - 1
            else:
                self.ab_result_combo.setItemText(index, label)
            if select:
                self.ab_result_combo.setCurrentIndex(index)
        finally:
            self.ab_result_combo.blockSignals(False)
        self.ab_result_combo.setEnabled(True)
        self.ab_review_checkbox.setEnabled(True)

    def _selected_ab_result(self) -> _PairedABResult | None:
        key = self.ab_result_combo.currentData() if hasattr(self, "ab_result_combo") else None
        pair = self._ab_results.get(str(key)) if key else None
        return pair if isinstance(pair, _PairedABResult) else None

    @Slot(bool)
    def _ab_review_toggled(self, checked: bool) -> None:
        pair = self._selected_ab_result()
        enabled = bool(checked and pair is not None and not self._validation_annotation_mode)
        if checked and not enabled:
            self.ab_review_checkbox.blockSignals(True)
            self.ab_review_checkbox.setChecked(False)
            self.ab_review_checkbox.blockSignals(False)
        if enabled and self.model3d_review_checkbox.isChecked():
            self.model3d_review_checkbox.blockSignals(True)
            self.model3d_review_checkbox.setChecked(False)
            self.model3d_review_checkbox.blockSignals(False)
        self.video_view_stack.setCurrentWidget(self.paired_review if enabled else self.single_video_page)
        self.show_frame(self._frame_index, fit=True)
        self._update_action_state()

    @Slot(bool)
    def _model3d_review_toggled(self, checked: bool) -> None:
        enabled = bool(checked and self._model3d_context_available and not self._validation_annotation_mode)
        if checked and not enabled:
            self.model3d_review_checkbox.blockSignals(True)
            self.model3d_review_checkbox.setChecked(False)
            self.model3d_review_checkbox.blockSignals(False)
        if enabled and self.ab_review_checkbox.isChecked():
            self.ab_review_checkbox.blockSignals(True)
            self.ab_review_checkbox.setChecked(False)
            self.ab_review_checkbox.blockSignals(False)
        if enabled:
            self.paired_review.set_b_view_mode("model3d")
        self.video_view_stack.setCurrentWidget(self.paired_review if enabled else self.single_video_page)
        self.show_frame(self._frame_index, fit=True)
        self._update_action_state()

    @Slot(int)
    def _ab_result_changed(self, _index: int) -> None:
        pair = self._selected_ab_result()
        self.ab_review_checkbox.setEnabled(pair is not None)
        if pair is not None:
            self._refresh_ab_overlay_plots(pair.review)
        if self.ab_review_checkbox.isChecked():
            self.show_frame(self._frame_index, fit=True)

    @Slot()
    def _fit_active_video(self) -> None:
        if self.model3d_review_checkbox.isChecked() or (
            self.ab_review_checkbox.isChecked() and self._selected_ab_result() is not None
        ):
            self.paired_review.fit_both()
        else:
            self.canvas.fit_frame()

    @Slot(str)
    def _model3d_view_mode_changed(self, mode: str) -> None:
        if self.model3d_review_checkbox.isChecked() and str(mode) != "model3d":
            self.model3d_review_checkbox.setChecked(False)
        if self.ab_review_checkbox.isChecked() or self.model3d_review_checkbox.isChecked():
            self.show_frame(self._frame_index, fit=True)

    def _paired_display_image(
        self,
        frame: object,
        configuration: Mapping[str, object],
    ) -> np.ndarray:
        from cervical_imu_lab.video.preprocessing import FramePreprocessor, PreprocessingConfig

        if self._reader is None:
            raise ValueError("paired display requires the active source decoder")
        config = PreprocessingConfig.from_canonical_payload(configuration)
        prepared = FramePreprocessor(self._reader.metadata, config).prepare(frame)
        processed = np.asarray(prepared.image)
        if processed.ndim == 2:
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
        source = np.asarray(frame.image_rgb)
        if config.roi_upright_xywh is None:
            if processed.shape[:2] != source.shape[:2]:
                processed = cv2.resize(
                    processed,
                    (source.shape[1], source.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            return np.asarray(processed, dtype=np.uint8)
        x, y, width, height = config.roi_upright_xywh
        context = np.asarray(np.rint(np.asarray(source, dtype=np.float32) * 0.28), dtype=np.uint8)
        restored = cv2.resize(processed, (width, height), interpolation=cv2.INTER_AREA)
        context[y : y + height, x : x + width] = restored
        return context

    def _current_result_observations(self, frame_index: int) -> dict[str, object]:
        result = self._analysis_tracking_result()
        if result is None:
            return {}
        matches = np.flatnonzero(np.asarray(result.frame_indices) == int(frame_index))
        if not matches.size:
            return {}
        row = int(matches[0])
        edges: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        centers: dict[str, np.ndarray] = {}
        visibility: dict[str, bool] = {}
        confidence: dict[str, float] = {}
        endpoint_observed: dict[str, tuple[bool, bool]] = {}
        observation_source: dict[str, str] = {}
        for column, sensor_id in enumerate(result.sensor_ids):
            visible = bool(result.valid[row, column])
            visibility[sensor_id] = visible
            score = float(result.confidence[row, column])
            confidence[sensor_id] = score if np.isfinite(score) else 0.0
            if visible:
                endpoints = np.asarray(result.endpoints_xy[row, column], dtype=float)
                if np.isfinite(endpoints).all():
                    edges[sensor_id] = (endpoints[0], endpoints[1])
                center = np.asarray(result.centers_xy[row, column], dtype=float)
                if np.isfinite(center).all():
                    centers[sensor_id] = center
            if getattr(result, "endpoint_observed", None) is not None:
                observed = np.asarray(result.endpoint_observed, dtype=bool)[row, column]
                endpoint_observed[sensor_id] = (bool(observed[0]), bool(observed[1]))
            if getattr(result, "observation_source", None) is not None:
                observation_source[sensor_id] = str(result.observation_source[row, column])
        return {
            "edges": edges,
            "centers": centers,
            "visibility": visibility,
            "confidence": confidence,
            "endpoint_observed": endpoint_observed,
            "observation_source": observation_source,
        }

    def _show_model3d_review_frame(self, frame: object, *, fit: bool) -> bool:
        if not self._model3d_context_available:
            return False
        timestamp = float(getattr(frame, "timestamp_s", self._timestamps[self._frame_index]))
        self.paired_review.set_profile_labels(
            "Source video · immutable display",
            "STEP model · diagnostic sidecar",
        )
        self.paired_review.set_branch_frames(
            np.asarray(frame.image_rgb),
            None,
            fit=fit,
            frame_index=self._frame_index,
            pts=int(getattr(frame, "pts", self._frame_index)),
            timestamp_s=timestamp,
        )
        observations = self._current_result_observations(self._frame_index)
        if observations and self.paired_review.branch_has_frame("A"):
            self.paired_review.set_branch_observations("A", **observations)
        self.paired_review.set_overlay_visibility(
            edges=self.show_edges.isChecked(),
            centers=self.show_centers.isChecked(),
            chain=self.show_chain.isChecked(),
            labels=self.show_labels.isChecked(),
        )
        return True

    @staticmethod
    def _paired_result_observations(
        paired: _PairedABResult,
        row: int,
        branch: str,
    ) -> dict[str, object]:
        review = paired.review
        if review is None:
            return {}
        result = paired.result_a if branch == "A" else paired.result_b
        values_index = 0 if branch == "A" else 1
        endpoints_series = review.series["endpoints_px"]
        centers_series = review.series["centers_px"]
        confidence_series = review.series["confidence"]
        endpoints = endpoints_series.values_a if values_index == 0 else endpoints_series.values_b
        centers_array = centers_series.values_a if values_index == 0 else centers_series.values_b
        confidence_array = confidence_series.values_a if values_index == 0 else confidence_series.values_b
        validity = review.valid_a if values_index == 0 else review.valid_b
        edges: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        centers: dict[str, np.ndarray] = {}
        visibility: dict[str, bool] = {}
        confidence: dict[str, float] = {}
        endpoint_observed: dict[str, tuple[bool, bool]] = {}
        observation_source: dict[str, str] = {}
        raw_endpoint_observed = getattr(result, "endpoint_observed", None)
        raw_observation_source = getattr(result, "observation_source", None)
        for column, sensor_id in enumerate(review.sensor_ids):
            visible = bool(validity[row, column])
            visibility[sensor_id] = visible
            score = float(confidence_array[row, column])
            confidence[sensor_id] = score if np.isfinite(score) else 0.0
            if visible and np.isfinite(endpoints[row, column]).all():
                edges[sensor_id] = (
                    np.asarray(endpoints[row, column, 0], dtype=float),
                    np.asarray(endpoints[row, column, 1], dtype=float),
                )
            if visible and np.isfinite(centers_array[row, column]).all():
                centers[sensor_id] = np.asarray(centers_array[row, column], dtype=float)
            if raw_endpoint_observed is not None:
                observed = np.asarray(raw_endpoint_observed, dtype=bool)[row, column]
                endpoint_observed[sensor_id] = (bool(observed[0]), bool(observed[1]))
            if raw_observation_source is not None:
                observation_source[sensor_id] = str(raw_observation_source[row, column])
            elif visible:
                observation_source[sensor_id] = "persisted_paired_video_observation"
        return {
            "edges": edges,
            "centers": centers,
            "visibility": visibility,
            "confidence": confidence,
            "endpoint_observed": endpoint_observed,
            "observation_source": observation_source,
        }

    def _show_paired_review_frame(
        self,
        frame: object,
        paired: _PairedABResult,
        *,
        fit: bool,
    ) -> bool:
        review = paired.review
        if review is None or str(review.source_sha256) != str(self._video_sha256 or ""):
            self.paired_review.set_branch_frames(None, None)
            self.ab_status.setText(
                "Paired trajectory arrays are unavailable or belong to another source; "
                "dual playback is disabled."
            )
            return False
        matches = np.flatnonzero(np.asarray(review.frame_indices) == self._frame_index)
        if not matches.size:
            self.paired_review.set_profile_labels(
                _paired_branch_label(paired, "a"), _paired_branch_label(paired, "b")
            )
            self.paired_review.set_branch_frames(
                None,
                None,
                frame_index=self._frame_index,
                pts=int(getattr(frame, "pts", self._frame_index)),
                timestamp_s=float(getattr(frame, "timestamp_s", self._timestamps[self._frame_index])),
            )
            self._refresh_ab_overlay_plots(review)
            return True
        row = int(matches[0])
        configuration_a = dict(paired.metrics.get("configuration_a", {}))
        configuration_b = dict(paired.metrics.get("configuration_b", {}))
        image_a: np.ndarray | None = None
        image_b: np.ndarray | None = None
        errors: list[str] = []
        for branch, configuration in (("A", configuration_a), ("B", configuration_b)):
            try:
                image = self._paired_display_image(frame, configuration)
                if branch == "A":
                    image_a = image
                else:
                    image_b = image
            except (ImportError, AttributeError, TypeError, ValueError, cv2.error) as exc:
                errors.append(f"{branch}: {exc}")
        self.paired_review.set_profile_labels(
            f"{_paired_branch_label(paired, 'a')} · "
            f"{str(paired.metrics.get('configuration_sha256_a', ''))[:10]}",
            f"{_paired_branch_label(paired, 'b')} · "
            f"{str(paired.metrics.get('configuration_sha256_b', ''))[:10]}",
        )
        self.paired_review.set_branch_frames(
            image_a,
            image_b,
            fit=fit,
            frame_index=self._frame_index,
            pts=int(getattr(frame, "pts", self._frame_index)),
            timestamp_s=float(getattr(frame, "timestamp_s", self._timestamps[self._frame_index])),
        )
        for branch in ("A", "B"):
            observations = self._paired_result_observations(paired, row, branch)
            if observations and self.paired_review.branch_has_frame(branch):
                self.paired_review.set_branch_observations(branch, **observations)
        self.paired_review.set_overlay_visibility(
            edges=self.show_edges.isChecked(),
            centers=self.show_centers.isChecked(),
            chain=self.show_chain.isChecked(),
            labels=self.show_labels.isChecked(),
        )
        self._refresh_ab_overlay_plots(review, row=row)
        if errors:
            self.ab_status.setText(
                "One paired tracker-input preview is unavailable; no substitute frame was used · "
                + " · ".join(errors)
            )
        return True

    @Slot(int)
    def show_frame(self, index: int, *, fit: bool = False) -> None:
        self.canvas.set_model_contours({})
        if self._reader is None or not self._timestamps.size:
            return
        if self._frame_index == self._annotation_frame_index and not self._validation_annotation_mode:
            self._mapped_reference_edges = self._reference_holder_edges()
        index = max(0, min(int(index), len(self._timestamps) - 1))
        try:
            frame = self._reader.frame(index)
        except Exception as exc:
            self.pause_playback()
            self.statusMessage.emit(f"Cannot decode frame {index}: {exc}")
            return
        self._frame_index = int(getattr(frame, "index", index))
        from .video_reference_edge import refresh

        refresh(self)
        paired = (
            self._selected_ab_result()
            if self.ab_review_checkbox.isChecked() and not self._validation_annotation_mode
            else None
        )
        model_review = bool(
            self.model3d_review_checkbox.isChecked()
            and not self._validation_annotation_mode
            and self._model3d_context_available
            and self.paired_review.b_view_mode() == "model3d"
        )
        if paired is None and model_review and self._show_model3d_review_frame(frame, fit=fit):
            self.frame_slider.blockSignals(True)
            self.frame_slider.setValue(self._frame_index)
            self.frame_slider.blockSignals(False)
            timestamp = float(getattr(frame, "timestamp_s", self._timestamps[index]))
            self.frame_time_label.setText(
                f"Frame {self._frame_index:,}/{len(self._timestamps) - 1:,} · "
                f"{timestamp:.3f} s · synchronized source video / diagnostic STEP model"
            )
            self._update_action_state()
            return
        if paired is not None and self._show_paired_review_frame(frame, paired, fit=fit):
            self.frame_slider.blockSignals(True)
            self.frame_slider.setValue(self._frame_index)
            self.frame_slider.blockSignals(False)
            timestamp = float(getattr(frame, "timestamp_s", self._timestamps[index]))
            paired_mode = (
                "synchronized video A / diagnostic STEP model"
                if model_review
                else "synchronized paired A/B tracker inputs"
            )
            self.frame_time_label.setText(
                f"Frame {self._frame_index:,}/{len(self._timestamps) - 1:,} · "
                f"{timestamp:.3f} s · {paired_mode}"
            )
            self._update_action_state()
            return
        display_image = np.asarray(frame.image_rgb)
        preview_note = "original"
        if (
            not self._validation_annotation_mode
            and str(self.preview_representation_combo.currentData() or "original") == "processed"
            and "opencv" not in str(getattr(self._reader.metadata, "backend", "")).lower()
        ):
            try:
                from cervical_imu_lab.video.preprocessing import FramePreprocessor

                config = self._preprocessing_config()
                scope = str(self.preview_scope_combo.currentData() or "full")
                if scope == "full":
                    config = replace(config, roi_upright_xywh=None, output_size_wh=None)
                prepared = FramePreprocessor(self._reader.metadata, config).prepare(frame)
                processed = np.asarray(prepared.image)
                if processed.ndim == 2:
                    processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)
                if scope == "roi" and config.roi_upright_xywh is not None:
                    x, y, width, height = config.roi_upright_xywh
                    context = np.asarray(display_image, dtype=np.float32) * 0.28
                    context = np.asarray(np.rint(context), dtype=np.uint8)
                    processed = cv2.resize(processed, (width, height), interpolation=cv2.INTER_AREA)
                    context[y : y + height, x : x + width] = processed
                    display_image = context
                    preview_note = f"processed ROI · {config.profile.value}"
                else:
                    if processed.shape[:2] != display_image.shape[:2]:
                        processed = cv2.resize(
                            processed,
                            (display_image.shape[1], display_image.shape[0]),
                            interpolation=cv2.INTER_AREA,
                        )
                    display_image = processed
                    preview_note = f"processed full frame · {config.profile.value}"
            except (ImportError, AttributeError, TypeError, ValueError, cv2.error) as exc:
                self.preprocessing_status.setText(f"Processed preview unavailable: {exc}")
        elif (
            not self._validation_annotation_mode
            and str(self.preview_scope_combo.currentData() or "full") == "roi"
        ):
            effective = self._effective_roi()
            if effective is not None:
                x, y, width, height = effective[1].effective_roi.xywh
                context = np.asarray(display_image, dtype=np.float32) * 0.28
                context = np.asarray(np.rint(context), dtype=np.uint8)
                context[y : y + height, x : x + width] = display_image[y : y + height, x : x + width]
                display_image = context
                preview_note = "original · selected ROI in source context"
        self.canvas.set_frame(display_image, fit=fit)
        self.frame_slider.blockSignals(True)
        self.frame_slider.setValue(self._frame_index)
        self.frame_slider.blockSignals(False)
        timestamp = float(getattr(frame, "timestamp_s", self._timestamps[index]))
        self.frame_time_label.setText(
            f"Frame {self._frame_index:,}/{len(self._timestamps) - 1:,} · {timestamp:.3f} s · {preview_note}"
        )
        if self._validation_annotation_mode:
            self._load_validation_draft(self._frame_index)
        else:
            self._show_tracking_frame(self._frame_index)
        self._refresh_chain_plot()
        self._update_action_state()

        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.alignment_controller.draw_video_contours(self._frame_index)

    def step_frame(self, step: int) -> None:
        self.pause_playback()
        first, last = self._analysis_bounds()
        self.show_frame(max(first, min(last, self._frame_index + int(step))))

    def toggle_playback(self) -> None:
        self.pause_playback() if self._play_timer.isActive() else self.start_playback()

    def start_playback(self) -> None:
        if self._reader is None or not self._timestamps.size:
            return
        first, last = self._analysis_bounds()
        if self._frame_index < first or self._frame_index >= last:
            self.show_frame(first)
        self._play_started_wall_s = perf_counter()
        self._play_started_video_s = float(self._timestamps[self._frame_index])
        self._play_timer.start()
        self.play_button.setText("Pause")

    def pause_playback(self) -> None:
        self._play_timer.stop()
        if hasattr(self, "play_button"):
            self.play_button.setText("Play")

    @Slot()
    def _advance_playback(self) -> None:
        if not self._timestamps.size:
            self.pause_playback()
            return
        speed = float(self.speed_combo.currentData() or 1.0)
        target = self._play_started_video_s + (perf_counter() - self._play_started_wall_s) * speed
        first, last = self._analysis_bounds()
        if target >= self._timestamps[last]:
            if self.loop_checkbox.isChecked():
                self.show_frame(first)
                self._play_started_wall_s = perf_counter()
                self._play_started_video_s = float(self._timestamps[first])
            else:
                self.show_frame(last)
                self.pause_playback()
            return
        index = int(np.searchsorted(self._timestamps, target, side="right") - 1)
        index = max(first, min(index, last))
        if index != self._frame_index:
            self.show_frame(index)

    def _toggle_overlay(self, key: str, checked: bool) -> None:
        if key == "holder_contours":
            workspace = getattr(self, "_dedicated_model3d_workspace", None)
            if workspace is not None:
                workspace.alignment_controller.draw_video_contours(self._frame_index)
            else:
                self.canvas.set_model_contours({})
            return
        self.canvas.set_overlay_visibility(**{key: checked})
        self.paired_review.set_overlay_visibility(**{key: checked})

    def _selected_holder_changed(
        self, current_row: int, _current_column: int, _previous_row: int, _previous_column: int
    ) -> None:
        if 0 <= current_row < len(SENSOR_IDS):
            sensor_id = SENSOR_IDS[current_row]
            existing = self.canvas.annotation_edges().get(sensor_id)
            if existing is not None and not self.canvas.is_holder_visible(sensor_id):
                self.canvas.clear_holder(sensor_id, emit=False)
                reviewed_klt_keyframe = bool(
                    self._reviewed_keyframes_selected()
                    and self._annotation_frame_index is not None
                    and self._annotation_frame_index != self._frame_index
                )
                if not reviewed_klt_keyframe:
                    self._set_annotation_reference_frame(self._frame_index)
                    self.start_frame_spin.setValue(self._frame_index)
                    self.stop_frame_spin.setValue(
                        min(
                            len(self._timestamps) - 1,
                            max(self._frame_index + 1, self._frame_index + 300),
                        )
                    )
                self.canvas.set_mapping_target(sensor_id, "lower")
                self.mapping_status.setText(
                    f"{sensor_id} was hidden/lost · remap its LOWER then UPPER endpoint; "
                    + (
                        "store it as a reviewed keyframe."
                        if reviewed_klt_keyframe
                        else "retrack from this reviewed frame."
                    )
                )
                self._refresh_annotation_table()
                self._update_action_state()
                return
            if existing is not None:
                self.canvas.set_mapping_target(None)
                self.mapping_status.setText(f"Edit {sensor_id} · drag its LOWER or UPPER endpoint")
            else:
                self.canvas.set_mapping_target(sensor_id, "lower")
                self.mapping_status.setText(f"Map {sensor_id} LOWER then UPPER endpoint")

    @Slot(str, object, object)
    def _edge_edited(self, sensor_id: str, lower: object, upper: object) -> None:
        if self._updating or self._tapnext_baseline_selected():
            return
        if self._validation_annotation_mode:
            self.canvas.set_holder_visible(sensor_id, True)
            self._validation_drafts.setdefault(self._frame_index, {})[sensor_id] = {
                "lower_xy": np.asarray(lower, dtype=float).tolist(),
                "upper_xy": np.asarray(upper, dtype=float).tolist(),
                "visible": True,
                "source": "blinded_held_out_manual_review_draft",
            }
            self._refresh_annotation_table()
            self.validation_annotation_status.setText(
                f"Blinded draft frame {self._frame_index}: "
                f"{len(self._validation_drafts[self._frame_index])}/8 visible holder edges mapped."
            )
            return
        previous_reference = self._annotation_frame_index
        reviewed_klt_keyframe = bool(
            self._reviewed_keyframes_selected()
            and previous_reference is not None
            and previous_reference != self._frame_index
        )
        if reviewed_klt_keyframe:
            self.record_review_edge(self._frame_index, sensor_id, lower, upper)
            return
        if not reviewed_klt_keyframe:
            self._set_annotation_reference_frame(self._frame_index)
        self.canvas.set_holder_visible(sensor_id, True)
        if (
            self._tracking_result is not None
            and previous_reference != self._frame_index
            and not reviewed_klt_keyframe
        ):
            self.start_frame_spin.setValue(self._frame_index)
            self.stop_frame_spin.setValue(min(len(self._timestamps) - 1, self._frame_index + 300))
        self._corrections.setdefault(self._frame_index, {})[sensor_id] = {
            "lower_xy": np.asarray(lower, dtype=float).tolist(),
            "upper_xy": np.asarray(upper, dtype=float).tolist(),
            "source": (
                "investigator_manual_keyframe_draft" if reviewed_klt_keyframe else "investigator_manual"
            ),
            "visible": True,
            # In a reviewed-keyframe backend, dragging creates a draft. Only the explicit
            # Add/update action may promote a frame to reviewed evidence.
            "reviewed_keyframe": False,
        }
        self.canvas.set_observation_provenance(
            sensor_id, self._corrections[self._frame_index][sensor_id]["source"]
        )
        self._refresh_centers()
        self._refresh_annotation_table()
        self._refresh_keyframe_status()
        self.annotationSessionChanged.emit()

    @Slot()
    def _annotations_changed(self) -> None:
        if self._updating or self._tapnext_baseline_selected():
            return
        if self._validation_annotation_mode:
            complete = self.canvas.annotation_edges()
            self._validation_drafts[self._frame_index] = {
                sensor_id: {
                    "lower_xy": np.asarray(lower, dtype=float).tolist(),
                    "upper_xy": np.asarray(upper, dtype=float).tolist(),
                    "visible": True,
                    "source": "blinded_held_out_manual_review_draft",
                }
                for sensor_id, (lower, upper) in complete.items()
            }
            self._refresh_annotation_table()
            return
        if self.canvas.annotation_edges() and self._annotation_frame_index is None:
            self._set_annotation_reference_frame(self._frame_index)
        if self._frame_index == self._annotation_frame_index:
            self._mapped_reference_edges = {
                sensor: (lower.copy(), upper.copy())
                for sensor, (lower, upper) in self.canvas.annotation_edges().items()
                if self.canvas.is_holder_visible(sensor)
            }
        self._refresh_annotation_table()
        self._refresh_centers()
        self._update_action_state()
        self.annotationSessionChanged.emit()

    @Slot(str)
    def _mapping_completed(self, sensor_id: str) -> None:
        following = self.canvas.active_sensor
        if following is not None:
            self.mapping_status.setText(f"Map {following} lower endpoint")
        elif len(self.canvas.completed_sensor_ids()) == len(SENSOR_IDS):
            self.mapping_status.setText(
                "All eight rear edges mapped · save held-out frame"
                if self._validation_annotation_mode
                else "All eight rear edges mapped · review then track"
            )
        else:
            self.mapping_status.setText("Edit mapped endpoints · select an unmapped holder to continue")

    def _refresh_annotation_table(self) -> None:
        complete = self.canvas.annotation_edges()
        visibility: dict[str, bool] = {}
        confidence: dict[str, float] = {}
        partial_edges: dict[str, bool] = {}
        sources: dict[str, str] = {}
        displayed_result = self._analysis_tracking_result()
        if displayed_result is not None and not self._validation_annotation_mode:
            indexes = np.asarray(displayed_result.frame_indices)
            match = np.flatnonzero(indexes == self._frame_index)
            if match.size:
                frame = int(match[0])
                for column, sensor_id in enumerate(displayed_result.sensor_ids):
                    visibility[sensor_id] = bool(displayed_result.valid[frame, column])
                    confidence[sensor_id] = float(displayed_result.confidence[frame, column])
                    if getattr(displayed_result, "observation_source", None) is not None:
                        sources[sensor_id] = str(displayed_result.observation_source[frame, column])
                    if displayed_result.endpoint_observed is not None:
                        partial_edges[sensor_id] = bool(
                            visibility[sensor_id]
                            and not np.all(displayed_result.endpoint_observed[frame, column])
                        )

        for sensor_id in (
            {} if self._validation_annotation_mode or self._tapnext_baseline_selected()
            else self._corrections.get(self._frame_index, {})
        ):
            if self.canvas.is_holder_visible(sensor_id):
                visibility[sensor_id] = True
                confidence[sensor_id] = 1.0
                partial_edges[sensor_id] = False
                if (sources.get(sensor_id) not in REVIEWED_SOURCES or
                        self._frame_index != self._annotation_frame_index):
                    sources[sensor_id] = str(
                        self._corrections[self._frame_index][sensor_id].get("source", "")
                    )

        for row, sensor_id in enumerate(SENSOR_IDS):
            display = observation_display(
                sources.get(sensor_id, "unreported"),
                (True, not partial_edges.get(sensor_id, False)),
                confidence.get(sensor_id, 1.0),
            )
            state = (
                "Tracked / visible"
                if visibility.get(sensor_id, False)
                else "Mapped"
                if sensor_id in complete
                else "Not mapped"
            )
            if sensor_id in visibility and not visibility[sensor_id]:
                state = (
                    "Missing / rejected"
                    if getattr(displayed_result, "backend_id", "") in NEURAL_BACKENDS
                    else "Lost / hidden"
                )
            elif display.model_prediction:
                state = "Model prediction · model-visible"
            elif display.qualifier in {"manual reviewed", "manual draft"}:
                state = display.qualifier.capitalize() + " · visible"
            elif display.partial:
                state = "Partial edge / inferred"
            if visibility.get(sensor_id, False) and display.low_confidence:
                state += " · low confidence"
            state_item = self.holder_table.item(row, 1)
            state_item.setText(state)
            state_item.setToolTip(
                "No accepted holder result: model-hidden, disagreement or another validity rejection; "
                "this alone does not establish physical occlusion."
                if sensor_id in visibility and not visibility[sensor_id] else display.detail
            )
            state_color = (
                COLORS["red"]
                if "Lost" in state or "Missing" in state
                else COLORS["orange"]
                if display.warning
                else COLORS["teal"]
                if sensor_id in complete
                else COLORS["muted"]
            )
            state_item.setForeground(QColor(state_color))
            self.holder_table.item(row, 2).setText(
                f"{confidence[sensor_id]:.2f}" if sensor_id in confidence else "—"
            )

        if self._annotation_frame_index is None:
            self.reference_frame_label.setText("Tracking initialization frame: not selected")
        else:
            timestamp = (
                float(self._timestamps[self._annotation_frame_index])
                if self._annotation_frame_index < len(self._timestamps)
                else float("nan")
            )
            self.reference_frame_label.setText(
                f"Tracking initialization: frame {self._annotation_frame_index:,} · {timestamp:.3f} s · "
                f"{len(self.canvas.completed_sensor_ids())}/8 visible mapped"
            )

    def use_current_reference_frame(self) -> None:
        if self._tapnext_baseline_selected():
            return
        if self._reader is None:
            return
        self._set_annotation_reference_frame(self._frame_index)
        self._geometry_reference_trial_id = self.trial_combo.currentData()
        self.start_frame_spin.setValue(self._frame_index)
        self.stop_frame_spin.setValue(min(len(self._timestamps) - 1, self._frame_index + 300))
        if hasattr(self, "shared_video_registry"):
            from .video_tracking_scope import refresh_scope

            refresh_scope(self, reset=True)
        self._refresh_annotation_table()
        self._update_action_state()
        self.statusMessage.emit(f"Video holder reference set to frame {self._frame_index}")

    def clear_annotations(self) -> None:
        if self._tapnext_baseline_selected():
            return
        from .video_tracking_history import migrate

        migrate(self)
        self.canvas.clear_annotations()
        self.canvas.set_mapping_target("S1", "lower")
        self._set_annotation_reference_frame(None)
        self._tracking_result = None
        self._offline_multipass_result = None
        self._geometry_assisted_tracking = None
        self._tracking_results_by_backend.clear()
        self._cross_backend_review_candidates = ()
        self._corrections.clear()
        self.clear_model3d_context()
        self.mapping_status.setText("Map S1 lower endpoint")
        self._refresh_keyframe_status()
        self._refresh_annotation_table()
        self._refresh_chain_plot()
        self._update_action_state()

    def _profile_ready(self) -> bool:
        return self.edge_height_mm.value() > 0.0 and self.geometry_verified.isChecked()

    def holder_profile(self) -> object:
        if not self._profile_ready():
            raise ValueError("enter the independently measured rear-edge height and confirm all dimensions")
        from cervical_imu_lab.video.models import HolderGeometryProfile

        from .video_reference_edge import length

        pitch = self.holder_pitch_mm.value()
        return HolderGeometryProfile(
            name=self.profile_name.text().strip() or "Investigator-measured holder",
            edge_height_mm=self.edge_height_mm.value(),
            center_offset_parallel_mm=self.offset_parallel_mm.value(),
            center_offset_normal_mm=self.offset_normal_mm.value(),
            holder_pitch_mm=pitch if pitch > 0.0 else None,
            facing_sign=int(self.facing_combo.currentData()),
            reference_edge_length_px=length(self),
        )

    def holder_edges(self) -> tuple[object, ...]:
        from cervical_imu_lab.video.models import HolderEdge

        edges = self.canvas.annotation_edges()
        return tuple(
            HolderEdge(
                sensor_id=sensor_id,
                lower_xy=lower,
                upper_xy=upper,
                frame_index=(self._annotation_frame_index or 0),
                visible=True,
                confidence=1.0,
            )
            for sensor_id in SENSOR_IDS
            if (pair := edges.get(sensor_id)) is not None and self.canvas.is_holder_visible(sensor_id)
            for lower, upper in (pair,)
        )

    def effective_holder_profile(self):
        from cervical_imu_lab.video.geometry_policy import effective_profile

        return effective_profile(self.holder_profile(), self.geometry_assistance_checkbox.isChecked())

    def _initial_tracking_edges(self) -> tuple[object, ...]:
        if hasattr(self, "shared_video_registry"):
            from .shared_video_controller import tracking_seed

            return tracking_seed(self)[0]
        from cervical_imu_lab.video.models import HolderEdge

        frame = self._annotation_frame_index
        if frame is None:
            return ()
        pairs = self._reference_holder_edges()
        return tuple(
            HolderEdge(
                sensor_id=sensor_id,
                lower_xy=lower,
                upper_xy=upper,
                frame_index=frame,
                visible=True,
                confidence=1.0,
            )
            for sensor_id in SENSOR_IDS
            if (pair := pairs.get(sensor_id)) is not None
            for lower, upper in (pair,)
        )

    def _reviewed_klt_keyframes(self) -> dict[int, tuple[object, ...]]:
        return self._reviewed_tracking_keyframes()

    def _reviewed_tracking_keyframes(self) -> dict[int, tuple[object, ...]]:
        from cervical_imu_lab.video.models import HolderEdge

        start = self.start_frame_spin.value()
        if hasattr(self, "shared_video_registry") and self._annotation_frame_index is not None:
            start = self._annotation_frame_index
        stop = self.stop_frame_spin.value()
        keyframes: dict[int, tuple[object, ...]] = {}
        for frame, entries in sorted(self._corrections.items()):
            if not start < frame <= stop:
                continue
            reviewed = []
            for sensor_id in SENSOR_IDS:
                entry = entries.get(sensor_id)
                if (not entry or not bool(entry.get("reviewed_keyframe", False))
                        or entry.get("source") != "investigator_reviewed_keyframe"):
                    continue
                if not bool(entry.get("visible", False)):
                    continue
                lower = np.asarray(entry.get("lower_xy", ()), dtype=float)
                upper = np.asarray(entry.get("upper_xy", ()), dtype=float)
                if lower.shape != (2,) or upper.shape != (2,) or not np.isfinite((lower, upper)).all():
                    continue
                reviewed.append(
                    HolderEdge(
                        sensor_id=sensor_id,
                        lower_xy=lower,
                        upper_xy=upper,
                        frame_index=frame,
                        visible=True,
                        confidence=1.0,
                    )
                )
            if reviewed:
                keyframes[frame] = tuple(reviewed)
        return keyframes

    # Kept for saved automation/tests that used the earlier Advanced-only name.
    def _advanced_reviewed_keyframes(self) -> dict[int, tuple[object, ...]]:
        return self._reviewed_klt_keyframes()

    @Slot()
    def _reference_posture_changed(self, *_args: object) -> None:
        self._posture_confirmation_frame = (
            self._annotation_frame_index
            if self.reference_posture.currentData() in {"extension", "flexion"}
            else None
        )
        self._profile_changed()

    def _set_annotation_reference_frame(
        self,
        frame: int | None,
        *,
        preserve_saved_confirmation: bool = False,
    ) -> None:
        previous = self._annotation_frame_index
        self._annotation_frame_index = frame
        if previous != frame:
            self._reference_edge_calibration = None
            self._reference_edge_clicks = None
            self.canvas._reference_edge_drawing = False
            self.reference_edge_button.setText("Draw common reference edge")
        if preserve_saved_confirmation and self.reference_posture.currentData() in {
            "extension",
            "flexion",
        }:
            self._posture_confirmation_frame = frame
            return
        if previous != frame:
            self._geometry_reference_trial_id = self.trial_combo.currentData()
            self._mapped_reference_edges = {}
            self._posture_confirmation_frame = None
            unknown = self.reference_posture.findData("unknown")
            if self.reference_posture.currentIndex() != unknown:
                self.reference_posture.setCurrentIndex(unknown)

    @Slot()
    def _profile_changed(self, *_args: object) -> None:
        if not hasattr(self, "geometry_verified"):
            return
        if getattr(self._tracking_result, "backend_id", None) == "tapnext":
            from .video_tracking_history import migrate

            migrate(self)
        if self._tracking_result is not None and self._profile_ready():
            previous = self._tracking_result.profile
            current = self.effective_holder_profile()
            shape = (
                "edge_height_mm",
                "reference_edge_length_px",
                "center_offset_parallel_mm",
                "center_offset_normal_mm",
                "facing_sign",
            )
            if any(getattr(previous, key) != getattr(current, key) for key in shape):
                if getattr(self, "_dedicated_model3d_workspace", None) is None:
                    self._invalidate_model3d_result(
                        "Holder geometry changed; rebuild the STEP diagnostic after retracking."
                    )
                self._tracking_result = None
                self._offline_multipass_result = None
                self._geometry_assisted_tracking = None
                self._tracking_results_by_backend.clear()
                self._cross_backend_review_candidates = ()
                self._latest_angle_agreement = None
                self._latest_spatial_agreement = None
                self._latest_orientation_agreement = None
                self.tracking_status.setText(
                    "Holder geometry changed; prior sensing centres are invalid. "
                    "Review all eight edges and retrack using the updated measured profile."
                )
                # Scale edits invalidate tracking, not the exact mapped reference frame.
                if self._annotation_frame_index is not None:
                    self.start_frame_spin.setValue(self._annotation_frame_index)
        self._refresh_centers()
        if hasattr(self, "angle_plot"):
            self._refresh_comparison()
        self._update_action_state()
        self.annotationSessionChanged.emit()

    def _refresh_centers(self) -> None:
        if not hasattr(self, "canvas") or not self._profile_ready():
            if hasattr(self, "canvas"):
                self.canvas.set_centers({})
            if hasattr(self, "uncertainty_diagnostic"):
                self.uncertainty_diagnostic.setText(
                    "Partial first-order uncertainty: enter measured geometry and map holder edges."
                )
            return
        try:
            from cervical_imu_lab.video.rigid_holder import edge_to_pose

            profile = self.effective_holder_profile()
            centers = {}
            for edge in self.holder_edges():
                pose = edge_to_pose(edge, profile)
                centers[edge.sensor_id] = np.asarray(pose.center_xy, dtype=float)
            self.canvas.set_centers(centers)
            self._refresh_chain_plot()
            self._refresh_geometry_diagnostics()
        except (ImportError, AttributeError, TypeError, ValueError):
            self.canvas.set_centers({})

    def _refresh_geometry_diagnostics(self) -> None:
        if not hasattr(self, "uncertainty_diagnostic"):
            return
        from .video_holder_uncertainty import refresh

        refresh(self)

    def snap_selected_edge(self) -> None:
        if self._tapnext_baseline_selected():
            return
        row = self.holder_table.currentRow()
        sensor_id = SENSOR_IDS[max(0, row)]
        pair = self.canvas.annotation_edges().get(sensor_id)
        image = self.canvas.image_rgb
        if pair is None or image is None:
            self.mapping_status.setText(f"Map both {sensor_id} rear-edge endpoints before snapping")
            return
        try:
            from cervical_imu_lab.video.edge_detection import snap_holder_edge

            snapped = snap_holder_edge(image, pair[0], pair[1])
            if isinstance(snapped, tuple | list):
                lower, upper = snapped[:2]
            else:
                lower, upper = snapped.lower_xy, snapped.upper_xy
            self.canvas.set_edge(sensor_id, lower, upper)
            self.mapping_status.setText(f"{sensor_id} edge snapped to nearby contrast; inspect endpoints")
        except Exception as exc:
            self.mapping_status.setText(f"Cannot fit {sensor_id} edge: {exc}")

    def _backend_changed(self, _index: int) -> None:
        if not hasattr(self, "backend_combo"):
            return
        info = self.backend_combo.currentData() or {}
        if self._backend_identity_note and hasattr(self, "tracking_status"):
            self.tracking_status.setText(
                "Backend choice explicitly selected; saved result provenance is unchanged."
            )
        self._backend_identity_note = ""
        self._backend_identity_resolution = "explicit_selection"
        if hasattr(self, "backend_note"):
            note = str(info.get("reason", ""))
            if str(info.get("id", "")) == "klt" and bool(info.get("available", False)):
                note = (
                    "Enhanced KLT runs locally through OpenCV: oriented holder patches, "
                    "robust similarity consensus and immutable-reference checks until a later "
                    "reviewed keyframe enables bounded forward/backward fusion. Excessive "
                    "directional disagreement becomes missing; smoothing is a separate derived view."
                )
            elif str(info.get("id", "")) == "advanced_klt" and bool(info.get("available", False)):
                note = (
                    "Advanced KLT adds bounded masked whole-holder ECC, investigator-reviewed "
                    "bidirectional keyframes and a separately reported gap-preserving temporal "
                    "representation. Raw observations remain available."
                )
            elif str(info.get("id", "")) == _OFFLINE_MULTIPASS_BACKEND_ID and bool(
                info.get("available", False)
            ):
                note = (
                    "Offline Multipass KLT/ECC uses the complete recorded interval: observed "
                    "holder size scales its spatial parameters, forward and reverse passes are "
                    "retained separately, robust line/ECC evidence is quality-gated, and top-K "
                    "reacquisition always includes an explicit missing/null hypothesis. Fusion "
                    "disagreement becomes missing data; IMU agreement never selects a track."
                )
            elif str(info.get("id", "")) in {
                "tapir", "bootstapir", "tapir_online", "bootstapir_online"
            } and bool(info.get("available", False)):
                causal = str(info.get("id", "")).endswith("_online")
                note = (
                    f"{info.get('name', self.backend_combo.currentText())} runs in an isolated "
                    "model worker. "
                    + ("Causal inference retains past state without future video frames. " if causal
                       else "Offline inference can use future video frames. ")
                    + "The same 16 "
                    "investigator-mapped holder endpoints initialize the model; later coordinates "
                    "are visibility-gated model predictions, not direct observations or ground truth."
                )
            elif str(info.get("id", "")) == "tapnext" and bool(info.get("available", False)):
                note = (
                    "TAPNext++ runs recurrently, one video frame at a time, in an isolated "
                    "PyTorch/CUDA process. Its state is reset for every tracking run and the full "
                    "recording is never placed in GPU memory. Pause, drag only "
                    "the observed holder edges, Add/update reviewed keyframe, repeat at as many "
                    "frames as needed, then Retrack with corrections once. All reviewed frames "
                    "within the selected range are honored. Processing mode selects forward/backward "
                    "checks or independent forward-only holder restarts. Forward-only has no reverse "
                    "agreement check and does not imply equal accuracy. The original baseline is "
                    "retained; missing observations remain gaps."
                )
            elif str(info.get("id", "")) in {"tapnext_base", "bootstapnext"} and bool(
                info.get("available", False)
            ):
                name = "TAPNext" if info.get("id") == "tapnext_base" else "BootsTAPNext"
                note = (
                    f"{name} Online / causal uses its own checkpoint and past recurrent state; "
                    "it is not an alias for TAPNext++. The same 16 initially mapped endpoints "
                    "are visibility-gated model predictions, not ground truth. "
                    "Runtime default and 256 × 256 are supported; 512 is unavailable for this variant. "
                    "Reviewed-keyframe correction/retracking remains exclusive to TAPNext++."
                )
            elif str(info.get("id", "")) == "cotracker3" and bool(info.get("available", False)):
                note = (
                    "CoTracker3 online receives all 16 endpoint identities jointly in an isolated "
                    "worker. Upstream code and weights are CC-BY-NC-4.0 and are enabled here only "
                    "for non-commercial research; predictions are not independent ground truth."
                )
            self.backend_note.setText(note)
        backend_id = str(info.get("id", ""))
        if hasattr(self, "use_temporal_smoothing_checkbox"):
            previous_backend = self._active_backend_id_for_smoothing
            if previous_backend in _LEGACY_SMOOTHING_BACKEND_IDS:
                self._smoothing_selection_by_backend[previous_backend] = (
                    self.use_temporal_smoothing_checkbox.isChecked()
                )
            self._active_backend_id_for_smoothing = backend_id
            if backend_id in _LEGACY_SMOOTHING_BACKEND_IDS:
                self.use_temporal_smoothing_checkbox.blockSignals(True)
                self.use_temporal_smoothing_checkbox.setChecked(
                    bool(self._smoothing_selection_by_backend.get(backend_id, False))
                )
                self.use_temporal_smoothing_checkbox.blockSignals(False)
        klt_selected = backend_id in _REVIEWED_KLT_BACKEND_IDS
        reviewed_klt_selected = backend_id in _REVIEWED_KEYFRAME_BACKEND_IDS
        later_reviewed_keyframe = self._has_later_reviewed_klt_keyframe()
        for name in (
            "patch_feature_spin",
            "patch_depth_spin",
            "dense_edge_refinement_checkbox",
        ):
            if hasattr(self, name):
                getattr(self, name).setEnabled(klt_selected)
        if hasattr(self, "reference_lock_checkbox"):
            self.reference_lock_checkbox.setEnabled(backend_id == "klt" and not later_reviewed_keyframe)
        if hasattr(self, "reference_interval_spin"):
            self.reference_interval_spin.setEnabled(
                backend_id == "klt"
                and not later_reviewed_keyframe
                and self.reference_lock_checkbox.isChecked()
            )
        if hasattr(self, "use_temporal_smoothing_checkbox"):
            self.use_temporal_smoothing_checkbox.setEnabled(backend_id in _LEGACY_SMOOTHING_BACKEND_IDS)
        if hasattr(self, "multipass_representation_combo"):
            self.multipass_representation_combo.setEnabled(backend_id == _OFFLINE_MULTIPASS_BACKEND_ID)
        for name in ("add_keyframe_button", "remove_keyframe_button"):
            if hasattr(self, name):
                getattr(self, name).setEnabled(reviewed_klt_selected)
        self._refresh_keyframe_status()
        self._preprocessing_changed()
        if backend_id == "tapnext":
            from .video_tracking_history import activate

            activate(self, latest=True)

    def _advanced_klt_selected(self) -> bool:
        return str((self.backend_combo.currentData() or {}).get("id", "")) == "advanced_klt"

    def _offline_multipass_selected(self) -> bool:
        return str((self.backend_combo.currentData() or {}).get("id", "")) == _OFFLINE_MULTIPASS_BACKEND_ID

    def _reviewed_klt_selected(self) -> bool:
        return str((self.backend_combo.currentData() or {}).get("id", "")) in _REVIEWED_KLT_BACKEND_IDS

    def _reviewed_keyframes_selected(self) -> bool:
        return str((self.backend_combo.currentData() or {}).get("id", "")) in _REVIEWED_KEYFRAME_BACKEND_IDS

    def _selected_klt_label(self) -> str:
        if str((self.backend_combo.currentData() or {}).get("id", "")) == "tapnext":
            return "TAPNext++"
        if self._offline_multipass_selected():
            return "Offline Multipass KLT/ECC"
        return "Advanced KLT" if self._advanced_klt_selected() else "Enhanced KLT"

    def _has_later_reviewed_klt_keyframe(self) -> bool:
        return any(
            int(frame) != self._annotation_frame_index
            and any(
                bool(entry.get("visible", False)) and bool(entry.get("reviewed_keyframe", False))
                for entry in entries.values()
            )
            for frame, entries in self._corrections.items()
        )

    def _refresh_keyframe_status(self) -> None:
        if not hasattr(self, "keyframe_status"):
            return
        if not self._reviewed_keyframes_selected():
            self.keyframe_status.setText(
                "This backend supports the initial mapping only; later reviewed-keyframe "
                "retracking is unavailable."
            )
            return
        reviewed: dict[int, int] = {}
        for frame, entries in self._corrections.items():
            if frame == self._annotation_frame_index:
                continue
            count = sum(
                1
                for entry in entries.values()
                if bool(entry.get("visible", False)) and bool(entry.get("reviewed_keyframe", False))
            )
            if count:
                reviewed[int(frame)] = count
        if not reviewed:
            self.keyframe_status.setText(
                f"{self._selected_klt_label()} keyframes: initial reviewed frame only."
            )
            return
        summary = " · ".join(f"frame {frame}: {count}/8 holders" for frame, count in sorted(reviewed.items()))
        self.keyframe_status.setText(f"Reviewed {self._selected_klt_label()} keyframes · {summary}")

    @Slot()
    def _store_reviewed_keyframe(self) -> None:
        self.store_reviewed_keyframe_at(self._frame_index)

    def record_review_edge(self, frame_index, sensor_id, lower, upper):
        """Shared Video/3D draft writer; never moves the playhead or changes frozen tracks."""
        from cervical_imu_lab.video.models import HolderEdge

        if (not self._reviewed_keyframes_selected() or self._active_worker is not None
                or self._tapnext_baseline_selected() or self._validation_annotation_mode
                or self._annotation_frame_index is None or frame_index <= self._annotation_frame_index):
            return False
        edge = HolderEdge(sensor_id, lower, upper, frame_index=frame_index)
        if frame_index >= len(self._timestamps) or not np.isfinite(edge.endpoints_xy).all():
            return False
        self._corrections.setdefault(frame_index, {})[sensor_id] = {
            "lower_xy": edge.endpoints_xy[0].tolist(), "upper_xy": edge.endpoints_xy[1].tolist(),
            "source": "investigator_manual_keyframe_draft", "visible": True, "reviewed_keyframe": False,
        }
        if self._frame_index == frame_index:
            self.canvas.set_holder_visible(sensor_id, True)
            self.canvas.set_observation_provenance(sensor_id, "investigator_manual_keyframe_draft")
            self._refresh_centers()
            self._refresh_annotation_table()
        self._refresh_keyframe_status()
        self._update_action_state()
        self.annotationSessionChanged.emit()
        return True

    def store_reviewed_keyframe_at(self, frame_index):
        if (not self._reviewed_keyframes_selected()
                or (self._tracking_result is None and not hasattr(self, "shared_video_registry"))
                or self._tapnext_baseline_selected() or self._validation_annotation_mode
                or self._active_worker is not None):
            return
        if frame_index == self._annotation_frame_index:
            self.keyframe_status.setText("The initial annotation is already the mandatory reviewed keyframe.")
            return
        frame_entries = self._corrections.get(frame_index, {})
        drafts = {
            sensor_id: entry
            for sensor_id, entry in frame_entries.items()
            if bool(entry.get("visible", False))
            and str(entry.get("source", "")) == "investigator_manual_keyframe_draft"
        }
        if not drafts:
            self.keyframe_status.setText(
                "No manually corrected draft at this frame. Drag the observed holder edge first."
            )
            return
        for sensor_id, entry in drafts.items():
            entry["source"] = "investigator_reviewed_keyframe"
            entry["reviewed_keyframe"] = True
            if self._frame_index == frame_index:
                self.canvas.set_observation_provenance(sensor_id, entry["source"])
        self._refresh_annotation_table()
        self._refresh_keyframe_status()
        self._update_action_state()
        self.annotationSessionChanged.emit()
        self.statusMessage.emit(
            f"Stored reviewed {self._selected_klt_label()} keyframe {frame_index} for "
            f"{len(drafts)}/8 manually corrected holders"
        )

    @Slot()
    def _remove_reviewed_keyframe(self) -> None:
        if (not self._reviewed_keyframes_selected() or self._frame_index == self._annotation_frame_index
                or self._tapnext_baseline_selected() or self._validation_annotation_mode):
            return
        removed = self._corrections.pop(self._frame_index, None)
        self._refresh_keyframe_status()
        self._update_action_state()
        if removed is not None:
            self.show_frame(self._frame_index)
            self.annotationSessionChanged.emit()
            self.statusMessage.emit(
                f"Removed reviewed {self._selected_klt_label()} keyframe {self._frame_index}"
            )

    def _analysis_tracking_result(self) -> object | None:
        if self._tapnext_baseline_selected():
            from cervical_imu_lab.video.backends.tapnext import tapnext_baseline_view

            # A checked baseline is derived once per immutable revision, not
            # re-screened on every playback frame or plot refresh.
            if getattr(self, "_baseline_view_source", None) is not self._tracking_result:
                self._baseline_view_cache = tapnext_baseline_view(self._tracking_result)
                self._baseline_view_source = self._tracking_result
            return self._baseline_view_cache
        bundle = self._offline_multipass_result
        if bundle is not None:
            requested = str(self.multipass_representation_combo.currentData() or "fused")
            try:
                return bundle.representation(requested)
            except (AttributeError, KeyError, TypeError, ValueError):
                try:
                    return bundle.representation("fused")
                except (AttributeError, KeyError, TypeError, ValueError):
                    pass
        result = self._tracking_result
        if (
            result is not None
            and str(getattr(result, "backend_id", "")) in _LEGACY_SMOOTHING_BACKEND_IDS
            and self.use_temporal_smoothing_checkbox.isChecked()
            and bool(getattr(result, "has_temporal_smoothing", False))
        ):
            try:
                return result.temporally_smoothed_view()
            except (AttributeError, TypeError, ValueError):
                return result
        return result

    def _tapnext_has_corrections(self) -> bool:
        return bool(
            self._tracking_result is not None
            and getattr(self._tracking_result, "backend_id", "") == "tapnext"
            and getattr(self._tracking_result, "metadata", {}).get("tapnext_baseline_result")
        )

    def _tapnext_baseline_selected(self) -> bool:
        return bool(
            self._tapnext_has_corrections()
            and hasattr(self, "tapnext_representation_combo")
            and self.tapnext_representation_combo.currentData() == "baseline"
        )

    @Slot(int)
    def _tapnext_representation_changed(self, _index: int) -> None:
        if not self._tapnext_has_corrections():
            return
        self._tracking_representation_changed(True)
        self._refresh_quality_plot()
        self._update_action_state()

    def _model3d_build_blockers(self) -> tuple[str, ...]:
        blockers: list[str] = []
        if self._reader is None or self._video_sha256 is None:
            blockers.append("open the hash-bound source video")
        if self._model3d_tracking_result() is None:
            blockers.append("complete holder-edge tracking")
        registration = self._model3d_registration_payload()
        if registration.get("step_path") is None:
            blockers.append("register and prepare Holder.STEP")
        elif registration.get("review_state") != "reviewed":
            blockers.append("mark the CAD registration reviewed")
        if self._validation_annotation_mode:
            blockers.append("leave blinded validation-annotation mode")
        if self._active_model3d_worker is not None:
            blockers.append("wait for the current STEP/model operation")
        return tuple(blockers)

    def _refresh_model3d_build_action(self) -> tuple[str, ...]:
        blockers = self._model3d_build_blockers()
        self.build_model3d_sidecar_button.setEnabled(not blockers)
        if blockers:
            self.build_model3d_sidecar_button.setToolTip(
                "Build unavailable until: " + "; ".join(blockers) + "."
            )
        else:
            self.build_model3d_sidecar_button.setToolTip(
                "Ready: build the offline pose and overlap sidecars from the completed tracking "
                "result. The operation cannot modify video, tracking or IMU data."
            )
        return blockers

    def _video_representation_id(self) -> str:
        if self._tapnext_has_corrections():
            return "tapnext_baseline" if self._tapnext_baseline_selected() else "tapnext_corrected"
        if self._offline_multipass_result is not None:
            requested = str(self.multipass_representation_combo.currentData() or "fused")
            return f"offline_multipass_{requested}"
        result = self._tracking_result
        if (
            result is not None
            and str(getattr(result, "backend_id", "")) in _LEGACY_SMOOTHING_BACKEND_IDS
            and self.use_temporal_smoothing_checkbox.isChecked()
            and bool(getattr(result, "has_temporal_smoothing", False))
        ):
            return "temporally_smoothed_derived"
        return "raw_observations"

    def _video_representation_label(self) -> str:
        if self._tapnext_has_corrections():
            return str(self.tapnext_representation_combo.currentText()).lower()
        if self._offline_multipass_result is not None:
            return str(self.multipass_representation_combo.currentText()).lower()
        return (
            "derived temporal smoothing"
            if self._video_representation_id() == "temporally_smoothed_derived"
            else "raw observations"
        )

    @Slot(bool)
    def _smoothing_selection_changed(self, enabled: bool) -> None:
        backend_id = str((self.backend_combo.currentData() or {}).get("id", ""))
        if backend_id in _LEGACY_SMOOTHING_BACKEND_IDS:
            self._smoothing_selection_by_backend[backend_id] = bool(enabled)
        self._tracking_representation_changed(enabled)

    @Slot(int)
    def _multipass_representation_changed(self, _index: int) -> None:
        if self._offline_multipass_result is None:
            return
        self._tracking_representation_changed(True)

    @Slot(bool)
    def _tracking_representation_changed(self, enabled: bool) -> None:
        if self._tracking_result is None:
            return
        self.show_frame(self._frame_index)
        self._refresh_comparison()
        representation = self._video_representation_label()
        self.statusMessage.emit(
            (f"Video display and visibility use {representation}; IMU comparisons retain their RUN-bound source"
             if hasattr(self, "shared_video_registry") else
             f"Display/comparison uses {representation}; exports retain raw data")
        )

    @Slot()
    def _update_action_state(self, *_args: object) -> None:
        if not hasattr(self, "track_button"):
            return
        from cervical_imu_lab.loading_diagnostics import loading_stage
        from .video_tracking_history import refresh_status

        with loading_stage("Video actions tracking history status", nested_only=True, observe=False):
            refresh_status(self)
        if hasattr(self, "shared_video_registry") and self._active_worker is None:
            from .shared_video_controller import tracking_seed
            from .video_tracking_scope import update_range_style

            with loading_stage("Video actions shared tracking seed", nested_only=True, observe=False):
                _seed, _stop, self._shared_seed_reason = tracking_seed(self)
                update_range_style(self)
        backend_info = self.backend_combo.currentData() or {}
        available = bool(backend_info.get("available", False))
        backend_id = str(backend_info.get("id", ""))
        from .video_tracking_input import refresh as refresh_tracking_input

        with loading_stage("Video actions tracking input controls", nested_only=True, observe=False):
            refresh_tracking_input(self)
        with loading_stage("Video actions automatic execution plan", nested_only=True, observe=False):
            execution_block = self._automatic_execution_plan()["blocked_reason"]
        reviewed_klt_selected = backend_id in _REVIEWED_KEYFRAME_BACKEND_IDS
        later_reviewed_keyframe = self._has_later_reviewed_klt_keyframe()
        mapped_count = (
            len(self._initial_tracking_edges())
            if reviewed_klt_selected and self._annotation_frame_index is not None
            else len(self.canvas.completed_sensor_ids())
        )
        complete = mapped_count == len(SENSOR_IDS)
        has_video = self._reader is not None
        scientific_video = (
            has_video and "opencv" not in str(getattr(self._reader.metadata, "backend", "")).lower()
        )
        valid_range = self.stop_frame_spin.value() > self.start_frame_spin.value()
        matches_reference = self._annotation_frame_index == self.start_frame_spin.value()
        if hasattr(self, "shared_video_registry"):
            matches_reference = bool(self._initial_tracking_edges())
            valid_range = valid_range and not getattr(self, "_tracking_scope_error", "")
        draft_frames = sorted({int(frame)
            for frame, entries in self._corrections.items()
            if (self._annotation_frame_index if hasattr(self, "shared_video_registry")
                and self._annotation_frame_index is not None else self.start_frame_spin.value())
            < int(frame) <= self.stop_frame_spin.value()
            for entry in entries.values()
            if str(entry.get("source", "")) == "investigator_manual_keyframe_draft"
            and not bool(entry.get("reviewed_keyframe", False))})
        unreviewed_keyframe_draft = bool(draft_frames)
        tapnext_corrections_active = bool(backend_id == "tapnext" and self._reviewed_tracking_keyframes())
        baseline_review = self._tapnext_baseline_selected()
        self.track_button.setText(
            "Retrack with corrections" if tapnext_corrections_active else "Track holder edges"
        )
        tracking_running = self._active_worker is not None
        model_running = self._active_model3d_worker is not None
        running = tracking_running or model_running
        validation_mode = bool(self._validation_annotation_mode)
        self.load_library_tracking_button.setEnabled(has_video and not running and not validation_mode)
        self.plausibility_settings_button.setEnabled(not running and not validation_mode)
        self.check_predictions_button.setEnabled(
            has_video and not running and not validation_mode
            and self._tracking_result is not None
            and self._tracking_result.backend_id == "tapnext"
            and not self._tapnext_baseline_selected()
        )
        for control in (self.crop_start_input, self.crop_end_input,
                        self.confirm_crop_button, self.reset_crop_button):
            control.setEnabled(has_video and not running and not validation_mode)
        self.jump_frame_input.setEnabled(has_video and not validation_mode)
        self.jump_frame_button.setEnabled(has_video and not validation_mode)
        dual_review = bool(
            (
                hasattr(self, "ab_review_checkbox")
                and self.ab_review_checkbox.isChecked()
                and self._selected_ab_result() is not None
            )
            or (
                hasattr(self, "model3d_review_checkbox")
                and self.model3d_review_checkbox.isChecked()
                and self._model3d_context_available
            )
        )
        for control in (
            self.source_combo,
            self.open_video_button,
            self.trial_combo,
            self.profile_name,
            self.edge_height_mm,
            self.offset_parallel_mm,
            self.offset_normal_mm,
            self.holder_pitch_mm,
            self.facing_combo,
            self.camera_anterior_sign,
            self.endpoint_sigma_px,
            self.edge_height_sigma_mm,
            self.offset_parallel_sigma_mm,
            self.offset_normal_sigma_mm,
            self.holder_symmetry_combo,
            self.geometry_verified,
            self.reference_posture,
            self.holder_table,
            self.reference_frame_button,
            self.clear_annotations_button,
            self.snap_edge_button,
            self.load_session_button,
            self.backend_combo,
            self.tracking_trial_selector,
            self.start_frame_spin,
            self.stop_frame_spin,
            self.patch_feature_spin,
            self.patch_depth_spin,
            self.reference_lock_checkbox,
            self.reference_interval_spin,
            self.dense_edge_refinement_checkbox,
            self.use_temporal_smoothing_checkbox,
            self.multipass_representation_combo,
            self.tapnext_representation_combo,
            self.add_keyframe_button,
            self.remove_keyframe_button,
            self.draw_roi_button,
            self.clear_roi_button,
            self.roi_lock_checkbox,
            self.roi_padding_spin,
            self.roi_fail_safe_checkbox,
            self.stationary_margin_spin,
            self.preprocessing_profile_combo,
            self.preview_representation_combo,
            self.preview_scope_combo,
            self.processing_mode_status,
            self.correction_mode_combo,
            self.preprocessing_scale_combo,
            self.model_input_resolution_combo,
            self.geometry_assistance_checkbox,
            self.prepared_cache_checkbox,
            self.pass_cache_checkbox,
            self.custom_preprocessing_checkbox,
            self.clahe_clip_spin,
            self.clahe_tile_spin,
            self.denoise_sigma_spin,
            self.allow_learned_deviation_checkbox,
            self.ab_profile_a_combo,
            self.ab_profile_b_combo,
            self.ab_model_input_resolution_a_combo,
            self.ab_model_input_resolution_b_combo,
            self.ab_spatial_mode_combo,
            self.clear_prepared_cache_button,
        ):
            control.setEnabled(not running)
        for control in (*self.marker_spins.values(), *self.marker_buttons):
            control.setEnabled(has_video and not running)
        from cervical_imu_lab.video.preprocessing import MODEL_INPUT_RESOLUTIONS_BY_BACKEND

        for combo in (self.model_input_resolution_combo, self.ab_model_input_resolution_a_combo,
                      self.ab_model_input_resolution_b_combo):
            for resolution in (256, 512):
                item = combo.model().item(combo.findData(resolution))
                supported = resolution in MODEL_INPUT_RESOLUTIONS_BY_BACKEND.get(backend_id, ())
                item.setEnabled(supported)
                item.setToolTip(
                    "" if supported else (
                        "This model variant supports Runtime default or 256 × 256 only; "
                        "no supported 512 checkpoint is configured."
                        if backend_id in {"tapnext_base", "bootstapnext"} else
                        "This backend uses its native runtime input contract; select Runtime default."
                    )
                )
        self.draw_roi_button.setEnabled(has_video and not self.roi_lock_checkbox.isChecked() and not running)
        klt_selected = backend_id in _REVIEWED_KLT_BACKEND_IDS
        self.patch_feature_spin.setEnabled(klt_selected and not running)
        self.patch_depth_spin.setEnabled(klt_selected and not running)
        self.reference_lock_checkbox.setEnabled(
            backend_id == "klt" and not later_reviewed_keyframe and not running
        )
        self.reference_interval_spin.setEnabled(
            backend_id == "klt"
            and not later_reviewed_keyframe
            and self.reference_lock_checkbox.isChecked()
            and not running
        )
        if backend_id == "klt" and later_reviewed_keyframe:
            self.reference_lock_checkbox.setToolTip(
                "A later reviewed keyframe is active. Enhanced KLT now uses keyframe-bounded "
                "forward/backward fusion, so immutable-first-frame correction is not applied."
            )
        else:
            self.reference_lock_checkbox.setToolTip(
                "Periodically test a bounded direct reference-to-current alignment to limit "
                "cumulative frame-to-frame drift."
            )
        self.dense_edge_refinement_checkbox.setEnabled(klt_selected and not running)
        self.use_temporal_smoothing_checkbox.setEnabled(
            backend_id in _LEGACY_SMOOTHING_BACKEND_IDS and not running
        )
        self.multipass_representation_combo.setEnabled(
            backend_id == _OFFLINE_MULTIPASS_BACKEND_ID and not running
        )
        self.tapnext_representation_combo.setEnabled(self._tapnext_has_corrections() and not running)
        keyframe_frame = self._frame_index != self._annotation_frame_index
        self.add_keyframe_button.setEnabled(
            reviewed_klt_selected and (self._tracking_result is not None
                                      or hasattr(self, "shared_video_registry")) and keyframe_frame
            and not running and not baseline_review and not validation_mode and not dual_review
        )
        self.remove_keyframe_button.setEnabled(
            reviewed_klt_selected
            and keyframe_frame
            and self._frame_index in self._corrections
            and not running
            and not baseline_review and not validation_mode and not dual_review
        )
        self.canvas.set_editable(not running and not dual_review and not baseline_review)
        if baseline_review:
            for control in (self.reference_frame_button, self.clear_annotations_button,
                            self.snap_edge_button, self.holder_table):
                control.setEnabled(False)
        if running:
            self.canvas.set_roi_drawing_enabled(False)
        blockers = [message for blocked, message in (
            (getattr(self, "_reference_edge_clicks", None) is not None,
             "Finish or cancel drawing the common reference edge."),
            (not scientific_video, "Load a timestamp-preserving video source."),
            (not self._profile_ready(), "Enter the measured holder height and confirm physical offsets."),
            (not complete, f"Map all eight holders at the initialization frame ({mapped_count}/8)."),
            (not available, str(backend_info.get("reason") or "Selected tracking backend is unavailable.")),
            (not valid_range, getattr(self, "_tracking_scope_error", "") or
             "Tracking end must follow tracking start."),
            (not matches_reference, getattr(self, "_shared_seed_reason", "") or
             "Tracking start must equal the mapped initialization frame."),
            (unreviewed_keyframe_draft,
             f"Unreviewed edits at frame(s) {', '.join(map(str, draft_frames))}. "
             "Visit each frame and Add/update reviewed keyframe, or remove its draft."),
            (bool(execution_block), execution_block),
            (baseline_review, "Select Corrected trajectory; the original TAPNext++ run is read-only."),
            (validation_mode, "Leave blinded annotation mode before retracking."),
            (dual_review, "Turn off paired A/B or Video + 3D model review before retracking."),
            (running, "A tracking or model job is already running."),
        ) if blocked]
        self.track_button.setEnabled(not blockers)
        from .video_backend_controls import refresh as refresh_backend_controls

        refresh_backend_controls(
            self, backend_id, reviewed=reviewed_klt_selected, klt=klt_selected,
            smoothing=backend_id in _LEGACY_SMOOTHING_BACKEND_IDS)
        self.reference_edge_button.setEnabled(
            has_video and not running and not validation_mode and not dual_review and not baseline_review)
        self.tracking_block_reason.setText("Retracking blocked: " + " ".join(blockers) if blockers else "")
        self.tracking_block_reason.setVisible(bool(blockers) and not running)
        self.apply_geometry_button.setEnabled(
            scientific_video
            and self._profile_ready()
            and set(self._reference_holder_edges()) == set(SENSOR_IDS)
            and hasattr(self.adapter, "use_video_geometry")
            and not validation_mode
            and not dual_review
            and not running
        )
        self.export_video_button.setEnabled(
            scientific_video
            and self._tracking_result is not None
            and not baseline_review
            and not validation_mode
            and not dual_review
            and not running
        )
        self.ab_result_combo.setEnabled(bool(self._ab_results) and not running)
        self.ab_review_checkbox.setEnabled(bool(self._ab_results) and not running)
        self.model3d_review_checkbox.setEnabled(
            self._model3d_context_available and not running and not validation_mode
        )
        self.prepare_model3d_button.setEnabled(not running and not validation_mode)
        with loading_stage("Video actions model build availability", nested_only=True, observe=False):
            self._refresh_model3d_build_action()
        self.load_model3d_sidecar_button.setEnabled(has_video and not running and not validation_mode)
        self.play_button.setEnabled(has_video)
        self.fit_button.setEnabled(has_video)
        self.seek_trial_button.setEnabled(has_video and bool(self.trial_combo.currentData()) and not running)
        if not has_video:
            self._set_alignment_status(False, "Open the trial's video to use its shared alignment.")
        self.estimate_sync_button.setEnabled(
            self._tracking_result is not None and self._imu_result is not None
        )
        self.restore_workbook_button.setEnabled(
            hasattr(self.adapter, "reset_geometry_provider") and not running
        )
        try:
            temporal_complete = self._temporal_selection() is not None if has_video else False
        except (ImportError, TypeError, ValueError):
            temporal_complete = False
        self.propose_neutral_button.setEnabled(
            self._tracking_result is not None and temporal_complete and not validation_mode and not running
        )
        candidate_selected = bool(self._neutral_candidates)
        self.confirm_neutral_button.setEnabled(candidate_selected and not running)
        self.reject_neutral_button.setEnabled(candidate_selected and not running)
        self.run_ab_button.setEnabled(
            scientific_video
            and self._tracking_result is not None
            and self._profile_ready()
            and complete
            and valid_range
            and matches_reference
            and available
            and not unreviewed_keyframe_draft
            and not execution_block
            and not baseline_review
            and not validation_mode
            and not running
        )
        from .video_tracking_input import selected_profiles

        custom_allowed = bool(selected_profiles(self) & {
            "classical_clahe",
            "classical_denoise_clahe",
            "classical_gradient",
        })
        self.custom_preprocessing_checkbox.setEnabled(custom_allowed and not running)
        custom_active = custom_allowed and self.custom_preprocessing_checkbox.isChecked()
        for control in (self.clahe_clip_spin, self.clahe_tile_spin, self.denoise_sigma_spin):
            control.setEnabled(custom_active and not running)

        self.validation_mode_checkbox.setEnabled(scientific_video and not running)
        for control in (
            self.validation_reviewer_edit,
            self.validation_session_edit,
            self.validation_repeat_spin,
            self.validation_stratum_combo,
            self.save_validation_frame_button,
            self.clear_validation_frame_button,
        ):
            control.setEnabled(validation_mode and not running)
        if validation_mode:
            # Keep source identity, tracker setup, preprocessing and temporal-analysis state
            # frozen while a held-out frame is being reviewed. Frame navigation and the
            # holder table remain available for blinded mapping.
            for control in (
                self.source_combo,
                self.open_video_button,
                self.trial_combo,
                self.reference_frame_button,
                self.clear_annotations_button,
                self.snap_edge_button,
                self.load_session_button,
                self.backend_combo,
                self.start_frame_spin,
                self.stop_frame_spin,
                self.preprocessing_profile_combo,
                self.preview_representation_combo,
                self.preview_scope_combo,
                self.processing_mode_status,
                self.correction_mode_combo,
                self.preprocessing_scale_combo,
                self.model_input_resolution_combo,
                self.ab_model_input_resolution_a_combo,
                self.ab_model_input_resolution_b_combo,
                self.geometry_assistance_checkbox,
            ):
                control.setEnabled(False)

        if not scientific_video:
            self.track_button.setToolTip(
                "Scientific tracking requires a timestamp-preserving PyAV video reader."
            )
        elif not self._profile_ready():
            self.track_button.setToolTip("Enter the measured holder height and confirm all physical offsets.")
        elif getattr(self, "_tracking_scope_error", ""):
            self.track_button.setToolTip(self._tracking_scope_error)
        elif getattr(self, "_shared_seed_reason", ""):
            self.track_button.setToolTip(self._shared_seed_reason)
        elif not complete:
            self.track_button.setToolTip(f"Map all eight holders: {mapped_count}/8.")
        elif not matches_reference:
            self.track_button.setToolTip(getattr(self, "_shared_seed_reason", "") or
                                         "Tracking start must equal the investigator-mapped reference frame.")
        elif unreviewed_keyframe_draft:
            self.track_button.setToolTip(
                "A manual keyframe draft is pending. Inspect it and click Add/update reviewed "
                "keyframe, or remove the draft, before tracking."
            )
        elif execution_block:
            self.track_button.setToolTip(execution_block)
        elif baseline_review:
            self.track_button.setToolTip(
                "The original TAPNext++ run is read-only. Select Corrected trajectory to edit or retrack."
            )
        elif tapnext_corrections_active:
            self.track_button.setToolTip(
                "Retrack reviewed holder intervals using the selected correction mode. Raw baseline "
                "and passes are retained; missing observations remain gaps."
            )
        elif not available:
            self.track_button.setToolTip(str((self.backend_combo.currentData() or {}).get("reason", "")))
        else:
            self.track_button.setToolTip(
                "Track each visible holder as a robust rigid patch through the selected frame range."
            )
        if self.track_button.isEnabled() and hasattr(self, "shared_video_registry"):
            self.track_button.setToolTip(self.tracking_scope_note.text())
        elif blockers:
            self.track_button.setToolTip(" ".join(blockers))

        self.apply_geometry_button.setToolTip("Choose computational geometry only in Processing.")

    def start_tracking(self) -> bool:
        """Surface launch errors from a Qt click instead of losing them to stderr."""
        try:
            return self._start_tracking()
        except Exception as exc:
            import traceback

            self._active_worker = None
            self.cancel_tracking_button.setEnabled(False)
            self._tracking_failed(str(exc), traceback.format_exc())
            self._update_action_state()
            return False

    def _start_tracking(self) -> bool:
        if not self.track_button.isEnabled() or self._video_path is None:
            self.statusMessage.emit(self.tracking_block_reason.text() or "Load video before tracking.")
            return False
        self.pause_playback()
        self._cancel_event = Event()
        info = self.backend_combo.currentData() or {}
        tracking_config = self._tracking_config_for_prepared_input()
        initial_edges = self._initial_tracking_edges()
        if len(initial_edges) != len(SENSOR_IDS):
            self.tracking_status.setText(
                "Tracking cannot start: the declared initial reviewed frame no longer contains "
                "all eight holder identities."
            )
            return False
        backend_id = str(info.get("id", "klt"))
        try:
            preprocessing_config = self._preprocessing_config()
            preprocessing_config.validate_backend(backend_id)
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            self.tracking_status.setText(f"Tracking input configuration rejected: {exc}")
            return False
        profile = self.effective_holder_profile()
        worker = _TrackingWorker(
            path=self._video_path,
            edges=initial_edges,
            profile=profile,
            backend_id=backend_id,
            start_frame=initial_edges[0].frame_index,
            stop_frame=self.stop_frame_spin.value(),
            cancel_event=self._cancel_event,
            tracking_config=tracking_config,
            reviewed_keyframes=self._reviewed_tracking_keyframes(),
            preprocessing_config=preprocessing_config,
            use_prepared_cache=self.prepared_cache_checkbox.isChecked(),
            reuse_pass_cache=self.pass_cache_checkbox.isChecked(),
            processing_mode=str(preprocessing_config.mode.value),
            tapnext_correction_mode=str(self.correction_mode_combo.currentData()),
            sensor_center_offset_applied=self.geometry_assistance_checkbox.isChecked(),
            plausibility_configuration=self._plausibility_configuration,
        )
        worker.signals.progress.connect(self._tracking_progress_changed)
        if backend_id == "tapnext":
            from .video_tracking_history import inputs, migrate

            migrate(self)
            worker.tracking_revision_inputs = inputs(self)
        if hasattr(self, "shared_video_registry"):
            from .shared_video_controller import geometry_snapshot
            from .video_tracking_scope import capture_scope

            worker.shared_initial_geometry = geometry_snapshot(self)
            worker.shared_tracking_scope = capture_scope(self)
        worker.signals.result.connect(self._tracking_completed)
        worker.signals.failed.connect(self._tracking_failed)
        worker.signals.finished.connect(self._tracking_finished)
        self._active_worker = worker
        self.tracking_progress.setRange(0, 100)
        self.tracking_progress.setValue(0)
        self.tracking_progress.setVisible(True)
        self.cancel_tracking_button.setEnabled(True)
        self.tracking_status.setText(
            "Offline Multipass KLT/ECC: sizing holders, forward/reverse passes, quality gating and fusion…"
            if backend_id == _OFFLINE_MULTIPASS_BACKEND_ID
            else (
                "Advanced KLT: masked ECC and reviewed bidirectional segments…"
                if backend_id == "advanced_klt"
                else (
                    "Enhanced KLT: rigid-patch tracking with reviewed bidirectional bounds…"
                    if backend_id == "klt"
                    else (
                        "Running the isolated learned point tracker on 16 labelled holder endpoints…"
                        if backend_id in NEURAL_BACKENDS
                        else "Tracking eight individually identified rigid holder patches…"
                    )
                )
            )
        )
        self._update_action_state()
        self._pool.start(worker)
        self.statusMessage.emit("Holder-edge tracking started in a background worker")
        return True

    def cancel_tracking(self) -> None:
        self._cancel_event.set()
        self.tracking_status.setText("Cancellation requested; waiting for tracker checkpoint.")

    @Slot(int, str)
    def _tracking_progress_changed(self, percentage: int, message: str) -> None:
        if self._cancel_event.is_set():
            return
        if percentage < 0:
            self.tracking_progress.setRange(0, 0)
        else:
            self.tracking_progress.setRange(0, 100)
            self.tracking_progress.setValue(max(0, min(99, percentage)))
        self.tracking_status.setText(message)

    @Slot(object)
    def _tracking_completed(self, result: object) -> None:
        if self._cancel_event.is_set():
            return
        self._tracking_progress_changed(-1, "Finalizing tracking results…")
        previous_state = (
            self._tracking_result,
            self._geometry_assisted_tracking,
            self._offline_multipass_result,
            dict(self._tracking_results_by_backend),
            self._cross_backend_review_candidates,
            list(self._tapnext_result_revisions),
        )
        previous_restoring = getattr(self, "_restoring_shared_evidence", False)
        installed = False
        try:
            from .video_tracking_history import append, stamp

            snapshot = getattr(self._active_worker, "tracking_revision_inputs", None)
            if snapshot is not None:
                result = stamp(result, snapshot)
            # Finalization must succeed before publishing a revision to consumers.
            self._restoring_shared_evidence = True
            installed = self._install_tracking_result(result)
            if installed and snapshot is not None:
                append(self, result)
        except Exception as exc:
            installed = False
            (
                self._tracking_result,
                self._geometry_assisted_tracking,
                self._offline_multipass_result,
                self._tracking_results_by_backend,
                self._cross_backend_review_candidates,
                self._tapnext_result_revisions,
            ) = previous_state
            details = traceback.format_exc()
            # Restore the previous overlays where possible, without hiding the
            # original finalization failure if the renderer itself is broken.
            try:
                self._refresh_quality_plot()
                self.show_frame(self._frame_index)
                self._refresh_comparison()
            except Exception:
                details += "\nPrevious-result display refresh also failed:\n" + traceback.format_exc()
            self._tracking_failed(f"Result finalization failed; previous trajectory retained: {exc}", details)
        finally:
            self._restoring_shared_evidence = previous_restoring
        if installed:
            # Publish only after the revision is committed; failures in a view
            # cannot turn a completed numerical result into a failed tracking job.
            self._refresh_comparison()
            self._update_action_state()

    def _install_tracking_result(self, result: object) -> bool | None:
        worker = self._active_worker
        expected_reference = self._annotation_frame_index
        if hasattr(self, "shared_video_registry"):
            seed = self._initial_tracking_edges()
            expected_reference = seed[0].frame_index if seed else None
        if (
            worker is None
            or worker.path != self._video_path
            or worker.start_frame != expected_reference
            or result.profile != worker.profile
        ):
            self.tracking_status.setText(
                "Discarded a stale tracking result because its video, reference or geometry changed."
            )
            return
        previous = self._tracking_result
        if (previous is not None and worker.start_frame > int(previous.frame_indices[0])
                and not hasattr(self, "shared_video_registry")):
            if worker.backend_id in {_OFFLINE_MULTIPASS_BACKEND_ID, "tapnext"}:
                self.tracking_status.setText(
                    "Offline correction evidence cannot be segment-spliced. Keep the original "
                    "analysis start, add the reviewed keyframe, and rerun the complete interval."
                )
                return
            try:
                from cervical_imu_lab.video.models import splice_tracking_results

                result = splice_tracking_results(
                    previous,
                    result,
                    correction_frame_index=worker.start_frame,
                    correction_metadata={
                        "source_video": str(self._video_path),
                        "investigator_reviewed_holders": self._corrections.get(worker.start_frame, {}),
                        "frame_timestamp_s": float(self._timestamps[worker.start_frame]),
                        "identity_reidentified_manually": True,
                        "unobserved_frames_filled": False,
                    },
                )
            except (ImportError, AttributeError, TypeError, ValueError) as exc:
                self.tracking_status.setText(
                    f"Correction segment rejected; original observed trajectory retained: {exc}"
                )
                return
        if worker.backend_id == "tapnext":
            previous_tapnext = self._tracking_results_by_backend.get("tapnext")
            if previous_tapnext is None and getattr(previous, "backend_id", "") == "tapnext":
                previous_tapnext = previous
            if (previous_tapnext is not None
                    and not any(item is previous_tapnext for item in self._tapnext_result_revisions)):
                self._tapnext_result_revisions.append(previous_tapnext)
        self._tracking_result = result
        self.tapnext_representation_combo.blockSignals(True)
        self.tapnext_representation_combo.setCurrentIndex(0)
        self.tapnext_representation_combo.blockSignals(False)
        self._geometry_assisted_tracking = worker.geometry_assisted_tracking
        self._offline_multipass_result = (
            worker.offline_multipass_result
            if str(getattr(result, "backend_id", "")) == _OFFLINE_MULTIPASS_BACKEND_ID
            else None
        )
        if self._offline_multipass_result is not None:
            available_representations = set(self._offline_multipass_result.available_representations())
            for index in range(self.multipass_representation_combo.count()):
                representation = str(self.multipass_representation_combo.itemData(index))
                model_item = self.multipass_representation_combo.model().item(index)
                if model_item is not None:
                    model_item.setEnabled(representation in available_representations)
            selected = str(self.multipass_representation_combo.currentData() or "fused")
            if selected not in available_representations:
                self.multipass_representation_combo.setCurrentIndex(
                    self.multipass_representation_combo.findData("fused")
                )
        backend_id_for_review = str(getattr(result, "backend_id", ""))
        scheduled: list[dict[str, object]] = []
        for other_backend, other_result in self._tracking_results_by_backend.items():
            if other_backend == backend_id_for_review:
                continue
            scheduled.extend(_tracking_disagreement_review_candidates(other_result, result))
        self._tracking_results_by_backend[backend_id_for_review] = result
        self._cross_backend_review_candidates = tuple(scheduled)
        frame_count = len(np.asarray(result.frame_indices))
        valid = np.asarray(result.valid, dtype=bool)
        availability = float(np.mean(valid)) if valid.size else 0.0
        observed = getattr(result, "endpoint_observed", None)
        sources = np.asarray(getattr(result, "observation_source", None))
        model_mask = np.isin(sources, tuple(MODEL_PREDICTION_SOURCES))
        reviewed_mask = np.isin(sources, tuple(REVIEWED_SOURCES))
        if observed is not None:
            endpoint_counts = np.sum(np.asarray(observed, dtype=bool), axis=2)
            one_endpoint_count = int(np.count_nonzero(valid & ~model_mask & (endpoint_counts == 1)))
            patch_only_count = int(np.count_nonzero(valid & ~model_mask & (endpoint_counts == 0)))
        else:
            one_endpoint_count = 0
            patch_only_count = 0
        status = (
            f"{frame_count:,} frames tracked · {availability:.1%} holder-frame availability · "
            f"{one_endpoint_count:,} one-endpoint inferences · "
            f"{patch_only_count:,} patch-consensus endpoint inferences · "
            "invalid observations remain missing"
        )
        result_backend_id = str(getattr(result, "backend_id", ""))
        if result_backend_id in NEURAL_BACKENDS or np.any(model_mask):
            status = (
                f"{frame_count:,} frames tracked · {availability:.1%} holder-frame availability · "
                f"{int(np.count_nonzero(valid & model_mask)):,} model predictions · "
                f"{int(np.count_nonzero(valid & reviewed_mask)):,} manually reviewed holder-frames · "
                "invalid results remain missing; visibility and confidence are separate from provenance"
            )
        if result_backend_id == "tapnext" and self._tapnext_has_corrections():
            forward_only = result.metadata.get("tapnext_corrections", {}).get(
                "correction_mode") == "forward_only"
            status = (
                f"{frame_count:,} frames retracked · {availability:.1%} holder-frame availability · "
                "TAPNext++ reviewed anchors exact; other coordinates remain model predictions · "
                "original run + correction passes retained · "
                + ("forward-only; no reverse agreement check; occlusions remain missing"
                   if forward_only else "directional disagreement/occlusion → missing")
            )
        if result.metadata.get("plausibility_check"):
            status += (f" · {result.metadata['plausibility_check']['rejected_count']:,} "
                       "plausibility rejections need review (excluded from calculations)")
        if result_backend_id == _OFFLINE_MULTIPASS_BACKEND_ID:
            metadata = (
                getattr(self._offline_multipass_result, "metadata", {})
                if self._offline_multipass_result is not None
                else getattr(result, "metadata", {})
            )
            fusion = dict(metadata.get("fusion", {}))
            quality = dict(metadata.get("quality_summary", {}))
            hypotheses = metadata.get("reacquisition_hypotheses", {})
            status += (
                " · forward/reverse/fused retained"
                f" · {int(fusion.get('rejected_directional_disagreement', 0)):,} "
                "directional disagreements → missing"
                f" · {int(quality.get('review_required_count', 0)):,} review requests"
                f" · top-K/null={'retained' if hypotheses else 'none generated'}"
                " · smoothing remains a labelled derived representation"
            )
        elif result_backend_id in _LEGACY_SMOOTHING_BACKEND_IDS:
            metadata = getattr(result, "metadata", {})
            ecc = metadata.get("ecc_refinement", {})
            attempts = accepted = 0
            for direction in ("forward", "backward"):
                for counters in ecc.get(direction, {}).values():
                    attempts += int(counters.get("attempts", 0))
                    accepted += int(counters.get("accepted", 0))
            keyframes = metadata.get("reviewed_keyframes", {})
            fusion = metadata.get("bidirectional_fusion", {})
            status += (
                (
                    f" · ECC {accepted:,}/{attempts:,} accepted"
                    if result_backend_id == "advanced_klt"
                    else " · ECC disabled"
                )
                + f" · {len(keyframes):,} reviewed frame(s)"
                f" · {int(fusion.get('bounded_fusions', 0)):,} bounded fusions"
                " · raw + smoothed retained separately"
            )
        preprocessing = dict(getattr(result, "metadata", {}).get("tracker_input_preprocessing", {}))
        configuration = dict(preprocessing.get("configuration", {}))
        offline_run = dict(getattr(result, "metadata", {}).get("offline_workbench_run", {}))
        resources = dict(offline_run.get("resources", {}))
        status += (
            f" · input={configuration.get('profile', 'unreported')}"
            f" · config={str(preprocessing.get('configuration_sha256', ''))[:10]}"
            f" · cache {int(preprocessing.get('cache_hits', 0))}/"
            f"{int(preprocessing.get('cache_misses', 0))} hit/miss"
            f" · {float(offline_run.get('elapsed_s', 0.0)):.2f} s"
        )
        if resources.get("resident_memory_bytes") is not None:
            status += f" · RAM {int(resources['resident_memory_bytes']) / (1024**2):.0f} MiB"
        if resources.get("peak_vram_bytes") is not None:
            status += f" · VRAM {int(resources['peak_vram_bytes']) / (1024**2):.0f} MiB"
        if self._cross_backend_review_candidates:
            status += (
                f" · {len(self._cross_backend_review_candidates):,} cross-backend "
                "review request(s); tracks were not averaged"
            )
        self.tracking_status.setText(status)
        self._refresh_quality_plot()
        self.show_frame(self._frame_index)
        self._refresh_comparison()
        if getattr(self, "_dedicated_model3d_workspace", None) is None:
            self._invalidate_model3d_result(
                "Tracking result changed; rebuild the STEP diagnostic from the new observations."
            )
        self.tracking_progress.setRange(0, 100)
        self.tracking_progress.setValue(100)
        self.trackingCompleted.emit(result)
        if hasattr(self, "_mapping_publish_timer"):
            self._mapping_publish_timer.start()
        self.statusMessage.emit(f"Holder tracking finished: {frame_count:,} frames, {availability:.1%} valid")
        return True


    @Slot(object)
    def _ab_tracking_completed(self, paired: object) -> None:
        if self._cancel_event.is_set():
            return
        self._tracking_progress_changed(-1, "Finalizing paired A/B tracking results…")
        previous_results = dict(self._ab_results)
        previous_items = [
            (self.ab_result_combo.itemText(index), self.ab_result_combo.itemData(index))
            for index in range(self.ab_result_combo.count())
        ]
        previous_index = self.ab_result_combo.currentIndex()
        previous_combo_enabled = self.ab_result_combo.isEnabled()
        previous_review = self.ab_review_checkbox.isChecked()
        previous_review_enabled = self.ab_review_checkbox.isEnabled()
        previous_model3d_review = self.model3d_review_checkbox.isChecked()
        previous_page = self.video_view_stack.currentWidget()
        previous_b_view_mode = self.paired_review.b_view_mode()
        try:
            self._install_ab_tracking_result(paired)
        except Exception as exc:
            details = traceback.format_exc()
            self._ab_results = previous_results
            combo_blocked = self.ab_result_combo.blockSignals(True)
            review_blocked = self.ab_review_checkbox.blockSignals(True)
            model3d_blocked = self.model3d_review_checkbox.blockSignals(True)
            paired_blocked = self.paired_review.blockSignals(True)
            try:
                self.ab_result_combo.clear()
                for label, data in previous_items:
                    self.ab_result_combo.addItem(label, data)
                self.ab_result_combo.setCurrentIndex(previous_index)
                self.ab_result_combo.setEnabled(previous_combo_enabled)
                self.ab_review_checkbox.setChecked(previous_review)
                self.ab_review_checkbox.setEnabled(previous_review_enabled)
                self.model3d_review_checkbox.setChecked(previous_model3d_review)
                self.video_view_stack.setCurrentWidget(previous_page)
                self.paired_review.set_b_view_mode(previous_b_view_mode)
            finally:
                self.ab_result_combo.blockSignals(combo_blocked)
                self.ab_review_checkbox.blockSignals(review_blocked)
                self.model3d_review_checkbox.blockSignals(model3d_blocked)
                self.paired_review.blockSignals(paired_blocked)
            try:
                selected = self._selected_ab_result()
                if selected is not None:
                    self._refresh_ab_plot(selected)
                else:
                    self._refresh_ab_overlay_plots(None)
                self.show_frame(self._frame_index)
            except Exception:
                details += "\nPrevious A/B display refresh also failed:\n" + traceback.format_exc()
            message = f"Paired A/B finalization failed; previous results retained: {exc}"
            self.ab_status.setText(message)
            self._tracking_failed(message, details)

    def _install_ab_tracking_result(self, paired: object) -> None:
        if not isinstance(paired, _PairedABResult):
            self.ab_status.setText("Paired A/B returned an unsupported result.")
            self.tracking_status.setText(self.ab_status.text())
            return
        worker = self._active_worker
        if (
            not isinstance(worker, _ABTrackingWorker)
            or worker.path != self._video_path
            or worker.start_frame != self._annotation_frame_index
            or worker.stop_frame != int(self.stop_frame_spin.value())
            or paired.run_id != worker.run_id
            or str(paired.metrics.get("source_sha256", "")) != str(self._video_sha256 or "")
        ):
            self.ab_status.setText("Discarded stale paired A/B output after source/reference change.")
            self.tracking_status.setText(self.ab_status.text())
            return
        try:
            from cervical_imu_lab.video.ab_review import build_paired_ab_review

            temporal = None
            neutral_samples = 3
            try:
                temporal = self._temporal_selection()
                if temporal is not None:
                    neutral_samples = max(
                        1,
                        min(
                            3,
                            int(
                                np.count_nonzero(
                                    temporal.neutral_mask(
                                        paired.result_a.frame_indices,
                                        paired.result_a.timestamps_s,
                                    )
                                )
                            ),
                        ),
                    )
            except (ImportError, AttributeError, TypeError, ValueError):
                temporal = None
            review = build_paired_ab_review(
                paired.result_a,
                paired.result_b,
                source_sha256_a=str(self._video_sha256),
                source_sha256_b=str(self._video_sha256),
                label_a=f"A · {_paired_branch_label(paired, 'a')}",
                label_b=f"B · {_paired_branch_label(paired, 'b')}",
                temporal_selection=temporal,
                x_anterior_sign=int(self.camera_anterior_sign.currentData()),
                neutral_min_valid_samples=neutral_samples,
            )
            paired = replace(paired, review=review)
            if str(paired.descriptor.get("run_id", "")) != paired.run_id:
                raise ValueError("paired run descriptor hash does not match its identifier")
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            self.ab_status.setText(f"Paired A/B scientific review rejected: {exc}")
            self.tracking_status.setText(self.ab_status.text())
            return
        self._register_ab_result(paired)
        centre = dict(paired.metrics.get("centre_disagreement_px", {}))
        edge = dict(paired.metrics.get("edge_disagreement_px", {}))

        def value(payload: Mapping[str, object], name: str) -> str:
            item = payload.get(name)
            return "—" if item is None else f"{float(item):.3f}"

        self.ab_status.setText(
            f"Paired A/B complete · {_paired_branch_label(paired, 'a')} "
            f"vs {_paired_branch_label(paired, 'b')} · "
            f"centre median/P95={value(centre, 'median')}/{value(centre, 'p95')} px · "
            f"edge median/P95={value(edge, 'median')}/{value(edge, 'p95')} px · "
            f"validity mismatch={float(paired.metrics.get('validity_disagreement_rate', 0.0)):.2%}. "
            "This is method disagreement, not accuracy; current reviewed trajectory was not replaced."
            + (" TAPNext++: resolution and 512-finetuned checkpoint changed together."
               if paired.descriptor.get("model_checkpoint_factor_differs") else "")
        )
        self._refresh_ab_plot(paired)
        review_blocked = self.ab_review_checkbox.blockSignals(True)
        paired_blocked = self.paired_review.blockSignals(True)
        try:
            self.ab_review_checkbox.setChecked(True)
            # Run synchronously even if review was already checked. Relying on
            # toggled alone can leave the old pair displayed, and exceptions
            # raised inside a Qt signal slot do not reach our rollback wrapper.
            self._ab_review_toggled(True)
        finally:
            self.ab_review_checkbox.blockSignals(review_blocked)
            self.paired_review.blockSignals(paired_blocked)
        self.tracking_progress.setRange(0, 100)
        self.tracking_progress.setValue(100)
        self.tracking_status.setText("Paired A/B tracking complete; results ready for review.")
        self.statusMessage.emit("Paired offline video-preprocessing A/B comparison finished")

    @Slot(str, str)
    def _tracking_failed(self, message: str, details: str) -> None:
        self.tracking_progress.setRange(0, 100)
        self.tracking_progress.setValue(0)
        self.tracking_status.setText(f"Tracking failed: {message}")
        self.tracking_status.setToolTip(details)
        self.statusMessage.emit(f"Holder tracking failed: {message}")

    @Slot()
    def _tracking_finished(self) -> None:
        if self.tracking_progress.maximum() == 0:
            self.tracking_progress.setRange(0, 100)
            self.tracking_progress.setValue(0)
        self._active_worker = None
        self.cancel_tracking_button.setEnabled(False)
        if self._cancel_event.is_set():
            self.tracking_status.setText("Tracking cancelled; the previous valid trajectory was retained.")
            self.tracking_progress.setVisible(False)
        self._update_action_state()

    def _show_tracking_frame(self, frame_index: int) -> None:
        if self._validation_annotation_mode:
            return
        tracking_result = self._analysis_tracking_result()
        if tracking_result is None:
            # Setup files contain editable observations, not a tracker result.
            # Keep the existing reference-map editing preview, but apply saved
            # corrections only at their exact frame (never the previous playhead).
            edges = self._reference_holder_edges()
            entries = self._corrections.get(frame_index, {})
            for sensor, entry in entries.items():
                if entry.get("visible", False):
                    edges[sensor] = (entry["lower_xy"], entry["upper_xy"])
                else:
                    edges.pop(sensor, None)
            self.canvas.set_edges(edges, emit=False)
            for sensor, entry in entries.items():
                self.canvas.set_observation_provenance(sensor, entry.get("source", "investigator_manual"))
            self._refresh_centers()
            self._refresh_annotation_table()
            if frame_index != self._annotation_frame_index:
                self.mapping_status.setText(
                    "Saved corrections at this frame; other holders show the reference-map preview"
                    if entries else "Reference-map preview · no tracked observations at this frame"
                )
            return
        indexes = np.asarray(tracking_result.frame_indices)
        matches = np.flatnonzero(indexes == frame_index)
        if not matches.size:
            return
        row = int(matches[0])
        from .video_prediction_review import frame_review

        review_status = frame_review(self, tracking_result, row)
        edges: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        centers: dict[str, np.ndarray] = {}
        visibility: dict[str, bool] = {}
        confidence: dict[str, float] = {}
        endpoint_observed: dict[str, tuple[bool, bool]] = {}
        observation_source: dict[str, str] = {}
        for column, sensor_id in enumerate(tracking_result.sensor_ids):
            visible = bool(tracking_result.valid[row, column])
            visibility[sensor_id] = visible
            confidence[sensor_id] = float(tracking_result.confidence[row, column])
            if tracking_result.endpoint_observed is not None:
                observed = tracking_result.endpoint_observed[row, column]
                endpoint_observed[sensor_id] = (bool(observed[0]), bool(observed[1]))
            if getattr(tracking_result, "observation_source", None) is not None:
                observation_source[sensor_id] = str(tracking_result.observation_source[row, column])
            if visible:
                endpoints = np.asarray(tracking_result.endpoints_xy[row, column])
                edges[sensor_id] = (endpoints[0], endpoints[1])
                center = np.asarray(tracking_result.centers_xy[row, column])
                if np.all(np.isfinite(center)):
                    centers[sensor_id] = center
        if (self._reviewed_keyframes_selected()
                and not self._tapnext_baseline_selected()
                and frame_index != self._annotation_frame_index):
            from cervical_imu_lab.video.models import HolderEdge
            from cervical_imu_lab.video.rigid_holder import edge_to_pose

            for sensor_id, entry in self._corrections.get(frame_index, {}).items():
                source = str(entry.get("source", ""))
                if (sensor_id not in tracking_result.sensor_ids or not entry.get("visible", False)
                        or source not in {
                            "investigator_manual_keyframe_draft", "investigator_reviewed_keyframe"
                        }):
                    continue
                try:
                    edge = HolderEdge(sensor_id, entry["lower_xy"], entry["upper_xy"],
                                      frame_index=frame_index)
                    pose = edge_to_pose(edge, tracking_result.profile)
                except (KeyError, TypeError, ValueError):
                    continue
                edges[sensor_id] = (edge.endpoints_xy[0], edge.endpoints_xy[1])
                centers[sensor_id] = np.asarray(pose.center_xy)
                visibility[sensor_id] = True
                confidence[sensor_id] = 1.0
                endpoint_observed[sensor_id] = (True, True)
                observation_source[sensor_id] = source
                review_status[sensor_id].update(
                    points=np.asarray(edge.endpoints_xy),
                    status=["blue" if source == "investigator_reviewed_keyframe" else "yellow"] * 2,
                    tooltip=f"{sensor_id} · frame {frame_index} · {source}; retrack to update calculations.",
                    disagreement=False)
        self._updating = True
        try:
            self.canvas.set_tracking_overlay(
                edges,
                centers=centers,
                visibility=visibility,
                confidence=confidence,
                endpoint_observed=endpoint_observed,
                observation_source=observation_source,
                review_status=review_status,
            )
        finally:
            self._updating = False
        self._refresh_annotation_table()

    def _current_metric_centers(self) -> dict[str, np.ndarray]:
        if not self._profile_ready():
            return {}
        try:
            tracking_result = self._analysis_tracking_result()
            if tracking_result is not None:
                from cervical_imu_lab.video.comparison import holder_relative_positions

                matches = np.flatnonzero(np.asarray(tracking_result.frame_indices) == self._frame_index)
                if matches.size:
                    row = int(matches[0])
                    reference = self._video_reference_sample()
                    if reference is None and self._selected_trial_is_active():
                        return {}
                    positions = holder_relative_positions(
                        tracking_result,
                        tracking_result.profile,
                        reference_index=reference[0] if reference is not None else 0,
                        x_anterior_sign=int(self.camera_anterior_sign.currentData()),
                    )
                    return {
                        sensor_id: np.asarray(positions[row, column], dtype=float)
                        for column, sensor_id in enumerate(tracking_result.sensor_ids)
                        if np.all(np.isfinite(positions[row, column]))
                    }

            from cervical_imu_lab.video.rigid_holder import sensor_centers_mm

            centers = sensor_centers_mm(
                self.holder_edges(),
                self.effective_holder_profile(),
                x_sign=int(self.camera_anterior_sign.currentData()),
            )
            if isinstance(centers, Mapping):
                return {key: np.asarray(value, dtype=float) for key, value in centers.items()}
            if hasattr(centers, "centers_mm"):
                return {key: np.asarray(value, dtype=float) for key, value in centers.centers_mm.items()}
        except (ImportError, AttributeError, TypeError, ValueError):
            return {}
        return {}

    def _refresh_chain_plot(self) -> None:
        if hasattr(self, "shared_plots"):
            if self._tracking_result is None and self._frame_index == self._annotation_frame_index:
                centers = self._current_metric_centers()
                points = np.asarray([centers[sensor] for sensor in reversed(SENSOR_IDS) if sensor in centers])
                if len(points) >= 2:
                    self.shared_plots.plots[0].set_chains([
                        ChainSeries(points, "Initial geometry only · not tracked motion", COLORS["teal"])])
                    return
            if self._timestamps.size:
                self.shared_plots.set_playhead(float(self._timestamps[self._frame_index]))
            return
        if not hasattr(self, "chain_plot"):
            return
        if self._validation_annotation_mode:
            self.chain_plot.clear()
            return
        centers = self._current_metric_centers()
        if "S8" not in centers:
            self.chain_plot.clear()
            return
        video_points = np.asarray([centers[sensor] for sensor in reversed(SENSOR_IDS) if sensor in centers])
        if len(video_points) < 2:
            self.chain_plot.clear()
            return
        chains = [
            ChainSeries(
                points=video_points,
                name="Video holder-centre proxy",
                color=COLORS["teal"],
                width=2.6,
            )
        ]
        from cervical_imu_lab.services.estimator_overlays import BRANCH_COLORS, BRANCH_LABELS
        from cervical_imu_lab.video.run_binding import trial_reference

        references = (
            {key: trial_reference(self._imu_branches[key], self.trial_combo.currentData())
             for key in self.imu_estimator_selector.checked_data()}
            if getattr(self, "_imu_branches", None) else {"primary": self._imu_result}
        )
        for key, reference in references.items():
            if (reference is None
                    or reference.diagnostics.get("active_trial") != self.trial_combo.currentData()):
                continue
            mapped_time = self._video_to_imu_time(float(self._timestamps[self._frame_index]))
            imu_times = np.asarray(reference.time_s)
            if float(imu_times[0]) <= mapped_time <= float(imu_times[-1]):
                imu_index = int(np.argmin(np.abs(imu_times - mapped_time)))
                imu_points = np.asarray(reference.positions[imu_index, :, :2], dtype=float)
                chains.append(
                    ChainSeries(
                        points=imu_points,
                        name=BRANCH_LABELS.get(key, "IMU reconstructed chain"),
                        color=BRANCH_COLORS.get(key, COLORS["blue"]),
                        width=2.1,
                        style="dash",
                    )
                )
        self.chain_plot.set_chains(chains)

    def _refresh_quality_plot(self) -> None:
        result = (
            self._analysis_tracking_result() if self._tapnext_has_corrections() else self._tracking_result
        )
        if result is None:
            self.quality_plot.clear()
            return
        times = np.asarray(result.timestamps_s, dtype=float)
        confidence = np.asarray(result.confidence, dtype=float)
        valid = np.asarray(result.valid, dtype=bool)
        series = []
        for column, sensor_id in enumerate(result.sensor_ids):
            values = confidence[:, column].copy()
            values[~valid[:, column]] = np.nan
            series.append(PlotSeries(times, values, sensor_id, width=1.3))
        self.quality_plot.set_series(series)
        counts = valid.sum(axis=0)
        sources = np.asarray(getattr(result, "observation_source", None))
        model_mask = np.isin(sources, tuple(MODEL_PREDICTION_SOURCES))
        if getattr(result, "backend_id", "") in NEURAL_BACKENDS or np.any(model_mask):
            predictions = (valid & model_mask).sum(axis=0)
            reviewed = (valid & np.isin(sources, tuple(REVIEWED_SOURCES))).sum(axis=0)
            low = (valid & (confidence < LOW_CONFIDENCE_THRESHOLD)).sum(axis=0)
            self.quality_summary_label.setText(" · ".join(
                f"{sensor}: {int(count)}/{len(times)} accepted "
                f"({int(predictions[column])} model predictions; {int(reviewed[column])} manual reviewed; "
                f"{int(low[column])} low confidence; {len(times) - int(count)} missing/rejected)"
                for column, (sensor, count) in enumerate(zip(result.sensor_ids, counts, strict=True))
            ))
            self.quality_summary_label.setToolTip(
                "Model predictions passed model-visibility and validity gates, not manual review. "
                "Low confidence uses the display threshold <0.45, not calibrated accuracy. "
                "Counts describe the selected tracking result; manual overlays are counted only "
                "after retracking incorporates them."
            )
            return
        self.quality_summary_label.setToolTip("")
        endpoint_observed = getattr(result, "endpoint_observed", None)
        if endpoint_observed is not None:
            endpoint_counts = np.sum(np.asarray(endpoint_observed, dtype=bool), axis=2)
            partial = (valid & (endpoint_counts == 1)).sum(axis=0)
            patch_only = (valid & (endpoint_counts == 0)).sum(axis=0)
        else:
            partial = np.zeros(len(result.sensor_ids), dtype=int)
            patch_only = np.zeros(len(result.sensor_ids), dtype=int)
        self.quality_summary_label.setText(
            " · ".join(
                f"{sensor}: {int(count)}/{len(times)} visible "
                f"({int(inferred)} one-endpoint; {int(patch)} patch-only)"
                for sensor, count, inferred, patch in zip(
                    result.sensor_ids, counts, partial, patch_only, strict=True
                )
            )
        )

    def _refresh_ab_plot(self, paired: _PairedABResult) -> None:
        self._refresh_ab_overlay_plots(paired.review)

    def _refresh_ab_overlay_plots(self, review: object | None, *, row: int | None = None) -> None:
        plots = (
            self.ab_plot,
            self.ab_missingness_plot,
            self.ab_chain_plot,
            self.ab_angle_overlay_plot,
            self.ab_displacement_overlay_plot,
            self.ab_orientation_overlay_plot,
            self.ab_confidence_overlay_plot,
        )
        if review is None:
            for plot in plots:
                plot.clear()
            self.ab_plot_label.setText(
                "No persisted paired trajectories are available for synchronized review."
            )
            return

        times = np.asarray(review.timestamps_s, dtype=float)
        centers = review.series["centers_px"]
        endpoints = review.series["endpoints_px"]
        center_distance = np.linalg.norm(centers.delta_b_minus_a, axis=2)
        endpoint_distance = np.linalg.norm(endpoints.delta_b_minus_a, axis=3)
        edge_distance = np.full(endpoint_distance.shape[:2], np.nan, dtype=float)
        finite_endpoint = np.isfinite(endpoint_distance)
        endpoint_count = np.sum(finite_endpoint, axis=2)
        np.divide(
            np.nansum(endpoint_distance, axis=2),
            endpoint_count,
            out=edge_distance,
            where=endpoint_count > 0,
        )

        def row_stat(values: np.ndarray, percentile: float) -> np.ndarray:
            output = np.full(values.shape[0], np.nan, dtype=float)
            for index, values_at_frame in enumerate(values):
                finite = np.asarray(values_at_frame, dtype=float)
                finite = finite[np.isfinite(finite)]
                if finite.size:
                    output[index] = float(np.percentile(finite, percentile))
            return output

        self.ab_plot.set_series(
            (
                PlotSeries(
                    times,
                    row_stat(center_distance, 50.0),
                    "centre median",
                    COLORS["teal"],
                    2.2,
                ),
                PlotSeries(
                    times,
                    row_stat(center_distance, 95.0),
                    "centre P95",
                    COLORS["teal"],
                    1.2,
                    style="dash",
                ),
                PlotSeries(
                    times,
                    row_stat(edge_distance, 50.0),
                    "edge median",
                    COLORS["orange"],
                    1.8,
                ),
                PlotSeries(
                    times,
                    row_stat(edge_distance, 95.0),
                    "edge P95",
                    COLORS["orange"],
                    1.1,
                    style="dash",
                ),
            )
        )
        codes = np.asarray(review.missingness_code, dtype=np.uint8)
        self.ab_missingness_plot.set_series(
            tuple(
                PlotSeries(
                    times,
                    np.sum(codes == code, axis=1),
                    label,
                    color,
                    1.7,
                    style="dash" if code in {1, 2} else "solid",
                )
                for code, label, color in (
                    (0, "both valid", COLORS["teal"]),
                    (1, "A only", COLORS["blue"]),
                    (2, "B only", COLORS["orange"]),
                    (3, "both missing", COLORS["red"]),
                )
            )
        )

        if row is None:
            matches = np.flatnonzero(np.asarray(review.frame_indices) == self._frame_index)
            row = int(matches[0]) if matches.size else None
        position = review.series.get("body_relative_position_mm")
        if row is not None and position is not None:
            points_a = np.asarray(position.values_a[row], dtype=float)
            points_b = np.asarray(position.values_b[row], dtype=float)
            self.ab_chain_plot.set_chains(
                (
                    ChainSeries(points_a, f"A · {review.label_a}", COLORS["teal"], 3.0),
                    ChainSeries(
                        points_b,
                        f"B · {review.label_b}",
                        COLORS["orange"],
                        2.6,
                        style="dash",
                    ),
                )
            )
        else:
            self.ab_chain_plot.clear()

        angle = review.series.get("neutral_external_angle_delta_deg") or review.series.get(
            "external_angle_deg"
        )
        if angle is not None:
            self.ab_angle_overlay_plot.set_series(
                (
                    PlotSeries(times, angle.values_a, f"A · {review.label_a}", COLORS["teal"], 2.1),
                    PlotSeries(
                        times,
                        angle.values_b,
                        f"B · {review.label_b}",
                        COLORS["orange"],
                        2.0,
                        style="dash",
                    ),
                    PlotSeries(times, angle.delta_b_minus_a, "B − A", COLORS["purple"], 1.2),
                )
            )

        displacement = review.series.get("neutral_displacement_magnitude_mm")
        if displacement is not None:
            displacement_series: list[PlotSeries] = []
            for column, sensor_id in enumerate(review.sensor_ids):
                color = PLOT_COLORS[column % len(PLOT_COLORS)]
                displacement_series.extend(
                    (
                        PlotSeries(
                            times,
                            displacement.values_a[:, column],
                            f"{sensor_id} A",
                            color,
                            1.5,
                        ),
                        PlotSeries(
                            times,
                            displacement.values_b[:, column],
                            f"{sensor_id} B",
                            color,
                            1.2,
                            style="dash",
                        ),
                    )
                )
            self.ab_displacement_overlay_plot.set_series(displacement_series)
            self.ab_displacement_overlay_plot.set_titles(
                title="Paired per-holder displacement from reviewed neutral interval"
            )
        else:
            self.ab_displacement_overlay_plot.clear()
            self.ab_displacement_overlay_plot.set_titles(
                title="Neutral interval required for paired displacement overlays"
            )

        orientation = review.series.get("neutral_holder_orientation_delta_rad")
        orientation_title = "Paired holder rear-edge orientation relative to neutral"
        if orientation is None:
            orientation = review.series.get("body_relative_holder_orientation_rad")
            orientation_title = "Paired S8/C7-relative holder rear-edge orientation"
        if orientation is not None:
            orientation_series: list[PlotSeries] = []
            for column, sensor_id in enumerate(review.sensor_ids):
                color = PLOT_COLORS[column % len(PLOT_COLORS)]
                orientation_series.extend(
                    (
                        PlotSeries(
                            times,
                            np.rad2deg(orientation.values_a[:, column]),
                            f"{sensor_id} A",
                            color,
                            1.5,
                        ),
                        PlotSeries(
                            times,
                            np.rad2deg(orientation.values_b[:, column]),
                            f"{sensor_id} B",
                            color,
                            1.2,
                            style="dash",
                        ),
                    )
                )
            self.ab_orientation_overlay_plot.set_series(orientation_series)
            self.ab_orientation_overlay_plot.set_titles(title=orientation_title)

        confidence = review.series["confidence"]
        confidence_series: list[PlotSeries] = []
        for column, sensor_id in enumerate(review.sensor_ids):
            color = PLOT_COLORS[column % len(PLOT_COLORS)]
            values_a = np.asarray(confidence.values_a[:, column], dtype=float).copy()
            values_b = np.asarray(confidence.values_b[:, column], dtype=float).copy()
            values_a[~np.asarray(review.valid_a[:, column], dtype=bool)] = np.nan
            values_b[~np.asarray(review.valid_b[:, column], dtype=bool)] = np.nan
            confidence_series.extend(
                (
                    PlotSeries(times, values_a, f"{sensor_id} A", color, 1.4),
                    PlotSeries(times, values_b, f"{sensor_id} B", color, 1.1, style="dash"),
                )
            )
        self.ab_confidence_overlay_plot.set_series(confidence_series)

        cursor = (
            float(review.timestamps_s[row])
            if row is not None and 0 <= row < len(review.timestamps_s)
            else None
        )
        for plot in (
            self.ab_plot,
            self.ab_missingness_plot,
            self.ab_angle_overlay_plot,
            self.ab_displacement_overlay_plot,
            self.ab_orientation_overlay_plot,
            self.ab_confidence_overlay_plot,
        ):
            plot.set_cursor(cursor)
        totals = np.bincount(codes.ravel(), minlength=4)
        current = np.bincount(codes[row], minlength=4) if row is not None else np.zeros(4, int)
        self.ab_plot_label.setText(
            f"{review.label_a} versus {review.label_b} · common-valid/A-only/B-only/both-missing "
            f"holder-frames={int(totals[0])}/{int(totals[1])}/{int(totals[2])}/"
            f"{int(totals[3])}; synchronized frame={int(current[0])}/{int(current[1])}/"
            f"{int(current[2])}/{int(current[3])}. Lines break at missing observations. "
            "Video-only method disagreement—not accuracy; no IMU signal selected the result."
        )

    def _video_to_imu_time(self, timestamp: float) -> float:
        try:
            return float(self._current_synchronization_model().video_to_imu(float(timestamp)))
        except ValueError:
            # Independent video-only plots keep their native time axis. Never
            # use that identity fallback to display an unmatched IMU RUN.
            return float(timestamp) if self._imu_run is None else float("nan")

    def _selected_trial_is_active(self) -> bool:
        if self._imu_result is None:
            return False
        selected = self.trial_combo.currentData()
        active = self._imu_result.diagnostics.get("active_trial")
        return bool(selected and active and selected == active)

    def _reference_sample_name(self) -> str:
        trial_id = self.trial_combo.currentData()
        summary: Mapping[str, Any] = {}
        if self._imu_result is not None:
            candidates = self._imu_result.diagnostics.get("per_trial_summary", {})
            if isinstance(candidates, Mapping) and trial_id in candidates:
                summary = candidates[trial_id]
        reference = str(summary.get("curve_reference_sample", ""))
        if reference in {"start", "end"}:
            return reference
        trial = next((item for item in self._trials if item.trial_id == trial_id), None)
        direction = str(getattr(trial, "direction", "")).lower()
        return "end" if direction in {"f-to-e", "flexion_to_extension"} else "start"

    def _imu_sensor_ids(self) -> tuple[str, ...]:
        if self._imu_result is None:
            return ()
        trial_id = self.trial_combo.currentData()
        summaries = self._imu_result.diagnostics.get("per_trial_summary", {})
        summary = summaries.get(trial_id, {}) if isinstance(summaries, Mapping) else {}
        candidate = summary.get("sensor_ids_base_to_tip", ())
        if not candidate:
            candidate = self._imu_result.diagnostics.get("sensor_ids", ())
        ids = tuple(str(value) for value in candidate)
        if len(ids) != self._imu_result.positions.shape[1]:
            return ()
        return ids

    def _imu_angle_series(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Match the video's endpoint-link angle instead of the smoothed model tangent."""

        if self._imu_result is None or not self._selected_trial_is_active():
            return None
        try:
            from cervical_imu_lab.video.comparison import external_angle_from_positions

            sensor_ids = self._imu_sensor_ids()
            if "S8" not in sensor_ids:
                return None
            positions = np.asarray(self._imu_result.positions[:, :, :2], dtype=float)
            reference = len(positions) - 1 if self._reference_sample_name() == "end" else 0
            angles = external_angle_from_positions(
                positions,
                sensor_ids=sensor_ids,
                reference_index=reference,
            )
            return np.asarray(self._imu_result.time_s, dtype=float), np.asarray(angles, dtype=float)
        except (ImportError, AttributeError, KeyError, TypeError, ValueError):
            return None

    def _imu_model_angle_series(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Published spline-tangent angle: diagnostic only, never the paired metric."""

        if self._imu_result is None or not self._selected_trial_is_active():
            return None
        trial_id = self.trial_combo.currentData()
        if not trial_id:
            return None
        if trial_id:
            native_time_key = f"trial_native_time::{trial_id}"
            native_angle_key = f"trial_native_external_angle::{trial_id}"
            if native_time_key in self._imu_result.arrays and native_angle_key in self._imu_result.arrays:
                return (
                    np.asarray(self._imu_result.arrays[native_time_key], dtype=float),
                    np.asarray(self._imu_result.arrays[native_angle_key], dtype=float),
                )
        for key, values in self._imu_result.signal_series.items():
            if "external-angle" in key.lower() or "external angle" in key.lower():
                return np.asarray(self._imu_result.time_s), np.asarray(values, dtype=float)
        if trial_id in self._imu_result.trial_series:
            return np.asarray(self._imu_result.time_s), np.asarray(
                self._imu_result.trial_series[trial_id], dtype=float
            )
        return None

    def _video_reference_sample(self) -> tuple[int, str] | None:
        tracking = self._comparison_tracking_result()
        if tracking is None:
            return None
        reference = self._reference_sample_name()

        sensor_ids = tuple(tracking.sensor_ids)
        critical = [sensor_ids.index(item) for item in ("S1", "S2", "S7", "S8") if item in sensor_ids]
        if len(critical) < 4:
            return None
        requested = len(tracking.timestamps_s) - 1 if reference == "end" else 0
        if not np.all(np.asarray(tracking.valid)[requested, critical]):
            return None
        return requested, reference

    def _video_angle_series(self) -> tuple[np.ndarray, np.ndarray] | None:
        tracking_result = self._comparison_tracking_result()
        if tracking_result is None:
            return None
        try:
            from cervical_imu_lab.video.comparison import (
                external_angle_from_positions,
                holder_relative_positions,
            )

            reference = self._video_reference_sample()
            if reference is None:
                return None
            centers = holder_relative_positions(
                tracking_result,
                tracking_result.profile,
                reference_index=reference[0],
                x_anterior_sign=int(self.camera_anterior_sign.currentData()),
            )
            angles = external_angle_from_positions(
                centers,
                sensor_ids=tuple(tracking_result.sensor_ids),
                reference_index=reference[0],
            )
            return (
                np.asarray(tracking_result.timestamps_s, dtype=float),
                np.asarray(angles, dtype=float),
            )
        except (ImportError, AttributeError, TypeError, ValueError):
            return None

    @Slot()
    def _refresh_comparison(self, *_args: object) -> None:
        """Rebuild selected branch comparisons against one unchanged video/time map."""
        if getattr(self, "_defer_comparison_refresh", False):
            self._comparison_refresh_pending = True
            return
        self._comparison_refresh_pending = False
        self._alignment_for_display()
        if hasattr(self, "shared_video_registry"):
            from .shared_video_controller import editor_tracking_diagnostics, refresh_shared_measurements

            try:
                refresh_shared_measurements(self)
            except (ValueError, TypeError, KeyError) as exc:
                self._shared_comparison_records = []
                self.shared_plots.set_measurements(
                    None, [], reason=f"Shared measurements unavailable: {exc}",
                    tracking_diagnostics=editor_tracking_diagnostics(self),
                )
            return
        self._latest_branch_agreements = {}
        self._comparison_binding = None
        if getattr(self, "_imu_run", None) is not None:
            try:
                self._shared_trial_alignment()
            except ValueError as exc:
                self._latest_angle_agreement = self._latest_spatial_agreement = None
                self._latest_orientation_agreement = None
                for plot in (self.angle_plot, self.displacement_plot, self.orientation_plot):
                    plot.clear()
                message = f"Shared trial/video alignment unavailable: {exc}"
                self.sync_status.setText(message)
                self.angle_metrics_label.setText(message)
                self.displacement_metrics_label.setText(message)
                self.orientation_metrics_label.setText(message)
                return
            self.sync_status.setText(
                "Using the selected RUN's frozen Segment start and aligned IMU duration; "
                "1:1 timing. Draft edits apply only to a new RUN.")
        if not getattr(self, "_imu_branches", None):
            self._refresh_single_comparison()
            return
        from cervical_imu_lab.services.estimator_overlays import BRANCH_COLORS, BRANCH_LABELS
        from cervical_imu_lab.video.run_binding import (
            comparison_binding,
            match_comparison_masks,
            trial_reference,
        )

        selected = self.imu_estimator_selector.checked_data()
        trial_id = self.trial_combo.currentData()
        references = {key: trial_reference(self._imu_branches[key], trial_id) for key in selected}
        references = {key: value for key, value in references.items() if value is not None}
        missing = set(selected) - set(references)
        series = []
        for key, reference in references.items():
            self._imu_result = reference
            self._refresh_single_comparison()
            imu = self._imu_angle_series()
            if imu is not None:
                series.append(PlotSeries(imu[0], imu[1], BRANCH_LABELS.get(key, key),
                                         BRANCH_COLORS.get(key, COLORS["blue"]), 1.8))
            self._latest_branch_agreements[key] = {
                "angle": self._latest_angle_agreement, "spatial": self._latest_spatial_agreement,
                "orientation": self._latest_orientation_agreement,
            }
        self._imu_result = next(iter(references.values()), None)
        self._refresh_single_comparison()
        video = self._video_angle_series()
        if video is not None:
            series.append(PlotSeries(np.asarray([self._video_to_imu_time(t) for t in video[0]]), video[1],
                                     "Video endpoint-chain reference", COLORS["teal"], 2.5))
        self.angle_plot.set_series(series)
        summaries = []
        if not selected:
            summaries.append("No IMU estimators selected; video-only view")
        if missing:
            self._latest_branch_agreements = {}
        try:
            match_comparison_masks(self._latest_branch_agreements)
            for key, entry in self._latest_branch_agreements.items():
                item = entry["angle"]
                if item is None:
                    summaries.append(f"{BRANCH_LABELS.get(key, key)}: comparison unavailable")
                    continue
                summary = item.summary
                summaries.append(
                    f"{BRANCH_LABELS.get(key, key)}: {summary.rmse:.2f}° RMSE, n={summary.sample_count}"
                )
        except ValueError as exc:
            self._latest_branch_agreements = {}
            summaries.append(str(exc))
        for kind, plot, metric_label in (
            ("spatial", self.displacement_plot, self.displacement_metrics_label),
            ("orientation", self.orientation_plot, self.orientation_metrics_label),
        ):
            traces = []
            for key, entry in self._latest_branch_agreements.items():
                value = entry[kind]
                if value is None:
                    continue
                values = value.euclidean_difference_mm if kind == "spatial" else value.signed_difference_deg
                for column, sensor_id in enumerate(value.sensor_ids):
                    if sensor_id != "S8":
                        traces.append(PlotSeries(value.imu_time_s, values[:, column],
                                               f"{BRANCH_LABELS.get(key, key)} · {sensor_id}",
                                               BRANCH_COLORS.get(key, COLORS["blue"])))
            if traces:
                plot.set_series(traces)
                metric_label.setText("Selected estimator branches · common valid samples · " + (
                    "holder rear-edge rotation and model tangent are distinct estimands; not accuracy"
                    if kind == "orientation"
                    else "video position disagreement, not independent accuracy; S8 structural"))
            else:
                plot.clear()
                metric_label.setText("No common matched samples for all selected estimator branches.")
        if missing:
            summaries.append(
                "Selected video trial does not match active IMU trial "
                "and retained native data are unavailable: "
                + ", ".join(sorted(missing))
            )
        self.angle_metrics_label.setText(
            "Paired endpoint-chain disagreement · " + " · ".join(summaries)
            + " · video agreement, not independent accuracy"
        )
        tracking = self._analysis_tracking_result()
        self._comparison_binding = comparison_binding(
            self._imu_run, {key: self._imu_branches[key] for key in references}, tracking,
            self._video_sha256, trial_id, self._current_synchronization_model(),
            self._video_representation_id(), self._reference_sample_name(),
            int(self.camera_anterior_sign.currentData()),
            run_sha256=self._imu_identity, branch_sha256=self._imu_branch_identities,
        )
        self._comparison_binding["selected_branch_ids"] = list(selected)
        self._comparison_binding["unavailable_branch_ids"] = sorted(missing)
        self._comparison_binding["comparison_available"] = not missing and any(
            value is not None for entry in self._latest_branch_agreements.values() for value in entry.values()
        )
        self._comparison_binding["sampling"] = {
            key: reference.diagnostics.get("video_comparison_sampling")
            for key, reference in references.items()
        }
        if any("legacy" in str(value) for value in self._comparison_binding["sampling"].values()):
            self.angle_metrics_label.setText(
                self.angle_metrics_label.text() + " · legacy display samples; native samples unavailable"
            )
        first = next(iter(self._latest_branch_agreements.values()), {})
        self._latest_angle_agreement = first.get("angle")
        self._latest_spatial_agreement = first.get("spatial")
        self._latest_orientation_agreement = first.get("orientation")

    def _refresh_single_comparison(self) -> None:
        if not hasattr(self, "angle_plot"):
            return
        self._latest_angle_agreement = None
        self._latest_spatial_agreement = None
        self._latest_orientation_agreement = None
        imu = self._imu_angle_series()
        model_angle = self._imu_model_angle_series()
        video = self._video_angle_series()
        series: list[PlotSeries] = []
        if imu is not None:
            series.append(
                PlotSeries(
                    imu[0],
                    imu[1],
                    "IMU geometric endpoint-chain angle · paired",
                    COLORS["blue"],
                    2.0,
                )
            )
        if model_angle is not None:
            series.append(
                PlotSeries(
                    model_angle[0],
                    model_angle[1],
                    "Published IMU model-tangent angle · separate diagnostic",
                    COLORS["muted"],
                    1.2,
                    style="dash",
                )
            )
        if video is not None:
            aligned_time = np.asarray([self._video_to_imu_time(value) for value in video[0]])
            series.append(
                PlotSeries(
                    aligned_time,
                    video[1],
                    f"Video geometric endpoint-chain angle · {self._video_representation_label()} · paired",
                    COLORS["teal"],
                    1.8,
                )
            )
        self.angle_plot.set_series(series)

        if imu is not None and video is not None:
            try:
                from cervical_imu_lab.video.comparison import compare_angle_series

                metrics = compare_angle_series(
                    imu[0],
                    imu[1],
                    video[0],
                    video[1],
                    synchronization=self._current_synchronization_model(),
                    video_representation=self._video_representation_id(),
                )
                self._latest_angle_agreement = metrics
                rmse = metrics.summary.rmse
                bias = metrics.summary.bias
                reference = self._video_reference_sample()
                self.angle_metrics_label.setText(
                    f"Paired endpoint-chain disagreement: RMSE {float(rmse):.2f}° · "
                    f"bias {float(bias):+.2f}° "
                    f"· reference {reference[1] if reference else 'unknown'} · "
                    f"video={self._video_representation_label()} · "
                    "agreement is not independent accuracy"
                )
            except (ImportError, AttributeError, TypeError, ValueError):
                self.angle_metrics_label.setText(
                    "Video / IMU traces available; select an explicitly reviewed synchronization."
                )
        else:
            selected = self.trial_combo.currentData()
            active = (
                self._imu_result.diagnostics.get("active_trial") if self._imu_result is not None else None
            )
            if selected and active and selected != active:
                self.angle_metrics_label.setText(
                    f"Selected video trial {selected} does not match active IMU trial {active}; "
                    "preview the matching trial before comparison."
                )
            else:
                self.angle_metrics_label.setText("No matched visible video / IMU trajectory.")

        self._refresh_displacement_plot()
        self._refresh_orientation_plot()
        self._refresh_chain_plot()

    def _refresh_displacement_plot(self) -> None:
        tracking_result = self._comparison_tracking_result()
        if tracking_result is None:
            self.displacement_plot.clear()
            return
        try:
            from cervical_imu_lab.video.comparison import (
                compare_sensor_trajectories,
                holder_relative_positions,
                per_sensor_displacement_series,
            )

            displacement = per_sensor_displacement_series(tracking_result)
        except (ImportError, AttributeError, TypeError, ValueError):
            self.displacement_plot.clear()
            return

        if self._imu_result is not None and self._selected_trial_is_active():
            try:
                observed_ids = tuple(tracking_result.sensor_ids)
                imu_ids = self._imu_sensor_ids()
                if set(observed_ids) != set(imu_ids):
                    raise ValueError("IMU/video sensor identities do not contain the same eight holders")
                order = [imu_ids.index(sensor_id) for sensor_id in observed_ids]
                imu_positions = np.asarray(self._imu_result.positions[:, order, :2], dtype=float)
                reference = self._video_reference_sample()
                if reference is None:
                    raise ValueError("the trial-matched extension reference endpoint is not fully visible")
                video_positions = holder_relative_positions(
                    tracking_result,
                    tracking_result.profile,
                    reference_index=reference[0],
                    x_anterior_sign=int(self.camera_anterior_sign.currentData()),
                )
                agreement = compare_sensor_trajectories(
                    self._imu_result.time_s,
                    imu_positions,
                    tracking_result.timestamps_s,
                    video_positions,
                    observed_ids,
                    synchronization=self._current_synchronization_model(),
                    video_visible=tracking_result.valid,
                    video_representation=self._video_representation_id(),
                )
                self._latest_spatial_agreement = agreement
                series = [
                    PlotSeries(
                        np.asarray(agreement.imu_time_s),
                        np.asarray(agreement.euclidean_difference_mm[:, column]),
                        sensor_id,
                    )
                    for column, sensor_id in enumerate(observed_ids)
                    if sensor_id != "S8"
                ]
                self.displacement_plot.set_titles(
                    title=(
                        "Matched trial video / IMU per-sensor position disagreement · "
                        + self._video_representation_label()
                    ),
                    y_label="Euclidean video / IMU disagreement (mm)",
                )
                self.displacement_plot.set_series(series)
                summaries = [
                    f"{sensor_id} {agreement.per_sensor[sensor_id].rmse:.1f} mm"
                    for sensor_id in reversed(observed_ids)
                    if sensor_id != "S8" and agreement.per_sensor[sensor_id].sample_count
                ]
                prefix = "Trial RMSE: " + " · ".join(summaries) if summaries else "No synchronized overlap"
                self.displacement_metrics_label.setText(
                    prefix
                    + f" · video={self._video_representation_label()}"
                    + " · S8 excluded: structural frame anchor · disagreement is not accuracy"
                )
                return
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                self.displacement_metrics_label.setText(f"Matched sensor disagreement unavailable: {exc}")

        times = np.asarray([self._video_to_imu_time(value) for value in tracking_result.timestamps_s])
        series = [
            PlotSeries(times, np.asarray(values, dtype=float), str(sensor_id))
            for sensor_id, values in displacement.items()
            if sensor_id != "S8"
        ]
        self.displacement_plot.set_titles(
            title=(
                "Video-only per-sensor displacement · "
                + self._video_representation_label()
                + " · IMU comparison not yet matched"
            ),
            y_label="Video holder-centre displacement (mm)",
        )
        self.displacement_plot.set_series(series)
        active = self._imu_result.diagnostics.get("active_trial") if self._imu_result is not None else None
        selected = self.trial_combo.currentData()
        qualifier = (
            f"selected trial {selected} differs from active IMU trial {active}"
            if selected and active and selected != active
            else "run the matching IMU trial for registered disagreement"
        )
        self.displacement_metrics_label.setText(
            f"Video-only holder displacement; {qualifier}. S8 is structurally anchored."
        )

    def _refresh_orientation_plot(self) -> None:
        if not hasattr(self, "orientation_plot"):
            return
        tracking_result = self._comparison_tracking_result()
        if tracking_result is None or self._imu_result is None:
            self.orientation_plot.clear()
            self.orientation_metrics_label.setText(
                "Run the matching IMU trial and track visible holder rear edges. "
                "The two orientation estimands are physically distinct."
            )
            return
        if not self._selected_trial_is_active():
            self.orientation_plot.clear()
            self.orientation_metrics_label.setText(
                "Selected video trial does not match the active IMU trial; orientation "
                "proxies must never be compared across different movements."
            )
            return

        try:
            from cervical_imu_lab.video.comparison import (
                compare_holder_orientation_series,
                holder_relative_orientation_changes_deg,
                wrap_angle_difference_deg,
            )

            observed_ids = tuple(tracking_result.sensor_ids)
            imu_ids = self._imu_sensor_ids()
            if set(observed_ids) != set(imu_ids):
                raise ValueError("IMU/video holder identities do not match")
            reference = self._video_reference_sample()
            if reference is None:
                raise ValueError("the direction-aware extension reference is not fully visible")
            order = [imu_ids.index(sensor_id) for sensor_id in observed_ids]
            imu_raw = np.asarray(self._imu_result.orientations_deg[:, order], dtype=float)
            imu_reference = len(imu_raw) - 1 if reference[1] == "end" else 0
            imu_change = wrap_angle_difference_deg(imu_raw - imu_raw[imu_reference][None, :])
            base = observed_ids.index("S8")
            imu_change = wrap_angle_difference_deg(imu_change - imu_change[:, base, None])
            imu_change[np.isfinite(imu_change[:, base]), base] = 0.0

            video_change = holder_relative_orientation_changes_deg(
                tracking_result,
                reference_index=reference[0],
                x_anterior_sign=int(self.camera_anterior_sign.currentData()),
            )
            agreement = compare_holder_orientation_series(
                self._imu_result.time_s,
                imu_change,
                tracking_result.timestamps_s,
                video_change,
                observed_ids,
                synchronization=self._current_synchronization_model(),
                video_visible=tracking_result.valid,
                video_representation=self._video_representation_id(),
            )
            self._latest_orientation_agreement = agreement
            self.orientation_plot.set_series(
                [
                    PlotSeries(
                        np.asarray(agreement.imu_time_s),
                        np.asarray(agreement.signed_difference_deg[:, column]),
                        sensor_id,
                    )
                    for column, sensor_id in enumerate(observed_ids)
                    if sensor_id != "S8"
                ]
            )
            summaries = [
                f"{sensor_id} {agreement.per_sensor[sensor_id].rmse:.1f}°"
                for sensor_id in reversed(observed_ids)
                if sensor_id != "S8" and agreement.per_sensor[sensor_id].sample_count
            ]
            prefix = "Proxy RMSE: " + " · ".join(summaries) if summaries else "No synchronized overlap"
            self.orientation_metrics_label.setText(
                prefix
                + f" · video={self._video_representation_label()}"
                + " · video rear-edge rotation ≠ IMU smoothed tangent; distinct estimands, "
                "not accuracy · S8 is structural"
            )
        except (ImportError, AttributeError, KeyError, TypeError, ValueError) as exc:
            self._latest_orientation_agreement = None
            self.orientation_plot.clear()
            self.orientation_metrics_label.setText(
                f"Distinct holder-orientation proxy comparison unavailable: {exc}"
            )

    def set_imu_run(self, result: RunResult) -> None:
        from cervical_imu_lab.loading_diagnostics import loading_stage
        from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
        from cervical_imu_lab.services.estimator_branches import iter_estimator_branches
        from cervical_imu_lab.services.estimator_overlays import BRANCH_LABELS

        if self._imu_run is result and not getattr(self, "_restore_imu_binding_pending", False):
            return
        with loading_stage("Video IMU root semantic identity", nested_only=True, observe=False):
            identity = result_semantic_sha256(result)
        if identity == self._imu_identity and not getattr(self, "_restore_imu_binding_pending", False):
            return
        self._restore_imu_binding_pending = False
        previous = self._imu_run
        if previous is not None and self._imu_identity != identity:
            # Retain user-entered clock numbers, never another RUN's signal-fit confidence.
            self._synchronization_model = None
            self.sync_status.setText(
                "IMU RUN changed: review alignment; previous fit confidence is not reused."
            )
        self._imu_run = result
        self._imu_identity = identity
        with loading_stage("Video IMU estimator branch projection", nested_only=True, observe=False):
            self._imu_branches = iter_estimator_branches(result)
        with loading_stage("Video IMU branch semantic identities", nested_only=True, observe=False):
            self._imu_branch_identities = {
                key: result_semantic_sha256(branch) for key, branch in self._imu_branches.items()
            }
        saved = getattr(self, "_saved_imu_binding", None) or {}
        selected = (set(saved.get("selected_branch_ids", saved.get("branch_sha256", {})))
                    if saved.get("run_sha256") == identity
                    else set(self._imu_branches))
        with loading_stage("Video IMU selector population", nested_only=True, observe=False):
            self.imu_estimator_selector.clear()
            for key in self._imu_branches:
                self.imu_estimator_selector.add_check_item(
                    BRANCH_LABELS.get(key, key), key, checked=key in selected
                )
            self.imu_run_label.setText(f"IMU {result.run_id} · video tracking retained independently")
            self._imu_result = result
        with loading_stage("Video IMU comparison refresh", nested_only=True, observe=False):
            self._refresh_comparison()
        with loading_stage("Video IMU action state", nested_only=True, observe=False):
            self._update_action_state()

    def set_result(self, result: RunResult) -> None:
        self.set_imu_run(result)

    def clear_imu_run(self) -> None:
        self._imu_run = self._imu_result = None
        self._imu_branches = {}
        self._imu_identity = None
        self._imu_branch_identities = {}
        self.imu_estimator_selector.clear()
        self.imu_run_label.setText("No IMU RUN selected; video tracking is independent.")
        self._refresh_comparison()
        self._update_action_state()

    def _set_alignment_status(self, aligned: bool, detail: str) -> None:
        self.alignment_badge.setText("Aligned" if aligned else "Not Aligned")
        self.alignment_badge.setToolTip(detail)

    def _alignment_for_display(self):
        """Validate the active source without substituting coarse candidate windows."""
        from .video_tracking_scope import refresh_scope
        from .video_session_sources import sync_session_sources

        sync_session_sources(self)
        refresh_scope(self)
        try:
            if self._reader is None or not self._timestamps.size:
                raise ValueError("Open the trial's video to use its shared alignment.")
            if getattr(self, "_setup_alignment_review", ""):
                raise ValueError(self._setup_alignment_review + " Review Processing, then press Align.")
            if getattr(self, "shared_alignment_provider", None) is not None:
                record = self._draft_trial_alignment()
                source = "Current Processing mapping"
            else:
                record = (self._shared_trial_alignment() if self._imu_run is not None
                          else self._draft_trial_alignment())
                source = "Selected RUN's frozen mapping"
        except ValueError as exc:
            self._display_alignment_record = None
            self._set_alignment_status(False, str(exc))
            if hasattr(self, "shared_plots"):
                self.shared_plots.set_navigation_note(f"Navigation unavailable: {exc}")
            self._update_action_state()
            return None
        self._display_alignment_record = record
        self._update_action_state()
        note = ""
        if self._imu_run is not None:
            frozen = self._imu_run.context.get("trial_video_alignments", {}).get(
                self.trial_combo.currentData(), {})
            if record.get("alignment_sha256") != frozen.get("alignment_sha256"):
                note = (f"Navigation: Processing start {record['segment_start_s']:.3f} s. "
                        f"Comparisons: frozen RUN start {frozen.get('segment_start_s', 'unavailable')} s. "
                        "Create a fresh Preview/RUN to use the edited timing in calculations.")
        if hasattr(self, "shared_plots"):
            self.shared_plots.set_navigation_note(note)
        self._set_alignment_status(True, f"{source}: {record['segment_start_s']:.3f}–"
                                   f"{record['segment_end_s']:.3f} s, 1:1 timing. "
                                   "Aligned means a valid shared mapping, not independently verified "
                                   "hardware synchronization; scrubbing does not change the mapping.")
        return record

    def _estimator_visibility_changed(self):
        if hasattr(self, "shared_plots"):
            self.shared_plots.set_visible_branches(self.imu_estimator_selector.checked_data())
        else:
            self._refresh_comparison()

    def seek_candidate_event(self) -> None:
        """Compatibility entry point for the Align action."""
        # Explicit review of the current Processing mapping, not imported timing.
        self._setup_alignment_review = ""
        self._align_trial(update_tracking_bounds=True)
        if hasattr(self, "_mapping_publish_timer"):
            self._mapping_publish_timer.start()

    def _align_trial(self, *, update_tracking_bounds: bool) -> None:
        self.pause_playback()
        record = self._alignment_for_display()
        if record is None:
            self.sync_status.setText(f"Not Aligned: {self.alignment_badge.toolTip()}")
            self.statusMessage.emit(self.sync_status.text())
            return
        if self._active_worker is not None or self._active_model3d_worker is not None:
            self.statusMessage.emit("Video is busy; wait for processing to finish before aligning the frame.")
            return
        trial = self.trial_combo.currentData()
        start, stop = record["segment_start_s"], record["segment_end_s"]
        # Include the bracketing frames needed for exact endpoint interpolation.
        index = max(0, min(len(self._timestamps) - 1,
                           int(np.searchsorted(self._timestamps, start, side="right")) - 1))
        self.show_frame(index)
        if update_tracking_bounds and not hasattr(self, "shared_video_registry"):
            self.start_frame_spin.setValue(index)
            endpoint = min(len(self._timestamps) - 1,
                           int(np.searchsorted(self._timestamps, stop, side="left")))
            self.stop_frame_spin.setValue(max(index + 1, endpoint))
        elif update_tracking_bounds:
            self._tracking_scope_changed()
        self.sync_status.setText(
            f"{trial}: shared trial window {start:.3f}–{stop:.3f} s. "
            "Paused at the frame at or immediately before Segment start; "
            "the exact mapping and geometry-initialization frame are unchanged."
        )
        self.statusMessage.emit(self.sync_status.text())

    def estimate_synchronization(self) -> None:
        if getattr(self, "shared_alignment_provider", None) is not None or self._imu_run is not None:
            self.sync_status.setText("Edit Segment start in Processing; automatic clock fitting is disabled.")
            return
        imu = self._imu_angle_series()
        video = self._video_angle_series()
        if imu is None or video is None:
            self.sync_status.setText("Run an IMU trial and track a visible holder chain first.")
            return
        try:
            from cervical_imu_lab.video.synchronization import estimate_affine_alignment

            model = estimate_affine_alignment(
                imu[0],
                imu[1],
                video[0],
                video[1],
                initial_offset_s=self.sync_offset_s.value(),
                max_offset_adjustment_s=1.0,
            )
            fit_branch = str(self._imu_result.context.get("estimator_branch_id", "legacy_primary"))
            model = replace(model, diagnostics={
                **model.diagnostics,
                "fit_source_run_id": self._imu_run.run_id if self._imu_run is not None else None,
                "fit_source_run_sha256": self._imu_identity,
                "fit_source_branch_id": fit_branch,
                "fit_source_branch_sha256": self._imu_branch_identities.get(fit_branch),
                "fit_source_trial_id": self.trial_combo.currentData(),
                "fit_source_sampling": self._imu_result.diagnostics.get("video_comparison_sampling"),
                "shared_mapping_across_selected_estimators": True,
            })
            self._updating_synchronization = True
            try:
                self.sync_scale.setValue(float(model.scale))
                self.sync_offset_s.setValue(float(model.offset_s))
            finally:
                self._updating_synchronization = False
            self._synchronization_model = model
            self._refresh_comparison()
            confidence = float(getattr(model, "confidence", float("nan")))
            correlation = float(model.diagnostics.get("signal_correlation", float("nan")))
            normalized_rmse = float(model.diagnostics.get("normalized_signal_rmse", float("nan")))
            self.sync_status.setText(
                f"Signal-fitted using {fit_branch}: α={model.scale:.7f}, β={model.offset_s:.3f} s, "
                f"confidence={confidence:.2f}, correlation={correlation:.2f}, "
                f"normalized signal RMSE={normalized_rmse:.2f}. "
                "Timing uncertainty is not independently identifiable; the aligned signal "
                "cannot validate its own synchronization."
            )
        except Exception as exc:
            self.sync_status.setText(f"Cannot estimate robust video / IMU alignment: {exc}")

    def video_geometry_provider(self):
        """Build a read-only metric mapping snapshot for the Processing source selector."""
        if (self._reader is None or not self._video_sha256
                or "opencv" in str(getattr(self._reader.metadata, "backend", "")).lower()):
            raise ValueError("Open an original PTS-indexed scientific video in Video.")
        if self._validation_annotation_mode or self.ab_review_checkbox.isChecked():
            raise ValueError("Leave validation or paired review before preparing estimator geometry.")
        if self._active_worker is not None or self._active_model3d_worker is not None:
            raise ValueError("Wait for video processing to finish before preparing estimator geometry.")
        if not self._profile_ready():
            raise ValueError("Verify the measured holder dimensions and offsets in Video.")
        frame = self._annotation_frame_index
        if frame is None or not 0 <= frame < len(self._timestamps):
            raise ValueError("Choose an exact geometry reference frame in Video.")
        pairs = self._reference_holder_edges()
        if set(pairs) != set(SENSOR_IDS):
            raise ValueError(f"Geometry reference frame {frame}: map all eight visible holder edges.")
        # Never use live/tracked playhead centres as single-frame initial geometry.
        from cervical_imu_lab.video.models import HolderEdge
        from cervical_imu_lab.video.rigid_holder import sensor_centers_mm

        centers = sensor_centers_mm(
            tuple(HolderEdge(sensor, *pairs[sensor], frame_index=frame) for sensor in SENSOR_IDS),
            self.effective_holder_profile(), x_sign=int(self.camera_anterior_sign.currentData()),
        )
        annotation = {
            "reference_frame_index": self._annotation_frame_index,
            "edges": {
                sensor_id: {
                    "lower_xy": lower.tolist(),
                    "upper_xy": upper.tolist(),
                }
                for sensor_id, (lower, upper) in pairs.items()
            },
        }
        profile_payload = self._profile_payload()
        from cervical_imu_lab.video.geometry_policy import POLICY, effective_profile

        applied = self.geometry_assistance_checkbox.isChecked()
        annotation_hash = sha256(
            json.dumps(annotation, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        profile_hash = sha256(
            json.dumps(profile_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        metadata = {
            "geometry_source": "video_holder_geometry_referenced",
            "source_video": str(self._video_path) if self._video_path else "",
            "source_video_sha256": self._video_sha256,
            "reference_frame": self._annotation_frame_index,
            "reference_timestamp_s": (
                float(self._timestamps[self._annotation_frame_index])
                if self._annotation_frame_index is not None
                else None
            ),
            "units": "mm",
            "frame": "physiological",
            "coordinate_frame": "S8_relative_physiological_X_anterior_Y_cranial",
            "camera_anterior_x_sign": int(self.camera_anterior_sign.currentData()),
            "initialization_policy": "tracked_at_aligned_segment_start",
            "reference_role": "tracking_initialization_mapping",
            "investigator_reviewed": True,
            "annotation_sha256": annotation_hash,
            "holder_profile_sha256": profile_hash,
            "profile": profile_payload,
            "effective_profile": effective_profile(profile_payload, applied),
            "sensor_center_offset_applied": applied,
            "geometry_policy": POLICY,
            "independent_ground_truth": False,
            "initialization_shared_with_comparison": True,
        }
        from cervical_imu_lab.estimation.geometry_providers import VideoHolderGeometryProvider
        from cervical_imu_lab.services.processing_geometry import (
            validate_video_mapping,
        )

        provider = validate_video_mapping(
            VideoHolderGeometryProvider.from_centers_mm(centers, source_metadata=metadata)
        )
        return provider

    def apply_video_geometry(self) -> bool:
        if not self.apply_geometry_button.isEnabled() or self.adapter is None:
            return False
        try:
            provider = self.video_geometry_provider()
            self.adapter.set_geometry_provider(provider)
            metadata = provider.describe()
            self.geometry_source_label.setText(
                "Estimator geometry: video-derived holder proxy · shared baseline, not independent accuracy"
            )
            self.geometryProviderChanged.emit(metadata)
            self.statusMessage.emit(
                "Video-derived S8-relative metric holder geometry applied; rerun the IMU estimator."
            )
            return True
        except Exception as exc:
            self.geometry_source_label.setText(f"Cannot apply holder-derived initial geometry: {exc}")
            self.statusMessage.emit(f"Video-derived geometry was rejected: {exc}")
            return False

    def restore_workbook_geometry(self) -> None:
        if self.adapter is None or not hasattr(self.adapter, "reset_geometry_provider"):
            return
        try:
            self.adapter.reset_geometry_provider()
            self.geometry_source_label.setText("Estimator geometry: investigator workbook restored")
            self.geometryProviderChanged.emit({"geometry_source": "coordinate_workbook"})
            self.statusMessage.emit("Workbook geometry restored; rerun the IMU estimator.")
        except Exception as exc:
            self.geometry_source_label.setText(f"Cannot restore workbook geometry: {exc}")

    def _profile_payload(self) -> dict[str, object]:
        from .video_reference_edge import length

        return {
            **({"common_reference_edge": self._reference_edge_calibration,
                "reference_edge_length_px": length(self)}
               if getattr(self, "_reference_edge_calibration", None) is not None else {}),
            "name": self.profile_name.text(),
            "edge_height_mm": self.edge_height_mm.value(),
            "center_offset_parallel_mm": self.offset_parallel_mm.value(),
            "center_offset_normal_mm": self.offset_normal_mm.value(),
            "holder_pitch_mm": self.holder_pitch_mm.value() or None,
            "facing_sign": int(self.facing_combo.currentData()),
            "camera_anterior_x_sign": int(self.camera_anterior_sign.currentData()),
            "dimensions_verified": self.geometry_verified.isChecked(),
            "reference_posture": self.reference_posture.currentData(),
            "endpoint_sigma_px_assumed": self.endpoint_sigma_px.value(),
            "edge_height_sigma_mm": (
                self.edge_height_sigma_mm.value() if self.edge_height_sigma_mm.value() > 0.0 else None
            ),
            "center_offset_parallel_sigma_mm": (
                self.offset_parallel_sigma_mm.value() if self.offset_parallel_sigma_mm.value() > 0.0 else None
            ),
            "center_offset_normal_sigma_mm": (
                self.offset_normal_sigma_mm.value() if self.offset_normal_sigma_mm.value() > 0.0 else None
            ),
            "holder_symmetry_2d": str(self.holder_symmetry_combo.currentData() or "directed_edge"),
        }

    def _reference_holder_edges(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Return observations from the declared frame, never the playback frame."""

        reference = self._annotation_frame_index
        if reference is None:
            return {}
        edges: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if self._tracking_result is not None:
            matches = np.flatnonzero(np.asarray(self._tracking_result.frame_indices, dtype=int) == reference)
            if matches.size:
                sample = int(matches[0])
                for column, sensor_id in enumerate(self._tracking_result.sensor_ids):
                    if bool(self._tracking_result.valid[sample, column]):
                        pair = np.asarray(self._tracking_result.endpoints_xy[sample, column])
                        if np.all(np.isfinite(pair)):
                            edges[sensor_id] = (pair[0].copy(), pair[1].copy())
        edges.update({sensor: (lower.copy(), upper.copy()) for sensor, (lower, upper)
                      in getattr(self, "_mapped_reference_edges", {}).items()})
        if self._frame_index == reference and not getattr(self, "_mapped_reference_edges", {}):
            edges = {
                sensor_id: (lower.copy(), upper.copy())
                for sensor_id, (lower, upper) in self.canvas.annotation_edges().items()
                if self.canvas.is_holder_visible(sensor_id)
            }
        for sensor_id, correction in self._corrections.get(reference, {}).items():
            if not bool(correction.get("visible", False)):
                edges.pop(sensor_id, None)
                continue
            lower = np.asarray(correction.get("lower_xy", ()), dtype=float)
            upper = np.asarray(correction.get("upper_xy", ()), dtype=float)
            if lower.shape == (2,) and upper.shape == (2,) and np.isfinite((lower, upper)).all():
                edges[sensor_id] = (lower.copy(), upper.copy())
        return edges

    def session_payload(self) -> dict[str, object]:
        from .video_tracking_scope import capture_scope

        synchronization = self._session_synchronization_model()
        residual = float(getattr(synchronization, "residual_s", float("nan")))
        reference_edges = self._reference_holder_edges()
        temporal = None
        try:
            resolved_temporal = self._temporal_selection()
            temporal = (
                resolved_temporal.to_dict()
                if resolved_temporal is not None
                else self._temporal_selection_payload()
            )
        except (ImportError, TypeError, ValueError):
            temporal = self._temporal_selection_payload()
        spatial = None
        try:
            effective = self._effective_roi()
            if effective is not None:
                spatial = {
                    "locked_selection": effective[0].to_dict(),
                    "effective_processing_roi": effective[1].to_dict(),
                }
        except (ImportError, TypeError, ValueError):
            spatial = None
        source_metadata = None
        if self._reader is not None and hasattr(self._reader.metadata, "provenance"):
            source_metadata = self._reader.metadata.provenance(include_timestamps=True)
        neutral_payload = (
            self._neutral_analysis.to_dict()
            if self._neutral_analysis is not None and hasattr(self._neutral_analysis, "to_dict")
            else None
        )
        validation_manifest = None
        if self._validation_panel is not None:
            validation_manifest = self._validation_panel.validation_manifest_payload()
        return {
            "schema_version": "holder_edge_annotation.v2",
            "tracking_scope": capture_scope(self),
            "geometry_reference_trial_id": getattr(self, "_geometry_reference_trial_id", None),
            "imu_comparison_binding": self._comparison_binding,
            "source_video": str(self._video_path) if self._video_path else "",
            "source_video_sha256": self._video_sha256,
            "reference_frame_index": self._annotation_frame_index,
            "reference_timestamp_s": (
                float(self._timestamps[self._annotation_frame_index])
                if self._annotation_frame_index is not None and self._timestamps.size
                else None
            ),
            "display_frame_index": self._frame_index,
            "holder_profile": self._profile_payload(),
            "holder_edges": {
                sensor_id: {
                    "lower_xy": lower.tolist(),
                    "upper_xy": upper.tolist(),
                    "visible": True,
                    "source": (
                        "investigator_manual"
                        if sensor_id in self._corrections.get(self._annotation_frame_index or 0, {})
                        else "tracked_observation_at_declared_reference_frame"
                    ),
                }
                for sensor_id, (lower, upper) in reference_edges.items()
            },
            "manual_corrections": {str(frame): values for frame, values in self._corrections.items()},
            "source_video_metadata": source_metadata,
            "video_selection": {
                "spatial": spatial,
                "temporal": temporal,
                "transformations_are_separate": True,
                "source_video_trimmed_or_reencoded": False,
            },
            "preprocessing": self._preprocessing_payload(),
            "neutral_reference_analysis": {
                "outputs": neutral_payload,
                "later_neutral_candidates": [candidate.to_dict() for candidate in self._neutral_candidates],
                "cycles": [cycle.to_dict() for cycle in (self._cycle_analysis or ())],
                "every_candidate_requires_human_confirmation": True,
                "cycles_forced_through_neutral": False,
            },
            "paired_ab": {
                key: {
                    "run_id": pair.run_id,
                    "profile_a": pair.profile_a,
                    "profile_b": pair.profile_b,
                    "metrics": dict(pair.metrics),
                    "descriptor": dict(pair.descriptor),
                    "review_available": pair.review is not None,
                }
                for key, pair in self._ab_results.items()
            },
            "paired_ab_ui": {
                "selected_run_id": (
                    str(self.ab_result_combo.currentData())
                    if hasattr(self, "ab_result_combo") and self.ab_result_combo.currentData()
                    else None
                ),
                "dual_review_enabled": bool(
                    hasattr(self, "ab_review_checkbox") and self.ab_review_checkbox.isChecked()
                ),
            },
            "model3d_diagnostic": {
                "workspace_state": (
                    self._dedicated_model3d_workspace.session_state()
                    if getattr(self, "_dedicated_model3d_workspace", None) is not None
                    else None
                ),
                "available": self._model3d_bundle is not None,
                "bundle_sha256": (
                    None if self._model3d_bundle is None else str(self._model3d_bundle.bundle_sha256)
                ),
                "bundle_manifest": (
                    None if self._model3d_bundle is None else self._model3d_bundle.to_provider_dict()
                ),
                "artifact": (
                    None
                    if self._model3d_bundle_path is None
                    else {
                        "path": str(self._model3d_bundle_path),
                        "sha256": (
                            self._source_sha256(self._model3d_bundle_path)
                            if self._model3d_bundle_path.is_file()
                            else None
                        ),
                    }
                ),
                "cad_registration": (self.paired_review.model_viewer.cad_registration_payload()),
                "pose_configuration": (self.paired_review.model_viewer.pose_configuration_payload()),
                "display_settings": self.paired_review.model_viewer.display_settings(),
                "scientific_role": "diagnostic_sidecar_no_video_or_imu_write_back",
                "primary_tracking_corrected": False,
                "imu_corrected": False,
                "overlap_thresholds_are_validated": bool(
                    self._model3d_bundle is not None
                    and self._model3d_bundle.overlap.thresholds.validation_state == "validated_frozen"
                ),
            },
            "cross_backend_review_schedule": {
                "candidates": list(self._cross_backend_review_candidates),
                "trackers_averaged": False,
                "accuracy_claimed": False,
                "imu_used_for_selection": False,
            },
            "stage_e_validation_manifest": validation_manifest,
            "stage_e_manual_evidence": {
                "reviews": [asdict(review) for review in self._validation_reviews],
                "frame_metadata": list(self._validation_review_metadata),
                "isolated_from_tracker_keyframes": True,
                "method_output_hidden_during_annotation": True,
                "imu_used_for_selection": False,
            },
            "tracking_backend": str((self.backend_combo.currentData() or {}).get("id", "")),
            "tracking_backend_identity": {
                "schema": "separate_tracker_choices.v1",
                "backend_id": str((self.backend_combo.currentData() or {}).get("id", "")),
                "display_name": self.backend_combo.currentText(),
                "resolution": self._backend_identity_resolution,
                "compatibility_note": self._backend_identity_note,
                "saved_result_runtime": (
                    dict(getattr(self._tracking_result, "metadata", {}).get("runtime", {}))
                    if self._tracking_result is not None and
                    str(getattr(self._tracking_result, "backend_id", "")) ==
                    str((self.backend_combo.currentData() or {}).get("id", "")) else None
                ),
            },
            "use_temporal_smoothing": self.use_temporal_smoothing_checkbox.isChecked(),
            "offline_multipass_representation": str(
                self.multipass_representation_combo.currentData() or "fused"
            ),
            "trial_id": self.trial_combo.currentData(),
            "synchronization": {
                "scale": synchronization.scale,
                "offset_s": synchronization.offset_s,
                "method": synchronization.method,
                "confidence": synchronization.confidence,
                "residual_s": residual if np.isfinite(residual) else None,
                "diagnostics": dict(synchronization.diagnostics),
                "hardware_synchronized": False,
                "independently_verified": False,
            },
            "evidence": {
                "role": "holder_geometry_referenced_2d_proxy",
                "ground_truth": False,
                "participant_count": 1,
                "independent_camera_calibration": False,
            },
        }

    def _persist_ab_artifacts(
        self,
        payload: dict[str, object],
        *,
        artifact_directory: Path,
        relative_to: Path,
    ) -> None:
        """Attach immutable, checksummed paired arrays to a session or export manifest."""

        if not self._ab_results:
            return
        from cervical_imu_lab.video.ab_review import save_paired_ab_review
        from cervical_imu_lab.video.persistence import file_sha256

        paired_entries = payload.get("paired_ab")
        if not isinstance(paired_entries, dict):
            raise ValueError("paired A/B manifest has an unsupported structure")
        root = relative_to.expanduser().resolve()
        artifact_directory = artifact_directory.expanduser().resolve()
        artifact_directory.mkdir(parents=True, exist_ok=True)
        for run_id, pair in self._ab_results.items():
            if pair.review is None:
                continue
            if run_id not in paired_entries or not isinstance(paired_entries[run_id], dict):
                raise ValueError(f"paired A/B manifest is missing run {run_id}")
            paths = save_paired_ab_review(
                pair.review,
                artifact_directory,
                stem=f"paired_ab_{run_id}",
            )
            paths = dict(paths)
            for branch, geometry_output in (
                ("a", pair.geometry_evidence_a),
                ("b", pair.geometry_evidence_b),
            ):
                if geometry_output is None:
                    continue
                arrays_path = artifact_directory / (f"paired_ab_{run_id}_geometry_{branch}_evidence.npz")
                np.savez_compressed(arrays_path, **geometry_output.numeric_evidence())
                descriptor_path = artifact_directory / (
                    f"paired_ab_{run_id}_geometry_{branch}_descriptor.json"
                )
                descriptor_path.write_text(
                    json.dumps(
                        {
                            "schema": "cervical_imu_lab.paired_geometry_ab_evidence.v1",
                            "branch": branch.upper(),
                            "geometry_provenance": geometry_output.evidence.geometry_provenance,
                            "configuration": geometry_output.evidence.configuration,
                            "raw_source_result_preserved": True,
                            "model_only_enters_primary": False,
                            "missing_data_filled": False,
                            "cad_or_step_dependency": False,
                        },
                        indent=2,
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                paths[f"geometry_{branch}_arrays"] = arrays_path
                paths[f"geometry_{branch}_descriptor"] = descriptor_path
            for branch, multipass_output in (
                ("a", pair.multipass_evidence_a),
                ("b", pair.multipass_evidence_b),
            ):
                if multipass_output is None:
                    continue
                arrays: dict[str, np.ndarray] = {}
                for representation in multipass_output.available_representations():
                    for name, values in multipass_output.numeric_representation(representation).items():
                        arrays[f"{representation}__{name}"] = np.asarray(values)
                for name, values in multipass_output.quality_maps.numeric_maps().items():
                    arrays[f"quality__{name}"] = np.asarray(values)
                arrays_path = artifact_directory / (f"paired_ab_{run_id}_multipass_{branch}_evidence.npz")
                np.savez_compressed(arrays_path, **arrays)
                descriptor_path = artifact_directory / (
                    f"paired_ab_{run_id}_multipass_{branch}_descriptor.json"
                )
                descriptor_path.write_text(
                    json.dumps(
                        _stable_ab_value(
                            {
                                "schema": "cervical_imu_lab.paired_multipass_evidence.v1",
                                "branch": branch.upper(),
                                "metadata": dict(multipass_output.metadata),
                                "reacquisition_hypotheses": (multipass_output.reacquisition_hypotheses),
                                "template_updates": multipass_output.template_updates,
                                "missing_data_filled": False,
                                "imu_used_for_method_selection": False,
                            }
                        ),
                        indent=2,
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                paths[f"multipass_{branch}_arrays"] = arrays_path
                paths[f"multipass_{branch}_descriptor"] = descriptor_path
            artifact: dict[str, object] = {
                "schema": "cervical_imu_lab.paired_ab_artifact.v1",
                "run_id": run_id,
                "source_sha256": str(pair.review.source_sha256),
            }
            for name, path in paths.items():
                resolved = path.resolve()
                try:
                    relative = resolved.relative_to(root)
                except ValueError as exc:
                    raise ValueError("paired A/B artifact escaped its declared evidence root") from exc
                artifact[f"{name}_path"] = relative.as_posix()
                artifact[f"{name}_sha256"] = file_sha256(resolved)
            paired_entries[run_id]["artifact"] = artifact

    @staticmethod
    def _resolve_ab_artifact(root: Path, relative_path: object) -> Path:
        relative = Path(str(relative_path))
        if relative.is_absolute():
            raise ValueError("paired A/B artifact paths must remain relative to the session")
        resolved_root = root.expanduser().resolve()
        resolved = (resolved_root / relative).resolve()
        try:
            resolved.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError("paired A/B artifact path escapes the session directory") from exc
        if not resolved.is_file():
            raise ValueError(f"paired A/B artifact is missing: {resolved}")
        return resolved

    def _restore_ab_artifacts(
        self,
        payload: Mapping[str, object],
        *,
        session_path: Path,
    ) -> None:
        """Restore only checksummed pairs that match the active immutable source and timeline."""

        self._clear_ab_results()
        entries = payload.get("paired_ab", {})
        if not isinstance(entries, Mapping):
            raise ValueError("saved paired A/B registry has an unsupported structure")
        if not entries:
            return

        from cervical_imu_lab.video.ab_review import load_paired_ab_review
        from cervical_imu_lab.video.persistence import file_sha256
        from cervical_imu_lab.video.preprocessing import PreprocessingConfig

        restored: list[str] = []
        root = session_path.parent.resolve()
        for key, raw_entry in entries.items():
            if not isinstance(raw_entry, Mapping):
                raise ValueError(f"saved paired A/B run {key!r} has an invalid manifest")
            entry = dict(raw_entry)
            artifact = entry.get("artifact")
            if artifact is None:
                # Legacy metric-only pairs cannot support synchronized replay.
                continue
            if not isinstance(artifact, Mapping):
                raise ValueError(f"saved paired A/B run {key!r} has invalid artifact metadata")
            run_id = str(entry.get("run_id", key))
            if len(run_id) != 64 or run_id != str(key):
                raise ValueError("saved paired A/B run identifier is malformed")
            descriptor = dict(entry.get("descriptor") or {})
            descriptor_without_id = {name: value for name, value in descriptor.items() if name != "run_id"}
            if (
                str(descriptor.get("run_id", "")) != run_id
                or _ab_payload_sha256(descriptor_without_id) != run_id
            ):
                raise ValueError("saved paired A/B descriptor no longer matches its immutable run ID")
            if str(descriptor.get("source_sha256", "")) != str(self._video_sha256 or ""):
                raise ValueError("saved paired A/B run belongs to another source video")

            metadata_path = self._resolve_ab_artifact(root, artifact.get("metadata_path"))
            arrays_path = self._resolve_ab_artifact(root, artifact.get("arrays_path"))
            for name, artifact_path in (("metadata", metadata_path), ("arrays", arrays_path)):
                expected = str(artifact.get(f"{name}_sha256", ""))
                if len(expected) != 64 or file_sha256(artifact_path) != expected:
                    raise ValueError(f"saved paired A/B {name} checksum mismatch")
            review = load_paired_ab_review(metadata_path, arrays_path)
            if review.source_sha256 != str(self._video_sha256 or ""):
                raise ValueError("saved paired A/B trajectories do not match the active source")
            timeline = dict(descriptor.get("timeline") or {})
            frames = np.asarray(review.frame_indices, dtype=np.int64)
            timestamps = np.asarray(review.timestamps_s, dtype=np.float64)
            if (
                frames.size == 0
                or int(frames[0]) != int(timeline.get("start_frame", -1))
                or int(frames[-1]) != int(timeline.get("stop_frame", -1))
                or int(timeline.get("frame_count", -1)) != int(frames.size)
                or sha256(frames.tobytes() + timestamps.tobytes()).hexdigest()
                != str(timeline.get("frame_pts_digest_sha256", ""))
            ):
                raise ValueError("saved paired A/B arrays do not match their declared PTS timeline")
            metrics = dict(entry.get("metrics") or {})
            for suffix in ("a", "b"):
                configuration = dict(descriptor.get(f"configuration_{suffix}") or {})
                reconstructed = PreprocessingConfig.from_canonical_payload(configuration)
                expected_hash = str(descriptor.get(f"configuration_sha256_{suffix}", ""))
                if reconstructed.configuration_sha256 != expected_hash:
                    raise ValueError(f"saved paired A/B configuration {suffix.upper()} hash mismatch")
                if str(metrics.get(f"configuration_sha256_{suffix}", "")) != expected_hash:
                    raise ValueError(f"saved paired A/B metrics disagree with configuration {suffix.upper()}")
            pair = _PairedABResult(
                result_a=None,
                result_b=None,
                profile_a=str(entry.get("profile_a", "A")),
                profile_b=str(entry.get("profile_b", "B")),
                metrics=metrics,
                run_id=run_id,
                descriptor=descriptor,
                review=review,
            )
            self._register_ab_result(pair, select=False)
            restored.append(run_id)

        if not restored:
            return
        ui = dict(payload.get("paired_ab_ui") or {})
        selected = str(ui.get("selected_run_id") or restored[-1])
        if selected not in self._ab_results:
            selected = restored[-1]
        index = self.ab_result_combo.findData(selected)
        if index >= 0:
            self.ab_result_combo.setCurrentIndex(index)
        requested_dual = bool(ui.get("dual_review_enabled", False))
        self.ab_review_checkbox.setChecked(requested_dual)

    def _persist_model3d_artifact(
        self,
        payload: dict[str, object],
        artifact_path: Path,
        *,
        relative_to: Path,
    ) -> Path | None:
        if self._model3d_bundle is None:
            return None
        from cervical_imu_lab.video.model3d import save_model3d_bundle_zip

        destination = save_model3d_bundle_zip(self._model3d_bundle, artifact_path)
        descriptor = payload.get("model3d_diagnostic")
        if not isinstance(descriptor, dict):
            raise ValueError("model3d session descriptor has an unsupported structure")
        try:
            stored_path = str(destination.resolve().relative_to(relative_to.resolve()))
        except ValueError:
            stored_path = str(destination.resolve())
        descriptor["artifact"] = {
            "path": stored_path,
            "sha256": self._source_sha256(destination),
            "bundle_sha256": str(self._model3d_bundle.bundle_sha256),
        }
        self._model3d_bundle_path = destination
        return destination

    def _restore_model3d_artifact(
        self,
        payload: Mapping[str, object],
        *,
        session_path: Path,
    ) -> None:
        descriptor = payload.get("model3d_diagnostic")
        if not isinstance(descriptor, Mapping):
            return
        workspace = getattr(self, "_dedicated_model3d_workspace", None)
        if workspace is not None:
            workspace.refresh_sources()
            catalogue = descriptor.get("model_catalogue_artifact")
            if catalogue:
                from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle

                from .session_video import _relative_file

                catalogue_path = _relative_file(session_path.parent, catalogue["path"])
                if self._source_sha256(catalogue_path) != catalogue["sha256"]:
                    raise ValueError("CAD model catalogue checksum mismatch")
                from .session_load_io import load_data

                saved_library = load_data("Decode saved CAD model catalogue",
                                          load_tracking_bundle, catalogue_path)
                workspace.alignment_controller.restore_library(saved_library)
                # Install its selected mesh before workspace refresh can stash
                # controls from the outgoing (possibly empty) CAD panel.
                workspace.alignment_controller.refresh()
            workspace_state = descriptor.get("workspace_state")
            controls = (workspace_state.get("model_alignment", {}).get("controls")
                        if isinstance(workspace_state, Mapping) else None)
            if (not catalogue and not descriptor.get("artifact")
                    and isinstance(controls, Mapping) and not controls.get("mesh_identity")):
                # This source explicitly saved an unconfigured CAD workspace.
                # A previous source's live mesh/centre must not fill that absence.
                self._model3d_preview_asset = self._model3d_preview_mesh = None
                controller = workspace.alignment_controller
                controller.restore_library({"models": {}, "assignments": {}, "selected_model": None})
                controller._clear_asset_context()
            if isinstance(workspace_state, Mapping):
                workspace.restore_state(workspace_state)
                if isinstance(controls, Mapping) and workspace.alignment_controller._mesh is None:
                    workspace.alignment_controller.panel.restore_state(controls)
        artifact = descriptor.get("artifact")
        bundle = None
        candidate: Path | None = None
        if isinstance(artifact, Mapping) and artifact.get("path"):
            candidate = Path(str(artifact["path"])).expanduser()
            if not candidate.is_absolute():
                candidate = session_path.parent / candidate
            candidate = candidate.resolve()
            expected_hash = str(artifact.get("sha256") or "").lower()
            if not candidate.is_file():
                raise ValueError(f"saved model diagnostic artifact is missing: {candidate}")
            if len(expected_hash) != 64 or self._source_sha256(candidate) != expected_hash:
                raise ValueError("saved model diagnostic artifact hash does not match the session")
            from cervical_imu_lab.video.model3d import (
                assert_tracking_revision_binding,
                load_model3d_bundle_zip,
                tracking_result_sha256,
            )

            from .session_load_io import load_data

            bundle = load_data(
                "Decode and verify 3D sidecar", load_model3d_bundle_zip,
                candidate,
                expected_source_video_sha256=self._video_sha256,
            )
            expected_bundle_values = {
                str(descriptor.get("bundle_sha256") or ""),
                str(artifact.get("bundle_sha256") or ""),
            } - {""}
            if any(str(bundle.bundle_sha256) != value for value in expected_bundle_values):
                raise ValueError("saved model diagnostic bundle identity does not match the session")
            if workspace is not None and not isinstance(descriptor.get("workspace_state"), Mapping):
                # Older sessions predate the dedicated selector. Their verified
                # sidecar already binds an exact tracking input; do not default
                # to a newer revision merely because it is now available.
                workspace.restore_state({
                    "tracking_sha256": str(bundle.poses.tracking_result_sha256),
                    "video_sha256": str(bundle.source_video_sha256),
                    "tracking_revision_id": getattr(bundle.poses, "metadata", {}).get("tracking_revision_id"),
                    "tracking_mode": getattr(bundle.poses, "metadata", {}).get("tracking_revision_mode"),
                })
            active_tracking = self._model3d_tracking_result()
            if active_tracking is None and workspace is not None:
                raise ValueError("saved model diagnostic requires its exact tracking revision")
            if active_tracking is not None and (
                tracking_result_sha256(active_tracking)
                != str(bundle.poses.tracking_result_sha256)
            ):
                raise ValueError("saved model diagnostic belongs to another holder-tracking result")
            if active_tracking is not None:
                assert_tracking_revision_binding(bundle.poses, active_tracking)

        if bundle is not None and candidate is not None:
            self.set_model3d_series_context(
                bundle.poses,
                bundle.mesh,
                sensor_meshes=getattr(bundle, "sensor_meshes", None),
                overlap_report=bundle.overlap,
                cad_asset=bundle.cad_asset,
                source_sha256=bundle.source_video_sha256,
                show=False,
            )
            self._model3d_bundle = bundle
            self._model3d_bundle_path = candidate
            if workspace is not None:
                workspace.refresh_sidecar()
            self.set_model3d_processing_status(f"Loaded verified model diagnostic: {candidate.name}")
        else:
            registration = descriptor.get("cad_registration")
            pose = descriptor.get("pose_configuration")
            self._setting_model3d_configuration = True
            try:
                if isinstance(registration, Mapping) and registration.get("step_path"):
                    self.paired_review.model_viewer.set_cad_registration(registration)
                if isinstance(pose, Mapping):
                    self.paired_review.model_viewer.set_pose_configuration(pose)
            finally:
                self._setting_model3d_configuration = False
        display = descriptor.get("display_settings")
        if isinstance(display, Mapping):
            if workspace is None:
                self.paired_review.model_viewer.set_display_settings(display)
            else:
                workspace.restore_display_settings(display)
        # The 3D tab can already be visible while its saved video is loading.
        if workspace is not None and workspace.isVisible():
            workspace.refresh_current_frame()

    def save_session(self, path: Path | str) -> Path:
        from types import SimpleNamespace
        from .session_save_io import save_io

        destination = Path(path).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = self.session_payload()
        try:
            from cervical_imu_lab.video.persistence import save_annotation_session

            workspace = getattr(self, "_dedicated_model3d_workspace", None)
            if workspace is not None and workspace.alignment_controller.models:
                from cervical_imu_lab.persistence.hashing import hash_object
                from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle

                catalogue = workspace.alignment_controller.library_payload()
                catalogue_id = hash_object({
                    **catalogue,
                    "models": {key: {name: value for name, value in model.items()
                                     if name not in {"vertices_mm", "faces"}}
                               for key, model in catalogue["models"].items()},
                })
                catalogue_path = destination.with_name(f"{destination.stem}_cad_models_{catalogue_id[:16]}.zip")
                save_io("Saving assigned CAD models", save_tracking_bundle, catalogue, catalogue_path)
                payload["model3d_diagnostic"]["model_catalogue_artifact"] = {
                    "path": catalogue_path.name,
                    "sha256": save_io("Verifying assigned CAD models", self._source_sha256, catalogue_path),
                }

            # Worker callbacks receive plain data, never a live QWidget.
            artifacts = SimpleNamespace(_model3d_bundle=self._model3d_bundle,
                                        _source_sha256=self._source_sha256,
                                        _model3d_bundle_path=self._model3d_bundle_path,
                                        _ab_results=dict(self._ab_results))
            save_io("Saving video model sidecar", VideoTrackingWorkbench._persist_model3d_artifact,
                artifacts,
                payload,
                destination.parent
                / (
                    f"{destination.stem}_model3d_"
                    f"{self._model3d_bundle.bundle_sha256[:16]}.zip"
                    if self._model3d_bundle is not None
                    else f"{destination.stem}_model3d_diagnostic.zip"
                ),
                relative_to=destination.parent,
            )
            self._model3d_bundle_path = artifacts._model3d_bundle_path
            save_io("Saving video A/B evidence", VideoTrackingWorkbench._persist_ab_artifacts,
                artifacts,
                payload,
                artifact_directory=destination.parent / f"{destination.stem}_paired_ab",
                relative_to=destination.parent,
            )
            corrections = tuple(
                {"frame_index": frame, "sensor_id": sensor_id, **values}
                for frame, records in self._corrections.items()
                for sensor_id, values in records.items()
            )
            save_io("Saving video annotations", save_annotation_session,
                destination,
                payload,
                profile=self.holder_profile() if self._profile_ready() else None,
                video_metadata=self._reader.metadata if self._reader is not None else None,
                synchronization=self._session_synchronization_model(),
                tracking_result=self._tracking_result,
                corrections=corrections,
            )
        except ImportError:
            destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        self.statusMessage.emit(f"Saved holder annotation and geometry provenance: {destination}")
        return destination

    def load_session(self, path: Path | str, *, setup_payload=None) -> dict[str, object]:
        source = Path(path).expanduser().resolve()
        if setup_payload is not None:
            payload = setup_payload
        else:
            try:
                from cervical_imu_lab.video.persistence import load_annotation_session

                payload = load_annotation_session(source)
                if is_dataclass(payload):
                    payload = asdict(payload)
            except ImportError:
                payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("saved holder annotation session has an unsupported structure")
        session_envelope = dict(payload)
        payload = dict(payload.get("ui_state", payload.get("annotation", payload)))
        declared_video = str(payload.get("source_video", "")).strip()
        if not declared_video:
            raise ValueError("annotation session has no declared source video; holder identity is unsafe")
        video = Path(declared_video).expanduser().resolve()
        if not video.is_file():
            raise ValueError(
                f"annotation session source video is missing; refusing to apply coordinates "
                f"to another video: {video}"
            )
        digest = self._source_sha256(video)
        expected_digest = str(payload.get("source_video_sha256") or "").strip().lower()
        if len(expected_digest) != 64 or any(
            character not in "0123456789abcdef" for character in expected_digest
        ):
            raise ValueError(
                "annotation session has no valid source-video SHA-256 identity; "
                "legacy or unverifiable holder coordinates must be annotated again"
            )
        if digest != expected_digest:
            raise ValueError(
                "annotation session source-video SHA-256 mismatch; the footage has changed "
                "and saved holder coordinates cannot be reused safely"
            )
        if video != self._video_path and not self.open_video(video, restore_saved=False):
            raise ValueError(f"annotation session source video could not be decoded: {video}")
        if self._reader is None or self._video_path != video:
            raise ValueError("annotation session source video does not match the active decoder")
        if self._video_sha256 != digest:
            raise ValueError("annotation session footage changed since it was opened")

        reference = payload.get("reference_frame_index")
        if reference is not None:
            try:
                reference_index = int(reference)
            except (TypeError, ValueError) as exc:
                raise ValueError("annotation session reference frame is not an integer") from exc
            if not 0 <= reference_index < len(self._timestamps):
                raise ValueError("annotation session reference frame lies outside its declared video")
            expected_timestamp = payload.get("reference_timestamp_s")
            if expected_timestamp is not None and not np.isclose(
                float(expected_timestamp),
                float(self._timestamps[reference_index]),
                rtol=0.0,
                atol=1.0e-6,
            ):
                raise ValueError(
                    "annotation session reference presentation timestamp does not match its video"
                )

        profile = dict(payload.get("holder_profile", {}))
        self._reference_edge_calibration = None
        self.profile_name.setText(str(profile.get("name", "Investigator-measured holder")))
        self.edge_height_mm.setValue(float(profile.get("edge_height_mm", 0.0)))
        self.offset_parallel_mm.setValue(float(profile.get("center_offset_parallel_mm", 0.0)))
        self.offset_normal_mm.setValue(float(profile.get("center_offset_normal_mm", 0.0)))
        self.holder_pitch_mm.setValue(float(profile.get("holder_pitch_mm") or 0.0))
        facing = self.facing_combo.findData(int(profile.get("facing_sign", 1)))
        if facing >= 0:
            self.facing_combo.setCurrentIndex(facing)
        camera_sign = self.camera_anterior_sign.findData(int(profile.get("camera_anterior_x_sign", 1)))
        if camera_sign >= 0:
            self.camera_anterior_sign.setCurrentIndex(camera_sign)
        posture = self.reference_posture.findData(str(profile.get("reference_posture", "unknown")))
        if posture >= 0:
            self.reference_posture.setCurrentIndex(posture)
        self.endpoint_sigma_px.setValue(float(profile.get("endpoint_sigma_px_assumed", 1.0)))
        self.edge_height_sigma_mm.setValue(float(profile.get("edge_height_sigma_mm") or 0.0))
        self.offset_parallel_sigma_mm.setValue(float(profile.get("center_offset_parallel_sigma_mm") or 0.0))
        self.offset_normal_sigma_mm.setValue(float(profile.get("center_offset_normal_sigma_mm") or 0.0))
        symmetry_index = self.holder_symmetry_combo.findData(
            str(profile.get("holder_symmetry_2d", "directed_edge"))
        )
        if symmetry_index >= 0:
            self.holder_symmetry_combo.setCurrentIndex(symmetry_index)
        self.geometry_verified.setChecked(bool(profile.get("dimensions_verified", False)))
        preprocessing = dict(payload.get("preprocessing", {}))
        advanced = dict(preprocessing.get("advanced_parameters", {}))
        self.allow_learned_deviation_checkbox.setChecked(
            bool(advanced.get("learned_contract_deviation_explicit", False)))
        self._legacy_processing_mode = preprocessing.get("legacy_processing_mode",
                                                         preprocessing.get("processing_mode"))
        correction_mode = preprocessing.get("tapnext_correction_mode", "forward_backward")
        from cervical_imu_lab.video.plausibility import config_from_payload

        self._plausibility_configuration = config_from_payload(
            preprocessing.get("plausibility_configuration")).payload()
        self.allow_yellow_predictions.setChecked(bool(preprocessing.get("allow_yellow_predictions", False)))
        correction_index = self.correction_mode_combo.findData(correction_mode)
        if correction_index < 0:
            raise ValueError(f"Unsupported saved TAPNext correction mode: {correction_mode!r}")
        self.correction_mode_combo.setCurrentIndex(correction_index)
        saved_backend, backend_identity_note, backend_identity_resolution = _resolve_saved_backend_identity(
            payload, session_envelope
        )
        for index in range(self.backend_combo.count()):
            candidate = self.backend_combo.itemData(index) or {}
            if str(candidate.get("id", "")) == saved_backend:
                self.backend_combo.setCurrentIndex(index)
                break
        self.use_temporal_smoothing_checkbox.setChecked(bool(payload.get("use_temporal_smoothing", False)))
        multipass_representation = str(payload.get("offline_multipass_representation", "fused"))
        multipass_index = self.multipass_representation_combo.findData(multipass_representation)
        if multipass_index >= 0:
            self.multipass_representation_combo.setCurrentIndex(multipass_index)

        preprocessing = dict(payload.get("preprocessing", {}))
        profile_id = str(preprocessing.get("profile_id", "off"))
        if profile_id == "learned_native_rgb":
            profile_id = "off"  # Equivalent identity input; historical result metadata is untouched.
        profile_index = self.preprocessing_profile_combo.findData(profile_id)
        if profile_index >= 0:
            self.preprocessing_profile_combo.setCurrentIndex(profile_index)
        for combo, key, default in (
            (self.preview_representation_combo, "preview_representation", "original"),
            (self.preview_scope_combo, "preview_scope", "full"),
            (self.ab_profile_a_combo, "ab_profile_a", "off"),
            (self.ab_profile_b_combo, "ab_profile_b", "classical_clahe"),
        ):
            value = str(preprocessing.get(key, default))
            if value == "learned_native_rgb":
                value = "off"
            index = combo.findData(value)
            if index >= 0:
                combo.setCurrentIndex(index)
        for combo, key in (
            (self.model_input_resolution_combo, "model_input_resolution"),
            (self.ab_model_input_resolution_a_combo, "ab_model_input_resolution_a"),
            (self.ab_model_input_resolution_b_combo, "ab_model_input_resolution_b"),
        ):
            resolution_index = combo.findData(preprocessing.get(key))
            if resolution_index < 0:
                raise ValueError(f"Unsupported saved {key}: {preprocessing.get(key)!r}")
            combo.setCurrentIndex(resolution_index)
        scale_index = self.preprocessing_scale_combo.findData(float(preprocessing.get("scale", 1.0)))
        if scale_index >= 0:
            self.preprocessing_scale_combo.setCurrentIndex(scale_index)
        ab_spatial_index = self.ab_spatial_mode_combo.findData(
            str(preprocessing.get("ab_spatial_mode", "same"))
        )
        if ab_spatial_index >= 0:
            self.ab_spatial_mode_combo.setCurrentIndex(ab_spatial_index)
        self.roi_padding_spin.setValue(int(preprocessing.get("roi_padding_px", 24)))
        self.roi_fail_safe_checkbox.setChecked(bool(preprocessing.get("roi_fail_safe_expansion", True)))
        self.geometry_assistance_checkbox.setChecked(bool(preprocessing.get("geometry_assistance", True)))
        # Retired Stage G settings remain in historical payloads/results, but never
        # restore an active full-edge fitting option into the common-edge workflow.
        self.prepared_cache_checkbox.setChecked(bool(preprocessing.get("prepared_cache", True)))
        self.pass_cache_checkbox.setChecked(bool(preprocessing.get("reuse_pass_cache", True)))
        self.custom_preprocessing_checkbox.setChecked(bool(preprocessing.get("advanced_override", False)))
        advanced = dict(preprocessing.get("advanced_parameters", {}))
        self.clahe_clip_spin.setValue(float(advanced.get("clahe_clip_limit", 2.0)))
        self.clahe_tile_spin.setValue(int(advanced.get("clahe_tile_grid", 8)))
        self.denoise_sigma_spin.setValue(float(advanced.get("denoise_sigma", 0.8)))
        self.allow_learned_deviation_checkbox.setChecked(
            bool(advanced.get("learned_contract_deviation_explicit", False))
        )

        stage_e = dict(payload.get("stage_e_manual_evidence") or {})
        restored_reviews: list[object] = []
        if stage_e.get("reviews"):
            from cervical_imu_lab.video.validation_evidence import (
                AnnotationReview,
                FrameKey,
                ReferenceVisibility,
            )

            for row in stage_e.get("reviews", ()):
                if not isinstance(row, Mapping):
                    raise ValueError("Stage E review row has an unsupported structure")
                frame_key = dict(row.get("frame_key") or {})
                restored_reviews.append(
                    AnnotationReview(
                        frame_key=FrameKey(**frame_key),
                        pts=int(row["pts"]),
                        presentation_time_s=float(row["presentation_time_s"]),
                        sensor_id=str(row["sensor_id"]),
                        reviewer_id=str(row["reviewer_id"]),
                        review_session_id=str(row["review_session_id"]),
                        repeat_index=int(row["repeat_index"]),
                        visibility=ReferenceVisibility(str(row["visibility"])),
                        lower_xy=(
                            tuple(float(value) for value in row["lower_xy"])
                            if row.get("lower_xy") is not None
                            else None
                        ),
                        upper_xy=(
                            tuple(float(value) for value in row["upper_xy"])
                            if row.get("upper_xy") is not None
                            else None
                        ),
                        blinded_to_method_output=bool(row.get("blinded_to_method_output", True)),
                        notes=str(row.get("notes", "")),
                    )
                )
        self._verify_registered_review_sources({review.frame_key.series_id for review in restored_reviews})
        for review in restored_reviews:
            registered = self._corpus_sources.get(review.frame_key.series_id)
            if (
                registered is None
                or registered.identity is None
                or registered.identity.sha256 != review.frame_key.source_video_sha256
            ):
                raise ValueError(
                    "Stage E manual evidence does not match the registered immutable "
                    f"{review.frame_key.series_id} MOV source identity"
                )
            if review.frame_key.source_video_sha256 == self._video_sha256:
                source_frame = self._reader.frame(review.frame_key.frame_index)
                if int(source_frame.pts) != int(review.pts) or not np.isclose(
                    float(source_frame.timestamp_s),
                    float(review.presentation_time_s),
                    rtol=0.0,
                    atol=1.0e-9,
                ):
                    raise ValueError("Stage E review PTS does not match its immutable source frame")
        self._validation_reviews = restored_reviews
        self._validation_review_metadata = [
            dict(row) for row in stage_e.get("frame_metadata", ()) if isinstance(row, Mapping)
        ]
        self._refresh_validation_panel()

        selection = dict(payload.get("video_selection", {}))
        spatial = dict(selection.get("spatial") or {})
        locked_spatial = dict(spatial.get("locked_selection") or {})
        manual_roi = dict(locked_spatial.get("manual_roi_native_xywh") or {})
        if all(key in manual_roi for key in ("x", "y", "width", "height")):
            self.canvas.set_roi(
                (
                    float(manual_roi["x"]),
                    float(manual_roi["y"]),
                    float(manual_roi["width"]),
                    float(manual_roi["height"]),
                ),
                locked=bool(locked_spatial.get("locked", True)),
            )
            self.roi_lock_checkbox.setChecked(bool(locked_spatial.get("locked", True)))
        temporal = dict(selection.get("temporal") or {})
        if temporal:
            marker_payloads = {
                "analysis_start": temporal.get("analysis_start"),
                "neutral_start": dict(temporal.get("neutral_interval") or {}).get("start"),
                "neutral_reference": temporal.get("neutral_reference"),
                "neutral_end": dict(temporal.get("neutral_interval") or {}).get("end"),
                "movement_onset": temporal.get("movement_onset"),
                "movement_end": temporal.get("movement_end"),
                "analysis_stop": temporal.get("analysis_stop"),
            }
            if "markers" in temporal:
                marker_payloads = dict(temporal["markers"])
            self._marker_syncing = True
            try:
                for marker, marker_payload in marker_payloads.items():
                    if marker in self.marker_spins and isinstance(marker_payload, Mapping):
                        self.marker_spins[marker].setValue(int(marker_payload["frame_index"]))
                        self._analysis_markers[marker] = int(marker_payload["frame_index"])
            finally:
                self._marker_syncing = False
            self._refresh_temporal_status()

        if reference is not None and self._timestamps.size:
            self.show_frame(int(reference))
        edges = {}
        for sensor_id, entry in dict(payload.get("holder_edges", {})).items():
            if sensor_id in SENSOR_IDS and isinstance(entry, Mapping):
                edges[sensor_id] = (entry["lower_xy"], entry["upper_xy"])
        self._updating = True
        try:
            self.canvas.set_edges(edges, emit=False)
            self._mapped_reference_edges = {}
            self._set_annotation_reference_frame(
                int(reference) if reference is not None else None,
                preserve_saved_confirmation=True,
            )
            self._mapped_reference_edges = {
                sensor: (np.asarray(lower, dtype=float).copy(), np.asarray(upper, dtype=float).copy())
                for sensor, (lower, upper) in edges.items()
            }
            self._geometry_reference_trial_id = payload.get(
                "geometry_reference_trial_id", payload.get("trial_id", self.trial_combo.currentData()))
            self._corrections = {
                int(frame): dict(values)
                for frame, values in dict(payload.get("manual_corrections", {})).items()
            }
        finally:
            self._updating = False

        sync = dict(payload.get("synchronization", {}))
        self._updating_synchronization = True
        try:
            self.sync_scale.setValue(float(sync.get("scale", 1.0)))
            self.sync_offset_s.setValue(float(sync.get("offset_s", 0.0)))
        finally:
            self._updating_synchronization = False
        from cervical_imu_lab.video.synchronization import SynchronizationModel

        residual = sync.get("residual_s")
        self._synchronization_model = SynchronizationModel(
            scale=self.sync_scale.value(),
            offset_s=self.sync_offset_s.value(),
            confidence=float(sync.get("confidence", 0.0)),
            residual_s=float(residual) if residual is not None else float("nan"),
            method=str(sync.get("method", "investigator_manual_offset_unverified")),
            diagnostics=dict(sync.get("diagnostics", {})),
        )
        if temporal:
            first, last = self._analysis_bounds()
            for spin, value in ((self.start_frame_spin, first), (self.stop_frame_spin, last)):
                was_blocked = spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(was_blocked)
        elif self._annotation_frame_index is not None:
            self.start_frame_spin.setValue(self._annotation_frame_index)
        self._refresh_annotation_table()
        self._refresh_keyframe_status()
        self._refresh_centers()
        self._refresh_comparison()
        self._restore_ab_artifacts(payload, session_path=source)
        self._restore_model3d_artifact(payload, session_path=source)
        display_frame = int(payload.get("display_frame_index", reference or 0))
        if not 0 <= display_frame < len(self._timestamps):
            raise ValueError("annotation session display frame lies outside its declared video")
        self.show_frame(display_frame, fit=True)
        # A loaded session is an existing map to edit, never an implicit request
        # to place S1 (or resume an unrelated pre-load mapping/ROI gesture).
        self.canvas.set_mapping_target(None)
        self.canvas.set_roi_drawing_enabled(False)
        self.mapping_status.setText(
            "Loaded map · drag existing endpoints; select an unmapped holder to add it"
        )
        from .video_reference_edge import restore

        restore(self, profile.get("common_reference_edge"))
        self._backend_changed(self.backend_combo.currentIndex())
        self._backend_identity_note = backend_identity_note
        self._backend_identity_resolution = backend_identity_resolution
        if backend_identity_note:
            self.backend_note.setText(self.backend_note.text() + "\n" + backend_identity_note)
            self.tracking_status.setText(backend_identity_note)
        self._saved_imu_binding = payload.get("imu_comparison_binding")
        self._restore_imu_binding_pending = True
        if self._imu_run is not None and not getattr(self, "_defer_comparison_refresh", False):
            self.set_imu_run(self._imu_run)
        if "tracking_scope" in payload:
            from .video_tracking_scope import restore_scope

            restore_scope(self, payload["tracking_scope"])
        self.statusMessage.emit(f"Loaded investigator holder annotation session: {source}" +
                                (f" · {backend_identity_note}" if backend_identity_note else ""))
        return payload

    def _choose_save_session(self) -> None:
        filename, _filter = QFileDialog.getSaveFileName(
            self,
            "Save all Video + 3D setups (no results)",
            str(self.repo_root / "local app" / "artifacts" / "Video_3D_all_series.videosetup.json"),
            "Video setup (*.videosetup.json)",
        )
        if filename:
            try:
                from .video_setup import video_setup_path
                from .video_setup_collection import save_collection

                destination = video_setup_path(filename)
                # The native dialog confirmed the entered name, not a different
                # existing file reached by normalizing a legacy .json suffix.
                if destination != Path(filename) and destination.exists():
                    choice = QMessageBox.question(
                        self, "Replace Video setup?", f"{destination.name} already exists. Replace it?",
                        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                        QMessageBox.StandardButton.No,
                    )
                    if choice != QMessageBox.StandardButton.Yes:
                        return
                save_collection(self, destination)
            except Exception as exc:
                QMessageBox.critical(self, "Cannot save holder annotation", str(exc))

    def _choose_load_session(self) -> None:
        filename, _filter = QFileDialog.getOpenFileName(
            self,
            "Load Video + 3D setups (no results)",
            str(self.repo_root / "local app" / "artifacts"),
            "Video setup (*.videosetup.json);;Legacy video annotation (*.json)",
        )
        if filename:
            try:
                from .video_setup import load_video_setup

                load_video_setup(self, filename)
            except Exception as exc:
                QMessageBox.critical(self, "Cannot load holder annotation", str(exc))

    def _choose_export(self) -> None:
        if self._tracking_result is None or self._tapnext_baseline_selected():
            return
        directory = QFileDialog.getExistingDirectory(
            self,
            "Choose scientific video tracking export directory",
            str(self.repo_root / "local app" / "artifacts"),
        )
        if not directory:
            return
        try:
            from cervical_imu_lab.video.persistence import export_tracking_results

            destination = Path(directory)
            self._refresh_comparison()  # Export only evidence bound to the currently selected source.
            reference = self._video_reference_sample()
            # A paired endpoint can fall between video frames and its derived
            # sample index is NOT an index into the original tracking recording.
            # Independent tracking remains exportable when paired evidence is missing.
            tracking_reference_index = reference[0] if reference is not None else 0
            tracking_reference_role = ("direction_aware_tracking_endpoint" if reference is not None
                                       else "raw_tracking_reference_only; shared trial endpoint unavailable")
            if self._imu_run is not None and reference is not None:
                record = self._shared_trial_alignment()
                timestamp = record["segment_end_s" if reference[1] == "end" else "segment_start_s"]
                exact = np.flatnonzero(np.isclose(self._tracking_result.timestamps_s, timestamp,
                                                 rtol=0, atol=1e-9))
                if len(exact):
                    tracking_reference_index = int(exact[0])
                    tracking_reference_role = "exact_trial_endpoint_video_frame"
                else:
                    annotation = np.flatnonzero(
                        self._tracking_result.frame_indices == self._annotation_frame_index)
                    tracking_reference_index = int(annotation[0]) if len(annotation) else 0
                    tracking_reference_role = (
                        "raw_tracking_reference_only; paired metrics use interpolated shared trial endpoint")
            geometry = (
                self.adapter.current_geometry_metadata()
                if self.adapter is not None and hasattr(self.adapter, "current_geometry_metadata")
                else None
            )
            from .video_history_loading import resolve_tracking

            previous_revisions = (
                tuple(resolve_tracking(self, value) for value in self._tapnext_result_revisions)
                if self._tracking_result.backend_id == "tapnext" else ()
            )
            export_tracking_results(
                destination,
                self._tracking_result,
                comparison=self._latest_angle_agreement,
                sensor_comparison=self._latest_spatial_agreement,
                orientation_comparison=self._latest_orientation_agreement,
                synchronization=self._session_synchronization_model(),
                video_metadata=self._reader.metadata if self._reader is not None else None,
                geometry_metadata=geometry,
                reviewed_edges=self._corrections,
                reviewed_comparison_role=(
                    "held_out_single_rater_manual_disagreement"
                    if str(self._tracking_result.backend_id) in {
                        "tapir", "bootstapir", "tapir_online", "bootstapir_online", "cotracker3",
                        "tapnext_base", "bootstapnext",
                    }
                    else "manual_review_disagreement_not_independent_if_used_for_tracking"
                ),
                reference_index=tracking_reference_index,
                tracking_reference_role=tracking_reference_role,
                x_anterior_sign=int(self.camera_anterior_sign.currentData()),
                source_video_sha256=self._video_sha256,
                multipass_result=self._offline_multipass_result,
                geometry_assisted_tracking=self._geometry_assisted_tracking,
                tapnext_previous_revisions=previous_revisions,
            )
            manifest = self.session_payload()
            if self._comparison_binding is not None:
                from cervical_imu_lab.video.run_binding import export_branch_comparisons

                export_branch_comparisons(
                    destination, self._comparison_binding, self._latest_branch_agreements
                )
            self._persist_model3d_artifact(
                manifest,
                destination / "model3d_diagnostic_bundle.zip",
                relative_to=destination,
            )
            self._persist_ab_artifacts(
                manifest,
                artifact_directory=destination / "paired_ab_reviews",
                relative_to=destination,
            )
            (destination / "offline_video_analysis_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            if self._neutral_analysis is not None:
                np.savez_compressed(
                    destination / "neutral_referenced_video_outputs.npz",
                    frame_indices=np.asarray(self._neutral_analysis.frame_indices),
                    timestamps_s=np.asarray(self._neutral_analysis.timestamps_s),
                    position_delta_xy=np.asarray(self._neutral_analysis.position_delta_xy),
                    holder_orientation_delta_rad=np.asarray(
                        self._neutral_analysis.holder_orientation_delta_rad
                    ),
                    external_angle_delta_deg=np.asarray(self._neutral_analysis.external_angle_delta_deg),
                    sensor_ids=np.asarray(self._neutral_analysis.neutral.sensor_ids),
                )
            self.statusMessage.emit(f"Exported holder tracking and disagreement evidence: {destination}")
        except Exception as exc:
            QMessageBox.critical(self, "Video scientific export failed", str(exc))

    def shutdown(self, timeout_ms: int = 1600) -> bool:
        if hasattr(self, "_mapping_publish_timer"):
            self._mapping_publish_timer.stop()
        self.pause_playback()
        if hasattr(self, "paired_review"):
            self.paired_review.shutdown()
        self._cancel_event.set()
        self._model3d_cancel_event.set()
        self._pool.clear()
        self._model3d_pool.clear()
        tracking_complete = bool(self._pool.waitForDone(timeout_ms))
        model_complete = bool(self._model3d_pool.waitForDone(timeout_ms))
        if self._reader is not None and hasattr(self._reader, "close"):
            self._reader.close()
            self._reader = None
        return tracking_complete and model_complete
