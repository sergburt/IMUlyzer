"""Versioned disk protocol for optional isolated neural tracking runtimes.

The main application deliberately does not import PyTorch, JAX, model
repositories, or their binary dependencies.  A runtime receives an immutable
uint8 RGB frame spool plus the sixteen investigator-mapped endpoint queries and
returns point predictions.  Holder geometry is always reconstructed and
validated in the main application process.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

PROTOCOL_VERSION = 1
RUNTIME_ROOT_ENV = "CERVICAL_IMU_NEURAL_RUNTIME_ROOT"


def default_runtime_root() -> Path:
    """Return the optional-runtime root without creating or modifying it."""

    configured = os.environ.get(RUNTIME_ROOT_ENV, "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        return Path(local_app_data).expanduser().resolve() / "CervicalIMULab" / "runtimes"
    # Non-Windows fallback.  Neural runtimes and multi-gigabyte checkpoints
    # deliberately remain outside the application/project checkout.
    return Path.home().resolve() / ".local" / "share" / "CervicalIMULab" / "runtimes"


def _required_text(value: Any, label: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError(f"{label} is required")
    return text


def _required_file(value: Any, label: str) -> Path:
    path = Path(_required_text(value, label)).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{label} does not exist: {path}")
    return path


def _required_directory(value: Any, label: str) -> Path:
    path = Path(_required_text(value, label)).expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"{label} does not exist: {path}")
    return path


@dataclass(frozen=True, slots=True)
class NeuralRuntimeManifest:
    """A successfully installed and explicitly validated optional runtime."""

    backend_id: str
    model_variant: str
    python_executable: Path
    worker_script: Path
    repository_root: Path
    repository_url: str
    repository_commit: str
    checkpoint_path: Path
    checkpoint_sha256: str
    device: str
    validated: bool
    protocol_version: int = PROTOCOL_VERSION
    license_notice: str = ""
    runtime_versions: dict[str, str] = field(default_factory=dict)
    model_options: dict[str, Any] = field(default_factory=dict)
    manifest_path: Path | None = None

    def __post_init__(self) -> None:
        backend_id = _required_text(self.backend_id, "runtime backend id").lower()
        model_variant = _required_text(self.model_variant, "runtime model variant")
        python = _required_file(self.python_executable, "runtime Python executable")
        worker = _required_file(self.worker_script, "runtime worker script")
        repository = _required_directory(self.repository_root, "model repository root")
        checkpoint = _required_file(self.checkpoint_path, "model checkpoint")
        repository_url = _required_text(self.repository_url, "model repository URL")
        commit = _required_text(self.repository_commit, "model repository commit")
        digest = _required_text(self.checkpoint_sha256, "checkpoint SHA-256").lower()
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("checkpoint SHA-256 must contain exactly 64 hexadecimal characters")
        if int(self.protocol_version) != PROTOCOL_VERSION:
            raise ValueError(
                f"runtime protocol {self.protocol_version} is incompatible with {PROTOCOL_VERSION}"
            )
        if not self.validated:
            raise ValueError("runtime manifest has not passed its installation smoke test")
        device = _required_text(self.device, "runtime device").lower()
        if device not in {"cpu", "cuda"}:
            raise ValueError("runtime device must be 'cpu' or 'cuda'")
        object.__setattr__(self, "backend_id", backend_id)
        object.__setattr__(self, "model_variant", model_variant)
        object.__setattr__(self, "python_executable", python)
        object.__setattr__(self, "worker_script", worker)
        object.__setattr__(self, "repository_root", repository)
        object.__setattr__(self, "repository_url", repository_url)
        object.__setattr__(self, "repository_commit", commit)
        object.__setattr__(self, "checkpoint_path", checkpoint)
        object.__setattr__(self, "checkpoint_sha256", digest)
        object.__setattr__(self, "device", device)
        object.__setattr__(
            self,
            "runtime_versions",
            MappingProxyType({str(key): str(value) for key, value in self.runtime_versions.items()}),
        )
        object.__setattr__(self, "model_options", MappingProxyType(dict(self.model_options)))
        if self.manifest_path is not None:
            object.__setattr__(self, "manifest_path", Path(self.manifest_path).resolve())

    @classmethod
    def from_path(
        cls,
        path: Path | str,
        *,
        expected_backend_id: str | None = None,
        expected_manifest_sha256: str | None = None,
    ) -> NeuralRuntimeManifest:
        manifest_path = Path(path).expanduser().resolve()
        try:
            encoded = manifest_path.read_bytes()
            if (expected_manifest_sha256 is not None
                    and sha256(encoded).hexdigest() != expected_manifest_sha256):
                raise ValueError("runtime manifest snapshot SHA-256 mismatch")
            # Parse the very bytes checked above; do not reopen a mutable path.
            payload = json.loads(encoded.decode("utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read neural runtime manifest {manifest_path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("neural runtime manifest must contain one JSON object")
        # Portable registrations resolve against their own location, never the
        # process working directory. Existing absolute local installs are unchanged.
        def runtime_path(key: str) -> Path:
            value = Path(_required_text(payload[key], key)).expanduser()
            return value if value.is_absolute() else manifest_path.parent / value

        try:
            manifest = cls(
                backend_id=payload["backend_id"],
                model_variant=payload["model_variant"],
                python_executable=runtime_path("python_executable"),
                worker_script=runtime_path("worker_script"),
                repository_root=runtime_path("repository_root"),
                repository_url=payload["repository_url"],
                repository_commit=payload["repository_commit"],
                checkpoint_path=runtime_path("checkpoint_path"),
                checkpoint_sha256=payload["checkpoint_sha256"],
                device=payload["device"],
                validated=bool(payload.get("validated", False)),
                protocol_version=int(payload.get("protocol_version", -1)),
                license_notice=str(payload.get("license_notice", "")),
                runtime_versions=dict(payload.get("runtime_versions", {})),
                model_options=dict(payload.get("model_options", {})),
                manifest_path=manifest_path,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid neural runtime manifest {manifest_path}: {exc}") from exc
        if expected_backend_id is not None and manifest.backend_id != expected_backend_id:
            if (expected_backend_id == "bootstapir" and manifest.backend_id == "tapir"
                    and manifest.model_variant.lower() == "bootstapir"):
                # The original combined menu registered Boots weights under tapir.
                # Preserve its file and checkpoint while exposing its actual identity.
                manifest = replace(
                    manifest, backend_id="bootstapir",
                    model_options={**manifest.model_options, "registered_legacy_backend_id": "tapir"},
                )
            else:
                raise ValueError(
                    f"runtime manifest declares {manifest.backend_id!r}, expected {expected_backend_id!r}"
                )
        return manifest

    def public_provenance(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "backend_id": self.backend_id,
            "model_variant": self.model_variant,
            "repository_url": self.repository_url,
            "repository_commit": self.repository_commit,
            "checkpoint_sha256": self.checkpoint_sha256,
            "device": self.device,
            "license_notice": self.license_notice,
            "runtime_versions": dict(self.runtime_versions),
            "model_options": dict(self.model_options),
            "manifest_path": str(self.manifest_path) if self.manifest_path else "",
        }

    def serializable_payload(self) -> dict[str, Any]:
        """Exact reloadable runtime state, independent of its registration path."""
        payload = self.public_provenance()
        payload.pop("manifest_path")
        payload.update(
            python_executable=str(self.python_executable),
            worker_script=str(self.worker_script),
            repository_root=str(self.repository_root),
            checkpoint_path=str(self.checkpoint_path),
            validated=self.validated,
        )
        return payload

    def runtime_identity(self) -> dict[str, Any]:
        """Canonical JSON identity including paths/options, excluding snapshot path."""
        return json.loads(json.dumps(self.serializable_payload(), sort_keys=True, allow_nan=False))


def manifest_path_for(backend_id: str, root: Path | str | None = None) -> Path:
    runtime_root = default_runtime_root() if root is None else Path(root).expanduser().resolve()
    return runtime_root / backend_id / "manifest.json"


def load_runtime_manifest(
    backend_id: str,
    *,
    root: Path | str | None = None,
) -> NeuralRuntimeManifest | None:
    """Return a validated manifest, or ``None`` when no runtime was installed."""

    path = manifest_path_for(backend_id, root)
    if backend_id == "tapir":
        # New plain-TAPIR registration need not overwrite a legacy Boots manifest.
        plain_path = manifest_path_for("tapir_offline", root)
        if plain_path.is_file():
            path = plain_path
    elif backend_id == "bootstapir" and not path.is_file():
        legacy_path = manifest_path_for("tapir", root)
        if legacy_path.is_file():
            legacy = NeuralRuntimeManifest.from_path(legacy_path)
            if legacy.backend_id == "tapir" and legacy.model_variant.lower() == "bootstapir":
                path = legacy_path
    if not path.is_file():
        return None
    return NeuralRuntimeManifest.from_path(path, expected_backend_id=backend_id)


MODEL_WINDOW_BACKENDS = frozenset({
    "tapir", "bootstapir", "tapir_online", "bootstapir_online", "tapnext",
    "tapnext_base", "bootstapnext",
})


def with_model_input_resolution(
    manifest: NeuralRuntimeManifest, resolution: int | None,
) -> NeuralRuntimeManifest:
    """Resolve an explicit model window without mutating its registered runtime.

    TAPNext++ requires a distinct fine-tuned checkpoint for 512; its companion
    manifest is registered only after an inference smoke test. No implicit
    resizing of a fixed-resolution checkpoint is allowed.
    """
    if manifest.backend_id in {"tapnext_base", "bootstapnext"} and int(
        manifest.model_options.get("resolution", 256)
    ) != 256:
        raise ValueError(f"{manifest.backend_id} runtime must declare its native 256 × 256 model window")
    if resolution is None:
        return manifest
    if type(resolution) is not int or resolution not in {256, 512}:
        raise ValueError("model input resolution must be 256 or 512, or omitted for runtime default")
    if manifest.backend_id not in MODEL_WINDOW_BACKENDS:
        raise ValueError(f"{manifest.backend_id} does not support an explicit square model window")
    if manifest.backend_id in {"tapnext_base", "bootstapnext"} and resolution != 256:
        raise ValueError(
            f"{manifest.backend_id} supports only its native 256 × 256 model window; "
            "no validated 512 checkpoint is available for this variant"
        )
    selected = manifest
    if manifest.backend_id == "tapnext":
        registered_resolution = int(manifest.model_options.get("resolution", 256))
        if registered_resolution != resolution:
            if manifest.manifest_path is None:
                raise ValueError("TAPNext++ resolution change requires a registered matching checkpoint")
            filename = "manifest-512.json" if resolution == 512 else "manifest.json"
            companion = manifest.manifest_path.parent / filename
            if not companion.is_file():
                raise ValueError(
                    f"TAPNext++ {resolution} × {resolution} checkpoint is not installed and validated: "
                    f"{companion}"
                )
            selected = NeuralRuntimeManifest.from_path(companion, expected_backend_id="tapnext")
            if selected.model_variant.lower() not in {"tapnextpp", "tapnext++"} or int(
                selected.model_options.get("resolution", 256)
            ) != resolution:
                raise ValueError(
                    "TAPNext++ companion manifest does not declare the requested model resolution"
                )
            if selected.checkpoint_sha256 == manifest.checkpoint_sha256:
                raise ValueError("TAPNext++ 256/512 modes require their distinct trained checkpoints")
    return replace(selected, model_options={**selected.model_options, "resolution": resolution})


@dataclass(frozen=True, slots=True)
class NeuralInferenceRequest:
    backend_id: str
    frames_path: Path
    frame_shape: tuple[int, int, int, int]
    query_points_xy: NDArray[np.float64]
    frame_indices: NDArray[np.int64]
    timestamps_s: NDArray[np.float64]
    output_directory: Path
    manifest_path: Path
    request_id: str = field(default_factory=lambda: str(uuid4()))
    tapnext_corrections: dict[str, Any] | None = None
    model_input_resolution: int | None = None
    expected_runtime_manifest_sha256: str | None = None
    cache_context: dict[str, Any] | None = None
    reuse_pass_cache: bool = True

    def __post_init__(self) -> None:
        digest = self.expected_runtime_manifest_sha256
        if digest is not None and (
            len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("expected runtime manifest SHA-256 must be 64 lowercase hexadecimal characters")
        if self.model_input_resolution is not None and (
            type(self.model_input_resolution) is not int or self.model_input_resolution not in {256, 512}
        ):
            raise ValueError("model input resolution must be 256 or 512")
        if len(self.frame_shape) != 4 or self.frame_shape[-1] != 3:
            raise ValueError("neural RGB frame spool must have shape (frames, height, width, 3)")
        if any(int(value) <= 0 for value in self.frame_shape):
            raise ValueError("neural RGB frame dimensions must be positive")
        queries = np.asarray(self.query_points_xy, dtype=np.float64).copy()
        if queries.shape != (16, 2) or not np.isfinite(queries).all():
            raise ValueError("neural holder tracking requires exactly 16 finite endpoint queries")
        indices = np.asarray(self.frame_indices, dtype=np.int64).copy()
        timestamps = np.asarray(self.timestamps_s, dtype=np.float64).copy()
        if indices.shape != (self.frame_shape[0],):
            raise ValueError("request frame indices must match the frame spool")
        if timestamps.shape != indices.shape or not np.isfinite(timestamps).all():
            raise ValueError("request presentation timestamps must be finite and match frames")
        if np.any(indices < 0) or (len(indices) > 1 and np.any(np.diff(indices) <= 0)):
            raise ValueError("request frame indices must be non-negative and strictly increasing")
        if len(timestamps) > 1 and np.any(np.diff(timestamps) <= 0.0):
            raise ValueError("request presentation timestamps must be strictly increasing")
        request_id = _required_text(self.request_id, "neural request id")
        queries.setflags(write=False)
        indices.setflags(write=False)
        timestamps.setflags(write=False)
        object.__setattr__(self, "query_points_xy", queries)
        object.__setattr__(self, "frame_indices", indices)
        object.__setattr__(self, "timestamps_s", timestamps)
        object.__setattr__(self, "request_id", request_id)
        if self.tapnext_corrections is not None:
            from cervical_imu_lab.video.backends.tapnext_corrections import validate_correction_payload

            validate_correction_payload(
                self.tapnext_corrections, self.backend_id, indices, self.frame_shape[1:3]
            )

    def write_json(self, path: Path | str) -> Path:
        request_path = Path(path).resolve()
        payload = {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": self.request_id,
            "backend_id": self.backend_id,
            "frames_path": str(self.frames_path.resolve()),
            "frame_shape": list(self.frame_shape),
            "frame_dtype": "uint8",
            "query_points_xy": self.query_points_xy.tolist(),
            "frame_indices": self.frame_indices.tolist(),
            "timestamps_s": self.timestamps_s.tolist(),
            "output_directory": str(self.output_directory.resolve()),
            "manifest_path": str(self.manifest_path.resolve()),
        }
        if self.tapnext_corrections is not None:
            payload["tapnext_corrections"] = self.tapnext_corrections
        if self.cache_context is not None:
            payload["cache_context"] = self.cache_context
        payload["reuse_pass_cache"] = self.reuse_pass_cache
        if self.model_input_resolution is not None:
            payload["model_input_resolution"] = self.model_input_resolution
        if self.expected_runtime_manifest_sha256 is not None:
            payload["expected_runtime_manifest_sha256"] = self.expected_runtime_manifest_sha256
        request_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return request_path


@dataclass(frozen=True, slots=True)
class PointTrackingPrediction:
    """Raw point-model output before holder geometry is reconstructed."""

    tracks_xy: NDArray[np.float64]
    visible: NDArray[np.bool_]
    confidence: NDArray[np.float64]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        tracks = np.asarray(self.tracks_xy, dtype=np.float64).copy()
        visible = np.asarray(self.visible, dtype=np.bool_).copy()
        confidence = np.asarray(self.confidence, dtype=np.float64).copy()
        if tracks.ndim != 3 or tracks.shape[-1] != 2:
            raise ValueError("model point tracks must have shape (frames, points, 2)")
        if visible.shape != tracks.shape[:2] or confidence.shape != tracks.shape[:2]:
            raise ValueError("point visibility and confidence must match the track shape")
        if not np.isfinite(confidence).all() or np.any((confidence < 0.0) | (confidence > 1.0)):
            raise ValueError("model point confidence must be finite and lie in [0, 1]")
        if not np.isfinite(tracks[visible]).all():
            raise ValueError("model-visible point predictions must be finite")
        tracks.setflags(write=False)
        visible.setflags(write=False)
        confidence.setflags(write=False)
        object.__setattr__(self, "tracks_xy", tracks)
        object.__setattr__(self, "visible", visible)
        object.__setattr__(self, "confidence", confidence)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


WORKER_SOURCE_FILES = (
    "cervical_imu_lab/video/processing_log.py",
    "cervical_imu_lab/__init__.py",
    "cervical_imu_lab/video/__init__.py",
    "cervical_imu_lab/video/models.py",
    "cervical_imu_lab/video/backends/__init__.py",
    "cervical_imu_lab/video/backends/neural_protocol.py",
    "cervical_imu_lab/video/backends/neural_worker.py",
    "cervical_imu_lab/video/backends/tapnext_corrections.py",
    "cervical_imu_lab/video/backends/tapnext_cache.py",
    "cervical_imu_lab/video/backends/tapir_online.py",
    "cervical_imu_lab/video/backends/tapnext_original.py",
)


def isolated_worker_source_root() -> Path:
    """Find importable worker Python sources, including outside a frozen archive.

    External runtime Python cannot import modules stored in the GUI executable's
    PyInstaller archive. Its small, dependency-light source tree is bundled as
    data explicitly; model code and weights remain in the registered runtime.
    """
    if not getattr(sys, "frozen", False):
        return Path(__file__).resolve().parents[3]
    bundle_root = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)).resolve()
    source_root = bundle_root / "cervical_worker_source"
    missing = [name for name in WORKER_SOURCE_FILES if not (source_root / name).is_file()]
    if missing:
        raise RuntimeError(
            "frozen application is missing importable isolated-worker sources: " + ", ".join(missing)
        )
    return source_root


def current_worker_script() -> Path:
    return isolated_worker_source_root() / "cervical_imu_lab/video/backends/neural_worker.py"


def isolated_worker_command(manifest: NeuralRuntimeManifest, request_path: Path) -> list[str]:
    """Use module execution only for a verified standard worker; preserve customs.

    A frozen app may reuse a manifest registered by the source checkout. Require
    exact worker byte equality before routing that path to the bundled module;
    a matching filename or package suffix alone does not establish identity.
    """
    standard = current_worker_script()
    use_module = manifest.worker_script == standard
    if not use_module and getattr(sys, "frozen", False):
        use_module = manifest.worker_script.read_bytes() == standard.read_bytes()
    if use_module:
        return [
            str(manifest.python_executable),
            "-m",
            "cervical_imu_lab.video.backends.neural_worker",
            "--request",
            str(request_path),
        ]
    return [str(manifest.python_executable), str(manifest.worker_script), "--request", str(request_path)]


def isolated_python_environment(repository_root: Path) -> dict[str, str]:
    """Build a subprocess environment without importing a neural framework."""

    environment = dict(os.environ)
    source_root = str(isolated_worker_source_root())
    entries = (source_root, str(repository_root.resolve()))
    existing = environment.get("PYTHONPATH", "")
    if existing:
        entries += (existing,)
    environment["PYTHONPATH"] = os.pathsep.join(entries)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONUNBUFFERED"] = "1"
    return environment


@lru_cache(maxsize=16)
def _checkpoint_digest(path_text: str, size: int, modified_ns: int) -> str:
    del size, modified_ns
    digest = sha256()
    with Path(path_text).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tracking_compatibility_identity(manifest: NeuralRuntimeManifest) -> dict[str, Any]:
    """Compare execution content across installations while retaining absolute paths for launching."""
    verify_checkpoint_sha256(manifest)
    identity = manifest.public_provenance()
    identity.pop("manifest_path", None)
    worker = manifest.worker_script
    stat = worker.stat()
    identity["worker_sha256"] = _checkpoint_digest(str(worker), stat.st_size, stat.st_mtime_ns)
    return identity


def verify_checkpoint_sha256(manifest: NeuralRuntimeManifest) -> None:
    """Verify checkpoint bytes, cached only while size and mtime stay unchanged."""

    stat = manifest.checkpoint_path.stat()
    actual = _checkpoint_digest(
        str(manifest.checkpoint_path),
        int(stat.st_size),
        int(stat.st_mtime_ns),
    )
    if actual != manifest.checkpoint_sha256:
        raise ValueError(
            f"checkpoint SHA-256 mismatch for {manifest.backend_id}: "
            f"expected {manifest.checkpoint_sha256}, got {actual}"
        )


__all__ = [
    "PROTOCOL_VERSION",
    "NeuralInferenceRequest",
    "NeuralRuntimeManifest",
    "PointTrackingPrediction",
    "current_worker_script",
    "default_runtime_root",
    "isolated_python_environment",
    "isolated_worker_command",
    "isolated_worker_source_root",
    "load_runtime_manifest",
    "manifest_path_for",
    "verify_checkpoint_sha256",
]
