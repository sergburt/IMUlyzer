"""Discover tracking backends without importing optional neural frameworks."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass

from cervical_imu_lab.video.backends.base import (
    BackendInfo,
    TrackingBackend,
    TrackingConfig,
    UnavailableTrackingBackend,
)
from cervical_imu_lab.video.backends.neural_protocol import (
    NeuralRuntimeManifest,
    load_runtime_manifest,
    manifest_path_for,
)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class _RuntimeStatus:
    manifest: NeuralRuntimeManifest | None
    reason: str


def _runtime_status(backend_id: str) -> _RuntimeStatus:
    """Inspect only the small manifest; checkpoint bytes are verified at execution."""

    try:
        manifest = load_runtime_manifest(backend_id)
    except (OSError, ValueError) as exc:
        return _RuntimeStatus(None, f"isolated runtime manifest is invalid: {exc}")
    if manifest is None:
        return _RuntimeStatus(
            None,
            "optional isolated runtime is not installed and validated; expected manifest at "
            f"{manifest_path_for(backend_id)}",
        )
    allowed_variants = {
        "tapir": {"tapir"},
        "bootstapir": {"bootstapir"},
        "tapir_online": {"tapir_online"},
        "bootstapir_online": {"bootstapir_online"},
        "tapnext": {"tapnextpp", "tapnext++"},
        "tapnext_base": {"tapnext"},
        "bootstapnext": {"bootstapnext"},
        "cotracker3": {"cotracker3_online"},
    }
    allowed = allowed_variants.get(backend_id)
    if allowed is not None and manifest.model_variant.lower() not in allowed:
        return _RuntimeStatus(
            None,
            f"isolated runtime variant {manifest.model_variant!r} is unsupported; "
            f"expected one of {sorted(allowed)}",
        )
    if backend_id in {"tapnext_base", "bootstapnext"}:
        from cervical_imu_lab.video.backends.tapnext_original import validate_original_runtime

        try:
            validate_original_runtime(manifest)
        except ValueError as exc:
            return _RuntimeStatus(None, f"isolated runtime is incompatible: {exc}")
    return _RuntimeStatus(manifest, "")


def list_backends() -> tuple[BackendInfo, ...]:
    """List truthful operational availability, not merely public repository existence."""

    has_cv2 = _has_module("cv2")
    tapir = _runtime_status("tapir")
    bootstapir = _runtime_status("bootstapir")
    tapir_online = _runtime_status("tapir_online")
    bootstapir_online = _runtime_status("bootstapir_online")
    tapnext = _runtime_status("tapnext")
    tapnext_base = _runtime_status("tapnext_base")
    bootstapnext = _runtime_status("bootstapnext")
    cotracker3 = _runtime_status("cotracker3")
    spatracker_installed = _has_module("spatracker") or _has_module("spatracker_v2")

    def spatial_reason() -> str:
        if not spatracker_installed:
            return "validated isolated SpatialTrackerV2 runtime is not installed"
        return "runtime detected; feasibility/compatibility gate has not passed"

    # Availability means a fully implemented and validated callable backend.
    # An importable dependency alone must never advertise an unfinished adapter.
    return (
        BackendInfo(
            id="klt",
            display_name="Enhanced KLT / rigid holder patch (OpenCV)",
            available=has_cv2,
            reason="" if has_cv2 else "OpenCV Python package is not installed",
            license_notice="Apache-2.0 OpenCV",
        ),
        BackendInfo(
            id="advanced_klt",
            display_name="Advanced KLT",
            available=has_cv2,
            reason="" if has_cv2 else "OpenCV Python package is not installed",
            license_notice="Apache-2.0 OpenCV",
            experimental=True,
        ),
        BackendInfo(
            id="offline_multipass_klt_ecc",
            display_name="Offline Multipass KLT/ECC",
            available=has_cv2,
            reason="" if has_cv2 else "OpenCV Python package is not installed",
            license_notice="Apache-2.0 OpenCV",
            experimental=True,
        ),
        BackendInfo(
            id="tapir",
            display_name="TAPIR Offline",
            available=tapir.manifest is not None,
            reason=tapir.reason,
            license_notice="Apache-2.0 software and released model checkpoints",
            experimental=True,
        ),
        BackendInfo(
            id="bootstapir",
            display_name="BootsTAPIR",
            available=bootstapir.manifest is not None,
            reason=bootstapir.reason,
            license_notice="Apache-2.0 software and released model checkpoints",
            experimental=True,
        ),
        BackendInfo(
            id="tapir_online",
            display_name="TAPIR Online / causal",
            available=tapir_online.manifest is not None,
            reason=tapir_online.reason,
            license_notice="Apache-2.0 software and released model checkpoints",
            experimental=True,
        ),
        BackendInfo(
            id="bootstapir_online",
            display_name="BootsTAPIR Online / causal",
            available=bootstapir_online.manifest is not None,
            reason=bootstapir_online.reason,
            license_notice="Apache-2.0 software and released model checkpoints",
            experimental=True,
        ),
        BackendInfo(
            id="tapnext_base",
            display_name="TAPNext Online / causal",
            available=tapnext_base.manifest is not None,
            reason=tapnext_base.reason,
            license_notice="Apache-2.0 software and released model checkpoints",
            experimental=True,
        ),
        BackendInfo(
            id="bootstapnext",
            display_name="BootsTAPNext Online / causal",
            available=bootstapnext.manifest is not None,
            reason=bootstapnext.reason,
            license_notice="Apache-2.0 software and released model checkpoints",
            experimental=True,
        ),
        BackendInfo(
            id="tapnext",
            display_name="TAPNext++",
            available=tapnext.manifest is not None,
            reason=tapnext.reason,
            license_notice="Apache-2.0 software and released model checkpoints",
            experimental=True,
        ),
        BackendInfo(
            id="cotracker3",
            display_name="CoTracker3",
            available=cotracker3.manifest is not None,
            reason=cotracker3.reason,
            license_notice="non-commercial research license; review before distribution",
            experimental=True,
        ),
        BackendInfo(
            id="spatialtrackerv2",
            display_name="SpatialTrackerV2",
            available=False,
            reason=spatial_reason(),
            license_notice="non-commercial research license; predicted depth is not measured truth",
            experimental=True,
        ),
    )


def available_backends() -> tuple[BackendInfo, ...]:
    return tuple(info for info in list_backends() if info.available)


def tracking_backend_specs() -> tuple[BackendInfo, ...]:
    """Compatibility alias for UI discovery and persisted backend provenance."""

    return list_backends()


def get_backend(backend_id: str, *, config: TrackingConfig | None = None) -> TrackingBackend:
    normalized = (
        backend_id.strip()
        .lower()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
        .replace("/", "")
    )
    aliases = {
        "lucaskanade": "klt",
        "advancedklt": "advanced_klt",
        "offlinemultipasskltecc": "offline_multipass_klt_ecc",
        "multipasskltecc": "offline_multipass_klt_ecc",
        "tapiroffline": "tapir",
        "tapironline": "tapir_online",
        "tapironlinecausal": "tapir_online",
        "bootstapironline": "bootstapir_online",
        "bootstapironlinecausal": "bootstapir_online",
        "tapnext++": "tapnext",
        "tapnextpp": "tapnext",
        "tapnextbase": "tapnext_base",
        "tapnextoriginal": "tapnext_base",
        "tapnextonline": "tapnext_base",
        "tapnextonlinecausal": "tapnext_base",
        "bootstapnextonline": "bootstapnext",
        "bootstapnextonlinecausal": "bootstapnext",
        "cotracker": "cotracker3",
        "spatrackerv2": "spatialtrackerv2",
        "spatracker": "spatialtrackerv2",
    }
    normalized = aliases.get(normalized, normalized)
    info = next((item for item in list_backends() if item.id == normalized), None)
    if info is None:
        raise KeyError(f"unknown holder point-tracking backend: {backend_id!r}")
    if info.id == "klt" and info.available:
        from cervical_imu_lab.video.backends.klt import KLTTracker

        return KLTTracker(config=config)
    if info.id == "advanced_klt" and info.available:
        from cervical_imu_lab.video.backends.advanced_klt import AdvancedKLTTracker

        return AdvancedKLTTracker(config=config)
    if info.id == "offline_multipass_klt_ecc" and info.available:
        from cervical_imu_lab.video.backends.offline_multipass import (
            OfflineMultipassKLTECCTracker,
        )

        return OfflineMultipassKLTECCTracker(config=config)
    if info.id in {"tapir", "bootstapir", "tapir_online", "bootstapir_online"} and info.available:
        from cervical_imu_lab.video.backends.tapir import (
            BootsTAPIROnlineTracker,
            BootsTAPIRTracker,
            TAPIROnlineTracker,
            TAPIRTracker,
        )

        runtime = _runtime_status(info.id).manifest
        if runtime is None:  # runtime may have been removed after discovery
            return UnavailableTrackingBackend(info)
        adapter = {
            "tapir": TAPIRTracker,
            "bootstapir": BootsTAPIRTracker,
            "tapir_online": TAPIROnlineTracker,
            "bootstapir_online": BootsTAPIROnlineTracker,
        }[info.id]
        return adapter(runtime=runtime, config=config)
    if info.id == "tapnext" and info.available:
        from cervical_imu_lab.video.backends.tapnext import TAPNextTracker

        runtime = load_runtime_manifest("tapnext")
        if runtime is None:
            return UnavailableTrackingBackend(info)
        return TAPNextTracker(runtime=runtime, config=config)
    if info.id in {"tapnext_base", "bootstapnext"} and info.available:
        from cervical_imu_lab.video.backends.tapnext import BootsTAPNextTracker, TAPNextBaseTracker

        runtime = _runtime_status(info.id).manifest
        if runtime is None:
            return UnavailableTrackingBackend(info)
        adapter = TAPNextBaseTracker if info.id == "tapnext_base" else BootsTAPNextTracker
        return adapter(runtime=runtime, config=config)
    if info.id == "cotracker3" and info.available:
        from cervical_imu_lab.video.backends.cotracker import CoTracker3Tracker

        runtime = load_runtime_manifest("cotracker3")
        if runtime is None:
            return UnavailableTrackingBackend(info)
        return CoTracker3Tracker(runtime=runtime, config=config)
    return UnavailableTrackingBackend(info)


__all__ = ["available_backends", "get_backend", "list_backends", "tracking_backend_specs"]
