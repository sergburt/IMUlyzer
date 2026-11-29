"""Interchangeable local video point-tracking backends.

Exports are lazy so the isolated learned-model worker can import its small disk
protocol without pulling SciPy, OpenCV, Qt, or another tracking backend into
that runtime.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORT_MODULES = {
    "AdvancedKLTConfig": "advanced_klt",
    "AdvancedKLTTracker": "advanced_klt",
    "BackendInfo": "base",
    "CoTracker3Tracker": "cotracker",
    "IsolatedNeuralRuntimeClient": "neural",
    "KLTTracker": "klt",
    "NeuralInferenceRequest": "neural_protocol",
    "NeuralPointTrackerBackend": "neural",
    "NeuralRuntimeManifest": "neural_protocol",
    "NeuralTrackingCancelled": "neural",
    "OfflineMultipassConfig": "offline_multipass",
    "OfflineMultipassKLTECCTracker": "offline_multipass",
    "OfflineMultipassResult": "offline_multipass",
    "PointPredictionRunner": "neural",
    "PointTrackingPrediction": "neural_protocol",
    "TAPIRTracker": "tapir",
    "BootsTAPIRTracker": "tapir",
    "TAPIROnlineTracker": "tapir",
    "BootsTAPIROnlineTracker": "tapir",
    "TAPNextTracker": "tapnext",
    "TAPNextBaseTracker": "tapnext",
    "BootsTAPNextTracker": "tapnext",
    "TrackingBackend": "base",
    "TrackingConfig": "base",
    "UnavailableTrackingBackend": "base",
    "get_backend": "registry",
    "list_backends": "registry",
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name: str) -> Any:
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(name)
    value = getattr(
        import_module(f"cervical_imu_lab.video.backends.{module_name}"),
        name,
    )
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
