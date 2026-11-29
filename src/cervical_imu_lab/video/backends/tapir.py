"""Distinct offline and genuinely causal TAPIR-family adapters."""

from __future__ import annotations

from cervical_imu_lab.video.backends.base import TrackingConfig
from cervical_imu_lab.video.backends.neural import NeuralPointTrackerBackend, PointPredictionRunner
from cervical_imu_lab.video.backends.neural_protocol import NeuralRuntimeManifest


class TAPIRTracker(NeuralPointTrackerBackend):
    backend_id = "tapir"
    display_name = "TAPIR Offline"
    prediction_source = "tapir_model_visible_prediction"

    def __init__(
        self,
        *,
        runtime: NeuralRuntimeManifest | None = None,
        predictor: PointPredictionRunner | None = None,
        config: TrackingConfig | None = None,
    ) -> None:
        if runtime is not None and runtime.model_variant.lower() != self.backend_id:
            raise ValueError(f"{self.display_name} requires runtime variant {self.backend_id!r}")
        super().__init__(runtime=runtime, predictor=predictor, config=config)


class BootsTAPIRTracker(TAPIRTracker):
    backend_id = "bootstapir"
    display_name = "BootsTAPIR"
    prediction_source = "bootstapir_model_visible_prediction"


class TAPIROnlineTracker(TAPIRTracker):
    backend_id = "tapir_online"
    display_name = "TAPIR Online / causal"
    prediction_source = "tapir_online_model_visible_prediction"


class BootsTAPIROnlineTracker(TAPIRTracker):
    backend_id = "bootstapir_online"
    display_name = "BootsTAPIR Online / causal"
    prediction_source = "bootstapir_online_model_visible_prediction"


__all__ = ["TAPIRTracker", "BootsTAPIRTracker", "TAPIROnlineTracker", "BootsTAPIROnlineTracker"]
