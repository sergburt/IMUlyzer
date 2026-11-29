"""CoTracker3 isolated non-commercial research adapter."""

from __future__ import annotations

from cervical_imu_lab.video.backends.base import TrackingConfig
from cervical_imu_lab.video.backends.neural import NeuralPointTrackerBackend, PointPredictionRunner
from cervical_imu_lab.video.backends.neural_protocol import NeuralRuntimeManifest


class CoTracker3Tracker(NeuralPointTrackerBackend):
    backend_id = "cotracker3"
    display_name = "CoTracker3"
    prediction_source = "cotracker3_model_visible_prediction"

    def __init__(
        self,
        *,
        runtime: NeuralRuntimeManifest | None = None,
        predictor: PointPredictionRunner | None = None,
        config: TrackingConfig | None = None,
    ) -> None:
        if runtime is not None and runtime.model_variant.lower() not in {
            "cotracker3_online",
        }:
            raise ValueError("this bounded adapter requires 'cotracker3_online'")
        super().__init__(runtime=runtime, predictor=predictor, config=config)


__all__ = ["CoTracker3Tracker"]
