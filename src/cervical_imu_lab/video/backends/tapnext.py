"""Distinct original/Boots TAPNext and TAPNext++ isolated point trackers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from cervical_imu_lab.video.backends.base import TrackingConfig
from cervical_imu_lab.video.backends.neural import NeuralPointTrackerBackend, PointPredictionRunner
from cervical_imu_lab.video.backends.neural_protocol import NeuralRuntimeManifest
from cervical_imu_lab.video.backends.tapnext_corrections import tapnext_baseline_view
from cervical_imu_lab.video.models import HolderEdge


class TAPNextTracker(NeuralPointTrackerBackend):
    backend_id = "tapnext"
    display_name = "TAPNext++"
    prediction_source = "tapnext_model_visible_prediction"

    def __init__(
        self,
        *,
        runtime: NeuralRuntimeManifest | None = None,
        predictor: PointPredictionRunner | None = None,
        config: TrackingConfig | None = None,
    ) -> None:
        if runtime is not None and runtime.model_variant.lower() not in {
            "tapnextpp",
            "tapnext++",
        }:
            raise ValueError("this adapter requires the TAPNext++ ('tapnextpp') runtime")
        super().__init__(runtime=runtime, predictor=predictor, config=config)

    def track(
        self,
        frames,
        initial_edges,
        profile=None,
        *,
        reviewed_keyframes: Mapping[int, Sequence[HolderEdge]] | None = None,
        correction_agreement_threshold_px: float = 8.0,
        correction_mode: str = "forward_backward",
        **kwargs: Any,
    ):
        return super().track(
            frames,
            initial_edges,
            profile,
            _reviewed_keyframes=reviewed_keyframes,
            _correction_agreement_threshold_px=correction_agreement_threshold_px,
            _correction_mode=correction_mode,
            **kwargs,
        )


class TAPNextBaseTracker(NeuralPointTrackerBackend):
    """Original TAPNext weights; separate from the stable legacy ++ identifier."""

    backend_id = "tapnext_base"
    model_variant = "tapnext"
    display_name = "TAPNext Online / causal"
    prediction_source = "tapnext_base_model_visible_prediction"

    def __init__(
        self,
        *,
        runtime: NeuralRuntimeManifest | None = None,
        predictor: PointPredictionRunner | None = None,
        config: TrackingConfig | None = None,
    ) -> None:
        if runtime is not None:
            from cervical_imu_lab.video.backends.tapnext_original import validate_original_runtime

            validate_original_runtime(runtime)
            if runtime.model_variant.lower() != self.model_variant:
                raise ValueError(f"{self.display_name} requires runtime variant {self.model_variant!r}")
        super().__init__(runtime=runtime, predictor=predictor, config=config)

    def track(self, *args, reviewed_keyframes=None, **kwargs):
        if reviewed_keyframes or kwargs.get("_reviewed_keyframes"):
            raise ValueError(
                "reviewed correction passes are supported only by TAPNext++, not original TAPNext"
            )
        kwargs.pop("_reviewed_keyframes", None)
        return super().track(*args, **kwargs)


class BootsTAPNextTracker(TAPNextBaseTracker):
    backend_id = "bootstapnext"
    model_variant = "bootstapnext"
    display_name = "BootsTAPNext Online / causal"
    prediction_source = "bootstapnext_model_visible_prediction"


__all__ = ["TAPNextTracker", "TAPNextBaseTracker", "BootsTAPNextTracker", "tapnext_baseline_view"]
