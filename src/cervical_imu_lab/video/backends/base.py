"""Stable scientific interface shared by classical and neural point trackers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult

ProgressCallback = Callable[[int, int | None], None]
CancellationCallback = Callable[[], bool]


@dataclass(frozen=True, slots=True)
class TrackingConfig:
    """Explicit KLT and rigid-holder observability thresholds in image units."""

    window_size_px: int = 21
    pyramid_levels: int = 3
    maximum_iterations: int = 30
    termination_epsilon: float = 0.01
    minimum_eigenvalue: float = 1e-4
    maximum_forward_backward_px: float = 2.0
    maximum_photometric_error: float = 35.0
    # Rear edges in the retained videos are small and closely spaced.  This is
    # therefore a maximum, not a quota: the detector returns only distinct,
    # spatially distributed corners inside the holder-oriented patch.
    support_points_per_holder: int = 24
    support_search_radius_px: int = 7
    support_back_margin_px: int = 2
    support_minimum_distance_px: float = 1.5
    support_cross_holder_exclusion_px: float = 1.75
    minimum_observed_endpoints: int = 1
    minimum_valid_points: int = 2
    allow_support_only_pose: bool = True
    minimum_support_only_inliers: int = 4
    minimum_consensus_inlier_fraction: float = 0.50
    minimum_consensus_baseline_ratio: float = 0.10
    ransac_reprojection_px: float = 2.5
    minimum_edge_length_ratio: float = 0.65
    maximum_edge_length_ratio: float = 1.45
    maximum_frame_displacement_px: float = 12.0
    replenish_support_features: bool = True
    minimum_confidence_for_replenishment: float = 0.55
    enable_reference_correction: bool = True
    reference_correction_interval_frames: int = 12
    maximum_reference_correction_px: float = 8.0
    enable_edge_refinement: bool = False
    edge_refinement_search_radius_px: int = 3
    minimum_edge_refinement_confidence: float = 0.55
    minimum_edge_refinement_support: int = 8
    maximum_edge_refinement_shift_px: float = 1.5
    maximum_edge_refinement_angle_deg: float = 12.0
    progress_every_frames: int = 1
    assumed_frame_rate_hz: float | None = None

    def __post_init__(self) -> None:
        if self.window_size_px < 5 or self.window_size_px % 2 == 0:
            raise ValueError("Lucas-Kanade window size must be an odd integer of at least five pixels")
        if self.pyramid_levels < 0 or self.maximum_iterations <= 0:
            raise ValueError("Lucas-Kanade pyramid and iteration settings are invalid")
        if (
            self.support_points_per_holder < 0
            or self.support_search_radius_px <= 0
            or self.support_back_margin_px < 0
            or self.support_minimum_distance_px <= 0
            or self.support_cross_holder_exclusion_px <= 0
        ):
            raise ValueError("holder support-feature settings are invalid")
        if self.minimum_observed_endpoints not in {1, 2}:
            raise ValueError("at least one and at most two direct endpoint observations are required")
        if self.minimum_valid_points < 2:
            raise ValueError("at least two independent image features are needed for holder pose")
        if self.minimum_support_only_inliers < 2:
            raise ValueError("support-only holder pose requires at least two independent inliers")
        if not 0.0 < self.minimum_consensus_inlier_fraction <= 1.0:
            raise ValueError("holder consensus inlier fraction must lie in (0, 1]")
        if not 0.0 < self.minimum_consensus_baseline_ratio <= 1.0:
            raise ValueError("holder consensus baseline ratio must lie in (0, 1]")
        if not 0.0 <= self.minimum_confidence_for_replenishment <= 1.0:
            raise ValueError("support replenishment confidence must lie in [0, 1]")
        if self.reference_correction_interval_frames <= 0:
            raise ValueError("reference correction interval must be positive")
        if self.edge_refinement_search_radius_px <= 0 or self.minimum_edge_refinement_support < 2:
            raise ValueError("holder-edge refinement settings are invalid")
        if not 0.0 <= self.minimum_edge_refinement_confidence <= 1.0:
            raise ValueError("holder-edge refinement confidence must lie in [0, 1]")
        positive = np.asarray(
            (
                self.termination_epsilon,
                self.minimum_eigenvalue,
                self.maximum_forward_backward_px,
                self.maximum_photometric_error,
                self.ransac_reprojection_px,
                self.maximum_frame_displacement_px,
                self.maximum_reference_correction_px,
                self.maximum_edge_refinement_shift_px,
                self.maximum_edge_refinement_angle_deg,
            )
        )
        if not np.isfinite(positive).all() or np.any(positive <= 0.0):
            raise ValueError("holder tracking thresholds must be positive and finite")
        if not 0.0 < self.minimum_edge_length_ratio < self.maximum_edge_length_ratio:
            raise ValueError("holder edge-length validity thresholds must be ordered and positive")
        if self.progress_every_frames <= 0:
            raise ValueError("tracking progress interval must be positive")
        if self.assumed_frame_rate_hz is not None and (
            not np.isfinite(self.assumed_frame_rate_hz) or self.assumed_frame_rate_hz <= 0
        ):
            raise ValueError("explicitly assumed frame rate must be positive finite")


@dataclass(frozen=True, slots=True)
class BackendInfo:
    id: str
    display_name: str
    available: bool
    reason: str = ""
    license_notice: str = ""
    tracks_individual_points: bool = True
    experimental: bool = False

    @property
    def backend_id(self) -> str:
        return self.id


class TrackingBackend(ABC):
    """Common adapter for independently labelled initial holder-edge points."""

    backend_id: str
    display_name: str

    @abstractmethod
    def track(
        self,
        frames: Iterable[np.ndarray | Any],
        initial_edges: Sequence[HolderEdge],
        profile: HolderGeometryProfile | None = None,
        *,
        frame_indices: Sequence[int] | None = None,
        timestamps_s: Sequence[float] | None = None,
        progress: ProgressCallback | None = None,
        cancelled: CancellationCallback | None = None,
    ) -> TrackingResult:
        """Return observations and explicit validity without filling hidden holders."""


class UnavailableTrackingBackend(TrackingBackend):
    """Honest placeholder keeping future neural integrations discoverable."""

    def __init__(self, info: BackendInfo) -> None:
        self.info = info
        self.backend_id = info.id
        self.display_name = info.display_name

    def track(
        self,
        frames: Iterable[np.ndarray | Any],
        initial_edges: Sequence[HolderEdge],
        profile: HolderGeometryProfile | None = None,
        *,
        frame_indices: Sequence[int] | None = None,
        timestamps_s: Sequence[float] | None = None,
        progress: ProgressCallback | None = None,
        cancelled: CancellationCallback | None = None,
    ) -> TrackingResult:
        raise RuntimeError(
            f"{self.display_name} is not operational in the current environment: "
            f"{self.info.reason or 'its model adapter has not been installed and validated'}"
        )


__all__ = [
    "BackendInfo",
    "CancellationCallback",
    "ProgressCallback",
    "TrackingBackend",
    "TrackingConfig",
    "UnavailableTrackingBackend",
]
