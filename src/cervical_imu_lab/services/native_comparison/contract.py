"""Native paired IMU/video scientific data contracts."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Trial:
    trial_id: str
    bout: str
    direction: str  # "flexion" or "extension"; unclassified trials must not be guessed
    sensor_ids: tuple[str, ...]  # physical base-to-tip order
    time_s: np.ndarray  # physical IMU recording time, not normalized phase
    video_time_s: np.ndarray  # paired physical video PTS
    imu: np.ndarray  # (time, node, 2), mm; unavailable observations are NaN
    video: np.ndarray  # same shape, order, times and coordinate convention
    imu_angle: np.ndarray  # absolute endpoint-link angle, degrees
    video_angle: np.ndarray
    extras: dict = field(default_factory=dict)


@dataclass
class Bundle:
    run: Any
    trials: tuple[Trial, ...]
    datasets: tuple[dict, ...]
    provenance: dict
    extras: dict = field(default_factory=dict)


class Unavailable(ValueError):
    """An exact named scientific input is absent; no fallback or invented result."""


def checkpoint(cancel):
    if cancel.is_set():
        from concurrent.futures import CancelledError

        raise CancelledError()
