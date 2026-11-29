"""UI-facing data contracts for the cervical IMU scientific workbench.

The numerical package is intentionally not imported here.  Core estimators can
adapt their own domain objects to these small, immutable transfer objects and
the Qt layer can remain stable while algorithms evolve.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np


class RunMode(StrEnum):
    """Scientific status of a computation request/result."""

    PREVIEW = "preview"
    COMMITTED = "committed"


class EvidenceTier(StrEnum):
    """Evidence boundary rendered prominently by the workbench."""

    DEMO = "demo_internal"
    EXPLORATORY = "exploratory"
    SYNTHETIC_VERIFIED = "synthetic_verified"
    CORPUS_REGRESSION_VERIFIED = "corpus_regression_verified"
    VIDEO_REGISTERED = "video_registered"

    @property
    def display_name(self) -> str:
        return {
            EvidenceTier.DEMO: "DEMO · no numerical core",
            EvidenceTier.EXPLORATORY: "EXPLORATORY · no ground truth",
            EvidenceTier.SYNTHETIC_VERIFIED: "SYNTHETIC VERIFIED",
            EvidenceTier.CORPUS_REGRESSION_VERIFIED: "CORPUS REGRESSION VERIFIED",
            EvidenceTier.VIDEO_REGISTERED: "VIDEO REGISTERED · 2D context only",
        }[self]


ParameterKind = Literal["float", "int", "bool", "choice"]
ParameterRole = Literal["physical input", "calibration", "hyperparameter", "solver", "visualization"]


@dataclass(frozen=True, slots=True)
class ParameterSpec:
    """Declarative parameter definition shared by controls and run manifests."""

    key: str
    label: str
    group: str
    kind: ParameterKind
    default: float | int | bool | str
    unit: str = ""
    minimum: float | int | None = None
    maximum: float | int | None = None
    step: float | int | None = None
    decimals: int = 3
    choices: tuple[str, ...] = ()
    description: str = ""
    role: ParameterRole = "hyperparameter"
    advanced: bool = False

    def __post_init__(self) -> None:
        if not self.key or not self.label or not self.group:
            raise ValueError("parameter key, label, and group are required")
        if self.minimum is not None and self.maximum is not None:
            if self.minimum > self.maximum:
                raise ValueError(f"{self.key}: minimum exceeds maximum")
        if self.kind == "choice" and not self.choices:
            raise ValueError(f"{self.key}: choice parameter needs choices")
        if self.kind == "choice" and self.default not in self.choices:
            raise ValueError(f"{self.key}: default is not one of choices")


@dataclass(frozen=True, slots=True)
class TrialRecord:
    """One row in the project trial catalogue."""

    trial_id: str
    series: str
    direction: str
    duration_s: float
    sampling_hz: float
    sensor_count: int = 8
    included: bool = True
    qc_status: str = "not run"
    participant: str = "P01"
    session: str = "S01"
    mounting: str = "unchanged"
    source_path: Path | None = None
    evidence_note: str = "one participant / one session"


@dataclass(frozen=True, slots=True)
class RunRequest:
    """Complete input sent to a numerical adapter."""

    generation_id: int
    mode: RunMode
    parameters: Mapping[str, float | int | bool | str]
    selected_trials: tuple[str, ...]
    active_trial: str
    context: Mapping[str, Any] = field(default_factory=dict)
    requested_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass(frozen=True, slots=True, weakref_slot=True)
class RunResult:
    """Plot-agnostic numerical output consumed by the workbench.

    ``positions`` is ``(time, sensor, xyz)`` in the explicitly declared output
    frame. ``orientations_deg`` is ``(time, sensor)`` for the selected signed
    display tangent component; its convention must be declared in diagnostics.
    Full quaternion and covariance arrays can be exposed through ``arrays``
    without changing the UI contract.
    """

    generation_id: int
    run_id: str
    mode: RunMode
    evidence_tier: EvidenceTier
    algorithm_name: str
    algorithm_version: str
    frame: str
    position_unit: str
    angle_unit: str
    time_s: np.ndarray
    positions: np.ndarray
    orientations_deg: np.ndarray
    signal_series: Mapping[str, np.ndarray]
    trial_series: Mapping[str, np.ndarray]
    metrics: Mapping[str, float | int | str]
    diagnostics: Mapping[str, Any]
    parameters: Mapping[str, float | int | bool | str]
    context: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    arrays: Mapping[str, np.ndarray] = field(default_factory=dict)
    source_hashes: Mapping[str, str] = field(default_factory=dict)
    completed_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def __post_init__(self) -> None:
        time_s = np.asarray(self.time_s)
        positions = np.asarray(self.positions)
        orientations = np.asarray(self.orientations_deg)
        if time_s.ndim != 1 or time_s.size < 2:
            raise ValueError("time_s must be a 1D array with at least two samples")
        if positions.ndim != 3 or positions.shape[0] != time_s.size:
            raise ValueError("positions must have shape (time, sensor, xyz)")
        if positions.shape[2] != 3:
            raise ValueError("positions must contain xyz coordinates")
        if orientations.shape != positions.shape[:2]:
            raise ValueError("orientations_deg must have shape (time, sensor)")
        for name, values in self.signal_series.items():
            if np.asarray(values).shape[0] != time_s.size:
                raise ValueError(f"signal series {name!r} has the wrong length")
        for name, values in self.trial_series.items():
            if np.asarray(values).shape[0] != time_s.size:
                raise ValueError(f"trial series {name!r} has the wrong length")

    @property
    def sensor_count(self) -> int:
        return int(self.positions.shape[1])

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1] - self.time_s[0])


@dataclass(frozen=True, slots=True)
class ExportReceipt:
    """Files generated from one committed result."""

    run_id: str
    directory: Path
    files: tuple[Path, ...]


def canonical_parameter_values(
    specs: Sequence[ParameterSpec],
    values: Mapping[str, float | int | bool | str] | None = None,
) -> dict[str, float | int | bool | str]:
    """Return a complete and validated parameter mapping."""

    incoming = dict(values or {})
    known = {spec.key for spec in specs}
    unknown = set(incoming) - known
    if unknown:
        raise ValueError(f"unknown parameters: {', '.join(sorted(unknown))}")

    output: dict[str, float | int | bool | str] = {}
    for spec in specs:
        value = incoming.get(spec.key, spec.default)
        if spec.kind == "bool":
            value = bool(value)
        elif spec.kind == "int":
            value = int(value)
        elif spec.kind == "float":
            value = float(value)
        elif value not in spec.choices:
            raise ValueError(f"{spec.key}: invalid choice {value!r}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if spec.minimum is not None and value < spec.minimum:
                raise ValueError(f"{spec.key}: below minimum")
            if spec.maximum is not None and value > spec.maximum:
                raise ValueError(f"{spec.key}: above maximum")
        output[spec.key] = value
    return output
