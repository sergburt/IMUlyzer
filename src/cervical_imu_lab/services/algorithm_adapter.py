"""Adapter protocol plus a deterministic UI demonstration model.

The demonstration adapter is deliberately labelled as such.  It exists so the
workbench, concurrency, plotting, playback, and export paths can be exercised
before a numerical estimator is connected; it is not a scientific algorithm.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from hashlib import sha256
from threading import Event
from time import perf_counter
from typing import Protocol, runtime_checkable

import numpy as np

from cervical_imu_lab.coordinate_frames import physiological_frame_metadata

from .models import (
    EvidenceTier,
    ParameterSpec,
    RunMode,
    RunRequest,
    RunResult,
    TrialRecord,
    canonical_parameter_values,
)

ProgressCallback = Callable[[float, str], None]


@runtime_checkable
class WorkbenchAdapter(Protocol):
    """Minimal interface expected by :class:`WorkbenchWindow`."""

    @property
    def name(self) -> str: ...

    def parameter_specs(self) -> Sequence[ParameterSpec]: ...

    def trial_records(self) -> Sequence[TrialRecord]: ...

    def compute(
        self,
        request: RunRequest,
        cancel_event: Event,
        progress: ProgressCallback,
    ) -> RunResult: ...


class ComputationCancelled(RuntimeError):
    """Raised by an adapter after cooperative cancellation."""


def default_parameter_specs() -> tuple[ParameterSpec, ...]:
    """Parameters used by the demo and suitable as an integration example."""

    return (
        ParameterSpec(
            "base_anchor",
            "Base anchor",
            "Geometry",
            "choice",
            "C7/S8 fixed",
            choices=("C7/S8 fixed", "C7/S8 soft", "free translation"),
            description="World-frame observability assumption for the base node.",
            role="physical input",
        ),
        ParameterSpec(
            "mean_link_length_mm",
            "Mean link length",
            "Geometry",
            "float",
            24.0,
            unit="mm",
            minimum=5.0,
            maximum=60.0,
            step=0.5,
            decimals=1,
            description="Measured external sensor-to-sensor distance, not anatomy.",
            role="physical input",
        ),
        ParameterSpec(
            "planarity_weight",
            "Sagittal planarity",
            "Constraints",
            "float",
            0.75,
            minimum=0.0,
            maximum=1.0,
            step=0.05,
            decimals=2,
            description="Soft weight; zero permits unconstrained out-of-plane motion.",
            role="hyperparameter",
        ),
        ParameterSpec(
            "spatial_smoothness",
            "Spatial smoothness",
            "Constraints",
            "float",
            0.35,
            minimum=0.0,
            maximum=2.0,
            step=0.05,
            decimals=2,
            description="Penalty on abrupt changes between adjacent relative bends.",
            role="hyperparameter",
        ),
        ParameterSpec(
            "temporal_smoothness",
            "Temporal smoothness",
            "Constraints",
            "float",
            0.20,
            minimum=0.0,
            maximum=2.0,
            step=0.05,
            decimals=2,
            description="Penalty on frame-to-frame state acceleration.",
            role="hyperparameter",
        ),
        ParameterSpec(
            "acceleration_weight",
            "Acceleration factor",
            "Sensor model",
            "float",
            0.15,
            minimum=0.0,
            maximum=2.0,
            step=0.05,
            decimals=2,
            description="Relative weight of linear-acceleration consistency.",
            role="hyperparameter",
        ),
        ParameterSpec(
            "gyro_noise_deg_s",
            "Gyro noise",
            "Sensor model",
            "float",
            0.67,
            unit="deg/s RMS",
            minimum=0.01,
            maximum=10.0,
            step=0.05,
            decimals=2,
            description="Calibration-derived noise term; do not tune on validation data.",
            role="calibration",
        ),
        ParameterSpec(
            "robust_loss",
            "Robust loss",
            "Solver",
            "choice",
            "Huber",
            choices=("Linear", "Huber", "Cauchy"),
            description="Residual loss used for contaminated measurements.",
            role="solver",
        ),
        ParameterSpec(
            "solver_iterations",
            "Maximum iterations",
            "Solver",
            "int",
            60,
            minimum=5,
            maximum=500,
            step=5,
            description="Committed runs must report convergence separately.",
            role="solver",
            advanced=True,
        ),
        ParameterSpec(
            "preview_phase_points",
            "Preview phase samples",
            "Display",
            "int",
            161,
            minimum=41,
            maximum=401,
            step=20,
            description="Display-only reduction used for interactive preview.",
            role="visualization",
            advanced=True,
        ),
        ParameterSpec(
            "show_uncertainty",
            "Show sensitivity envelope",
            "Display",
            "bool",
            True,
            description="Demo envelope is not a calibrated confidence interval.",
            role="visualization",
        ),
    )


def _demo_trials() -> tuple[TrialRecord, ...]:
    directions = {
        "E1": ("E-to-F", "F-to-E", "E-to-F", "F-to-E", "E-to-F", "F-to-E", "E-to-F"),
        "E2": ("E-to-F", "F-to-E", "E-to-F", "F-to-E", "E-to-F", "F-to-E", "E-to-F"),
        "E3": ("E-to-F", "F-to-E", "E-to-F", "F-to-E", "E-to-F", "E-to-F", "F-to-E", "E-to-F"),
    }
    records: list[TrialRecord] = []
    for series, series_directions in directions.items():
        for index, direction in enumerate(series_directions, start=1):
            duration = 7.2 + 0.31 * ((index * 3 + int(series[1])) % 9)
            records.append(
                TrialRecord(
                    trial_id=f"{series}_{index}",
                    series=series,
                    direction=direction,
                    duration_s=duration,
                    sampling_hz=148.148148,
                    qc_status="demo only",
                )
            )
    return tuple(records)


class DemoWorkbenchAdapter:
    """Deterministic visual fixture, never a source of scientific conclusions."""

    name = "Deterministic UI demonstration"

    def __init__(self) -> None:
        self._specs = default_parameter_specs()
        self._trials = _demo_trials()

    def parameter_specs(self) -> Sequence[ParameterSpec]:
        return self._specs

    def trial_records(self) -> Sequence[TrialRecord]:
        return self._trials

    def compute(
        self,
        request: RunRequest,
        cancel_event: Event,
        progress: ProgressCallback,
    ) -> RunResult:
        started = perf_counter()
        values = canonical_parameter_values(self._specs, request.parameters)
        progress(0.04, "Validating UI demonstration request")
        if cancel_event.is_set():
            raise ComputationCancelled("request cancelled before computation")

        active = next(
            (trial for trial in self._trials if trial.trial_id == request.active_trial),
            self._trials[0],
        )
        if request.mode is RunMode.PREVIEW:
            n_time = int(values["preview_phase_points"])
        else:
            n_time = max(501, int(round(active.duration_s * active.sampling_hz / 2)))
        time_s = np.linspace(0.0, active.duration_s, n_time, dtype=np.float64)
        phase = time_s / max(active.duration_s, np.finfo(float).eps)

        link_mean = float(values["mean_link_length_mm"])
        planarity = float(values["planarity_weight"])
        spatial = float(values["spatial_smoothness"])
        temporal = float(values["temporal_smoothness"])
        accel_weight = float(values["acceleration_weight"])
        selected = request.selected_trials or (active.trial_id,)

        progress(0.20, "Generating labelled demonstration fields")
        trial_deflection_series: dict[str, np.ndarray] = {}
        for offset, trial_id in enumerate(selected):
            if cancel_event.is_set():
                raise ComputationCancelled("request cancelled")
            digest = sha256(trial_id.encode("utf-8")).digest()
            amplitude = 31.0 + (digest[0] / 255.0 - 0.5) * 5.0
            phase_shift = (digest[1] / 255.0 - 0.5) * 0.045
            shaped = np.sin(np.pi * np.clip(phase + phase_shift, 0.0, 1.0) / 2.0) ** 1.32
            local = 1.25 * np.sin(2.0 * np.pi * phase + digest[2] / 255.0)
            # The real adapter stores every comparison trace on an extension-to-flexion
            # phase, including time-reversed F-to-E recordings.  Keep the UI fixture on
            # that same contract so direction filters change membership, not curve sign.
            trial_deflection_series[trial_id] = amplitude * shaped + local
            progress(0.20 + 0.25 * (offset + 1) / len(selected), f"Prepared {trial_id}")

        primary_deflection = trial_deflection_series.get(
            active.trial_id,
            next(iter(trial_deflection_series.values())),
        )
        node_fraction = np.linspace(1.0, 0.0, 8, dtype=np.float64)
        spatial_shape = node_fraction[None, :] ** (1.0 + 0.35 * spatial)
        distributed = 2.2 * np.sin(np.pi * phase[:, None]) * np.sin(np.pi * node_fraction[None, :])
        deflections = primary_deflection[:, None] * spatial_shape + distributed / (1.0 + temporal)

        progress(0.53, "Building external sensor-chain coordinates")
        positions = np.zeros((n_time, 8, 3), dtype=np.float64)
        link_scale = np.array((1.02, 1.06, 1.04, 1.00, 1.02, 1.08, 1.00)) * link_mean
        for node in range(6, -1, -1):
            theta = np.deg2rad(deflections[:, node])
            positions[:, node, 0] = positions[:, node + 1, 0] + link_scale[node] * np.sin(theta)
            positions[:, node, 1] = positions[:, node + 1, 1] + link_scale[node] * np.cos(theta)
            positions[:, node, 2] = (
                (1.0 - planarity)
                * 3.0
                * np.sin(2.0 * np.pi * phase + node * 0.31)
                * np.sin(np.pi * node_fraction[node])
            )

        # Standard output tangents are counter-clockwise positive from +X.  An
        # anterior deflection from the cranial +Y axis is therefore negative.
        orientations = -deflections
        trial_series = {
            trial_id: -values for trial_id, values in trial_deflection_series.items()
        }
        primary = trial_series.get(active.trial_id, next(iter(trial_series.values())))
        gyro = np.gradient(orientations[:, 0], time_s, edge_order=1)
        acc_proxy = 1.0 + 0.015 * accel_weight * np.gradient(gyro, time_s, edge_order=1)
        constraint_residual = np.std(np.diff(orientations, axis=1), axis=1) / (5.0 + 7.0 * spatial)
        sensitivity = (1.2 + 2.5 * (1.0 - planarity) + 0.35 * spatial + 0.25 * temporal) * np.sin(
            np.pi * phase
        )

        progress(0.82, "Calculating demonstration diagnostics")
        trial_stack = np.stack(tuple(trial_series.values()), axis=0)
        median = np.median(trial_stack, axis=0)
        repeatability_rms = float(np.sqrt(np.mean((trial_stack - median) ** 2)))
        metrics = {
            "repeatability_rms_deg": repeatability_rms,
            "constraint_rms_deg": float(np.sqrt(np.mean(constraint_residual**2))),
            "peak_external_angle_deg": float(np.max(np.abs(primary))),
            "selected_trial_count": len(selected),
            "converged": "demo",
            "compute_ms": round((perf_counter() - started) * 1000.0, 2),
        }
        parameter_json = json.dumps(dict(values), sort_keys=True, separators=(",", ":"))
        digest = sha256((request.active_trial + parameter_json).encode("utf-8")).hexdigest()
        if request.mode is RunMode.PREVIEW:
            run_id = f"PREVIEW-G{request.generation_id}"
        else:
            requested_stamp = request.requested_at.strftime("%Y%m%d-%H%M%S")
            run_id = f"RUN-{requested_stamp}-{digest[:8]}"
        warnings = (
            "UI demonstration data: no raw measurement or estimator output was used.",
            "Sensitivity envelope is illustrative and is not a confidence interval.",
        )
        base_first_positions = positions[:, ::-1].copy()
        base_first_orientations = orientations[:, ::-1].copy()
        trial_lookup = {trial.trial_id: trial for trial in self._trials}
        demo_sensor_ids = ("S8", "S7", "S6", "S5", "S4", "S3", "S2", "S1")
        demo_placements = {sensor_id: f"C{7 - index}" for index, sensor_id in enumerate(demo_sensor_ids)}
        per_trial_summary = {}
        trial_endpoint_positions: dict[str, np.ndarray] = {}
        trial_phase_positions: dict[str, np.ndarray] = {}
        trial_phase_tangents: dict[str, np.ndarray] = {}
        for trial_id, trial_values in trial_series.items():
            endpoint_deg = float(trial_values[-1] - trial_values[0])
            trial_deflections = (
                trial_deflection_series[trial_id][:, None] * spatial_shape
                + distributed / (1.0 + temporal)
            )
            phase_positions = np.zeros((n_time, 8, 3), dtype=np.float64)
            for node in range(6, -1, -1):
                theta = np.deg2rad(trial_deflections[:, node])
                phase_positions[:, node, 0] = (
                    phase_positions[:, node + 1, 0] + link_scale[node] * np.sin(theta)
                )
                phase_positions[:, node, 1] = (
                    phase_positions[:, node + 1, 1] + link_scale[node] * np.cos(theta)
                )
                phase_positions[:, node, 2] = (
                    (1.0 - planarity)
                    * 3.0
                    * np.sin(2.0 * np.pi * phase + node * 0.31)
                    * np.sin(np.pi * node_fraction[node])
                )
            phase_positions = phase_positions[:, ::-1].copy()
            phase_tangents = -trial_deflections[:, ::-1].copy()
            trial_phase_positions[trial_id] = phase_positions
            trial_phase_tangents[trial_id] = phase_tangents
            chronological_positions = phase_positions[[0, -1]].copy()
            if trial_lookup[trial_id].direction in {"flexion_to_extension", "F-to-E"}:
                chronological_positions = chronological_positions[::-1].copy()
            trial_endpoint_positions[trial_id] = chronological_positions
            endpoint_delta = chronological_positions[1] - chronological_positions[0]
            endpoint_displacement = np.linalg.norm(endpoint_delta, axis=1)
            per_trial_summary[trial_id] = {
                "series": trial_lookup[trial_id].series,
                "direction": trial_lookup[trial_id].direction,
                "extension_to_flexion_phase_endpoint_deg": endpoint_deg,
                "gross_direction_sign_consistent": bool(endpoint_deg < 0.0),
                "curve_reference_sample": (
                    "start"
                    if trial_lookup[trial_id].direction in {"extension_to_flexion", "E-to-F"}
                    else "end"
                ),
                "sensor_ids_base_to_tip": list(demo_sensor_ids),
                "sensor_placement_by_id": demo_placements,
                "endpoint_displacement_definition": (
                    "UI demonstration endpoint-to-endpoint resultant displacement"
                ),
                "recorded_endpoint_delta_xy_mm_by_sensor": {
                    sensor_id: [float(delta[0]), float(delta[1])]
                    for sensor_id, delta in zip(demo_sensor_ids, endpoint_delta, strict=True)
                },
                "endpoint_displacement_mm_by_sensor": {
                    sensor_id: float(value)
                    for sensor_id, value in zip(demo_sensor_ids, endpoint_displacement, strict=True)
                },
            }
        progress(1.0, "UI demonstration ready")
        return RunResult(
            generation_id=request.generation_id,
            run_id=run_id,
            mode=request.mode,
            evidence_tier=EvidenceTier.DEMO,
            algorithm_name=self.name,
            algorithm_version="ui-fixture-1",
            frame=(
                "S8/C7 body-relative physiological sagittal: base anchored; "
                "+X anterior, +Y cranial"
            ),
            position_unit="mm",
            angle_unit="deg",
            time_s=time_s,
            positions=base_first_positions,
            orientations_deg=base_first_orientations,
            signal_series={
                "S1 sagittal tangent rate (CCW +)": gyro,
                "acceleration norm proxy": acc_proxy,
                "constraint residual": constraint_residual,
            },
            trial_series=trial_series,
            metrics=metrics,
            diagnostics={
                "active_trial": active.trial_id,
                "direction": active.direction,
                "sensor_ids": list(demo_sensor_ids),
                "playback_origin": {
                    "sensor_id": "S8",
                    "sensor_index": 0,
                    "coordinates_mm": [0.0, 0.0, 0.0],
                    "policy": (
                        "base position is subtracted at every playback sample; coordinates are "
                        "reported as +X anterior and +Y cranial"
                    ),
                },
                "output_coordinate_frame": physiological_frame_metadata(
                    "S8",
                    "synthetic body-relative estimator frame",
                ),
                "sensitivity_envelope_deg": sensitivity,
                "calibration_status": "not connected",
                "reference_status": "absent",
                "comparison_transform": (
                    "All demonstration trial_series use extension-to-flexion linear phase; "
                    "recorded movement direction is retained as metadata."
                ),
                "per_trial_summary": per_trial_summary,
            },
            parameters=values,
            context=request.context,
            warnings=warnings,
            arrays={
                "phase": phase,
                "sensitivity_envelope_deg": sensitivity,
                **{
                    f"trial_endpoint_positions_mm::{trial_id}": endpoint_positions
                    for trial_id, endpoint_positions in trial_endpoint_positions.items()
                },
                **{
                    f"trial_phase_positions_mm::{trial_id}": phase_positions
                    for trial_id, phase_positions in trial_phase_positions.items()
                },
                **{
                    f"trial_phase_tangent_change_deg::{trial_id}": phase_tangents
                    for trial_id, phase_tangents in trial_phase_tangents.items()
                },
            },
            source_hashes={"demo": digest},
        )

    def _direction(self, trial_id: str) -> str:
        for trial in self._trials:
            if trial.trial_id == trial_id:
                return trial.direction
        return "unknown"


def validate_adapter(adapter: WorkbenchAdapter) -> None:
    """Fail early with a useful message when integrating a core adapter."""

    if not isinstance(adapter, WorkbenchAdapter):
        raise TypeError("adapter does not implement WorkbenchAdapter")
    specs = tuple(adapter.parameter_specs())
    trials = tuple(adapter.trial_records())
    if not specs:
        raise ValueError("adapter must expose at least one parameter")
    if not trials:
        raise ValueError("adapter must expose at least one trial")
    canonical_parameter_values(specs)
