"""Trial-level endpoint observations used by distribution plots and exports.

The observation unit is deliberately one completed trial.  Phase samples from
within a trial are serially dependent and must not be presented as independent
replicates in a box plot.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .models import RunResult, TrialRecord

EndpointPanel = Literal["flexion", "extension", "combined"]

FLEXION_PANEL: EndpointPanel = "flexion"
EXTENSION_PANEL: EndpointPanel = "extension"
COMBINED_PANEL: EndpointPanel = "combined"
ENDPOINT_PANEL_ORDER: tuple[EndpointPanel, ...] = (
    FLEXION_PANEL,
    EXTENSION_PANEL,
    COMBINED_PANEL,
)
SENSOR_DISPLACEMENT_PANEL_ORDER: tuple[EndpointPanel, ...] = (
    FLEXION_PANEL,
    EXTENSION_PANEL,
    COMBINED_PANEL,
)

_DIRECTION_ALIASES = {
    "extension_to_flexion": FLEXION_PANEL,
    "extension-to-flexion": FLEXION_PANEL,
    "e-to-f": FLEXION_PANEL,
    "e_to_f": FLEXION_PANEL,
    "flexion_to_extension": EXTENSION_PANEL,
    "flexion-to-extension": EXTENSION_PANEL,
    "f-to-e": EXTENSION_PANEL,
    "f_to_e": EXTENSION_PANEL,
}


@dataclass(frozen=True, slots=True)
class EndpointObservation:
    """One direction-normalized signed external-angle endpoint from one trial.

    Real results use the physiological output frame's counter-clockwise-positive
    tangent convention; the run provenance remains authoritative.
    """

    trial_id: str
    series: str
    movement: Literal["flexion", "extension"]
    recorded_direction: str
    endpoint_deg: float
    gross_direction_sign_consistent: bool | None
    value_source: str


@dataclass(frozen=True, slots=True)
class SensorDisplacementObservation:
    """One endpoint-to-endpoint displacement for one sensor in one trial.

    Component deltas follow the run's declared +X anterior, +Y cranial frame.
    """

    trial_id: str
    series: str
    movement: Literal["flexion", "extension"]
    recorded_direction: str
    sensor_id: str
    placement: str
    displacement_mm: float
    recorded_delta_x_mm: float | None
    recorded_delta_y_mm: float | None
    value_source: str


def endpoint_observations(
    result: RunResult,
    trial_records: Mapping[str, TrialRecord] | Sequence[TrialRecord] | None = None,
    *, corrected: bool = False,
) -> tuple[EndpointObservation, ...]:
    """Extract at most one endpoint observation for every trial in ``result``.

    The persisted per-trial diagnostic is authoritative.  The endpoint of the
    direction-normalized trial trace is a compatibility fallback for results
    produced before that diagnostic was added. New figure specifications use
    ``corrected=True`` to derive reference-invariant changes from the exact saved
    traces; the legacy default preserves historical specification data hashes.
    """

    records = _trial_record_map(trial_records)
    raw_summaries = result.diagnostics.get("per_trial_summary", {})
    summaries = raw_summaries if isinstance(raw_summaries, Mapping) else {}
    output: list[EndpointObservation] = []

    for trial_id, trace in result.trial_series.items():
        raw_summary = summaries.get(trial_id, {})
        summary = raw_summary if isinstance(raw_summary, Mapping) else {}
        record = records.get(trial_id)

        recorded_direction = str(summary.get("direction", record.direction if record is not None else ""))
        movement = _canonical_movement(recorded_direction)
        if movement is None:
            continue

        endpoint = summary.get("extension_to_flexion_phase_endpoint_deg")
        value_source = "per_trial_summary"
        if endpoint is None:
            values = np.asarray(trace, dtype=float)
            if result.angle_unit != "deg" or values.ndim != 1 or values.size < 2:
                continue
            endpoint = values[-1] - values[0]
            value_source = "direction_normalized_trace_endpoint"
        endpoint_deg = float(endpoint)
        if corrected:
            from .direction_sign import corrected_diagnostic

            endpoint_deg, corrected_flag = corrected_diagnostic(result, trial_id)
            value_source = "saved_phase_end_minus_start_v1"
        if not np.isfinite(endpoint_deg):
            continue

        series = str(
            summary.get(
                "series",
                record.series if record is not None else trial_id.split("_", 1)[0],
            )
        )
        sign_value = summary.get("gross_direction_sign_consistent")
        sign_consistent = bool(sign_value) if isinstance(sign_value, (bool, np.bool_)) else None
        if corrected:
            sign_consistent = corrected_flag
        output.append(
            EndpointObservation(
                trial_id=trial_id,
                series=series,
                movement=movement,
                recorded_direction=recorded_direction,
                endpoint_deg=endpoint_deg,
                gross_direction_sign_consistent=sign_consistent,
                value_source=value_source,
            )
        )
    return tuple(output)


def endpoint_panel_observations(
    observations: Sequence[EndpointObservation], panel: EndpointPanel
) -> tuple[EndpointObservation, ...]:
    """Select a movement panel without changing or pooling trial values."""

    if panel not in ENDPOINT_PANEL_ORDER:
        raise ValueError(f"unknown endpoint panel: {panel!r}")
    if panel == COMBINED_PANEL:
        return tuple(observations)
    return tuple(observation for observation in observations if observation.movement == panel)


def endpoint_groups(
    observations: Sequence[EndpointObservation],
    panel: EndpointPanel,
    *,
    preferred_series_order: Sequence[str] = ("E1", "E2", "E3"),
) -> tuple[tuple[str, tuple[EndpointObservation, ...]], ...]:
    """Group one-trial observations by experiment series in stable order."""

    selected = endpoint_panel_observations(observations, panel)
    present = {observation.series for observation in selected}
    ordered = [series for series in preferred_series_order if series in present]
    ordered.extend(sorted(present.difference(ordered)))
    return tuple(
        (
            series,
            tuple(
                sorted(
                    (observation for observation in selected if observation.series == series),
                    key=lambda observation: observation.trial_id,
                )
            ),
        )
        for series in ordered
    )


def sensor_displacement_observations(
    result: RunResult,
    trial_records: Mapping[str, TrialRecord] | Sequence[TrialRecord] | None = None,
) -> tuple[SensorDisplacementObservation, ...]:
    """Extract one endpoint displacement per processed trial and sensor.

    The scalar is the Euclidean distance between the sensor centre at the first
    and last synchronized samples.  It is invariant to movement direction and
    coordinate-axis reflections; direction remains a grouping variable rather
    than being encoded into the displacement sign.
    """

    records = _trial_record_map(trial_records)
    raw_summaries = result.diagnostics.get("per_trial_summary", {})
    summaries = raw_summaries if isinstance(raw_summaries, Mapping) else {}
    default_sensor_ids = result.diagnostics.get("sensor_ids", ())
    if not isinstance(default_sensor_ids, (tuple, list)):
        default_sensor_ids = ()
    output: list[SensorDisplacementObservation] = []

    for trial_id in result.trial_series:
        raw_summary = summaries.get(trial_id, {})
        summary = raw_summary if isinstance(raw_summary, Mapping) else {}
        record = records.get(trial_id)
        recorded_direction = str(summary.get("direction", record.direction if record is not None else ""))
        movement = _canonical_movement(recorded_direction)
        if movement is None:
            continue

        raw_values = summary.get("endpoint_displacement_mm_by_sensor", {})
        if not isinstance(raw_values, Mapping):
            continue
        raw_deltas = summary.get("recorded_endpoint_delta_xy_mm_by_sensor", {})
        deltas = raw_deltas if isinstance(raw_deltas, Mapping) else {}
        raw_placements = summary.get("sensor_placement_by_id", {})
        placements = raw_placements if isinstance(raw_placements, Mapping) else {}
        summary_order = summary.get("sensor_ids_base_to_tip", default_sensor_ids)
        if isinstance(summary_order, (tuple, list)):
            sensor_order = tuple(str(sensor_id) for sensor_id in summary_order)
        else:
            sensor_order = tuple(str(sensor_id) for sensor_id in raw_values)

        series = str(
            summary.get(
                "series",
                record.series if record is not None else trial_id.split("_", 1)[0],
            )
        )
        for sensor_id in sensor_order:
            value = raw_values.get(sensor_id)
            if value is None:
                continue
            displacement_mm = float(value)
            if not np.isfinite(displacement_mm) or displacement_mm < -1e-9:
                continue
            delta = deltas.get(sensor_id)
            delta_x: float | None = None
            delta_y: float | None = None
            if isinstance(delta, (tuple, list)) and len(delta) >= 2:
                candidate_x, candidate_y = float(delta[0]), float(delta[1])
                if np.isfinite(candidate_x) and np.isfinite(candidate_y):
                    delta_x, delta_y = candidate_x, candidate_y
            output.append(
                SensorDisplacementObservation(
                    trial_id=trial_id,
                    series=series,
                    movement=movement,
                    recorded_direction=recorded_direction,
                    sensor_id=sensor_id,
                    placement=str(placements.get(sensor_id, "")),
                    displacement_mm=max(displacement_mm, 0.0),
                    recorded_delta_x_mm=delta_x,
                    recorded_delta_y_mm=delta_y,
                    value_source="per_trial_summary",
                )
            )
    return tuple(output)


def sensor_displacement_panel_observations(
    observations: Sequence[SensorDisplacementObservation], panel: EndpointPanel
) -> tuple[SensorDisplacementObservation, ...]:
    """Return one direction or the unmodified combined observation population."""

    if panel not in SENSOR_DISPLACEMENT_PANEL_ORDER:
        raise ValueError(f"unknown sensor-displacement panel: {panel!r}")
    if panel == COMBINED_PANEL:
        return tuple(observations)
    return tuple(observation for observation in observations if observation.movement == panel)


def sensor_displacement_groups(
    observations: Sequence[SensorDisplacementObservation],
    panel: EndpointPanel,
    *,
    preferred_sensor_order: Sequence[str] = (),
) -> tuple[tuple[str, tuple[SensorDisplacementObservation, ...]], ...]:
    """Group trial-level observations by sensor in stable base-to-tip order."""

    selected = sensor_displacement_panel_observations(observations, panel)
    present = {observation.sensor_id for observation in selected}
    ordered = [sensor_id for sensor_id in preferred_sensor_order if sensor_id in present]
    ordered.extend(sorted(present.difference(ordered), key=_sensor_sort_key, reverse=True))
    return tuple(
        (
            sensor_id,
            tuple(
                sorted(
                    (observation for observation in selected if observation.sensor_id == sensor_id),
                    key=lambda observation: observation.trial_id,
                )
            ),
        )
        for sensor_id in ordered
    )


def _canonical_movement(direction: str) -> Literal["flexion", "extension"] | None:
    normalized = "-".join(direction.strip().lower().replace("_", "-").split())
    return _DIRECTION_ALIASES.get(normalized) or _DIRECTION_ALIASES.get(direction.strip().lower())


def _trial_record_map(
    trial_records: Mapping[str, TrialRecord] | Sequence[TrialRecord] | None,
) -> Mapping[str, TrialRecord]:
    if trial_records is None:
        return {}
    if isinstance(trial_records, Mapping):
        return trial_records
    return {trial.trial_id: trial for trial in trial_records}


def _sensor_sort_key(sensor_id: str) -> tuple[int, str]:
    digits = "".join(character for character in sensor_id if character.isdigit())
    return (int(digits) if digits else -1, sensor_id)
