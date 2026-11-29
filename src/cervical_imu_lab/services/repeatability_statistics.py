"""Trial-level repeatability observations for scientific plots and exports.

No quantity in this module is labelled accuracy or ground-truth error.  Every
comparison is internal to repeated trials from the same experiment series and
recorded movement direction.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .endpoint_statistics import EndpointObservation, endpoint_observations
from .models import RunResult

Movement = Literal["flexion", "extension"]


@dataclass(frozen=True, slots=True)
class TrialEndpointTrajectory:
    """Chronological start and end sensor-centre chains from one trial."""

    trial_id: str
    series: str
    movement: Movement
    recorded_direction: str
    sensor_ids: tuple[str, ...]
    placements: tuple[str, ...]
    start_positions_mm: np.ndarray
    end_positions_mm: np.ndarray
    reference_sample: str

    @property
    def displacement_vectors_mm(self) -> np.ndarray:
        return self.end_positions_mm - self.start_positions_mm


@dataclass(frozen=True, slots=True)
class AngleRepeatabilityObservation:
    """One trial compared with the median of its other within-stratum trials."""

    trial_id: str
    series: str
    movement: Movement
    recorded_direction: str
    signed_difference_deg: np.ndarray
    rmse_deg: float
    absolute_endpoint_difference_deg: float


@dataclass(frozen=True, slots=True)
class SensorVectorRepeatabilityObservation:
    """LOTO Euclidean disagreement of one sensor's start-to-end vector."""

    trial_id: str
    series: str
    movement: Movement
    recorded_direction: str
    sensor_id: str
    placement: str
    disagreement_mm: float


@dataclass(frozen=True, slots=True)
class SensorPhaseRepeatabilityObservation:
    """One trial's local angle and displacement disagreement over common phase."""

    trial_id: str
    series: str
    movement: Movement
    recorded_direction: str
    sensor_ids: tuple[str, ...]
    placements: tuple[str, ...]
    signed_tangent_difference_deg: np.ndarray
    displacement_disagreement_mm: np.ndarray


def trial_endpoint_trajectories(result: RunResult) -> tuple[TrialEndpointTrajectory, ...]:
    """Extract retained chronological endpoint chains for every available trial."""

    metadata = {observation.trial_id: observation for observation in endpoint_observations(result)}
    raw_summaries = result.diagnostics.get("per_trial_summary", {})
    summaries = raw_summaries if isinstance(raw_summaries, Mapping) else {}
    default_sensor_ids = tuple(str(item) for item in result.diagnostics.get("sensor_ids", ()))
    output: list[TrialEndpointTrajectory] = []

    for trial_id in result.trial_series:
        observation = metadata.get(trial_id)
        raw_positions = result.arrays.get(f"trial_endpoint_positions_mm::{trial_id}")
        if observation is None or raw_positions is None:
            continue
        positions = np.asarray(raw_positions, dtype=float)
        if positions.ndim != 3 or positions.shape[0] != 2 or positions.shape[2] < 2:
            raise ValueError(
                f"{trial_id}: trial endpoint positions must have shape (2, sensor, coordinate)"
            )
        if not np.all(np.isfinite(positions)):
            raise ValueError(f"{trial_id}: trial endpoint positions contain non-finite values")

        raw_summary = summaries.get(trial_id, {})
        summary = raw_summary if isinstance(raw_summary, Mapping) else {}
        raw_sensor_ids = summary.get("sensor_ids_base_to_tip", default_sensor_ids)
        sensor_ids = tuple(str(item) for item in raw_sensor_ids)
        if len(sensor_ids) != positions.shape[1]:
            raise ValueError(f"{trial_id}: endpoint sensor IDs do not match retained positions")
        raw_placements = summary.get("sensor_placement_by_id", {})
        placements_by_id = raw_placements if isinstance(raw_placements, Mapping) else {}
        placements = tuple(str(placements_by_id.get(sensor_id, "")) for sensor_id in sensor_ids)

        output.append(
            TrialEndpointTrajectory(
                trial_id=trial_id,
                series=observation.series,
                movement=observation.movement,
                recorded_direction=observation.recorded_direction,
                sensor_ids=sensor_ids,
                placements=placements,
                start_positions_mm=positions[0, :, :2].copy(),
                end_positions_mm=positions[1, :, :2].copy(),
                reference_sample=str(summary.get("curve_reference_sample", "unknown")),
            )
        )
    return tuple(output)


def angle_leave_one_out_observations(
    result: RunResult,
) -> tuple[AngleRepeatabilityObservation, ...]:
    """Compare each angle trace with other trials in the same series/direction."""

    metadata = tuple(
        observation
        for observation in endpoint_observations(result)
        if observation.trial_id in result.trial_series
    )
    groups: dict[tuple[str, Movement], list[EndpointObservation]] = defaultdict(list)
    for observation in metadata:
        groups[(observation.series, observation.movement)].append(observation)

    output: list[AngleRepeatabilityObservation] = []
    for observation in metadata:
        peers = [
            peer
            for peer in groups[(observation.series, observation.movement)]
            if peer.trial_id != observation.trial_id
        ]
        if not peers:
            continue
        trial_values = np.asarray(result.trial_series[observation.trial_id], dtype=float)
        peer_values = np.stack(
            [np.asarray(result.trial_series[peer.trial_id], dtype=float) for peer in peers]
        )
        signed_difference = trial_values - np.median(peer_values, axis=0)
        if not np.all(np.isfinite(signed_difference)):
            continue
        output.append(
            AngleRepeatabilityObservation(
                trial_id=observation.trial_id,
                series=observation.series,
                movement=observation.movement,
                recorded_direction=observation.recorded_direction,
                signed_difference_deg=signed_difference,
                rmse_deg=float(np.sqrt(np.mean(signed_difference**2))),
                absolute_endpoint_difference_deg=float(abs(signed_difference[-1])),
            )
        )
    return tuple(output)


def sensor_vector_leave_one_out_observations(
    trajectories: Sequence[TrialEndpointTrajectory],
) -> tuple[SensorVectorRepeatabilityObservation, ...]:
    """Compare each displacement vector with other vectors in its trial stratum."""

    groups: dict[
        tuple[str, Movement, tuple[str, ...]], list[TrialEndpointTrajectory]
    ] = defaultdict(list)
    for trajectory in trajectories:
        groups[(trajectory.series, trajectory.movement, trajectory.sensor_ids)].append(trajectory)

    output: list[SensorVectorRepeatabilityObservation] = []
    for trajectory in trajectories:
        peers = [
            peer
            for peer in groups[(trajectory.series, trajectory.movement, trajectory.sensor_ids)]
            if peer.trial_id != trajectory.trial_id
        ]
        if not peers:
            continue
        peer_vectors = np.stack([peer.displacement_vectors_mm for peer in peers])
        centre = np.median(peer_vectors, axis=0)
        disagreement = np.linalg.norm(trajectory.displacement_vectors_mm - centre, axis=1)
        for sensor_id, placement, value in zip(
            trajectory.sensor_ids,
            trajectory.placements,
            disagreement,
            strict=True,
        ):
            output.append(
                SensorVectorRepeatabilityObservation(
                    trial_id=trajectory.trial_id,
                    series=trajectory.series,
                    movement=trajectory.movement,
                    recorded_direction=trajectory.recorded_direction,
                    sensor_id=sensor_id,
                    placement=placement,
                    disagreement_mm=float(value),
                )
            )
    return tuple(output)


def sensor_phase_leave_one_out_observations(
    result: RunResult,
) -> tuple[SensorPhaseRepeatabilityObservation, ...]:
    """Compare local tangent and phase displacement fields with LOTO peer medians."""

    metadata = {
        observation.trial_id: observation
        for observation in endpoint_observations(result)
        if observation.trial_id in result.trial_series
    }
    raw_summaries = result.diagnostics.get("per_trial_summary", {})
    summaries = raw_summaries if isinstance(raw_summaries, Mapping) else {}
    default_sensor_ids = tuple(str(item) for item in result.diagnostics.get("sensor_ids", ()))
    fields: dict[
        str,
        tuple[EndpointObservation, tuple[str, ...], tuple[str, ...], np.ndarray, np.ndarray],
    ] = {}

    for trial_id, observation in metadata.items():
        raw_tangent = result.arrays.get(f"trial_phase_tangent_change_deg::{trial_id}")
        raw_positions = result.arrays.get(f"trial_phase_positions_mm::{trial_id}")
        if raw_tangent is None or raw_positions is None:
            continue
        tangent = np.asarray(raw_tangent, dtype=float)
        positions = np.asarray(raw_positions, dtype=float)
        if tangent.ndim != 2:
            raise ValueError(f"{trial_id}: phase tangent field must have shape (phase, sensor)")
        if positions.ndim != 3 or positions.shape[:2] != tangent.shape or positions.shape[2] < 2:
            raise ValueError(
                f"{trial_id}: phase positions must have shape (phase, sensor, coordinate)"
            )
        if tangent.shape[0] != result.time_s.size:
            raise ValueError(f"{trial_id}: phase field length does not match the shared phase grid")
        if not np.all(np.isfinite(tangent)) or not np.all(np.isfinite(positions)):
            raise ValueError(f"{trial_id}: phase fields contain non-finite values")

        raw_summary = summaries.get(trial_id, {})
        summary = raw_summary if isinstance(raw_summary, Mapping) else {}
        sensor_ids = tuple(str(item) for item in summary.get("sensor_ids_base_to_tip", default_sensor_ids))
        if len(sensor_ids) != tangent.shape[1]:
            raise ValueError(f"{trial_id}: phase sensor IDs do not match retained fields")
        raw_placements = summary.get("sensor_placement_by_id", {})
        placements_by_id = raw_placements if isinstance(raw_placements, Mapping) else {}
        placements = tuple(str(placements_by_id.get(sensor_id, "")) for sensor_id in sensor_ids)
        displacement = positions[..., :2] - positions[0:1, :, :2]
        fields[trial_id] = (observation, sensor_ids, placements, tangent, displacement)

    groups: dict[
        tuple[str, Movement, tuple[str, ...]],
        list[tuple[str, np.ndarray, np.ndarray]],
    ] = defaultdict(list)
    for trial_id, (observation, sensor_ids, _placements, tangent, displacement) in fields.items():
        groups[(observation.series, observation.movement, sensor_ids)].append(
            (trial_id, tangent, displacement)
        )

    output: list[SensorPhaseRepeatabilityObservation] = []
    for trial_id, (observation, sensor_ids, placements, tangent, displacement) in fields.items():
        peers = [
            (peer_tangent, peer_displacement)
            for peer_id, peer_tangent, peer_displacement in groups[
                (observation.series, observation.movement, sensor_ids)
            ]
            if peer_id != trial_id
        ]
        if not peers:
            continue
        tangent_centre = np.median(np.stack([peer[0] for peer in peers]), axis=0)
        displacement_centre = np.median(np.stack([peer[1] for peer in peers]), axis=0)
        output.append(
            SensorPhaseRepeatabilityObservation(
                trial_id=trial_id,
                series=observation.series,
                movement=observation.movement,
                recorded_direction=observation.recorded_direction,
                sensor_ids=sensor_ids,
                placements=placements,
                signed_tangent_difference_deg=tangent - tangent_centre,
                displacement_disagreement_mm=np.linalg.norm(
                    displacement - displacement_centre,
                    axis=2,
                ),
            )
        )
    return tuple(output)


__all__ = [
    "AngleRepeatabilityObservation",
    "SensorPhaseRepeatabilityObservation",
    "SensorVectorRepeatabilityObservation",
    "TrialEndpointTrajectory",
    "angle_leave_one_out_observations",
    "sensor_phase_leave_one_out_observations",
    "sensor_vector_leave_one_out_observations",
    "trial_endpoint_trajectories",
]
