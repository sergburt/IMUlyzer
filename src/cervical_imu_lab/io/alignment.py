"""Synchronization and SI-unit conversion for six-axis inertial channels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cervical_imu_lab.domain import (
    AlignedImuData,
    ChannelKind,
    SensorGeometry,
    TrialRecording,
)

STANDARD_GRAVITY_M_S2 = 9.80665


@dataclass(frozen=True, slots=True)
class AlignmentConfig:
    sampling_hz: float | None = None
    all_zero_epsilon: float = 0.0
    require_all_sensors: bool = True

    def __post_init__(self) -> None:
        if self.sampling_hz is not None and self.sampling_hz <= 0:
            raise ValueError("sampling_hz must be positive")
        if self.all_zero_epsilon < 0:
            raise ValueError("all_zero_epsilon cannot be negative")


def align_inertial_channels(
    recording: TrialRecording,
    config: AlignmentConfig | None = None,
) -> AlignedImuData:
    """Align all complete six-axis sensors on their common live interval.

    Complete six-axis zero runs at a sensor's leading/trailing edges are treated
    as Delsys padding.  Internal zero runs remain represented by a false validity
    mask and are reported for QC; they are never silently reclassified as rest.
    """

    config = config or AlignmentConfig()
    sensor_ids = recording.sensor_ids
    if not sensor_ids:
        raise ValueError("recording contains no inertial sensors")

    local: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    rates: list[float] = []
    padding: dict[str, dict[str, int]] = {}
    for sensor_id in sensor_ids:
        series = []
        for kind in (ChannelKind.ACCELEROMETER, ChannelKind.GYROSCOPE):
            for axis in "XYZ":
                try:
                    channel = recording.series(sensor_id, kind, axis)
                except KeyError:
                    if config.require_all_sensors:
                        raise
                    break
                series.append(channel)
                rates.append(float(1.0 / np.median(np.diff(channel.time_s))))
        if len(series) != 6:
            if config.require_all_sensors:
                raise ValueError(f"{sensor_id} does not have six inertial channels")
            continue

        reference_time = series[0].time_s
        matrix = np.empty((len(reference_time), 6), dtype=np.float64)
        validity = np.ones((len(reference_time), 6), dtype=np.bool_)
        for column, channel in enumerate(series):
            good = channel.valid_mask & np.isfinite(channel.values)
            if np.count_nonzero(good) < 2:
                raise ValueError(f"{channel.metadata.label} has fewer than two valid samples")
            matrix[:, column] = np.interp(reference_time, channel.time_s[good], channel.values[good])
            validity[:, column] = np.interp(
                reference_time,
                channel.time_s,
                channel.valid_mask.astype(float),
            ) > 0.999

        magnitude = np.max(np.abs(matrix), axis=1)
        node_live = validity.all(axis=1) & (magnitude > config.all_zero_epsilon)
        live_indices = np.flatnonzero(node_live)
        if len(live_indices) < 2:
            raise ValueError(f"{sensor_id} contains no live six-axis inertial interval")
        first, last = int(live_indices[0]), int(live_indices[-1])
        internal_valid = node_live.copy()
        padding[sensor_id] = {
            "leading_samples": first,
            "trailing_samples": len(reference_time) - last - 1,
            "internal_zero_samples": int(np.count_nonzero(~node_live[first : last + 1])),
        }
        local[sensor_id] = (reference_time, matrix[:, :3], matrix[:, 3:], internal_valid)

    sensor_ids = tuple(sensor_id for sensor_id in sensor_ids if sensor_id in local)
    live_starts = []
    live_stops = []
    for sensor_id in sensor_ids:
        time, _, _, live = local[sensor_id]
        indices = np.flatnonzero(live)
        live_starts.append(float(time[indices[0]]))
        live_stops.append(float(time[indices[-1]]))
    common_start = max(live_starts)
    common_stop = min(live_stops)
    if common_stop <= common_start:
        raise ValueError("sensors have no common live inertial interval")

    sampling_hz = config.sampling_hz or float(np.median(rates))
    sample_count = int(np.floor((common_stop - common_start) * sampling_hz + 1e-9)) + 1
    if sample_count < 2:
        raise ValueError("common live interval is too short")
    time_s = common_start + np.arange(sample_count, dtype=np.float64) / sampling_hz
    time_s = time_s[time_s <= common_stop + 0.25 / sampling_hz]

    acceleration = np.empty((len(time_s), len(sensor_ids), 3), dtype=np.float64)
    angular_velocity = np.empty_like(acceleration)
    valid_mask = np.ones((len(time_s), len(sensor_ids)), dtype=np.bool_)
    for sensor_index, sensor_id in enumerate(sensor_ids):
        source_time, acc_g, gyro_deg_s, source_live = local[sensor_id]
        for axis in range(3):
            acceleration[:, sensor_index, axis] = np.interp(time_s, source_time, acc_g[:, axis])
            angular_velocity[:, sensor_index, axis] = np.interp(
                time_s, source_time, gyro_deg_s[:, axis]
            )
        valid_mask[:, sensor_index] = np.interp(
            time_s, source_time, source_live.astype(float)
        ) > 0.999

    acceleration *= STANDARD_GRAVITY_M_S2
    angular_velocity = np.deg2rad(angular_velocity)
    return AlignedImuData(
        time_s=time_s,
        sensor_ids=sensor_ids,
        acceleration_m_s2=acceleration,
        angular_velocity_rad_s=angular_velocity,
        valid_mask=valid_mask,
        diagnostics={
            "declared_timebases_preserved_before_alignment": True,
            "common_start_s": common_start,
            "common_stop_s": common_stop,
            "sampling_hz": sampling_hz,
            "padding_by_sensor": padding,
            "source_sensor_count": len(recording.sensor_ids),
        },
    )


def assign_sensor_streams_to_geometry(
    data: AlignedImuData,
    geometry: SensorGeometry,
    *,
    reverse: bool = False,
) -> AlignedImuData:
    """Assign recorded IMU streams to declared geometry nodes.

    The numerical samples and their time order are never reversed.  In normal
    mode a raw sensor label maps to the same geometry label.  In reverse mode,
    labels are paired across the two ends of the workbook sequence (for the
    current corpus: raw S1 -> geometry S8, ..., raw S8 -> geometry S1).

    Relabelling happens before QC and calibration so every downstream result is
    keyed by the geometry node that receives the stream.  The original labels
    and both directions of the mapping remain explicit in diagnostics.
    """

    source_ids = tuple(data.sensor_ids)
    geometry_ids = tuple(geometry.sensor_ids)
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("recorded sensor identifiers must be unique")
    if set(source_ids) != set(geometry_ids):
        raise ValueError(
            "recorded sensor identifiers must match geometry before assignment: "
            f"recorded={sorted(source_ids)}, geometry={sorted(geometry_ids)}"
        )

    if reverse:
        reverse_by_label = dict(zip(geometry_ids, reversed(geometry_ids), strict=True))
        assigned_ids = tuple(reverse_by_label[source_id] for source_id in source_ids)
        mode = "reversed"
    else:
        assigned_ids = source_ids
        mode = "recorded"

    source_to_geometry = dict(zip(source_ids, assigned_ids, strict=True))
    geometry_to_source = {target: source for source, target in source_to_geometry.items()}
    placement_by_geometry = {
        item.sensor_id: item.vertebrae_placement for item in geometry.coordinates
    }
    assignment_rows = [
        {
            "recorded_sensor_id": source,
            "geometry_sensor_id": target,
            "placement": placement_by_geometry[target],
        }
        for source, target in source_to_geometry.items()
    ]

    diagnostics = dict(data.diagnostics)
    recorded_padding = dict(diagnostics.get("padding_by_sensor", {}))
    diagnostics.update(
        {
            "sensor_assignment_mode": mode,
            "recorded_sensor_ids": list(source_ids),
            "assigned_geometry_sensor_ids": list(assigned_ids),
            "recorded_to_geometry_sensor_id": source_to_geometry,
            "geometry_to_recorded_sensor_id": geometry_to_source,
            "sensor_assignment": assignment_rows,
            "padding_by_recorded_sensor": recorded_padding,
            "padding_by_sensor": {
                source_to_geometry[source]: padding
                for source, padding in recorded_padding.items()
            },
            "time_or_motion_direction_reversed": False,
        }
    )
    return AlignedImuData(
        time_s=data.time_s,
        sensor_ids=assigned_ids,
        acceleration_m_s2=data.acceleration_m_s2,
        angular_velocity_rad_s=data.angular_velocity_rad_s,
        valid_mask=data.valid_mask,
        diagnostics=diagnostics,
    )
