from __future__ import annotations

from pathlib import Path

import numpy as np
import openpyxl

from cervical_imu_lab.domain import (
    AlignedImuData,
    ChannelKind,
    SensorCoordinate,
    SensorGeometry,
)
from cervical_imu_lab.io import (
    align_inertial_channels,
    assign_sensor_streams_to_geometry,
    load_delsys_csv,
    load_sensor_geometry,
)


def test_delsys_declared_counts_and_separate_timebases(tmp_path: Path) -> None:
    labels = [f"S1: ACC.{axis} 1" for axis in "XYZ"] + [
        f"S1: GYRO.{axis} 1" for axis in "XYZ"
    ]
    metadata = [
        f"Label: {label} Sampling frequency: 10 Number of points: 5 start: 0 Unit: "
        f"{'g' if 'ACC' in label else 'deg/s'} Domain Unit: s"
        for label in labels
    ]
    metadata.append(
        "Label: S1: EMG 1 Sampling frequency: 20 Number of points: 8 start: 0 "
        "Unit: V Domain Unit: s"
    )
    table_labels = labels + ["S1: EMG 1"]
    rows = [metadata, [item for label in table_labels for item in ("X[s]", label)]]
    for row_index in range(8):
        row: list[str] = []
        for label in table_labels:
            if "EMG" in label:
                row.extend((f"{row_index / 20:.3f}", f"{row_index + 1}"))
            else:
                # Rows beyond the declared five are exporter padding.  Within
                # the declaration, samples zero/live/live/live/zero expose
                # synchronized leading/trailing six-axis zero padding.
                value = 0.0 if row_index in {0, 4} or row_index >= 5 else 1.0
                row.extend((f"{row_index / 10:.3f}", f"{value}"))
        rows.append(row)
    source = tmp_path / "trial.csv"
    source.write_text(
        "\n".join([*metadata, ",".join(rows[1])]) + "\n",
        encoding="utf-8",
    )
    # Replace the compact construction above with deterministic CSV rows.
    with source.open("a", encoding="utf-8", newline="") as stream:
        for row in rows[2:]:
            stream.write(",".join(row) + "\n")

    recording = load_delsys_csv(source)
    assert len(recording.series("S1", ChannelKind.ACCELEROMETER, "X").time_s) == 5
    assert len(recording.series("S1", ChannelKind.EMG).time_s) == 8
    aligned = align_inertial_channels(recording)
    np.testing.assert_allclose(aligned.time_s, [0.1, 0.2, 0.3])
    assert aligned.diagnostics["padding_by_sensor"]["S1"] == {
        "leading_samples": 1,
        "trailing_samples": 1,
        "internal_zero_samples": 0,
    }


def test_coordinate_workbook_preserves_mm_and_base_order(tmp_path: Path) -> None:
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(
        [
            "Sensor Number",
            "Sensor Designator",
            "Vertebrae Placement",
            "X",
            "Y",
            "Description",
        ]
    )
    sheet.append([1, "S1", "C0", 1.5, 24.0, "tip placement metadata"])
    sheet.append([2, "S2", "C7", 0.0, 0.0, "base placement metadata"])
    path = tmp_path / "coordinates.xlsx"
    workbook.save(path)
    workbook.close()

    geometry = load_sensor_geometry(path, base_sensor_id="S2")
    assert geometry.units == "mm"
    assert geometry.sensor_ids == ("S1", "S2")
    assert tuple(item.sensor_id for item in geometry.base_to_tip()) == ("S2", "S1")
    assert geometry.base_to_tip()[1].x_mm == 1.5


def test_sensor_assignment_relabels_geometry_without_reversing_samples() -> None:
    geometry = SensorGeometry(
        coordinates=(
            SensorCoordinate(1, "S1", "C0", 0.0, 2.0),
            SensorCoordinate(2, "S2", "C4", 0.0, 1.0),
            SensorCoordinate(3, "S3", "C7", 0.0, 0.0),
        ),
        base_sensor_id="S3",
    )
    acceleration = np.arange(18, dtype=float).reshape(2, 3, 3)
    angular_velocity = acceleration + 100.0
    aligned = AlignedImuData(
        time_s=np.array([0.0, 0.01]),
        sensor_ids=("S1", "S2", "S3"),
        acceleration_m_s2=acceleration,
        angular_velocity_rad_s=angular_velocity,
        valid_mask=np.ones((2, 3), dtype=bool),
        diagnostics={
            "padding_by_sensor": {
                "S1": {"leading_samples": 1},
                "S2": {"leading_samples": 2},
                "S3": {"leading_samples": 3},
            }
        },
    )

    recorded = assign_sensor_streams_to_geometry(aligned, geometry)
    assert recorded.sensor_ids == ("S1", "S2", "S3")
    assert recorded.diagnostics["sensor_assignment_mode"] == "recorded"

    reversed_assignment = assign_sensor_streams_to_geometry(
        aligned, geometry, reverse=True
    )
    assert reversed_assignment.sensor_ids == ("S3", "S2", "S1")
    assert reversed_assignment.diagnostics["sensor_assignment_mode"] == "reversed"
    assert dict(
        reversed_assignment.diagnostics["recorded_to_geometry_sensor_id"]
    ) == {"S1": "S3", "S2": "S2", "S3": "S1"}
    assert dict(
        reversed_assignment.diagnostics["geometry_to_recorded_sensor_id"]
    ) == {"S3": "S1", "S2": "S2", "S1": "S3"}
    assert reversed_assignment.diagnostics["time_or_motion_direction_reversed"] is False
    assert reversed_assignment.diagnostics["padding_by_sensor"]["S3"] == {
        "leading_samples": 1
    }
    np.testing.assert_array_equal(reversed_assignment.time_s, aligned.time_s)
    np.testing.assert_array_equal(
        reversed_assignment.acceleration_m_s2, aligned.acceleration_m_s2
    )
    np.testing.assert_array_equal(
        reversed_assignment.angular_velocity_rad_s,
        aligned.angular_velocity_rad_s,
    )
    np.testing.assert_array_equal(reversed_assignment.valid_mask, aligned.valid_mask)
