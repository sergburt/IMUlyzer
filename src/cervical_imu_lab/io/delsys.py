"""Delsys CSV ingestion with per-channel timebases and metadata limits."""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

import numpy as np

from cervical_imu_lab.domain import (
    ChannelKind,
    ChannelMetadata,
    SignalSeries,
    TrialRecording,
)


class DelsysCsvError(ValueError):
    """Raised when a Delsys export violates the required structural contract."""


_METADATA_RE = re.compile(
    r"^Label:\s*(?P<label>.*?)\s+"
    r"Sampling frequency:\s*(?P<sampling>\S+)\s+"
    r"Number of points:\s*(?P<points>\d+)\s+"
    r"start:\s*(?P<start>\S+)\s+"
    r"Unit:\s*(?P<unit>.*?)\s+"
    r"Domain Unit:\s*(?P<domain>\S+)\s*$"
)
_CHANNEL_RE = re.compile(
    r"^(?P<sensor>[^:]+):\s*(?P<kind>ACC|GYRO)(?:\.(?P<axis>[XYZ]))?\b",
    re.IGNORECASE,
)
_EMG_RE = re.compile(r"^(?P<sensor>[^:]+):\s*EMG\b", re.IGNORECASE)


def load_delsys_csv(path: str | Path) -> TrialRecording:
    """Load one Delsys CSV without conflating EMG and inertial timebases.

    Every channel is truncated to its metadata-declared sample count.  Exporter
    rows beyond that count are padding even when they contain continued time
    values or numeric zeros.  Leading/trailing all-zero six-axis IMU padding is
    handled later during synchronized inertial alignment, where it can be
    identified across a complete sensor rather than from a legitimate zero in
    one channel.
    """

    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)

    raw = source.read_bytes()
    text = raw.decode("utf-8-sig", errors="replace")
    rows = list(csv.reader(text.splitlines()))
    header_index = next(
        (index for index, row in enumerate(rows) if row and row[0].strip() == "X[s]"),
        None,
    )
    if header_index is None:
        raise DelsysCsvError("missing Delsys X[s] table header")

    metadata_lines = tuple(line for line in text.splitlines()[:header_index] if line.strip())
    metadata_by_label: dict[str, ChannelMetadata] = {}
    for line in metadata_lines:
        match = _METADATA_RE.match(line.strip())
        if not match:
            continue
        metadata = _metadata_from_match(match)
        if metadata.label in metadata_by_label:
            raise DelsysCsvError(f"duplicate metadata label: {metadata.label}")
        metadata_by_label[metadata.label] = metadata

    header = [cell.strip() for cell in rows[header_index]]
    if len(header) % 2:
        raise DelsysCsvError("Delsys table must contain timestamp/value column pairs")
    data_rows = rows[header_index + 1 :]
    channels: list[SignalSeries] = []

    for time_column in range(0, len(header), 2):
        value_column = time_column + 1
        if header[time_column] != "X[s]":
            raise DelsysCsvError(f"column {time_column} is not an X[s] time column")
        label = header[value_column]
        metadata = metadata_by_label.get(label)
        if metadata is None:
            raise DelsysCsvError(f"table channel has no metadata declaration: {label}")

        declared = metadata.declared_points
        if len(data_rows) < declared:
            raise DelsysCsvError(
                f"{label}: table has {len(data_rows)} rows, metadata declares {declared}"
            )
        declared_rows = data_rows[:declared]
        timestamp_present = np.asarray(
            [
                bool(row[time_column].strip()) if time_column < len(row) else False
                for row in declared_rows
            ],
            dtype=np.bool_,
        )
        timestamp_indices = np.flatnonzero(timestamp_present)
        if len(timestamp_indices) < 2:
            raise DelsysCsvError(f"{label}: fewer than two timestamped samples")
        first_timestamp = int(timestamp_indices[0])
        last_timestamp = int(timestamp_indices[-1])
        if first_timestamp != 0 or not timestamp_present[: last_timestamp + 1].all():
            raise DelsysCsvError(f"{label}: missing timestamp inside the declared live interval")
        live_rows = declared_rows[: last_timestamp + 1]
        times = np.empty(len(live_rows), dtype=np.float64)
        values = np.empty(len(live_rows), dtype=np.float64)
        valid = np.ones(len(live_rows), dtype=np.bool_)
        for sample_index, row in enumerate(live_rows):
            time_text = row[time_column].strip() if time_column < len(row) else ""
            value_text = row[value_column].strip() if value_column < len(row) else ""
            try:
                times[sample_index] = float(time_text)
            except ValueError as exc:
                raise DelsysCsvError(
                    f"{label}: invalid timestamp at sample {sample_index}: {time_text!r}"
                ) from exc
            if value_text == "":
                values[sample_index] = np.nan
                valid[sample_index] = False
            else:
                try:
                    values[sample_index] = float(value_text)
                except ValueError:
                    values[sample_index] = np.nan
                    valid[sample_index] = False

        channels.append(
            SignalSeries(
                metadata=metadata,
                time_s=times,
                values=values,
                valid_mask=valid,
            )
        )

    missing_table_labels = set(metadata_by_label).difference(item.metadata.label for item in channels)
    if missing_table_labels:
        missing = ", ".join(sorted(missing_table_labels))
        raise DelsysCsvError(f"metadata channels absent from table: {missing}")

    return TrialRecording(
        source_path=str(source),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        metadata_lines=metadata_lines,
        channels=tuple(channels),
    )


def _metadata_from_match(match: re.Match[str]) -> ChannelMetadata:
    label = match.group("label").strip()
    channel_match = _CHANNEL_RE.match(label)
    emg_match = _EMG_RE.match(label)
    if channel_match:
        sensor_id = channel_match.group("sensor").strip()
        kind_text = channel_match.group("kind").upper()
        kind = ChannelKind.ACCELEROMETER if kind_text == "ACC" else ChannelKind.GYROSCOPE
        axis = channel_match.group("axis")
        axis = axis.upper() if axis else None
    elif emg_match:
        sensor_id = emg_match.group("sensor").strip()
        kind = ChannelKind.EMG
        axis = None
    else:
        sensor_id = label.split(":", 1)[0].strip() or "unknown"
        kind = ChannelKind.UNKNOWN
        axis = None

    try:
        return ChannelMetadata(
            label=label,
            sensor_id=sensor_id,
            kind=kind,
            axis=axis,
            sampling_hz=float(match.group("sampling")),
            declared_points=int(match.group("points")),
            start_s=float(match.group("start")),
            unit=match.group("unit").strip(),
            domain_unit=match.group("domain").strip(),
        )
    except ValueError as exc:
        raise DelsysCsvError(f"invalid channel metadata: {match.group(0)}") from exc
