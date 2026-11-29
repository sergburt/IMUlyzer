#!/usr/bin/env python3
"""Audit the retained IMU/video corpus against ``config/trials.json``.

The tool deliberately separates file/header facts from retrospective trial-to-video
associations. It never estimates anatomical truth and it never upgrades an approximate
video window to synchronization evidence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CHANNEL_RE = re.compile(
    r"^Label:\s*(?P<label>S(?P<sensor>[1-8]):\s+"
    r"(?P<signal>EMG|(?:ACC|GYRO)\.[XYZ])\s+\d+)\s+"
    r"Sampling frequency:\s*(?P<sampling>[0-9.eE+\-]+)\s+"
    r"Number of points:\s*(?P<points>\d+)\s+"
    r"start:\s*(?P<start>[0-9.eE+\-]+)\s+"
    r"Unit:\s*(?P<unit>.*?)\s+Domain Unit:\s*s\s*$"
)
VIDEO_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
VIDEO_STREAM_RE = re.compile(
    r"Video:\s*(?P<codec>[^,]+).*?,\s*(?P<width>\d{2,5})x(?P<height>\d{2,5})"
)
VIDEO_FPS_RE = re.compile(r"(?P<fps>\d+(?:\.\d+)?)\s*fps")
ROTATION_RE = re.compile(
    r"(?:rotate\s*:\s*|rotation(?: of)?\s*)(-?\d+(?:\.\d+)?)", re.IGNORECASE
)

EXPECTED_SIGNALS = {
    *(f"ACC.{axis}" for axis in "XYZ"),
    *(f"GYRO.{axis}" for axis in "XYZ"),
}


@dataclass(frozen=True)
class Channel:
    label: str
    sensor: str
    signal: str
    sampling_hz: float
    points: int
    start_s: float
    unit: str


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_manifest_path() -> Path:
    return Path(__file__).resolve().parents[1] / "config" / "trials.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_float(value: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def _uniform(values: list[Any]) -> Any | None:
    if not values:
        return None
    first = values[0]
    return first if all(value == first for value in values) else None


def parse_csv(path: Path, *, include_hash: bool = True) -> dict[str, Any]:
    """Read Delsys metadata plus the actual 48-channel common-live interval."""

    metadata_lines: list[str] = []
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        for line in stream:
            if line.startswith("X[s],"):
                table_header = next(csv.reader([line]))
                break
            metadata_lines.append(line.rstrip("\r\n"))
        else:
            raise ValueError(f"{path.name}: missing X[s] table header")

        channels: list[Channel] = []
        for line in metadata_lines:
            match = CHANNEL_RE.match(line)
            if not match:
                continue
            channels.append(
                Channel(
                    label=match.group("label"),
                    sensor=f"S{match.group('sensor')}",
                    signal=match.group("signal"),
                    sampling_hz=float(match.group("sampling")),
                    points=int(match.group("points")),
                    start_s=float(match.group("start")),
                    unit=match.group("unit"),
                )
            )

        inertial = [channel for channel in channels if channel.signal in EXPECTED_SIGNALS]
        emg = [channel for channel in channels if channel.signal == "EMG"]
        if len(inertial) != 48:
            raise ValueError(f"{path.name}: expected 48 inertial channels, found {len(inertial)}")

        column_by_label = {label: index for index, label in enumerate(table_header)}
        missing = [channel.label for channel in inertial if channel.label not in column_by_label]
        if missing:
            raise ValueError(f"{path.name}: missing value columns: {missing}")

        value_columns: dict[str, list[int]] = {f"S{index}": [] for index in range(1, 9)}
        for channel in inertial:
            value_columns[channel.sensor].append(column_by_label[channel.label])

        time_column = column_by_label["S1: ACC.X 1"] - 1
        max_points = max(channel.points for channel in inertial)
        node_live_rows: list[list[bool]] = []
        finite_rows: list[bool] = []
        times: list[float] = []
        reader = csv.reader(stream)
        for row_index, row in enumerate(reader):
            if row_index >= max_points:
                break
            time_value = _safe_float(row[time_column]) if time_column < len(row) else math.nan
            times.append(time_value)
            row_finite = math.isfinite(time_value)
            live_row: list[bool] = []
            for sensor in (f"S{index}" for index in range(1, 9)):
                values = [
                    _safe_float(row[column]) if column < len(row) else math.nan
                    for column in value_columns[sensor]
                ]
                row_finite = row_finite and all(math.isfinite(value) for value in values)
                live_row.append(any(math.isfinite(value) and abs(value) > 0.0 for value in values))
            node_live_rows.append(live_row)
            finite_rows.append(row_finite)

    first_live: list[int] = []
    last_live: list[int] = []
    for sensor_index in range(8):
        indices = [index for index, row in enumerate(node_live_rows) if row[sensor_index]]
        if not indices:
            raise ValueError(f"{path.name}: S{sensor_index + 1} has no nonzero inertial samples")
        first_live.append(indices[0])
        last_live.append(indices[-1])

    common_start = max(first_live)
    common_stop = min(last_live) + 1
    if common_stop <= common_start:
        raise ValueError(f"{path.name}: no common live interval across all eight nodes")
    valid_indices = [
        index for index in range(common_start, common_stop) if finite_rows[index]
    ]
    if not valid_indices:
        raise ValueError(f"{path.name}: common live interval contains no finite samples")

    internal_zero_count = sum(
        not node_live_rows[row_index][sensor_index]
        for row_index in range(common_start, common_stop)
        for sensor_index in range(8)
    )
    inertial_rates = [channel.sampling_hz for channel in inertial]
    inertial_points = [channel.points for channel in inertial]
    inertial_starts = [channel.start_s for channel in inertial]
    sampling_hz = _uniform(inertial_rates)
    declared_points = _uniform(inertial_points)
    start_s = _uniform(inertial_starts)
    valid_duration = times[valid_indices[-1]] - times[valid_indices[0]]

    result: dict[str, Any] = {
        "path": path.as_posix(),
        "size_bytes": path.stat().st_size,
        "sensor_labels": [f"S{index}" for index in range(1, 9)],
        "inertial_channel_count": len(inertial),
        "emg_channel_count": len(emg),
        "signals_per_sensor": sorted(EXPECTED_SIGNALS),
        "inertial_sampling_hz": sampling_hz,
        "inertial_sampling_hz_range": [min(inertial_rates), max(inertial_rates)],
        "declared_inertial_points": declared_points,
        "declared_inertial_points_range": [min(inertial_points), max(inertial_points)],
        "declared_start_s": start_s,
        "start_trigger_method": _trigger_value(metadata_lines, "Start Trigger Method"),
        "stop_trigger_method": _trigger_value(metadata_lines, "Stop Trigger Method"),
        "common_live_interval": {
            "start_sample_index": common_start,
            "stop_sample_index_exclusive": common_stop,
            "finite_sample_count": len(valid_indices),
            "duration_s": round(valid_duration, 9),
        },
        "padding": {
            "leading_zero_padding_present": any(index > 0 for index in first_live),
            "trailing_zero_padding_present": any(
                index < len(node_live_rows) - 1 for index in last_live
            ),
            "first_live_sample_by_sensor": dict(
                zip((f"S{index}" for index in range(1, 9)), first_live, strict=True)
            ),
            "last_live_sample_by_sensor": dict(
                zip((f"S{index}" for index in range(1, 9)), last_live, strict=True)
            ),
            "complete_node_zero_samples_inside_common_interval": internal_zero_count,
        },
    }
    if declared_points is not None and sampling_hz:
        result["declared_inertial_duration_s"] = round((declared_points - 1) / sampling_hz, 9)
    if include_hash:
        result["sha256"] = sha256_file(path)
    return result


def _trigger_value(lines: list[str], key: str) -> str | None:
    prefix = f"{key}:"
    for line in lines:
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return None


def _probe_with_ffprobe(path: Path, executable: str) -> dict[str, Any]:
    command = [
        executable,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=codec_name,profile,width,height,avg_frame_rate,nb_read_frames:"
        "stream_tags=rotate:format=duration",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    payload = json.loads(completed.stdout)
    stream = payload["streams"][0]
    numerator, denominator = stream.get("avg_frame_rate", "0/1").split("/", maxsplit=1)
    rate = float(numerator) / float(denominator) if float(denominator) else None
    tags = stream.get("tags", {})
    return {
        "probe_backend": "ffprobe",
        "duration_s": float(payload["format"]["duration"]),
        "frame_count": int(stream["nb_read_frames"]) if stream.get("nb_read_frames") else None,
        "encoded_width_px": int(stream["width"]),
        "encoded_height_px": int(stream["height"]),
        "codec": stream.get("codec_name"),
        "profile": stream.get("profile"),
        "average_frame_rate_hz": rate,
        "rotation_metadata_deg": float(tags["rotate"]) if tags.get("rotate") else None,
    }


def _probe_with_ffmpeg(path: Path, executable: str) -> dict[str, Any]:
    completed = subprocess.run(
        [executable, "-hide_banner", "-i", str(path)], capture_output=True, text=True, check=False
    )
    output = completed.stderr
    duration_match = VIDEO_DURATION_RE.search(output)
    stream_match = VIDEO_STREAM_RE.search(output)
    if not duration_match or not stream_match:
        raise RuntimeError(f"Could not parse ffmpeg metadata for {path.name}")
    hours, minutes, seconds = duration_match.groups()
    duration = 3600 * int(hours) + 60 * int(minutes) + float(seconds)
    fps_match = VIDEO_FPS_RE.search(output)
    rotation_match = ROTATION_RE.search(output)
    return {
        "probe_backend": "ffmpeg",
        "duration_s": duration,
        "frame_count": None,
        "encoded_width_px": int(stream_match.group("width")),
        "encoded_height_px": int(stream_match.group("height")),
        "codec": stream_match.group("codec").strip(),
        "profile": None,
        "average_frame_rate_hz": float(fps_match.group("fps")) if fps_match else None,
        "rotation_metadata_deg": (
            float(rotation_match.group(1)) if rotation_match is not None else None
        ),
    }


def find_probe() -> tuple[str, str] | None:
    explicit_ffprobe = os.environ.get("FFPROBE_BIN")
    if explicit_ffprobe and Path(explicit_ffprobe).is_file():
        return "ffprobe", explicit_ffprobe
    if executable := shutil.which("ffprobe"):
        return "ffprobe", executable

    explicit_ffmpeg = os.environ.get("FFMPEG_BIN")
    if explicit_ffmpeg and Path(explicit_ffmpeg).is_file():
        return "ffmpeg", explicit_ffmpeg
    if executable := shutil.which("ffmpeg"):
        return "ffmpeg", executable

    windows_candidate = Path(
        r"C:\Program Files\SOLIDWORKS Corp\SOLIDWORKS\FloXpress\bin\ffmpeg.exe"
    )
    if windows_candidate.is_file():
        return "ffmpeg", str(windows_candidate)
    return None


def probe_video(path: Path, *, include_hash: bool = True, use_probe: bool = True) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": path.as_posix(),
        "size_bytes": path.stat().st_size,
    }
    if include_hash:
        result["sha256"] = sha256_file(path)
    probe = find_probe() if use_probe else None
    if probe:
        backend, executable = probe
        details = (
            _probe_with_ffprobe(path, executable)
            if backend == "ffprobe"
            else _probe_with_ffmpeg(path, executable)
        )
        result.update(details)
    else:
        result["probe_backend"] = None
    return result


def inventory(
    corpus_root: Path, *, include_hashes: bool = True, use_video_probe: bool = True
) -> dict[str, Any]:
    csv_root = corpus_root / "csv"
    video_root = corpus_root / "video"
    csv_files = sorted(csv_root.glob("E[123]_[0-9]*.csv"), key=_trial_sort_key)
    # The retained high-resolution originals are MOV.  Keep legacy MP4
    # compatibility, but register exactly one canonical source per series and
    # prefer the immutable original MOV when both representations exist.
    candidates: dict[str, list[Path]] = {}
    for folder in (video_root / "Public", video_root):
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if path.is_file() and re.fullmatch(r"E[123]\.(?:mov|mp4)", path.name, re.IGNORECASE):
                candidates.setdefault(path.stem.upper(), []).append(path)
    videos = [
        sorted(
            paths,
            key=lambda path: (path.suffix.lower() != ".mov", path.parent != video_root / "Public",
                              path.name.casefold()),
        )[0]
        for _series, paths in sorted(candidates.items())
    ]
    return {
        "corpus_root": corpus_root.as_posix(),
        "csv": [parse_csv(path, include_hash=include_hashes) for path in csv_files],
        "videos": [
            probe_video(path, include_hash=include_hashes, use_probe=use_video_probe)
            for path in videos
        ],
    }


def _trial_sort_key(path: Path) -> tuple[int, int]:
    match = re.fullmatch(r"E([123])_(\d+)\.csv", path.name)
    return (int(match.group(1)), int(match.group(2))) if match else (99, 99)


def _repo_relative(path: Path, repo_root: Path) -> str:
    return path.resolve().relative_to(repo_root.resolve()).as_posix()


def validate_manifest(manifest: dict[str, Any], observed: dict[str, Any], repo_root: Path) -> list[str]:
    errors: list[str] = []
    trial_sources = {trial["source_csv"]["path"]: trial for trial in manifest.get("trials", [])}
    observed_csv = {
        _repo_relative(Path(item["path"]), repo_root): item for item in observed["csv"]
    }
    _compare_path_sets("CSV", set(trial_sources), set(observed_csv), errors)
    for path, trial in trial_sources.items():
        item = observed_csv.get(path)
        if item is None:
            continue
        _compare_file_identity(path, trial["source_csv"], item, errors)
        expected = trial["source_csv"]["observed_csv"]
        for key in (
            "inertial_channel_count",
            "emg_channel_count",
            "inertial_sampling_hz",
            "declared_inertial_points",
            "common_live_interval",
            "padding",
        ):
            if expected.get(key) != item.get(key):
                errors.append(f"{path}: observed_csv.{key} differs from the retained corpus")

    video_sources = {video["source"]["path"]: video for video in manifest.get("videos", [])}
    observed_videos = {
        _repo_relative(Path(item["path"]), repo_root): item for item in observed["videos"]
    }
    _compare_path_sets("video", set(video_sources), set(observed_videos), errors)
    for path, video in video_sources.items():
        item = observed_videos.get(path)
        if item is None:
            continue
        _compare_file_identity(path, video["source"], item, errors)
        probed = video.get("observed_video", {})
        if item.get("probe_backend"):
            for key in ("encoded_width_px", "encoded_height_px"):
                if probed.get(key) != item.get(key):
                    errors.append(f"{path}: observed_video.{key} differs from the video probe")
            if abs(float(probed["duration_s"]) - float(item["duration_s"])) > 0.05:
                errors.append(f"{path}: observed_video.duration_s differs by more than 0.05 s")
    return errors


def _compare_path_sets(label: str, expected: set[str], observed: set[str], errors: list[str]) -> None:
    for missing in sorted(expected - observed):
        errors.append(f"Manifest {label} path is missing from corpus: {missing}")
    for extra in sorted(observed - expected):
        errors.append(f"Corpus {label} path is absent from manifest: {extra}")


def _compare_file_identity(
    path: str, expected: dict[str, Any], observed: dict[str, Any], errors: list[str]
) -> None:
    for key in ("size_bytes", "sha256"):
        if key in observed and expected.get(key) != observed.get(key):
            errors.append(f"{path}: {key} mismatch")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-root",
        type=Path,
        default=repository_root() / "measurments",
        help="Directory containing csv/ and video/ (default: repository measurments/)",
    )
    parser.add_argument("--manifest", type=Path, default=default_manifest_path())
    parser.add_argument("--inventory-json", action="store_true", help="Print discovered facts as JSON")
    parser.add_argument("--check", action="store_true", help="Check manifest identities and CSV facts")
    parser.add_argument("--skip-hashes", action="store_true", help="Skip SHA-256 computation")
    parser.add_argument(
        "--skip-video-probe", action="store_true", help="Do not invoke ffprobe/ffmpeg if available"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argument_parser().parse_args(argv)
    repo_root = repository_root()
    observed = inventory(
        args.corpus_root.resolve(),
        include_hashes=not args.skip_hashes,
        use_video_probe=not args.skip_video_probe,
    )
    if args.inventory_json:
        print(json.dumps(observed, indent=2, ensure_ascii=False))

    errors: list[str] = []
    if args.check:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        errors = validate_manifest(manifest, observed, repo_root)
        if errors:
            print("Corpus manifest check FAILED:", file=sys.stderr)
            for error in errors:
                print(f"- {error}", file=sys.stderr)
        else:
            print(
                f"Corpus manifest check passed: {len(observed['csv'])} CSV files, "
                f"{len(observed['videos'])} videos."
            )
    elif not args.inventory_json:
        print(
            f"Observed {len(observed['csv'])} CSV files and {len(observed['videos'])} videos. "
            "Use --inventory-json for facts or --check for manifest validation."
        )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
