"""Run pinned learned trackers on one retained, manually reviewed E1 interval.

This is a deployment and disagreement diagnostic.  The single-rater image
points are not an independent metrological ground truth, so this tool never
reports accuracy.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from cervical_imu_lab.video.backends.registry import get_backend
from cervical_imu_lab.video.io import VideoReader
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile
from cervical_imu_lab.video.persistence import (
    export_tracking_results,
    file_sha256,
)

DEFAULT_BACKENDS = ("klt", "advanced_klt", "tapir", "tapnext", "cotracker3")
START_FRAME = 212
STOP_FRAME_EXCLUSIVE = 228


def _profile(payload: dict[str, Any]) -> HolderGeometryProfile:
    return HolderGeometryProfile(
        name=payload["name"],
        edge_height_mm=float(payload["edge_height_mm"]),
        center_offset_parallel_mm=float(payload["center_offset_parallel_mm"]),
        center_offset_normal_mm=float(payload["center_offset_normal_mm"]),
        holder_pitch_mm=payload.get("holder_pitch_mm"),
        facing_sign=int(payload["facing_sign"]),
        sensor_ids=tuple(payload["sensor_ids"]),
    )


def _initial_edges(
    payload: dict[str, Any],
    profile: HolderGeometryProfile,
) -> tuple[HolderEdge, ...]:
    return tuple(
        HolderEdge(
            sensor_id=sensor_id,
            lower_xy=tuple(payload[sensor_id]["lower_xy"]),
            upper_xy=tuple(payload[sensor_id]["upper_xy"]),
            frame_index=START_FRAME,
            visible=bool(payload[sensor_id].get("visible", True)),
            confidence=1.0,
        )
        for sensor_id in profile.sensor_ids
    )


def _reviewed_edges(rows: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, Any]]]:
    grouped: dict[int, dict[str, dict[str, Any]]] = {}
    for row in rows:
        frame = int(row["frame_index"])
        grouped.setdefault(frame, {})[str(row["sensor_id"])] = row
    return grouped


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def validate_backend(
    backend_id: str,
    *,
    frames: list[Any],
    initial_edges: tuple[HolderEdge, ...],
    profile: HolderGeometryProfile,
    reviewed: dict[int, dict[str, dict[str, Any]]],
    video_metadata: Any,
    video_digest: str,
    output_root: Path,
) -> dict[str, Any]:
    tracker = get_backend(backend_id)
    started = perf_counter()
    result = tracker.track(frames, initial_edges, profile)
    elapsed_s = perf_counter() - started
    output_directory = output_root / backend_id
    outputs = export_tracking_results(
        output_directory,
        result,
        video_metadata=video_metadata,
        source_video_sha256=video_digest,
        reviewed_edges=reviewed,
        reviewed_comparison_role=(
            "held_out_single_rater_reviewed_point_disagreement_not_accuracy"
        ),
        include_figures=False,
    )
    reviewed_summary_path = outputs["reviewed_endpoint_disagreement_summary"]
    reviewed_summary = json.loads(reviewed_summary_path.read_text(encoding="utf-8"))
    worker = dict(result.metadata.get("worker_metadata", {}))
    return {
        "backend_id": backend_id,
        "elapsed_wall_time_s": elapsed_s,
        "frame_count": int(len(result.frame_indices)),
        "first_frame_index": int(result.frame_indices[0]),
        "last_frame_index": int(result.frame_indices[-1]),
        "valid_holder_fraction": float(np.mean(result.valid)),
        "reviewed_disagreement": reviewed_summary,
        "runtime": _jsonable(result.metadata.get("runtime", {})),
        "worker_resource_evidence": {
            key: _jsonable(worker.get(key))
            for key in (
                "device",
                "torch_version",
                "cuda_runtime_version",
                "gpu_name",
                "gpu_compute_capability",
                "gpu_total_memory_bytes",
                "gpu_free_memory_bytes_after_inference",
                "gpu_peak_allocated_bytes",
                "gpu_peak_reserved_bytes",
                "input_resolution",
                "roi_transform",
                "execution_mode",
                "window_length",
                "support_points",
            )
            if key in worker
        },
        "outputs": {key: str(path) for key, path in outputs.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--video",
        type=Path,
        default=project_root.parent / "measurments" / "video" / "E1.MOV",
    )
    parser.add_argument(
        "--annotation",
        type=Path,
        default=project_root / "artifacts" / "E1_holder_annotation_1.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "artifacts" / "neural_backend_validation_v050",
    )
    parser.add_argument("--backends", nargs="+", default=list(DEFAULT_BACKENDS))
    parser.add_argument(
        "--stop-frame",
        type=int,
        default=STOP_FRAME_EXCLUSIVE,
        help="exclusive stop frame; start remains the reviewed frame 212",
    )
    arguments = parser.parse_args()

    video_path = arguments.video.resolve()
    annotation_path = arguments.annotation.resolve()
    output_root = arguments.output.resolve()
    session = json.loads(annotation_path.read_text(encoding="utf-8"))
    annotation = session["annotation"]
    if int(annotation["reference_frame_index"]) != START_FRAME:
        raise ValueError(f"retained diagnostic requires reference frame {START_FRAME}")
    video_digest = file_sha256(video_path)
    if video_digest != str(annotation["source_video_sha256"]).lower():
        raise ValueError("retained video bytes do not match the reviewed annotation session")
    profile = _profile(session["holder_profile"])
    initial_edges = _initial_edges(annotation["holder_edges"], profile)
    all_reviewed = _reviewed_edges(session["manual_corrections"])
    reviewed = {222: all_reviewed.get(222, {})}
    if not set(profile.sensor_ids).issubset(reviewed.get(222, {})):
        raise ValueError("retained diagnostic requires all eight reviewed holders at frame 222")

    stop_frame = int(arguments.stop_frame)
    if stop_frame <= 223:
        raise ValueError("stop frame must include the complete reviewed frame 222")
    with VideoReader(video_path) as reader:
        frames = list(reader.iter_frames(start=START_FRAME, stop=stop_frame))
        video_metadata = reader.metadata
    if len(frames) != stop_frame - START_FRAME:
        raise ValueError("retained video did not decode the complete requested interval")
    if frames[0].index != START_FRAME or frames[-1].index != stop_frame - 1:
        raise ValueError("decoded frame identity does not match the requested E1 interval")

    output_root.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for backend_id in arguments.backends:
        print(f"Validating {backend_id} on E1 frames {START_FRAME}..{stop_frame - 1}")
        results.append(
            validate_backend(
                backend_id,
                frames=frames,
                initial_edges=initial_edges,
                profile=profile,
                reviewed=reviewed,
                video_metadata=video_metadata,
                video_digest=video_digest,
                output_root=output_root,
            )
        )
    report = {
        "schema_version": "neural_backend_retained_video_validation.v1",
        "scientific_role": "deployment_and_single_rater_disagreement_diagnostic_not_accuracy",
        "source_video": str(video_path),
        "source_video_sha256": video_digest,
        "annotation_session": str(annotation_path),
        "tracked_frame_range_start_stop_exclusive": [START_FRAME, stop_frame],
        "reviewed_frame": 222,
        "initial_mapping_sources": {
            sensor: annotation["holder_edges"][sensor].get("source", "unreported")
            for sensor in profile.sensor_ids
        },
        "limitations": [
            "single investigator review is not independent ground truth",
            "uncalibrated monocular low-resolution video supports pixel disagreement only",
            "initial frame contains tracked reference estimates for S1 and S2",
            "model confidence and visibility outputs are not calibrated probabilities",
        ],
        "backends": results,
    }
    report_path = output_root / "retained_e1_neural_backend_validation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary_path = output_root / "retained_e1_backend_summary.csv"
    summary_fields = (
        "backend_id",
        "frame_count",
        "elapsed_wall_time_s",
        "valid_holder_fraction",
        "reviewed_holder_frames",
        "reviewed_prediction_coverage_fraction",
        "endpoint_disagreement_median_px",
        "endpoint_disagreement_rmse_px",
        "midpoint_disagreement_median_px",
        "midpoint_disagreement_rmse_px",
        "absolute_edge_angle_disagreement_median_deg",
        "absolute_edge_angle_disagreement_rmse_deg",
        "identity_confusion_candidates",
        "gpu_peak_allocated_bytes",
        "gpu_peak_reserved_bytes",
        "interpretation",
    )
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for item in results:
            summary = item["reviewed_disagreement"]["summary"]
            resources = item["worker_resource_evidence"]
            writer.writerow(
                {
                    "backend_id": item["backend_id"],
                    "frame_count": item["frame_count"],
                    "elapsed_wall_time_s": item["elapsed_wall_time_s"],
                    "valid_holder_fraction": item["valid_holder_fraction"],
                    "reviewed_holder_frames": summary["reviewed_holder_frames"],
                    "reviewed_prediction_coverage_fraction": summary[
                        "prediction_coverage_fraction"
                    ],
                    "endpoint_disagreement_median_px": summary[
                        "endpoint_disagreement_px"
                    ]["median"],
                    "endpoint_disagreement_rmse_px": summary[
                        "endpoint_disagreement_px"
                    ]["rmse"],
                    "midpoint_disagreement_median_px": summary[
                        "midpoint_disagreement_px"
                    ]["median"],
                    "midpoint_disagreement_rmse_px": summary[
                        "midpoint_disagreement_px"
                    ]["rmse"],
                    "absolute_edge_angle_disagreement_median_deg": summary[
                        "absolute_edge_angle_disagreement_deg"
                    ]["median"],
                    "absolute_edge_angle_disagreement_rmse_deg": summary[
                        "absolute_edge_angle_disagreement_deg"
                    ]["rmse"],
                    "identity_confusion_candidates": summary[
                        "identity_confusion_candidates"
                    ],
                    "gpu_peak_allocated_bytes": resources.get(
                        "gpu_peak_allocated_bytes"
                    ),
                    "gpu_peak_reserved_bytes": resources.get("gpu_peak_reserved_bytes"),
                    "interpretation": "single-rater image-point disagreement; not accuracy",
                }
            )
    print(report_path)
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
