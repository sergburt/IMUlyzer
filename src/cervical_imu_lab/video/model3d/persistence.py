"""Lossless NPZ and analysis-ready CSV persistence for model diagnostics."""

from __future__ import annotations

import csv
import json
import os
import zipfile
from collections.abc import Iterable, Iterator
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np

from cervical_imu_lab.loading_diagnostics import loading_stage

from .overlap import (
    ModelOverlapEvent,
    ModelOverlapReport,
    ModelOverlapTrialSummary,
    OverlapSensitivityConfiguration,
    OverlapThresholds,
)
from .poses import (
    CadPoseRegistration,
    Planar25DConfiguration,
    VideoDrivenModelPoseSeries,
)

_NPZ_MAX_MEMBER_BYTES = 256_000_000
_NPZ_MAX_TOTAL_BYTES = 512_000_000


def _validate_npz_container(path: Path, expected_arrays: set[str], *, optional_arrays=()) -> None:
    """Reject nested NPZ bombs or unexpected arrays before NumPy allocates them."""

    expected_members = {f"{name}.npy" for name in expected_arrays}
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = [item.filename for item in infos]
        if len(names) != len(set(names)):
            raise ValueError("model3d NPZ contains duplicate array names")
        optional_members = {f"{name}.npy" for name in optional_arrays}
        if not expected_members <= set(names) or set(names) - expected_members - optional_members:
            raise ValueError("model3d NPZ array schema is missing or unexpected")
        if any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
            raise ValueError("model3d NPZ contains an unsafe member path")
        if any(item.flag_bits & 0x1 for item in infos):
            raise ValueError("encrypted model3d NPZ arrays are unsupported")
        if any(item.file_size > _NPZ_MAX_MEMBER_BYTES for item in infos) or sum(
            item.file_size for item in infos
        ) > _NPZ_MAX_TOTAL_BYTES:
            raise ValueError("model3d NPZ exceeds the safe uncompressed-size limit")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _atomic_npz(path: Path, arrays: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)
    return path


def _atomic_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)
    return path


def save_video_driven_pose_series_npz(
    series: VideoDrivenModelPoseSeries,
    path: str | Path,
) -> Path:
    manifest = series.to_dict(include_arrays=False)
    return _atomic_npz(
        Path(path),
        {
            "manifest_json": np.asarray(_canonical_json(manifest)),
            "frame_indices": series.frame_indices,
            "presentation_pts": series.presentation_pts,
            "timestamps_s": series.timestamps_s,
            "model_matrices": series.model_matrices,
            "projected_edge_endpoints_xy": series.projected_edge_endpoints_xy,
            "translation_xy_px": series.translation_xy_px,
            "in_plane_orientation_rad": series.in_plane_orientation_rad,
            "apparent_scale_px_per_mm": series.apparent_scale_px_per_mm,
            "pose_available": series.pose_available,
            "measurement_valid": series.measurement_valid,
            "model_only": series.model_only,
            "evidence": series.evidence,
        },
    )


def load_video_driven_pose_series_npz(path: str | Path) -> VideoDrivenModelPoseSeries:
    source = Path(path)
    _validate_npz_container(
        source,
        {
            "manifest_json",
            "frame_indices",
            "presentation_pts",
            "timestamps_s",
            "model_matrices",
            "projected_edge_endpoints_xy",
            "translation_xy_px",
            "in_plane_orientation_rad",
            "apparent_scale_px_per_mm",
            "pose_available",
            "measurement_valid",
            "model_only",
            "evidence",
        },
    )
    with np.load(source, allow_pickle=False) as payload:
        manifest = json.loads(str(payload["manifest_json"].item()))
        registration = CadPoseRegistration(**manifest["registration"])
        configuration = Planar25DConfiguration(**manifest["configuration"])
        series = VideoDrivenModelPoseSeries(
            sensor_ids=tuple(manifest["sensor_ids"]),
            frame_indices=payload["frame_indices"],
            presentation_pts=payload["presentation_pts"],
            timestamps_s=payload["timestamps_s"],
            presentation_time_base_s=float(manifest["presentation_time_base_s"]),
            presentation_start_pts=int(manifest["presentation_start_pts"]),
            model_matrices=payload["model_matrices"],
            projected_edge_endpoints_xy=payload["projected_edge_endpoints_xy"],
            translation_xy_px=payload["translation_xy_px"],
            in_plane_orientation_rad=payload["in_plane_orientation_rad"],
            apparent_scale_px_per_mm=payload["apparent_scale_px_per_mm"],
            pose_available=payload["pose_available"],
            measurement_valid=payload["measurement_valid"],
            model_only=payload["model_only"],
            evidence=payload["evidence"],
            source_video_sha256=manifest["source_video_sha256"],
            tracking_result_sha256=manifest["tracking_result_sha256"],
            cad_asset_sha256=manifest["cad_asset_sha256"],
            registration=registration,
            configuration=configuration,
            component_provenance=manifest["component_provenance"],
            schema_version=manifest["schema_version"],
            metadata=manifest.get("metadata", {}),
        )
    if series.pose_series_sha256 != manifest["pose_series_sha256"]:
        raise RuntimeError("persisted model-pose series does not match its manifest hash")
    return series


def save_model_overlap_report_npz(report: ModelOverlapReport, path: str | Path) -> Path:
    manifest = report.to_dict(include_arrays=False)
    arrays = {
        "manifest_json": np.asarray(_canonical_json(manifest)),
        "frame_indices": report.frame_indices,
        "timestamps_s": report.timestamps_s,
    }
    for name in (
        "pair_available",
        "measured_pair",
        "model_only_pair",
        "evidence_class",
        "status",
        "silhouette_area_a_px2",
        "silhouette_area_b_px2",
        "intersection_area_px2",
        "covered_fraction_a",
        "covered_fraction_b",
        "silhouette_iou",
        "boundary_separation_px",
        "covered_edge_fraction_a",
        "covered_edge_fraction_b",
        "sensitivity_covered_edge_low",
        "sensitivity_covered_edge_high",
        "sensitivity_classification",
        "model_consistency_state",
    ):
        arrays[name] = getattr(report, name)
    if report.projected_overlap_depth_mm is not None:
        arrays["projected_overlap_depth_mm"] = report.projected_overlap_depth_mm
    return _atomic_npz(Path(path), arrays)


def load_model_overlap_report_npz(path: str | Path) -> ModelOverlapReport:
    source = Path(path)
    _validate_npz_container(
        source,
        {
            "manifest_json",
            "frame_indices",
            "timestamps_s",
            "pair_available",
            "measured_pair",
            "model_only_pair",
            "evidence_class",
            "status",
            "silhouette_area_a_px2",
            "silhouette_area_b_px2",
            "intersection_area_px2",
            "covered_fraction_a",
            "covered_fraction_b",
            "silhouette_iou",
            "boundary_separation_px",
            "covered_edge_fraction_a",
            "covered_edge_fraction_b",
            "sensitivity_covered_edge_low",
            "sensitivity_covered_edge_high",
            "sensitivity_classification",
            "model_consistency_state",
        },
        optional_arrays={"projected_overlap_depth_mm"},
    )
    with np.load(source, allow_pickle=False) as payload:
        manifest = json.loads(str(payload["manifest_json"].item()))
        events = tuple(ModelOverlapEvent(**item) for item in manifest["events"])
        summaries = tuple(ModelOverlapTrialSummary(**item) for item in manifest["trial_summaries"])
        report = ModelOverlapReport(
            sensor_pairs=tuple(tuple(item) for item in manifest["sensor_pairs"]),
            frame_indices=payload["frame_indices"],
            timestamps_s=payload["timestamps_s"],
            pair_available=payload["pair_available"],
            measured_pair=payload["measured_pair"],
            model_only_pair=payload["model_only_pair"],
            evidence_class=payload["evidence_class"],
            status=payload["status"],
            silhouette_area_a_px2=payload["silhouette_area_a_px2"],
            silhouette_area_b_px2=payload["silhouette_area_b_px2"],
            intersection_area_px2=payload["intersection_area_px2"],
            covered_fraction_a=payload["covered_fraction_a"],
            covered_fraction_b=payload["covered_fraction_b"],
            silhouette_iou=payload["silhouette_iou"],
            boundary_separation_px=payload["boundary_separation_px"],
            covered_edge_fraction_a=payload["covered_edge_fraction_a"],
            covered_edge_fraction_b=payload["covered_edge_fraction_b"],
            sensitivity_covered_edge_low=payload["sensitivity_covered_edge_low"],
            sensitivity_covered_edge_high=payload["sensitivity_covered_edge_high"],
            sensitivity_classification=payload["sensitivity_classification"],
            model_consistency_state=payload["model_consistency_state"],
            events=events,
            trial_summaries=summaries,
            pose_series_sha256=manifest["pose_series_sha256"],
            mesh_sha256=manifest["mesh_sha256"],
            thresholds=OverlapThresholds(**manifest["thresholds"]),
            sensitivity_configuration=OverlapSensitivityConfiguration(
                **manifest["sensitivity_configuration"]
            ),
            acquisition_image_size_px=(
                None
                if manifest["acquisition_image_size_px"] is None
                else tuple(manifest["acquisition_image_size_px"])
            ),
            schema_version=manifest["schema_version"],
            metadata=manifest.get("metadata", {}),
            projected_overlap_depth_mm=(
                payload["projected_overlap_depth_mm"] if "projected_overlap_depth_mm" in payload else None
            ),
        )
    if report.report_sha256 != manifest["report_sha256"]:
        raise RuntimeError("persisted model-overlap report does not match its manifest hash")
    return report


def write_model_overlap_csv_bundle(
    report: ModelOverlapReport,
    directory: str | Path,
    *,
    stem: str = "model_overlap",
) -> dict[str, Path]:
    """Export per-frame evidence, events, and trial summaries with denominators."""

    output = Path(directory)
    return {
        role: _atomic_csv(output / f"{stem}_{role}.csv", fields, rows)
        for role, fields, rows in _overlap_csv_tables(report)
    }


def _metric_rows(report: ModelOverlapReport) -> Iterator[dict[str, Any]]:
    numeric_names = (
        "silhouette_area_a_px2",
        "silhouette_area_b_px2",
        "intersection_area_px2",
        "covered_fraction_a",
        "covered_fraction_b",
        "silhouette_iou",
        "boundary_separation_px",
        "covered_edge_fraction_a",
        "covered_edge_fraction_b",
        "sensitivity_covered_edge_low",
        "sensitivity_covered_edge_high",
    )
    if report.projected_overlap_depth_mm is not None:
        numeric_names += ("projected_overlap_depth_mm",)
    for frame in range(len(report.frame_indices)):
        for pair_index, (sensor_a, sensor_b) in enumerate(report.sensor_pairs):
            row: dict[str, Any] = {
                "frame_index": int(report.frame_indices[frame]),
                "pts_s": float(report.timestamps_s[frame]),
                "sensor_a": sensor_a,
                "sensor_b": sensor_b,
                "pair_available": bool(report.pair_available[frame, pair_index]),
                "measured_pair": bool(report.measured_pair[frame, pair_index]),
                "model_only_pair": bool(report.model_only_pair[frame, pair_index]),
                "evidence_class": str(report.evidence_class[frame, pair_index]),
                "status": str(report.status[frame, pair_index]),
                "model_consistency_state": str(report.model_consistency_state[frame, pair_index]),
                "sensitivity_classification": str(report.sensitivity_classification[frame, pair_index]),
            }
            for name in numeric_names:
                value = float(getattr(report, name)[frame, pair_index])
                row[name] = "" if not np.isfinite(value) else value
            yield row


def _overlap_csv_tables(report: ModelOverlapReport):
    """One canonical row stream for export and byte-for-byte import verification."""
    metrics = _metric_rows(report)
    first = next(metrics)
    event_fields = list(ModelOverlapEvent("", "", 0, 0, 0, 0, 0, 0, 0, 0, "").to_dict())
    summary_fields = list(ModelOverlapTrialSummary("", "", 0, 0, 0, 0, 0, 0, 0, None, 0, 0, "", "").to_dict())
    yield "frame_metrics", list(first), chain((first,), metrics)
    yield "events", event_fields, (item.to_dict() for item in report.events)
    yield "trial_summaries", summary_fields, (item.to_dict() for item in report.trial_summaries)


@loading_stage("3D canonical CSV verification", nested_only=True)
def verify_model_overlap_csv_bundle(report: ModelOverlapReport, directory: str | Path) -> None:
    """Verify canonical CSV bytes without a second on-disk copy or full row list.

    Member receipts alone do not establish numerical/CSV agreement. This keeps
    that independent check, including exact UTF-8, newline and float formatting.
    """
    for role, fields, rows in _overlap_csv_tables(report):
        with (Path(directory) / f"model_overlap_{role}.csv").open("rb") as saved:
            class Comparator:
                def __init__(self, role: str) -> None:
                    self.role = role

                def write(self, text: str) -> int:
                    data = text.encode("utf-8")
                    if saved.read(len(data)) != data:
                        raise ValueError(
                            f"model3d bundle {self.role.replace('_', ' ')} CSV does not match "
                            "the canonical numerical report"
                        )
                    return len(text)

            writer = csv.DictWriter(Comparator(role), fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
            if saved.read(1):
                raise ValueError(
                    f"model3d bundle {role.replace('_', ' ')} CSV does not match "
                    "the canonical numerical report"
                )
