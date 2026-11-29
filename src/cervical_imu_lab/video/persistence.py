"""Local annotation persistence and scientifically labelled tracking exports."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .comparison import external_angle_from_positions, holder_relative_positions

SCHEMA_VERSION = "1.0.0"


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _jsonable(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _atomic_write_json(destination: Path, payload: Mapping[str, Any]) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.writing")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    return destination


def file_sha256(path: str | Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_annotation_session(
    path: str | Path,
    annotation: Any,
    *,
    profile: Any | None = None,
    video_metadata: Any | None = None,
    synchronization: Any | None = None,
    tracking_result: Any | None = None,
    corrections: Iterable[Mapping[str, Any]] = (),
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Save investigator annotations separately from inferred tracking."""

    destination = Path(path).expanduser().resolve()
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "saved_at_utc": datetime.now(UTC).isoformat(),
        "annotation": _jsonable(annotation),
        "holder_profile": _jsonable(profile),
        "video_metadata": _jsonable(video_metadata),
        "synchronization": _jsonable(synchronization),
        "manual_corrections": _jsonable(tuple(corrections)),
        "evidence": {
            "video_is_independent_ground_truth": False,
            "holder_centers_are_rigid_geometry_derived": True,
            "hidden_points_must_not_be_reported_as_observed": True,
            "metric_scale_requires_documented_holder_edge_height": True,
        },
    }
    if isinstance(annotation, Mapping):
        # UI state belongs to the explicitly labelled annotation payload; it
        # must not replace saved manually observed point coordinates.
        payload["ui_state"] = _jsonable(annotation)
    if tracking_result is not None:
        payload["tracking_summary"] = {
            "backend_id": getattr(tracking_result, "backend_id", "unknown"),
            "sensor_ids": _jsonable(getattr(tracking_result, "sensor_ids", ())),
            "frame_count": len(getattr(tracking_result, "frame_indices", ())),
            "result_saved_in_session": False,
        }
    if extra is not None:
        payload["extra"] = _jsonable(extra)
    return _atomic_write_json(destination, payload)


def load_annotation_session(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("annotation-session file must contain a JSON object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported annotation-session schema: {payload.get('schema_version')!r}; "
            f"expected {SCHEMA_VERSION}"
        )
    if "annotation" not in payload:
        raise ValueError("annotation-session file is missing its investigator observations")
    return payload


def _tracking_arrays(result: Any) -> dict[str, np.ndarray]:
    arrays = {
        "frame_indices": np.asarray(result.frame_indices, dtype=np.int64),
        "timestamps_s": np.asarray(result.timestamps_s, dtype=np.float64),
        "endpoints_xy_px": np.asarray(result.endpoints_xy, dtype=np.float64),
        "centers_xy_px": np.asarray(result.centers_xy, dtype=np.float64),
        "orientation_rad_image": np.asarray(result.orientation_rad, dtype=np.float64),
        "confidence": np.asarray(result.confidence, dtype=np.float64),
        "valid": np.asarray(result.valid, dtype=bool),
    }
    optional_arrays = {
        "endpoint_observed": (getattr(result, "endpoint_observed", None), bool),
        "observation_source": (getattr(result, "observation_source", None), np.str_),
        "forward_backward_error_px": (getattr(result, "forward_backward_error_px", None), np.float64),
        "support_point_count": (getattr(result, "support_point_count", None), np.int64),
        "edge_length_ratio": (getattr(result, "edge_length_ratio", None), np.float64),
        "smoothed_endpoints_xy_px": (
            getattr(result, "smoothed_endpoints_xy", None),
            np.float64,
        ),
        "smoothed_centers_xy_px": (
            getattr(result, "smoothed_centers_xy", None),
            np.float64,
        ),
        "smoothed_orientation_rad_image": (
            getattr(result, "smoothed_orientation_rad", None),
            np.float64,
        ),
    }
    for name, (value, dtype) in optional_arrays.items():
        if value is not None:
            arrays[name] = np.asarray(value, dtype=dtype)
    return arrays


def _write_tracking_rows(
    destination: Path,
    result: Any,
    arrays: Mapping[str, np.ndarray],
    positions_mm: np.ndarray | None,
    smoothed_positions_mm: np.ndarray | None = None,
) -> None:
    fieldnames = (
        "frame_index",
        "presentation_time_s",
        "sensor_id",
        "observed",
        "valid_holder_pose",
        "direct_endpoint_observation_present",
        "confidence",
        "lower_endpoint_observed",
        "upper_endpoint_observed",
        "edge_observation_support",
        "observation_source",
        "lower_x_px",
        "lower_y_px",
        "upper_x_px",
        "upper_y_px",
        "sensing_center_x_px",
        "sensing_center_y_px",
        "holder_orientation_deg_image",
        "smoothed_lower_x_px",
        "smoothed_lower_y_px",
        "smoothed_upper_x_px",
        "smoothed_upper_y_px",
        "smoothed_sensing_center_x_px",
        "smoothed_sensing_center_y_px",
        "smoothed_holder_orientation_deg_image",
        "forward_backward_error_px",
        "support_point_count",
        "edge_length_ratio",
        "s8_relative_x_mm",
        "s8_relative_y_mm",
        "smoothed_s8_relative_x_mm",
        "smoothed_s8_relative_y_mm",
    )
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, frame_index in enumerate(arrays["frame_indices"]):
            for column, sensor_id in enumerate(result.sensor_ids):
                valid = bool(arrays["valid"][row, column])
                lower = arrays["endpoints_xy_px"][row, column, 0]
                upper = arrays["endpoints_xy_px"][row, column, 1]
                center = arrays["centers_xy_px"][row, column]
                smoothed_lower = (
                    arrays["smoothed_endpoints_xy_px"][row, column, 0]
                    if "smoothed_endpoints_xy_px" in arrays
                    else np.asarray((np.nan, np.nan), dtype=float)
                )
                smoothed_upper = (
                    arrays["smoothed_endpoints_xy_px"][row, column, 1]
                    if "smoothed_endpoints_xy_px" in arrays
                    else np.asarray((np.nan, np.nan), dtype=float)
                )
                smoothed_center = (
                    arrays["smoothed_centers_xy_px"][row, column]
                    if "smoothed_centers_xy_px" in arrays
                    else np.asarray((np.nan, np.nan), dtype=float)
                )
                metric = positions_mm[row, column] if positions_mm is not None else (np.nan, np.nan)
                smoothed_metric = (
                    smoothed_positions_mm[row, column]
                    if smoothed_positions_mm is not None
                    else (np.nan, np.nan)
                )
                endpoint_observed = (
                    arrays["endpoint_observed"][row, column]
                    if "endpoint_observed" in arrays
                    else np.asarray((valid, valid), dtype=bool)
                )
                lower_observed = bool(valid and endpoint_observed[0])
                upper_observed = bool(valid and endpoint_observed[1])
                observation_source = (
                    str(arrays["observation_source"][row, column])
                    if "observation_source" in arrays
                    else "unreported_legacy_source"
                )
                learned_prediction = (
                    "model" in observation_source and "prediction" in observation_source
                )
                if not valid:
                    endpoint_support = "unobserved"
                elif "endpoint_observed" not in arrays:
                    endpoint_support = "endpoint_support_unreported"
                elif lower_observed and upper_observed:
                    endpoint_support = "fully_observed"
                elif not lower_observed and not upper_observed:
                    endpoint_support = (
                        "learned_model_visible_prediction"
                        if learned_prediction
                        else "support_only_rigid_model_inferred"
                    )
                else:
                    endpoint_support = "partial_edge_model_inferred"
                writer.writerow(
                    {
                        "frame_index": int(frame_index),
                        "presentation_time_s": float(arrays["timestamps_s"][row]),
                        "sensor_id": str(sensor_id),
                        # Retained for CSV compatibility.  The explicit fields below
                        # distinguish a geometrically valid pose from direct image
                        # endpoint observations for learned trackers.
                        "observed": valid,
                        "valid_holder_pose": valid,
                        "direct_endpoint_observation_present": bool(
                            lower_observed or upper_observed
                        ),
                        "confidence": float(arrays["confidence"][row, column]),
                        "lower_endpoint_observed": lower_observed,
                        "upper_endpoint_observed": upper_observed,
                        "edge_observation_support": endpoint_support,
                        "observation_source": observation_source,
                        "lower_x_px": float(lower[0]) if valid else "",
                        "lower_y_px": float(lower[1]) if valid else "",
                        "upper_x_px": float(upper[0]) if valid else "",
                        "upper_y_px": float(upper[1]) if valid else "",
                        "sensing_center_x_px": float(center[0]) if valid else "",
                        "sensing_center_y_px": float(center[1]) if valid else "",
                        "holder_orientation_deg_image": (
                            float(np.rad2deg(arrays["orientation_rad_image"][row, column])) if valid else ""
                        ),
                        "smoothed_lower_x_px": (
                            float(smoothed_lower[0]) if valid and np.isfinite(smoothed_lower[0]) else ""
                        ),
                        "smoothed_lower_y_px": (
                            float(smoothed_lower[1]) if valid and np.isfinite(smoothed_lower[1]) else ""
                        ),
                        "smoothed_upper_x_px": (
                            float(smoothed_upper[0]) if valid and np.isfinite(smoothed_upper[0]) else ""
                        ),
                        "smoothed_upper_y_px": (
                            float(smoothed_upper[1]) if valid and np.isfinite(smoothed_upper[1]) else ""
                        ),
                        "smoothed_sensing_center_x_px": (
                            float(smoothed_center[0])
                            if valid and np.isfinite(smoothed_center[0])
                            else ""
                        ),
                        "smoothed_sensing_center_y_px": (
                            float(smoothed_center[1])
                            if valid and np.isfinite(smoothed_center[1])
                            else ""
                        ),
                        "smoothed_holder_orientation_deg_image": (
                            float(
                                np.rad2deg(
                                    arrays["smoothed_orientation_rad_image"][row, column]
                                )
                            )
                            if valid
                            and "smoothed_orientation_rad_image" in arrays
                            and np.isfinite(
                                arrays["smoothed_orientation_rad_image"][row, column]
                            )
                            else ""
                        ),
                        "forward_backward_error_px": (
                            float(arrays["forward_backward_error_px"][row, column])
                            if "forward_backward_error_px" in arrays
                            and np.isfinite(arrays["forward_backward_error_px"][row, column])
                            else ""
                        ),
                        "support_point_count": (
                            int(arrays["support_point_count"][row, column])
                            if "support_point_count" in arrays
                            else ""
                        ),
                        "edge_length_ratio": (
                            float(arrays["edge_length_ratio"][row, column])
                            if "edge_length_ratio" in arrays
                            and np.isfinite(arrays["edge_length_ratio"][row, column])
                            else ""
                        ),
                        "s8_relative_x_mm": float(metric[0]) if valid and np.isfinite(metric[0]) else "",
                        "s8_relative_y_mm": float(metric[1]) if valid and np.isfinite(metric[1]) else "",
                        "smoothed_s8_relative_x_mm": (
                            float(smoothed_metric[0])
                            if valid and np.isfinite(smoothed_metric[0])
                            else ""
                        ),
                        "smoothed_s8_relative_y_mm": (
                            float(smoothed_metric[1])
                            if valid and np.isfinite(smoothed_metric[1])
                            else ""
                        ),
                    }
                )


def _export_figures(
    directory: Path,
    result: Any,
    arrays: Mapping[str, np.ndarray],
    positions_mm: np.ndarray | None,
    smoothed_positions_mm: np.ndarray | None,
    comparison: Any | None,
    sensor_comparison: Any | None,
    orientation_comparison: Any | None,
    *,
    reference_index: int,
) -> dict[str, Path]:
    from matplotlib.figure import Figure

    exported: dict[str, Path] = {}
    times = arrays["timestamps_s"]
    confidence_figure = Figure(figsize=(11.0, 4.8), constrained_layout=True)
    axis = confidence_figure.subplots()
    confidence = np.where(arrays["valid"], arrays["confidence"], np.nan)
    image = axis.imshow(
        confidence.T,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        extent=(float(times[0]), float(times[-1]), -0.5, len(result.sensor_ids) - 0.5),
        vmin=0.0,
        vmax=1.0,
        cmap="viridis",
    )
    axis.set_yticks(np.arange(len(result.sensor_ids)), labels=result.sensor_ids)
    axis.set_xlabel("Observed video presentation time (s)")
    axis.set_ylabel("Holder / sensor identity")
    axis.set_title("Holder endpoint tracking visibility and confidence")
    if "endpoint_observed" in arrays:
        endpoint_counts = np.sum(arrays["endpoint_observed"], axis=2)
        partial = arrays["valid"] & (endpoint_counts == 1)
        frames, holders = np.nonzero(partial)
        if frames.size:
            axis.scatter(
                times[frames],
                holders,
                marker="x",
                color="white",
                linewidths=0.8,
                s=18,
                label="One endpoint inferred from rigid holder model",
            )
        support_only = arrays["valid"] & (endpoint_counts == 0)
        learned_support = np.zeros_like(support_only, dtype=bool)
        if "observation_source" in arrays:
            sources = np.asarray(arrays["observation_source"], dtype=np.str_)
            learned_support = (
                support_only
                & (np.char.find(sources, "model") >= 0)
                & (np.char.find(sources, "prediction") >= 0)
            )
        patch_support = support_only & ~learned_support
        frames, holders = np.nonzero(patch_support)
        if frames.size:
            axis.scatter(
                times[frames],
                holders,
                marker="o",
                facecolors="none",
                edgecolors="white",
                linewidths=0.8,
                s=24,
                label="Both endpoints inferred from robust patch features",
            )
        frames, holders = np.nonzero(learned_support)
        if frames.size:
            axis.scatter(
                times[frames],
                holders,
                marker="o",
                facecolors="none",
                edgecolors="white",
                linewidths=0.8,
                s=24,
                label="Learned-model coordinates; not direct endpoint observations",
            )
        if np.any(partial) or np.any(support_only):
            axis.legend(loc="upper right", fontsize=8)
    confidence_figure.colorbar(image, ax=axis, label="Tracking confidence; missing = unobserved")
    confidence_path = directory / "holder_tracking_visibility.png"
    confidence_figure.savefig(confidence_path, dpi=180)
    exported["visibility_figure"] = confidence_path

    if positions_mm is not None:
        figure = Figure(figsize=(11.0, 7.5), constrained_layout=True)
        angle_axis, displacement_axis = figure.subplots(2, 1, sharex=True)
        angle = external_angle_from_positions(
            positions_mm,
            result.sensor_ids,
            reference_index=reference_index,
        )
        angle_axis.plot(times, angle, color="#0F766E", linewidth=2.0, label="Video-derived holder chain")
        if comparison is not None and hasattr(comparison, "imu_angle_deg"):
            angle_axis.plot(
                comparison.video_time_s,
                comparison.imu_angle_deg,
                color="#334155",
                linewidth=1.4,
                label="Registered IMU estimate",
            )
        angle_axis.set_ylabel("Geometric endpoint-chain angle change (deg)")
        angle_axis.set_title("Holder-referenced video trajectory; not independent ground truth")
        angle_axis.legend(loc="best")
        for column, sensor in enumerate(result.sensor_ids):
            displacements = np.linalg.norm(
                positions_mm[:, column] - positions_mm[reference_index, column],
                axis=1,
            )
            displacement_axis.plot(times, displacements, linewidth=1.2, label=sensor)
        displacement_axis.set_xlabel("Observed video presentation time (s)")
        displacement_axis.set_ylabel("S8-relative displacement change (mm)")
        displacement_axis.legend(ncol=4, loc="best", fontsize=8)
        trajectory_path = directory / "holder_angle_and_displacement.png"
        figure.savefig(trajectory_path, dpi=180)
        exported["trajectory_figure"] = trajectory_path

    if positions_mm is not None and smoothed_positions_mm is not None:
        backend_id = str(getattr(result, "backend_id", ""))
        backend_label = (
            "Enhanced KLT"
            if backend_id == "klt"
            else "Advanced KLT"
            if backend_id == "advanced_klt"
            else backend_id or "tracker"
        )
        smoothing_figure = Figure(figsize=(11.0, 7.5), constrained_layout=True)
        angle_axis, adjustment_axis = smoothing_figure.subplots(2, 1, sharex=True)
        raw_angle = external_angle_from_positions(
            positions_mm,
            result.sensor_ids,
            reference_index=reference_index,
        )
        smoothed_angle = external_angle_from_positions(
            smoothed_positions_mm,
            result.sensor_ids,
            reference_index=reference_index,
        )
        angle_axis.plot(
            times,
            raw_angle,
            color="#64748B",
            linewidth=1.0,
            alpha=0.8,
            label=f"Raw {backend_label} observations",
        )
        angle_axis.plot(
            times,
            smoothed_angle,
            color="#0F766E",
            linewidth=2.0,
            label="Derived temporal representation",
        )
        angle_axis.set_ylabel("Geometric endpoint-chain angle change (deg)")
        angle_axis.set_title(
            f"{backend_label} temporal smoothing report · raw observations remain primary"
        )
        angle_axis.legend(loc="best")
        adjustment = np.linalg.norm(smoothed_positions_mm - positions_mm, axis=2)
        for column, sensor in enumerate(result.sensor_ids):
            adjustment_axis.plot(times, adjustment[:, column], linewidth=1.1, label=sensor)
        adjustment_axis.set_xlabel("Observed video presentation time (s)")
        adjustment_axis.set_ylabel("Smoothing adjustment (mm)")
        adjustment_axis.set_title("Derived-minus-raw magnitude; not measurement error")
        adjustment_axis.legend(ncol=4, loc="best", fontsize=8)
        smoothing_path = directory / "holder_raw_vs_temporal_smoothing.png"
        smoothing_figure.savefig(smoothing_path, dpi=180)
        exported["temporal_smoothing_figure"] = smoothing_path

    if comparison is not None and hasattr(comparison, "signed_difference_deg"):
        figure = Figure(figsize=(10.5, 5.2), constrained_layout=True)
        axis = figure.subplots()
        representation = str(comparison.metadata.get("video_representation", "unreported"))
        differences = np.asarray(comparison.signed_difference_deg, dtype=np.float64)
        axis.plot(
            comparison.imu_time_s,
            differences,
            color="#0F766E",
            linewidth=1.6,
            label="IMU minus holder-referenced video",
        )
        axis.axhline(0.0, color="#64748B", linewidth=0.9)
        if np.isfinite(comparison.summary.bias):
            axis.axhline(
                float(comparison.summary.bias),
                color="#DC2626",
                linestyle="--",
                linewidth=1.1,
                label=f"Observed phase bias {comparison.summary.bias:+.2f}°",
            )
        axis.set_xlabel("Matched IMU trial time (s)")
        axis.set_ylabel("Signed external-angle disagreement (deg)")
        axis.set_title(
            f"One registered trial: IMU/video disagreement · video={representation}; "
            "not independent accuracy"
        )
        axis.legend(loc="best")
        target = directory / "imu_video_external_angle_disagreement.png"
        figure.savefig(target, dpi=180)
        exported["angle_disagreement_figure"] = target

    if sensor_comparison is not None and hasattr(sensor_comparison, "euclidean_difference_mm"):
        figure = Figure(figsize=(11.0, 7.4), constrained_layout=True)
        phase_axis, summary_axis = figure.subplots(2, 1, sharex=False)
        ids = tuple(sensor_comparison.sensor_ids)
        for column, sensor in enumerate(ids):
            if sensor == sensor_comparison.metadata.get("base_sensor_id", "S8"):
                continue
            phase_axis.plot(
                sensor_comparison.imu_time_s,
                sensor_comparison.euclidean_difference_mm[:, column],
                linewidth=1.3,
                label=sensor,
            )
        phase_axis.set_xlabel("Matched IMU trial time (s)")
        phase_axis.set_ylabel("Planar position disagreement (mm)")
        phase_axis.set_title(
            "Registered IMU/video holder-centre disagreement; one trial · video="
            + str(sensor_comparison.metadata.get("video_representation", "unreported"))
        )
        phase_axis.legend(loc="best", ncol=4, fontsize=8)
        labels = [sensor for sensor in ids if sensor != sensor_comparison.metadata.get("base_sensor_id")]
        values = [float(sensor_comparison.per_sensor[sensor].rmse) for sensor in labels]
        summary_axis.bar(labels, values, color="#0F766E", alpha=0.85)
        summary_axis.set_xlabel("Holder / sensor identity; S8 omitted because its zero is structural")
        summary_axis.set_ylabel("One-trial planar RMSE (mm)")
        summary_axis.set_title("Time samples are dependent; bars are not independent replicates")
        target = directory / "imu_video_per_sensor_vector_disagreement.png"
        figure.savefig(target, dpi=180)
        exported["sensor_disagreement_figure"] = target

    if orientation_comparison is not None and hasattr(orientation_comparison, "signed_difference_deg"):
        figure = Figure(figsize=(11.0, 5.5), constrained_layout=True)
        axis = figure.subplots()
        base = orientation_comparison.metadata.get("base_sensor_id", "S8")
        for column, sensor in enumerate(orientation_comparison.sensor_ids):
            if sensor == base:
                continue
            axis.plot(
                orientation_comparison.imu_time_s,
                orientation_comparison.signed_difference_deg[:, column],
                linewidth=1.3,
                label=sensor,
            )
        axis.axhline(0.0, color="#64748B", linewidth=0.9)
        axis.set_xlabel("Matched IMU trial time (s)")
        axis.set_ylabel("Signed rotation-proxy disagreement (deg)")
        axis.set_title(
            "IMU model tangent versus holder-edge rotation; distinct estimands · video="
            + str(orientation_comparison.metadata.get("video_representation", "unreported"))
        )
        axis.legend(loc="best", ncol=4, fontsize=8)
        target = directory / "imu_video_holder_rotation_proxy_disagreement.png"
        figure.savefig(target, dpi=180)
        exported["orientation_disagreement_figure"] = target
    return exported


def _write_angle_agreement_rows(path: Path, comparison: Any) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = (
            "video_representation",
            "imu_time_s",
            "mapped_video_time_s",
            "imu_external_angle_deg",
            "video_external_angle_deg",
            "signed_imu_minus_video_deg",
            "matched_visible",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index in range(len(comparison.imu_time_s)):
            valid = bool(comparison.valid[index])
            writer.writerow(
                {
                    "video_representation": str(
                        comparison.metadata.get("video_representation", "unreported")
                    ),
                    "imu_time_s": float(comparison.imu_time_s[index]),
                    "mapped_video_time_s": float(comparison.video_time_s[index]),
                    "imu_external_angle_deg": float(comparison.imu_angle_deg[index]),
                    "video_external_angle_deg": float(comparison.video_angle_deg[index]) if valid else "",
                    "signed_imu_minus_video_deg": (
                        float(comparison.signed_difference_deg[index]) if valid else ""
                    ),
                    "matched_visible": valid,
                }
            )


def _write_sensor_agreement_rows(path: Path, comparison: Any) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = (
            "video_representation",
            "imu_time_s",
            "mapped_video_time_s",
            "sensor_id",
            "matched_visible",
            "imu_x_mm",
            "imu_y_mm",
            "video_x_mm",
            "video_y_mm",
            "signed_x_disagreement_mm",
            "signed_y_disagreement_mm",
            "euclidean_disagreement_mm",
            "structural_base_zero",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        base = comparison.metadata.get("base_sensor_id", "S8")
        for index in range(len(comparison.imu_time_s)):
            for column, sensor in enumerate(comparison.sensor_ids):
                observed = bool(comparison.valid[index, column])
                imu = comparison.imu_positions_mm[index, column]
                video = comparison.video_positions_mm[index, column]
                difference = comparison.vector_difference_mm[index, column]
                writer.writerow(
                    {
                        "video_representation": str(
                            comparison.metadata.get("video_representation", "unreported")
                        ),
                        "imu_time_s": float(comparison.imu_time_s[index]),
                        "mapped_video_time_s": float(comparison.video_time_s[index]),
                        "sensor_id": sensor,
                        "matched_visible": observed,
                        "imu_x_mm": float(imu[0]) if observed else "",
                        "imu_y_mm": float(imu[1]) if observed else "",
                        "video_x_mm": float(video[0]) if observed else "",
                        "video_y_mm": float(video[1]) if observed else "",
                        "signed_x_disagreement_mm": float(difference[0]) if observed else "",
                        "signed_y_disagreement_mm": float(difference[1]) if observed else "",
                        "euclidean_disagreement_mm": (
                            float(comparison.euclidean_difference_mm[index, column]) if observed else ""
                        ),
                        "structural_base_zero": bool(sensor == base),
                    }
                )


def _write_orientation_agreement_rows(path: Path, comparison: Any) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = (
            "video_representation",
            "imu_time_s",
            "mapped_video_time_s",
            "sensor_id",
            "matched_visible",
            "imu_smoothed_tangent_change_deg",
            "video_holder_rear_edge_rotation_change_deg",
            "signed_rotation_proxy_disagreement_deg",
            "physical_estimands_are_identical",
            "structural_base_zero",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        base = comparison.metadata.get("base_sensor_id", "S8")
        for index in range(len(comparison.imu_time_s)):
            for column, sensor in enumerate(comparison.sensor_ids):
                observed = bool(comparison.valid[index, column])
                writer.writerow(
                    {
                        "video_representation": str(
                            comparison.metadata.get("video_representation", "unreported")
                        ),
                        "imu_time_s": float(comparison.imu_time_s[index]),
                        "mapped_video_time_s": float(comparison.video_time_s[index]),
                        "sensor_id": sensor,
                        "matched_visible": observed,
                        "imu_smoothed_tangent_change_deg": (
                            float(comparison.imu_orientation_deg[index, column]) if observed else ""
                        ),
                        "video_holder_rear_edge_rotation_change_deg": (
                            float(comparison.video_orientation_deg[index, column]) if observed else ""
                        ),
                        "signed_rotation_proxy_disagreement_deg": (
                            float(comparison.signed_difference_deg[index, column]) if observed else ""
                        ),
                        "physical_estimands_are_identical": False,
                        "structural_base_zero": bool(sensor == base),
                    }
                )


def export_tracking_results(
    directory: str | Path,
    tracking_result: Any,
    *,
    comparison: Any | None = None,
    sensor_comparison: Any | None = None,
    orientation_comparison: Any | None = None,
    synchronization: Any | None = None,
    video_metadata: Any | None = None,
    source_video_sha256: str | None = None,
    geometry_metadata: Mapping[str, Any] | None = None,
    reviewed_edges: Mapping[int | str, Mapping[str, Any]] | None = None,
    reviewed_comparison_role: str = "single_rater_reviewed_point_disagreement",
    include_figures: bool = True,
    reference_index: int = 0,
    tracking_reference_role: str = "direction_aware_tracking_endpoint",
    x_anterior_sign: int = 1,
    multipass_result: Any | None = None,
    geometry_assisted_tracking: Any | None = None,
    tapnext_previous_revisions: Iterable[Any] = (),
) -> dict[str, Path]:
    destination = Path(directory).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    arrays = _tracking_arrays(tracking_result)
    if arrays["frame_indices"].size < 1:
        raise ValueError("cannot export an empty tracking result")
    if not 0 <= int(reference_index) < arrays["frame_indices"].size:
        raise ValueError("reference_index must identify an exported tracking frame")
    if int(x_anterior_sign) not in {-1, 1}:
        raise ValueError("x_anterior_sign must be -1 or +1")
    source_path = (
        video_metadata.get("source_path")
        if isinstance(video_metadata, Mapping)
        else getattr(video_metadata, "source_path", None)
    )
    expected_source_digest = None if source_video_sha256 is None else source_video_sha256.lower()
    if expected_source_digest is not None and (
        len(expected_source_digest) != 64
        or any(character not in "0123456789abcdef" for character in expected_source_digest)
    ):
        raise ValueError("source_video_sha256 must contain an exact 64-character SHA-256 digest")
    if source_path:
        actual_source_digest = file_sha256(source_path)
        if expected_source_digest is not None and actual_source_digest != expected_source_digest:
            raise ValueError("source video bytes no longer match the reviewed tracking footage")
    else:
        if expected_source_digest is not None:
            raise ValueError("a source video digest requires an independently verifiable video source path")
        actual_source_digest = None
    geometry_source_digest = (
        None if geometry_metadata is None else geometry_metadata.get("source_video_sha256")
    )
    if (
        actual_source_digest is not None
        and geometry_source_digest is not None
        and str(geometry_source_digest).lower() != actual_source_digest
    ):
        raise ValueError("applied IMU geometry and tracking export reference different video sources")
    profile = getattr(tracking_result, "profile", None)
    positions_mm: np.ndarray | None = None
    smoothed_positions_mm: np.ndarray | None = None
    metric_failure: str | None = None
    smoothed_metric_failure: str | None = None
    try:
        positions_mm = holder_relative_positions(
            tracking_result,
            profile,
            reference_index=int(reference_index),
            x_anterior_sign=int(x_anterior_sign),
        )
    except (AttributeError, KeyError, ValueError) as exc:
        metric_failure = str(exc)
    if getattr(tracking_result, "has_temporal_smoothing", False):
        try:
            smoothed_positions_mm = holder_relative_positions(
                tracking_result.temporally_smoothed_view(),
                profile,
                reference_index=int(reference_index),
                x_anterior_sign=int(x_anterior_sign),
            )
        except (AttributeError, KeyError, ValueError) as exc:
            smoothed_metric_failure = str(exc)

    arrays_path = destination / "holder_tracking_arrays.npz"
    saved_arrays = dict(arrays)
    if positions_mm is not None:
        saved_arrays["s8_relative_positions_mm"] = positions_mm
    if smoothed_positions_mm is not None:
        saved_arrays["smoothed_s8_relative_positions_mm"] = smoothed_positions_mm
    np.savez_compressed(arrays_path, **saved_arrays)
    csv_path = destination / "holder_tracking_observations.csv"
    _write_tracking_rows(
        csv_path,
        tracking_result,
        arrays,
        positions_mm,
        smoothed_positions_mm,
    )
    outputs: dict[str, Path] = {
        "arrays": arrays_path,
        "observations": csv_path,
    }
    for index, revision in enumerate(tapnext_previous_revisions, start=1):
        if getattr(revision, "backend_id", "") != "tapnext":
            raise ValueError("TAPNext revision history cannot contain another backend")
        revision_source = revision.metadata.get("tracker_input_preprocessing", {}).get("source_sha256")
        if actual_source_digest is not None and revision_source != actual_source_digest:
            raise ValueError("TAPNext revision history references another or unbound source video")
        prefix = f"holder_tapnext_previous_revision_{index:03d}"
        revision_path = destination / f"{prefix}.npz"
        revision_arrays = _tracking_arrays(revision)
        for key in ("raw_model_tracks_xy", "raw_model_tracks_upright_xy",
                    "model_point_visibility", "model_point_confidence"):
            if key in revision.metadata:
                revision_arrays[f"baseline__{key}"] = np.asarray(revision.metadata[key])
        for pass_index, item in enumerate(revision.metadata.get("tapnext_correction_passes", ())):
            for key in ("frame_indices", "point_indices", "raw_model_tracks_xy",
                        "raw_model_tracks_upright_xy", "model_point_visibility", "model_point_confidence"):
                if key in item:
                    revision_arrays[f"pass_{pass_index}__{key}"] = np.asarray(item[key])
        np.savez_compressed(revision_path, **revision_arrays)
        revision_provenance = _atomic_write_json(destination / f"{prefix}.json", {
            "schema": "cervical_imu_lab.tapnext_accepted_revision.v1",
            "meaning": "actual previously accepted trajectory; not the current run's recomputed baseline",
            "source_video_sha256": actual_source_digest,
            "profile": revision.profile,
            "sensor_ids": revision.sensor_ids,
            "metadata": revision.metadata,
        })
        outputs[f"tapnext_previous_revision_{index:03d}_arrays"] = revision_path
        outputs[f"tapnext_previous_revision_{index:03d}_provenance"] = revision_provenance
    if (getattr(tracking_result, "backend_id", "") == "tapnext"
            and getattr(tracking_result, "metadata", {}).get("tapnext_baseline_result")):
        from cervical_imu_lab.video.backends.tapnext import tapnext_baseline_view

        baseline = tapnext_baseline_view(tracking_result)
        baseline_arrays = _tracking_arrays(baseline)
        baseline_path = destination / "holder_tapnext_original_arrays.npz"
        np.savez_compressed(baseline_path, **baseline_arrays)
        baseline_csv = destination / "holder_tapnext_original_observations.csv"
        _write_tracking_rows(baseline_csv, baseline, baseline_arrays, None)
        outputs["tapnext_original_arrays"] = baseline_path
        outputs["tapnext_original_observations"] = baseline_csv
        correction_arrays = {}
        for index, item in enumerate(tracking_result.metadata.get("tapnext_correction_passes", ())):
            for key in ("frame_indices", "point_indices", "raw_model_tracks_xy",
                        "raw_model_tracks_upright_xy", "model_point_visibility", "model_point_confidence"):
                if key in item:
                    correction_arrays[f"pass_{index}__{key}"] = np.asarray(item[key])
        for key in ("raw_model_tracks_xy", "raw_model_tracks_upright_xy",
                    "model_point_visibility", "model_point_confidence"):
            if key in tracking_result.metadata:
                correction_arrays[f"baseline__{key}"] = np.asarray(tracking_result.metadata[key])
        correction_path = destination / "holder_tapnext_correction_evidence.npz"
        np.savez_compressed(correction_path, **correction_arrays)
        outputs["tapnext_correction_evidence"] = correction_path
    if geometry_assisted_tracking is not None:
        geometry_arrays_path = destination / "holder_geometry_assistance_evidence.npz"
        np.savez_compressed(
            geometry_arrays_path,
            **geometry_assisted_tracking.numeric_evidence(),
        )
        outputs["geometry_assistance_arrays"] = geometry_arrays_path
        evidence = geometry_assisted_tracking.evidence
        decisions = tuple(evidence.decisions)
        geometry_descriptor_path = _atomic_write_json(
            destination / "holder_geometry_assistance_descriptor.json",
            {
                "schema": "cervical_imu_lab.geometry_assistance_export.v1",
                "source_video_sha256": evidence.source_video_sha256,
                "geometry_provenance": evidence.geometry_provenance,
                "configuration": evidence.configuration,
                "decision_count": len(decisions),
                "accepted_count": sum(item.assisted is not None for item in decisions),
                "rejected_count": sum(item.rejected is not None for item in decisions),
                "missing_count": sum(item.missing is not None for item in decisions),
                "model_only_count": sum(item.model_only is not None for item in decisions),
                "soft_prior_scores": [
                    item.to_dict() for item in evidence.soft_prior_scores
                ],
                "raw_source_result_preserved": True,
                "model_only_enters_primary": False,
                "missing_data_filled": False,
                "cad_or_step_dependency": False,
            },
        )
        outputs["geometry_assistance_descriptor"] = geometry_descriptor_path
    if multipass_result is not None:
        multipass_arrays: dict[str, np.ndarray] = {}
        for representation in multipass_result.available_representations():
            for name, values in multipass_result.numeric_representation(
                representation
            ).items():
                multipass_arrays[f"{representation}__{name}"] = np.asarray(values)
        for name, values in multipass_result.quality_maps.numeric_maps().items():
            multipass_arrays[f"quality__{name}"] = np.asarray(values)
        multipass_arrays_path = destination / "holder_offline_multipass_evidence.npz"
        np.savez_compressed(multipass_arrays_path, **multipass_arrays)
        outputs["offline_multipass_arrays"] = multipass_arrays_path
        multipass_descriptor_path = _atomic_write_json(
            destination / "holder_offline_multipass_descriptor.json",
            {
                "schema": "cervical_imu_lab.offline_multipass_export.v1",
                "backend_id": getattr(multipass_result.fused, "backend_id", "unknown"),
                "available_representations": multipass_result.available_representations(),
                "metadata": dict(multipass_result.metadata),
                "reacquisition_hypotheses": multipass_result.reacquisition_hypotheses,
                "template_updates": multipass_result.template_updates,
                "source_pts_preserved": True,
                "coordinate_space": "upright_source_video_pixels",
                "missing_data_filled": False,
                "smoothing_is_derived_and_gap_preserving": True,
                "directional_or_cross_backend_agreement_is_accuracy": False,
                "imu_used_for_method_selection": False,
            },
        )
        outputs["offline_multipass_descriptor"] = multipass_descriptor_path
    if comparison is not None and hasattr(comparison, "signed_difference_deg"):
        angle_path = destination / "imu_video_external_angle_disagreement.csv"
        _write_angle_agreement_rows(angle_path, comparison)
        outputs["angle_disagreement"] = angle_path
    if sensor_comparison is not None and hasattr(sensor_comparison, "euclidean_difference_mm"):
        sensor_path = destination / "imu_video_per_sensor_disagreement.csv"
        _write_sensor_agreement_rows(sensor_path, sensor_comparison)
        outputs["sensor_disagreement"] = sensor_path
    if orientation_comparison is not None and hasattr(orientation_comparison, "signed_difference_deg"):
        orientation_path = destination / "imu_video_holder_rotation_proxy_disagreement.csv"
        _write_orientation_agreement_rows(orientation_path, orientation_comparison)
        outputs["orientation_disagreement"] = orientation_path
    reviewed_report = None
    if reviewed_edges:
        from cervical_imu_lab.video.manual_validation import (
            compare_tracking_to_reviewed_edges,
        )

        reviewed_report = compare_tracking_to_reviewed_edges(
            tracking_result,
            reviewed_edges,
            comparison_role=reviewed_comparison_role,
        )
        reviewed_csv_path = destination / "reviewed_endpoint_tracking_disagreement.csv"
        reviewed_rows = reviewed_report.rows_as_dicts()
        if reviewed_rows:
            with reviewed_csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=tuple(reviewed_rows[0]))
                writer.writeheader()
                writer.writerows(reviewed_rows)
            outputs["reviewed_endpoint_disagreement"] = reviewed_csv_path
        reviewed_summary_path = _atomic_write_json(
            destination / "reviewed_endpoint_tracking_disagreement_summary.json",
            {
                "backend_id": tracking_result.backend_id,
                "summary": reviewed_report.summary,
                "evidence": reviewed_report.evidence,
            },
        )
        outputs["reviewed_endpoint_disagreement_summary"] = reviewed_summary_path
    if include_figures:
        outputs.update(
            _export_figures(
                destination,
                tracking_result,
                arrays,
                positions_mm,
                smoothed_positions_mm,
                comparison,
                sensor_comparison,
                orientation_comparison,
                reference_index=int(reference_index),
            )
        )
    valid_fraction = {
        sensor: float(np.mean(arrays["valid"][:, column]))
        for column, sensor in enumerate(tracking_result.sensor_ids)
    }
    endpoint_support = None
    if "endpoint_observed" in arrays:
        endpoint_support = {}
        observations = np.sum(arrays["endpoint_observed"], axis=2)
        for column, sensor in enumerate(tracking_result.sensor_ids):
            valid = arrays["valid"][:, column]
            fully_observed = valid & (observations[:, column] == 2)
            partially_inferred = valid & (observations[:, column] == 1)
            support_only = valid & (observations[:, column] == 0)
            endpoint_support[sensor] = {
                "fully_observed_edge_frames": int(np.count_nonzero(fully_observed)),
                "partially_inferred_edge_frames": int(np.count_nonzero(partially_inferred)),
                "support_only_edge_frames": int(np.count_nonzero(support_only)),
                "fully_observed_edge_fraction": float(np.mean(fully_observed)),
                "partially_inferred_edge_fraction": float(np.mean(partially_inferred)),
                "support_only_edge_fraction": float(np.mean(support_only)),
            }
    observation_source_counts = None
    if "observation_source" in arrays:
        observation_source_counts = {}
        for column, sensor in enumerate(tracking_result.sensor_ids):
            values, counts = np.unique(arrays["observation_source"][:, column], return_counts=True)
            observation_source_counts[sensor] = {
                str(value): int(count) for value, count in zip(values, counts, strict=True)
            }
    learned_backend = str(tracking_result.backend_id) in {
        "tapir",
        "bootstapir",
        "tapir_online",
        "bootstapir_online",
        "tapnext",
        "tapnext_base",
        "bootstapnext",
        "cotracker3",
        "spatialtrackerv2",
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "backend_id": tracking_result.backend_id,
        "sensor_ids": tracking_result.sensor_ids,
        "frame_count": int(arrays["frame_indices"].size),
        "observed_time_start_s": float(arrays["timestamps_s"][0]),
        "observed_time_end_s": float(arrays["timestamps_s"][-1]),
        "visibility_fraction_per_sensor": valid_fraction,
        "holder_endpoint_observation_support": endpoint_support,
        "observation_source_counts_per_sensor": observation_source_counts,
        "holder_profile": profile,
        "video_metadata": video_metadata,
        "source_video_sha256": actual_source_digest,
        "synchronization": synchronization,
        "geometry_metadata": geometry_metadata,
        "tracking_metadata": getattr(tracking_result, "metadata", {}),
        "reviewed_endpoint_disagreement_summary": (
            None if reviewed_report is None else reviewed_report.summary
        ),
        "reviewed_endpoint_disagreement_evidence": (
            None if reviewed_report is None else reviewed_report.evidence
        ),
        "physiological_frame": {
            "base_sensor_id": "S8",
            "tracking_reference_role": tracking_reference_role,
            "paired_alignment": getattr(synchronization, "diagnostics", {}).get("alignment"),
            "body_reference_index": int(reference_index),
            "body_reference_frame_index": int(arrays["frame_indices"][reference_index]),
            "body_reference_timestamp_s": float(arrays["timestamps_s"][reference_index]),
            "x_anterior_sign": int(x_anterior_sign),
            "positive_y": "cranial",
        },
        "comparison_summary": getattr(comparison, "summary", None),
        "comparison_scope": getattr(comparison, "metadata", None),
        "sensor_comparison_summary": (
            {
                "unsigned_vector_per_sensor": sensor_comparison.per_sensor,
                "signed_xy_components_per_sensor": sensor_comparison.per_sensor_components,
                "scope": sensor_comparison.metadata,
            }
            if sensor_comparison is not None
            else None
        ),
        "orientation_comparison_summary": (
            {
                "per_sensor": orientation_comparison.per_sensor,
                "scope": orientation_comparison.metadata,
            }
            if orientation_comparison is not None
            else None
        ),
        "metric_positions_available": positions_mm is not None,
        "metric_positions_unavailable_reason": metric_failure,
        "temporal_smoothing": {
            "available": "smoothed_endpoints_xy_px" in arrays,
            "raw_observations_preserved": True,
            "derived_representation_only": True,
            "validity_mask_shared_with_raw": True,
            "metric_positions_available": smoothed_positions_mm is not None,
            "metric_positions_unavailable_reason": smoothed_metric_failure,
        },
        "measured_2d_geometry_assistance": (
            None
            if geometry_assisted_tracking is None
            else {
                "available": True,
                "geometry_sha256": geometry_assisted_tracking.evidence.geometry_provenance.get(
                    "geometry_sha256"
                ),
                "configuration_sha256": geometry_assisted_tracking.evidence.configuration.get(
                    "configuration_sha256"
                ),
                "mode": geometry_assisted_tracking.evidence.configuration.get("mode"),
                "raw_source_result_preserved": True,
                "model_only_enters_primary": False,
                "missing_data_filled": False,
                "cad_or_step_dependency": False,
            }
        ),
        "offline_multipass": (
            None
            if multipass_result is None
            else {
                "available": True,
                "representations": multipass_result.available_representations(),
                "source_pts_preserved": True,
                "quality_maps_exported": True,
                "top_k_and_null_hypotheses_exported": True,
                "template_update_audit_exported": True,
                "missing_data_filled": False,
                "imu_used_for_method_selection": False,
            }
        ),
        "evidence": {
            "source": (
                "investigator_digitized_initial_edges_plus_learned_point_predictions"
                if learned_backend
                else "investigator_digitized_rigid_holder_edges"
            ),
            "output": "holder_geometry_referenced_monocular_2d_sensor_center_proxy",
            "video_is_independent_ground_truth": False,
            "camera_intrinsics_independently_calibrated": False,
            "hardware_synchronization_present": False,
            "s8_origin_zero_is_frame_definition": True,
            "initial_video_geometry_agreement_may_be_structural": True,
            "missing_visibility_is_not_an_observation": True,
            "single_observed_endpoint_requires_explicit_rigid_model_inference": True,
            "support_only_pose_requires_explicit_rigid_patch_inference": not learned_backend,
            "learned_coordinates_are_model_predictions_not_direct_observations": (
                learned_backend
            ),
        },
        "files": {path.name: file_sha256(path) for path in outputs.values()},
    }
    metadata_path = _atomic_write_json(destination / "holder_tracking_provenance.json", payload)
    outputs["provenance"] = metadata_path
    return outputs
