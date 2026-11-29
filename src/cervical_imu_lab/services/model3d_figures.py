"""Frozen, content-addressed acquisition-projection scientific figures.

No tracking, poses or overlap are recalculated here. Viewer camera settings are
deliberately absent: the saved acquisition-camera report is the sole data source.
"""

import hashlib
import json
import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import ListedColormap

from cervical_imu_lab.video.model3d import assert_tracking_revision_binding, tracking_result_sha256
from cervical_imu_lab.video.model3d.display import STATUS, pair_heatmap_values
from cervical_imu_lab.video.model3d.grading import (
    UNKNOWN_COLOR,
    grade_values,
    measured_depths,
    normalize_scale,
)
from cervical_imu_lab.video.model3d.overlap import (
    ModelOverlapEvent,
    ModelOverlapReport,
    ModelOverlapTrialSummary,
    OverlapSensitivityConfiguration,
    OverlapThresholds,
)

from .figure_typography import apply_figure_typography

SCHEMA = "cervical_imu_lab.model3d_publication.v1"
FIGURES = {
    "3D-TIMELINE": "Acquisition-projection overlap timeline",
    "3D-HEATMAP": "Holder-pair overlap heatmap",
    "3D-EVENTS": "Projected overlap events",
}
LIMITATIONS = (
    "Planar, video-driven model—not measured 3D motion.",
    "Projected visual overlap and possible model intersection do not prove physical contact.",
    "Depth and front/back order are assumed or unknown; acquisition-camera projection is fixed.",
    "Missing and model-only observations are not evidence of clear separation.",
)


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def source_digest(source):
    data = {key: value for key, value in source.items() if key != "source_sha256"}
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def capture_source(bundle, tracking=None):
    """Detach all publication inputs; edits or new builds cannot change this source."""
    if tracking is not None:
        if tracking_result_sha256(tracking) != bundle.poses.tracking_result_sha256:
            raise ValueError("Sidecar and selected tracking data differ")
        assert_tracking_revision_binding(bundle.poses, tracking)
    manifest = bundle.to_provider_dict()
    metadata = bundle.poses.metadata
    draft = {} if tracking is None else _json_safe(tracking.metadata.get("draft_calculations") or {})
    limitations = list(LIMITATIONS)
    revision = str(metadata.get("tracking_revision_id") or "")
    if not revision:
        limitations.append("Legacy sidecar: exact tracking revision identity was not recorded.")
    if draft.get("enabled"):
        limitations.append("Draft — includes unreviewed predictions.")
    source = _json_safe(
        {
            "schema": SCHEMA,
            "sidecar_sha256": bundle.bundle_sha256,
            "tracking_sha256": bundle.poses.tracking_result_sha256,
            "tracking_revision_id": revision,
            "tracking_revision_mode": metadata.get("tracking_revision_mode", ""),
            "source_video_sha256": bundle.source_video_sha256,
            "manifest": manifest,
            "overlap": bundle.overlap.to_dict(),
            "draft_calculations": draft,
            "limitations": limitations,
            "scientific_accuracy_established": False,
            "clean_publication_allowed": False,
        }
    )
    source["source_sha256"] = source_digest(source)
    return source


def report_from_source(source):
    """Validate frozen identity, then reconstruct immutable display data only."""
    if not isinstance(source, dict):
        raise ValueError("3D publication source must be a frozen source object")
    try:
        return _validated_report(source)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("Incomplete or malformed 3D publication source") from exc


def _validated_report(source):
    if source.get("schema") != SCHEMA or source.get("source_sha256") != source_digest(source):
        raise ValueError("3D publication source has changed or has an unsupported schema")
    payload = deepcopy(source["overlap"])
    recorded_digest = payload.pop("report_sha256")
    payload["events"] = tuple(ModelOverlapEvent(**item) for item in payload["events"])
    payload["trial_summaries"] = tuple(
        ModelOverlapTrialSummary(**item) for item in payload["trial_summaries"]
    )
    payload["thresholds"] = OverlapThresholds(**payload["thresholds"])
    payload["sensitivity_configuration"] = OverlapSensitivityConfiguration(
        **payload["sensitivity_configuration"]
    )
    payload["sensor_pairs"] = tuple(tuple(pair) for pair in payload["sensor_pairs"])
    if payload["acquisition_image_size_px"] is not None:
        payload["acquisition_image_size_px"] = tuple(payload["acquisition_image_size_px"])
    payload.setdefault("projected_overlap_depth_mm", None)  # Legacy frozen reports keep their hash.
    if set(payload) != {field.name for field in fields(ModelOverlapReport)}:
        raise ValueError("Incomplete 3D publication overlap data")
    report = ModelOverlapReport(**payload)
    manifest = source["manifest"]
    poses = manifest["poses"]
    if (
        report.report_sha256 != recorded_digest
        or manifest["overlap"]["report_sha256"] != recorded_digest
        or poses["pose_series_sha256"] != report.pose_series_sha256
        or poses["tracking_result_sha256"] != source["tracking_sha256"]
        or poses["metadata"].get("tracking_revision_id", "") != source["tracking_revision_id"]
        or manifest["source_video_sha256"] != source["source_video_sha256"]
        or manifest["mesh"]["mesh_sha256"] != report.mesh_sha256
    ):
        raise ValueError("3D publication provenance does not match frozen overlap evidence")
    if source.get("clean_publication_allowed") or source.get("scientific_accuracy_established"):
        raise ValueError("Diagnostic 3D evidence cannot establish scientific accuracy")
    if any(item not in source.get("limitations", ()) for item in LIMITATIONS):
        raise ValueError("3D publication limitations must be retained")
    if (
        source.get("draft_calculations", {}).get("enabled")
        and "Draft — includes unreviewed predictions." not in source["limitations"]
    ):
        raise ValueError("Draft 3D publication evidence must retain its label")
    return report


def validate_source(source):
    report_from_source(source)
    return source["source_sha256"]


def draw_timeline(figure, report, scale=None):
    figure.clear()
    ax = figure.add_subplot(111)
    if report is None:
        ax.text(0.5, 0.5, "No overlap report", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        apply_figure_typography(figure)
        return ax
    if scale is not None:
        scale = normalize_scale(scale)
        grades = grade_values(measured_depths(report), scale)
        categories = [(i, f"≥ {value:g} mm", color) for i, (value, color) in enumerate(scale)]
        categories += [(-1, "Unavailable / model-only", UNKNOWN_COLOR)]
    else:
        categories = STATUS
    for code, label, color in categories:
        if scale is not None:
            mask = grades == code
        else:
            mask = (
                np.isin(report.status, ("clear", "near_overlap"))
                if code == "clear"
                else report.status == code
            )
        rows, pairs = np.nonzero(mask)
        if rows.size:
            ax.scatter(
                report.timestamps_s[rows], pairs, marker="|", s=48, color=color, label=label, linewidths=2
            )
    ax.set_yticks(range(len(report.sensor_pairs)), [f"{a}/{b}" for a, b in report.sensor_pairs], fontsize=8)
    ax.set_ylim(len(report.sensor_pairs) - 0.4, -0.6)
    ax.set_xlabel("Acquisition video PTS (s)")
    title = (
        "Projected visual overlap — acquisition camera"
        if scale is None
        else "Projected overlap thickness — not physical penetration"
    )
    if scale is not None and getattr(report, "projected_overlap_depth_mm", None) is None:
        title += " · rebuild sidecar for mm grading"
    ax.set_title(title, fontsize=10)
    if ax.collections:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=4, fontsize=7, frameon=False)
    apply_figure_typography(figure)
    return ax


def draw_heatmap(figure, report, metric="duration", scale=None):
    figure.clear()
    ax = figure.add_subplot(111)
    if report is None:
        ax.text(0.5, 0.5, "No overlap report", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        apply_figure_typography(figure)
        return ax
    sensors, values = pair_heatmap_values(report, metric)
    cmap = colormaps["YlOrRd"].copy()
    cmap.set_bad("#dce1e7")
    finite = values[np.isfinite(values)]
    vmax = 1.0 if metric == "covered_edge" else max(1e-6, float(np.max(finite)) if finite.size else 1.0)
    if scale is None:
        plot = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, vmin=0, vmax=vmax)
    else:
        scale = normalize_scale(scale)
        _, depths = pair_heatmap_values(report, "depth")
        grades = grade_values(depths, scale)
        cmap = ListedColormap([color for _, color in scale])
        cmap.set_bad(UNKNOWN_COLOR)
        plot = ax.imshow(np.ma.masked_where(grades < 0, grades), cmap=cmap, vmin=-0.5, vmax=len(scale) - 0.5)
    ax.set_xticks(range(len(sensors)), sensors)
    ax.set_yticks(range(len(sensors)), sensors)
    for i in range(len(sensors)):
        for j in range(len(sensors)):
            value = values[i, j]
            text = (
                "—"
                if not np.isfinite(value)
                else (f"{value:.0%}" if metric == "covered_edge" else f"{value:.2f}")
            )
            ax.text(j, i, text, ha="center", va="center", fontsize=8)
    if scale is None:
        figure.colorbar(plot, ax=ax, label="Fraction" if metric == "covered_edge" else "Seconds")
    else:
        bar = figure.colorbar(
            plot, ax=ax, ticks=range(len(scale)), label="Maximum projected overlap thickness (mm)"
        )
        bar.ax.set_yticklabels([f"≥ {value:g}" for value, _ in scale])
    unit = {"depth": "mm", "duration": "seconds", "covered_edge": "covered edge (%)"}[metric]
    title = (
        "Measured observations only · grey = unavailable / not applicable"
        if scale is None
        else f"Cells: {unit} · grey = unavailable / not applicable"
    )
    ax.set_title(title, fontsize=9)
    apply_figure_typography(figure)
    return ax
