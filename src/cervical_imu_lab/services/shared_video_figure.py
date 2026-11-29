"""Publication artwork from frozen shared-video records, without Qt widgets."""

import numpy as np
from matplotlib.figure import Figure

from .estimator_branches import BRANCH_LABELS
from .shared_video_registry import identity

TITLES = (
    "Holder chain / IMU overlay",
    "External angle / disagreement",
    "Per-sensor displacement",
    "Tracking confidence / visibility",
)


def render_shared_video_figure(specification):
    payload = {k: v for k, v in specification.items() if k != "specification_sha256"}
    if identity(payload) != specification.get("specification_sha256"):
        raise ValueError("Shared video figure specification identity mismatch")
    from .rendered_figure_cache import render_cached

    return render_cached(("shared_video", specification["specification_sha256"]),
                         lambda: _render_payload(payload))


def _render_payload(payload):
    index = payload["figure_index"]
    if index not in range(4):
        raise ValueError("Unknown shared video figure")
    dataset = payload["dataset"]
    figure = Figure(figsize=(11, 6))
    ax = figure.subplots()
    visible = payload.get("visible_branch_ids")
    for record in payload["comparisons"]:
        branch = record.get("binding", {}).get("branch_id", "primary")
        if visible is not None and branch not in visible:
            continue
        label = (
            payload.get("comparison_labels", {}).get(record.get("comparison_sha256"))
            or BRANCH_LABELS.get(branch, branch)
            or "IMU"
        )
        angle, spatial = record.get("angle", {}), record.get("spatial", {})
        if index == 0 and spatial.get("available") is not False:
            times = np.asarray(angle.get("video_time_s", []), float)
            if not times.size:
                continue
            timestamp = payload.get("playhead_video_time_s")
            timestamp = times[0] if timestamp is None else timestamp
            if not times[0] <= timestamp <= times[-1]:
                continue
            row = int(np.argmin(np.abs(times - timestamp)))
            for key, name, style in (
                ("video_positions_mm", "Video", "o-"),
                ("imu_positions_mm", label, "o--"),
            ):
                points = np.asarray(spatial.get(key, []), float)
                if points.ndim == 3 and np.isfinite(points[row, :, :2]).all(axis=1).any():
                    ax.plot(points[row, :, 0], points[row, :, 1], style, label=name)
        elif index == 1:
            times = np.asarray(angle.get("imu_time_s", []), float)
            if times.size:
                for key, name, style in (
                    ("video_angle_deg", "Video", "-"),
                    ("imu_angle_deg", label, "--"),
                    ("signed_difference_deg", f"{label} − Video", ":"),
                ):
                    ax.plot(times, np.asarray(angle[key], float), label=name, linestyle=style)
        elif index == 2 and spatial.get("available") is not False:
            times = np.asarray(spatial.get("imu_time_s", []), float)
            for column, sensor in enumerate(spatial.get("sensor_ids", [])):
                for key, name, style in (
                    ("video_displacement_mm", "Video", "-"),
                    ("imu_displacement_mm", label, "--"),
                ):
                    values = np.asarray(spatial.get(key, []), float)
                    if values.ndim == 2 and times.size:
                        ax.plot(times, values[:, column], label=f"{sensor} {name}", linestyle=style)
    if index == 0:
        if not ax.lines and dataset:
            tracking = dataset["tracking"]
            if dataset.get("draft_calculations"):
                from cervical_imu_lab.video.measurement_dataset import tracking_from_dataset

                view = tracking_from_dataset(dataset)
                tracking = {**tracking, "valid": view.valid, "centers_xy": view.centers_xy}
            scale = dataset.get("scale", {}).get("mm_per_px")
            sign = dataset.get("coordinate_conventions", {}).get("camera_anterior_x_sign")
            ids = tuple(tracking["sensor_ids"])
            times = np.asarray(tracking["timestamps_s"], float)
            timestamp = payload.get("playhead_video_time_s")
            timestamp = times[0] if timestamp is None and times.size else timestamp
            if (
                scale is not None
                and np.isfinite(scale)
                and scale > 0
                and sign in (-1, 1)
                and "S8" in ids
                and times.size
                and times[0] <= timestamp <= times[-1]
            ):
                row = int(np.argmin(np.abs(times - timestamp)))
                valid = np.asarray(tracking["valid"][row], bool)
                points = np.asarray(tracking["centers_xy"][row], float).copy()
                base = ids.index("S8")
                if valid[base] and np.isfinite(points[base]).all():
                    points -= points[base]
                    points *= (scale * sign, -scale)
                    points[~valid] = np.nan
                    ax.plot(points[:, 0], points[:, 1], "o-", label="Video only — unpaired")
        ax.set_aspect("equal", adjustable="datalim")
    elif index == 3:
        diagnostic = payload.get("tracking_diagnostics")
        tracking = (diagnostic["tracking"] if diagnostic is not None
                    else dataset["tracking"] if dataset else None)
        if diagnostic is not None:
            figure.text(.01, .01, diagnostic["source_label"], fontsize=7, wrap=True)
        if tracking is None:
            tracking = {"timestamps_s": [], "valid": [], "confidence": [], "sensor_ids": []}
        times = np.asarray(tracking["timestamps_s"], float)
        valid = np.asarray(tracking["valid"], bool)
        confidence = np.asarray(tracking["confidence"], float)
        for column, sensor in enumerate(tracking["sensor_ids"]):
            ax.plot(times, np.where(valid[:, column], confidence[:, column], np.nan), label=sensor)
    if ax.lines:
        ax.legend(fontsize=7)
    ax.set_title(TITLES[index])
    from .figure_presentation import add_figure_metadata

    if dataset and dataset.get("draft_calculations"):
        from cervical_imu_lab.video.draft_predictions import LABEL

        add_figure_metadata(figure, 0.5, 0.98, LABEL, ha="center", va="top", color="#92400e", fontsize=11)
    ax.set_xlabel(("Anterior position (mm)", "IMU time (s)", "IMU time (s)", "Video PTS (s)")[index])
    ax.set_ylabel(("Cranial position (mm)", "Angle (deg)", "Displacement (mm)", "Confidence")[index])
    add_figure_metadata(figure,
        0.02,
        0.02,
        "Diagnostic external holder measurement; not independent anatomical ground truth.",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    return figure
