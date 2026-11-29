"""Shared paired box plots; display options never alter observations or peers."""

from copy import deepcopy
from dataclasses import asdict, is_dataclass

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .analysis_artwork_style import SERIES as COLORS
from .analysis_artwork_style import analysis_legend


def set_connections(figure, visible):
    for ax in figure.axes:
        for line in ax.lines:
            if line.get_gid() == "imu-video-connection":
                line.set_visible(visible)


def publication_view(figure, current=False):
    from .figure_view import capture_view

    view = capture_view(figure)
    if not current and hasattr(figure, "_paired_default_view"):
        for axes, default in zip(view["axes"], figure._paired_default_view["axes"], strict=True):
            axes["xlim"], axes["ylim"] = default["xlim"], default["ylim"]
    return view


def draw_paired(figure, figure_id, data):
    from .figure_view import capture_view

    video = data["paired_video"]["branches"]
    branches = data.get("branches") or {"primary": {"data": data, "label": ""}}
    sensor = figure_id.startswith("sensor_")
    repeat = figure_id in {"trial_angle_rmse", "sensor_vector_repeatability"}
    if figure_id.startswith("endpoint_angle"):
        key, value, ylabel = "endpoint", "endpoint_deg", "Endpoint signed external-angle change (deg; CCW +)"
    elif figure_id.startswith("sensor_displacement"):
        key, value, ylabel = "displacement", "displacement_mm", "Resultant endpoint displacement (mm)"
    elif sensor:
        key, value, ylabel = (
            "vector_repeatability",
            "disagreement_mm",
            "LOTO displacement-vector disagreement (mm)",
        )
    else:
        key, value, ylabel = "angle_rmse", "rmse_deg", "Trial LOTO external-angle RMSE (deg)"
    panels = ("flexion", "extension") if repeat else (figure_id.rsplit("_", 1)[-1],)
    figure.set_size_inches(16 if sensor else 11, 5.8 * len(branches) + 1)
    axes = figure.subplots(len(branches), len(panels), squeeze=False)
    has_direction_marks = False
    for row, (branch_id, branch) in enumerate(branches.items()):
        imu = [asdict(r) if is_dataclass(r) else r for r in branch["data"]["observations"]]
        flags = data.get("_direction_sign_flags", {}).get(branch_id)
        if flags is not None:
            imu = [{**r, "gross_direction_sign_consistent": flags.get(r["trial_id"])} for r in imu]
        vrows = video[branch_id][key]
        for col, panel in enumerate(panels):
            ax = axes[row, col]
            ir = [r for r in imu if panel == "combined" or r["movement"] == panel]
            vr = [r for r in vrows if panel == "combined" or r["movement"] == panel]
            groupkey = "sensor_id" if sensor else "series"
            groups = sorted({r[groupkey] for r in ir + vr}, reverse=sensor)
            ticks, labels = [], []
            for g, group in enumerate(groups):
                points = []
                counts = []
                for modality, records in enumerate((ir, vr)):
                    records = sorted(
                        [r for r in records if r[groupkey] == group and np.isfinite(r[value])],
                        key=lambda r: r["trial_id"],
                    )
                    x = g * 2.4 + modality
                    ticks.append(x)
                    labels.append("IMU" if modality == 0 else "Video")
                    counts.append(len(records))
                    if records:
                        bp = ax.boxplot(
                            [[r[value] for r in records]],
                            positions=[x],
                            widths=0.78,
                            patch_artist=True,
                            showfliers=False,
                            medianprops={"color": "#183747", "linewidth": 1.5},
                            whiskerprops={"color": "#6B8194"},
                            capprops={"color": "#6B8194"},
                        )
                        bp["boxes"][0].set(
                            facecolor="white" if modality else "#BCDAD8",
                            edgecolor="#6FAEAA",
                            hatch="///" if modality else None,
                            gid="iqr-video-box" if modality else "iqr-box",
                        )
                    else:
                        ax.text(
                            x,
                            0.03,
                            "Unavailable",
                            transform=ax.get_xaxis_transform(),
                            rotation=90,
                            ha="center",
                            va="bottom",
                            fontsize=7,
                            color="#6B8194",
                        )
                    mapped = {}
                    for i, r in enumerate(records):
                        xx = x + (i - (len(records) - 1) / 2) * min(0.045, 0.5 / max(len(records), 1))
                        color = COLORS.get(r["series"], "#667D8D")
                        marker = "D" if r["movement"] == "extension" else "o"
                        yy = r[value]
                        if modality:
                            ax.scatter(
                                xx,
                                yy,
                                s=48,
                                marker="o",
                                facecolors="white",
                                edgecolors=color,
                                linewidths=1,
                                zorder=4,
                            )
                        ax.scatter(
                            xx,
                            yy,
                            s=13 if modality else 20,
                            marker=marker,
                            color=color,
                            edgecolors="white",
                            linewidths=0.3,
                            zorder=5,
                        )
                        if r.get("gross_direction_sign_consistent") is False:
                            has_direction_marks = True
                            ax.scatter(xx, yy, s=30, marker="x", color="#D62728", linewidths=0.8, zorder=6)
                        mapped[r["trial_id"]] = (xx, yy, color)
                    points.append(mapped)
                for trial in sorted(points[0].keys() & points[1].keys()):
                    a, b = points[0][trial], points[1][trial]
                    (line,) = ax.plot(
                        [a[0], b[0]], [a[1], b[1]], "--", color=a[2], alpha=0.32, lw=0.8, zorder=2
                    )
                    line.set_gid("imu-video-connection")
                placement = next((r.get("placement", "") for r in ir + vr if r[groupkey] == group), "")
                ax.text(
                    g * 2.4 + 0.5,
                    -0.10,
                    f"{group}" + (f"\n{placement}" if placement else "") + f"\nn={counts[0]}/{counts[1]}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8,
                    color="#526B7C",
                    gid="paired-group-label",
                )
            ni, nv = len({r["trial_id"] for r in ir}), len({r["trial_id"] for r in vr})
            prefix = (branch.get("label", "") + " · ") if branch.get("label") else ""
            ax.set_title(
                f"{prefix}{panel.capitalize()} · {ni} IMU / {nv} Video trials",
                fontsize=10,
            )
            ax.set_xticks(ticks, labels, fontsize=8)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            if not groups:
                ax.text(0.5, 0.5, "No eligible observations", transform=ax.transAxes, ha="center")
    handles = [Line2D([], [], marker="o", ls="", color=c, label=s) for s, c in COLORS.items()]
    handles += [
        Line2D([], [], marker=m, ls="", color="#667D8D", label=f"IMU · {d}")
        for m, d in [("o", "flexion"), ("D", "extension")]
    ]
    # Two overlaid markers faithfully reproduce the encircled Video glyphs.
    from matplotlib.legend_handler import HandlerTuple

    for m, _d in [("o", "flexion"), ("D", "extension")]:
        handles.append(
            (
                Line2D([], [], marker="o", ms=8, mfc="white", mec="#667D8D", ls=""),
                Line2D([], [], marker=m, ms=4, color="#667D8D", ls=""),
            )
        )
    labels = [h.get_label() for h in handles[:5]] + ["Video · flexion", "Video · extension"]
    handles += [
        Patch(facecolor="#BCDAD8", edgecolor="#6FAEAA"),
        Patch(facecolor="white", edgecolor="#6FAEAA", hatch="///"),
        Line2D([], [], color="#183747"),
    ]
    labels += ["IMU box", "Video box", "Median; box=IQR; whisker=1.5×IQR"]
    if has_direction_marks:
        handles.append(Line2D([], [], marker="x", ls="", color="#D62728"))
        labels.append("Direction-sign warning retained")
    title = {
        "endpoint": "External-angle endpoints",
        "displacement": "Sensor displacement",
        "angle_rmse": "Trial-angle repeatability",
        "vector_repeatability": "Sensor-vector repeatability",
    }[key]
    figure.suptitle(title + " | adjacent IMU–Video pairs", fontsize=14, fontweight="bold", color="#183747")
    analysis_legend(figure,
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=6,
        fontsize=8,
        handler_map={tuple: HandlerTuple(ndivide=1)},
    )
    note = (
        "Original IMU cohort retained; Video uses available exact-revision observations. "
        "Counts are IMU/Video; missing is not zero."
    )
    note += "\nDashed connections (when shown) join the same trial; box populations may differ."
    note += (
        "\nRepeatability uses each modality’s own within-series/direction peers; not accuracy."
        if repeat
        else ""
    )
    note += (
        "\nDisplacement is chronological start-to-end distance, not path length. "
        "S8 zero is imposed by anchoring."
        if key == "displacement"
        else ""
    )
    if not sensor:
        note += "\nVideo centre-chord angles and IMU model tangents have different spatial support."
    from .figure_presentation import add_figure_footnote

    add_figure_footnote(figure, 0.06, 0.025, note, fontsize=8, color="#526B7C", va="bottom")
    figure.subplots_adjust(top=0.83, bottom=0.25, hspace=0.65, wspace=0.24)
    figure._paired_default_view = deepcopy(capture_view(figure))
    return figure
