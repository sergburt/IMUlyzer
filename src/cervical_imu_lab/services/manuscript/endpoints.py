"""Endpoints for the manuscript article export."""

import math

import matplotlib
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import HPacker, TextArea

from ..analysis_artwork_style import BORDER, GRID, INK, MUTED
from .data import DIRECTIONS, ORDER
from .layout import canvas, series_colors


def endpoint_figure(meta, points):
    nodes = list(ORDER[1:])
    metrics = ["absolute_magnitude_difference_mm", "vector_disagreement_mm"]
    summaries = []
    for direction in DIRECTIONS:
        for metric in metrics:
            for node in nodes:
                vals = [r[metric] for r in points if r["direction"] == direction and r["sensor_id"] == node]
                q25, median, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
                summaries.append(
                    dict(direction=direction, metric=metric, sensor_id=node, q25=q25, median=median, q75=q75)
                )
    maximum = max(r[m] for r in points for m in metrics)
    limit = 10 * math.ceil(maximum / 10) if maximum > 45 else 45
    colors = series_colors(r["series"] for r in meta)
    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.5,
        }
    )
    fig = canvas((180 / 25.4, 140 / 25.4))
    axs = fig.subplots(2, 2)
    total_pt = 180 * 72 / 25.4
    left_pt, right_pt, gap_pt = (39.5, total_pt - 3.8, 15.5 * 72 / 25.4)
    panel_pt = (right_pt - left_pt - gap_pt) / 2
    fig.subplots_adjust(
        left=left_pt / total_pt,
        right=right_pt / total_pt,
        bottom=0.089,
        top=0.89,
        wspace=gap_pt / panel_pt,
        hspace=0.36,
    )
    labels = ["Absolute displacement\nmagnitude difference (mm)", "Displacement vector\ndisagreement (mm)"]
    summary_marks = []
    for col, (direction, n) in enumerate([(d, sum(m["direction"] == d for m in meta)) for d in DIRECTIONS]):
        trials = [m["trial_id"] for m in meta if m["direction"] == direction]
        offsets = dict(zip(trials, np.linspace(-0.19, 0.19, n), strict=False))
        for row, metric in enumerate(metrics):
            ax = axs[row, col]
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set(
                xlim=(-0.55, 6.55),
                ylim=(-1, limit),
                xticks=range(7),
                xticklabels=nodes,
                yticks=np.arange(0, limit + 1, 10),
            )
            ax.set_xlabel("Sensor node")
            ax.set_title(f"{direction.capitalize()} (n = {n})", pad=9, color=INK)
            ax.set_ylabel(labels[row], color=INK)
            ax.yaxis.set_label_position("left")
            ax.yaxis.labelpad = 3
            ax.tick_params(colors=MUTED, width=0.5, length=2.5)
            for sp in ax.spines.values():
                sp.set_color(BORDER)
            for j, node in enumerate(nodes):
                s = next(
                    x
                    for x in summaries
                    if x["direction"] == direction and x["metric"] == metric and (x["sensor_id"] == node)
                )
                for r in points:
                    if r["direction"] == direction and r["sensor_id"] == node:
                        ax.scatter(
                            j + offsets[r["trial_id"]],
                            r[metric],
                            s=11,
                            color=colors[r["series"]],
                            edgecolor="white",
                            linewidth=0.35,
                            alpha=0.8,
                            zorder=3,
                        )
                lower, median, upper = (s["q25"], s["median"], s["q75"])
                interval = ax.errorbar(
                    j,
                    median,
                    yerr=[[median - lower], [upper - median]],
                    fmt="_",
                    ms=7,
                    markeredgewidth=0.7,
                    color="black",
                    ecolor="black",
                    elinewidth=0.8,
                    capsize=1.6,
                    capthick=0.7,
                    lw=0,
                    zorder=4,
                )
                interval.lines[0].set_zorder(4.6)
                summary_marks.append(interval)
    series_handles = [
        Line2D([], [], marker="o", linestyle="", ms=3.5, color=color, label=series)
        for series, color in colors.items()
    ]
    interval.set_label("Median and interquartile range")
    legend = fig.legend(
        handles=[*series_handles, interval],
        ncol=len(series_handles) + 1,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.998),
        frameon=False,
        columnspacing=1.3,
        handlelength=0.65,
        handletextpad=0.32,
    )
    for item in legend.findobj(HPacker):
        if any(
            isinstance(child, TextArea) and child.get_text() == interval.get_label()
            for child in item.get_children()
        ):
            item.sep += 6
    median_width_pt = 14
    cap_width_pt = 7
    for mark in summary_marks:
        median_mark, caps, _ = mark.lines
        median_mark.set_markersize(median_width_pt)
        for cap in caps:
            cap.set_markersize(cap_width_pt)
    return fig
