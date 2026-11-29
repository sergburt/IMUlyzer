"""Components for the manuscript article export."""

import math

import matplotlib
import numpy as np
from matplotlib.lines import Line2D

from ..analysis_artwork_style import BORDER, GRID, INK, MUTED
from ..analysis_geometry_rendering import COLORS
from .data import DIRECTIONS, ORDER
from .layout import canvas


def component_figure(meta, samples, estimates):
    nodes = list(ORDER[1:])
    extent = max(
        [abs(r["difference_mm"]) for r in samples]
        + [abs(r[k]) for r in estimates for k in ("ci95_low_mm", "ci95_high_mm")]
    )
    limit = max(45, 10 * math.ceil(extent / 10)) if extent > 45 else 45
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
    extra_side_margin_pt = 2.5 * 72 / 25.4
    left_pt, right_pt, gap_pt = (
        39.5 + extra_side_margin_pt - 3.25 * 72 / 25.4,
        total_pt - 3.8 - extra_side_margin_pt,
        13 * 72 / 25.4,
    )
    panel_pt = (right_pt - left_pt - gap_pt) / 2
    fig.subplots_adjust(
        left=left_pt / total_pt,
        right=right_pt / total_pt,
        bottom=0.089,
        top=0.89,
        wspace=gap_pt / panel_pt,
        hspace=0.36,
    )
    display_nodes = ["S8", *nodes]
    node_colors = {f"S{i}": COLORS[i + 1] for i in range(1, 8)}
    summary_color = "#000000"
    for col, (direction, n) in enumerate([(d, sum(m["direction"] == d for m in meta)) for d in DIRECTIONS]):
        trial_ids = [tr["trial_id"] for tr in meta if tr["direction"] == direction]
        offsets = dict(zip(trial_ids, np.linspace(-0.16, 0.16, n), strict=False))
        for row, comp in enumerate(["x", "y"]):
            ax = axs[row, col]
            vals = [
                next(
                    r
                    for r in estimates
                    if r["direction"] == direction and r["sensor_id"] == node and (r["component"] == comp)
                )
                for node in nodes
            ]
            mu = np.array([r["mean_mm"] for r in vals])
            lo = np.array([r["ci95_low_mm"] for r in vals])
            hi = np.array([r["ci95_high_mm"] for r in vals])
            horizontal = comp == "x"
            ax.set_axisbelow(True)
            ax.grid(axis="x" if horizontal else "y", color=GRID, lw=0.5)
            zero_line = ax.axvline if horizontal else ax.axhline
            zero_line(0, color=MUTED, lw=0.8, ls="--", zorder=2)
            panel = [r for r in samples if r["direction"] == direction and r["component"] == comp]
            differences = np.array([r["difference_mm"] for r in panel])
            categories = np.arange(1, len(display_nodes))
            positions = [categories[nodes.index(r["sensor_id"])] + offsets[r["trial_id"]] for r in panel]
            x, y = (differences, positions) if horizontal else (positions, differences)
            ax.scatter(
                x,
                y,
                s=10,
                color=[node_colors[r["sensor_id"]] for r in panel],
                alpha=0.65,
                linewidths=0,
                zorder=2.1,
            )
            interval = np.stack([mu - lo, hi - mu])
            error_args = (
                dict(x=mu, y=categories, xerr=interval)
                if horizontal
                else dict(x=categories, y=mu, yerr=interval)
            )
            err = ax.errorbar(
                **error_args,
                fmt="o",
                color=summary_color,
                ecolor=summary_color,
                markersize=4,
                elinewidth=1,
                capsize=3,
                capthick=1,
                zorder=3,
            )
            (reference,) = ax.plot(
                [0], [0], marker="D", ms=4, mfc="white", mec=INK, mew=0.85, linestyle="none", zorder=4
            )
            ax.set_title(f"{direction.capitalize()} (n = {n})", color=INK, pad=9)
            if horizontal:
                ax.set(
                    xlim=(-limit, limit),
                    ylim=(-0.55, 8.12),
                    xticks=np.arange(-int(limit // 10) * 10, int(limit // 10) * 10 + 1, 10),
                    yticks=range(8),
                    yticklabels=display_nodes,
                )
                for xpos, word, align in [(0.02, "Posterior", "left"), (0.98, "Anterior", "right")]:
                    ax.text(
                        xpos, 0.975, word, transform=ax.transAxes, ha=align, va="top", color=MUTED, fontsize=8
                    )
                ax.set_xlabel("Anterior–posterior difference (mm)", color=INK)
                ax.set_ylabel("Sensor node", color=INK, labelpad=3)
            else:
                ax.set(
                    ylim=(-limit, limit),
                    xlim=(-0.55, 7.55),
                    yticks=np.arange(-int(limit // 10) * 10, int(limit // 10) * 10 + 1, 10),
                    xticks=range(8),
                    xticklabels=display_nodes,
                )
                for ypos, word, align in [(0.975, "Cranial", "top"), (0.025, "Caudal", "bottom")]:
                    ax.text(
                        0.02, ypos, word, transform=ax.transAxes, ha="left", va=align, color=MUTED, fontsize=8
                    )
                ax.set_ylabel("Cranial–caudal difference (mm)", color=INK, labelpad=3)
                ax.set_xlabel("Sensor node", color=INK)
            ax.tick_params(colors=MUTED, width=0.5, length=2.5)
            for sp in ax.spines.values():
                sp.set_color(BORDER)
    sensor_handles = [
        Line2D([], [], ls="none", marker="o", ms=3.2, mew=0, color=colour, alpha=0.65, label=node)
        for node, colour in node_colors.items()
    ]
    sensor_handles.insert(0, Line2D([], [], ls="none", label="Paired difference"))
    legend_labels = [
        "Paired difference",
        *node_colors,
        "S8 fixed reference",
        "Mean and 95% confidence interval",
    ]
    fig.legend(
        [*sensor_handles, reference, err],
        legend_labels,
        ncol=len(legend_labels),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        frameon=False,
        fontsize=8,
        columnspacing=0.95,
        handlelength=0.85,
        handletextpad=0.48,
    )
    return fig
