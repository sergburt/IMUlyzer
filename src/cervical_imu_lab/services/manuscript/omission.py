"""Omission for the manuscript article export."""

import math

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from ..analysis_artwork_style import BORDER, GRID, INK, MUTED
from ..analysis_geometry_rendering import COLORS


def omission_figure(scores):
    counts = range(2, 9)
    upper = max(
        25,
        5
        * math.ceil(
            max(np.max(array) for group in scores.values() for a in group.values() for array in a[:2]) / 5
        ),
    )
    lower = max(32, math.ceil(max(np.max(a[2]) for group in scores.values() for a in group.values())))
    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    width, height = (180, 172)
    fig = Figure(figsize=(width / 25.4, height / 25.4), dpi=150)
    FigureCanvasAgg(fig)
    SUMMARY_COLOR = "#000000"

    def interval(ax, x, low, mid, high, *, count_panel, layout_range=False):
        artist = ax.errorbar(
            x,
            mid,
            yerr=np.stack([mid - low, high - mid]),
            color=SUMMARY_COLOR,
            ecolor=SUMMARY_COLOR,
            fmt="D" if layout_range else "_",
            ms=5 / math.sqrt(2) if layout_range else (7 if count_panel else 2.1),
            markeredgewidth=0.7,
            elinewidth=0.8,
            capsize=1.6 if count_panel else 0.95,
            capthick=0.7,
            lw=0,
            zorder=4,
        )
        artist.lines[0].set_zorder(4.6)
        if layout_range:
            artist.lines[0].set(markeredgewidth=0, markeredgecolor="none")
        return artist

    sensor_order = [f"S{i}" for i in range(2, 9)]
    row_labels = [
        "Per-movement median\nRMS omission (mm)",
        "Per-layout median\nRMS omission (mm)",
        "Location-specific\nRMS omission (mm)",
    ]
    for r, baseline in enumerate([120.4, 66.3, 12.2]):
        for col, direction in enumerate(["flexion", "extension"]):
            ax = fig.add_axes([(13.7 + 88.6 * col) / width, baseline / height, 75.0 / width, 38.8 / height])
            ax.set_title(direction.capitalize(), color=INK, fontsize=9, pad=4)
            ax.set_xlabel("Number of retained nodes" if r < 2 else "Sensor node", color=INK, labelpad=2)
            ax.set_ylabel(row_labels[r], color=INK, labelpad=2)
            ax.tick_params(colors=MUTED, length=2.5, width=0.5, pad=2)
            for sp in ax.spines.values():
                sp.set(color=BORDER, linewidth=0.5)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=GRID, linewidth=0.5)
            ax.axhline(0, color=MUTED, lw=0.5, zorder=1)
            if r < 2:
                ax.set(
                    xlim=(1.55, 8.45), xticks=counts, ylim=(-0.7, upper), yticks=np.arange(0, upper + 1, 5)
                )
                plotted_medians = []
                for n in counts:
                    vals = scores[direction][n][r]
                    low, mid, high = (
                        np.quantile(vals, [0.25, 0.5, 0.75])
                        if r == 0
                        else (np.min(vals), np.median(vals), np.max(vals))
                    )
                    plotted_medians.append(mid)
                    jitter = np.linspace(-0.16, 0.16, len(vals)) if len(vals) > 1 else np.zeros(1)
                    (pts,) = ax.plot(
                        n + jitter, vals, ls="", marker="o", ms=2.7, color=COLORS[n], alpha=0.62, zorder=3
                    )
                    interval(
                        ax,
                        np.array([n]),
                        np.array([low]),
                        np.array([mid]),
                        np.array([high]),
                        count_panel=True,
                        layout_range=r == 1,
                    )
                summary_key = "median" if r == 0 else "layout_median"
                (line,) = ax.plot(
                    counts,
                    plotted_medians,
                    color="#17384b",
                    linewidth=0.8,
                    alpha=0.62,
                    zorder=2,
                    solid_joinstyle="round",
                    solid_capstyle="round",
                    gid=f"connected-{summary_key}-{direction}",
                )
            else:
                ax.set(
                    xlim=(-0.5, 6.5),
                    xticks=range(7),
                    xticklabels=sensor_order,
                    ylim=(-1, lower),
                    yticks=np.arange(0, lower + 1, 10),
                )
                offsets = np.random.default_rng(22).permutation(
                    np.linspace(-0.038, 0.038, len(scores[direction][2][2]))
                )
                for i, n in enumerate(counts):
                    values = scores[direction][n][2]
                    q25, med, q75 = np.quantile(values, [0.25, 0.5, 0.75], axis=0)
                    centres = np.arange(7) + (i - 3) * 0.085
                    for delta, y in zip(offsets, values, strict=True):
                        (dots,) = ax.plot(
                            centres + delta,
                            y,
                            ls="",
                            marker="o",
                            ms=2.7,
                            color=COLORS[n],
                            alpha=0.62,
                            zorder=3,
                        )
                    (median_line,) = ax.plot(
                        centres,
                        med,
                        color=COLORS[n],
                        linewidth=0.75,
                        alpha=0.62,
                        zorder=2,
                        solid_joinstyle="round",
                        solid_capstyle="round",
                        gid=f"node-medians-{direction}-{n}",
                    )
                    interval(ax, centres, q25, med, q75, count_panel=False)
    legend_handles = [Line2D([], [], ls="", label="Number of retained nodes")]
    legend_handles.extend(
        Line2D([], [], ls="", marker="o", ms=3.6, color=COLORS[n], label=str(n)) for n in counts
    )
    iqr, layout_range = fig.axes[0].containers[0], fig.axes[2].containers[0]
    iqr.set_label("Median and interquartile range")
    layout_range.set_label("Median and full layout range")
    legend_handles.extend((iqr, layout_range))
    legend = fig.legend(
        handles=legend_handles,
        ncol=len(legend_handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        frameon=False,
        handlelength=0.80,
        handletextpad=0.52,
        columnspacing=0.70,
        labelcolor=INK,
    )
    # The first column is a text heading and needs no blank symbol slot.
    heading = legend._legend_handle_box.get_children()[0].get_children()[0]
    heading.get_children()[0].set_visible(False)
    return fig
