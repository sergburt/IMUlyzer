"""Parameters for the manuscript article export."""

import math

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from ..analysis_artwork_style import BORDER, GRID, INK, MUTED, style_analysis
from .layout import series_colors


def parameter_figure(settings, plotdata, series):
    colors = series_colors(series.values())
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
        }
    )
    W, H = (180.0, 149.0)
    fig = Figure(figsize=(W / 25.4, H / 25.4), dpi=150)
    FigureCanvasAgg(fig)
    TEAL = "#0c8281"
    x = np.arange(1, 28)
    for k, d in enumerate(plotdata):
        row, col = divmod(k, 2)
        ax = fig.add_axes([(15.4 + 87.3 * col) / W, (96 - 56 * row) / H, 73.9 / W, 39 / H])
        for start in [0.5, 9.5, 18.5]:
            ax.axvspan(start, start + 3, color="#e6e9ed", alpha=0.55, lw=0, zorder=0)
        ax.axvspan(13.6, 14.4, facecolor="#dceee9", edgecolor=TEAL, lw=0.5, zorder=0)
        for split in [9.5, 18.5]:
            ax.axvline(split, color=MUTED, lw=0.5, alpha=0.6, zorder=1)
        for i, (tid, values) in enumerate(zip(d["ids"], d["y"], strict=False)):
            jitter = np.linspace(-0.27, 0.27, len(d["ids"]))[i]
            (line,) = ax.plot(
                x + jitter, values, ls="", marker="o", ms=1.6, alpha=0.35, color=colors[series[tid]], zorder=2
            )
        q = d["q"]
        err = ax.errorbar(
            x,
            q[1],
            yerr=np.stack([q[1] - q[0], q[2] - q[1]]),
            fmt="_",
            markersize=4,
            color="#000000",
            ecolor="#000000",
            elinewidth=0.8,
            capsize=1,
            capthick=0.7,
            zorder=4,
        )
        lim = max(abs(v["y"]).max() for v in plotdata if v["metric"] == d["metric"])
        lim = math.ceil(lim)
        lim = max(8 if row == 1 else 1, lim)
        ticks = [1, 5, 9, 14, 18, 23, 27]
        ax.set(
            xlim=(0.25, 27.75),
            ylim=(-lim, lim),
            xticks=ticks,
            xticklabels=[f"P{i:02}" for i in ticks],
            xlabel="Parameter setting",
            ylabel="Change in whole-movement\nRMS disagreement (mm)"
            if row == 0
            else "Change in final S1\nvector disagreement (mm)",
        )
        ax.axhline(0, color=MUTED, ls="--", lw=0.65, zorder=1)
        ax.set_title(f"{d['direction'].title()} (n = {len(d['ids'])})", pad=8)
        for xpos, tau in [(5, 1.5), (14, 3), (23, 6)]:
            ax.text(
                xpos,
                0.97,
                f"τAcc {tau:g} s",
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
                color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.4),
            )
    style_analysis(fig)
    for ax in fig.axes:
        ax.set_title(ax.get_title(), fontsize=9, pad=4)
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
        ax.xaxis.labelpad = 2
        ax.yaxis.labelpad = 2
        ax.tick_params(labelsize=8, length=2.5, pad=2)
        ax.grid(False, axis="x")
    handles = [Line2D([], [], ls="", marker="o", ms=3, color=colors[k]) for k in colors]
    handles += [err, Patch(fc="#e6e9ed"), Patch(fc="#dceee9", ec=TEAL, lw=0.5)]
    legend_labels = [*colors, "Median and interquartile range", "λ = 0", "Nominal P14 configuration"]
    leg = fig.legend(
        handles=handles,
        labels=legend_labels,
        ncol=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.998),
        frameon=False,
        fontsize=8,
        columnspacing=1.15,
        handletextpad=0.5,
        handlelength=1.35,
    )
    for t in leg.get_texts():
        t.set_color(INK)
    tab = fig.add_axes([3.6 / W, 2.4 / H, 173 / W, 25.5 / H])
    tab.set(xlim=(-2.35, 9), ylim=(0, 5))
    tab.axis("off")
    tab.add_patch(Rectangle((0, 0), 3, 3, facecolor="#e6e9ed", alpha=0.55, lw=0))

    def table_label(x, y, value, *, stub=False, bold=False):
        return tab.text(
            x,
            y,
            value,
            ha="left" if stub else "center",
            va="center",
            fontsize=8,
            color=INK,
            weight="bold" if bold else "normal",
        )

    table_label(-2.25, 4.5, "Smoothing λ", stub=True, bold=True)
    table_label(-2.25, 3.5, "Huber threshold h (°)", stub=True)
    levels = [0.0, 0.2, 0.5]
    thresholds = [1.5, 3.0, 6.0]
    times = [1.5, 3.0, 6.0]
    for group, level in enumerate(levels):
        table_label(3 * group + 1.5, 4.5, f"{level:g}", bold=True)
        for column, threshold in enumerate(thresholds):
            table_label(3 * group + column + 0.5, 3.5, f"{threshold:g}")
    for index, tau in enumerate(times):
        table_label(-2.25, 2.5 - index, f"τAcc = {tau:g} s", stub=True)
    key_artists = {}
    for setting in settings:
        row = times.index(setting["tau_acc_s"])
        column = 3 * levels.index(setting["spatial_lambda"]) + thresholds.index(setting["huber_deg"])
        y = 2 - row
        if setting["nominal"]:
            nominal_corner = (column, y)
            tab.add_patch(Rectangle(nominal_corner, 1, 1, facecolor="#dceee9", edgecolor="none"))
        key_artists[setting["id"]] = table_label(
            column + 0.5, y + 0.5, setting["id"], bold=setting["nominal"]
        )
    for y in (1, 2, 3, 4):
        tab.hlines(y, -2.35, 9, color=BORDER if y == 3 else GRID, lw=0.65)
    for x0 in (0, 3, 6):
        tab.vlines(x0, 0, 5, color=BORDER, lw=0.65)
    table_frame = Rectangle(
        (-2.35, 0),
        11.35,
        5,
        fill=False,
        edgecolor=BORDER,
        lw=0.65,
        clip_on=False,
        zorder=4,
        gid="parameter-table-frame",
    )
    tab.add_patch(table_frame)
    nominal_frame = Rectangle(
        nominal_corner, 1, 1, fill=False, edgecolor=TEAL, lw=0.65, zorder=5, gid="nominal-P14-frame"
    )
    tab.add_patch(nominal_frame)
    return fig
