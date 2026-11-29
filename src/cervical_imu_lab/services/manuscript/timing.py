"""Timing for the manuscript article export."""

import math

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..analysis_artwork_style import INK, MUTED, style_analysis
from .layout import series_colors


def timing_figure(panels):
    colors = series_colors(s for p in panels for s in p["series"])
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
    W, H = (180.0, 69.0)
    fig = Figure(figsize=(W / 25.4, H / 25.4))
    FigureCanvasAgg(fig)
    P14_FILL = "#dceee9"
    TEAL = "#0c8281"
    ymax = math.ceil(max(p["y"].max() for p in panels) / 10) * 10 or 10
    wide_panels = panels
    for k, panel in enumerate(wide_panels):
        ax = fig.add_axes([(16 + 86.5 * k) / W, 12 / H, 71.5 / W, 43 / H])
        x, y, q = (panel["x"], panel["y"], panel["q"])
        for id, series, values in zip(panel["ids"], panel["series"], y, strict=False):
            (line,) = ax.plot(x, values, color=colors[series], lw=0.55, alpha=0.4, gid="movement-" + id)
        ax.fill_between(
            x, q[0], q[2], facecolor=P14_FILL, edgecolor="none", lw=0, zorder=0.3, gid="movement-IQR"
        )
        (line,) = ax.plot(x, q[1], color=TEAL, lw=1.25, zorder=3, gid="movement-median")
        ax.axvline(0, color=MUTED, ls="--", lw=0.65, zorder=1, gid="saved-timing")
        ax.set(
            xlim=(-panel["radius"], panel["radius"]),
            ylim=(0, ymax),
            xticks=np.linspace(-panel["radius"], panel["radius"], 5),
            yticks=np.arange(0, ymax + 1, 10),
        )
        ax.set_title(f"{panel['direction'].title()} · ±{panel['radius']} ms (n = {len(panel['ids'])})", pad=8)
        ax.set_xlabel("Video timing offset (ms)")
        ax.set_ylabel("RMS displacement-vector\ndisagreement (mm)")
    style_analysis(fig)
    for ax in fig.axes:
        ax.set_title(ax.get_title(), fontsize=9, pad=8)
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
        ax.xaxis.labelpad = 4
        ax.yaxis.labelpad = 4
        ax.tick_params(labelsize=8, length=2.5, pad=2)
    handles = [Line2D([], [], color=colors[k], lw=0.7, label=k) for k in colors] + [
        Line2D([], [], color=TEAL, lw=1.25, label="Median across recordings"),
        Patch(facecolor=P14_FILL, edgecolor="none", linewidth=0, label="Interquartile range"),
        Line2D([], [], color=MUTED, ls="--", lw=0.65, label="Registered timing"),
    ]
    leg = fig.legend(
        handles=handles,
        ncol=len(handles),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        frameon=False,
        fontsize=8,
        columnspacing=1.6,
        handlelength=2.1,
    )
    for t in leg.get_texts():
        t.set_color(INK)
    return fig
