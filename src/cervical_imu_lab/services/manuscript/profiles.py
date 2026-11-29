"""Posture, displacement-phase and illustrative posture panels from shared app renderers."""

import matplotlib
import numpy as np

from ..analysis_comparison_rendering import draw_comparison
from ..analysis_geometry_rendering import draw_geometry
from ..figure_typography import apply_figure_typography
from .layout import canvas


def source_figure(fid, data, style):
    figure = canvas(dpi=300)
    figure._analysis_style = style
    figure._analysis_figure_id = fid
    figure._analysis_branch_count = 1
    draw = draw_geometry if fid == "geometry_retained_postures" else draw_comparison
    draw(figure, fid, data)
    apply_figure_typography(figure)
    figure.canvas.draw()
    return figure


def posture_figure(data, style):
    fig = source_figure("comparison_chain_postures", data, style)
    positions = [ax.get_position().frozen() for ax in fig.axes]
    width, old_height = fig.get_size_inches() * 72
    gap = 15.5 * 72 / 25.4
    left, right = 34.0, width - 8
    panel = (right - left - gap) / 2
    growth = panel - positions[0].width * width
    height = old_height + 2 * growth
    legend = fig.legends[0]
    anchor = fig.transFigure.inverted().transform(legend.get_bbox_to_anchor().get_points())[0]
    fig.set_size_inches(width / 72, height / 72)
    legend.set_bbox_to_anchor(
        (anchor[0], 1 - (1 - anchor[1]) * old_height / height), transform=fig.transFigure
    )
    for i, (ax, pos) in enumerate(zip(fig.axes, positions, strict=True)):
        top = (1 - pos.y1) * old_height + (i // 2) * growth
        ax.set_position(
            [
                (left + (i % 2) * (panel + gap)) / width,
                1 - (top + panel) / height,
                panel / width,
                panel / height,
            ]
        )
        ax.yaxis.set_label_position("left")
        ax.yaxis.labelpad = 3
    matplotlib.rcParams["pdf.fonttype"] = 42
    return fig


def phase_figures(matrices, data, style):
    width, height = round(180 * 72 / 25.4, 6), 185
    left, right, gap = 33.5, width - 9.5, 15.5 * 72 / 25.4
    panel = (right - left - gap) / 2
    matplotlib.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.labelcolor": "#173c50",
            "axes.titlecolor": "#173c50",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    lower = canvas((width / 72, height / 72), dpi=300)
    edges = np.r_[0, (np.arange(400) + 0.5) * 0.25, 100]
    maximum = max(35, 5 * np.ceil(np.max(matrices) / 5))
    for index, (direction, values) in enumerate(zip(("flexion", "extension"), matrices, strict=True)):
        ax = lower.add_axes(
            [
                (left + index * (panel + gap)) / width,
                (height - 19 - 99.235243) / height,
                panel / width,
                99.235243 / height,
            ]
        )
        mesh = ax.pcolormesh(
            edges, np.arange(9), values, cmap="viridis", vmin=0, vmax=maximum, shading="flat"
        )
        ax.set(
            xlim=(0, 100),
            ylim=(8, 0),
            xticks=np.arange(0, 101, 20),
            yticks=np.arange(8) + 0.5,
            yticklabels=[f"S{i}" for i in range(1, 9)],
            xlabel="Chronological movement phase (%)",
        )
        ax.set_title(direction.capitalize(), pad=5)
        ax.set_ylabel("Sensor node", labelpad=3)
        ax.tick_params(colors="#597083", width=0.6, length=2.5)
        for spine in ax.spines.values():
            spine.set(color="#d7e2ed", linewidth=0.5)
    cbax = lower.add_axes([0.235, (height - 160) / height, 0.59, 7 / height])
    cb = lower.colorbar(mesh, cax=cbax, orientation="horizontal", ticks=np.arange(0, maximum + 1, 5))
    cb.set_label("Displacement vector disagreement (mm)", labelpad=3)
    cb.outline.set_linewidth(0.5)
    cbax.tick_params(colors="#597083", width=0.6, length=2.5)
    upper = source_figure("comparison_displacement_phase", data, style)
    for i, ax in enumerate(upper.axes):
        pos = ax.get_position()
        ax.set_position([(left + i * (panel + gap)) / width, pos.y0, panel / width, pos.height])
        ax.yaxis.set_label_position("left")
        ax.yaxis.labelpad = 3
    return [upper, lower]
