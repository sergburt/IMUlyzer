"""Analysis-wide presentation contract; never edits numerical artists or limits."""

import numpy as np

VERSION = "analysis-style-v1"
INK, MUTED, GRID, BORDER = "#173c50", "#597083", "#e5ecf2", "#d7e2ed"
SERIES = {"E1": "#2864ff", "E2": "#e68000", "E3": "#823cff"}
TITLE, PANEL, LABEL, TICK, LEGEND = 15, 10, 9, 8, 8
GAP = 12 / 72  # inches between decorations, not between bare axes
MARGIN = 14 / 72

# Only equivalent wording is normalized. Chronological and reversed E→F phase,
# signed angles, magnitudes, vector errors and repeatability remain distinct.
AXIS_LABELS = {
    "Anterior X (mm)": "Anterior (+X) position (mm)",
    "Anterior +X (mm)": "Anterior (+X) position (mm)",
    "Posterior (−X) / anterior (+X) position (mm)": "Anterior (+X) position (mm)",
    "Cranial Y (mm)": "Cranial (+Y) position (mm)",
    "Cranial +Y (mm)": "Cranial (+Y) position (mm)",
    "E→F phase (%)": "Normalized extension-to-flexion phase (%)",
    "displacement (mm)": "Displacement magnitude (mm)",
    "external-angle change (deg; CCW +)": "External-angle change (deg; CCW +)",
}


def analysis_legend(container, *args, **kwargs):
    """Construct legends with shared spacing while retaining original handlers."""
    kwargs.update(fontsize=LEGEND, frameon=False, handlelength=2.5,
                  handletextpad=.7, columnspacing=1.6, labelspacing=.45, borderpad=0)
    legend = container.legend(*args, **kwargs)
    # Retain tuple handles (encircled Video glyphs) for profile legend filtering.
    handles = kwargs.get("handles", args[0] if args else None)
    if handles is not None:
        legend._analysis_source_handles = list(handles)
    return legend


def style_analysis(figure):
    title = getattr(figure, "_suptitle", None)
    if title is not None:
        title.set_text(title.get_text().replace(" | ", " · "))
        title.set(fontsize=TITLE, fontweight="bold", color=INK, ha="center")
    for ax in figure.axes:
        if not ax.get_visible():
            continue
        for label in (ax.xaxis.label, ax.yaxis.label):
            label.set_text("\n".join(AXIS_LABELS.get(s, s) for s in label.get_text().split("\n")))
            label.set(fontsize=LABEL, fontweight="normal", color=INK)
        ax.xaxis.labelpad = ax.yaxis.labelpad = 6
        ax.title.set(fontsize=PANEL, fontweight="normal", color=INK)
        ax.title.set_text(ax.title.get_text().replace("Flexion E→F", "Flexion · E→F")
                          .replace("Extension F→E", "Extension · F→E"))
        # Outside per-panel legends use deliberate larger title clearance.
        if ax.get_legend() is None:
            ax.set_title(ax.get_title(), pad=8)
        ax.tick_params(axis="both", labelsize=TICK, colors=MUTED, width=.6, length=3, pad=3)
        ax.set_axisbelow(True)
        if not getattr(ax, "_colorbar", None):
            for spine in ax.spines.values():
                spine.set(visible=True, color=BORDER, linewidth=.6)
            # Do not draw a Cartesian grid over heatmap cells.
            if ax.images:
                ax.grid(False)
            else:
                ax.grid(True, color=GRID, linewidth=.6, alpha=1)
        for line in (*ax.get_xgridlines(), *ax.get_ygridlines()):
            line.set(color=GRID, linewidth=.6, alpha=1)
    for legend in [*figure.legends, *(a.get_legend() for a in figure.axes)]:
        if legend is None:
            continue
        legend.set_frame_on(False)
        for text in legend.get_texts():
            text.set(fontsize=LEGEND, color=INK)
        legend.get_title().set(fontsize=LEGEND, color=INK)


def layout_analysis(figure):
    """Pack regular panels and measure outer margins/header in physical units.

    Keep heatmap/colorbar layouts owned by their renderer. Preserve physical
    axis sizes, aspect ratios, limits, data, styles and legend glyphs. No pyplot
    or global rcParams, no repeated full-canvas raster rendering.
    """
    if getattr(figure, "_analysis_layout_version", None) == VERSION:
        return
    from matplotlib.backends.backend_agg import RendererAgg
    import json

    profile = json.loads(getattr(figure, "_analysis_style", "") or "{}")
    gap = profile.get("layout", {}).get("gap_inches", GAP)
    margin = profile.get("layout", {}).get("margin_inches", MARGIN)

    figure._analysis_layout_version = VERSION
    axes = [a for a in figure.axes if a.get_visible()]
    if not axes:
        return
    width, height = figure.get_size_inches()
    renderer = RendererAgg(width * figure.dpi, height * figure.dpi, figure.dpi)
    scale = figure.dpi

    def box(artist):
        return np.array(artist.get_window_extent(renderer).bounds) / scale

    def tight(ax):
        return np.array(ax.get_tightbbox(renderer).bounds) / scale

    bounds = {a: np.array(a.get_position().bounds) * [width, height, width, height] for a in axes}
    old_top = max(b[1] + b[3] for b in bounds.values())
    header = [t for t in figure.texts if t.get_visible() and t.get_transform() is figure.transFigure
              and t.get_position()[1] * height > old_top]
    title = getattr(figure, "_suptitle", None)
    if title is not None and title.get_visible() and title not in header:
        header.append(title)
    header += [leg for leg in figure.legends if leg.get_visible()]
    header.sort(key=lambda t: box(t)[1], reverse=True)
    if profile:
        # Profile legends can be rebuilt at a default top anchor; title stays first.
        header.sort(key=lambda artist: artist is not title)

    # Regular rectangular grids only. Colorbars and raster estimator panels
    # retain their exact existing relationship to their host axes.
    sizes = np.array([b[2:] for b in bounds.values()])
    regular = (len(axes) > 1 and not any(a.images or getattr(a, "_colorbar", None) for a in axes)
               and np.allclose(sizes, sizes[0], rtol=.02, atol=.01))
    if regular:
        xs = sorted({round(b[0] + b[2] / 2, 4) for b in bounds.values()})
        ys = sorted({round(b[1] + b[3] / 2, 4) for b in bounds.values()})
        if len(xs) * len(ys) <= len(axes) + len(xs):
            dims = {a: tight(a) for a in axes}
            left = max(b[0] - dims[a][0] for a, b in bounds.items())
            right = max(dims[a][0] + dims[a][2] - b[0] - b[2] for a, b in bounds.items())
            below = max(b[1] - dims[a][1] for a, b in bounds.items())
            above = max(dims[a][1] + dims[a][3] - b[1] - b[3] for a, b in bounds.items())
            cellw, cellh = sizes[0]
            for a, b in bounds.items():
                col, row = xs.index(round(b[0] + b[2] / 2, 4)), ys.index(round(b[1] + b[3] / 2, 4))
                b[:2] = [left + col * (cellw + left + right + gap),
                          below + row * (cellh + above + below + gap)]
                a.set_position(b / [width, height, width, height])
    # Measure *all* plot decorations, including group counts below box plots.
    decorations = [tight(a) for a in axes]
    other_text = [t for t in figure.texts if t.get_visible() and t not in header]
    decorations += [box(t) for t in other_text]
    lo = np.min([b[:2] for b in decorations], axis=0)
    hi = np.max([b[:2] + b[2:] for b in decorations], axis=0)
    header_sizes = [box(t)[2:] for t in header]
    new_width = max(hi[0] - lo[0], *(s[0] for s in header_sizes), 1) + 2 * margin
    head_height = sum(s[1] + gap for s in header_sizes)
    new_height = hi[1] - lo[1] + 2 * margin + head_height
    dx = (new_width - (hi[0] - lo[0])) / 2 - lo[0]
    dy = margin - lo[1]
    other_positions = [(t, t.get_position()) for t in other_text if t.get_transform() is figure.transFigure]
    figure.set_size_inches(new_width, new_height, forward=False)
    for a, b in bounds.items():
        a.set_position((b + [dx, dy, 0, 0]) / [new_width, new_height, new_width, new_height])
    for t, (x, y) in other_positions:
        t.set_position(((x * width + dx) / new_width, (y * height + dy) / new_height))
    top = new_height - margin
    for artist, (w, h) in zip(header, header_sizes, strict=True):
        if artist in figure.legends:
            artist.set_loc("upper center")
            artist.borderaxespad = 0
            artist.set_bbox_to_anchor((.5, top / new_height), transform=figure.transFigure)
        else:
            artist.set(ha="center", va="top", position=(.5, top / new_height))
        top -= h + gap
