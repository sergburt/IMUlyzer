"""Measure actual ink for the 2.5 mm manuscript column and outer margins."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg, RendererAgg
from matplotlib.figure import Figure
from PIL import Image

DPI = 300
PX = DPI / 25.4
MARGIN = GAP = 2.5


def canvas(figsize=None, dpi=None):
    figure = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(figure)
    return figure


def output_pixels(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())


def join(parts):
    page = Image.new("RGB", (parts[0].width, sum(p.height for p in parts)), "white")
    y = 0
    for p in parts:
        assert p.width == page.width
        page.paste(p, (0, y))
        y += p.height
    return page


def content_box(ax):
    """Actual ink of one panel, including its y-title and any overhanging x-ticks."""
    f = ax.figure
    ren = RendererAgg(int(f.bbox.width), int(f.bbox.height), f.dpi)
    ren.clear()
    ax.draw(ren)
    data = np.asarray(ren.buffer_rgba())
    # 250/255 white cutoff after compositing the Agg buffer on white.
    mask = (255 - data[:, :, :3].min(axis=2).astype("int32")) * data[:, :, 3] > 5 * 255
    ys, xs = np.nonzero(mask)
    return np.array([xs.min(), data.shape[0] - 1 - ys.max(), xs.max() + 1, data.shape[0] - ys.min()]) / PX


def geometry(ax):
    return ax.get_window_extent().extents / PX


def rows_of(n, figs):
    if n == 7:
        a = figs[0].axes
        return [[a[8 + i], *a[4 * i : 4 * i + 4]] for i in range(2)]
    if n == 4:
        return [list(f.axes[:2]) for f in figs]
    a = figs[0].axes
    if n == 10:
        a = a[:4]
    return [a[i : i + 2] for i in range(0, len(a), 2)]


def draw_all(figs):
    for f in figs:
        f.canvas.draw()


def equalize(n, figs, rows, boxes):
    axes = [a for row in rows for a in row]
    W = int(figs[0].bbox.width) / PX
    orig = {a: geometry(a) for a in axes}
    # Distances are from ink rather than a font's invisible bounding rectangle.
    # Bring the same column's y-labels into alignment even when tick strings
    # differ by row, e.g. 'S1' above '-40' in Figure 6.
    for col in zip(*rows, strict=False):
        extents = [geometry(a)[0] - boxes[a][0] for a in col]
        for a, extent in zip(col, extents, strict=False):
            if a.get_ylabel():
                a.yaxis.labelpad += (max(extents) - extent) * 72 / 25.4
    # Give the Figure 10 key the same page insets as the plotted rows.
    if n == 10:
        f = figs[0]
        table = f.axes[-1]
        pos = table.get_position()
        table.set_position([MARGIN / 180, pos.y0, (180 - 2 * MARGIN) / 180, pos.height])
        for _ in range(2):
            f.canvas.draw()
            box = content_box(table)
            left_delta = MARGIN - box[0]
            right_delta = W - MARGIN - box[2]
            pos = table.get_position()
            table.set_position(
                [pos.x0 + left_delta / 180, pos.y0, pos.width + (right_delta - left_delta) / 180, pos.height]
            )
    if n == 7:
        for t in figs[0].texts:
            if t.get_text() in ("Flexion", "Extension"):
                t.set_x(MARGIN / 180)
    for _ in range(4):
        draw_all(figs)
        boxes = {a: content_box(a) for a in axes}
        leftpads = [max(geometry(a)[0] - boxes[a][0] for a in col) for col in zip(*rows, strict=False)]
        rightpad = max(boxes[row[-1]][2] - geometry(row[-1])[2] for row in rows)
        # Preserve the original width ratio for the photographs vs plots.
        w0 = np.array([orig[a][2] - orig[a][0] for a in rows[0]])
        available = W - 2 * MARGIN - sum(leftpads) - rightpad - (len(w0) - 1) * GAP
        widths = available * w0 / sum(w0)
        for row in rows:
            x = MARGIN
            for c, a in enumerate(row):
                x += leftpads[c]
                old = orig[a]
                h = old[3] - old[1]
                if n in [3, 7]:
                    h *= widths[c] / (old[2] - old[0])
                y = (old[1] + old[3] - h) / 2
                fw, fh = a.figure.get_size_inches() * 25.4
                a.set_position([x / fw, y / fh, widths[c] / fw, h / fh])
                x += widths[c] + GAP
    draw_all(figs)
    if n == 7:
        f = figs[0]
        for row, t in zip(
            rows, [t for t in f.texts if t.get_text() in ("Flexion", "Extension")], strict=False
        ):
            bounds = (
                row[1].title.get_window_extent(f.canvas.get_renderer()).transformed(f.transFigure.inverted())
            )
            t.set_y((bounds.y0 + bounds.y1) / 2)
    # Legends stay at their approved heights. Constrain any outer overhang.
    for f in figs:
        fw = f.bbox.width
        for legend in f.legends:
            bounds = legend.get_window_extent(f.canvas.get_renderer())
            # Padding inside the legend box is blank; leaving it in this calculation
            # is conservative. If it is wider than the target area, centre it.
            dx = max(0, MARGIN * PX - bounds.x0) + min(0, fw - MARGIN * PX - bounds.x1)
            if bounds.width > fw - 2 * MARGIN * PX:
                dx = fw / 2 - (bounds.x0 + bounds.x1) / 2
            if abs(dx) > 0.05:
                anchor = legend.get_bbox_to_anchor().transformed(f.transFigure.inverted())
                legend.set_bbox_to_anchor(
                    (anchor.x0 + dx / fw, anchor.y0, anchor.width, anchor.height), transform=f.transFigure
                )
    draw_all(figs)


def series_colors(series):
    from matplotlib import colormaps

    from ..analysis_artwork_style import SERIES

    names = sorted(set(series))
    return {name: SERIES.get(name, colormaps["tab10"](i % 10)) for i, name in enumerate(names)}
