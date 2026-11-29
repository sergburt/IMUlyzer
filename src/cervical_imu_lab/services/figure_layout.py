"""Remove unused header bands without stretching plots or changing data."""

import math

HEADER_GAP_PT = 10.0
LAYOUT_VERSION = "compact-header-v1"


def compact_figure_header(figure):
    """Close only empty horizontal bands above all plot decorations.

    Measure actual text/legend extents after font selection. Preserve the plot
    area's physical dimensions, aspect ratios and all lower content by removing
    the empty bands from the canvas height. Native automatic layouts retain
    ownership of their geometry. This is generation-only and idempotent.
    """
    title = getattr(figure, "_suptitle", None)
    if (getattr(figure, "_compact_header_version", None) == LAYOUT_VERSION
            or title is None or not title.get_visible() or not figure.axes
            or figure.get_layout_engine() is not None):
        return
    from matplotlib.backends.backend_agg import RendererAgg

    width, height = figure.get_size_inches() * figure.dpi
    renderer = RendererAgg(width, height, figure.dpi)
    axes = [(ax, ax.get_position(original=True).frozen(), ax.get_in_layout()) for ax in figure.axes]
    if not any(ax.get_visible() for ax, _, _ in axes):
        return
    plot_top = max(box.y1 * height for ax, box, _ in axes if ax.get_visible())
    for ax, _, _ in axes:
        if ax.get_visible():
            box = ax.get_tightbbox(renderer)
            if box is not None and math.isfinite(box.y1):
                plot_top = max(plot_top, box.y1)
    texts = [(text, text.get_position()) for text in figure.texts
             if text.get_transform() is figure.transFigure]
    legends = [(legend, legend.get_window_extent(renderer).frozen())
               for legend in figure.legends if legend.get_visible()]
    intervals = [(plot_top, plot_top)]
    for artist in [text for text, _ in texts if text.get_visible()] + [leg for leg, _ in legends]:
        box = artist.get_window_extent(renderer)
        if math.isfinite(box.y0) and math.isfinite(box.y1) and box.y1 > plot_top:
            intervals.append((max(plot_top, box.y0), box.y1))
    intervals.sort()
    gap = HEADER_GAP_PT * figure.dpi / 72
    cuts = []
    top = plot_top
    for bottom, upper in intervals:
        if bottom - top > gap:
            cuts.append((top + gap, bottom))
        top = max(top, upper)
    removed = sum(upper - lower for lower, upper in cuts)
    figure._compact_header_version = LAYOUT_VERSION
    figure._header_removed_inches = removed / figure.dpi
    if removed < 1:
        return

    def compressed(y):
        return y - sum(max(0, min(y, upper) - lower) for lower, upper in cuts)

    new_height = height - removed
    figure.set_size_inches(width / figure.dpi, new_height / figure.dpi, forward=False)
    for ax, box, in_layout in axes:
        ax.set_position((box.x0, box.y0 * height / new_height,
                         box.width, box.height * height / new_height))
        ax.set_in_layout(in_layout)
    for text, (x, y) in texts:
        text.set_position((x, compressed(y * height) / new_height))
    for legend, box in legends:
        # Explicit lower-left anchoring preserves the measured legend size and
        # avoids reintroducing a gap through an old figure-relative anchor.
        legend.set_loc("lower left")
        legend.borderaxespad = 0
        legend.set_bbox_to_anchor((box.x0 / width, compressed(box.y0) / new_height),
                                  transform=figure.transFigure)
