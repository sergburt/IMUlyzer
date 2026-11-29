"""Fixed insertion-width layout for opt-in article profiles, never data changes."""

import json
import re
import textwrap
from math import ceil

from .analysis_catalogue import FULL_RANGE_GEOMETRY

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.ticker import Formatter


def _compact_text(text, *, numeric_nodes=False, movements=False):
    text = re.sub(r"\b(?:degrees?|deg)\b", "°", text)
    if numeric_nodes:
        for word, number in (("Eight", "8"), ("Four", "4"), ("Three", "3"), ("Two", "2")):
            text = re.sub(rf"\b{word}\b", number, text)
    if movements:
        text = re.sub(r"\bmovement\s+(\d+)", r"M\1", text)
    return text


def _axis_text(text, wrap, *, compact=True):
    """Never orphan a unit; keep short physical-axis labels on one line."""
    text = _compact_text(text).replace("\n", " ")
    if compact and len(text) <= (18 if wrap == 18 else 42):
        return text
    # Keep the final word and its unit together if a long label needs wrapping.
    text = re.sub(r" (\([^()]+\))$", lambda m: "\u00a0" + m[1], text)
    return textwrap.fill(text, wrap).replace("\u00a0", " ")


class CompactFormatter(Formatter):
    def __init__(self, original, options):
        self.original, self.options = original, options

    def __call__(self, value, pos=None):
        return _compact_text(self.original(value, pos), **self.options)

    def set_locs(self, locs):
        super().set_locs(locs)
        self.original.set_locs(locs)

    def set_axis(self, axis):
        super().set_axis(axis)
        self.original.set_axis(axis)

    def get_offset(self):
        return self.original.get_offset()


def _compact_ticks(axis, **options):
    axis.set_major_formatter(CompactFormatter(axis.get_major_formatter(), options))


def _legend_style(legend, fig, profile):
    for text in [legend.get_title(), *legend.get_texts()]:
        text.set_fontfamily(fig._figure_font_family)
        text.set_color(profile["colors"]["ink"])


def _match_iqr_legend_swatches(fig):
    """Copy the actual plotted fill, including opacity, after legend reflow."""
    plotted = {artist.get_gid(): artist for ax in fig.axes
               for artist in (*ax.collections, *ax.patches)
               if artist.get_gid() in {"iqr-band", "iqr-video-band", "iqr-box", "iqr-video-box"}}
    for legend in [*fig.legends, *(ax.get_legend() for ax in fig.axes)]:
        if legend is None:
            continue
        for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=True):
            label = text.get_text().lower()
            kind = ("iqr-video-box" if label == "video box" else
                    "iqr-box" if label == "imu box" else
                    "iqr-video-band" if "video" in label else "iqr-band")
            if not ("interquartile" in label or "iqr" in label or label in {"imu box", "video box"}):
                continue
            source = plotted.get(kind)
            if source is None:
                continue
            handle.set_alpha(source.get_alpha())
            for name in ("facecolor", "edgecolor"):
                color = np.asarray(getattr(source, "get_" + name)())
                getattr(handle, "set_" + name)(color[0] if color.ndim == 2 and len(color)
                                              else color if color.size else "none")
            handle.set_hatch(source.get_hatch())


def layout_article(fig):
    profile = json.loads(getattr(fig, "_analysis_style", "") or "{}")
    config = profile.get("figures", {}).get(getattr(fig, "_analysis_figure_id", ""), {})
    if "article_width_mm" not in config:
        return False
    if getattr(fig, "_article_layout_done", False):
        return True
    full_range = fig._analysis_figure_id in FULL_RANGE_GEOMETRY
    fid = FULL_RANGE_GEOMETRY.get(fig._analysis_figure_id, fig._analysis_figure_id)
    width = config["article_width_mm"] / 25.4
    oldw, oldh = fig.get_size_inches()
    scale = width / (config["reference_width_mm"] / 25.4)
    axes = [a for a in fig.axes if a.get_visible() and not getattr(a, "_colorbar", None)]
    if not axes:
        return False
    bounds = {a: np.array(a.get_position().bounds) * [oldw, oldh, oldw, oldh] for a in axes}
    xs = sorted({round(b[0], 3) for b in bounds.values()})
    ys = sorted({round(b[1], 3) for b in bounds.values()}, reverse=True)
    cols = {a: xs.index(round(b[0], 3)) for a, b in bounds.items()}
    rows = {a: ys.index(round(b[1], 3)) for a, b in bounds.items()}
    margin, gap = 8 / 72, 12 / 72
    bars = [a for a in fig.axes if getattr(a, "_colorbar", None)]
    # The source plot heights shrink with the intended printed scale, not fonts.
    heights = {r: max(bounds[a][3] * scale for a in axes if rows[a] == r) for r in range(len(ys))}
    for ax in axes:
        if fid in {"repeatability_signed_gap", "repeatability_magnitude_gap", "repeatability_vector_gap"}:
            # Each direction has its own recording legend above the panel. Reflow
            # the screen's four columns to fit a single 180 mm publication column.
            legend = ax.get_legend()
            if legend is not None:
                handles = legend.legend_handles
                labels = [_compact_text(t.get_text(), movements=True) for t in legend.get_texts()]
                new = ax.legend(handles, labels, ncol=2, loc="lower left",
                                bbox_to_anchor=(0, 1.005), frameon=False, borderaxespad=0,
                                fontsize=legend.get_texts()[0].get_fontsize(),
                                columnspacing=.65, handlelength=1, handletextpad=.35)
                _legend_style(new, fig, profile)
        if fid == "geometry_retained_postures":
            ax.title.set_text(_compact_text(ax.get_title(), numeric_nodes=True))
        if fid in {"comparison_angle_grid", "comparison_chain_grid"}:
            # Keep every recording and its order, but wrap its heading instead
            # of allowing it to consume the adjacent panel at 180 mm.
            ax.title.set_text(textwrap.fill(ax.get_title().replace("\n", " "), 20))
        for label in (ax.xaxis.label, ax.yaxis.label):
            wrap = 18 if fid in {"comparison_angle_grid", "comparison_chain_grid"} else 28
            label.set_text(_axis_text(label.get_text(), wrap))
        if fid == "S1":
            ax.title.set_text(ax.get_title().replace(
                "Accelerometer time constant ", "τAcc = "
            ))
            ax.set_xlabel("λ")
            ax.set_ylabel("Huber (°)")
        if fid == "S2":
            ax.set_ylabel("External angle change (°)")
            _compact_ticks(ax.xaxis, movements=True)
            for label in ax.get_xticklabels():
                label.set_rotation(90)
                label.set_ha("center")
        if fid in {"S4", "sensor_phase_heatmap"}:
            ax.tick_params(axis="y", labelleft=True)
        if fid in {"comparison_endpoint_disagreement", "S3"}:
            from matplotlib.collections import PathCollection

            from .article_figure_fonts import STROKE_SCALES

            for points in ax.collections:
                if not isinstance(points, PathCollection):
                    continue
                if fid == "comparison_endpoint_disagreement":
                    # Match the physical IMU point size in Figure 10_A (A11).
                    points.set_sizes(points.get_sizes() * (STROKE_SCALES["A11"] / STROKE_SCALES["A12"]) ** 2)
                elif re.fullmatch(r"E\d+_\d+", points.get_label()):
                    # Retain trial hues and circle/diamond semantics.
                    points.set_alpha(.9)
                    points.set_sizes(points.get_sizes() * 1.25)
        if fid == "geometry_phase_summary" and ax.images:
            _compact_ticks(ax.yaxis, numeric_nodes=True)
            heights[rows[ax]] = max(heights[rows[ax]], 2.65 if full_range else 1.55)
            for label in ax.texts:
                if label.get_text() == "Retained":
                    label.set_rotation(90)
        if fid == "geometry_location_scores":
            for label in ax.texts:
                if label.get_text() == "Retained":
                    label.set(rotation=90, ha="center", va="bottom")
        if fid == "S3" and ax.images:
            ax.set_yticks(range(3), ["τAcc (s)", "λ", "Huber (°)"])
            ax.yaxis.tick_left()
            ax.yaxis.set_label_position("left")
            ax.set_xlabel("Parameter configuration")
            heights[rows[ax]] = max(heights[rows[ax]], 1.15)
            for label in ax.texts:
                label.set_rotation(90)
        if fid == "S3" and ax.get_legend():
            ax.set_ylabel("External angle change (°)")
            old = ax.get_legend()
            texts = old.get_texts()
            handles = old.legend_handles
            for handle, text in zip(handles, texts, strict=True):
                if isinstance(handle, PathCollection) and re.search(r"\bmovement\s+\d+", text.get_text()):
                    handle.set_alpha(.9)
                    handle.set_sizes(handle.get_sizes() * 1.25)
            labels = [_compact_text(t.get_text(), movements=True) for t in texts]
            opts = dict(frameon=False, borderaxespad=0, fontsize=texts[0].get_fontsize(),
                        handlelength=1, handletextpad=.35, columnspacing=.6, labelspacing=.3)
            renderer = RendererAgg(oldw * fig.dpi, oldh * fig.dpi, fig.dpi)
            # Maximise entries per row without shrinking fonts; balance the
            # resulting rows, then distribute their columns across the graph.
            for ncol in range(len(labels), 0, -1):
                legend = ax.legend(handles, labels, ncol=ncol, **opts)
                _legend_style(legend, fig, profile)
                if legend.get_window_extent(renderer).width / fig.dpi <= width - .9:
                    break
            ncol = ceil(len(labels) / ceil(len(labels) / ncol))
            legend = ax.legend(handles, labels, ncol=ncol, loc="upper left", mode="expand",
                               bbox_to_anchor=(0, -.14, 1, 0), **opts)
            _legend_style(legend, fig, profile)
    for bar in bars:
        bar.yaxis.label.set_text(_axis_text(bar.get_ylabel(), 30, compact=fid != "sensor_phase_heatmap"))
        bar.set_axes_locator(None)
    # Reflow figure legends into enough rows to fit without growing the canvas.
    renderer = RendererAgg(oldw * fig.dpi, oldh * fig.dpi, fig.dpi)
    for legend in list(fig.legends):
        for text in legend.get_texts():
            text.set_text(_compact_text(text.get_text(), numeric_nodes=fid in {
                "geometry_phase_summary", "geometry_trial_scores", "geometry_location_scores",
            }))
        requested_columns = {"comparison_displacement_phase_disagreement": 4,
                             "comparison_angle_disagreement": 5, "S4": 6}.get(fid)
        if (requested_columns is None
                and legend.get_window_extent(renderer).width / fig.dpi <= width - 2 * margin):
            continue
        texts = legend.get_texts()
        handles = getattr(legend, "_analysis_source_handles", legend.legend_handles)
        labels = [t.get_text() for t in texts]
        fontsize = texts[0].get_fontsize()
        legend.remove()
        candidates = ([6, 3, 2, 1] if fid == "S4" else
                      [requested_columns] if requested_columns else range(min(4, len(labels)), 0, -1))
        for ncol in candidates:
            replacement = fig.legend(handles, labels, ncol=ncol, loc="upper center", frameon=False,
                                     fontsize=fontsize, columnspacing=.6 if fid == "S4" else 1,
                                     handlelength=1.4 if fid == "S4" else 2,
                                     handletextpad=.4 if fid == "S4" else .5)
            _legend_style(replacement, fig, profile)
            if replacement.get_window_extent(renderer).width / fig.dpi <= width - 2 * margin or ncol == 1:
                break
            replacement.remove()
    # Solve decoration margins at final physical size. Repeated measurements
    # accommodate tick locators, wrapped labels and below-panel legends.
    fig.set_size_inches(width, max(sum(heights.values()) + 2, oldh * scale), forward=False)
    left = np.full(len(xs), .45)
    right = np.full(len(xs), .08)
    above = np.full(len(ys), .25)
    below = np.full(len(ys), .45)
    barspace = .65 if bars else 0
    for _ in range(5):
        cellw = (width - 2 * margin - sum(left + right) - gap * (len(xs) - 1) - barspace) / len(xs)
        if cellw <= .35:
            raise ValueError("Article width is too narrow for these labels; widen it or reflow panels")
        for r in range(len(ys)):
            if all(a.get_aspect() != "auto" and not a.images for a in axes if rows[a] == r):
                heights[r] = cellw
        header = [t for t in fig.texts if t.get_visible()] + list(fig.legends)
        renderer = RendererAgg(width * fig.dpi, fig.get_figheight() * fig.dpi, fig.dpi)
        headh = sum(t.get_window_extent(renderer).height / fig.dpi + gap for t in header)
        totalh = sum(heights.values()) + sum(above + below) + gap * (len(ys) - 1) + 2 * margin + headh
        fig.set_size_inches(width, totalh, forward=False)
        for ax in axes:
            c, r = cols[ax], rows[ax]
            x = margin + sum(left[:c] + right[:c]) + c * (cellw + gap) + left[c]
            top = totalh - margin - headh - sum(heights[k] + above[k] + below[k] + gap for k in range(r))
            ax.set_position([x / width, (top - above[r] - heights[r]) / totalh,
                             cellw / width, heights[r] / totalh])
        for bar in bars:
            host = bar._colorbar.mappable.axes
            b = host.get_position()
            # S1 has one shared colourbar; all other bars span their own row.
            y0 = min(a.get_position().y0 for a in axes) if fid == "S1" else b.y0
            y1 = max(a.get_position().y1 for a in axes) if fid == "S1" else b.y1
            bar.set_position([(width - margin - barspace + .08) / width, y0, .09 / width, y1 - y0])
        from .analysis_styles import position_group_labels
        position_group_labels(fig)
        renderer = RendererAgg(width * fig.dpi, totalh * fig.dpi, fig.dpi)
        for c in range(len(xs)):
            group = [a for a in axes if cols[a] == c]
            boxes = [(a.bbox, a.get_tightbbox(renderer)) for a in group]
            left[c] = max((b.x0 - t.x0) / fig.dpi for b, t in boxes)
            right[c] = max((t.x1 - b.x1) / fig.dpi for b, t in boxes)
        for r in range(len(ys)):
            group = [a for a in axes if rows[a] == r]
            boxes = [(a.bbox, a.get_tightbbox(renderer)) for a in group]
            above[r] = max((t.y1 - b.y1) / fig.dpi for b, t in boxes)
            below[r] = max((b.y0 - t.y0) / fig.dpi for b, t in boxes)
    top = totalh - margin
    for artist in header:
        if artist in fig.legends:
            artist.set_loc("upper center")
            artist.borderaxespad = 0
            artist.set_bbox_to_anchor((.5, top / totalh), transform=fig.transFigure)
        else:
            artist.set(position=(.5, top / totalh), ha="center", va="top")
        top -= artist.get_window_extent(renderer).height / fig.dpi + gap
    _scale_strokes(fig, config.get("stroke_scale", scale))
    _match_iqr_legend_swatches(fig)
    fig._article_layout_done = True
    return True


def _scale_strokes(fig, scale):
    """Keep the old printed stroke/marker sizes when the canvas is made smaller.

    Text alone is enlarged. Cache adjusted line bases so a second typography
    pass at export does not restore their original, oversized dimensions.
    """
    from matplotlib.collections import Collection, PathCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    for artist in fig.findobj():
        if isinstance(artist, Line2D):
            artist.set_linewidth(artist.get_linewidth() * scale)
            artist.set_markersize(artist.get_markersize() * scale)
            artist.set_markeredgewidth(artist.get_markeredgewidth() * scale)
            if hasattr(artist, "_profile_line_sizes"):
                artist._profile_line_sizes = tuple(v * scale for v in artist._profile_line_sizes)
        elif isinstance(artist, Collection):
            artist.set_linewidth(np.asarray(artist.get_linewidth()) * scale)
            if isinstance(artist, PathCollection):
                artist.set_sizes(artist.get_sizes() * scale ** 2)
        elif isinstance(artist, Patch):
            artist.set_linewidth(artist.get_linewidth() * scale)
