"""Apply the signed print palette to manuscript artists and their legend handles."""

from matplotlib import patheffects
from matplotlib.collections import Collection, QuadMesh
from matplotlib.colors import to_hex, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

from .colours import PALETTES


class WhiteMarkerBacking(patheffects.AbstractPathEffect):
    """Knock out underlying whiskers so the translucent marker has a uniform interior."""

    def draw_path(self, renderer, gc, path, transform, rgbFace=None):
        if rgbFace is None:
            return
        backing = renderer.new_gc()
        try:
            backing.copy_properties(gc)
            backing.set_alpha(1)
            backing.set_linewidth(0)
            renderer.draw_path(backing, path, transform, (1, 1, 1, 1))
        finally:
            backing.restore()


def apply_print_style(number, fig):
    palette = PALETTES[number]

    def colour(value, opacity=1):
        rgba = to_rgba(value)
        options = palette.get(to_hex(rgba)) if rgba[3] else None
        if not options:
            return value, None
        return min(options, key=lambda pair: abs(pair[1] - opacity))

    def style_line(line):
        source = to_hex(line.get_color())
        opacity = 0.8
        if source == "#597083":
            opacity = 0.4 if number == 10 and line.get_alpha() == 0.6 else 1
        ink, alpha = colour(line.get_color(), opacity)
        if number == 6 and line.get_marker() == "D":
            ink, alpha = "#597083", 0.8
        elif number == 3 and source in ("#0072b2", "#d55e00"):
            alpha = 0.8 if line.get_alpha() == 1 else 0.4
        if alpha is None:
            return
        edge, _ = colour(line.get_markeredgecolor(), opacity)
        face, _ = colour(line.get_markerfacecolor(), opacity)
        line.set(color=ink, alpha=alpha, markeredgecolor=edge, markerfacecolor=face)
        if number in (8, 10) and line.get_marker() == "o" and line.get_visible():
            line.set_markersize(line.get_markersize() + line.get_markeredgewidth())
            line.set(markeredgewidth=0, markeredgecolor="none", markerfacecolor=ink)
        if number == 6 and source == "#000000" and line.get_marker() == "o":
            line.set_markersize(line.get_markersize() + line.get_markeredgewidth())
            line.set(markeredgewidth=0, markeredgecolor="none", markerfacecolor="black")
            line.set_path_effects([WhiteMarkerBacking(), patheffects.Normal()])
        if number == 7 and source == "#753f09":
            line.set_linestyle(":")
        if number == 8 and line.get_marker() == "D":
            line.set_path_effects([WhiteMarkerBacking(), patheffects.Normal()])

    def style_collection(artist, table=False):
        if number == 4 or isinstance(artist, QuadMesh):
            return
        preferred = 1 if table or number == 9 else 0.8
        face = [to_rgba(*colour(c, preferred)) for c in artist.get_facecolors()]
        edge = [to_rgba(*colour(c, preferred)) for c in artist.get_edgecolors()]
        artist.set_alpha(None)
        artist.set_facecolors(face)
        artist.set_edgecolors(edge)

    def style_patch(patch):
        face, edge = colour(patch.get_facecolor()), colour(patch.get_edgecolor())
        patch.set_alpha(None)
        patch.set_facecolor(to_rgba(*face))
        patch.set_edgecolor(to_rgba(*edge))

    for text in fig.findobj(Text):
        if text.get_text():
            text.set_color(colour(text.get_color())[0])
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in (*axis.get_major_ticks(), *axis.get_minor_ticks()):
                for mark in (tick.tick1line, tick.tick2line):
                    ink = colour(mark.get_color())[0]
                    mark.set(color=ink, markeredgecolor=ink)
                for label in (tick.label1, tick.label2):
                    label.set_color(colour(label.get_color())[0])
                tick.gridline.set_color(colour(tick.gridline.get_color())[0])
        for spine in ax.spines.values():
            spine.set_edgecolor(colour(spine.get_edgecolor())[0])
        for line in ax.lines:
            style_line(line)
        for collection in ax.collections:
            style_collection(collection, table=number == 10 and ax is fig.axes[-1])
        for patch in ax.patches:
            style_patch(patch)
        for annotation in ax.texts:
            if getattr(annotation, "arrow_patch", None):
                style_patch(annotation.arrow_patch)
    for legend in fig.legends:
        for line in legend.findobj(Line2D):
            style_line(line)
        for collection in legend.findobj(Collection):
            style_collection(collection)
        for patch in legend.findobj(Patch):
            if patch is not legend.get_frame():
                style_patch(patch)
