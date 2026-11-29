"""Pixel-centred range symbols for the manuscript raster export.

Agg snaps one-point-wide error bars to the pixel grid independently of filled
markers. Use the cap's printed column for the diamond and retain its median height.
The vector backend already places both artists at the same data coordinate.
"""

import math
from contextlib import ExitStack

import numpy as np
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.lines import Line2D
from PIL import Image

from .layout import output_pixels


def _ink_centre(renderer, artists):
    """Measure isolated ink, including antialiasing, in the artists' print bounds."""
    renderer.clear()
    bounds = []
    for artist in artists:
        artist.draw(renderer)
        bounds.append(artist.get_window_extent(renderer))
    rgba = np.asarray(renderer.buffer_rgba())
    height, width = rgba.shape[:2]
    # Marker extents use the square side, while a diamond projects beyond it.
    padding = math.ceil(renderer.points_to_pixels(5))
    x = max(0, math.floor(min(b.x0 for b in bounds)) - padding)
    right = min(width, math.ceil(max(b.x1 for b in bounds)) + padding)
    y = max(0, height - math.ceil(max(b.y1 for b in bounds)) - padding)
    bottom = min(height, height - math.floor(min(b.y0 for b in bounds)) + padding)
    patch = rgba[y:bottom, x:right]
    weight = (255.0 - patch[:, :, 0]) * patch[:, :, 3]
    return (
        x + np.average(np.arange(right - x), weights=weight.sum(axis=0)),
        y + np.average(np.arange(bottom - y), weights=weight.sum(axis=1)),
    )


def _diamond(pixels, cx, cy, radius, grey, legend):
    # Area coverage of a centred 45-degree diamond on the print pixel grid.
    n = 96 if legend else 128
    offsets = (np.arange(n) + 0.5) / n - 0.5
    extent = math.ceil(radius) + 1
    iy = round(cy)
    xx = np.arange(max(0, cx - extent), min(pixels.shape[1], cx + extent + 1))
    yy = np.arange(max(0, iy - extent), min(pixels.shape[0], iy + extent + 1))
    y_distance = np.abs(yy[:, None] - cy + offsets)
    coverage = np.empty((len(yy), len(xx)))
    for col, distance in enumerate(np.abs(xx - cx)):
        x_distance = np.abs(distance + offsets)
        coverage[:, col] = (y_distance[:, :, None] + x_distance <= radius).mean(axis=(1, 2))
    area = pixels[yy[0] : yy[-1] + 1, xx[0] : xx[-1] + 1]
    if legend:
        # The white legend has a single straight stem through its symbol.
        ink = np.rint(255 - (255 - grey) * coverage).astype(np.uint8)
        np.minimum(area, ink[:, :, None], out=area)
    else:
        alpha = coverage[:, :, None]
        area[:] = np.rint(area * (1 - alpha) + grey * alpha)


def range_row_pixels(fig, group, *, legend):
    if legend:
        # Both legend keys contain caps. Select only the key carrying the diamond.
        keys = fig.legends[0]._legend_handle_box.get_children()
        entries = (key.findobj(Line2D) for key in keys)
        lines = next(entry for entry in entries if any(line.get_marker() == "D" for line in entry))
        marker = next(line for line in lines if line.get_marker() == "D")
        symbols = [(marker, [line for line in lines if line.get_marker() == "_"])]
    else:
        symbols = [(c.lines[0], c.lines[1]) for ax in group for c in ax.containers]

    scratch = RendererAgg(*fig.canvas.get_width_height(), fig.dpi)
    glyphs = []
    with ExitStack() as restore:
        for marker, caps in symbols:
            cap_x, cap_y = _ink_centre(scratch, caps)
            cy = round(cap_y) if legend else _ink_centre(scratch, [marker])[1]
            radius = marker.get_markersize() * math.sqrt(2) * fig.dpi / 144
            grey = round(255 * (1 - marker.get_alpha()))
            glyphs.append((round(cap_x), cy, radius, grey))
            restore.callback(marker.set_visible, marker.get_visible())
            marker.set_visible(False)
        pixels = np.array(output_pixels(fig))
    for cx, cy, radius, grey in glyphs:
        _diamond(pixels, cx, cy, radius, grey, legend)
    return Image.fromarray(pixels)
