from io import BytesIO

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from cervical_imu_lab.services.figure_layout import HEADER_GAP_PT, compact_figure_header
from cervical_imu_lab.services.figure_typography import apply_figure_typography


@pytest.mark.parametrize("legend_rows", [0, 1, 3])
def test_compaction_preserves_plot_geometry_and_fits_header(legend_rows):
    fig = Figure(figsize=(10, 8))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([.1, .15, .8, .5])
    x, y = np.arange(8), np.arange(8) ** 2
    ax.plot(x, y, label="Observation")
    ax.set_title("Panel title\nComplete observations")
    ax.set_xlabel("Physical location")
    ax.set_ylabel("Measured value")
    fig.suptitle("Figure title", x=.08, y=.98, ha="left", fontsize=18)
    if legend_rows:
        fig.legend(handles=[ax.lines[0]] * legend_rows,
                   labels=[f"Row {n}" for n in range(legend_rows)],
                   loc="upper left", bbox_to_anchor=(.08, .85), ncol=1)
    original = ax.get_position(original=True).bounds
    original_size = fig.get_size_inches().copy()
    limits = ax.get_xlim(), ax.get_ylim()
    apply_figure_typography(fig)
    new = ax.get_position(original=True).bounds
    new_size = fig.get_size_inches().copy()
    assert new_size[1] < original_size[1]
    np.testing.assert_allclose(np.array(new) * np.tile(new_size, 2),
                               np.array(original) * np.tile(original_size, 2))
    assert (ax.get_xlim(), ax.get_ylim()) == limits
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), y)
    assert ax.get_in_layout()
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    intervals = [(ax.get_tightbbox(renderer).y1,) * 2]
    for artist in [fig._suptitle, *fig.legends]:
        box = artist.get_window_extent(renderer)
        intervals.append((box.y0, box.y1))
    intervals.sort()
    for lower, upper in zip(intervals, intervals[1:]):
        assert 0 < upper[0] - lower[1] <= HEADER_GAP_PT * fig.dpi / 72 + 1
    compact_figure_header(fig)
    np.testing.assert_array_equal(fig.get_size_inches(), new_size)
    assert ax.get_position(original=True).bounds == new
    for extension in ("png", "pdf", "svg"):
        stream = BytesIO()
        fig.savefig(stream, format=extension, dpi=150, bbox_inches="tight")
        assert stream.getvalue()


def test_automatic_layout_and_no_visible_axes_are_left_alone():
    for layout in (None, "constrained"):
        fig = Figure(figsize=(5, 4), layout=layout)
        ax = fig.subplots()
        fig.suptitle("Header")
        if layout is None:
            ax.set_visible(False)
        compact_figure_header(fig)
        np.testing.assert_array_equal(fig.get_size_inches(), [5, 4])
