"""Presentation-only trial counts; scientific tables remain unchanged."""

from dataclasses import replace

import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from test_imu_comparison_figures import _grid_dataset

from cervical_imu_lab.estimation.comparison_figure_data import build_comparison_figure_data
from cervical_imu_lab.services.comparison_figure_renderers import draw_imu_c3
from cervical_imu_lab.services.sensitivity_views import apply_sensitivity_summary


def _data(mode, *, varying=False, percent_missing=False):
    data = build_comparison_figure_data(_grid_dataset(), "IMU-C3")
    if mode != "video":
        data = apply_sensitivity_summary(data, mode)
    table = data.table("interaction_cells")
    rows = []
    for index, row in enumerate(table.records()):
        count = 13 if row["direction"] == "extension_to_flexion" else 9
        row.update(completed_trials=count, planned_trials=count, percentage_valid_trials=count)
        if varying and index == 0:
            row.update(completed_trials=0, percentage_valid_trials=0, median_paired_change=None)
            if "summary_value" in row:
                row["summary_value"] = None
        if percent_missing and index == 0:
            row["percentage_valid_trials"] = count - 1
        if mode == "video":
            row["outcome"] = "median_absolute_start_to_end_angular_disagreement_deg"
        rows.append(tuple(row[key] for key in table.columns))
    updated = replace(table, rows=tuple(rows))
    return replace(data, tables=tuple(updated if t.name == table.name else t for t in data.tables))


def _render(data):
    figure = Figure(figsize=(13, 7.5))
    FigureCanvasAgg(figure)
    draw_imu_c3(figure, data)
    figure.canvas.draw()
    return figure


@pytest.mark.parametrize("mode", ["median_signed", "median_absolute", "video"])
def test_uniform_counts_move_to_panel_titles_without_changing_data(mode, tmp_path):
    data = _data(mode)
    original = data.sha256
    figure = _render(data)
    panels = figure.axes[:-1]
    assert len(panels) == 6
    for axis in panels:
        title = axis.get_title()
        assert ("Flexion n=13/13" in title) or ("Extension n=9/9" in title)
        assert "tauAcc=" in title
        assert all("n=" not in text.get_text() for text in axis.texts)
        # Titles stay within the figure and do not collide with adjacent titles.
        bounds = axis.title.get_window_extent(figure.canvas.get_renderer())
        assert figure.bbox.contains(bounds.x0, bounds.y0)
        assert figure.bbox.contains(bounds.x1, bounds.y1)
    for left, right in zip(panels, panels[1:]):
        if left.get_position().y0 == right.get_position().y0:
            assert not left.title.get_window_extent().overlaps(right.title.get_window_extent())
    assert data.sha256 == original
    figure.savefig(tmp_path / f"counts-{mode}.png", dpi=140)


def test_varying_cell_counts_remain_explicit_in_affected_panel():
    figure = _render(_data("median_absolute", varying=True))
    varying = [axis for axis in figure.axes[:-1] if "n varies by cell" in axis.get_title()]
    assert len(varying) == 1
    labels = [text.get_text() for text in varying[0].texts]
    assert any("N/A" in text and "n=0/" in text for text in labels)
    assert all("n=" in text for text in labels)
    for axis in figure.axes[:-1]:
        if axis not in varying:
            assert all("n=" not in text.get_text() for text in axis.texts)


def test_percentage_support_is_not_hidden_by_common_angular_count():
    figure = _render(_data("median_signed", percent_missing=True))
    labels = [text.get_text() for axis in figure.axes[:-1] for text in axis.texts]
    assert sum("% n=" in text for text in labels) == 1
    assert all(not line.startswith("n=") for text in labels for line in text.splitlines())
