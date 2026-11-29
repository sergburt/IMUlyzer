"""Every Analysis catalogue entry uses the same non-numerical style contract."""

from threading import Event

import numpy as np
import pytest
from matplotlib.text import Text
from test_analysis_geometry import geometry_run  # noqa: F401

from cervical_imu_lab.services.analysis_catalogue import FIGURE_NUMBERS
from cervical_imu_lab.services.analysis_artwork_style import INK, TITLE, LABEL, TICK, LEGEND
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.figure_typography import apply_figure_typography
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.services.scientific_identity import _canonical_sha256
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


@pytest.mark.parametrize("figure_id", FIGURE_NUMBERS)
def test_catalogue_style_limits_identity_and_bounds(geometry_run, figure_id, tmp_path):  # noqa: F811
    if figure_id in {"sensor_phase_heatmap", "supplementary_spatial_profile_icc"}:
        from test_endpoint_statistics import _full_demo_result
        geometry_run = _full_demo_result()
    service = ScientificFigureService()
    figure, spec = prepare_preview(service, geometry_run, make_analysis_specification(geometry_run),
                                   figure_id, Event())
    assert figure._analysis_figure_id == figure_id
    if figure._suptitle is not None:
        assert figure._suptitle.get_fontsize() == TITLE
        assert figure._suptitle.get_color() == INK
        assert figure._suptitle.get_ha() == "center"
    for ax in figure.axes:
        if not ax.get_visible():
            continue
        assert ax.xaxis.label.get_fontsize() == LABEL
        assert ax.yaxis.label.get_fontsize() == LABEL
        assert all(t.get_fontsize() == TICK for t in ax.get_xticklabels())
    for legend in [*figure.legends, *(a.get_legend() for a in figure.axes)]:
        if legend is not None:
            assert not legend.get_frame_on()
            assert all(t.get_fontsize() == LEGEND for t in legend.get_texts())
    data = service.figure_data(geometry_run, figure_id, filters=spec.filters)
    assert _canonical_sha256(data) == spec.figure_data_sha256
    unstyled = service._render_base(geometry_run, spec)
    assert len(unstyled.axes) == len(figure.axes)
    for a, b in zip(unstyled.axes, figure.axes, strict=True):
        np.testing.assert_allclose(a.get_xlim(), b.get_xlim())
        np.testing.assert_allclose(a.get_ylim(), b.get_ylim())
        assert a.get_aspect() == b.get_aspect()
        assert len(a.lines) == len(b.lines)
        for x, y in zip(a.lines, b.lines, strict=True):
            np.testing.assert_array_equal(x.get_xydata(), y.get_xydata())
            assert x.get_visible() == y.get_visible()
        for x, y in zip(a.images, b.images, strict=True):
            np.testing.assert_array_equal(x.get_array(), y.get_array())
            assert x.get_clim() == y.get_clim()
    unstyled.clear()
    before = [(a.get_xlim(), a.get_ylim(), a.get_position().bounds) for a in figure.axes]
    size = figure.get_size_inches().copy()
    apply_figure_typography(figure)
    np.testing.assert_allclose(size, figure.get_size_inches())
    assert before == [(a.get_xlim(), a.get_ylim(), a.get_position().bounds) for a in figure.axes]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for artist in [*figure.legends, *figure.texts]:
        if not artist.get_visible() or isinstance(artist, Text) and not artist.get_text():
            continue
        b = artist.get_window_extent(renderer)
        assert b.x0 >= -1 and b.x1 <= figure.bbox.x1 + 1, (figure_id, b, figure.bbox)
        assert b.y0 >= -1 and b.y1 <= figure.bbox.y1 + 1, (figure_id, b, figure.bbox)
    for ax in figure.axes:
        if ax.get_visible():
            b = ax.get_tightbbox(renderer)
            assert b.x0 >= -2 and b.x1 <= figure.bbox.x1 + 2, (figure_id, b, figure.bbox)
            assert b.y0 >= -2 and b.y1 <= figure.bbox.y1 + 2, (figure_id, b, figure.bbox)
    figure.savefig(tmp_path / f"{FIGURE_NUMBERS[figure_id]}.png", dpi=85)


@pytest.mark.parametrize("figure_id", ["repeatability_signed_gap", "repeatability_magnitude_gap",
                                     "repeatability_rmse_gap", "repeatability_vector_gap"])
def test_populated_trial_legends_fit_panels(figure_id, tmp_path):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from test_analysis_repeatability_gap import profiles
    from cervical_imu_lab.services.analysis_repeatability_gap import matched_gaps
    from cervical_imu_lab.services.analysis_repeatability_gap_rendering import draw_repeatability_gap

    records, excluded = matched_gaps(profiles(), vector=figure_id == "repeatability_vector_gap")
    data = {"branches": {"primary": {"records": records, "excluded": excluded}},
            "visible_trial_ids": [r["trial_id"] for r in records],
            "sensor_ids": [f"S{i}" for i in range(8, 0, -1)]}
    fig = Figure()
    FigureCanvasAgg(fig)
    draw_repeatability_gap(fig, figure_id, data)
    fig._analysis_figure_id = figure_id
    apply_figure_typography(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg:
            b = leg.get_window_extent(renderer)
            assert b.x0 >= 0 and b.x1 <= fig.bbox.x1
            assert b.y1 < ax.title.get_window_extent(renderer).y0
            assert fig._suptitle.get_window_extent(renderer).y0 > b.y1
    fig.savefig(tmp_path / f"{FIGURE_NUMBERS[figure_id]}-populated.png", dpi=100)
