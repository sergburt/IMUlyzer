"""Footer suppression is presentation-only; warnings and science survive."""

from copy import deepcopy
from io import BytesIO
from threading import Event

import numpy as np
import pytest
from matplotlib.figure import Figure
from test_analysis_geometry import geometry_run  # noqa: F401

from cervical_imu_lab.services.analysis_catalogue import GEOMETRY_FIGURES
from cervical_imu_lab.services.analysis_direction_warnings import add_direction_notice
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.figure_presentation import add_figure_footnote
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


@pytest.mark.parametrize('figure_id', GEOMETRY_FIGURES)
def test_geometry_footers_not_printed_and_data_unchanged(geometry_run, figure_id):  # noqa: F811
    # Explicitly exercise an unavailable diagnostic. New endpoint-delta policy
    # can evaluate this fixture's finite traces even without a saved sign flag.
    geometry_run.diagnostics['per_trial_summary']['E1_1']['direction_sign_applicable'] = False
    original = deepcopy(geometry_run.arrays)
    service = ScientificFigureService()
    figure, spec = prepare_preview(service, geometry_run, make_analysis_specification(geometry_run), figure_id, Event())
    payload = deepcopy(service.figure_data(geometry_run, figure_id, filters=spec.filters))
    notes = [t for t in figure.texts if t.get_gid() in ('figure-footnote', 'saved-direction-sign-notice')]
    assert notes and all(not t.get_visible() for t in notes)
    assert figure._suptitle.get_visible()
    assert figure.legends and all(leg.get_visible() for leg in figure.legends)
    assert any(ax.get_xlabel() for ax in figure.axes)
    assert figure._direction_sign_diagnostics
    assert any('not a pass' in row for row in figure._analysis_warnings)
    svg = BytesIO()
    figure.savefig(svg, format='svg')
    assert b'Direction-sign check unavailable' not in svg.getvalue()
    assert b'Coordinates and cohort are fixed' not in svg.getvalue()
    assert b'Layouts:' not in svg.getvalue()
    assert service.figure_data(geometry_run, figure_id, filters=spec.filters) == payload
    for key, value in original.items():
        np.testing.assert_array_equal(geometry_run.arrays[key], value)


def test_hidden_footer_has_no_raster_effect_or_direction_layout_band():
    fig = Figure(figsize=(6, 4))
    ax = fig.subplots()
    ax.plot([0, 1], [1, 2], color='#B91C1C')
    before = BytesIO()
    fig.savefig(before, format='png')
    bounds, size = ax.get_position().bounds, fig.get_size_inches().copy()
    add_figure_footnote(fig, .1, .01, 'Footer sentinel')
    add_direction_notice(fig, {'primary': {'E1_1': False}})
    after = BytesIO()
    fig.savefig(after, format='png')
    assert before.getvalue() == after.getvalue()
    assert ax.get_position().bounds == bounds
    np.testing.assert_array_equal(size, fig.get_size_inches())
    assert fig._direction_sign_diagnostics['primary']['E1_1'] is False
    assert any('E1_1' in row for row in fig._analysis_warnings)
