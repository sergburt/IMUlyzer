"""Presentation regression checks on application fixtures, not exported pixels."""
from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from test_analysis_geometry import geometry_run  # noqa: F401
from test_paired_video_boxplots import inputs

from cervical_imu_lab.services.analysis_geometry import build_geometry_data
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.analysis_styles import builtin_styles, encode, publication_text
from cervical_imu_lab.services.figure_typography import apply_figure_typography
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def preview(run, selection, fid, **kwargs):
    return prepare_preview(ScientificFigureService(), run,
        replace(selection, figure_style=encode(builtin_styles()['Style 3'])),
        fid, Event(), **kwargs)[0]


@pytest.mark.parametrize('fid', ['geometry_retained_postures',
    'geometry_trial_scores_full_range', 'geometry_location_scores_full_range'])
def test_approved_geometry_values_and_repeat_export(geometry_run, fid):
    selection = make_analysis_specification(geometry_run)
    data = build_geometry_data(geometry_run, fid, selection)
    before = deepcopy(geometry_run.arrays)
    fig = preview(geometry_run, selection, fid)
    fig.canvas.draw()
    shape = (len(fig.axes), sum(len(a.lines) for a in fig.axes),
             sum(len(a.patches) for a in fig.axes), len(fig.legends))
    apply_figure_typography(fig)
    assert shape == (len(fig.axes), sum(len(a.lines) for a in fig.axes),
                     sum(len(a.patches) for a in fig.axes), len(fig.legends))
    assert fig.get_figwidth() * 25.4 == pytest.approx(180)
    for key in before:
        np.testing.assert_array_equal(before[key], geometry_run.arrays[key])
    if fid == 'geometry_retained_postures':
        assert len(fig.axes) == 10  # eight data panels plus two illustrations
        for ax in fig.axes[:8]:
            assert list(ax.get_xticks()) == [0, 50, 100]
            assert len(ax.patches) == 1
        assert all(ax.images for ax in fig.axes[8:])
    elif fid == 'geometry_trial_scores_full_range':
        branch = next(iter(data['branches'].values()))
        for ax, direction in zip(fig.axes, ('flexion', 'extension')):
            rows = [r for r in branch['groups'][direction]['trials'] if r['complete']]
            expected = [np.median([r['configs'][str(n)]['score'] for r in rows]) for n in range(2, 9)]
            line, = [l for l in ax.lines if l.get_gid() == 'geometry-median-connection']
            np.testing.assert_allclose(line.get_ydata(), expected)
            assert [t.get_text() for t in ax.texts if t.get_gid() == 'geometry-score-label'] == [f'{v:.1f}' for v in expected]
    else:
        branch = next(iter(data['branches'].values()))
        for ax, direction in zip(fig.axes, ('flexion', 'extension')):
            assert [t.get_text() for t in ax.get_xticklabels()] == [f'S{i}' for i in range(2, 8)]
            rows = {r['trial_id']: r for r in branch['groups'][direction]['trials'] if r['complete']}
            for line in ax.lines:
                if not (line.get_gid() or '').startswith('geometry-trial:'):
                    continue
                trial = line.get_gid().split(':', 1)[1]
                x = float(line.get_xdata()[0]); node = round(x)
                count = round((x-node)/.095) + 5
                assert float(line.get_ydata()[0]) == pytest.approx(rows[trial]['configs'][str(count)]['local_scores'][7-node])
    fig.clear()


def test_approved_chains_preserve_coordinates():
    run, selection, bindings = inputs()
    fid = 'comparison_chain_postures'
    original, _ = prepare_preview(ScientificFigureService(), run, selection, fid, Event(), video_bindings=bindings)
    approved = preview(run, selection, fid, video_bindings=bindings)
    for old, new in zip(original.axes, approved.axes, strict=True):
        assert len(old.lines) == len(new.lines)
        for a, b in zip(old.lines, new.lines, strict=True):
            np.testing.assert_array_equal(a.get_xydata(), b.get_xydata())
    assert [t.get_text() for t in approved.legends[0].texts] == ['IMU recordings', 'Video recordings', 'IMU median', 'Video median']
    original.clear(); approved.clear()


def test_legacy_experiment_labels_use_e():
    assert publication_text('Bout 1 / Series 2 / Experiment 3') == 'E1 / E2 / E3'
    assert publication_text('E1 / E2 / E3') == 'E1 / E2 / E3'
