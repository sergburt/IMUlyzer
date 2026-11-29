"""Supplementary blocks preserve exact recording identity, native data and scales."""

from copy import deepcopy
from threading import Event

import numpy as np
import pytest
from matplotlib.figure import Figure
from test_paired_video_boxplots import inputs

from cervical_imu_lab.services.analysis_catalogue import FIGURE_HOMES, FIGURE_NUMBERS, NEW_FIGURES
from cervical_imu_lab.services.analysis_comparison_rendering import draw_comparison
from cervical_imu_lab.services.analysis_grid_blocks import GRID_BLOCKS, block_metadata
from cervical_imu_lab.services.paired_video_boxplots import build_video_payload


def test_stable_numbers_and_complete_partition():
    assert FIGURE_NUMBERS['comparison_chain_postures'] == 'A4'
    assert FIGURE_NUMBERS['geometry_location_scores'] == 'A36'
    for parent, code in [('comparison_angle_grid', 'A3'), ('comparison_chain_grid', 'A5')]:
        blocks = [(fid, b) for fid, b in GRID_BLOCKS.items() if b.parent == parent]
        names = [trial for _, b in blocks for trial in b.trial_ids]
        assert names == [f'E{bout}_{i}' for bout, count in [(1, 7), (2, 7), (3, 8)]
                         for i in range(1, count + 1)]
        assert [len(b.trial_ids) for _, b in blocks] == [4, 3, 4, 3, 4, 4]
        for i, (fid, b) in enumerate(blocks, 1):
            assert FIGURE_NUMBERS[fid] == b.code == f'{code}-{i}'
            assert fid in NEW_FIGURES and fid in FIGURE_HOMES['explore']


def test_supplementary_publication_names_do_not_change_artwork_identity():
    from cervical_imu_lab.services.analysis_figure_labels import (
        analysis_figure_label, analysis_navigation_label, export_figure_folder,
    )
    from cervical_imu_lab.services.analysis_styles import builtin_styles, encode

    assert [b.supplementary_code for b in GRID_BLOCKS.values()] == [f'S{i}' for i in range(1, 13)]
    style = builtin_styles()['Style 3']
    for fid, b in GRID_BLOCKS.items():
        assert analysis_navigation_label(fid, NEW_FIGURES[fid]) == f'{b.code.replace("-", ".")} · {b.title}'
        assert analysis_figure_label(fid, NEW_FIGURES[fid]) == f'{b.supplementary_code} · {b.title}'
        assert export_figure_folder(fid, NEW_FIGURES[fid], encode(style)) == (
            f'{b.supplementary_code} · {b.title}')
        assert style['figures'][fid]['stroke_scale'] == 1
        assert style['figures'][fid]['reference_width_mm'] == 300
        assert style['figures'][fid]['show_title'] is False
    assert [b.tiff_name for b in GRID_BLOCKS.values()] == [f'Figure_S{i}.tiff' for i in range(1, 13)]


@pytest.mark.parametrize('fid', GRID_BLOCKS)
def test_block_subset_preserves_parent_data_and_limits(fid):
    run, analysis, bindings = inputs()
    payload = build_video_payload(run, analysis, bindings, Event(), include_profiles=True)
    data = {'paired_video': payload, 'visible_trial_ids': list(analysis.visible_trial_ids),
            **block_metadata(fid)}
    before = deepcopy(data)
    parent = draw_comparison(Figure(), GRID_BLOCKS[fid].parent, data)
    figure = draw_comparison(Figure(), fid, data)
    assert len(figure.axes) == 4 * len(payload['branches'])
    expected = [t for t in GRID_BLOCKS[fid].trial_ids if t in payload['cohort_trial_ids']]
    for branch_index in range(len(payload['branches'])):
        actual = figure.axes[branch_index * 4:(branch_index + 1) * 4]
        assert [a._analysis_trial_id for a in actual if hasattr(a, '_analysis_trial_id')] == expected
        for axis in actual:
            if not hasattr(axis, '_analysis_trial_id'):
                continue
            originals = [a for a in parent.axes
                         if getattr(a, '_analysis_trial_id', None) == axis._analysis_trial_id]
            original = originals[branch_index]
            np.testing.assert_allclose(axis.get_xlim(), original.get_xlim())
            np.testing.assert_allclose(axis.get_ylim(), original.get_ylim())
            assert len(axis.lines) == len(original.lines)
            for line, reference in zip(axis.lines, original.lines, strict=True):
                np.testing.assert_equal(line.get_xydata(), reference.get_xydata())
    # Native payload contains NaN: compare its deterministic serialization.
    import json
    assert json.dumps(data, sort_keys=True) == json.dumps(before, sort_keys=True)
    parent.clear()
    figure.clear()
