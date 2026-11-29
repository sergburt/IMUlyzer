from copy import deepcopy
from dataclasses import replace

import numpy as np
from matplotlib.figure import Figure
from test_analysis_geometry import geometry_run  # noqa: F401

from cervical_imu_lab.services.analysis_geometry import CONFIGS, ORDER, build_geometry_data
from cervical_imu_lab.services.analysis_geometry_rendering import draw_geometry
from cervical_imu_lab.services.analysis_retained_postures import FIGURE_ID, build_retained_postures
from cervical_imu_lab.services.analysis_selection import make_analysis_specification


def test_a32_and_a37_share_exact_data_without_reconstruction(geometry_run):  # noqa: F811
    before = deepcopy(geometry_run.arrays)
    a32 = build_retained_postures(geometry_run)
    a37 = build_geometry_data(geometry_run, 'geometry_chain_postures')
    assert {k: v for k, v in a32.items() if k != 'figure_id'} == {
        k: v for k, v in a37.items() if k != 'figure_id'}
    assert a32['configurations']['4'] == ['S8', 'S5', 'S3', 'S1']
    # Fixture intentionally has no quaternions, calibration, or discrete baseline.
    for group in a32['branches']['causal_vqf']['groups'].values():
        pairs = [r['endpoints'] for r in group['trials'] if r['paired_endpoints']]
        np.testing.assert_array_equal(group['endpoints'], np.median(pairs, axis=0))
    for key, value in before.items():
        np.testing.assert_array_equal(geometry_run.arrays[key], value)


def test_plotted_coordinates_match_a37_for_every_sensor_count(geometry_run):  # noqa: F811
    a32 = build_retained_postures(geometry_run)
    a37 = build_geometry_data(geometry_run, 'geometry_chain_postures')
    fig32, fig37 = Figure(), Figure()
    draw_geometry(fig32, FIGURE_ID, a32)
    draw_geometry(fig37, 'geometry_chain_postures', a37)
    assert len(fig32.axes) == 8
    groups = a37['branches']['causal_vqf']['groups']
    for row, direction in enumerate(('flexion', 'extension')):
        reference = np.asarray(groups[direction]['endpoints'])
        for col, (n, kept) in enumerate(CONFIGS.items()):
            lines = {line.get_gid(): line for line in fig32.axes[row * 4 + col].lines}
            for state in (0, 1):
                shown = lines[f'retained-posture:{n}:{state}'].get_xydata()
                np.testing.assert_array_equal(shown, reference[state, list(kept)])
                np.testing.assert_array_equal(shown, fig37.axes[col * 2 + row].lines[state].get_xydata())
                np.testing.assert_array_equal(
                    lines[f'saved-position-reference:{state}'].get_xydata(), reference[state])


def test_visibility_does_not_change_medians_but_cohort_does(geometry_run):  # noqa: F811
    selection = make_analysis_specification(geometry_run)
    data = build_retained_postures(geometry_run, selection)
    hidden = build_retained_postures(geometry_run, replace(selection, visible_trial_ids=()))
    assert hidden['branches'] == data['branches']
    single = build_retained_postures(
        geometry_run, replace(selection, cohort_trial_ids=('E1_1',), visible_trial_ids=('E1_1',)))
    group = single['branches']['causal_vqf']['groups']['flexion']
    assert group['posture_n'] == 1
    np.testing.assert_array_equal(group['endpoints'], group['trials'][0]['endpoints'])


def test_common_endpoint_support_no_interior_gap_exclusion_or_zero_filling(geometry_run):  # noqa: F811
    geometry_run.arrays['trial_native_orientation_valid::E1_1'][5, 3] = False
    geometry_run.arrays['trial_native_orientation_valid::E1_2'][-1, 3] = False
    data = build_retained_postures(geometry_run)
    group = data['branches']['causal_vqf']['groups']['flexion']
    assert group['posture_n'] == 1  # interior gap is not an endpoint gap
    assert group['complete_n'] == 0
    np.testing.assert_array_equal(group['endpoints'], group['trials'][0]['endpoints'])
    assert group['trials'][1]['endpoints'][-1] == [[None, None]] * 8
    fig = draw_geometry(Figure(), FIGURE_ID, data)
    assert 'n=1' in fig.axes[0].get_ylabel()


def test_missing_positions_named_and_sensor_order_preserved(geometry_run):  # noqa: F811
    expected = build_retained_postures(geometry_run)
    geometry_run.diagnostics['per_trial_summary']['E1_1']['sensor_ids_base_to_tip'] = list(reversed(ORDER))
    for prefix in ('trial_native_positions_mm', 'trial_native_orientation_valid'):
        key = f'{prefix}::E1_1'
        geometry_run.arrays[key] = geometry_run.arrays[key][:, ::-1].copy()
    assert build_retained_postures(geometry_run) == expected
    del geometry_run.arrays['trial_native_positions_mm::E1_1']
    data = build_retained_postures(geometry_run)
    branch = data['branches']['causal_vqf']
    assert branch['groups']['flexion']['posture_n'] == 1
    assert 'trial_native_positions_mm::E1_1' in branch['excluded'][0]['reason']


def test_frozen_legacy_replay_payload_not_reinterpreted(geometry_run):  # noqa: F811
    data = deepcopy(build_retained_postures(geometry_run))
    data['retained_reconstruction_schema'] = 1
    data['configurations']['4'] = ['S8', 'S6', 'S4', 'S1']
    for branch in data['branches'].values():
        for group in branch['groups'].values():
            reference = np.asarray(group['endpoints'])
            group['reference'] = reference.tolist()
            group['postures'] = {n: (reference[:, [ORDER.index(s) for s in ids]] + [2, 0]).tolist()
                                  for n, ids in data['configurations'].items()}
    before = deepcopy(data)
    fig = draw_geometry(Figure(), FIGURE_ID, data)
    assert data == before
    lines = {line.get_gid(): line for line in fig.axes[1].lines}
    group = data['branches']['causal_vqf']['groups']['flexion']
    np.testing.assert_array_equal(lines['retained-posture:4:0'].get_xydata(), group['postures']['4'][0])
    np.testing.assert_array_equal(lines['saved-discrete-reference:0'].get_xydata(), group['reference'][0])


def test_geometry_publication_handoff_and_saved_selection(geometry_run, qtbot):  # noqa: F811
    import json

    from cervical_imu_lab.services import PlaybackClock, TrialRecord
    from cervical_imu_lab.ui.analysis_workspace import AnalysisWorkspace
    from cervical_imu_lab.ui.tabs import DifferencesTab, OverlayTab

    records = tuple(TrialRecord(name, 'E1', row['direction'], 2., 10.) for name, row
                    in geometry_run.diagnostics['per_trial_summary'].items())
    clock = PlaybackClock()
    widget = AnalysisWorkspace(OverlayTab(records, clock), DifferencesTab(records), records, clock)
    qtbot.addWidget(widget)
    widget.register_result(geometry_run, select=True)
    widget.open_view('geometry')
    assert widget.selected_figure_id == FIGURE_ID
    assert widget.figure_combo.currentText().startswith('A32 · ')
    assert widget.refresh_scientific_preview()
    assert len(widget._canvas.figure.axes) == 8
    with qtbot.waitSignal(widget.publicationRequested) as captured:
        assert widget.prepare_publication_figure()
    assert captured.args[0]['figure_id'] == FIGURE_ID
    state = json.loads(json.dumps(widget.capture_state()))
    widget.restore_state(state, {geometry_run.run_id: geometry_run})
    assert widget.selected_figure_id == FIGURE_ID
    assert widget._canvas is None
