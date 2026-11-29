"""Regression: zero-referenced extension is not zero motion or wrong direction."""
from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from test_analysis_geometry import geometry_run  # noqa: F401

from cervical_imu_lab.services.direction_sign import POLICY, POLICY_KEY, LEGACY, phase_change, sign_consistent
from cervical_imu_lab.services.analysis_direction_warnings import saved_direction_flags, WARNING_COLOR
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.endpoint_statistics import endpoint_observations
from cervical_imu_lab.services.estimator_branches import pack_estimator_branches
from cervical_imu_lab.services.scientific_figures import (
    ScientificFigureService, APPROVED_VIDEO_ROLES, APPROVED_EVIDENCE_CLASSES,
    APPROVED_INDEPENDENCE_DECLARATIONS, CLEAN_INFERENTIAL_UNIT,
    APPROVED_DESIGNATIONS, REQUIRED_CLEAN_LIMITATIONS,
)
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


@pytest.mark.parametrize('offset', [-120., 0., 42., 500.])
def test_phase_change_is_reference_invariant(offset):
    assert phase_change(np.array([25., 15., 0.]) + offset) == -25.
    assert sign_consistent(phase_change(np.array([25., 15., 0.]) + offset)) is True


@pytest.mark.parametrize('trace', [[np.nan, 4, 0], [4, 3, np.nan], [], [1]])
def test_missing_endpoint_never_becomes_zero_or_interior_endpoint(trace):
    assert np.isnan(phase_change(trace))
    assert sign_consistent(phase_change(trace)) is None


def test_zero_is_unknown_and_opposite_sign_is_not_hidden():
    assert sign_consistent(phase_change([3, 3])) is None
    assert sign_consistent(phase_change([0, 16, 7])) is False


def corrected_fixture(run):
    summaries = deepcopy(run.diagnostics['per_trial_summary'])
    traces = {name: np.linspace(25, 0, len(trace)) for name, trace in run.trial_series.items()}
    for row in summaries.values():
        row.update(extension_to_flexion_phase_endpoint_deg=0., gross_direction_sign_consistent=False)
    return replace(run, trial_series=traces, diagnostics={**run.diagnostics, 'per_trial_summary': summaries})


def test_legacy_evidence_retained_corrected_view_uses_both_endpoints(geometry_run):
    run = corrected_fixture(geometry_run)
    before = deepcopy(run.diagnostics)
    assert all(r.endpoint_deg == 0 for r in endpoint_observations(run))
    corrected = endpoint_observations(run, corrected=True)
    assert all(r.endpoint_deg == -25 and r.gross_direction_sign_consistent is True for r in corrected)
    assert all(v is True for v in saved_direction_flags(run, corrected=True)['primary'].values())
    assert all(v is False for v in saved_direction_flags(run)['primary'].values())
    assert run.diagnostics == before


def specification(service, run, filters):
    return service.build_specification(figure_id='endpoint_angle_combined', result=run, capstone=None,
        video_role=APPROVED_VIDEO_ROLES[0], evidence_class=APPROVED_EVIDENCE_CLASSES[0],
        independence=APPROVED_INDEPENDENCE_DECLARATIONS[0], inferential_unit=CLEAN_INFERENTIAL_UNIT,
        designation=APPROVED_DESIGNATIONS[0], limitations=REQUIRED_CLEAN_LIMITATIONS, filters=filters)


def test_new_and_historical_specifications_remain_distinct_and_renderable(geometry_run):
    run = corrected_fixture(geometry_run)
    service = ScientificFigureService()
    selection = make_analysis_specification(run)
    old = specification(service, run, {**selection.to_filters(), POLICY_KEY: LEGACY})
    # Historical specifications had no policy filter at all.
    old = replace(old, filters=selection.to_filters())
    new = specification(service, run, selection.to_filters())
    assert new.filters[POLICY_KEY] == POLICY
    assert new.figure_data_sha256 != old.figure_data_sha256
    old_data = service.figure_data(run, old.figure_id, filters=old.filters)
    new_data = service.figure_data(run, new.figure_id, filters=new.filters)
    assert all(r.endpoint_deg == 0 for r in old_data['observations'])
    assert all(r.endpoint_deg == -25 for r in new_data['observations'])
    assert 'evaluated_direction_sign_flags' not in old_data
    assert all(new_data['evaluated_direction_sign_flags']['primary'].values())
    for spec in (old, new):
        figure = service.render(run, spec)
        figure.clear()


def test_new_comparison_removes_false_red_without_changing_traces(geometry_run):
    run = corrected_fixture(geometry_run)
    original = deepcopy(run.trial_series)
    fig, spec = prepare_preview(ScientificFigureService(), run, make_analysis_specification(run),
                                'comparison_angle_phase', Event())
    assert spec.filters[POLICY_KEY] == POLICY
    assert not any(line.get_color() == WARNING_COLOR for ax in fig.axes for line in ax.lines)
    assert all(fig._direction_sign_diagnostics['primary'].values())
    for name in original:
        np.testing.assert_array_equal(original[name], run.trial_series[name])
    fig.clear()


def test_multibranch_endpoint_data_propagates_policy(geometry_run):
    branch = corrected_fixture(geometry_run)
    run = pack_estimator_branches('causal_vqf', {'causal_vqf': branch, 'offline_vqf': branch})
    analysis = make_analysis_specification(run, estimator_branch_ids=('causal_vqf', 'offline_vqf'))
    service = ScientificFigureService()
    spec = specification(service, run, analysis.to_filters())
    data = service.figure_data(run, spec.figure_id, filters=spec.filters)
    for value in data['branches'].values():
        assert all(row.endpoint_deg == -25 for row in value['data']['observations'])


def test_incomplete_orientation_summary_is_not_rehabilitated(geometry_run):
    run = corrected_fixture(geometry_run)
    run.diagnostics['per_trial_summary']['E1_1']['derived_summary_status'] = 'unavailable: incomplete orientation coverage'
    assert saved_direction_flags(run, corrected=True)['primary']['E1_1'] is None
    assert 'E1_1' not in {r.trial_id for r in endpoint_observations(run, corrected=True)}


def test_video_extension_endpoint_is_change_not_reference_zero(monkeypatch):
    from test_paired_video_boxplots import inputs
    from cervical_imu_lab.services.paired_video_boxplots import build_video_payload
    import cervical_imu_lab.video.comparison as comparison

    run, analysis, bindings = inputs()
    summaries = deepcopy(run.diagnostics['per_trial_summary'])
    summaries['E1_1']['direction'] = 'flexion_to_extension'
    run = replace(run, diagnostics={**run.diagnostics, 'per_trial_summary': summaries})
    analysis = replace(make_analysis_specification(run), video_sources_sha256=analysis.video_sources_sha256)
    def angle(chain, **kwargs):
        return np.r_[0., np.linspace(0., 24., len(chain) - 1)]
    monkeypatch.setattr(comparison, 'external_angle_from_chain', angle)
    payload = build_video_payload(run, analysis, bindings, Event(), include_profiles=True)
    branch = payload['branches']['primary']
    assert payload[POLICY_KEY] == POLICY
    assert branch['profiles']['E1_1']['video_angle'][-1] == 0
    assert branch['endpoint'][0]['endpoint_deg'] == pytest.approx(-24.)
    assert branch['endpoint'][0]['gross_direction_sign_consistent'] is None


def test_core_summary_uses_delta_after_extension_reversal():
    from types import SimpleNamespace as NS
    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter

    adapter = object.__new__(CorpusWorkbenchAdapter)
    adapter._entries = {'E1_2': {'series_id': 'E1', 'movement': {'direction_label': 'flexion_to_extension'}}}
    adapter._external_angle_change_deg = lambda analysis: np.array([0., 10., 25.])
    points = np.zeros((3, 2, 2))
    curve = NS(diagnostics={'curve_reference_index': 0, 'curve_reference_sample': 'start', 'curve_reference_time_s': 0.},
               points_mm=points, sensor_ids=('S8', 'S1'), position_std_mm=np.zeros_like(points))
    geometry = NS(base_to_tip=lambda: [NS(x_mm=0., y_mm=0., sensor_id=s, vertebrae_placement='C7') for s in curve.sensor_ids])
    analysis = NS(spline_curve=curve, geometry=geometry,
        sagittal_calibration=NS(explained_variance=np.ones(2), diagnostics={}),
        qc=NS(flags=[], accepted=True),
        aligned_imu=NS(time_s=np.arange(3.), sampling_hz=1., diagnostics={'sensor_assignment_mode':'test','recorded_to_geometry_sensor_id':{}}),
        calibration=NS(diagnostics={}), orientation=NS(method='fixture', diagnostics={}), recording=NS(source_sha256='a'*64))
    row = adapter._trial_summary('E1_2', analysis)
    assert row['extension_to_flexion_phase_endpoint_deg'] == -25.
    assert row['gross_direction_sign_consistent'] is True
    assert row['endpoint_direction_policy'] == POLICY
