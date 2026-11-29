"""Independent adversarial preservation checks for the consolidation contract."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode, RunRequest
from cervical_imu_lab.services.analysis_selection import (
    make_analysis_specification,
    project_result,
    result_semantic_sha256,
)
from cervical_imu_lab.services.scientific_figures import (
    APPROVED_DESIGNATIONS,
    APPROVED_EVIDENCE_CLASSES,
    APPROVED_INDEPENDENCE_DECLARATIONS,
    APPROVED_VIDEO_ROLES,
    CLEAN_INFERENTIAL_UNIT,
    REQUIRED_CLEAN_LIMITATIONS,
    PublicationExportMode,
    ScientificFigureService,
)


@pytest.fixture
def source():
    adapter = DemoWorkbenchAdapter()
    trials = tuple(row.trial_id for row in adapter.trial_records())
    result = adapter.compute(RunRequest(
        1, RunMode.COMMITTED, {p.key: p.default for p in adapter.parameter_specs()},
        trials, trials[0],
    ), Event(), lambda *_: None)
    # Explicit, deterministic metadata creates two eligible within-stratum peers
    # and one opposite-direction singleton; no real model or scientific fixture.
    names = tuple(result.trial_series)[:3]
    traces = {name: np.arange(result.time_s.size, dtype=float) + 10 * i
              for i, name in enumerate(names)}
    summaries = {name: {
        "series": "E1", "direction": "extension_to_flexion" if i < 2 else "flexion_to_extension",
        "extension_to_flexion_phase_endpoint_deg": float(i + 1),
        "sensor_ids_base_to_tip": ("S1",),
        "endpoint_displacement_mm_by_sensor": {"S1": float(i + 1)},
    } for i, name in enumerate(names)}
    return replace(result, trial_series=traces,
                   diagnostics={**result.diagnostics, "per_trial_summary": summaries},
                   arrays={**result.arrays, **{
                       f"trial_endpoint_positions_mm::{name}": np.array([[[0., 0.]], [[i + 1., 0.]]])
                       for i, name in enumerate(names)
                   }})


def figure_specification(service, source, analysis):
    return service.build_specification(
        figure_id="external_angle_overlay_total", result=source, capstone=None,
        video_role=APPROVED_VIDEO_ROLES[0], evidence_class=APPROVED_EVIDENCE_CLASSES[0],
        independence=APPROVED_INDEPENDENCE_DECLARATIONS[0],
        inferential_unit=CLEAN_INFERENTIAL_UNIT, designation=APPROVED_DESIGNATIONS[0],
        limitations=REQUIRED_CLEAN_LIMITATIONS, filters=analysis.to_filters(),
    )


@pytest.mark.parametrize("field", ["trial_series", "source_hashes", "parameters", "context"])
def test_exact_run_id_cannot_authorize_changed_source(source, field):
    selection = make_analysis_specification(source)
    value = dict(getattr(source, field))
    if field == "trial_series":
        first = next(iter(value))
        value[first] = value[first] + 0.001
    else:
        value["changed_after_review"] = "adversarial"
    changed = replace(source, **{field: value})
    assert changed.run_id == source.run_id
    with pytest.raises(ValueError, match="different or changed source"):
        project_result(changed, selection)


def test_cohort_projects_trial_arrays_and_observations_without_mutating_source(source):
    digest = result_semantic_sha256(source)
    names = tuple(source.trial_series)
    selection = make_analysis_specification(source, cohort_trial_ids=names[:2])
    projected = project_result(source, selection)
    assert tuple(projected.trial_series) == names[:2]
    assert set(projected.diagnostics["per_trial_summary"]) == set(names[:2])
    assert f"trial_endpoint_positions_mm::{names[2]}" not in projected.arrays
    assert projected.trial_series[names[0]] is source.trial_series[names[0]]
    service = ScientificFigureService()
    for figure in ("endpoint_angle_combined", "sensor_displacement_combined",
                   "trajectory_flexion", "trial_angle_rmse", "sensor_vector_repeatability"):
        observations = service.figure_data(source, figure, filters=selection.to_filters())["observations"]
        assert observations, figure
        assert {item.trial_id for item in observations} == set(names[:2]), figure
    # Correct peer restriction gives +/-10, never the opposite-direction singleton.
    observations = service.figure_data(
        source, "trial_angle_rmse", filters=selection.to_filters()
    )["observations"]
    np.testing.assert_allclose([item.rmse_deg for item in observations], [10., 10.])
    assert result_semantic_sha256(source) == digest


def test_hidden_trace_keeps_cohort_median_and_retained_numerical_data(source):
    service = ScientificFigureService()
    names = tuple(source.trial_series)
    selection = make_analysis_specification(source, visible_trial_ids=names[1:])
    specification = figure_specification(service, source, selection)
    figure = service.render(source, specification, mode=PublicationExportMode.DIAGNOSTIC)
    try:
        lines = figure.axes[0].lines
        assert not lines[0].get_visible()
        assert all(line.get_visible() for line in lines[1:])
        np.testing.assert_allclose(lines[len(names)].get_ydata(),
                                   np.median(np.stack(list(source.trial_series.values())), axis=0))
        data = service.figure_data(source, "external_angle_overlay_total", filters=selection.to_filters())
        assert tuple(data["trial_series"]) == names
    finally:
        figure.clear()


@pytest.mark.parametrize("figure", ["k1_synthetic_recovery", "k8_evidence_matrix"])
def test_retired_stage_k_figures_are_not_in_active_catalogue(source, figure):
    selection = make_analysis_specification(source)
    with pytest.raises((KeyError, ValueError)):
        ScientificFigureService().figure_data(source, figure, filters=selection.to_filters())


@pytest.mark.parametrize("options,reason", [
    ({"time_basis": "native_trial_time"}, "normalized phase only"),
    ({"statistics_policy": "legacy_ui_v1"}, "requested statistical policy"),
])
def test_unsupported_publication_semantics_are_not_silently_reinterpreted(source, options, reason):
    selection = make_analysis_specification(source, **options)
    with pytest.raises(ValueError, match=reason):
        ScientificFigureService().figure_data(source, "trial_angle_rmse", filters=selection.to_filters())


def test_singleton_cohort_retains_missing_repeatability_not_zero_or_other_peers(source):
    selection = make_analysis_specification(source, cohort_trial_ids=tuple(source.trial_series)[:1])
    data = ScientificFigureService().figure_data(source, "trial_angle_rmse", filters=selection.to_filters())
    assert data["observations"] == ()
