from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from test_stage14_publication import _demo_result

from cervical_imu_lab.services.analysis_selection import (
    AnalysisSpecification,
    make_analysis_specification,
    project_result,
    result_semantic_sha256,
)
from cervical_imu_lab.services.repeatability_statistics import angle_leave_one_out_observations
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


@pytest.fixture(scope="module")
def source():
    return _demo_result()


def specification(service, source, analysis, figure_id="external_angle_overlay_total"):
    return service.build_specification(
        figure_id=figure_id,
        result=source,
        capstone=None,
        video_role=APPROVED_VIDEO_ROLES[0],
        evidence_class=APPROVED_EVIDENCE_CLASSES[0],
        independence=APPROVED_INDEPENDENCE_DECLARATIONS[0],
        inferential_unit=CLEAN_INFERENTIAL_UNIT,
        designation=APPROVED_DESIGNATIONS[0],
        limitations=REQUIRED_CLEAN_LIMITATIONS,
        filters=analysis.to_filters(),
    )


def test_exact_source_roundtrip_and_changed_source_rejection(source):
    ids = tuple(source.trial_series)[:3]
    analysis = make_analysis_specification(source, cohort_trial_ids=ids, visible_trial_ids=ids[:1])
    assert AnalysisSpecification.from_dict(analysis.canonical_payload()) == analysis
    assert AnalysisSpecification.from_filters(analysis.to_filters()) == analysis
    assert AnalysisSpecification.from_filters({}) is None
    assert AnalysisSpecification.from_dict(analysis.canonical_payload()).sha256 == analysis.sha256
    with pytest.raises(ValueError, match="different or changed"):
        project_result(replace(source, run_id="other"), analysis)
    with pytest.raises(ValueError, match="different or changed"):
        project_result(replace(source, metrics={**source.metrics, "changed": 1}), analysis)


def test_projection_preserves_original_and_prunes_all_trial_keyed_inputs(source):
    ids = tuple(source.trial_series)
    enriched = replace(
        source,
        arrays={
            **source.arrays,
            **{f"trial_endpoint_positions_mm::{name}": np.ones((2, 8, 3)) for name in ids},
            "pairwise_repeatability_rms_deg": np.arange(len(ids) ** 2).reshape(len(ids), len(ids)),
        },
    )
    digest = result_semantic_sha256(enriched)
    analysis = make_analysis_specification(enriched, cohort_trial_ids=(ids[2], ids[0]), visible_trial_ids=())
    projected = project_result(enriched, analysis)
    assert tuple(projected.trial_series) == (ids[2], ids[0])
    assert projected.trial_series[ids[0]] is enriched.trial_series[ids[0]]
    assert f"trial_endpoint_positions_mm::{ids[1]}" not in projected.arrays
    assert projected.arrays["pairwise_repeatability_rms_deg"].shape == (2, 2)
    assert result_semantic_sha256(enriched) == digest
    assert tuple(enriched.trial_series) == ids
    with pytest.raises(TypeError):
        projected.trial_series["new"] = np.zeros(10)


def test_cohort_data_and_visible_traces_share_preview_export_payload(source, tmp_path):
    service = ScientificFigureService()
    ids = tuple(source.trial_series)[:3]
    analysis = make_analysis_specification(source, cohort_trial_ids=ids, visible_trial_ids=ids[:1])
    spec = specification(service, source, analysis)
    data = service.figure_data(source, spec.figure_id, filters=spec.filters)
    assert tuple(data["trial_series"]) == ids
    assert data["analysis_specification"]["visible_trial_ids"] == [ids[0]]
    assert spec.result_sha256 == result_semantic_sha256(source)
    figure = service.render(source, spec)
    traces = figure.axes[0].lines
    assert [line.get_visible() for line in traces[:3]] == [True, False, False]
    np.testing.assert_allclose(
        traces[-1].get_ydata(),
        np.median(
            np.stack([source.trial_series[name] for name in ids]),
            axis=0,
        ),
    )
    receipt = service.export_figure_bundle(
        source, spec, tmp_path, mode=PublicationExportMode.DIAGNOSTIC, formats=("png",)
    )
    exported_data = json.loads(
        next(path for path in receipt.files if path.name.endswith("_data.json")).read_text()
    )
    assert set(exported_data["trial_series"]) == set(ids)
    assert exported_data["analysis_specification_sha256"] == analysis.sha256
    exported_spec = json.loads(
        next(path for path in receipt.files if path.name.endswith("_specification.json")).read_text()
    )
    assert exported_spec["figure_data_sha256"] == spec.figure_data_sha256
    assert not spec.scientific_contract_verified
    with pytest.raises(PermissionError):
        service.render(source, spec, mode=PublicationExportMode.CLEAN)


@pytest.mark.parametrize(
    "change,figure_id,error",
    [
        ({"time_basis": "native_trial_time"}, "external_angle_overlay_total", "normalized phase only"),
        ({"statistics_policy": "legacy_ui_v1"}, "external_angle_overlay_total", "statistical policy"),
        ({"visible_trial_ids": ()}, "trial_angle_rmse", "visible-trace subsets"),
        ({}, "k8_evidence_matrix", "unknown scientific figure"),
    ],
)
def test_incompatible_selections_fail_closed(source, change, figure_id, error):
    analysis = make_analysis_specification(source, **change)
    with pytest.raises(ValueError, match=error):
        ScientificFigureService().figure_data(source, figure_id, filters=analysis.to_filters())


def test_unsupported_filter_and_unknown_trial_fail_closed(source):
    with pytest.raises(ValueError, match="unsupported figure filters"):
        ScientificFigureService().figure_data(
            source, "external_angle_overlay_total", filters={"series": "E1"}
        )
    with pytest.raises(ValueError, match="unavailable source trials"):
        make_analysis_specification(source, cohort_trial_ids=("missing",))


def test_visible_only_change_keeps_cohort_statistical_data(source):
    ids = tuple(source.trial_series)[:3]
    analysis = make_analysis_specification(source, cohort_trial_ids=ids)
    hidden = replace(analysis, visible_trial_ids=ids[:1])
    first = project_result(source, analysis)
    second = project_result(source, hidden)
    assert tuple(first.trial_series) == tuple(second.trial_series)
    for name in ids:
        np.testing.assert_array_equal(first.trial_series[name], second.trial_series[name])
    assert hidden.sha256 != analysis.sha256


def _repeatability_source(source):
    phase = np.linspace(0.0, 1.0, source.time_s.size)
    traces = {f"E1_{index}": index * phase for index in range(1, 5)}
    summaries = {
        name: {
            "series": "E1",
            "direction": "E-to-F",
            "extension_to_flexion_phase_endpoint_deg": float(values[-1]),
        }
        for name, values in traces.items()
    }
    return replace(source, trial_series=traces, diagnostics={"per_trial_summary": summaries}, arrays={})


def test_shared_service_finite_loo_matches_legacy_formula_and_cohort_peers(source):
    original = _repeatability_source(source)
    names = tuple(original.trial_series)[:3]
    projected = project_result(original, make_analysis_specification(original, cohort_trial_ids=names))
    observations = angle_leave_one_out_observations(projected)
    assert tuple(item.trial_id for item in observations) == names
    for observation in observations:
        expected = original.trial_series[observation.trial_id] - np.median(
            [original.trial_series[name] for name in names if name != observation.trial_id], axis=0
        )
        np.testing.assert_array_equal(observation.signed_difference_deg, expected)
        assert observation.rmse_deg == float(np.sqrt(np.mean(expected**2)))
    singleton = project_result(original, make_analysis_specification(original, cohort_trial_ids=names[:1]))
    assert angle_leave_one_out_observations(singleton) == ()


def test_legacy_service_nonfinite_policy_remains_explicitly_unchanged(source):
    original = _repeatability_source(source)
    traces = {name: values.copy() for name, values in original.trial_series.items()}
    traces["E1_1"][3] = np.nan
    original = replace(original, trial_series=traces)
    # The original service median does not skip invalid peers: any nonfinite
    # difference discards the entire observation. This is NOT finite-pair LOO.
    assert angle_leave_one_out_observations(original) == ()


def test_selection_preserves_source_phase_grid_not_a_new_linspace(source):
    original = replace(
        source, arrays={**source.arrays, "phase_fraction": np.linspace(0, 1, source.time_s.size) ** 2}
    )
    analysis = make_analysis_specification(original, cohort_trial_ids=tuple(original.trial_series)[:2])
    payload = ScientificFigureService().figure_data(
        original,
        "external_angle_overlay_total",
        filters=analysis.to_filters(),
    )
    np.testing.assert_array_equal(payload["phase_percent"], 100 * original.arrays["phase_fraction"])
