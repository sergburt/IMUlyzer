"""Reviewed movement direction is not a numerical sign-test override."""

import json
from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from test_analysis_geometry import geometry_run  # noqa: F401

from cervical_imu_lab.services.analysis_comparison_rendering import draw_comparison
from cervical_imu_lab.services.analysis_direction_warnings import (
    WARNING_COLOR, direction_reviews, presentation_direction_flags, saved_direction_flags,
)
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.estimator_branches import pack_estimator_branches
from cervical_imu_lab.services.figure_typography import apply_figure_typography
from cervical_imu_lab.services.generated_figure_artifact import prepare_artifact
from cervical_imu_lab.services.paired_boxplot_rendering import draw_paired
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview

SOURCE = "5f4f6dbeb3bd1c9ff3b8ff5dc19a155ef4b97ccf10f6f4d455858dfc2c8ee92e"


@pytest.fixture
def reviewed_run(geometry_run):  # noqa: F811
    run = geometry_run
    rename = lambda name: "E3_5" if name == "E1_1" else name
    summaries = {rename(name): {**row, "gross_direction_sign_consistent": True}
                 for name, row in run.diagnostics["per_trial_summary"].items()}
    summaries["E3_5"].update(direction="extension_to_flexion", series="E3",
                             source_sha256=SOURCE, gross_direction_sign_consistent=False)
    # Same-series peer permits repeatability figures without excluding E3_5.
    summaries["E1_2"]["series"] = "E3"
    return replace(run, trial_series={rename(name): np.linspace(0, 7 if name == "E1_1" else -25, len(v))
                                     for name, v in run.trial_series.items()},
                   arrays={key.replace("::E1_1", "::E3_5"): v.copy() for key, v in run.arrays.items()},
                   diagnostics={**run.diagnostics, "per_trial_summary": summaries})


@pytest.mark.parametrize("figure_id", [
    "comparison_angle_phase", "comparison_angle_disagreement", "comparison_angle_grid",
    "comparison_chain_postures", "comparison_chain_grid", "endpoint_angle_combined",
    "external_angle_overlay_total", "trajectory_flexion", "geometry_trial_scores",
    "within_stratum_differences", "phase_angle_repeatability", "trial_angle_rmse",
])
def test_review_changes_style_only_across_figures(reviewed_run, figure_id):
    service = ScientificFigureService()
    run = reviewed_run
    diagnostics = deepcopy(run.diagnostics)
    fig, spec = prepare_preview(service, run, make_analysis_specification(run), figure_id, Event())
    assert fig._direction_sign_diagnostics["primary"]["E3_5"] is False
    assert fig._direction_reviews["primary"]["E3_5"]["confirmed_direction"] == "flexion"
    assert not any(line.get_color() == WARNING_COLOR for ax in fig.axes for line in ax.lines)
    assert not any("E3_5" in t.get_text() for t in fig.texts if t.get_gid() == "saved-direction-sign-notice")
    assert run.diagnostics == diagnostics
    assert run.trial_series["E3_5"][-1] == 7
    assert "E3_5" in make_analysis_specification(run).cohort_trial_ids
    # Render-only review must not change frozen numerical payload identity.
    data = service.figure_data(run, figure_id, filters=spec.filters)
    from cervical_imu_lab.services.scientific_identity import _canonical_sha256
    assert _canonical_sha256(data) == spec.figure_data_sha256
    fig.clear()


def test_review_is_source_direction_and_branch_scoped(reviewed_run):
    run = reviewed_run
    assert saved_direction_flags(run, corrected=True)["primary"]["E3_5"] is False
    assert presentation_direction_flags(run, corrected=True)["primary"]["E3_5"] is None
    for changes in ({"source_sha256": "a" * 64}, {"source_sha256": None},
                    {"direction": "flexion_to_extension"}):
        summaries = deepcopy(run.diagnostics["per_trial_summary"])
        summaries["E3_5"].update(changes)
        other = replace(run, diagnostics={**run.diagnostics, "per_trial_summary": summaries})
        assert not direction_reviews(other)["primary"]
        assert presentation_direction_flags(other, corrected=True)["primary"]["E3_5"] is False
    combined = pack_estimator_branches("causal_vqf", {"causal_vqf": run, "offline_vqf": run})
    selected = make_analysis_specification(combined, estimator_branch_ids=("offline_vqf",))
    assert set(direction_reviews(combined, selected)) == {"offline_vqf"}
    assert presentation_direction_flags(combined, selected, corrected=True)["offline_vqf"]["E3_5"] is None
    # A different failed trial still gets a mark.
    traces = dict(run.trial_series, E1_2=np.linspace(0, 30, len(run.time_s)))
    other = replace(run, trial_series=traces)
    assert presentation_direction_flags(other, corrected=True)["primary"]["E1_2"] is False


@pytest.mark.parametrize("warn", [False, True])
def test_warning_legend_only_when_a_warning_is_drawn(warn):
    row = {"trial_id": "E1_1", "series": "E1", "movement": "flexion", "endpoint_deg": 7.,
           "gross_direction_sign_consistent": False if warn else None}
    data = {"observations": [row],
            "paired_video": {"branches": {"primary": {"endpoint": []}}}}
    fig = draw_paired(Figure(), "endpoint_angle_combined", data)
    labels = [t.get_text() for legend in fig.legends for t in legend.get_texts()]
    assert ("Direction-sign warning retained" in labels) is warn


def test_review_audit_in_export_not_in_numeric_data(reviewed_run):
    fig, spec = prepare_preview(ScientificFigureService(), reviewed_run,
        make_analysis_specification(reviewed_run), "comparison_angle_phase", Event())
    # Avoid expensive raster work in this serialization unit test.
    fig.savefig = lambda stream, **kwargs: stream.write(b"test artwork")
    state, data = {"test_selection": True}, {"test_data": [1, 2]}
    artifact = prepare_artifact(spec.figure_id, fig, {}, data, None, state, Event())
    files = dict(artifact.files)
    review = json.loads(files["selection.json"])["direction_presentation"]
    assert review["numerical_sign_diagnostics"]["primary"]["E3_5"] is False
    assert review["reviews"]["primary"]["E3_5"]["source_sha256"] == SOURCE
    assert json.loads(files["data.json"]) == data
    assert state == {"test_selection": True}


@pytest.mark.parametrize("grid", [False, True])
def test_chain_panels_have_compact_physical_gaps_and_equal_scale(grid, tmp_path):
    points = np.column_stack([np.linspace(0, 70, 8), np.linspace(0, 120, 8)])
    profiles = {}
    for series, count in (("E1", 7), ("E2", 7), ("E3", 8)):
        for i in range(count):
            profiles[f"{series}_{i+1}"] = {"series": series,
                "direction": "flexion" if i % 2 == 0 else "extension",
                "imu_ends": [points, points + [15, -10]],
                "video_ends": [points, points + [20, -8]]}
    payload = {"cohort_trial_ids": list(profiles), "branches": {"primary": {"profiles": profiles}}}
    figure_id = "comparison_chain_grid" if grid else "comparison_chain_postures"
    fig = Figure()
    FigureCanvasAgg(fig)
    draw_comparison(fig, figure_id, {"paired_video": payload, "visible_trial_ids": list(profiles)})
    apply_figure_typography(fig)
    fig.canvas.draw()
    width, height = fig.get_size_inches()
    a, b = [ax.get_position() for ax in fig.axes[:2]]
    assert (b.x0 - a.x1) * width == pytest.approx(.65 if grid else .9)
    assert a.width * width == pytest.approx(a.height * height)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        delta = ax.transData.transform([[0, 0], [1, 0], [0, 1]])
        assert np.linalg.norm(delta[1] - delta[0]) == pytest.approx(np.linalg.norm(delta[2] - delta[0]))
    fig.savefig(tmp_path / f"{figure_id}.png", dpi=110)
