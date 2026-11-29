"""Saved source warnings survive the simulation-to-app renderer boundary."""

from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from test_analysis_geometry import geometry_run  # noqa: F401
from test_analysis_repeatability_gap import profiles

from cervical_imu_lab.services.analysis_direction_warnings import (
    WARNING_COLOR,
    add_direction_notice,
    saved_direction_flags,
)
from cervical_imu_lab.services.analysis_repeatability_gap import matched_gaps
from cervical_imu_lab.services.analysis_repeatability_gap_rendering import draw_repeatability_gap
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.estimator_branches import pack_estimator_branches
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def with_flags(run, first=False):
    diagnostics = deepcopy(run.diagnostics)
    for i, row in enumerate(diagnostics["per_trial_summary"].values()):
        row["gross_direction_sign_consistent"] = first if i == 0 else True
    return replace(run, diagnostics=diagnostics)


@pytest.mark.parametrize(
    "figure_id",
    [
        "within_stratum_differences",
        "phase_angle_repeatability",
        "comparison_angle_phase",
        "comparison_angle_disagreement",
        "comparison_angle_grid",
        "comparison_chain_postures",
        "comparison_chain_grid",
    ],
)
def test_saved_flags_restore_red_marks_without_changing_science(geometry_run, figure_id, tmp_path):  # noqa: F811
    run = with_flags(geometry_run)
    analysis = make_analysis_specification(run)
    service = ScientificFigureService()
    original = deepcopy(run.arrays)
    figure, specification = prepare_preview(service, run, analysis, figure_id, Event())
    payload = deepcopy(service.figure_data(run, figure_id, filters=specification.filters))
    assert figure._direction_sign_diagnostics["primary"]["E1_1"] is False
    assert any(line.get_color() == WARNING_COLOR for ax in figure.axes for line in ax.lines)
    assert all(
        line.get_zorder() > 2 for ax in figure.axes for line in ax.lines if line.get_color() == WARNING_COLOR
    )
    notices = [t for t in figure.texts if t.get_gid() == "saved-direction-sign-notice"]
    assert len(notices) == 1 and "E1_1" in notices[0].get_text()
    figure.savefig(tmp_path / f"{figure_id}.png", dpi=90)
    # Older frozen profile format lacks flags; exact RUN still supplies them.
    assert (
        "gross_direction_sign_consistent"
        not in payload["paired_video"]["branches"]["primary"]["profiles"]["E1_1"]
    )
    restored = service.render(run, specification)
    assert restored._direction_sign_diagnostics == figure._direction_sign_diagnostics
    assert service.figure_data(run, figure_id, filters=specification.filters) == payload
    for key in original:
        np.testing.assert_array_equal(original[key], run.arrays[key])
    # Even hidden affected trials contribute to summaries, so their source notice remains.
    hidden, _ = prepare_preview(service, run, replace(analysis, visible_trial_ids=()), figure_id, Event())
    assert any("E1_1" in t.get_text() for t in hidden.texts if t.get_gid() == "saved-direction-sign-notice")
    figure.clear()
    restored.clear()
    hidden.clear()


@pytest.mark.parametrize("figure_id", ["geometry_trial_scores", "geometry_location_scores"])
def test_geometry_trial_marks_are_source_warnings_not_metric_failures(geometry_run, figure_id):  # noqa: F811
    run = with_flags(geometry_run)
    fig, _ = prepare_preview(
        ScientificFigureService(), run, make_analysis_specification(run), figure_id, Event()
    )
    assert any(line.get_color() == WARNING_COLOR for ax in fig.axes for line in ax.lines)
    assert "saved IMU check" in fig.texts[-1].get_text()
    fig.clear()


def test_flags_are_branch_and_cohort_specific_unknown_is_not_pass(geometry_run):  # noqa: F811
    failed, passed = with_flags(geometry_run), with_flags(geometry_run, True)
    run = pack_estimator_branches("causal_vqf", {"causal_vqf": failed, "offline_vqf": passed})
    analysis = make_analysis_specification(run, estimator_branch_ids=("causal_vqf", "offline_vqf"))
    flags = saved_direction_flags(run, analysis)
    assert flags["causal_vqf"]["E1_1"] is False
    assert flags["offline_vqf"]["E1_1"] is True
    subset = replace(analysis, cohort_trial_ids=("E1_2",), visible_trial_ids=("E1_2",))
    assert "E1_1" not in saved_direction_flags(run, subset)["causal_vqf"]
    assert saved_direction_flags(geometry_run)["primary"]["E1_1"] is None


@pytest.mark.parametrize(
    "figure_id",
    [
        "repeatability_signed_gap",
        "repeatability_magnitude_gap",
        "repeatability_rmse_gap",
        "repeatability_vector_gap",
    ],
)
def test_paired_gap_marks_exact_flagged_trial(figure_id):
    records, excluded = matched_gaps(profiles(), vector=figure_id == "repeatability_vector_gap")
    name = records[0]["trial_id"]
    data = {
        "branches": {"primary": {"records": records, "excluded": excluded}},
        "visible_trial_ids": [r["trial_id"] for r in records],
        "sensor_ids": [f"S{i}" for i in range(8, 0, -1)],
        "_direction_sign_flags": {"primary": {name: False}},
    }
    before = deepcopy(data)
    fig = draw_repeatability_gap(Figure(), figure_id, data)
    lines = [
        line for ax in fig.axes for line in ax.lines if line.get_gid() == f"repeatability-gap-trial:{name}"
    ]
    assert lines and all(line.get_color() == WARNING_COLOR for line in lines)
    assert data == before
    fig.clear()


def test_notice_reserves_space_without_changing_axes_or_hiding_status(monkeypatch):
    # Optional printed-notice policy still works; default hidden policy has its own tests.
    monkeypatch.setattr(
        'cervical_imu_lab.services.figure_presentation.SHOW_FIGURE_FOOTNOTES', True
    )
    fig = Figure(figsize=(10, 6))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot([0, 1], [4, 7])
    fig.text(0.1, 0.05, "Existing footnote")
    fig.legend([ax.lines[0]], ["Existing legend"], loc="upper center")
    before = ax.get_position().frozen()
    old_height = fig.get_figheight()
    limits = ax.get_xlim(), ax.get_ylim()
    add_direction_notice(fig, {"primary": {"E1_1": False, "E1_2": None}})
    after = ax.get_position()
    assert after.height * fig.get_figheight() == pytest.approx(before.height * old_height)
    assert (ax.get_xlim(), ax.get_ylim()) == limits
    fig.canvas.draw()
    render = fig.canvas.get_renderer()
    assert fig.texts[-1].get_window_extent(render).y1 < fig.texts[0].get_window_extent(render).y0
    assert "not a pass" in fig.texts[-1].get_text()
    clean = Figure()
    add_direction_notice(clean, {"primary": {"E1_1": True}})
    assert not clean.texts
