"""Frozen scientific comparisons and opt-in legacy catalogue regression checks."""

import json
from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from test_analysis_workspace import source, workspace  # noqa: F401
from test_paired_video_boxplots import inputs

from cervical_imu_lab.services.analysis_catalogue import DEFAULT_FIGURES, FIGURE_HOMES, NEW_FIGURES
from cervical_imu_lab.services.analysis_comparison_data import paired_difference, summarize, validate_profiles
from cervical_imu_lab.services.paired_video_boxplots import FILTER_KEY, build_video_payload
from cervical_imu_lab.services.preview_snapshot import PreviewCache
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


@pytest.mark.parametrize("figure_id", NEW_FIGURES)
def test_new_renderers_frozen_roundtrip(figure_id, tmp_path):
    run, analysis, bindings = inputs()
    service = ScientificFigureService()
    fig, spec = prepare_preview(service, run, analysis, figure_id, Event(), video_bindings=bindings)
    payload = json.loads(spec.filters[FILTER_KEY])
    validate_profiles(payload, analysis)
    assert payload["profiles_schema"] == 1
    assert not spec.scientific_contract_verified
    restored = service.render(run, spec)
    assert len(restored.axes) == len(fig.axes)
    restored.savefig(tmp_path / (figure_id + ".png"), dpi=75)
    assert any("Missing observations" in t.get_text() for t in restored.texts)
    fig.clear()
    restored.clear()


def test_profiles_native_agreement_and_missing_not_zero():
    run, analysis, bindings = inputs()
    before = deepcopy(run.arrays)
    payload = build_video_payload(run, analysis, bindings, Event(), include_profiles=True)
    row = payload["branches"]["primary"]["profiles"]["E1_1"]
    np.testing.assert_allclose(row["imu_ends"], row["video_ends"], atol=1e-9)
    np.testing.assert_allclose(paired_difference(row, "displacement"), 0, atol=1e-9)
    for key in before:
        np.testing.assert_array_equal(before[key], run.arrays[key])
    missing = build_video_payload(
        run, replace(analysis, video_sources_sha256=""), {}, Event(), include_profiles=True
    )
    row = missing["branches"]["primary"]["profiles"]["E1_1"]
    assert np.isnan(np.asarray(row["video_displacement"], float)).all()
    assert np.isfinite(np.asarray(row["imu_displacement"], float)).all()
    assert np.isnan(paired_difference(row, "displacement")).all()


def test_pair_before_median_not_difference_of_medians():
    imu = np.array([[0.0, 0.0], [10.0, 10.0], [11.0, 11.0]])
    video = np.array([[0.0, 0.0], [1.0, 1.0], [100.0, 100.0]])
    actual = summarize(imu - video)[1]
    np.testing.assert_array_equal(actual, [0.0, 0.0])
    assert not np.array_equal(actual, summarize(imu)[1] - summarize(video)[1])


def test_fourth_selector_defaults_and_roundtrip(workspace, source):  # noqa: F811
    workspace.register_result(source, select=True)
    assert set(workspace.figure_selector.checked_data()) == DEFAULT_FIGURES
    assert workspace.figure_selector.count() == sum(map(len, FIGURE_HOMES.values()))
    assert len(DEFAULT_FIGURES) == 40
    for home, figures in FIGURE_HOMES.items():
        workspace.open_view(home)
        shown = tuple(workspace.figure_combo.itemData(i) for i in range(workspace.figure_combo.count()))
        assert shown == tuple(f for f in figures if f in DEFAULT_FIGURES)
    workspace.figure_selector.set_all_checked(False)
    assert workspace.figure_combo.count() == 0
    # Global generation also checks Methods-backed S1–S4, even with standard figures disabled.
    assert workspace.generate_all_figures()
    assert not workspace.start_scientific_preview()
    state = json.loads(json.dumps(workspace.capture_state()))
    workspace.figure_selector.set_all_checked(True)
    workspace.restore_state(state, {source.run_id: source})
    assert workspace.figure_selector.checked_data() == ()
    assert workspace._preview_future is None


def test_batch_only_checked_and_toggle_does_not_change_cohort(workspace, source, monkeypatch):  # noqa: F811
    from concurrent.futures import Future

    from cervical_imu_lab.ui import analysis_preview_job

    workspace.register_result(source, select=True)
    cohort = workspace.current_specification()
    captured = []

    class Executor:
        def submit(self, function, service, result, requests, *args):
            captured.extend(requests)
            return Future()

    monkeypatch.setattr(analysis_preview_job, "EXECUTOR", Executor())
    assert workspace.generate_all_figures()
    assert {f for _, f in captured} == DEFAULT_FIGURES
    assert workspace.current_specification() == cohort
    workspace._preview_future = None
    workspace._preview_poll.stop()


def test_new_figures_share_prepared_profiles(monkeypatch):
    import cervical_imu_lab.services.paired_video_boxplots as module

    original = module.build_video_payload
    calls = []

    def build(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "build_video_payload", build)
    run, analysis, bindings = inputs()
    service, cache = ScientificFigureService(), PreviewCache()
    for figure_id in (
        "comparison_angle_phase",
        "comparison_chain_postures",
        "comparison_displacement_phase",
        "endpoint_angle_combined",
        "sensor_displacement_combined",
    ):
        fig, _ = prepare_preview(
            service, run, analysis, figure_id, Event(), cache=cache, video_bindings=bindings
        )
        fig.clear()
    assert calls == [1]


def test_phase_resampling_does_not_bridge_missing_data():
    from cervical_imu_lab.services.paired_video_boxplots import _phase_trace

    time = np.arange(7, dtype=float)
    values = np.array([0.0, 1.0, np.nan, np.nan, 4.0, 5.0, 6.0])
    got = _phase_trace(time, values, 13, False)
    assert np.isnan(got[3:8]).all()
    np.testing.assert_allclose(_phase_trace(time, values, 13, True), got[::-1], equal_nan=True)


def test_spatial_phase_is_chronological_even_for_extension():
    from cervical_imu_lab.services.analysis_comparison_data import add_positions

    row = {"imu_angle": [0.0] * 5, "direction": "extension"}
    points = np.zeros((3, 8, 2))
    points[1, :, 0], points[2, :, 0] = 2, 8
    add_positions(row, "imu", [0, 1, 2], points)
    np.testing.assert_array_equal(np.asarray(row["imu_displacement"])[:, 0], [0, 1, 2, 5, 8])


def test_visibility_does_not_change_comparison_medians():
    run, analysis, bindings = inputs()
    service = ScientificFigureService()
    cache = PreviewCache()
    first, _ = prepare_preview(
        service, run, analysis, "comparison_angle_phase", Event(), cache=cache, video_bindings=bindings
    )
    hidden = replace(analysis, visible_trial_ids=())
    second, _ = prepare_preview(
        service, run, hidden, "comparison_angle_phase", Event(), cache=cache, video_bindings=bindings
    )
    for a, b in zip(first.axes, second.axes, strict=True):
        med_a = [line.get_ydata() for line in a.lines if line.get_linewidth() == 2]
        med_b = [line.get_ydata() for line in b.lines if line.get_linewidth() == 2]
        np.testing.assert_allclose(med_a, med_b, equal_nan=True)
    first.clear()
    second.clear()


def test_profiles_revision_and_shape_guard():
    run, analysis, bindings = inputs()
    payload = build_video_payload(run, analysis, bindings, Event(), include_profiles=True)
    payload["branches"]["primary"]["profiles"]["E1_1"]["video_ends"] = []
    with pytest.raises(ValueError, match="array"):
        validate_profiles(payload, analysis)


def test_only_angle_disagreement_uses_chronological_extension_phase():
    from matplotlib.figure import Figure

    from cervical_imu_lab.services.analysis_comparison_rendering import draw_comparison

    profiles = {
        "E1_1": {"series": "E1", "direction": "flexion",
                 "imu_angle": [2, 6, 12, 20], "video_angle": [1, 4, 8, 10]},
        "E1_2": {"series": "E1", "direction": "extension",
                 "imu_angle": [20, 12, 6, 3], "video_angle": [8, None, 4, 1]},
    }
    data = {"paired_video": {"cohort_trial_ids": list(profiles),
                             "branches": {"primary": {"profiles": profiles}}},
            "visible_trial_ids": list(profiles)}
    before = deepcopy(data)
    figure = Figure()
    draw_comparison(figure, "comparison_angle_disagreement", data)
    np.testing.assert_allclose(figure.axes[0].lines[0].get_ydata(), [1, 2, 4, 10])
    np.testing.assert_allclose(figure.axes[1].lines[0].get_ydata(), [2, 2, np.nan, 12])
    np.testing.assert_allclose(figure.axes[1].lines[1].get_ydata(), [2, 2, np.nan, 12])
    assert all(ax.get_xlabel() == "Chronological movement phase (%)" for ax in figure.axes)
    assert any("0% recorded start; 100% recorded end" in t.get_text() for t in figure.texts)
    assert data == before  # Shared source profiles must remain unchanged.
    overlay = Figure()
    draw_comparison(overlay, "comparison_angle_phase", data)
    np.testing.assert_allclose(overlay.axes[1].lines[0].get_ydata(), [20, 12, 6, 3])
    assert overlay.axes[1].get_xlabel() == "Normalized extension-to-flexion phase (%)"
    figure.clear()
    overlay.clear()
