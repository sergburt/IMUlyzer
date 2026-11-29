"""Processing selects retained per-trial evidence, never the last active curve."""

from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import Qt
from test_estimator_branch_contract import _branch

from cervical_imu_lab.services import DemoWorkbenchAdapter, PlaybackClock
from cervical_imu_lab.services.estimator_branches import pack_estimator_branches
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.ui.session_widget_state import capture_controls, restore_controls
from cervical_imu_lab.ui.tabs import AlgorithmLabTab


def _saved_branch(method, scale):
    base = _branch(method)
    arrays = dict(base.arrays)
    for trial, time in (("E1_1", [0, .1, .3, 1, 2]), ("E1_2", [0, .2, 3, 5])):
        time = np.asarray(time, dtype=float)
        points = np.zeros((len(time), 2, 3))
        points[:, 1, 0] = scale * (time + (10 if trial == "E1_2" else 0))
        points[:, 1, 1] = 20
        baseline = points.copy()
        baseline[:, 1, 0] += 2
        arrays.update({
            f"trial_native_time::{trial}": time,
            f"trial_native_positions_mm::{trial}": points,
            f"trial_native_baseline_positions_mm::{trial}": baseline,
            f"trial_native_external_angle::{trial}": time * scale,
        })
    return replace(base, arrays=arrays, source_hashes={"E1_1": "a" * 64, "E1_2": "b" * 64})


@pytest.fixture
def display(qtbot, tmp_path, monkeypatch):
    adapter = DemoWorkbenchAdapter()
    tab = AlgorithmLabTab(adapter.parameter_specs(), adapter.trial_records(), PlaybackClock(), tmp_path)
    qtbot.addWidget(tab)
    chains, traces = [], []
    monkeypatch.setattr(tab.chain_plot, "set_chains", lambda values: chains.__setitem__(slice(None), values))
    monkeypatch.setattr(tab.signal_plot, "set_series", lambda values: traces.__setitem__(slice(None), values))
    branches = {
        "causal_vqf": _saved_branch("vqf", 1),
        "offline_vqf": _saved_branch("offline_vqf", 2),
        "complementary": _saved_branch("fallback", 3),
        "gyro_only": _saved_branch("gyro_only", 4),
    }
    result = pack_estimator_branches("causal_vqf", branches)
    tab.set_result(result)
    return tab, result, branches, chains, traces


def test_trial_change_updates_every_estimator_baseline_clock_and_signals(display):
    tab, result, branches, chains, traces = display
    digest = run_result_semantic_sha256(result)
    events = []
    tab.previewRequested.connect(lambda: events.append("compute"))
    tab.set_active_trial("E1_2")
    assert len(chains) == 5
    assert tab.clock.maximum == 5 and tab.clock.time == 0
    for index, key in enumerate(branches):
        curve_index = 0 if index == 0 else index + 1
        np.testing.assert_array_equal(
            chains[curve_index].points, branches[key].arrays["trial_native_positions_mm::E1_2"][0])
    np.testing.assert_array_equal(chains[1].points,
                                  branches["causal_vqf"].arrays["trial_native_baseline_positions_mm::E1_2"][0])
    assert "E1_2" in traces[0].name
    np.testing.assert_array_equal(traces[0].x, [0, .2, 3, 5])
    assert tab.trial_availability.isHidden()
    # Native sampling, not a uniform frame index; no stale E1_1 positions.
    tab.clock.seek(.21)
    np.testing.assert_array_equal(chains[0].points,
                                  branches["causal_vqf"].arrays["trial_native_positions_mm::E1_2"][2])
    tab.set_active_trial("E1_1")
    assert tab.clock.maximum == 2
    assert events == []
    assert tab.result is result and run_result_semantic_sha256(result) == digest


def test_uncalculated_trial_clears_all_old_curves_and_traces(display):
    tab, _, _, chains, traces = display
    tab.set_active_trial("E1_3")
    assert chains == traces == []
    assert tab.mode_badge.text() == "NOT AVAILABLE"
    assert "Preview or Commit full run" in tab.trial_availability.text()
    assert tab.chain_plot.chain_view_range is None
    assert tab.signal_plot._cursor_value is None
    assert tab._selected_chain_sequence("branch:causal_vqf:robust")[0] is None
    tab.set_active_trial("E1_2")
    assert len(chains) == 5


def test_sensor_names_use_trial_order_on_only_first_visible_trajectory(display):
    tab, _, branches, chains, _ = display
    for key, branch in branches.items():
        branches[key] = replace(branch, diagnostics={
            **branch.diagnostics, "per_trial_sensor_ids": {"E1_2": ["S8", "S7"]}})
    tab.set_result(pack_estimator_branches("causal_vqf", branches))
    tab.set_active_trial("E1_2")
    tab.show_sensor_names.setChecked(True)
    assert chains[0].sensor_names == ("S8", "S7")
    assert all(not chain.sensor_names for chain in chains[1:])
    tab.show_sensor_names.setChecked(False)
    assert all(not chain.sensor_names for chain in chains)


def test_missing_secondary_never_reuses_its_other_trial(display):
    tab, _, branches, chains, _ = display
    gyro = branches["gyro_only"]
    branches["gyro_only"] = replace(gyro, arrays={key: value for key, value in gyro.arrays.items()
                                                  if not key.endswith("::E1_2")})
    tab.set_result(pack_estimator_branches("causal_vqf", branches))
    tab.set_active_trial("E1_2")
    assert len(chains) == 4
    assert "Gyro-only" in tab.trial_availability.text()
    assert "not available" in tab.trial_availability.text()


def test_multiselect_is_scoped_to_parent_run_and_discrete_branch_uses_selected_trial(display):
    tab, result, branches, chains, _ = display
    saved = replace(branches["offline_vqf"], run_id="SAVED-OTHER")
    tab.set_runs((saved,))
    assert tab.trajectories.findData(saved.run_id) == -1
    chosen = ("branch:offline_vqf:robust", "branch:gyro_only:discrete")
    for row in range(tab.trajectories.count()):
        tab.trajectories.model().item(row).setCheckState(
            Qt.CheckState.Checked if tab.trajectories.itemData(row) in chosen else Qt.CheckState.Unchecked)
    tab.set_active_trial("E1_2")
    np.testing.assert_array_equal(chains[0].points, saved.arrays["trial_native_positions_mm::E1_2"][0])
    np.testing.assert_array_equal(chains[1].points,
                                  branches["gyro_only"].arrays["trial_native_baseline_positions_mm::E1_2"][0])
    assert tab.result is result


def test_old_result_without_retained_trial_data_is_explicitly_unavailable(display):
    tab, _, _, chains, _ = display
    old = _branch()
    tab.set_result(old)
    assert chains
    tab.set_active_trial("E1_2")
    assert not chains
    tab.set_active_trial("E1_1")
    assert chains


def test_restored_trial_selection_refreshes_without_changing_result(display):
    tab, result, _, chains, traces = display
    tab.set_active_trial("E1_2")
    state = capture_controls(tab)
    tab.set_active_trial("E1_1")
    restore_controls(tab, state)  # Restore blocks signals; the workspace explicitly refreshes afterward.
    tab._refresh_trial_display()
    assert tab.clock.maximum == 5
    assert "E1_2" in traces[0].name and chains[0].points[1, 0] == 10
    assert tab.result is result


def test_legacy_ab_selection_migrates_without_creating_run_aliases(display):
    tab, result, _, chains, _ = display
    old_state = {
        "run_a": {"kind": "combo", "data": "__current__"},
        "run_b": {"kind": "combo", "data": "branch:gyro_only:discrete"},
        "show_estimator_overlays": {"kind": "checked", "value": False},
    }
    digest = run_result_semantic_sha256(result)
    assert restore_controls(tab, old_state) == []
    tab._refresh_trial_display()
    assert tab.trajectories.checked_data() == ("branch:causal_vqf:robust", "branch:gyro_only:discrete")
    assert len(chains) == 2
    assert run_result_semantic_sha256(result) == digest
    assert old_state["run_a"]["data"] == "__current__"


def test_legacy_branch_aliases_do_not_consume_run_numbers(qtbot):
    from cervical_imu_lab.ui.run_selector import RunNames, RunSelector

    names = RunNames()
    saved = {"RUN-20260913-parent": "RUN-20260913-4",
             "branch:gyro_only:discrete": "RUN-20260913-32"}
    names.restore(saved)
    assert names.label("RUN-20260913-parent") == "RUN-20260913-4"
    assert names.label("RUN-20260913-next") == "RUN-20260913-5"
    assert "branch:gyro_only:discrete" in saved  # No in-place changes to historical state.
    selector = RunSelector()
    qtbot.addWidget(selector)
    selector.bind_names(names)
    selector.addItem("Gyro-only · Discrete baseline", "branch:gyro_only:discrete")
    assert selector.itemText(0) == "Gyro-only · Discrete baseline"
    assert "branch:gyro_only:discrete" not in names.names


def test_displayed_calibration_source_is_per_trial_saved_evidence_not_current_controls(display):
    tab, result, _, _, _ = display
    evidence = {
        "E1_1": {"calibration_window_s": [.1, .6],
                 "calibration_diagnostics": {"selection_mode": "reviewed_explicit"}},
        "E1_2": {"calibration_window_s": [1, 1.5],
                 "calibration_diagnostics": {"selection_mode": "automatic"}},
    }
    saved = replace(result, context={**result.context, "trial_processing_evidence": evidence})
    tab.set_result(saved)
    tab.set_calibration_context({"request": "reviewed_window", "window_s": [2, 2.5]})
    label = tab.calibration_source.text()
    assert "Next processing:" in label and "2–2.5" in label
    assert "Displayed result: reviewed explicit · 0.100–0.600" in label
    tab.set_active_trial("E1_2")
    assert "Displayed result: automatic · 1.000–1.500" in tab.calibration_source.text()
    assert "b" * 64 in tab.calibration_source.toolTip()


def test_missing_frames_are_not_drawn_as_valid_curves(display):
    tab, _, branches, chains, _ = display
    primary = branches["causal_vqf"]
    arrays = {key: value.copy() for key, value in primary.arrays.items()}
    arrays["trial_native_positions_mm::E1_2"][2] = np.nan
    arrays["trial_native_baseline_positions_mm::E1_2"][2] = np.nan
    branches["causal_vqf"] = replace(primary, arrays=arrays)
    tab.set_result(pack_estimator_branches("causal_vqf", branches))
    tab.set_active_trial("E1_2")
    tab.clock.seek(.21)
    assert len(chains) == 3
    assert "Causal VQF · Robust spatial — not available" in tab.trial_availability.text()


def test_recorded_two_trial_run_switches_without_recomputation(qtbot, tmp_path):
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication

    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
    from cervical_imu_lab.services import RunMode, RunRequest
    from cervical_imu_lab.ui.style import workbench_stylesheet

    font = Path("C:/Windows/Fonts/segoeui.ttf")
    if font.exists():
        QFontDatabase.addApplicationFont(str(font))
        QApplication.instance().setFont(QFont("Segoe UI", 9))
    root = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(root.parent, app_root=root)
    parameters = {spec.key: spec.default for spec in adapter.parameter_specs()}
    parameters.update(compute_uncertainty=False, preview_phase_samples=101)
    selected = ["causal_vqf", "offline_vqf", "complementary", "gyro_only"]
    from cervical_imu_lab.services.calibration_review import CalibrationReview, CalibrationScope, core_context

    contexts = {}
    for trial, window in (("E1_1", (0.0, .5)), ("E1_2", (.01, .5))):
        raw = adapter.inspect_calibration_input(trial)
        native_time = raw["native_time_s"]
        review = CalibrationReview(CalibrationScope("test", trial, raw["source_sha256"]),
                                   window_s=window, request="reviewed_window",
                                   native_time_origin_s=float(native_time[0]))
        contexts[trial] = core_context(review, active_scope=review.scope,
                                       native_bounds_s=(native_time[0], native_time[-1]))
    request = RunRequest(9150, RunMode.COMMITTED, parameters, ("E1_1", "E1_2"), "E1_1",
                         context={"processing_estimators": {"selected": selected, "primary": "causal_vqf"},
                                  "calibration": contexts["E1_1"], "calibration_by_trial": contexts})
    from cervical_imu_lab.services.processing_geometry import capture_geometry

    # A multi-trial workbook RUN keeps its frozen source across all branches.
    geometry = adapter.get_geometry_provider()
    request = replace(request, context={**request.context, "processing_geometry": capture_geometry(geometry)})
    result = adapter.compute(request, Event(), lambda *_: None)
    digest = run_result_semantic_sha256(result)
    from cervical_imu_lab.services.estimator_branches import iter_estimator_branches

    children = iter_estimator_branches(result)
    assert len(children) == 4 and {child.run_id for child in children.values()} == {result.run_id}
    for child in children.values():
        assert child.diagnostics["model_source"] == "workbook"
        assert child.source_hashes["initial_coordinates.xlsx"] == geometry.get_geometry().source_sha256
        assert child.parameters["compute_uncertainty"] is True
        for trial in contexts:
            evidence = child.context["trial_processing_evidence"][trial]
            assert evidence["calibration_diagnostics"]["selection_mode"] == "reviewed_explicit"
            actual = evidence["calibration_window_native_s"]
            requested = contexts[trial]["window_s"]
            assert requested[0] <= actual[0] <= actual[1] <= requested[1]
            prefix = f"trial_native_signal::{trial}::"
            signals = {key[len(prefix):]: value for key, value in child.arrays.items()
                       if key.startswith(prefix)}
            assert set(signals) == set(child.signal_series)
            assert len(signals) == 4
            assert all(len(value) == len(child.arrays[f"trial_native_time::{trial}"])
                       for value in signals.values())
    from cervical_imu_lab.services.run_result_bundle import export_run_result_bundle, load_run_result_bundle

    cold_result = load_run_result_bundle(export_run_result_bundle(result, tmp_path / "complete-run.zip"))
    assert run_result_semantic_sha256(cold_result) == digest
    assert cold_result.context["processing_geometry"]["snapshot_sha256"] == (
        request.context["processing_geometry"]["snapshot_sha256"])
    tab = AlgorithmLabTab(adapter.parameter_specs(), adapter.trial_records(), PlaybackClock(), tmp_path)
    qtbot.addWidget(tab)
    tab.set_result(result)
    captured_signals = []
    original_set_series = tab.signal_plot.set_series

    def capture_signals(series):
        captured_signals[:] = series
        original_set_series(series)

    tab.signal_plot.set_series = capture_signals
    tab.set_active_trial("E1_2")
    assert len(captured_signals) == 4
    tab.show_sensor_names.setChecked(True)
    tab.clock.seek(tab.clock.maximum)
    points, _ = tab._selected_chain("branch:causal_vqf:robust", 1)
    np.testing.assert_allclose(points, result.arrays["trial_native_positions_mm::E1_2"][-1])
    points, _ = tab._selected_chain("branch:causal_vqf:discrete", 1)
    np.testing.assert_allclose(points, result.arrays["trial_native_baseline_positions_mm::E1_2"][-1])
    assert tab.clock.maximum == result.arrays["trial_native_time::E1_2"][-1]
    assert run_result_semantic_sha256(result) == digest
    for row in range(tab.estimator_controls.selected.count()):
        item = tab.estimator_controls.selected.model().item(row)
        item.setCheckState(Qt.CheckState.Checked)
    tab.estimator_controls.selected._update_summary()
    tab.setStyleSheet(workbench_stylesheet())
    tab.resize(1535, 900)
    tab.show()
    QApplication.instance().processEvents()
    assert tab.width() == 1535
    row = tab.layout().itemAt(0).layout()
    assert tab.estimator_controls.geometry().center().y() == tab.auto_preview.geometry().center().y()
    assert row.itemAt(6).widget().geometry().right() < tab.width()
    image_path = tmp_path / "trial-switch.png"
    assert tab.grab().save(str(image_path))
    print(f"Trial-switch preview: {image_path}")
