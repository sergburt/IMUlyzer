"""Independent timing arithmetic, exact-source isolation and durable UI results."""

import json
from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from test_publications2_core import dataset_fixture, saved_run

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services import timing_sensitivity as service


def generated(missing=False, offsets=(-50, 0, 50), **kwargs):
    run = saved_run()
    binding = {"dataset": dataset_fixture(missing=missing),
               "alignment": run.context["trial_video_alignments"]["E1_1"]}
    return service.generate(run, {"E1_1": binding}, offsets=offsets, **kwargs)


def test_zero_offset_matches_saved_native_reference_and_source_unchanged():
    run = saved_run()
    binding = {"dataset": dataset_fixture(), "alignment": run.context["trial_video_alignments"]["E1_1"]}
    before = deepcopy(binding)
    arrays = {k: v.copy() for k, v in run.arrays.items()}
    result = service.generate(run, {"E1_1": binding})
    row = result["trials"]["E1_1"]
    zero = result["offsets_ms"].index(0)
    assert row["status"] == "Completed", row
    for metric in service.METRICS:
        assert row["metrics"][metric][zero] == pytest.approx(0, abs=1e-10)
        assert row["metrics"][metric][0] > 0
    assert before == binding
    for k, v in arrays.items():
        np.testing.assert_array_equal(run.arrays[k], v)
    assert service.validate_result(json.loads(json.dumps(result))) == result


def test_positive_shift_samples_video_later_independent_numeric_check():
    result = generated(offsets=(-100, 0, 100))
    row = result["trials"]["E1_1"]
    # Fixture's S1 moves 2 mm per 0.1 s; all six other non-base holders stay still.
    expected = np.sqrt(4 / 7)
    np.testing.assert_allclose(row["metrics"]["position_rmse_mm"], [expected, 0, expected], atol=1e-10)
    assert row["coverage"]["position_common_pairs"] == 21


def test_common_support_prevents_dropout_improvement_and_excludes_s8():
    imu = np.zeros((4, 8, 2))
    imu[:, :, 1] = np.arange(8)
    video = np.repeat(imu[None], 3, axis=0)
    video[:, :, 1:, 0] += 2
    video[0, 1, 3] = np.nan
    video[:, :, 0] = imu[:, 0]  # fixed base excluded, never dilutes RMS
    metrics, coverage = service.score_sweep(imu, video)
    assert coverage["position_common_pairs"] == 27
    np.testing.assert_allclose(metrics["position_rmse_mm"], [2, 2, 2])
    assert coverage["position_available_pairs"] == [27, 28, 28]


def test_no_extrapolation_and_gap_support_is_not_zero():
    result = generated(offsets=(-200, 0, 200))
    row = result["trials"]["E1_1"]
    assert row["coverage"]["angle_common_samples"] == 1
    missing = generated(missing=True)
    row = missing["trials"]["E1_1"]
    assert row["metrics"]["angle_rmse_deg"] == [None, None, None]
    assert row["coverage"]["angle_common_samples"] == 0


def test_missing_binding_and_changed_alignment_fail_closed():
    run = saved_run()
    result = service.generate(run, {})
    assert result["trials"]["E1_1"]["status"] == "Unavailable"
    binding = {"dataset": dataset_fixture(), "alignment": deepcopy(run.context["trial_video_alignments"]["E1_1"])}
    binding["alignment"]["segment_start_s"] += .02
    result = service.generate(run, {"E1_1": binding})
    assert "timing differs" in result["trials"]["E1_1"]["reason"]


def test_unverified_scale_retains_angle_only():
    run, dataset = saved_run(), dataset_fixture()
    dataset["initial_geometry"]["metadata"]["profile"]["dimensions_verified"] = False
    dataset["dataset_sha256"] = hash_object({k: v for k, v in dataset.items() if k != "dataset_sha256"})
    result = service.generate(run, {"E1_1": {"dataset": dataset, "alignment": run.context["trial_video_alignments"]["E1_1"]}})
    row = result["trials"]["E1_1"]
    assert all(v is None for v in row["metrics"]["position_rmse_mm"])
    assert all(v is not None for v in row["metrics"]["angle_rmse_deg"])


def test_cancellation_and_input_grid_bounds():
    event = Event()
    event.set()
    with pytest.raises(CancelledError):
        generated(cancel=event)
    for radius, step in ((100, 0), (100, 30), (2001, 1), (100, 1)):
        with pytest.raises(ValueError):
            service.offsets_ms(radius, step)
    np.testing.assert_array_equal(service.offsets_ms(100, 50), [-100, -50, 0, 50, 100])


def test_history_identity_and_render_export(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.ui.timing_sensitivity import TimingSensitivityPanel
    result = generated()
    panel = TimingSensitivityPanel()
    qtbot.addWidget(panel)
    state = {"schema": 1, "results": [result], "selected": 0}
    monkeypatch.setattr(service, "generate", lambda *a, **k: pytest.fail("Restore must not calculate"))
    panel.restore_artifact(state)
    assert panel.capture_artifact() == state
    figure = panel._canvas.canvas.figure
    assert [text.get_text() for text in figure.texts] == [
        "Video–IMU timing sensitivity · fixed saved reconstruction"
    ]
    assert figure.subplotpars.bottom == pytest.approx(.12)
    assert panel.table.rowCount() == 1
    path = panel.export(tmp_path)
    assert {p.name for p in path.iterdir()} == {"data.json", "metrics.csv", "timing-sensitivity.png",
                                               "timing-sensitivity.svg", "timing-sensitivity.pdf"}
    assert service.validate_result(json.loads((path / "data.json").read_text())) == result
    svg = (path / "timing-sensitivity.svg").read_text(encoding="utf-8")
    assert "+offset samples video later" not in svg
    assert "No reconstruction rerun or fitted alignment" not in svg
    assert result["run_id"] not in svg
    assert result["limitations"] == service.LIMITATIONS
    altered = deepcopy(result)
    altered["offsets_ms"][0] += 1
    with pytest.raises(ValueError):
        service.validate_result(altered)
    assert panel.shutdown()


def test_methods_tab_route_and_session_domain(shared_window):
    from cervical_imu_lab.ui.session_bindings import capture_workspace
    window = shared_window[0]
    panel = window.methods_workspace.timing_sensitivity
    result = generated()
    panel.restore_artifact({"schema": 1, "results": [result], "selected": 0})
    window.methods_workspace.open_view("timing_sensitivity")
    assert window.methods_workspace.views.currentWidget() is panel
    assert window.methods_workspace.views.tabText(2) == "Timing Sensitivity"
    assert window.sessions._consolidated_state()["timing_sensitivity"]["results"] == [result["result_sha256"]]


from test_shared_video_workbench_integration import shared_window  # noqa: E402,F401


def test_known_mapping_error_minimum_is_positive_later_video():
    from test_shared_video_measurement_invariants import frozen_alignment
    run = saved_run()
    alignment = frozen_alignment(start=0.)
    run = replace(run, context={**run.context, "trial_video_alignments": {"E1_1": alignment}})
    result = service.generate(run, {"E1_1": {"dataset": dataset_fixture(), "alignment": alignment}},
                              offsets=[-100, 0, 100])
    values = result["trials"]["E1_1"]["metrics"]["position_rmse_mm"]
    assert values[2] == pytest.approx(0, abs=1e-10)
    assert values[0] > values[1] > values[2]


def test_body_frame_missing_anchor_does_not_invent_spatial_result():
    run = saved_run()
    run = replace(run, parameters={**run.parameters, "reference_frame_mode": "base_body_relative"})
    result = service.generate(run, {"E1_1": {"dataset": dataset_fixture(),
        "alignment": run.context["trial_video_alignments"]["E1_1"]}})
    row = result["trials"]["E1_1"]
    assert all(x is None for x in row["metrics"]["position_rmse_mm"])
    assert "reference time" in row["reason"]


from test_session_controller import window  # noqa: E402,F401


def test_session_save_reopen_retains_compact_results(window, qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.workbench import WorkbenchWindow
    assert window.sessions.new("Timing sensitivity", "imu")
    panel = window.methods_workspace.timing_sensitivity
    state = {"schema": 1, "results": [generated()], "selected": 0}
    panel.restore_artifact(state)
    window.methods_workspace.open_view("timing_sensitivity")
    assert window.sessions.save(), window.sessions.warnings
    session_id = window.sessions.record["session_id"]
    window.sessions.dirty = False
    window.sessions._baseline = window.sessions.signature()
    window.close()
    monkeypatch.setattr(service, "generate", lambda *a, **k: pytest.fail("Unexpected recalculation"))
    restored = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=True)
    qtbot.addWidget(restored)
    try:
        assert restored.sessions.record["session_id"] == session_id
        deferred = restored._deferred_workspace
        assert deferred.states["methods"] == "unloaded"
        assert restored.sessions.save()  # Unvisited Methods must carry its saved timing data forward.
        payload, _, _ = restored.sessions.store.load_snapshot(session_id)
        assert payload["domain"]["timing_sensitivity"] == state
        deferred.request("methods")
        qtbot.waitUntil(lambda: deferred.states["methods"] in {"ready", "failed"}, timeout=15000)
        assert deferred.states["methods"] == "ready", deferred.errors
        assert restored.methods_workspace.timing_sensitivity.capture_artifact() == state
        assert restored.methods_workspace.views.currentIndex() == 2
    finally:
        restored.sessions.dirty = False
        restored.sessions._baseline = restored.sessions.signature()
        restored.close()


def test_worker_off_gui_thread_busy_and_dirty(window, qtbot, monkeypatch):
    from threading import get_ident
    from PySide6.QtCore import QSignalBlocker
    from cervical_imu_lab.services.models import RunMode
    from cervical_imu_lab.ui.session_history_ui import publication_digest
    run = replace(saved_run(), mode=RunMode.COMMITTED)
    panel = window.methods_workspace.timing_sensitivity
    selector = window.analysis_workspace.source_selector
    with QSignalBlocker(selector):
        selector.set_sources([(run.run_id, publication_digest(run), run.run_id)])
        selector.select_identity(run.run_id)
    monkeypatch.setattr("cervical_imu_lab.ui.session_history_ui.history_entries", lambda *a: (run,))
    monkeypatch.setattr("cervical_imu_lab.ui.session_history_ui.resolve_entry", lambda *a: run)
    monkeypatch.setattr(window.shared_video_registry, "reference_input", lambda *a: {
        "dataset": dataset_fixture(), "alignment": run.context["trial_video_alignments"]["E1_1"]})
    original, gui_thread = service.generate, get_ident()
    def worker(*a, **k):
        assert get_ident() != gui_thread
        assert a[3] == "causal_vqf"
        assert a[2] == tuple(run.trial_series)
        return original(*a, **k)
    monkeypatch.setattr(service, "generate", worker)
    window.sessions.dirty = False
    panel.start()
    assert window.sessions.busy()
    qtbot.waitUntil(lambda: panel._future is None, timeout=15000)
    assert len(panel._history) == 1, panel.status.text()
    assert window.sessions.dirty


def test_timing_source_follows_top_bar_without_fallback(window, monkeypatch):
    from PySide6.QtCore import QSignalBlocker
    from cervical_imu_lab.services.models import RunMode
    from cervical_imu_lab.ui.session_history_ui import publication_digest

    panel = window.methods_workspace.timing_sensitivity
    first = replace(saved_run(), mode=RunMode.COMMITTED)
    second = replace(first, run_id="RUN-20260927-other")
    selector = window.analysis_workspace.source_selector
    monkeypatch.setattr("cervical_imu_lab.ui.session_history_ui.history_entries", lambda *a: (first, second))
    with QSignalBlocker(selector):
        selector.set_sources([(r.run_id, publication_digest(r), r.run_id) for r in (first, second)])
        for run in (first, second):
            selector.select_identity(run.run_id)
            assert panel._selected_run_entry() is run
        selector.setCurrentIndex(0)
        with pytest.raises(ValueError, match="top bar"):
            panel._selected_run_entry()
        selector.select_identity(second.run_id)
        reference = dict(selector.currentData(), sha256="bad")
        selector.setItemData(selector.currentIndex(), reference)
        with pytest.raises(ValueError, match="unavailable, changed"):
            panel._selected_run_entry()
    assert not hasattr(panel, "run_selector")
    assert not hasattr(panel, "branch")
    assert not hasattr(panel, "refresh_button")


@pytest.mark.parametrize("broken", [False, True])
def test_panel_uses_sealed_run_video_without_registry_or_live_fallback(window, qtbot, monkeypatch, broken):
    from test_processing_frozen_analysis_video import frozen_run
    from cervical_imu_lab.services.immutable_result import seal_result
    from cervical_imu_lab.services.analysis_selection import result_semantic_sha256

    run = frozen_run()
    if broken:
        run.context["processing_video_datasets"].clear()
    run = seal_result(run)
    before = result_semantic_sha256(run)
    panel = window.methods_workspace.timing_sensitivity
    monkeypatch.setattr(panel, "_selected_run_entry", lambda: run)
    monkeypatch.setattr("cervical_imu_lab.ui.session_history_ui.resolve_entry", lambda *a: run)
    monkeypatch.setattr(window.shared_video_registry, "reference_input",
                        lambda *a: pytest.fail("Frozen RUN must not consult mutable registry"))
    panel.start()
    qtbot.waitUntil(lambda: panel._future is None, timeout=15000)
    assert len(panel._history) == 1, panel.status.text()
    result = panel._history[0]
    row = result["trials"]["E1_1"]
    if broken:
        assert row["status"] == "Unavailable"
        assert "Frozen Processing video unavailable" in row["reason"]
    else:
        assert row["status"] == "Completed", row
        assert row["coverage"]["angle_common_samples"] > 0
        assert row["coverage"]["position_common_pairs"] > 0
        assert result["run_id"] == run.run_id
    assert result_semantic_sha256(run) == before


def test_timing_history_labels_use_parent_alias_and_per_parent_numbers(window):
    from PySide6.QtCore import Qt

    first = generated()
    second = deepcopy(first)
    second["generated_at"] = "2026-09-29T12:30:45.123456+00:00"
    second["result_sha256"] = hash_object({k: v for k, v in second.items() if k != "result_sha256"})
    other = deepcopy(first)
    other["run_id"] = "RUN-20260928-other"
    other["branch_id"] = "offline_vqf"
    other["result_sha256"] = hash_object({k: v for k, v in other.items() if k != "result_sha256"})
    window.chrome.names.names.update({first["run_id"]: "RUN-20260927-3", other["run_id"]: "RUN-20260928-1"})
    state = {"schema": 1, "results": [first, other, second], "selected": 2}
    panel = window.methods_workspace.timing_sensitivity
    panel.restore_artifact(state)
    assert [panel.history.itemText(i).split(" · ")[0] for i in range(3)] == [
        "RUN-20260927-3-1", "RUN-20260928-1-1", "RUN-20260927-3-2"]
    assert panel.history.itemText(2).endswith("2026-09-29 12:30:45 UTC")
    assert "OfflineVQF" in panel.history.itemData(1, Qt.ItemDataRole.ToolTipRole)
    assert first["run_id"] in panel.history.itemData(0, Qt.ItemDataRole.ToolTipRole)
    assert panel.capture_artifact() == state
    panel._refresh_history_labels()
    assert panel.capture_artifact() == state


def test_timing_refuses_run_without_causal_vqf(window, monkeypatch):
    run = saved_run()
    run = replace(run, parameters={**run.parameters, "orientation_method": "offline_vqf"})
    panel = window.methods_workspace.timing_sensitivity
    monkeypatch.setattr(panel, "_selected_run_entry", lambda: run)
    monkeypatch.setattr(service, "generate", lambda *a: pytest.fail("No estimator substitution"))
    panel.start()
    assert panel._future is None
    assert "Estimator branch is unavailable" in panel.status.text()
    assert panel.generate_button.isEnabled()


def test_trial_multiselect_defaults_subset_source_change_and_restore(qtbot):
    from cervical_imu_lab.ui.trial_multiselect import TrialMultiSelect
    from cervical_imu_lab.ui.session_widget_state import capture_controls, restore_controls

    combo = TrialMultiSelect()
    qtbot.addWidget(combo)
    combo.set_trials("run-a", ("E1_1", "E1_2", "E2_1"))
    assert combo.checked_data() == ("E1_1", "E1_2", "E2_1")
    assert combo.currentText() == "All 3 trials selected"
    assert combo.lineEdit().isReadOnly()
    combo._toggle(combo.model().index(1, 0))
    assert combo.checked_data() == ("E1_1", "E2_1")
    combo.set_trials("run-a", ("E1_1", "E1_2", "E2_1"))
    assert combo.currentText() == "2 of 3 trials selected"
    saved = capture_controls(combo)
    restored = TrialMultiSelect()
    qtbot.addWidget(restored)
    assert not restore_controls(restored, saved)
    restored.set_trials("run-a", ("E1_1", "E1_2", "E2_1"))
    assert restored.checked_data() == ("E1_1", "E2_1")
    restored.set_trials("run-b", ("E3_1", "E3_2"))
    assert restored.checked_data() == ("E3_1", "E3_2")
    restored.restore_control_state({"kind": "text", "value": "E3_2"})
    restored.set_trials("run-b", ("E3_1", "E3_2"))
    assert restored.checked_data() == ("E3_2",)
    restored.restore_control_state({"kind": "text", "value": ""})
    restored.set_trials("run-b", ("E3_1", "E3_2"))
    assert restored.checked_data() == ("E3_1", "E3_2")


def test_timing_empty_selection_does_not_mean_all(window, monkeypatch):
    run = saved_run()
    panel = window.methods_workspace.timing_sensitivity
    monkeypatch.setattr(panel, "_selected_run_entry", lambda: run)
    monkeypatch.setattr("cervical_imu_lab.ui.session_history_ui.resolve_entry", lambda *a: run)
    monkeypatch.setattr(service, "generate", lambda *a: pytest.fail("Empty selection must not calculate"))
    panel._refresh_trials()
    panel.trial_ids._toggle(panel.trial_ids.model().index(0, 0))
    panel.start()
    assert panel._future is None
    assert "Select at least one trial" in panel.status.text()
    assert panel.trial_ids.isEnabled()


def test_timing_trial_inventory_does_not_load_results(window, monkeypatch):
    from types import SimpleNamespace

    panel = window.methods_workspace.timing_sensitivity
    entry = SimpleNamespace(run_id="run-a", trial_ids=("E1_1", "E2_1"))
    monkeypatch.setattr(panel, "_selected_run_entry", lambda: entry)
    monkeypatch.setattr("cervical_imu_lab.ui.session_history_ui.resolve_entry",
                        lambda *a: pytest.fail("Dropdown must not load numerical data"))
    panel._refresh_trials()
    assert panel.trial_ids.checked_data() == entry.trial_ids


def test_timing_selected_subset_is_passed_to_worker(window, qtbot, monkeypatch):
    from types import SimpleNamespace

    panel = window.methods_workspace.timing_sensitivity
    run = saved_run()
    entry = SimpleNamespace(run_id=run.run_id, trial_ids=("E1_1", "E1_2"))
    monkeypatch.setattr(panel, "_selected_run_entry", lambda: entry)
    monkeypatch.setattr("cervical_imu_lab.ui.session_history_ui.resolve_entry", lambda *a: run)
    received = []
    result = generated()

    def worker(*args):
        received.append(args[2])
        return result

    monkeypatch.setattr(service, "generate", worker)
    panel._refresh_trials()
    panel.trial_ids._toggle(panel.trial_ids.model().index(1, 0))
    panel.start()
    qtbot.waitUntil(lambda: panel._future is None, timeout=15000)
    assert received == [("E1_1",)]
    assert len(panel._history) == 1


def test_trial_multiselect_mouse_and_keyboard(qtbot):
    from PySide6.QtCore import Qt
    from cervical_imu_lab.ui.trial_multiselect import TrialMultiSelect

    combo = TrialMultiSelect()
    qtbot.addWidget(combo)
    combo.set_trials("run-a", ("E1_1", "E1_2"))
    combo.show()
    combo.showPopup()
    index = combo.model().index(1, 0)
    qtbot.mouseClick(combo.view().viewport(), Qt.MouseButton.LeftButton,
                     pos=combo.view().visualRect(index).center())
    assert combo.checked_data() == ("E1_1",)
    qtbot.keyClick(combo.view(), Qt.Key.Key_Space)
    assert combo.checked_data() == ("E1_1", "E1_2")
    combo.hidePopup()
