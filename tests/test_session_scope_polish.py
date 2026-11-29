"""Session-only run navigation, tab summaries, and persistent resizable cohort UI."""

from dataclasses import replace

import pytest
from PySide6.QtCore import QPoint, QSettings, Qt
from PySide6.QtWidgets import QLabel
from test_analysis_workspace import source

from cervical_imu_lab.services import DemoWorkbenchAdapter, PlaybackClock
from cervical_imu_lab.services.session_workflow import WORKFLOW_STEPS, create_workflow, evaluate_workflow
from cervical_imu_lab.ui.analysis_workspace import AnalysisWorkspace
from cervical_imu_lab.ui.sessions_tab import SessionsTab
from cervical_imu_lab.ui.tabs import DifferencesTab, OverlayTab
from cervical_imu_lab.ui.workbench import WorkbenchWindow
from cervical_imu_lab.ui.workflow_groups import GROUPS, TITLES, grouped_steps


def test_tab_groups_preserve_gates_details_and_partial_requirements(qtbot):
    workflow = create_workflow("full")
    workflow["steps"]["calibration"]["required"] = False
    steps = evaluate_workflow(workflow, {})
    grouped = grouped_steps(steps)
    assert [item["title"] for item in grouped] == [title for key, title in TITLES.items() if GROUPS[key]]
    assert GROUPS["model3d"] == ()  # Moving the diagnostic adds no approval gate.
    assert len(grouped) == 8
    data = next(item for item in grouped if item["title"] == "Data")
    assert data["required_keys"] == ("project",)
    assert "Calibration:" in data["detail"]
    assert data["status"] != "complete"
    tab = SessionsTab()
    qtbot.addWidget(tab)
    tab.set_active_session({"session_id": "one", "name": "One"}, steps)
    assert tab.steps_table.rowCount() == 8
    assert tab.workflow_list.item(1).checkState() == Qt.CheckState.PartiallyChecked
    with qtbot.waitSignal(tab.workflowChanged) as result:
        tab._apply_workflow()
    assert set(result.args[0]) == {key for key in WORKFLOW_STEPS if workflow["steps"][key]["required"]}
    tab.workflow_list.item(1).setCheckState(Qt.CheckState.Checked)
    with qtbot.waitSignal(tab.workflowChanged) as result:
        tab._apply_workflow()
    assert {"project", "calibration"} <= set(result.args[0])


def test_only_current_session_retained_runs_and_methods_cleanup(qtbot, tmp_path):
    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    window.sessions.can_leave = lambda: True
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    old_loader = window.algorithm_tab.geometry_controls.tracking_library
    old_overlay = window.algorithm_tab.video_overlay
    assert window.sessions.new("A", "imu")
    assert old_loader._closed and not old_loader._pending
    assert old_overlay._stopped
    assert old_loader.index not in old_loader.registry._dataset_listeners
    session_a = window.sessions.record["session_id"]
    run = source.__wrapped__()
    window.ledger.commit(run)
    window.analysis_workspace.register_result(run)
    assert window.sessions.save()
    other = replace(run, run_id="not-retained-other-session")
    window.analysis_workspace.register_result(other)
    window.chrome.sync()
    refs = [window.chrome.selector.itemData(i) for i in range(window.chrome.selector.count())]
    assert [ref["id"] for ref in refs if ref] == [run.run_id]
    assert window.sessions.new("B", "imu")
    assert window.chrome.selector.count() == 1
    assert window.chrome.selector.itemData(0) is None
    assert window.sessions.open(session_a)
    window.chrome.sync()
    assert window.chrome.selector.count() == 2
    assert window.chrome.selector.itemData(1)["id"] == run.run_id
    window.tabs.setCurrentWidget(window.methods_workspace)
    window.show()
    qtbot.wait(30)
    assert window.imu_comparison_tab._legacy_header.isHidden()
    assert not any(
        label.isVisible()
        and label.text() in {"IMU Methods & Sensitivity", "Study setup · offline recorded data"}
        for label in window.methods_workspace.findChildren(QLabel)
    )
    assert window.imu_comparison_tab.comparison_card.isHidden()
    assert window.imu_comparison_tab.comparison_reference_combo.isVisible()
    window.close()


def test_session_replacement_detaches_running_tracking_load(qtbot, tmp_path):
    from threading import Event

    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    loader = window.algorithm_tab.geometry_controls.tracking_library
    started, release = Event(), Event()
    accepted = []

    def read_saved_data():
        started.set()
        release.wait(10)
        return {"saved": "unchanged"}

    loader._submit(("test", "running"), read_saved_data, accepted.append)
    future = loader._pending[("test", "running")][0]
    try:
        assert started.wait(3)
        window._reset_session_workspace()
        assert loader._closed
        assert window.algorithm_tab.geometry_controls.tracking_library is not loader
        release.set()
        assert future.result(timeout=3) == {"saved": "unchanged"}
        qtbot.wait(50)
        assert not accepted
        assert not window.shared_video_registry.datasets
    finally:
        release.set()
        window.close()


@pytest.mark.parametrize("collapsed", [False, True])
def test_resizable_cohort_keeps_fraction_and_collapsed_state(qtbot, tmp_path, collapsed):
    settings = QSettings(str(tmp_path / "appearance.ini"), QSettings.IniFormat)

    def make():
        clock = PlaybackClock()
        panel = AnalysisWorkspace(OverlayTab((), clock), DifferencesTab(()), (), clock, settings=settings)
        qtbot.addWidget(panel)
        panel.resize(1200, 950)
        panel.show()
        qtbot.waitUntil(lambda: panel.panel_preferences.ready)
        return panel

    panel = make()
    panel.selection_card.set_collapsed(False)
    qtbot.wait(30)
    handle = panel.cohort_splitter.handle(1)
    previous_height = panel.cohort_splitter.sizes()[0]
    qtbot.mousePress(handle, Qt.MouseButton.LeftButton, pos=handle.rect().center())
    qtbot.mouseMove(
        handle, pos=handle.rect().center() + QPoint(0, 90)
    )
    qtbot.mouseRelease(handle, Qt.MouseButton.LeftButton)
    assert panel.cohort_splitter.sizes()[0] > previous_height
    panel.cohort_splitter.setSizes([410, 440])
    panel.cohort_splitter.splitterMoved.emit(panel.cohort_splitter.sizes()[0], 1)
    ratio = panel.panel_preferences.ratio
    panel.selection_card.set_collapsed(collapsed)
    qtbot.wait(30)
    panel.close()
    reopened = make()
    assert reopened.selection_card.is_collapsed == collapsed
    assert reopened.panel_preferences.ratio == pytest.approx(ratio)
    reopened.selection_card.set_collapsed(False)
    qtbot.wait(30)
    sizes = reopened.cohort_splitter.sizes()
    assert sizes[0] / sum(sizes) == pytest.approx(ratio, abs=0.015)
    assert reopened.cohort_list.height() > 125
