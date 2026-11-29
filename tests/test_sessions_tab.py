"""Session UI has no persistence side effects and reports saved workflow truthfully."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt

from cervical_imu_lab.ui.sessions_tab import SessionsTab, StepStatusBar


def _record(session_id="a", **kwargs):
    return {
        "session_id": session_id,
        "name": f"Session {session_id}",
        "revision": 3,
        "updated_at": "2026-09-12 14:30",
        **kwargs,
    }


def _steps():
    return [
        {"key": "project", "title": "Project", "tab_id": "project", "status": "complete", "required": True},
        {
            "key": "video_tracking",
            "title": "Video",
            "tab_id": "video_tracking",
            "status": "awaiting_review",
            "required": True,
        },
        {
            "key": "stage_k",
            "title": "Validation",
            "tab_id": "stage_k",
            "status": "complete",
            "required": False,
        },
    ]


def test_required_progress_excludes_optional_and_awaiting_review(qtbot):
    tab = SessionsTab()
    qtbot.addWidget(tab)
    tab.set_active_session(_record(), _steps(), dirty=True, warnings=["Missing video"])
    assert tab.progress_bar.value() == 50
    assert "1 of 2" in tab.progress_bar.format()
    assert "Unsaved changes" in tab.saved_label.text()
    assert "Missing video" in tab.warning_label.text()
    assert tab.steps_table.item(1, 1).text() == "◐ Awaiting review"
    tab.set_active_session(_record(), [])
    assert tab.progress_bar.value() == 0
    assert tab.progress_bar.format() == "No required steps selected"
    assert not tab.continue_button.isEnabled()


def test_session_filters_and_management_signal_ids(qtbot):
    tab = SessionsTab()
    qtbot.addWidget(tab)
    tab.set_sessions([_record(), _record("b", archived=True), _record("c", trashed=True)], "a")
    assert tab.session_list.count() == 1
    assert not tab._selection_buttons["restore"].isEnabled()
    with qtbot.waitSignal(tab.openRequested) as received:
        tab._selection_buttons["open"].click()
    assert received.args == ["a"]
    tab.filter_combo.setCurrentIndex(2)
    assert tab.session_list.count() == 1
    tab.session_list.setCurrentRow(0)
    assert not tab._selection_buttons["open"].isEnabled()
    assert not tab._selection_buttons["trash"].isEnabled()
    assert tab._selection_buttons["restore"].isEnabled()
    with qtbot.waitSignal(tab.restoreRequested) as received:
        tab._selection_buttons["restore"].click()
    assert received.args == ["c"]
    tab.filter_combo.setCurrentIndex(3)
    tab.search_edit.setText("session b")
    assert tab.session_list.count() == 1
    assert "Session b" in tab.session_list.item(0).text()


def test_new_workflow_navigation_and_required_changes(qtbot):
    tab = SessionsTab()
    qtbot.addWidget(tab)
    tab.set_active_session(_record(), _steps())
    tab.template_combo.setCurrentIndex(1)
    with qtbot.waitSignal(tab.newRequested) as received:
        tab.new_button.click()
    assert received.args == ["video"]
    with qtbot.waitSignal(tab.continueStepRequested) as received:
        tab.continue_button.click()
    assert received.args == ["video_tracking"]
    with qtbot.waitSignal(tab.stepNavigationRequested) as received:
        tab._navigate_step(1, 0)
    assert received.args == ["video_tracking"]
    assert tab.workflow_group.menu() is tab.workflow_menu
    tab.workflow_list.item(1).setCheckState(Qt.CheckState.Unchecked)
    with qtbot.waitSignal(tab.workflowChanged) as received:
        tab.apply_workflow_button.click()
    assert received.args == [["project"]]


def test_history_restoration_is_bound_to_selected_session(qtbot):
    tab = SessionsTab()
    qtbot.addWidget(tab)
    tab.set_sessions([_record(), _record("b")], "a")
    tab.set_history([{"revision": 1, "saved_at": "yesterday"}, {"revision": 2}])
    with qtbot.waitSignal(tab.restoreRevisionRequested) as received:
        tab.restore_revision_button.click()
    assert received.args == ["a", 1]
    tab.session_list.setCurrentRow(1)
    assert tab.history_combo.count() == 0
    assert not tab.restore_revision_button.isEnabled()


def test_step_status_bar_save_and_completion_are_distinct(qtbot):
    bar = StepStatusBar()
    qtbot.addWidget(bar)
    assert not bar.save_button.isEnabled()
    assert not bar.complete_button.isEnabled()
    bar.set_state("Neck experiment", "Video", "needs_update", True, "Tracker size changed")
    assert "Needs update" in bar.status_label.text()
    assert "Unsaved changes" in bar.status_label.text()
    assert bar.status_label.toolTip() == "Tracker size changed"
    with qtbot.waitSignal(bar.saveRequested):
        bar.save_button.click()
    with qtbot.waitSignal(bar.completeRequested):
        bar.complete_button.click()
    bar.set_state("Neck experiment", "Video", "not_required")
    assert not bar.complete_button.isEnabled()
    assert bar.save_button.isEnabled()


def test_no_session_disables_session_specific_actions(qtbot):
    tab = SessionsTab()
    qtbot.addWidget(tab)
    assert not tab.save_button.isEnabled()
    assert not tab.workflow_group.isEnabled()
    assert all(not button.isEnabled() for button in tab._selection_buttons.values())
    assert tab.new_button.isEnabled()
    assert tab.import_button.isEnabled()


def test_periodic_refresh_preserves_unapplied_workflow_choices_and_history(qtbot):
    tab = SessionsTab()
    qtbot.addWidget(tab)
    tab.set_sessions([_record()], "a")
    tab.set_active_session(_record(), _steps())
    tab.set_history([{"revision": 1}, {"revision": 2}])
    tab.history_combo.setCurrentIndex(1)
    assert not tab.workflow_group.isCheckable()
    tab.workflow_list.item(1).setCheckState(Qt.CheckState.Unchecked)
    tab.set_sessions([_record()], "a")
    tab.set_active_session(_record(), _steps())
    assert tab.history_combo.currentData() == 2
    assert tab.workflow_list.item(1).checkState() == Qt.CheckState.Unchecked
    tab.set_sessions([_record("b")], "b")
    tab.set_active_session(_record("b"), _steps())
    assert tab.workflow_list.item(1).checkState() == Qt.CheckState.Checked


def test_checklist_rows_refit_after_window_resize(qtbot):
    tab = SessionsTab()
    qtbot.addWidget(tab)
    tab.set_active_session(
        _record(), [{**_steps()[0], "detail": "Review this saved input configuration. " * 6}]
    )
    tab.resize(900, 800)
    tab.show()
    qtbot.waitUntil(lambda: not tab._row_resize_timer.isActive())
    narrow = tab.steps_table.rowHeight(0)
    tab.resize(1540, 800)
    qtbot.waitUntil(lambda: not tab._row_resize_timer.isActive())
    assert tab.steps_table.rowHeight(0) <= narrow


def test_required_steps_dropdown_opens_without_shifting_layout(qtbot):
    from PySide6.QtCore import QPoint
    tab = SessionsTab()
    qtbot.addWidget(tab)
    tab.set_active_session(_record(), _steps())
    tab.resize(1280, 800)
    tab.show()
    qtbot.waitExposed(tab)
    before = tab.history_combo.geometry()
    tab.workflow_menu.popup(tab.workflow_group.mapToGlobal(QPoint(0, tab.workflow_group.height())))
    qtbot.waitUntil(tab.workflow_menu.isVisible)
    assert tab.workflow_list.isVisible()
    assert tab.history_combo.geometry() == before
    assert "2 selected" in tab.workflow_group.text()
    tab.workflow_list.item(1).setCheckState(Qt.CheckState.Unchecked)
    with qtbot.waitSignal(tab.workflowChanged):
        tab.apply_workflow_button.click()
    assert not tab.workflow_menu.isVisible()


def test_log_timestamp_is_stable_and_clear_preserves_saved_status(qtbot, monkeypatch):
    from datetime import datetime

    from cervical_imu_lab.ui import sessions_tab

    class Clock:
        value = datetime(2026, 9, 18, 12, 30, 1)

        @classmethod
        def now(cls):
            return cls.value

    monkeypatch.setattr(sessions_tab, "datetime", Clock)
    tab = SessionsTab()
    qtbot.addWidget(tab)
    warnings = ["Missing video", "Saved control is unavailable: old_control"]
    record = _record()
    tab.set_active_session(record, _steps(), dirty=True, warnings=warnings)
    original = tab.warning_label.text()
    assert original.splitlines() == [f"[2026-09-18 12:30:01] ! {item}" for item in warnings]
    Clock.value = datetime(2026, 9, 18, 12, 31, 2)
    tab.set_active_session(record, _steps(), dirty=True, warnings=warnings)
    assert tab.warning_label.text() == original
    saved = tab.saved_label.text()
    tab.clear_log_button.click()
    assert tab.saved_label.text() == saved
    assert tab.warning_label.text() == ""
    assert tab.warning_label.isHidden()
    assert not tab.clear_log_button.isEnabled()
    assert warnings == ["Missing video", "Saved control is unavailable: old_control"]
    assert record == _record()
    tab.set_active_session(record, _steps(), dirty=True, warnings=warnings)
    assert tab.warning_label.text() == ""
    tab.set_active_session(record, _steps(), warnings=[*warnings, "New message"])
    assert tab.warning_label.text() == "[2026-09-18 12:31:02] ! New message"
    assert tab.clear_log_button.isEnabled()


def test_log_clear_is_session_specific_and_recurring_messages_return(qtbot):
    tab = SessionsTab()
    qtbot.addWidget(tab)
    tab.set_active_session(_record(), [], warnings=["Warning"])
    tab.clear_log_button.click()
    tab.set_active_session(_record("b"), [], warnings=["Warning"])
    assert "Warning" in tab.warning_label.text()
    tab.set_active_session(_record(), [], warnings=["Warning"])
    assert not tab.warning_label.text()
    tab.set_active_session(_record(), [], warnings=[])
    tab.set_active_session(_record(), [], warnings=["Warning"])
    assert "Warning" in tab.warning_label.text()
