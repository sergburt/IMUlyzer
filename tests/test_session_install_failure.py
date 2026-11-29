"""Transactional installation preserves the original usable scientific owners."""

import pytest
from PySide6.QtWidgets import QMessageBox

from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode
from cervical_imu_lab.ui import session_bindings
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    w = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library",
                        restore_session=False)
    qtbot.addWidget(w)
    w.sessions.timer.stop()
    w.sessions.recovery_timer.stop()
    assert w.sessions.new("Saved experiment", "imu")
    yield w
    w.sessions.preview_save_timer.stop()
    w.sessions.can_close = lambda: True
    w.close()


def fail(*_args, **_kwargs):
    raise ValueError("injected installation failure")


def test_prepare_failure_keeps_live_workspace_and_attribution(window, monkeypatch):
    sessions = window.sessions
    root, record = window.centralWidget(), dict(sessions.record)
    monkeypatch.setattr(sessions, "_prepare_open", fail)
    with pytest.raises(ValueError, match="injected"):
        sessions.open(record["session_id"])
    assert window.centralWidget() is root
    assert sessions.record == record
    assert not sessions._installation_failure
    assert not window._session_restoring
    assert window.algorithm_tab.isEnabled()
    assert sessions.save()


@pytest.mark.parametrize("failure_stage", ["restore", "final_facts", "empty_restore"])
def test_install_failure_restores_original_owners_and_retry_succeeds(window, monkeypatch, failure_stage):
    sessions = window.sessions
    session_id = sessions.record["session_id"]
    assert sessions.new("Previously active experiment", "video")
    old_root, old_record = window.centralWidget(), sessions.record
    old_clock, old_jobs, old_registry = window.clock, window.jobs, window.shared_video_registry
    old_geometry = window.algorithm_tab.geometry_controls
    old_epoch = sessions._epoch
    window.calibration_tab.start_s.setValue(0.123)
    sessions.dirty = True
    window.tabs.setCurrentWidget(window.video_tracking_tab)
    selected_tab = window.tabs.currentWidget()
    records = sessions.store.list_sessions()
    pointer = sessions.store.last_saved_session_id()
    with monkeypatch.context() as patch:
        if failure_stage == "empty_restore":
            def empty_failure(*_args, **_kwargs):
                raise ValueError()
            patch.setattr(session_bindings, "restore_workspace", empty_failure)
        elif failure_stage == "restore":
            patch.setattr(session_bindings, "restore_workspace", fail)
        else:
            patch.setattr(sessions, "facts", fail)
        with pytest.raises(ValueError):
            sessions.open(session_id)
    assert not sessions._installation_failure and not window._session_restoring
    assert window.centralWidget() is old_root
    assert sessions.record is old_record
    assert window.clock is old_clock and window.jobs is old_jobs
    assert window.shared_video_registry is old_registry
    assert window.algorithm_tab.geometry_controls is old_geometry
    assert sessions.dirty and sessions._epoch > old_epoch
    assert window.tabs.currentWidget() is selected_tab
    assert window.calibration_tab.start_s.value() == pytest.approx(0.123)
    assert sessions.store.last_saved_session_id() == pointer
    assert sessions.store.list_sessions() == records
    assert window.sessions_tab.isEnabled() and window.sessions_tab.new_button.isEnabled()
    assert window.algorithm_tab.isEnabled() and window.export_action.isEnabled()
    assert sessions.can_leave() and sessions.can_close()
    # Even startup=True creates a fresh candidate, preserving a rollback target.
    old_root = window.centralWidget()
    assert sessions.open(session_id, startup=True)
    assert window.centralWidget() is not old_root
    assert sessions.record["session_id"] == session_id
    assert not sessions._installation_failure and not window._session_restoring
    assert window.algorithm_tab.isEnabled() and window.export_action.isEnabled()
    assert sessions.save()


def test_new_after_failed_install_creates_clean_independent_session(window, monkeypatch):
    sessions = window.sessions
    original = dict(sessions.record)
    with monkeypatch.context() as patch:
        patch.setattr(session_bindings, "restore_workspace", fail)
        with pytest.raises(ValueError):
            sessions.open(original["session_id"])
    assert sessions.new("Clean replacement", "video")
    assert sessions.record["session_id"] != original["session_id"]
    assert sessions.store.get_record(original["session_id"])["revision"] == original["revision"]
    assert not sessions._installation_failure and not window._session_restoring
    assert window.current_result is None
    assert window.algorithm_tab.isEnabled()


def test_failed_install_can_close_without_saving_partial_candidate(window, monkeypatch):
    sessions = window.sessions
    session_id = sessions.record["session_id"]
    with monkeypatch.context() as patch:
        patch.setattr(session_bindings, "restore_workspace", fail)
        with pytest.raises(ValueError):
            sessions.open(session_id)
    monkeypatch.setattr(sessions.store, "save_snapshot", fail)
    monkeypatch.setattr(sessions.store, "save_recovery", fail)
    assert window.close()
    assert sessions._closed


@pytest.mark.parametrize("failure", [None, "failed installation"])
def test_startup_readiness_log_distinguishes_quarantine(qtbot, monkeypatch, failure):
    from types import SimpleNamespace

    from PySide6.QtWidgets import QMainWindow

    from cervical_imu_lab.ui import session_startup

    window = QMainWindow()
    qtbot.addWidget(window)
    window.sessions = SimpleNamespace(_installation_failure=failure, restore_last_session=lambda: False)
    events = []
    monkeypatch.setattr(session_startup, "loading_event", lambda message, **_: events.append(message))
    session_startup.start_session_restore(window)
    assert ("Active workspace ready" in events) is (failure is None)
    assert ("Session workspace quarantined; choose New or Open" in events) is bool(failure)


def test_synchronous_startup_does_not_inspect_quarantined_calibration(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.ui.session_controller import SessionController

    def failed_startup(controller):
        controller._quarantine_failed_install("injected startup installation failure")
        return False

    monkeypatch.setattr(SessionController, "restore_last_session", failed_startup)
    monkeypatch.setattr(WorkbenchWindow, "_sync_calibration_scope", fail)
    window = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library")
    qtbot.addWidget(window)
    assert window.sessions._installation_failure
    assert window._session_restoring
    assert window.close()
