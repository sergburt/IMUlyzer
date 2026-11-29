from concurrent.futures import CancelledError
from contextvars import ContextVar
from threading import Event, get_ident

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMainWindow, QPushButton

from cervical_imu_lab.loading_diagnostics import loading_stage
from cervical_imu_lab.ui.session_load_io import SessionLoadIO


def test_preparation_runs_off_ui_and_preserves_context(qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    marker = ContextVar("load-test", default=None)
    token = marker.set("context copied")
    ui_thread = get_ident()
    try:
        with SessionLoadIO(window) as io:

            def prepare():
                with loading_stage("Decode test artifact"):
                    return get_ident(), marker.get()

            worker_id, value = io.run("Prepare", prepare)
            assert worker_id != ui_thread
            assert value == "context copied"
            assert io.stage == "Decode test artifact"
            io.begin_install()
            io.request_cancel()
            assert not io.cancel.is_set()
        assert io.state == "Completed"
    finally:
        marker.reset(token)


def test_cancellation_discards_completed_worker_result(qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    release = Event()
    heartbeat = []
    with pytest.raises(CancelledError):
        with SessionLoadIO(window) as io:

            def cancel():
                heartbeat.append(True)
                io.request_cancel()
                release.set()

            QTimer.singleShot(20, cancel)
            io.run("Slow decoding", lambda: release.wait(2) or "not delivered")
    assert heartbeat
    assert io.state == "Cancelled"


def test_preparation_failure_propagates(qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    with pytest.raises(ValueError, match="corrupt"):
        with SessionLoadIO(window) as io:

            def fail():
                raise ValueError("corrupt")

            io.run("Verify", fail)
    assert io.state == "Failed"


@pytest.mark.parametrize("fail", [False, True])
def test_finished_worker_releases_payload_and_context_before_deferred_deletion(qtbot, monkeypatch, fail):
    from cervical_imu_lab.ui import session_load_io

    released = []
    owner = get_ident()

    class ObservedWorker(session_load_io._Worker):
        def deleteLater(self):  # noqa: N802
            assert get_ident() == owner
            assert (self.operation, self.context, self.value, self.error) == (None,) * 4
            released.append(True)
            super().deleteLater()

    monkeypatch.setattr(session_load_io, "_Worker", ObservedWorker)
    window = QMainWindow()
    qtbot.addWidget(window)
    payload = {"retained": [1, None, 3]}

    def prepare():
        if fail:
            raise ValueError("original error retained")
        return payload

    with SessionLoadIO(window) as io:
        if fail:
            with pytest.raises(ValueError, match="original error retained"):
                io.run("Inspect", prepare)
        else:
            assert io.run("Inspect", prepare) is payload
    assert released == [True]


def test_cancel_button_requests_cooperative_stop(qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    with pytest.raises(CancelledError):
        with SessionLoadIO(window) as io:
            button = next(b for b in io.dialog.findChildren(QPushButton) if b.text() == "Cancel")
            button.click()
            assert io.cancel.is_set()
            io.begin_install()
    assert io.state == "Cancelled"


def test_load_data_and_verification_dispatch_keep_qt_on_owner(qtbot):
    from cervical_imu_lab.services.session_verification import session_verification_scope, verified_digest
    from cervical_imu_lab.ui.session_load_io import load_data

    window = QMainWindow()
    qtbot.addWidget(window)
    owner = get_ident()
    workers = []
    with SessionLoadIO(window) as io, session_verification_scope(dispatch=io.verify):
        io.begin_install()

        def compute():
            workers.append(get_ident())
            assert load_data("Nested data", get_ident) == get_ident()
            return "exact-hash"

        assert verified_digest("test-contract", [1, 2], compute) == "exact-hash"
        assert verified_digest("test-contract", [1, 2], compute) == "exact-hash"
        assert len(workers) == 1 and workers[0] != owner
        assert load_data("Sidecar data", get_ident) != owner
        assert get_ident() == owner
    assert load_data("Outside loading", get_ident) == owner


def test_cancelled_open_does_not_reset_or_replace_live_workspace(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    controller = window.sessions
    controller.can_close = lambda: True
    controller.can_leave = lambda: True
    original_root = window.centralWidget()
    monkeypatch.setattr(window, "_reset_session_workspace", lambda: pytest.fail("reset on cancel"))
    monkeypatch.setattr(controller, "_prepare_open", lambda *_: (_ for _ in ()).throw(CancelledError()))
    assert controller.open("cancelled") is False
    assert window.centralWidget() is original_root
    assert controller.record is None
    assert not controller._loading and not window._session_restoring
    controller.can_close = lambda: True
    window.close()


def test_startup_stages_candidate_without_destructive_reset(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    controller = window.sessions
    controller.can_close = lambda: True
    controller.can_leave = lambda: True
    assert controller.new("Startup fixture", "imu")
    identity = controller.record["session_id"]
    controller.record = None
    original_root = window.centralWidget()
    monkeypatch.setattr(window, "_reset_session_workspace", lambda: pytest.fail("duplicate initial build"))
    assert controller.open(identity, startup=True)
    assert window.centralWidget() is not original_root
    controller.can_close = lambda: True
    window.close()


def test_failed_preparation_preserves_existing_record_and_widgets(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    controller = window.sessions
    controller.can_close = lambda: True
    controller.can_leave = lambda: True
    record = {"session_id": "previous", "name": "Previous session"}
    controller.record = record
    workflow = controller.workflow
    root = window.centralWidget()
    monkeypatch.setattr(controller, "_prepare_open", lambda *_: (_ for _ in ()).throw(ValueError("corrupt")))
    with pytest.raises(ValueError, match="corrupt"):
        controller.open("bad")
    assert controller.record is record and controller.workflow is workflow
    assert window.centralWidget() is root
    assert not controller._loading and not window._session_restoring
    controller.can_close = lambda: True
    window.close()


def test_deferred_startup_records_ready_and_bounded_latency(qtbot, monkeypatch):
    from types import SimpleNamespace

    from cervical_imu_lab.ui import session_startup

    window = QMainWindow()
    qtbot.addWidget(window)
    calls = []
    window.sessions = SimpleNamespace(restore_last_session=lambda: calls.append("restore") or True)
    events = []
    monkeypatch.setattr(
        session_startup, "loading_event", lambda label, **details: events.append((label, details))
    )
    session_startup.start_session_restore(window)
    assert calls == ["restore"]
    assert (
        "Active workspace ready",
        {"restored_saved_session": True, "readiness": "restored_workspace", "numerical_views_deferred": []},
    ) in events
    timer = window.findChildren(QTimer)[0]
    for _ in range(12):
        timer.timeout.emit()
    assert not timer.isActive()
    assert events[-1][0] == "Startup responsiveness sampling completed"
