from concurrent.futures import CancelledError
from time import perf_counter

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode
from cervical_imu_lab.ui import session_bindings
from cervical_imu_lab.ui.session_load_io import _current
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Discard)
    w = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "sessions",
                        restore_session=False)
    qtbot.addWidget(w)
    w.sessions.timer.stop()
    w.sessions.recovery_timer.stop()
    assert w.sessions.new("Original", "imu")
    w.algorithm_tab.auto_preview.setChecked(False)
    yield w
    w.sessions.can_close = lambda: True
    w.close()


def test_cancel_during_install_restores_unsaved_owners_timers_and_blocks_writes(window, monkeypatch):
    w, sessions = window, window.sessions
    original_root, original_record = w.centralWidget(), sessions.record
    originals = w.clock, w.jobs, w.shared_video_registry, w.calibration_tab
    w.calibration_tab.start_s.setValue(0.42)
    sessions.dirty = True
    sessions.store.save_recovery(original_record["session_id"], {"unsaved": "preserve on cancel"})
    recovery = sessions.store.load_recovery(original_record["session_id"])
    w.clock.set_range(0, 100)
    w.clock.seek(19)
    w.clock._timer.setInterval(10000)
    w.clock.play()
    old_tick = w.clock._last_tick
    receipts = []
    final_syncs = []
    original_sync = w.chrome.sync

    def sync():
        if not w._session_restoring:
            final_syncs.append(w.chrome)
        return original_sync()

    monkeypatch.setattr(w.chrome, "sync", sync)
    for name in ("save_snapshot", "save_recovery", "create_session"):
        monkeypatch.setattr(sessions.store, name, lambda *_a, **_k: pytest.fail("write before commit"))

    def cancel_candidate(*_args, **_kwargs):
        assert w.centralWidget() is not original_root
        assert not w.centralWidget().updatesEnabled()
        assert original_root.updatesEnabled()
        assert not sessions.save()
        sessions.save_recovery()
        sessions._save_completed()
        sessions.result_available()
        sessions.record_export(object())
        assert w.start_run(RunMode.COMMITTED) is None
        w._export("bundle")
        w._export_shared_video()
        receipts.append(w.jobs)
        io = _current.get()
        assert io.dialog.cancel_allowed
        assert io.dialog.updatesEnabled() and w.updatesEnabled()
        io.request_cancel()
        io.checkpoint()

    monkeypatch.setattr(session_bindings, "restore_workspace", cancel_candidate)
    assert not sessions.open(original_record["session_id"])
    assert w.centralWidget() is original_root and sessions.record is original_record
    assert original_root.updatesEnabled()
    assert final_syncs == [w.chrome]
    assert (w.clock, w.jobs, w.shared_video_registry, w.calibration_tab) == originals
    assert w.calibration_tab.start_s.value() == pytest.approx(0.42)
    assert sessions.dirty and not w._session_restoring and not sessions._loading
    assert sessions.store.load_recovery(original_record["session_id"]) == recovery
    assert w.clock.is_playing and w.clock.time == 19
    assert old_tick < w.clock._last_tick <= perf_counter()
    # A delayed completion from the abandoned candidate cannot touch old UI.
    before = w.status_generation.text()
    receipts[0].progress.emit(99, 1.0, "stale candidate")
    assert w.status_generation.text() == before
    w.clock.pause()


def test_partial_constructor_failure_rolls_back_and_remains_savable(window, monkeypatch):
    w, sessions = window, window.sessions
    root, clock, jobs, record = w.centralWidget(), w.clock, w.jobs, sessions.record
    old_registry = w.shared_video_registry
    with monkeypatch.context() as patch:
        patch.setattr(w, "_wire_services", lambda: (_ for _ in ()).throw(RuntimeError("constructor")))
        with pytest.raises(RuntimeError, match="constructor"):
            sessions.open(record["session_id"])
    assert w.centralWidget() is root and w.clock is clock and w.jobs is jobs
    assert w.shared_video_registry is old_registry and sessions.record is record
    assert not sessions._installation_failure
    assert sessions.save()


def test_queued_old_chrome_callback_cannot_mutate_parked_controls(window, monkeypatch):
    w, sessions = window, window.sessions
    old_chrome = w.chrome
    observed = []

    def queued():
        observed.append(old_chrome._workspace_suspended)
        with monkeypatch.context() as patch:
            patch.setattr(old_chrome, "current_group", lambda: pytest.fail("parked chrome updated"))
            old_chrome.sync()

    QTimer.singleShot(0, queued)
    with monkeypatch.context() as patch:
        patch.setattr(sessions, "_prepare_open",
                      lambda *_: (_ for _ in ()).throw(ValueError("prepare")))
        with pytest.raises(ValueError, match="prepare"):
            sessions.open(sessions.record["session_id"])
    assert observed == [True]
    assert w.chrome is old_chrome and not old_chrome._workspace_suspended


def test_rollback_restores_exact_geometry_provider_and_existing_engine_cache(window, monkeypatch):
    w, sessions = window, window.sessions
    original_provider, candidate_provider = object(), object()
    state = {"provider": original_provider}
    cached = object()
    cache = {"unchanged-analysis": cached}
    monkeypatch.setattr(w.adapter, "_cache", cache, raising=False)
    monkeypatch.setattr(w.adapter, "get_geometry_provider", lambda: state["provider"], raising=False)

    def set_provider(value):
        state["provider"] = value
        w.adapter._cache.clear()

    monkeypatch.setattr(w.adapter, "set_geometry_provider", set_provider, raising=False)
    def failed_construction():
        set_provider(candidate_provider)
        raise ValueError("candidate provider")
    with monkeypatch.context() as patch:
        patch.setattr(w, "_wire_services", failed_construction)
        with pytest.raises(ValueError, match="candidate provider"):
            sessions.open(sessions.record["session_id"])
    assert state["provider"] is original_provider
    assert w.adapter._cache is cache
    assert w.adapter._cache["unchanged-analysis"] is cached


def test_commit_preserves_saved_files_and_rejects_retired_job_signals(window, qtbot, monkeypatch):
    w, sessions = window, window.sessions
    original_jobs = w.jobs
    session_id = sessions.record["session_id"]
    record = sessions.store.get_record(session_id)
    # Keep this retired signal source alive explicitly; the post-commit IO
    # event loop normally already processes its deferred Qt deletion.
    delete_retired = original_jobs.deleteLater
    monkeypatch.setattr(original_jobs, "deleteLater", lambda: None)
    assert sessions.open(session_id)
    assert w.jobs is not original_jobs
    assert sessions.store.get_record(session_id) == record
    lease = sessions._snapshot_lease
    assert lease is not None and lease.root == sessions._snapshot_dir
    before = w.status_generation.text()
    original_jobs.blockSignals(False)
    original_jobs.progress.emit(991, 1.0, "stale retired job")
    assert w.status_generation.text() == before
    delete_retired()
    assert sessions.save()


def test_cleanup_fault_after_commit_keeps_new_workspace_active(window, monkeypatch):
    from cervical_imu_lab.ui import workspace_transaction
    from cervical_imu_lab.ui.workspace_chrome import WorkspaceChrome

    w, sessions = window, window.sessions
    original_root = w.centralWidget()
    session_id = sessions.record["session_id"]
    final_syncs = []
    original_sync = WorkspaceChrome.sync

    def sync(chrome, *args):
        if not w._session_restoring:
            final_syncs.append(chrome)
        return original_sync(chrome, *args)

    monkeypatch.setattr(WorkspaceChrome, "sync", sync)
    with monkeypatch.context() as patch:
        patch.setattr(workspace_transaction, "_retire",
                      lambda *_: (_ for _ in ()).throw(RuntimeError("retire fault")))
        assert sessions.open(session_id)
    assert w.centralWidget() is not original_root
    assert w.centralWidget().updatesEnabled()
    assert final_syncs == [w.chrome]
    assert sessions.record["session_id"] == session_id
    assert not sessions._installation_failure and not sessions._install_started
    assert not w._session_restoring
    assert w._retired_workspace_owners
    assert any("cleanup" in warning for warning in sessions.warnings)
    assert workspace_transaction.retire_pending_workspaces(w)


@pytest.mark.parametrize("enabled", [True, False])
def test_candidate_paint_suppression_preserves_original_on_rollback(window, enabled):
    from cervical_imu_lab.ui.workspace_transaction import WorkspaceTransaction

    original = window.centralWidget()
    original.setUpdatesEnabled(enabled)
    with WorkspaceTransaction(window, window.sessions) as transaction:
        transaction.stage()
        assert not window.centralWidget().updatesEnabled()
        assert original.updatesEnabled() is enabled
    assert window.centralWidget() is original
    assert original.updatesEnabled() is enabled
    original.setUpdatesEnabled(True)


def test_candidate_updates_resume_once_at_commit_preserving_disabled_child(window, monkeypatch):
    from cervical_imu_lab.ui.workspace_transaction import WorkspaceTransaction

    with WorkspaceTransaction(window, window.sessions) as transaction:
        transaction.stage()
        candidate = window.centralWidget()
        child = window.analysis_workspace
        child.setUpdatesEnabled(False)
        calls = []
        original = candidate.setUpdatesEnabled

        def apply(enabled):
            calls.append(enabled)
            return original(enabled)

        monkeypatch.setattr(candidate, "setUpdatesEnabled", apply)
        assert not candidate.updatesEnabled()
        transaction.commit()
        assert candidate.updatesEnabled()
        assert not child.updatesEnabled()
        assert calls == [True]


def test_failed_install_preserves_distinct_unsaved_processing_and_historical_selection(window, monkeypatch, qtbot):
    from dataclasses import replace
    from threading import Event
    import numpy as np
    from cervical_imu_lab.services import RunRequest

    w, sessions = window, window.sessions
    session_id = sessions.record["session_id"]
    assert sessions.open(session_id)
    from session_hydration_helpers import hydrate_saved_views
    hydrate_saved_views(w, qtbot, "processing", "video", "analysis")
    old_lease = sessions._snapshot_lease
    adapter = w.adapter
    trials = tuple(row.trial_id for row in adapter.trial_records())
    result = adapter.compute(RunRequest(
        generation_id=7, mode=RunMode.COMMITTED,
        parameters={item.key: item.default for item in adapter.parameter_specs()},
        selected_trials=trials, active_trial=trials[0]), Event(), lambda *_: None)
    historical = replace(result, run_id="exact-historical-selection")
    preview = replace(result, run_id="unsaved-processing-preview", mode=RunMode.PREVIEW)
    w.ledger.commit(historical)
    w.current_result = preview
    w._session_all_runs[historical.run_id] = historical
    w.analysis_workspace.register_result(historical, select=True)
    sessions.preview_save_timer.stop()
    sessions.dirty = True
    expected = preview.positions.copy()
    old_analysis, old_video = w.analysis_workspace, w.video_tracking_tab
    with monkeypatch.context() as patch:
        patch.setattr(session_bindings, "restore_workspace",
                      lambda *_a, **_k: (_ for _ in ()).throw(ValueError("candidate")))
        with pytest.raises(ValueError, match="candidate"):
            sessions.open(session_id)
    assert w.current_result is preview
    assert w.analysis_workspace is old_analysis and w.analysis_workspace.result is historical
    assert w.video_tracking_tab is old_video and w.video_tracking_tab._imu_run is historical
    assert w.ledger.get(historical.run_id) is historical
    assert sessions._snapshot_lease is old_lease and old_lease.root.exists()
    old_lease.assert_intact()
    np.testing.assert_array_equal(preview.positions, expected)
    assert sessions.dirty


def test_cancel_after_worker_delivery_discards_candidate_lease(qtbot):
    from threading import Event
    from PySide6.QtWidgets import QMainWindow
    from cervical_imu_lab.ui.session_load_io import SessionLoadIO

    w = QMainWindow()
    qtbot.addWidget(w)
    released = Event()
    discarded = []
    token = object()
    with pytest.raises(CancelledError):
        with SessionLoadIO(w) as io:
            def cancel():
                io.request_cancel()
                released.set()
            QTimer.singleShot(10, cancel)
            def operation():
                released.wait(2)
                return token
            io.run("Prepare", operation, discard_result=discarded.append)
    assert discarded == [token]


def test_retirement_releases_lease_without_another_event_loop_turn(qtbot):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QWidget
    from shiboken6 import isValid
    from cervical_imu_lab.ui.workspace_transaction import _retire

    root = QWidget()
    child = QWidget(root)
    closed = []

    def close():
        # All GUI consumers have gone before releasing the owned files.
        assert not isValid(root) and not isValid(child)
        closed.append(True)

    assert _retire(SimpleNamespace(), {}, root, SimpleNamespace(close=close))
    assert closed == [True]


def test_retirement_diagnostics_never_invoke_installation_observer(qtbot):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QWidget
    from cervical_imu_lab.loading_diagnostics import loading_observer
    from cervical_imu_lab.ui.workspace_transaction import _retire

    root = QWidget()
    with loading_observer(lambda _stage: pytest.fail("commit cleanup invoked load observer")):
        assert _retire(SimpleNamespace(), {}, root)


@pytest.mark.parametrize("owner_name,future_name", [
    ("analysis_workspace", "_preview_future")])
def test_active_preview_job_prevents_staging_without_cancelling_owner(window, monkeypatch,
                                                                   owner_name, future_name):
    w = window
    original_root = w.centralWidget()
    active = object()
    owner = getattr(w, owner_name)
    with monkeypatch.context() as patch:
        patch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
        patch.setattr(owner, future_name, active)
        patch.setattr(owner, "shutdown", lambda *_a: pytest.fail("active preview was cancelled"))
        assert not w.sessions.open(w.sessions.record["session_id"])
        assert getattr(owner, future_name) is active
        assert w.centralWidget() is original_root
