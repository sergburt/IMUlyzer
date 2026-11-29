from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    w = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library",
                        restore_session=False)
    qtbot.addWidget(w)
    w.algorithm_tab.auto_preview.setChecked(False)
    yield w
    w.sessions.preview_save_timer.stop()
    w.close()


def test_sessions_first_and_all_tabs_have_save_review_controls(window):
    assert window.tabs.tabText(0) == "Sessions"
    assert window.tabs.count() == 10
    assert window.tabs.tabText(9) == "Publications 2"
    assert window.tabs.tabText(4) == "3D"
    assert not window.sessions._bars  # One shared menu-row control; no per-page strips.
    assert window.chrome.bar.complete_button.text().replace("&&", "&") == "Save & mark complete"
    assert window.chrome.bar.parentWidget() is window.menuWidget()


@pytest.mark.parametrize("operation", ["new", "change_library", "archive"])
def test_analysis_cancellation_guards_session_mutations(window, tmp_path, monkeypatch, operation):
    sessions = window.sessions
    assert sessions.new("Keep active session", "imu")
    before_record = dict(sessions.record)
    before_store = sessions.store
    settings = window.interface_scale.settings
    before_settings = {key: settings.value(key) for key in settings.allKeys()}
    before_inventory = sessions.store.list_sessions(include_archived=True, include_trash=True)
    with monkeypatch.context() as patch:
        patch.setattr(window.analysis_workspace, "shutdown", lambda *_args: False)
        if operation == "new":
            assert not sessions.new("Must not be created", "imu")
        elif operation == "change_library":
            assert not sessions.change_library(tmp_path / "other-library")
        else:
            assert not sessions.archive(sessions.record["session_id"])
    assert sessions.record == before_record
    assert sessions.store is before_store
    assert sessions.store.list_sessions(include_archived=True, include_trash=True) == before_inventory
    assert {key: settings.value(key) for key in settings.allKeys()} == before_settings


def test_new_save_review_restore_and_independent_session(window, qtbot, tmp_path, monkeypatch):
    s = window.sessions
    assert s.new("Experiment A", "imu")
    session_id = s.record["session_id"]
    window.calibration_tab.start_s.setValue(0.35)
    window.calibration_tab.end_s.setValue(0.7)
    window.calibration_tab._request_mode = "reviewed_window"
    window.algorithm_tab.auto_preview.setChecked(False)
    assert s.save()
    s.mark_complete("project")
    assert s.workflow["steps"]["project"]["status"] == "complete"
    saved = s.record["revision"]
    assert s.new("Experiment B", "video")
    assert window.calibration_tab.start_s.value() != 0.35
    assert s.open(session_id)
    assert window.calibration_tab.start_s.value() == 0.35
    assert s.workflow["steps"]["project"]["status"] == "complete"
    assert s.record["revision"] == saved
    assert not window.clock.is_playing
    assert not window._preview_timer.isActive()
    assert window.tabs.currentWidget() is window.sessions_tab


def test_generated_arrays_survive_cold_reopen_without_recomputation(window, qtbot, tmp_path, monkeypatch):
    s = window.sessions
    assert s.new("Numerical preservation", "imu")
    window.algorithm_tab.auto_preview.setChecked(False)
    window.start_run(RunMode.COMMITTED)
    qtbot.waitUntil(lambda: window.current_result is not None and not window.jobs.is_busy, timeout=10000)
    qtbot.waitUntil(lambda: s.record["revision"] >= 2, timeout=10000)
    result = window.current_result
    assert s.save()
    expected = result.positions.copy()
    session_id = s.record["session_id"]
    # A new process must restore numerical state even when computation is forbidden.
    script = '''
import json, sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QElapsedTimer, QSettings, QThread
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.jobs import GenerationJobManager
from cervical_imu_lab.ui.workbench import WorkbenchWindow
def forbidden(*args, **kwargs): raise AssertionError("worker was restarted")
GenerationJobManager.submit = forbidden
app = QApplication([])
w = WorkbenchWindow(DemoWorkbenchAdapter(), Path(sys.argv[1]), session_root=Path(sys.argv[2]),
                    interface_settings=QSettings(str(Path(sys.argv[1])/'child-ui.ini'), QSettings.IniFormat))
assert w.current_result is None  # Metadata first; no numerical worker is restarted.
loader = w._deferred_workspace
assert loader is not None and all(state == 'unloaded' for state in loader.states.values())
loader.request('processing')
timer = QElapsedTimer()
timer.start()
while loader.busy and timer.elapsed() < 30000:
    app.processEvents()
    QThread.msleep(5)
assert loader.ready('processing'), loader.errors
assert w.current_result is not None, w.sessions.warnings
assert w.sessions.record['session_id'] == sys.argv[3]
assert not w._preview_timer.isActive()
import numpy as np
np.save(sys.argv[4], w.current_result.positions)
print(json.dumps({'run_id':w.current_result.run_id, 'warnings':w.sessions.warnings}))
w.sessions.dirty=False
w.sessions._baseline=w.sessions.signature()
w.close()
'''
    output = tmp_path / "restored.npy"
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    completed = subprocess.run([sys.executable, "-c", script, str(tmp_path), str(s.store.root),
                                session_id, str(output)], capture_output=True, text=True,
                               timeout=60, env=env)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    np.testing.assert_array_equal(np.load(output), expected)
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["run_id"] == result.run_id


def test_failed_save_does_not_claim_review_complete(window, monkeypatch):
    s = window.sessions
    assert s.new("Failure handling", "imu")
    revision = s.record["revision"]
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(s.store, "save_snapshot", fail)
    with pytest.raises(OSError, match="disk full"):
        s.mark_complete("project")
    assert s.workflow["steps"]["project"]["status"] != "complete"
    assert s.record["revision"] == revision
    assert s.dirty


def test_template_has_settings_but_no_results_or_completion(window):
    s = window.sessions
    assert s.new("Source", "imu")
    window.calibration_tab.start_s.setValue(0.27)
    s.change_workflow(["project", "video_tracking"])
    s.mark_complete("project")
    template = s.template(s.record["session_id"])
    assert s.open(template["session_id"])
    assert window.calibration_tab.start_s.value() == 0.27
    assert window.current_result is None and len(window.ledger) == 0
    assert s.workflow["steps"]["project"]["status"] != "complete"
    assert s.workflow["steps"]["video_tracking"]["required"]
    assert not s.workflow["steps"]["algorithm"]["required"]


def test_immutable_history_restore_creates_new_revision(window):
    s = window.sessions
    s.new("History", "imu")
    session_id = s.record["session_id"]
    window.calibration_tab.start_s.setValue(0.12)
    s.save()
    old_revision = s.record["revision"]
    window.calibration_tab.start_s.setValue(0.56)
    s.save()
    newest = s.record["revision"]
    s.restore_revision(session_id, old_revision)
    assert s.record["revision"] > newest
    assert window.calibration_tab.start_s.value() == 0.12
    assert old_revision in {item["revision"] for item in s.store.history(session_id)}


def test_export_copies_use_stable_paths_across_revisions(window, tmp_path):
    from cervical_imu_lab.services.models import ExportReceipt
    s = window.sessions
    s.new("Export history", "imu")
    source = tmp_path / "original_plot.png"
    source.write_bytes(b"retained generated artifact")
    s.record_export(ExportReceipt("example_run", tmp_path, (source,)))
    s.save()
    names = list(s.exports[0]["files"])
    for _ in range(3):
        s.save()
        assert s.exports[0]["files"] == names
        assert s.exports[0]["original_names"] == ["original_plot.png"]
        assert (s._snapshot_dir / names[0]).read_bytes() == b"retained generated artifact"
    source.unlink()
    assert s.save()  # The immutable session copy no longer depends on the export destination.


def test_explicitly_kept_preview_remains_preview_after_reopen(window, qtbot):
    s = window.sessions
    s.new("Retained preview", "imu")
    window.algorithm_tab.auto_preview.setChecked(False)
    window.start_run(RunMode.PREVIEW)
    qtbot.waitUntil(lambda: window.current_result is not None and not window.jobs.is_busy, timeout=10000)
    result = window.current_result
    assert s.keep_preview()
    session_id = s.record["session_id"]
    assert s.open(session_id)
    assert result.run_id in window._session_kept_preview_ids
    from session_hydration_helpers import hydrate_saved_views

    assert window.current_result is None
    hydrate_saved_views(window, qtbot, "processing")
    assert window._session_all_runs[result.run_id].mode is RunMode.PREVIEW
    assert len(window.ledger) == 0
    assert window.current_result.mode is RunMode.PREVIEW
    next_generation = window.start_run(RunMode.PREVIEW)
    assert next_generation > result.generation_id
    qtbot.waitUntil(lambda: not window.jobs.is_busy, timeout=10000)
    assert window.current_result.run_id != result.run_id
    assert result.run_id in window._session_all_runs


def test_rename_does_not_acknowledge_an_unseen_newer_revision(window, tmp_path, monkeypatch):
    import shutil

    from PySide6.QtWidgets import QInputDialog

    from cervical_imu_lab.persistence.session_store import SessionConflictError
    s = window.sessions
    s.new("Concurrent session", "imu")
    session_id = s.record["session_id"]
    opened_revision = s.record["revision"]
    payload, source, _ = s.store.load_snapshot(session_id)
    def copy_artifacts(target):
        for item in source.iterdir():
            if item.name not in {"payload.json", "manifest.json"}:
                if item.is_dir():
                    shutil.copytree(item, target / item.name)
                else:
                    shutil.copy2(item, target / item.name)
    s.store.save_snapshot(session_id, payload, copy_artifacts, expected_revision=opened_revision)
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Renamed session", True))
    s.rename(session_id)
    assert s.record["revision"] == opened_revision
    with pytest.raises(SessionConflictError):
        s.save()
