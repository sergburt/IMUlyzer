"""Migration gate: persisted science survives a new process, without computation.

Only synthetic Demo fixtures and disposable libraries/QSettings are used.
"""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from threading import Event

from PySide6.QtWidgets import QMessageBox

from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode, RunRequest
from cervical_imu_lab.ui.workbench import WorkbenchWindow


def test_multiple_immutable_runs_cold_reopen_with_exact_sources_and_workflow(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    adapter = DemoWorkbenchAdapter()
    trial_ids = tuple(row.trial_id for row in adapter.trial_records())
    first = adapter.compute(
        RunRequest(1, RunMode.COMMITTED, {p.key: p.default for p in adapter.parameter_specs()},
                   trial_ids, trial_ids[0]), Event(), lambda *_: None,
    )
    second = replace(first, run_id="different-retained-run", generation_id=2,
                     positions=first.positions + 0.125,
                     parameters={**first.parameters, "verification_fixture": "second"},
                     source_hashes={"synthetic_fixture": "a" * 64})
    window = WorkbenchWindow(adapter, tmp_path, session_root=tmp_path / "library", restore_session=False)
    qtbot.addWidget(window)
    try:
        assert window.sessions.new("Consolidation persistence gate", "imu")
        window.algorithm_tab.auto_preview.setChecked(False)
        window.ledger.commit(first)
        window.ledger.commit(second)
        window.current_result = first
        window._session_all_runs = {r.run_id: r for r in (first, second)}
        window.runs_tab.set_runs(window.ledger.values())
        window.analysis_workspace.register_result(first)
        window.analysis_workspace.register_result(second, select=True)
        window._selected_trials = trial_ids[:2]
        window.project_tab.trial_model._included = set(trial_ids[:2])
        window.clock.set_range(0, 10)
        window.clock.seek(2.75)
        window.clock.set_speed(2)
        window.sessions.mark_complete("project")
        assert window.sessions.save()
        session_id = window.sessions.record["session_id"]
        revision = window.sessions.record["revision"]
        payload, snapshot, _ = window.sessions.store.load_snapshot(session_id)
        original_hashes = {str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in snapshot.rglob("*") if p.is_file()}
        assert window.sessions.save()
        assert original_hashes == {
            str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in snapshot.rglob("*") if p.is_file()
        }
        assert window.sessions.store.load_snapshot(session_id, revision)[0] == payload
        window.sessions.dirty = False
        window.sessions._baseline = window.sessions.signature()
        window.close()

        script = r'''
import dataclasses, json, sys
from collections.abc import Mapping
from pathlib import Path
import numpy as np
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QSettings, QElapsedTimer
from PySide6.QtTest import QTest
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.jobs import GenerationJobManager
from cervical_imu_lab.persistence.session_history import load_session_graph
from cervical_imu_lab.ui.workbench import WorkbenchWindow
def forbidden(*a, **k):
    raise AssertionError("Restoring or selecting saved results launched computation")
def same(a, b):
    assert type(a) is type(b), (type(a), type(b))
    if isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)
    elif dataclasses.is_dataclass(a):
        for field in dataclasses.fields(a): same(getattr(a, field.name), getattr(b, field.name))
    elif isinstance(a, Mapping):
        assert a.keys() == b.keys()
        for key in a: same(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b): same(x, y)
    else:
        assert a == b, (a, b)
GenerationJobManager.submit = forbidden
DemoWorkbenchAdapter.compute = forbidden
app = QApplication([])
root = Path(sys.argv[1])
w = WorkbenchWindow(DemoWorkbenchAdapter(), root, session_root=root / 'library',
                    interface_settings=QSettings(str(root / 'cold-ui.ini'), QSettings.IniFormat),
                    restore_session=False)
assert w.sessions.open(sys.argv[2])
assert w.sessions.record['session_id'] == sys.argv[2]
payload, snapshot, _ = w.sessions.store.load_snapshot(sys.argv[2])
graph = load_session_graph(snapshot / payload['result_graph'])
assert len(graph['runs']) == len(w._session_run_catalogue) == 2
assert w.current_result is None
owner = w._deferred_workspace
for group in ('processing', 'analysis'):
    owner.request(group)
    timer = QElapsedTimer()
    timer.start()
    while owner.busy and timer.elapsed() < 30000:
        app.processEvents()
        QTest.qWait(10)
    assert owner.ready(group), owner.errors
for identity in graph['runs']:
    same(graph['runs'].resolve(identity), w._session_run_catalogue.resolve(identity))
assert w.current_result.run_id == sys.argv[3]
assert w.analysis_workspace.result.run_id == 'different-retained-run'
assert not hasattr(w, 'stage14_tab')
assert list(w._selected_trials) == payload['domain']['selected_trials']
assert w.sessions.workflow['steps']['project']['status'] == 'complete'
assert not w.clock.is_playing and not w._preview_timer.isActive() and not w.jobs.is_busy
assert w.clock.time == 2.75 and w.clock.speed == 2
assert not w.algorithm_tab.auto_preview.isChecked()
print(json.dumps({'runs': list(graph['runs']), 'warnings': w.sessions.warnings}))
w.sessions.dirty = False
w.sessions._baseline = w.sessions.signature()
w.close()
'''
        completed = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path), session_id, first.run_id],
            capture_output=True, text=True, timeout=90,
            env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert len(json.loads(completed.stdout.strip().splitlines()[-1])["runs"]) == 2
    finally:
        window.sessions.can_close = lambda: True
        window.close()
