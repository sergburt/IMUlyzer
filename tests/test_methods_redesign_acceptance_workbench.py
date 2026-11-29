"""Independent host-registry and Data QC integration, with no real computations."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from test_analysis_workspace import source
from test_imu_comparison_figures import _configuration, _matched_dataset, _result

from cervical_imu_lab.estimation.comparison_runner import AttemptStatus, comparison_result_identity_sha256
from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator, StaticCalibrationSource
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.comparison_registry import comparison_execution_key, comparison_scientific_key
from cervical_imu_lab.services.jobs import GenerationJobManager
from cervical_imu_lab.ui.workbench import WorkbenchWindow


class RawMethodsAdapter(DemoWorkbenchAdapter):
    """Auditable synthetic raw clock/source receipts; all computation is forbidden."""

    def __init__(self):
        super().__init__()
        self._entries = {row.trial_id: {"source_csv": {"sha256": sha256(row.trial_id.encode()).hexdigest()}}
                         for row in self.trial_records()}

    def comparison_source_digests(self, trial_ids):
        return {f"trial:{trial_id}": self._entries[trial_id]["source_csv"]["sha256"]
                for trial_id in trial_ids}

    def comparison_code_identity(self):
        return "d" * 64

    def comparison_execution_adapter(self, **kwargs):
        raise AssertionError("Read-only Methods integration attempted execution")

    def compute(self, *args, **kwargs):
        raise AssertionError("Read-only Methods integration attempted primary computation")

    def inspect_calibration_input(self, trial_id):
        origin = 0.2295 + 0.125 * next(
            index for index, row in enumerate(self.trial_records()) if row.trial_id == trial_id)
        return {
            "trial_id": trial_id,
            "source_sha256": self._entries[trial_id]["source_csv"]["sha256"],
            "source_path": f"synthetic/{trial_id}.csv",
            "native_time_s": np.linspace(origin, origin + 2., 101),
            "sensor_ids": ("S2", "S1"),
            "acceleration_g": np.tile([0., 0., 1.], (101, 2, 1)),
            "angular_velocity_deg_s": np.zeros((101, 2, 3)),
            "valid_mask": np.ones((101, 2), dtype=bool),
            "diagnostics": {},
        }


def _execution_facts(result):
    return {
        "scientific": comparison_result_identity_sha256(result),
        "state": str(result.state),
        "runtime": result.runtime_seconds,
        "records": [{"attempt": record.attempt.attempt_sha256, "status": str(record.status),
                     "runtime": record.runtime_seconds, "message": record.message,
                     "exception": record.exception_type,
                     "output": record.output.output_sha256 if record.output is not None else None}
                    for record in result.records],
    }


_COLD_HOST = r'''
import json
import sys
from pathlib import Path
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from time import monotonic
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.jobs import GenerationJobManager
from cervical_imu_lab.services.comparison_registry import comparison_execution_key, comparison_execution_sha256
from cervical_imu_lab.services.methods_figures import specify
from cervical_imu_lab.ui import workbench
sys.path.insert(0, str(Path.cwd() / "tests"))
from test_methods_redesign_acceptance_workbench import RawMethodsAdapter, _execution_facts

def forbidden(*args, **kwargs):
    raise AssertionError("Cold host restore attempted computation")

root = Path(sys.argv[1])
workbench.QSettings = lambda *args, **kwargs: QSettings(str(root / "child.ini"), QSettings.Format.IniFormat)
DemoWorkbenchAdapter.compute = forbidden
GenerationJobManager.submit = forbidden
app = QApplication([])
adapter = RawMethodsAdapter() if sys.argv[2] == "raw" else DemoWorkbenchAdapter()
window = workbench.WorkbenchWindow(adapter, root, session_root=root / "library", restore_session=True)
window.sessions.timer.stop()
window.sessions.recovery_timer.stop()
for group in ("processing", "methods"):
    loader = window._deferred_workspace
    loader.request(group)
    deadline = monotonic() + 30
    while loader.busy and monotonic() < deadline:
        QTest.qWait(10)
    assert loader.ready(group), loader.errors
tab = window.imu_comparison_tab
assert tab._worker is None and tab._inventory is None
assert not tab.run_button.isEnabled()
assert not window.jobs.is_busy and not window._preview_timer.isActive()
specs = {}
assert not hasattr(window, "stage14_tab")
assert not hasattr(tab, "_source_results")
for key, result in window._session_comparison_results.items():
    spec = specify(result, "IMU-C8", execution_sha256=comparison_execution_sha256(result))
    specs[key] = spec.canonical_payload()
print("COLD_HOST=" + json.dumps({
    "session_id": window.sessions.record["session_id"],
    "executions": {key: _execution_facts(result)
                   for key, result in window._session_comparison_results.items()},
    "figure_specifications": specs,
    "selected_specification": window.methods_workspace.selected_figure_specification()[1].canonical_payload()
                              if tab._result is not None else None,
    "displayed": comparison_execution_key(tab._result) if tab._result is not None else None,
    "state": tab.capture_methods_state(),
    "session_evidence": tab._session_evidence_snapshot.to_dict() if tab._session_evidence_snapshot else None,
    "reviews": window.calibration_tab.capture_reviews(),
    "evidence_errors": list(window._methods_session_bridge.validate_reviews(tab._session_evidence_snapshot))
                       if tab._session_evidence_snapshot else [],
}, sort_keys=True))
window.sessions.can_close = lambda: True
window.close()
'''


def _cold_host(tmp_path, kind="demo"):
    completed = subprocess.run(
        [sys.executable, "-c", _COLD_HOST, str(tmp_path), kind],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen",
             "CERVICAL_IMU_SESSION_ROOT": str(tmp_path / "library")},
        capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    reports = [line.removeprefix("COLD_HOST=") for line in completed.stdout.splitlines()
               if line.startswith("COLD_HOST=")]
    assert len(reports) == 1, completed.stdout
    return json.loads(reports[0])


def _window(qtbot, tmp_path, adapter):
    window = WorkbenchWindow(adapter, tmp_path, session_root=tmp_path / "library", restore_session=False)
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    assert window.sessions.new("Independent Methods host persistence", "imu")
    window.algorithm_tab.auto_preview.setChecked(False)
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    return window


def test_complete_cancelled_and_cached_same_manifest_receipts_survive_cold_host(qtbot, tmp_path):
    from cervical_imu_lab.services.methods_figures import specify

    window = _window(qtbot, tmp_path, DemoWorkbenchAdapter())
    parent = source.__wrapped__()
    window.ledger.commit(parent)
    window.analysis_workspace.register_result(parent, select=True)
    completed = _matched_dataset(_configuration(OrientationEstimator.OFFLINE_VQF_6D)).result
    completed = _result(replace(completed.manifest, parent_run=window.imu_comparison_tab.current_parent_run()))
    cached = replace(completed, runtime_seconds=0.037,
                     records=tuple(replace(record, status=AttemptStatus.CACHED, runtime_seconds=0.001,
                                           message="cached synthetic receipt")
                                   for record in completed.records))
    interrupted = _result(completed.manifest, statuses={
        (record.attempt.trial_id, record.attempt.configuration.configuration_sha256):
        AttemptStatus.NOT_ATTEMPTED_CANCELLED for record in completed.records[1:]
    })
    interrupted = replace(interrupted, runtime_seconds=0.42)
    outcomes = (completed, interrupted, cached)
    expected = {comparison_execution_key(result): _execution_facts(result) for result in outcomes}
    assert len(expected) == 3
    scientific = {comparison_scientific_key(result) for result in outcomes}
    assert len(scientific) == 2
    assert comparison_scientific_key(completed) == comparison_scientific_key(cached)
    try:
        tab = window.imu_comparison_tab
        for result in outcomes:
            tab._manifest = result.manifest
            tab._set_result(result.manifest.manifest_sha256, result)
        assert set(window._session_comparison_results) == set(expected)
        assert not hasattr(window, "stage14_tab")
        assert not hasattr(tab, "_source_results")
        assert tab.capture_methods_state()["displayed_result_id"] == comparison_execution_key(cached)
        from cervical_imu_lab.services.comparison_registry import comparison_execution_sha256

        tab.figure_combo.setCurrentIndex(tab.figure_combo.findData("IMU-C8"))
        selected_result, selected_specification = window.methods_workspace.selected_figure_specification()
        assert selected_result is cached
        assert selected_specification.execution_sha256 == comparison_execution_sha256(cached)
        expected_specs = {
            key: specify(result, "IMU-C8", execution_sha256=comparison_execution_sha256(result)).canonical_payload()
            for key, result in window._session_comparison_results.items()
        }
        assert window.sessions.save()
    finally:
        window.close()
    restored = _cold_host(tmp_path)
    assert restored["executions"] == expected
    assert restored["figure_specifications"] == expected_specs
    assert restored["displayed"] == comparison_execution_key(cached)
    assert restored["state"]["displayed_result_id"] == comparison_execution_key(cached)
    assert restored["selected_specification"] == selected_specification.canonical_payload()


def test_real_workbench_data_qc_bridge_navigation_and_stale_evidence_cold_reopen(
    qtbot, tmp_path, monkeypatch,
):
    monkeypatch.setattr(GenerationJobManager, "submit",
                        lambda *_args, **_kwargs: pytest.fail("Data QC navigation started a worker"))
    adapter = RawMethodsAdapter()
    window = _window(qtbot, tmp_path, adapter)
    try:
        trial_ids = tuple(row.trial_id for row in adapter.trial_records())[:2]
        window._selected_trials = trial_ids
        window.project_tab.trial_model._included = set(trial_ids)
        for trial_id in trial_ids:
            window.algorithm_tab.set_active_trial(trial_id)
            window._sync_calibration_scope()
            calibration = window.calibration_tab
            calibration.start_s.setValue(0.1)
            calibration.end_s.setValue(0.9)
            calibration._emit_window("reviewed_window")
            assert calibration.current_review.request == "reviewed_window"
        tab = window.imu_comparison_tab
        from PySide6.QtCore import Qt

        # No committed RUN exists yet, so use the explicit draft trial selection.
        for row in range(tab.trial_table.rowCount()):
            item = tab.trial_table.item(row, 0)
            item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) in trial_ids
                               else Qt.CheckState.Unchecked)
        tab.use_session_reviews_button.click()
        snapshot = tab._session_evidence_snapshot
        assert snapshot is not None, tab.evidence_label.text()
        assert snapshot.trial_ids == trial_ids
        for receipt in snapshot.receipts:
            origin = adapter.inspect_calibration_input(receipt.trial_id)["native_time_s"][0]
            assert receipt.native_window_s == pytest.approx((origin + 0.1, origin + 0.9))
            assert receipt.review.acceptance is None
        tab.static_combo.setCurrentIndex(tab.static_combo.findData(str(StaticCalibrationSource.INVESTIGATOR_REVIEWED)))
        tab.lock_button.click()
        assert tab._manifest is None
        assert not tab.run_button.isEnabled()
        assert "committed main RUN" in tab.preflight_label.text()
        checked = tab._manifest
        membership = tuple(window._selected_trials)
        tab.review_in_qc_button.click()
        assert window.tabs.currentWidget() is window.data_qc_workspace
        assert window.data_qc_workspace.views.currentIndex() == 1
        assert window.calibration_tab.current_review.scope.trial_id == trial_ids[0]
        assert window.algorithm_tab.active_trial_id() == trial_ids[0]
        assert tuple(window._selected_trials) == membership
        assert tab._selected_trial_ids() == trial_ids
        assert tab._manifest is checked
        window.calibration_tab.start_s.setValue(0.2)
        window.calibration_tab._emit_window("reviewed_window")
        assert tab._manifest is None
        assert not tab.run_button.isEnabled()
        assert tab._session_evidence_snapshot is snapshot
        assert window._methods_session_bridge.validate_reviews(snapshot)
        saved_evidence = snapshot.to_dict()
        saved_reviews = window.calibration_tab.capture_reviews()
        assert window.sessions.save()
    finally:
        window.close()
    restored = _cold_host(tmp_path, "raw")
    assert restored["session_evidence"] == saved_evidence
    assert restored["reviews"] == saved_reviews
    assert restored["evidence_errors"]
    assert restored["state"]["trial_ids"] == list(trial_ids)
    assert restored["displayed"] is None
