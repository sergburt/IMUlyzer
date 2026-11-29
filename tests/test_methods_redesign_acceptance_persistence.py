"""Independent save-close-fresh-process Methods preservation acceptance."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import QApplication
from test_analysis_workspace import source
from test_imu_comparison_figures import _configuration, _matched_dataset, _result

from cervical_imu_lab.estimation.comparison_runner import comparison_result_identity_sha256
from cervical_imu_lab.estimation.comparison_specs import ComparisonFamily, OrientationEstimator, ScopeKind
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.methods_figures import specify
from cervical_imu_lab.ui.workbench import WorkbenchWindow

_FRESH_PROCESS = r'''
import json
import sys
from pathlib import Path
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from cervical_imu_lab.estimation.comparison_runner import comparison_result_identity_sha256
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.jobs import GenerationJobManager
from cervical_imu_lab.services.methods_figures import specify
from cervical_imu_lab.ui import workbench

def forbidden(*args, **kwargs):
    raise AssertionError("Cold Methods restore attempted computation")

root = Path(sys.argv[1])
workbench.QSettings = lambda *args, **kwargs: QSettings(
    str(root / "child-settings.ini"), QSettings.Format.IniFormat)
DemoWorkbenchAdapter.compute = forbidden
GenerationJobManager.submit = forbidden
app = QApplication([])
window = workbench.WorkbenchWindow(
    DemoWorkbenchAdapter(), root, session_root=root / "library", restore_session=True)
window.sessions.timer.stop()
window.sessions.recovery_timer.stop()
tab = window.imu_comparison_tab
result = tab._result
assert result is not None
assert tab._worker is None and tab._inventory is None
assert not tab.run_button.isEnabled()
assert not window.jobs.is_busy and not window._preview_timer.isActive()
spec = specify(result, str(tab.figure_combo.currentData()), comparator_ids=tab._selected_figure_comparators(),
               c2_unit=str(tab.c2_unit_combo.currentData()))
print("METHODS_FRESH_PROCESS=" + json.dumps({
    "session_id": window.sessions.record["session_id"],
    "state": tab.capture_methods_state(),
    "result_sha256": comparison_result_identity_sha256(result),
    "specification": spec.canonical_payload(),
    "result_family": str(result.manifest.family),
    "result_header": tab.executed_identity.text(),
    "difference": tab.draft_difference_label.text(),
}, sort_keys=True))
window.sessions.can_close = lambda: True
window.close()
'''


def test_differing_draft_and_displayed_result_survive_fresh_process_without_computation(qtbot, tmp_path):
    result = _matched_dataset(_configuration(OrientationEstimator.OFFLINE_VQF_6D)).result
    window = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path,
                             session_root=tmp_path / "library", restore_session=False)
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    try:
        assert window.sessions.new("Independent Methods cold-process fixture", "imu")
        window.algorithm_tab.auto_preview.setChecked(False)
        window.sessions.timer.stop()
        window.sessions.recovery_timer.stop()
        window.resize(1280, 800)
        window.show()
        QApplication.processEvents()
        tab = window.imu_comparison_tab
        parent = source.__wrapped__()
        window.ledger.commit(parent)
        window.analysis_workspace.register_result(parent, select=True)
        result = _result(replace(result.manifest, parent_run=tab.current_parent_run()))
        tab._manifest = result.manifest
        tab._set_result(result.manifest.manifest_sha256, result)
        tab.family_combo.setCurrentIndex(tab.family_combo.findData(str(ComparisonFamily.RECONSTRUCTION)))
        tab.scope_combo.setCurrentIndex(tab.scope_combo.findData(str(ScopeKind.COMPLETE_CORPUS)))
        tab.family_combo.set_checked_data([
            ComparisonFamily.RECONSTRUCTION.value, ComparisonFamily.FIXED_PARAMETER_GRID.value,
        ])
        tab.figure_combo.setCurrentIndex(tab.figure_combo.findData("IMU-C8"))
        tab.result_views.setCurrentIndex(2)
        tab._setup_width = 410
        if tab.comparison_splitter.sizes()[0] > 0:
            tab.toggle_setup_button.click()
        expected_state = json.loads(json.dumps(tab.capture_methods_state()))
        expected_specification = specify(
            result, "IMU-C8", comparator_ids=tab._selected_figure_comparators(),
            c2_unit=str(tab.c2_unit_combo.currentData()),
        ).canonical_payload()
        expected_digest = comparison_result_identity_sha256(result)
        assert expected_state["family"] != str(result.manifest.family)
        assert window.sessions.save()
        session_id = window.sessions.record["session_id"]
    finally:
        window.close()

    completed = subprocess.run(
        [sys.executable, "-c", _FRESH_PROCESS, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen",
             "CERVICAL_IMU_SESSION_ROOT": str(tmp_path / "library")},
        capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    lines = [line for line in completed.stdout.splitlines() if line.startswith("METHODS_FRESH_PROCESS=")]
    assert len(lines) == 1, completed.stdout
    restored = json.loads(lines[0].split("=", 1)[1])
    assert restored["session_id"] == session_id
    assert restored["state"] == expected_state
    assert restored["result_sha256"] == expected_digest
    assert restored["specification"] == expected_specification
    assert restored["result_family"] == str(result.manifest.family)
    assert result.manifest.run_id in restored["result_header"]
    assert "Setup differs" in restored["difference"]
