"""Exact run aliases/selection and annotation-only cleanup survive cold Sessions."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from PySide6.QtWidgets import QApplication
from test_analysis_workspace import source

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
from cervical_imu_lab.ui.workbench import WorkbenchWindow

_COLD = r"""
import json, sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.jobs import GenerationJobManager
from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
from cervical_imu_lab.ui.workbench import WorkbenchWindow
def forbidden(*args, **kwargs):
    raise AssertionError("Cold restore computed")
DemoWorkbenchAdapter.compute = forbidden
GenerationJobManager.submit = forbidden
app = QApplication([])
root = Path(sys.argv[1])
w = WorkbenchWindow(DemoWorkbenchAdapter(), root, session_root=root/'library', restore_session=True)
w.sessions.can_close = lambda: True
w.sessions.timer.stop()
w.sessions.recovery_timer.stop()
w.tabs.setCurrentWidget(w.analysis_workspace)
app.processEvents()
print('COLD_CHROME=' + json.dumps({'names': w.chrome.names.names,
    'selected': w.analysis_workspace.source_selector.currentData(),
    'label': w.chrome.selector.currentText(),
    'result': result_semantic_sha256(w.analysis_workspace.result),
    'tabs': [w.tabs.tabText(i) for i in range(w.tabs.count())]}))
w.close()
"""


def test_run_alias_cold_reopen_and_requested_annotation_cleanup(qtbot, tmp_path):
    result = replace(source.__wrapped__(), run_id="RUN-20260912-091547-96815dd15b")
    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    try:
        assert window.sessions.new("Alias preservation", "imu")
        window.sessions.timer.stop()
        window.sessions.recovery_timer.stop()
        analysis = window.analysis_workspace
        window.ledger.commit(result)
        analysis.register_result(result, select=True)
        analysis.register_result(replace(result, run_id="RUN-20260912-105000-other", generation_id=2))
        window.tabs.setCurrentWidget(analysis)
        QApplication.processEvents()
        analysis.open_view("distributions")
        assert analysis.refresh_scientific_preview()
        visible = [item.get_text() for item in analysis._canvas.figure.texts if item.get_visible()]
        assert not any(text.startswith(("run:", "Cohort n=")) or " · frame: " in text for text in visible)
        # Private-use presentation hides these annotations; evidence stays in metadata.
        assert not any("DIAGNOSTIC" in text or "NOT CLEAN PUBLICATION" in text for text in visible)
        assert analysis.figure_message.isHidden()
        assert analysis.view_mode.isHidden()
        expected = {
            "names": dict(window.chrome.names.names),
            "selected": analysis.source_selector.currentData(),
            "label": window.chrome.selector.currentText(),
            "result": result_semantic_sha256(result),
            "tabs": [window.tabs.tabText(i) for i in range(window.tabs.count())],
        }
        assert window.sessions.save()
    finally:
        window.close()
    process = subprocess.run(
        [sys.executable, "-c", _COLD, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    actual = json.loads(
        next(
            line.removeprefix("COLD_CHROME=")
            for line in process.stdout.splitlines()
            if line.startswith("COLD_CHROME=")
        )
    )
    assert actual == expected
