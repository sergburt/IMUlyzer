"""Diagnostics must survive failure, remain readable, and not change measurements."""

import json
from pathlib import Path

import pytest
from PySide6.QtWidgets import QPlainTextEdit, QComboBox

from cervical_imu_lab.video.processing_log import CURRENT, ENV_DIRECTORY, ProcessingLog, measure, read_events, report
from cervical_imu_lab.video.backends.neural import IsolatedNeuralRuntimeClient
from cervical_imu_lab.video.backends.neural_lifecycle import frame_spool
from test_video_neural_acceptance import _ipc_request, _runtime_manifest
from test_video_neural_lifecycle import LOCKING_WORKER


def test_nested_spans_errors_and_partial_rows(tmp_path):
    log = ProcessingLog(tmp_path / "logs", "test")
    token = CURRENT.set(log)
    try:
        with measure("outer"):
            with measure("inner", frames=3):
                pass
        with pytest.raises(ValueError, match="original"):
            with measure("failed_stage"):
                raise ValueError("original")
    finally:
        CURRENT.reset(token)
    with log.path.open("a") as stream:
        stream.write('{"incomplete":')
    rows = read_events(log.directory)
    ends = {row["stage"]: row for row in rows if row["event"] == "end"}
    assert ends["outer"]["elapsed_s"] >= ends["inner"]["elapsed_s"] >= 0
    assert ends["inner"]["parent"] == ends["outer"]["span"]
    assert ends["failed_stage"]["error"] == "original"
    text = report(log.directory)
    assert "Nested stages overlap" in text and "failed_stage" in text
    assert "Completed stage totals" in text


def test_log_io_failure_does_not_change_computation(tmp_path):
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("keep")
    log = ProcessingLog(blocker, "test")
    token = CURRENT.set(log)
    try:
        with measure("compute"):
            value = 2 + 3
    finally:
        CURRENT.reset(token)
    assert value == 5 and log.disabled and blocker.read_text() == "keep"


def test_corrected_passes_have_holder_direction_and_frame_costs(tmp_path, monkeypatch):
    from test_video_tapnext_corrections import test_corrected_worker_loads_model_once_and_uses_memmap_views
    log = ProcessingLog(tmp_path / "logs", "worker")
    token = CURRENT.set(log)
    try:
        # Existing scientific assertions still verify baseline, pass identity and memmap use.
        test_corrected_worker_loads_model_once_and_uses_memmap_views(tmp_path, monkeypatch)
    finally:
        CURRENT.reset(token)
    rows = read_events(log.directory)
    passes = [r for r in rows if r["stage"] == "correction_inference" and r["event"] == "end"]
    assert len(passes) == 3
    assert all(r["holder"] == "S1" and r["elapsed_s"] >= 0 for r in passes)
    assert [r["direction"] for r in passes] == ["forward", "reverse", "forward"]
    assert [r["frames"] for r in passes] == [4, 4, 2]
    costs = [r for r in rows if r["stage"] == "tapnext_frame_costs"]
    assert len(costs) == 4 and sum(r["frames"] for r in costs) == 15
    assert all(r["model_call_s"] >= 0 and r["output_copy_s"] >= 0 for r in costs)


@pytest.mark.parametrize("terminal", ["success", "failure", "cancelled"])
def test_application_attempt_logs_all_outcomes(qtbot, tmp_path, monkeypatch, terminal):
    from cervical_imu_lab.video.backends.tapnext import TAPNextTracker
    from test_video_tracking_progress import (
        test_neural_worker_progress_never_completes_before_gui_acceptance,
        test_neural_worker_failure_or_cancellation_never_emits_result_or_completion,
    )
    root = tmp_path / "diagnostics"
    monkeypatch.setenv("CERVICAL_IMU_PROCESSING_LOG_ROOT", str(root))
    if terminal == "success":
        test_neural_worker_progress_never_completes_before_gui_acceptance(qtbot, tmp_path, monkeypatch, TAPNextTracker)
    else:
        test_neural_worker_failure_or_cancellation_never_emits_result_or_completion(
            qtbot, tmp_path, monkeypatch, TAPNextTracker, terminal)
    rows = read_events(next(root.iterdir()))
    assert rows[-1]["stage"] == "attempt"
    assert rows[-1]["status"] == {"success": "complete", "failure": "failed", "cancelled": "cancelled"}[terminal]
    assert any(r["stage"] == "decode_preprocess_and_write_frame_spool" for r in rows)
    assert CURRENT.get() is None


def test_worker_timeout_retains_separate_parent_child_diagnostics(tmp_path):
    from cervical_imu_lab.video import processing_log
    source = (
        "import os, importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('timing_log', {str(Path(processing_log.__file__).resolve())!r})\n"
        "module = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(module)\n"
        "module.ProcessingLog(os.environ[module.ENV_DIRECTORY], 'worker').event('synthetic_long_pass', 'start')\n"
    ) + LOCKING_WORKER
    manifest = _runtime_manifest(tmp_path, source, timeout_s=2.)
    log = ProcessingLog(tmp_path / "persistent-logs", "application")
    token = CURRENT.set(log)
    try:
        with pytest.raises(TimeoutError):
            with frame_spool("diagnostic_test") as spool:
                IsolatedNeuralRuntimeClient(manifest)(_ipc_request(spool, manifest))
    finally:
        CURRENT.reset(token)
    assert not spool.exists()
    rows = read_events(log.directory)
    assert len(list(log.directory.glob("*.jsonl"))) == 2
    assert any(r["stage"] == "synthetic_long_pass" and r["event"] == "start" for r in rows)
    assert any(r["stage"] == "isolated_worker_wall" and r.get("status") == "failed" for r in rows)


def test_live_log_view_can_reopen_without_changing_tracking(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench
    monkeypatch.setenv("CERVICAL_IMU_PROCESSING_LOG_ROOT", str(tmp_path / "logs"))
    log = ProcessingLog.create(backend="synthetic")
    log.event("test_phase", "end", elapsed_s=1.25, status="complete")
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    before = tab.tracking_result
    tab.processing_log_button.click()
    dialog = tab._processing_log_dialog
    assert "1.250 s" in dialog.findChild(QPlainTextEdit).toPlainText()
    assert dialog.findChild(QComboBox).count() == 1
    dialog.close()
    assert tab._processing_log_dialog is None
    tab.processing_log_button.click()
    assert tab._processing_log_dialog is not None and tab.tracking_result is before
    tab._processing_log_dialog.close()
    tab.shutdown()
