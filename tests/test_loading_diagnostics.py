"""Loading logs must diagnose slow work without changing its results or errors."""

import json
from pathlib import Path
from threading import Event, Thread

import pytest

from cervical_imu_lab import loading_diagnostics as diagnostics


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def trace(tmp_path, monkeypatch):
    logger = diagnostics.LoadingTrace(tmp_path / "loading.jsonl", interval_s=3600)
    monkeypatch.setattr(diagnostics, "_trace", logger)
    yield logger
    logger.close()


def test_stage_timings_nesting_failure_and_immediate_flush(trace):
    with diagnostics.loading_stage("Restore"):
        assert rows(trace.path)[-1]["event"] == "begin"
        assert diagnostics.loading_call("Read artifact", lambda: 42) == 42
        with pytest.raises(ValueError, match="private data"):
            with diagnostics.loading_stage("Verify"):
                raise ValueError("private data not to include in log")
    records = rows(trace.path)
    parent = next(row for row in records if row["event"] == "begin" and row["stage"] == "Restore")
    child = next(row for row in records if row["event"] == "begin" and row["stage"] == "Read artifact")
    assert child["parent_id"] == parent["stage_id"]
    assert all("timestamp_utc" in row and row["elapsed_s"] >= 0 for row in records)
    assert all("peak_working_set_mb" in row for row in records)
    assert all(row["peak_working_set_mb"] is None
               or row["peak_working_set_mb"] >= row["working_set_mb"] for row in records)
    failed = next(row for row in records if row.get("status") == "failed")
    assert failed["error_type"] == "ValueError"
    assert failed["duration_s"] >= 0
    assert "private data" not in trace.path.read_text(encoding="utf-8")
    assert not trace.active


def test_watchdog_identifies_blocked_thread_without_locals(trace):
    entered, release = Event(), Event()

    def blocked():
        sensitive_value = "DO_NOT_LOG_PATIENT_DATA"
        with diagnostics.loading_stage("Slow calibration hash"):
            entered.set()
            release.wait(3)
        return sensitive_value

    worker = Thread(target=blocked, name="test-load")
    worker.start()
    try:
        assert entered.wait(2)
        trace.sample()
        record = rows(trace.path)[-1]
        assert record["event"] == "still_loading"
        assert record["active"][0]["stage"] == "Slow calibration hash"
        assert "test-load" in record["stacks"]
        assert any(row["function"] == "blocked" for row in record["stacks"]["test-load"])
        assert "DO_NOT_LOG_PATIENT_DATA" not in trace.path.read_text(encoding="utf-8")
    finally:
        release.set()
        worker.join(3)
    count = len(rows(trace.path))
    trace.sample()
    assert len(rows(trace.path)) == count  # No endless idle application sampling.


def test_diagnostic_failures_cannot_break_application(trace):
    trace.stream.close()  # Simulated disk/handle failure.
    assert diagnostics.loading_call("Still execute", lambda: "okay") == "okay"
    with pytest.raises(RuntimeError, match="original"):
        with diagnostics.loading_stage("Original exception"):
            raise RuntimeError("original")


def test_nested_only_hash_spans_are_quiet_outside_loading(trace):
    with diagnostics.loading_stage("Hash", nested_only=True):
        pass
    assert not any(row["stage"] == "Hash" for row in rows(trace.path))
    with diagnostics.loading_stage("Open session"):
        with diagnostics.loading_stage("Hash", nested_only=True):
            pass
    assert sum(row["event"] == "begin" and row["stage"] == "Hash" for row in rows(trace.path)) == 1


def test_diagnostic_timer_stage_does_not_invoke_cancellation_observer(trace):
    def cancelled(_):
        raise RuntimeError("load cancellation must not escape a Qt timer slot")

    with diagnostics.loading_observer(cancelled):
        with diagnostics.loading_stage("Diagnostic collection", observe=False):
            pass
    assert any(row["stage"] == "Diagnostic collection" for row in rows(trace.path))


def test_per_launch_paths_do_not_overwrite_and_disabled_logging_is_noop(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "_trace", None)
    assert diagnostics.loading_call("No logging", lambda: 7) == 7
    assert diagnostics.loading_log_path() is None
    first = diagnostics.start_loading_log(tmp_path)
    logger = diagnostics._trace
    assert first.parent == tmp_path.resolve()
    assert diagnostics.start_loading_log(tmp_path) == first
    logger.close()
    monkeypatch.setattr(diagnostics, "_trace", None)
    second = diagnostics.start_loading_log(tmp_path)
    diagnostics._trace.close()
    assert first != second
    assert first.is_file() and second.is_file()


def test_closed_trace_stops_heartbeat_thread(trace):
    trace.close()
    trace.worker.join(1)
    assert not trace.worker.is_alive()
    assert rows(trace.path)[-1]["event"] == "log_closed"


def test_workbench_log_action_opens_only_the_log_folder(qtbot, monkeypatch, tmp_path, trace):
    from PySide6.QtGui import QDesktopServices

    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    paths = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: paths.append(url.toLocalFile()) or True)
    window.loading_log_action.trigger()
    assert [Path(path) for path in paths] == [trace.path.parent]
    assert any(row["stage"] == "Build workspace tabs" for row in rows(trace.path))
    window.sessions.can_close = lambda: True
    window.close()
