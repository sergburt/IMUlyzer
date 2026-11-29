"""Bounded real Qt input coverage for the opt-in restore benchmark extension."""

import importlib.util
from pathlib import Path

from test_workspace_transaction import window  # noqa: F401


def helper():
    path = Path(__file__).parents[1] / "scripts/benchmark_session_restore.py"
    spec = importlib.util.spec_from_file_location("restore_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exploration_clicks_real_tabs_without_generation_or_saving(window, tmp_path, monkeypatch):  # noqa: F811
    from cervical_imu_lab.services.jobs import GenerationJobManager

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Exploration requested science/save")

    monkeypatch.setattr(GenerationJobManager, "submit", forbidden)
    monkeypatch.setattr(window.adapter, "compute", forbidden)
    monkeypatch.setattr(window.sessions, "save", forbidden)
    monkeypatch.setattr(window.sessions, "save_recovery", forbidden)
    window.resize(1500, 950)
    window.show()
    report = helper().exercise_ui(window, tmp_path, settle_timeout_s=1)
    assert report["success"], "\n".join(report["errors"]) or str(report["preserved"])
    assert len(report["steps"]) == 7
    assert all(row["selected_exact_widget"] for row in report["steps"])
    assert all(report["preserved"].values())
    assert not any(report["pending_after"].values())
    assert (tmp_path / "explored-publication.png").is_file()


def test_exploration_hidden_tab_fails_explicitly_without_selection(window, tmp_path):  # noqa: F811
    selected = window.tabs.currentWidget()
    window.hide()
    report = helper().exercise_ui(window, tmp_path, settle_timeout_s=0)
    assert not report["success"]
    assert "Unsupported tab click target" in report["errors"][0]
    assert window.tabs.currentWidget() is selected


def test_benchmark_cleanup_records_modal_refusal_then_retries(qtbot):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox, QWidget

    class RefusingWindow(QWidget):
        ready = False

        def closeEvent(self, event):  # noqa: N802
            if not self.ready:
                QMessageBox.warning(self, "Cancellation pending", "Read-only worker stopping")
                event.ignore()
            else:
                event.accept()

    dialog_owner = RefusingWindow()
    qtbot.addWidget(dialog_owner)
    dialog_owner.show()
    QTimer.singleShot(20, lambda: setattr(dialog_owner, "ready", True))
    result = helper().close_benchmark_window(dialog_owner, timeout_s=1)
    assert result["closed_safely"] and result["dialogs"]
    assert not result["forced_process_exit_required"]


def test_benchmark_cleanup_refusal_is_bounded(qtbot):
    from PySide6.QtWidgets import QWidget

    class RefusingWindow(QWidget):
        def closeEvent(self, event):  # noqa: N802
            event.ignore()

    dialog_owner = RefusingWindow()
    qtbot.addWidget(dialog_owner)
    result = helper().close_benchmark_window(dialog_owner, timeout_s=0)
    assert not result["closed_safely"]
    assert result["forced_process_exit_required"]


def test_native_event_wait_allows_worker_progress_without_qtest_wait(qtbot, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256
    from threading import Event
    from time import perf_counter

    from PySide6.QtCore import QTimer
    from PySide6.QtTest import QTest

    release = Event()
    payload = b"exact numerical bytes" * 8
    expected = sha256(payload * 10000).hexdigest()

    def worker():
        assert release.wait(2)
        digest = sha256()
        for _ in range(10000):
            digest.update(payload)
        return digest.hexdigest()

    def forbidden(*_args):
        raise AssertionError("Harness must not use GIL-holding QTest.qWait")

    monkeypatch.setattr(QTest, "qWait", forbidden)
    wait = helper().wait_for_qt
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker)
        QTimer.singleShot(1, release.set)
        deadline = perf_counter() + 3
        while not future.done() and perf_counter() < deadline:
            wait(20)
        assert future.done() and future.result() == expected
