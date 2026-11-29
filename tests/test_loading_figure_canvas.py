"""Actual-draw timing preserves the backend's rendering and Qt scheduling."""

import json

import numpy as np
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as BackendCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import QTimer

from cervical_imu_lab import loading_diagnostics as diagnostics
from cervical_imu_lab.ui.loading_figure_canvas import FigureCanvasQTAgg, resume_deferred_figure_draws


@pytest.fixture
def trace(tmp_path, monkeypatch):
    logger = diagnostics.LoadingTrace(tmp_path / "draw.jsonl", interval_s=3600)
    monkeypatch.setattr(diagnostics, "_trace", logger)
    yield logger
    logger.close()


def _rows(trace):
    return [json.loads(line) for line in trace.path.read_text(encoding="utf-8").splitlines()]


def _figure():
    figure = Figure(figsize=(3, 2), dpi=80)
    axes = figure.subplots()
    axes.plot([0, 1, 2, 3], [1, np.nan, 3, 2], label="Signal")
    axes.set(xlabel="Time (s)", ylabel="Angle (deg)", title="Scientific preview")
    axes.legend()
    return figure


def test_queued_draw_of_retired_native_canvas_is_harmless(qtbot, monkeypatch):
    from PySide6.QtCore import QCoreApplication, QEvent
    from shiboken6 import isValid

    canvas = FigureCanvasQTAgg(_figure())
    canvas._draw_pending = True
    canvas._loading_draw_deferred = True
    canvas.deleteLater()
    QCoreApplication.sendPostedEvents(canvas, QEvent.Type.DeferredDelete)
    assert not isValid(canvas)
    monkeypatch.setattr(BackendCanvas, "_draw_idle",
                        lambda *_: pytest.fail("retired canvas reached backend"))
    canvas._draw_idle()
    assert not canvas._draw_pending and not canvas._loading_draw_deferred


def test_canvas_identical_rgba_no_idle_logging_or_global_patch(qtbot, trace):
    expected = BackendCanvas(_figure())
    actual = FigureCanvasQTAgg(_figure())
    qtbot.addWidget(expected)
    qtbot.addWidget(actual)
    initial = len(_rows(trace))
    expected.draw()
    actual.draw()
    assert len(_rows(trace)) == initial
    np.testing.assert_array_equal(np.asarray(actual.buffer_rgba()), np.asarray(expected.buffer_rgba()))
    assert type(expected) is BackendCanvas
    with diagnostics.loading_stage("Restore", observe=False):
        actual.draw()
    np.testing.assert_array_equal(np.asarray(actual.buffer_rgba()), np.asarray(expected.buffer_rgba()))
    draws = [row for row in _rows(trace) if row["stage"] == "Draw scientific figure canvas"]
    assert [row["event"] for row in draws] == ["begin", "end"]
    assert draws[-1]["status"] == "completed"


def test_draw_delegates_once_preserves_return_and_exception(qtbot, trace, monkeypatch):
    canvas = FigureCanvasQTAgg(_figure())
    qtbot.addWidget(canvas)
    calls = []
    token = object()
    monkeypatch.setattr(BackendCanvas, "draw", lambda self: calls.append(self) or token)
    with diagnostics.loading_stage("Restore", observe=False):
        assert canvas.draw() is token
    assert calls == [canvas]
    failure = ValueError("original drawing failure")

    def fail(self):
        calls.append(self)
        raise failure

    monkeypatch.setattr(BackendCanvas, "draw", fail)
    with diagnostics.loading_stage("Restore", observe=False):
        with pytest.raises(ValueError) as caught:
            canvas.draw()
    assert caught.value is failure
    assert calls == [canvas, canvas]
    assert any(row.get("error_type") == "ValueError" for row in _rows(trace))
    assert not trace.active


def test_draw_idle_still_coalesces_and_does_not_run_cancellation_observer(qtbot, trace):
    canvas = FigureCanvasQTAgg(_figure())
    qtbot.addWidget(canvas)
    draws = []
    canvas.mpl_connect("draw_event", lambda event: draws.append(event))
    heartbeat = []

    def forbidden_observer(label):
        raise AssertionError("A Qt callback must not run cancellation observers")

    with diagnostics.loading_observer(forbidden_observer):
        with diagnostics.loading_stage("Restore", observe=False):
            canvas.draw_idle()
            canvas.draw_idle()
            assert draws == []
            QTimer.singleShot(0, lambda: heartbeat.append(True))
            qtbot.waitUntil(lambda: len(draws) == 1 and bool(heartbeat))
    assert len(draws) == 1
    events = [row for row in _rows(trace) if row["stage"] == "Draw scientific figure canvas"]
    assert [row["event"] for row in events] == ["begin", "end"]


def test_restore_defers_idle_paint_without_polling_and_repaints_exactly(qtbot, trace):
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    host = QWidget()
    host._session_restoring = True
    qtbot.addWidget(host)
    canvas = FigureCanvasQTAgg(_figure())
    QVBoxLayout(host).addWidget(canvas)
    draws = []
    canvas.mpl_connect("draw_event", lambda event: draws.append(event))
    host.show()
    canvas.draw_idle()
    qtbot.wait(50)
    assert not draws
    assert canvas._loading_draw_deferred
    assert not canvas._draw_pending  # No zero-timer retry loop.
    host._session_restoring = False
    resume_deferred_figure_draws(host)
    resume_deferred_figure_draws(host)  # Repeated release still coalesces.
    qtbot.waitUntil(lambda: bool(draws))
    assert len(draws) == 1
    assert not canvas._loading_draw_deferred
    first = np.array(canvas.buffer_rgba(), copy=True)
    canvas.draw()
    np.testing.assert_array_equal(first, np.asarray(canvas.buffer_rgba()))


def test_hidden_restore_canvas_redraws_on_show_but_explicit_draw_never_waits(qtbot):
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    host = QWidget()
    qtbot.addWidget(host)
    host._session_restoring = True
    canvas = FigureCanvasQTAgg(_figure())
    QVBoxLayout(host).addWidget(canvas)
    draws = []
    canvas.mpl_connect("draw_event", lambda event: draws.append(event))
    canvas.draw_idle()
    qtbot.wait(30)
    assert canvas._loading_draw_deferred and not draws
    canvas.draw()
    assert len(draws) == 1
    assert not canvas._loading_draw_deferred
    canvas.draw_idle()
    qtbot.wait(30)
    assert canvas._loading_draw_deferred
    host._session_restoring = False
    host.show()
    qtbot.waitUntil(lambda: len(draws) > 1)
    assert not canvas._loading_draw_deferred
