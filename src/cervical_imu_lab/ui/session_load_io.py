"""Cancellable preparation before any live workspace is replaced.

Only data operations run in the worker. Qt installation remains on the GUI thread.
Cancellation is cooperative: native archive reads may need to finish before the
worker reaches a checkpoint. The old workspace stays intact throughout preparation.
"""

from concurrent.futures import CancelledError
from contextvars import ContextVar, copy_context
from threading import Event, get_ident
from time import monotonic

from PySide6.QtCore import QEventLoop, Qt, QThread, QTimer
from PySide6.QtWidgets import QProgressDialog

from cervical_imu_lab.loading_diagnostics import loading_event, loading_observer, loading_stage

_current = ContextVar("session_load_io", default=None)


def load_checkpoint():
    """Cooperative check usable by pure-data preparation on either thread."""
    runner = _current.get()
    if runner is not None:
        runner.checkpoint()


def load_data(label, function, *args, **kwargs):
    """Explicit pure-data boundary; never pass widget operations here."""
    runner = _current.get()
    if runner is None or get_ident() != runner.ui_thread:
        return function(*args, **kwargs)
    return runner.run(label, function, *args, **kwargs)


class _Worker(QThread):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.context = copy_context()
        self.value = self.error = None

    def run(self):
        try:
            self.value = self.context.run(self.operation)
        except BaseException as exc:
            self.error = exc


class _LoadDialog(QProgressDialog):
    def reject(self):
        if self.cancel_allowed:
            self.request_cancel()

    def closeEvent(self, event):  # noqa: N802
        if self.cancel_allowed:
            self.request_cancel()
        event.ignore()


class SessionLoadIO:
    def __init__(self, window):
        self.window = window
        self.ui_thread = get_ident()
        self.cancel = Event()
        self.started = monotonic()
        self.stage = "Preparing saved session"
        self.state = "Running"
        self.dialog = _LoadDialog(self.stage, "Cancel", 0, 0, window)
        self.dialog.cancel_allowed = True
        self.dialog.request_cancel = self.request_cancel
        self.dialog.canceled.connect(self.request_cancel)
        self.dialog.setWindowTitle("Loading session")
        self.dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.dialog.setMinimumDuration(0)
        self.dialog.setAutoClose(False)
        self.dialog.setAutoReset(False)
        self.timer = QTimer(self.dialog)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.refresh)

    def request_cancel(self):
        if self.dialog.cancel_allowed:
            self.cancel.set()
            self.state = "Cancelling at next safe checkpoint"
            self.dialog.show()
            self.refresh()

    def checkpoint(self):
        if self.cancel.is_set():
            raise CancelledError("Session loading cancelled; previous workspace retained")

    def observe(self, label):
        # Also called in the worker: never touch Qt here.
        self.checkpoint()
        self.stage = label

    def refresh(self):
        note = ("Previous workspace retained" if self.dialog.cancel_allowed
                else "Installing verified state; cancellation is no longer available")
        self.dialog.setLabelText(
            f"{self.state} · {self.stage}\nElapsed: {monotonic() - self.started:.0f} s\n{note}"
        )

    def __enter__(self):
        self.context_token = _current.set(self)
        self.observer = loading_observer(self.observe)
        self.observer.__enter__()
        self.dialog.show()
        self.timer.start()
        loading_event("Session loading started")
        return self

    def verify(self, operation):
        return load_data("Verify exact result identity", operation)

    def run(self, label, function, *args, discard_result=None, **kwargs):
        self.observe(label)
        self.refresh()
        loop = QEventLoop()
        def operation():
            # Preserve the explicit pure-data boundary in the timing log. This
            # also captures CAD/source preparation and copies whose caller is
            # otherwise recorded only as a GUI wait.
            with loading_stage(label):
                return function(*args, **kwargs)

        worker = _Worker(operation)
        worker.finished.connect(loop.quit)
        worker.start()
        loop.exec()
        worker.wait()
        error, value = worker.error, worker.value
        # A deferred Qt deletion must not keep another copy/owner of a large
        # decoded graph or its load context alive. Release on the GUI thread,
        # after the worker has stopped; delivered values/errors stay local.
        worker.operation = worker.context = worker.value = worker.error = None
        worker.deleteLater()
        # Cancellation wins over delivery of a completed preparation.
        try:
            self.checkpoint()
        except BaseException:
            if error is None and discard_result is not None:
                discard_result(value)
            raise
        if error is not None:
            raise error
        return value

    def begin_install(self, *, cancellable=False):
        self.checkpoint()
        self.dialog.cancel_allowed = cancellable
        if not cancellable:
            self.dialog.setCancelButton(None)
        self.stage = "Installing verified workspace"
        self.refresh()

    def begin_commit(self):
        self.checkpoint()
        self.dialog.cancel_allowed = False
        self.dialog.setCancelButton(None)
        self.stage = "Committing verified workspace"
        self.refresh()

    def __exit__(self, kind, *_args):
        self.state = "Completed" if kind is None else (
            "Cancelled" if issubclass(kind, CancelledError) else "Failed"
        )
        loading_event(f"Session loading {self.state.lower()}")
        self.timer.stop()
        self.dialog.hide()
        self.dialog.deleteLater()
        self.observer.__exit__(kind, *_args)
        _current.reset(self.context_token)
