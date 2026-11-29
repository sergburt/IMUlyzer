"""Keep snapshot I/O off Qt's thread without moving widget reads into workers.

The synchronous controller API is retained for save-before-close/export callers.
A local event loop delivers paint/timer events while a worker does each I/O stage;
the modal progress window and controller's save guard prevent concurrent edits.
"""

from contextvars import ContextVar
from time import monotonic

from PySide6.QtCore import QEventLoop, QThread, QTimer, Qt
from PySide6.QtWidgets import QProgressDialog

_CURRENT = ContextVar("session_save_io", default=None)


def save_io(label, function, *args, **kwargs):
    runner = _CURRENT.get()
    return function(*args, **kwargs) if runner is None else runner.run(label, function, *args, **kwargs)


class _Worker(QThread):
    def __init__(self, operation):
        super().__init__()
        self.operation = operation
        self.value = self.error = None

    def run(self):
        try:
            self.value = self.operation()
        except BaseException as exc:
            self.error = exc


class _SaveProgressDialog(QProgressDialog):
    locked = True

    def reject(self):
        if not self.locked:
            super().reject()

    def closeEvent(self, event):  # noqa: N802
        if self.locked:
            event.ignore()
        else:
            super().closeEvent(event)


class SessionSaveIO:
    def __init__(self, window):
        self.window = window
        self.started = monotonic()
        self.stage = "Capturing session settings"
        self.dialog = _SaveProgressDialog(self.stage, "", 0, 0, window)
        self.dialog.setWindowTitle("Saving session")
        self.dialog.setCancelButton(None)
        self.dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.dialog.setMinimumDuration(0)
        self.dialog.setAutoClose(False)
        self.dialog.setAutoReset(False)
        self.timer = QTimer(self.dialog)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self.refresh)

    def refresh(self):
        self.dialog.setLabelText(f"{self.stage}\nElapsed: {monotonic() - self.started:.0f} s · Previous save retained until verified")

    def __enter__(self):
        self.token = _CURRENT.set(self)
        self.dialog.show()
        self.timer.start()
        return self

    def run(self, label, function, *args, **kwargs):
        self.stage = label
        self.refresh()
        if hasattr(self.window, "statusBar"):
            self.window.statusBar().showMessage(f"Saving session: {label}")
        loop = QEventLoop()
        worker = _Worker(lambda: function(*args, **kwargs))
        worker.finished.connect(loop.quit)
        worker.start()
        loop.exec()
        worker.wait()  # finished was delivered; never a long wait on Qt's thread.
        error, value = worker.error, worker.value
        worker.deleteLater()
        if error is not None:
            raise error
        return value

    def __exit__(self, *_args):
        self.timer.stop()
        self.dialog.locked = False
        self.dialog.close()
        self.dialog.deleteLater()
        _CURRENT.reset(self.token)
