"""Keep cyclic Qt-wrapper disposal on the application's GUI thread.

CPython's automatic cycle collector runs in whichever thread allocates next.
With PySide widgets in unreachable cycles, a numerical/I/O worker can therefore
start destroying GUI objects. Qt's deletion locks and the GIL can then deadlock.
Reference counting remains enabled; only automatic *cyclic* collection is
replaced with threshold-based collection from a GUI event-loop timer.
"""

import gc

from PySide6.QtCore import QObject, QThread, QTimer, Slot
from PySide6.QtWidgets import QApplication

from cervical_imu_lab.loading_diagnostics import loading_stage


class GuiGarbageCollector(QObject):
    def __init__(self, app):
        if QThread.currentThread() != app.thread():
            raise RuntimeError("Install GUI garbage collection on the application thread")
        super().__init__(app)
        gc.disable()
        self._collecting = False
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.collect_if_due)
        self.timer.start()
        # Do not re-enable worker-triggered collection while workers wind down.
        app.aboutToQuit.connect(self.timer.stop)

    @Slot()
    def collect_if_due(self):
        if QThread.currentThread() != self.thread():
            raise RuntimeError("Qt wrapper cycles may only be collected on the GUI thread")
        if self._collecting:
            return
        self._collecting = True
        try:
            counts, thresholds = gc.get_count(), gc.get_threshold()
            due = [
                i
                for i, (count, limit) in enumerate(zip(counts, thresholds, strict=True))
                if limit and count > limit
            ]
            if due:
                generation = max(due)
                # A timer callback is diagnostic, not a cancellable load step.
                with loading_stage(f"GUI cyclic collection generation {generation}",
                                   nested_only=True, observe=False):
                    gc.collect(generation)
        finally:
            self._collecting = False


def install_gui_garbage_collector():
    """One process-wide policy per QApplication, before constructing workbenches."""
    app = QApplication.instance()
    if app is None:
        raise RuntimeError("GUI garbage collection requires a QApplication")
    collector = getattr(app, "_cervical_gui_gc", None)
    if collector is None:
        collector = GuiGarbageCollector(app)
        app._cervical_gui_gc = collector
    return collector
