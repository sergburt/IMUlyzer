"""Exercise allocation-triggered disposal in a disposable, bounded Qt process."""

import os
import subprocess
import sys


def test_worker_allocations_cannot_collect_widget_cycles():
    script = r"""
import gc
import threading
import time
from PySide6.QtWidgets import QApplication, QWidget, QMenu
from cervical_imu_lab.ui.gui_garbage_collector import install_gui_garbage_collector

app = QApplication([])
guard = install_gui_garbage_collector()
assert install_gui_garbage_collector() is guard
assert not gc.isenabled()
guard.timer.setInterval(10)
main = threading.get_ident()
collections, destroyed, errors = [], [], []
def on_collect(phase, info):
    if phase == 'start':
        collections.append(threading.get_ident())
gc.callbacks.append(on_collect)
gc.set_threshold(20, 2, 2)

class CycleWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.loop = self
        self.menu = QMenu(self)
    def __del__(self):
        destroyed.append(threading.get_ident())

for _ in range(60):
    widget = CycleWidget()
    del widget

def allocate():
    try:
        guard.collect_if_due()
    except RuntimeError:
        errors.append('off-thread collection rejected')
    for _ in range(20):
        for _ in range(2000):
            value = []
            value.append(value)
        time.sleep(.005)

worker = threading.Thread(target=allocate)
worker.start()
heartbeat = 0
deadline = time.monotonic() + 10
while worker.is_alive() and time.monotonic() < deadline:
    app.processEvents()
    heartbeat += 1
    time.sleep(.001)
worker.join(1)
assert not worker.is_alive()
assert collections, 'timer did not reclaim cycles'
gc.collect()  # Final audit on the GUI thread.
assert heartbeat > 5
assert errors == ['off-thread collection rejected']
assert set(collections) == {main}
assert len(destroyed) == 60 and set(destroyed) == {main}
assert not gc.isenabled()
print('GUI-only collection, widget disposal, and heartbeat verified')
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "GUI-only collection" in result.stdout
