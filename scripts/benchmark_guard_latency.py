"""Read-only synthetic guard prototype; not an application implementation.

Run this script with QT_QPA_PLATFORM=offscreen and PYTHONPATH=src from local app.
All data is synthetic and no artifacts are written.
"""

import hashlib
import json
import marshal
import threading
import time

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from cervical_imu_lab.services.session_verification import _content_guard


def small_native(value, limit=4096):
    """Bound the work before invoking GIL-held C encoding on a subtree."""
    pending = [value]
    while pending:
        limit -= 1
        if limit < 0:
            return False
        item = pending.pop()
        kind = type(item)
        if kind in (str, bytes):
            limit -= len(item) // 8
        elif kind is dict:
            if len(item) * 2 > limit:
                return False
            for key, child in item.items():
                pending.extend((key, child))
        elif kind in (tuple, list):
            if len(item) > limit:
                return False
            pending.extend(item)
        elif kind not in (int, float, bool, type(None)):
            return False
    return limit >= 0


def bounded_plain_guard(value):
    """Plain-container prototype only; production needs its typed fallback."""
    digest = hashlib.sha256()

    def block(tag, payload):
        digest.update(tag)
        digest.update(str(len(payload)).encode("ascii"))
        digest.update(b":")
        digest.update(payload)

    def visit(item):
        kind = type(item)
        if kind in (str, int, float, bool, type(None)):
            block(b"S", json.dumps(item, ensure_ascii=True).encode("ascii"))
        elif small_native(item):
            block(b"R", marshal.dumps(item, 2))
        elif kind is dict:
            block(b"M", str(len(item)).encode())
            for key, child in item.items():
                visit(key)
                visit(child)
        elif kind in (tuple, list):
            block(b"T" if kind is tuple else b"L", str(len(item)).encode())
            if len(item) > 4096:
                # Fixed content-independent boundaries, never identity-based.
                for offset in range(0, len(item), 256):
                    visit(item[offset : offset + 256])
            else:
                for child in item:
                    visit(child)
        else:
            raise TypeError("prototype supports native containers only")

    visit(value)
    return digest.hexdigest()


def measure(function, value):
    loop = QEventLoop()
    timer = QTimer()
    timer.setInterval(5)
    gaps = []
    previous = time.perf_counter()
    done = threading.Event()
    result = {}

    def sample():
        nonlocal previous
        now = time.perf_counter()
        gaps.append(now - previous)
        previous = now
        if done.is_set():
            loop.quit()

    def work():
        time.sleep(0.03)  # Establish timer observations before entering the guard.
        start = time.perf_counter()
        result["digest"] = function(value)
        result["seconds"] = time.perf_counter() - start
        done.set()

    timer.timeout.connect(sample)
    worker = threading.Thread(target=work)
    timer.start()
    worker.start()
    loop.exec()
    timer.stop()
    worker.join()
    return {"seconds": round(result["seconds"], 4), "maximum_timer_gap_s": round(max(gaps), 4)}


if __name__ == "__main__":
    app = QApplication([])
    flat = [float(index) / 17 for index in range(1_000_000)]
    nested = {"tracking": [flat[index : index + 32] for index in range(0, len(flat), 32)]}
    for name, data in (("flat_1m", flat), ("nested_1m", nested)):
        for implementation, function in (("current", _content_guard), ("bounded", bounded_plain_guard)):
            print(name, implementation, [measure(function, data) for _ in range(3)], flush=True)
