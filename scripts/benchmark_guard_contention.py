"""Read-only SHA stream buffering experiment; never changes the application.

Runs the current guard's exact traversal with a private SHA factory. A bounded
buffer changes update call boundaries, never the bytes entering SHA-256.
Optional --run-archive reads one disposable saved RUN; no artifacts are written.
"""

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import CancelledError
from types import FunctionType, SimpleNamespace

import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from cervical_imu_lab.services.session_verification import _content_guard


class BufferedSHA256:
    limit = 64 * 1024

    def __init__(self, data=b"", *, factory=hashlib.sha256, limit=64 * 1024):
        self.limit = limit
        self.digest = factory()
        self.pending = bytearray()
        self.maximum_pending = 0
        self.input_calls = self.digest_calls = 0
        self.update(data)

    def flush(self):
        if self.pending:
            self.digest.update(self.pending)
            self.digest_calls += 1
            self.pending.clear()

    def update(self, data):
        self.input_calls += 1
        # Actual guard memoryviews are contiguous byte views. Copy medium
        # mutable views now, not at flush, matching update's consumption time.
        if len(data) >= self.limit:
            self.flush()
            self.digest.update(data)
            self.digest_calls += 1
        else:
            if len(self.pending) + len(data) > self.limit:
                self.flush()
            self.pending.extend(data)
            self.maximum_pending = max(self.maximum_pending, len(self.pending))

    def hexdigest(self):
        self.flush()
        return self.digest.hexdigest()


def buffered_guard(limit=64 * 1024):
    namespace = dict(_content_guard.__globals__)
    factory = (lambda: hashlib.sha256()) if limit is None else (lambda: BufferedSHA256(limit=limit))
    # Supports both the original traversal and its production buffered variant,
    # retaining a genuine unbuffered baseline after the prototype is adopted.
    namespace["hashlib"] = SimpleNamespace(sha256=factory)
    namespace["BufferedGuardSHA256"] = lambda **_: factory()
    function = FunctionType(_content_guard.__code__, namespace, _content_guard.__name__,
                            _content_guard.__defaults__, _content_guard.__closure__)
    function.__kwdefaults__ = _content_guard.__kwdefaults__
    return function


def measure(function, value, *, gui_work_ms=0, timer_interval_ms=10, timeout_s=30):
    loop, timer = QEventLoop(), QTimer()
    timer.setInterval(timer_interval_ms)
    done = threading.Event()
    cancel = threading.Event()
    result = {}
    maximum_gap, ticks = 0.0, 0
    previous = time.perf_counter()
    deadline = previous + timeout_s

    def tick():
        nonlocal previous, maximum_gap, ticks
        now = time.perf_counter()
        maximum_gap = max(maximum_gap, now - previous)
        ticks += 1
        previous = now
        if now >= deadline:
            cancel.set()
        until = now + gui_work_ms / 1000
        # Bounded Python work represents GUI callbacks without blocking sleeps.
        while time.perf_counter() < until:
            pass
        if done.is_set():
            loop.quit()

    def work():
        time.sleep(.03)
        started, cpu = time.perf_counter(), time.thread_time()
        def checkpoint():
            if cancel.is_set():
                raise CancelledError("Prototype trial reached its bounded timeout")
        try:
            result["digest"] = function(value, checkpoint, equivalent_mappings=True)
        except CancelledError:
            result["timed_out"] = True
        except BaseException as exc:
            result["error"] = exc
        finally:
            result["wall_s"] = time.perf_counter() - started
            result["worker_cpu_s"] = time.thread_time() - cpu
            done.set()

    timer.timeout.connect(tick)
    worker = threading.Thread(target=work)
    timer.start()
    worker.start()
    loop.exec()
    worker.join()
    timer.stop()
    if "error" in result:
        raise result["error"]
    result.update(maximum_qt_gap_s=maximum_gap, ticks=ticks, gui_work_ms=gui_work_ms,
                  timer_interval_ms=timer_interval_ms)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-archive")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--buffer-kib", nargs="+", type=int, default=[64])
    parser.add_argument("--continuous", action="store_true",
                        help="Compare idle10ms heartbeat with continuous0ms Python callbacks")
    parser.add_argument("--timeout-s", type=float, default=30)
    args = parser.parse_args()
    app = QApplication([])
    if args.run_archive:
        from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle

        value = load_tracking_bundle(args.run_archive)
        name = "selected_saved_run"
    else:
        # Many medium array updates with scalar metadata between each buffer.
        value = {str(i): {"samples": np.arange(4096, dtype=float), "unit": "mm", "valid": True}
                 for i in range(3000)}
        name = "synthetic_medium_arrays"
    expected = _content_guard(value, equivalent_mappings=True)
    implementations = [("legacy_unbuffered", buffered_guard(None)), *[
        (f"buffered_{size}KiB", buffered_guard(size * 1024)) for size in args.buffer_kib]]
    for workload in (0, 1):
        for implementation, function in implementations:
            for repeat in range(args.repeat):
                result = measure(function, value, gui_work_ms=workload,
                                 timer_interval_ms=0 if args.continuous and workload else 10,
                                 timeout_s=args.timeout_s)
                result["equal"] = result.pop("digest", None) == expected
                print(json.dumps({"payload": name, "implementation": implementation,
                                  "repeat": repeat, **result}), flush=True)
                assert result["equal"] or result.get("timed_out")
    del app


if __name__ == "__main__":
    main()
