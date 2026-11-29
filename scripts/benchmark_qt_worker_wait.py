"""Bounded, synthetic GIL-wait diagnostic; no application/session data or writes."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Event
from time import perf_counter, thread_time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from benchmark_session_restore import wait_for_qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


def measure(kind, count):
    release = Event()

    def worker():
        release.wait()
        started, cpu = perf_counter(), thread_time()
        digest = sha256()
        for _ in range(count):
            digest.update(b"x" * 64)
        return {"digest": digest.hexdigest(), "worker_cpu_s": thread_time() - cpu,
                "worker_wall_s": perf_counter() - started}

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(worker)
        started, waits = perf_counter(), 0
        release.set()
        while not future.done():
            (QTest.qWait if kind == "qtest" else wait_for_qt)(50)
            waits += 1
        return {"kind": kind, "updates": count, "update_bytes": 64, "waits": waits,
                "elapsed_s": perf_counter() - started, **future.result()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--updates", type=int, default=1000000)
    args = parser.parse_args()
    if not 1 <= args.updates <= 2000000:
        parser.error("--updates must be between 1 and 2000000")
    app = QApplication([])
    results = [measure(kind, args.updates) for kind in ("eventloop", "qtest", "eventloop", "qtest")]
    assert len({item["digest"] for item in results}) == 1
    for result in results:
        print(json.dumps(result), flush=True)
    app.quit()


if __name__ == "__main__":
    main()
