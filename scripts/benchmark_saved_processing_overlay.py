"""Read-only exact-current-Processing overlay profile; no session writes."""

import argparse
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from cervical_imu_lab.persistence.session_history import load_session_history
from cervical_imu_lab.persistence.shared_measurements_bundle import load_shared_measurements
from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
from cervical_imu_lab.services.estimator_branches import branch_result, primary_branch_id
from cervical_imu_lab.services.session_verification import session_verification_scope
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.ui.processing_video_overlay import _record_curve, _RunSnapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    app = QApplication([])
    started = perf_counter()
    payload = json.loads((args.snapshot / "payload.json").read_bytes())
    trial = payload["settings"]["algorithm"]["active_trial"]["data"]
    with session_verification_scope() as verification:
        graph = load_session_history(args.snapshot / payload["result_graph"], verify_all=False)
        run = graph["runs"].resolve(graph["current_id"])
        shared = load_shared_measurements(args.snapshot / payload["video"]["shared_measurements_bundle"])
        registry = SharedVideoRegistry()
        # Archive checksum checked by loader. This isolated probe selects only
        # existing indices; the production saved path validates selected record.
        registry.runs = shared["runs"]
        registry.comparisons = shared["comparisons"]
        primary = primary_branch_id(run)
        decoded_s = perf_counter() - started
        print(json.dumps({"input_decode_and_identity_verification_s": decoded_s,
                          "run_id": run.run_id, "trial": trial}), flush=True)
        prewarm_start = perf_counter()
        digest = result_semantic_sha256(run)
        prewarm_s = perf_counter() - prewarm_start
        snapshot = _RunSnapshot(run, verification.fork_receipts())
    print(json.dumps({"additional_source_guard_s": prewarm_s}), flush=True)
    done, output, errors = Event(), [], []
    def worker():
        try:
            output.append(snapshot.prepare(registry, trial, True))
        except Exception as exc:
            errors.append(exc)
        finally:
            done.set()
    loop, timer = QEventLoop(), QTimer()
    timer.setInterval(10)
    ticks = [perf_counter()]
    def tick():
        ticks.append(perf_counter())
        if done.is_set():
            loop.quit()
    timer.timeout.connect(tick)
    worker_thread = Thread(target=worker)
    prepared_start = perf_counter()
    timer.start()
    worker_thread.start()
    loop.exec()
    timer.stop()
    worker_thread.join()
    prepared_s = perf_counter() - prepared_start
    stats = snapshot.verification.statistics()
    result = {"run_id": run.run_id, "trial": trial,
              "input_decode_and_identity_verification_s": decoded_s,
              "additional_source_guard_s": prewarm_s, "saved_prepare_s": prepared_s,
              "measurement_scope": "Isolated exact current Processing source, not a full-tab/app benchmark. "
              "Catalogue resolution includes cold scientific-verification cache preparation; subsequent "
              "source guard and saved preparation reuse verified receipts. Windows file cache uncontrolled.",
              "maximum_qt_gap_s": max(np.diff(ticks)), "verification": stats,
              "available": not errors}
    if errors:
        result["unavailable_reason"] = str(errors[0])
    else:
        (record, curve, reason), added = output[0]
        expected = registry.compare(run, trial, branch_id=primary, run_sha256=digest,
                                    allow_calculation=False)
        assert record == expected and not added
        expected_curve = _record_curve(branch_result(run, primary), trial, expected)
        for actual, wanted in zip(curve, expected_curve, strict=True):
            np.testing.assert_array_equal(actual, wanted)
        assert not curve[0].flags.writeable
        assert snapshot.result is None
        result.update(comparison_sha256=record["comparison_sha256"], frames=len(curve[0]),
                      exact_curve_parity=True, status=reason)
    text = json.dumps(result, indent=2)
    print(text, flush=True)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    app.quit()


if __name__ == "__main__":
    main()
