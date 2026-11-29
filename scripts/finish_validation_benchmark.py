"""Finish an interrupted repeat benchmark using its completed samples only.

Recheck the current implementation against retained V1-V4 outputs, and compare
cold archive saves using the pre-change store at the explicitly supplied Git ref.
"""

import argparse
import json
import statistics
import subprocess
import time
import types
from pathlib import Path

from cervical_imu_lab.persistence.comparison_bundle import load_comparison_bundle
from cervical_imu_lab.persistence.shared_measurements_bundle import load_shared_measurements
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle
from cervical_imu_lab.persistence.validation_reports import ValidationReportStore
from cervical_imu_lab.services.validation_progress import ValidationProgress
from cervical_imu_lab.services.validation_report import generate_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--baseline-store-ref", required=True)
    args = parser.parse_args()
    store = ValidationReportStore(args.report.parent)
    retained = store.load(args.report.stem)
    assets = retained["frozen_inputs"]
    run = load_tracking_bundle(store.root / store.asset_path(assets["run"]))
    datasets = [load_shared_measurements(store.root / store.asset_path(row)) for row in assets["datasets"]]
    methods = [load_comparison_bundle(store.root / store.asset_path(row)) for row in assets["methods"]]
    control = ValidationProgress()
    report = generate_report(run, datasets, methods, retained["settings"], progress=control)
    control.finish("Completed")
    for stage in ("V1", "V2", "V3", "V4"):
        assert report["sections"][stage] == retained["sections"][stage], stage
    performance = control.snapshot()
    print(f"Final implementation: {performance['elapsed_s']:.3f}s; retained V1-V4 exactly match", flush=True)
    before = [json.loads(p.read_text())["seconds"] for p in sorted(args.samples.glob("before-*.json"))]
    after = [json.loads(p.read_text())["seconds"] for p in sorted(args.samples.glob("after-*.json"))]
    after.append(performance["elapsed_s"])
    old_store = types.ModuleType("baseline_validation_store")
    source = subprocess.check_output(
        [
            "git",
            "show",
            args.baseline_store_ref + ":local app/src/cervical_imu_lab/persistence/validation_reports.py",
        ],
        text=True,
        encoding="utf-8",
    )
    exec(compile(source, "baseline_validation_store.py", "exec"), old_store.__dict__)
    save_times = {}
    for name, producer in (("before", old_store.ValidationReportStore), ("after", ValidationReportStore)):
        print(f"Cold save: {name}", flush=True)
        destination = args.samples / (name + "-cold-save")
        destination.mkdir(exist_ok=False)
        started = time.perf_counter()
        kwargs = {"progress": ValidationProgress()} if name == "after" else {}
        saved = producer(destination).save(report, run, datasets, methods, **kwargs)
        save_times[name] = time.perf_counter() - started
        assert ValidationReportStore(destination).load(saved["report_sha256"]) == saved
        if kwargs:
            kwargs["progress"].finish("Completed")
            performance["cold_save"] = kwargs["progress"].snapshot()
    result = {
        "run_id": run.run_id,
        "run_sha256": report["run_sha256"],
        "dataset_ids": report["dataset_ids"],
        "settings": report["settings"],
        "before_s": before,
        "after_s": after,
        "cold_save_s": save_times,
        "generation_time_saved_percent": 100 * (1 - statistics.median(after) / statistics.median(before)),
        "full_generation_and_cold_save_saved_percent": 100
        * (
            1
            - (statistics.median(after) + save_times["after"])
            / (statistics.median(before) + save_times["before"])
        ),
        "verification": (
            "Initial paired passes asserted exact scientific equality including missingness and provenance; "
            "excludes timestamp, generator code hash and report digest. Final implementation additionally "
            "matches saved V1-V4 exactly. Both cold saves pass reload/integrity checks."
        ),
        "repeat_note": (
            "One completed baseline and two paired optimized passes retained; redundant second baseline "
            "stopped. Final implementation measured once more. No interrupted sample included."
        ),
        "performance": performance,
    }
    (args.samples / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "performance"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
