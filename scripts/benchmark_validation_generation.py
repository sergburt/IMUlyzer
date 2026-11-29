"""Compare pre-change and current generation on the exact same frozen report inputs.

Outputs only to --output (a new directory); never modifies the source report/library.
The baseline service file must be captured before editing validation_report.py.
"""

import argparse
import importlib.util
import json
import statistics
import time
from pathlib import Path

from cervical_imu_lab.persistence.comparison_bundle import load_comparison_bundle
from cervical_imu_lab.persistence.shared_measurements_bundle import load_shared_measurements
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle
from cervical_imu_lab.persistence.validation_reports import ValidationReportStore
from cervical_imu_lab.services import validation_report
from cervical_imu_lab.services.validation_progress import ValidationProgress


def scientific(report):
    return {
        key: value
        for key, value in report.items()
        if key not in {"created_utc", "report_sha256", "generator", "frozen_inputs"}
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--baseline-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    store = ValidationReportStore(args.report.parent)
    previous = store.load(args.report.stem)
    sources = previous["frozen_inputs"]
    run = load_tracking_bundle(store.root / store.asset_path(sources["run"]))
    datasets = [load_shared_measurements(store.root / store.asset_path(row)) for row in sources["datasets"]]
    methods = [load_comparison_bundle(store.root / store.asset_path(row)) for row in sources["methods"]]
    spec = importlib.util.spec_from_file_location("validation_baseline", args.baseline_source)
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    samples = {"before": [], "after": []}
    reference = None
    for repeat in range(args.repeats):
        # Alternate order to reduce systematic warm-cache bias.
        for name in ("before", "after") if repeat % 2 == 0 else ("after", "before"):
            print(f"{name} {repeat + 1}/{args.repeats}: calculating", flush=True)
            control = ValidationProgress()
            started = time.perf_counter()
            module = baseline if name == "before" else validation_report
            kwargs = {"progress": control} if name == "after" else {}
            report = module.generate_report(run, datasets, methods, previous["settings"], **kwargs)
            seconds = time.perf_counter() - started
            samples[name].append(seconds)
            if reference is None:
                reference = scientific(report)
            assert scientific(report) == reference, "Scientific results/missingness/provenance differ"
            control.finish("Completed")
            (args.output / f"{name}-{repeat + 1}.json").write_text(
                json.dumps({"seconds": seconds, "progress": control.snapshot()}), encoding="utf-8"
            )
            print(f"{name}: {seconds:.3f} seconds; exact scientific equality", flush=True)
    medians = {name: statistics.median(values) for name, values in samples.items()}
    result = {
        "source_report": previous["report_sha256"],
        "run_id": run.run_id,
        "dataset_ids": previous["dataset_ids"],
        "settings": previous["settings"],
        "seconds": samples,
        "medians_s": medians,
        "calculation_time_saved_percent": 100 * (1 - medians["after"] / medians["before"]),
        "exact_scientific_equality": True,
        "scope": (
            "Generation calculation, hashing, report serialization; excludes input loading and archive saving"
        ),
    }
    # Save once to an isolated destination and record the separately measured I/O cost.
    control = ValidationProgress()
    destination = ValidationReportStore(args.output / "saved")
    destination.save(report, run, datasets, methods, progress=control)
    control.finish("Completed")
    result["cold_save"] = control.snapshot()
    (args.output / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
