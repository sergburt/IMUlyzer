"""Bounded synthetic before/after benchmark; never opens or saves a user session.

Run with PYTHONPATH=src. The baseline preview cache is read from Git HEAD;
scientific rendering uses the same current shared Publication engine in both arms.
"""

import argparse
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import perf_counter
from types import ModuleType

import numpy as np

from cervical_imu_lab.services import preview_snapshot, stage14_publication
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
from cervical_imu_lab.services.session_verification import session_verification_scope
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def source():
    time = np.linspace(0, 1, 1001)
    traces = {f"E1_{index}": index * 10 * time for index in range(1, 5)}
    positions = np.zeros((len(time), 8, 3))
    positions[100:110, 2] = np.nan
    return RunResult(
        generation_id=1, run_id="synthetic-preview-benchmark", mode=RunMode.COMMITTED,
        evidence_tier=EvidenceTier.EXPLORATORY, algorithm_name="Fixture", algorithm_version="1",
        frame="body-relative external sensor centres", position_unit="mm", angle_unit="deg",
        time_s=time, positions=positions, orientations_deg=np.zeros((len(time), 8)),
        signal_series={}, trial_series=traces, metrics={}, parameters={},
        diagnostics={"per_trial_summary": {
            name: {"series": "E1", "direction": "E-to-F" if index < 3 else "F-to-E",
                   "extension_to_flexion_phase_endpoint_deg": float(values[-1])}
            for index, (name, values) in enumerate(traces.items(), 1)}},
        arrays={"phase_fraction": time}, source_hashes={"fixture": "a" * 64},
        context={"synthetic_metadata": [list(range(32)) for _ in range(20000)]},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    relative = "local app/src/cervical_imu_lab/services/preview_snapshot.py"
    baseline_code = subprocess.check_output(["git", "show", f"HEAD:{relative}"], text=True)
    baseline_revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    baseline = ModuleType(preview_snapshot.__name__)
    baseline.__package__ = preview_snapshot.__package__
    exec(compile(baseline_code, "<HEAD-preview_snapshot>", "exec"), baseline.__dict__)
    result = source()
    analysis = replace(make_analysis_specification(result), statistics_policy="legacy_stage14_v1")
    report = {"kind": "synthetic, not a full-session benchmark", "baseline_revision": baseline_revision,
              "source_sha256": analysis.source_sha256, "samples": len(result.time_s),
              "metadata_scalars": 640000, "measurements": {}}
    service = stage14_publication.Stage14PublicationService()
    original_hash = stage14_publication._uncached_result_sha256
    try:
        for label, module in (("before", baseline), ("after", preview_snapshot)):
            sys.modules[preview_snapshot.__name__] = module
            cache = module.PreviewCache()
            with session_verification_scope():
                original_hash(result)  # Warm ordinary encoder/imports equally in both arms.
                stage14_publication._result_sha256(result)
                if label == "after":
                    cache.retain_verification()
            calls = []

            def counted(value, calls=calls):
                calls.append(1)
                return original_hash(value)

            stage14_publication._uncached_result_sha256 = counted
            started = perf_counter()
            figure, spec = prepare_preview(service, result, analysis, "external_angle_overlay_total",
                                           Event(), cache=cache)
            first = perf_counter() - started
            source_time = cache.timings["source_preparation_s"]
            started = perf_counter()
            again, repeated_spec = prepare_preview(
                service, result, analysis, "external_angle_overlay_total", Event(), cache=cache,
                existing_figure=figure, existing_specification=spec if label == "after" else None)
            warm = perf_counter() - started
            assert again is figure and repeated_spec.sha256 == spec.sha256
            report["measurements"][label] = {
                "first_preview_s": first, "first_source_preparation_s": source_time,
                "cached_preview_s": warm, "full_scientific_hash_calls": len(calls),
                "figure_specification_sha256": spec.sha256,
            }
            figure.clear()
            stage14_publication._uncached_result_sha256 = original_hash
    finally:
        sys.modules[preview_snapshot.__name__] = preview_snapshot
        stage14_publication._uncached_result_sha256 = original_hash
    assert (report["measurements"]["before"]["figure_specification_sha256"]
            == report["measurements"]["after"]["figure_specification_sha256"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
