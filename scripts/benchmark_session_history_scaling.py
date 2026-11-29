"""Bounded synthetic history scaling; writes only to a fresh TemporaryDirectory.

Run with the application's Python and PYTHONPATH=src. Each size gets a fresh
subprocess. This measures the persistence backend, not complete UI startup.
All historical file bytes remain verified; only active RUNs are decoded.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

import numpy as np

from cervical_imu_lab.persistence import session_history as history
from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult


def _rss():
    try:
        import psutil
        return psutil.Process().memory_info().rss
    except ImportError:
        if os.name != "nt":
            return None
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        *[(name, ctypes.c_size_t) for name in (
                            "peak_working", "working", "peak_paged", "paged",
                            "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private")]]

        process = ctypes.windll.kernel32.GetCurrentProcess
        process.restype = wintypes.HANDLE
        query = ctypes.windll.psapi.GetProcessMemoryInfo
        query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        return int(counters.working) if query(process(), ctypes.byref(counters), counters.cb) else None


def _run(index, samples):
    t = np.linspace(0.0, 1.0, samples)
    signal = np.sin(t * 5)
    signal[samples // 2] = np.nan
    return RunResult(
        generation_id=index, run_id=f"RUN-{index:03}", mode=RunMode.COMMITTED,
        evidence_tier=EvidenceTier.CORPUS_REGRESSION_VERIFIED,
        algorithm_name="synthetic history benchmark", algorithm_version="1",
        frame="S8-relative physiological", position_unit="mm", angle_unit="deg",
        time_s=t, positions=np.stack((np.zeros((samples, 3)), np.column_stack((t, t * 2, t * 3))), axis=1),
        orientations_deg=np.column_stack((t * 18, t * 9)),
        signal_series={"signal": signal}, trial_series={"E1_1": signal},
        metrics={"rmse": 1.25}, diagnostics={"active_trial": "E1_1"},
        parameters={"smooth": 0.2}, context={}, warnings=("synthetic benchmark",),
        arrays={"valid": np.isfinite(signal)}, source_hashes={"source": "a" * 64},
        completed_at=datetime(2026, 9, 20, tzinfo=UTC) + timedelta(seconds=index),
    )


def measure(count, samples):
    with tempfile.TemporaryDirectory(prefix="cervical-history-scaling-") as temporary:
        root = Path(temporary)
        runs = {value.run_id: value for value in (_run(i, samples) for i in range(count))}
        graph = {
            "runs": runs, "ledger_ids": list(runs), "current_id": "RUN-000",
            "publication_current_id": None, "publication_sources": [],
            "comparison_source_ids": [], "stage_k_run_id": None, "kept_preview_ids": [],
        }
        index = root / "saved" / "history.json"
        start = perf_counter()
        history.save_session_history(graph, index)
        initial_save_s = perf_counter() - start
        del graph, runs
        gc.collect()  # Isolated backend subprocess, not a running Qt process.
        before_rss = _rss()
        calls = []
        load = history.load_tracking_bundle

        def counted(source):
            calls.append(source)
            return load(source)

        history.load_tracking_bundle = counted
        start = perf_counter()
        loaded = history.load_session_history(index, verify_all=True)
        index_s = perf_counter() - start
        catalogue = loaded["runs"]
        state_decodes = len(calls)
        start = perf_counter()
        active = catalogue.resolve("RUN-000")
        active_s = perf_counter() - start
        after_rss = _rss()
        decoded_runs = len(calls) - state_decodes
        before = {key: (entry.artifact_sha256, (catalogue.root / entry.artifact).read_bytes())
                  for key, entry in catalogue.descriptors.items()}
        calls.clear()
        destination = root / "resaved" / "history.json"
        start = perf_counter()
        history.save_session_history({**loaded, "runs": {active.run_id: active}}, destination,
                                     previous=catalogue)
        carry_s = perf_counter() - start
        carry_decodes = len(calls)
        exact = all((destination.parent / catalogue.descriptor(key).artifact).read_bytes() == data
                    and hashlib.sha256(data).hexdigest() == digest
                    for key, (digest, data) in before.items())
        history.load_tracking_bundle = load
        assert decoded_runs == 1 and state_decodes == 1 and carry_decodes == 0 and exact
        assert np.isnan(active.trial_series["E1_1"][samples // 2])
        return {
            "run_count": count, "samples_per_run": samples,
            "snapshot_bytes": sum(path.stat().st_size for path in index.parent.rglob("*") if path.is_file()),
            "initial_save_s": round(initial_save_s, 6),
            "index_and_all_file_verification_s": round(index_s, 6),
            "active_run_resolution_s": round(active_s, 6), "open_total_s": round(index_s + active_s, 6),
            "state_decodes": state_decodes, "run_decodes": decoded_runs,
            "resident_run_count": len(catalogue.resident_values()),
            "rss_before_bytes": before_rss, "rss_after_active_bytes": after_rss,
            "rss_delta_bytes": None if before_rss is None else after_rss - before_rss,
            "carry_forward_s": round(carry_s, 6), "carry_forward_run_decodes": carry_decodes,
            "all_historical_artifacts_byte_identical": exact,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int)
    parser.add_argument("--samples", type=int, default=256)
    args = parser.parse_args()
    if args.count is not None:
        if not 1 <= args.count <= 50 or not 8 <= args.samples <= 4096:
            parser.error("Bounded benchmark: count 1..50, samples 8..4096")
        print(json.dumps(measure(args.count, args.samples), sort_keys=True))
        return
    for count in (1, 5, 20, 50):
        completed = subprocess.run(
            [sys.executable, __file__, "--count", str(count), "--samples", str(args.samples)],
            check=True, capture_output=True, text=True,
        )
        print(completed.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
