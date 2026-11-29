"""Synthetic tracking-history stage timings; no UI or canonical session access.

Run with PYTHONPATH=src;tests. Every row is a fresh subprocess and temporary
directory. Repeated frames derive from the existing lossless-codec fixture;
these are storage benchmarks, never invented experimental observations.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
from test_tracking_bundle import tracking_result

from cervical_imu_lab.persistence import video_history as history
from cervical_imu_lab.persistence.hashing import hash_file, hash_object
from cervical_imu_lab.services.session_verification import session_verification_scope


def fixture(count, frames):
    original = tracking_result()
    updates = {
        field.name: np.take(getattr(original, field.name), np.arange(frames) % 2, axis=0)
        for field in fields(original)
        if isinstance(getattr(original, field.name), np.ndarray)
    }
    updates.update(frame_indices=np.arange(frames), timestamps_s=np.arange(frames) / 10)
    base = replace(original, **updates)
    values = []
    for index in range(count):
        inputs = {
            "mode": "forward_only",
            "video_sha256": "a" * 64,
            "benchmark_fixture": True,
            "frames": frames,
        }
        metadata = {
            **base.metadata,
            "tracking_revision": {
                "id": f"synthetic-{index:03d}",
                "mode": "forward_only",
                "inputs": inputs,
                "inputs_sha256": hash_object(inputs),
                "created_utc": (datetime(2026, 9, 20, tzinfo=UTC) + timedelta(seconds=index)).isoformat(),
            },
        }
        values.append(replace(base, metadata=metadata))
    return {
        "current": values[-1],
        "by_backend": {"tapnext": values[-1]},
        "tapnext_revisions": values[:-1],
        "tapnext_mode_history": {"forward_only": values},
        "tapnext_selected_revisions": {"forward_only": f"synthetic-{count - 1:03d}"},
    }, values[0]


def measure(count, frames):
    with tempfile.TemporaryDirectory(prefix="cervical-tracking-scaling-") as temporary:
        root = Path(temporary)
        graph, expected = fixture(count, frames)
        index = root / "original" / "index.json"
        start = perf_counter()
        history.save_video_history(graph, index)
        save_seconds = perf_counter() - start
        del graph
        gc.collect()  # Isolated non-Qt process only.
        originals = {
            name: getattr(history, name) for name in ("_verified_spool", "load_tracking_bundle", "_facts")
        }
        stages = {}

        def timed(name):
            def call(*args, **kwargs):
                begin = perf_counter()
                try:
                    return originals[name](*args, **kwargs)
                finally:
                    row = stages.setdefault(name, {"calls": 0, "seconds": 0.0})
                    row["calls"] += 1
                    row["seconds"] += perf_counter() - begin

            return call

        for name in originals:
            setattr(history, name, timed(name))
        passes = []
        try:
            for label in ("first_read_after_write", "warm_repeat"):
                stages.clear()
                with session_verification_scope():
                    begin = perf_counter()
                    loaded = history.load_video_history(index)
                    opened_s = perf_counter() - begin
                    open_stages = json.loads(json.dumps(stages))
                    catalogue = loaded["_history_catalogue"]
                    assert all(catalogue.state(key) == "unloaded" for key in catalogue.descriptors)
                    descriptor = next(iter(catalogue.descriptors.values()))
                    stages.clear()
                    begin = perf_counter()
                    selected = catalogue.resolve(descriptor)
                    selected_s = perf_counter() - begin
                    selected_stages = json.loads(json.dumps(stages))
                for field in fields(expected):
                    wanted = getattr(expected, field.name)
                    if isinstance(wanted, np.ndarray):
                        actual = getattr(selected, field.name)
                        assert actual.dtype == wanted.dtype
                        np.testing.assert_array_equal(actual, wanted)
                assert np.isnan(selected.metadata["missing"])
                np.testing.assert_array_equal(
                    selected.metadata["tapnext_baseline_result"]["confidence"],
                    expected.metadata["tapnext_baseline_result"]["confidence"],
                )
                assert open_stages["load_tracking_bundle"]["calls"] == 1
                assert selected_stages["load_tracking_bundle"]["calls"] == 1
                assert not hasattr(catalogue, "_cache")
                passes.append(
                    {
                        "label": label,
                        "open_s": opened_s,
                        "open_stages": open_stages,
                        "selected_s": selected_s,
                        "selected_stages": selected_stages,
                        "current_state_decodes": 1,
                        "explicit_history_decodes": 1,
                        "missing_observations": int((~selected.valid).sum()),
                    }
                )
            stages.clear()
            begin = perf_counter()
            destination = root / "carried" / "index.json"
            history.save_video_history(loaded, destination, previous=catalogue)
            carry_s = perf_counter() - begin
            assert stages.get("load_tracking_bundle", {}).get("calls", 0) == 0
            for descriptor in catalogue.descriptors.values():
                relative = descriptor.receipt["artifact"]
                assert (destination.parent / relative).read_bytes() == (
                    catalogue.root / relative
                ).read_bytes()
        finally:
            for name, value in originals.items():
                setattr(history, name, value)
        # File-hash repeat is deliberately labelled warm; writing and reading
        # the fixture already populated filesystem caches. No cache purge occurs.
        artifact = catalogue.root / next(iter(catalogue.descriptors.values())).receipt["artifact"]
        file_hash_s = []
        for _ in range(2):
            begin = perf_counter()
            digest = hash_file(artifact)
            file_hash_s.append(perf_counter() - begin)
            assert digest == next(iter(catalogue.descriptors.values())).receipt["sha256"]
        return {
            "revision_count": count,
            "frames_per_revision": frames,
            "sensor_count": 1,
            "fixed_holder_profile": expected.profile.name,
            "snapshot_bytes": sum(path.stat().st_size for path in index.parent.rglob("*") if path.is_file()),
            "save_s": save_seconds,
            "passes": passes,
            "warm_artifact_hash_s": file_hash_s,
            "carry_forward_s": carry_s,
            "carry_forward_historical_decodes": 0,
            "historical_bytes_equal": True,
            "dtype_missingness_equal": True,
            "cold_filesystem_cache_measured": False,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int)
    parser.add_argument("--frames", type=int, default=128)
    args = parser.parse_args()
    if args.count is not None:
        if not 1 <= args.count <= 24 or not 2 <= args.frames <= 2048:
            parser.error("Bounded benchmark: count1..24, frames2..2048")
        print(json.dumps(measure(args.count, args.frames), sort_keys=True))
        return
    for frames in (128, 2048):
        for count in (1, 8, 24):
            completed = subprocess.run(
                [sys.executable, __file__, "--count", str(count), "--frames", str(frames)],
                check=True,
                capture_output=True,
                text=True,
            )
            print(completed.stdout.strip(), flush=True)


if __name__ == "__main__":
    main()
