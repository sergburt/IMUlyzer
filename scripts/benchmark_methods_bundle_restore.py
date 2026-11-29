"""Measure a saved Methods bundle without executing any scientific pipeline."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from time import perf_counter

from cervical_imu_lab.persistence.comparison_bundle import load_comparison_bundle
from cervical_imu_lab.persistence.comparison_compact import export_compact_bundle
from cervical_imu_lab.services.comparison_registry import comparison_execution_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle")
    args = parser.parse_args()
    started = perf_counter()
    result = load_comparison_bundle(args.bundle)
    restored = perf_counter()
    key = comparison_execution_key(result)
    for _ in range(10000):
        if comparison_execution_key(result) != key:
            raise AssertionError("Unstable immutable receipt")
    identities = perf_counter()
    with tempfile.TemporaryDirectory(prefix="methods-reuse-benchmark-") as directory:
        copied = export_compact_bundle(result, Path(directory) / "copied.imucmp")
        size = copied.stat().st_size
        copied_at = perf_counter()
    print(
        json.dumps(
            {
                "execution_key": key,
                "records": len(result.records),
                "load_verify_seconds": restored - started,
                "10000_identity_reads_seconds": identities - restored,
                "verified_reuse_save_seconds": copied_at - identities,
                "bundle_bytes": size,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
