"""Verify an explicitly supplied rescue and register it with one saved session."""

from __future__ import annotations

import argparse
import json
import time

from cervical_imu_lab.persistence.comparison_bundle import load_comparison_bundle
from cervical_imu_lab.persistence.comparison_compact import load_rescue
from cervical_imu_lab.persistence.methods_recovery import register_recovered_result
from cervical_imu_lab.services.comparison_registry import comparison_execution_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rescue_directory")
    parser.add_argument("session_directory")
    parser.add_argument("--expected-execution", required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    print("Verifying rescued scientific values and original receipt...", flush=True)
    result = load_rescue(args.rescue_directory)
    if comparison_execution_key(result) != args.expected_execution:
        raise ValueError("Rescue does not match the requested execution")
    print(f"Rescue verified in {time.perf_counter() - start:.2f}s; publishing compact bundle...", flush=True)
    bundle = register_recovered_result(args.session_directory, result)
    print("Published. Independently reopening the app-compatible bundle...", flush=True)
    reopened = load_comparison_bundle(bundle)
    if comparison_execution_key(reopened) != args.expected_execution:
        raise ValueError("Published execution changed")
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "execution_key": comparison_execution_key(reopened),
                "completed": reopened.completed_count,
                "failed": reopened.failed_count,
                "elapsed_s": time.perf_counter() - start,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
