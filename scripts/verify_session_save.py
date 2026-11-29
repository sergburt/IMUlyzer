"""Read-only source verification; write/reopen a v2 copy in a new temp folder."""

import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter
import zipfile

from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle, save_tracking_bundle
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing workspace/results.zip, read only")
    parser.add_argument("--shared", type=Path, help="Optional saved shared_video_measurements.zip for a seven-trial stress check")
    args = parser.parse_args()
    output = Path(tempfile.mkdtemp(prefix="cervical-session-save-verification-")) / "results.zip"
    started = perf_counter()
    original = load_tracking_bundle(args.source)
    loaded_s = perf_counter() - started
    identities = {key: run_result_semantic_sha256(run) for key, run in original["runs"].items()}
    started = perf_counter()
    save_tracking_bundle(original, output)
    saved_s = perf_counter() - started
    started = perf_counter()
    restored = load_tracking_bundle(output)
    reopened_s = perf_counter() - started
    assert identities == {key: run_result_semantic_sha256(run) for key, run in restored["runs"].items()}
    with zipfile.ZipFile(output) as archive:
        manifest_bytes = archive.getinfo("manifest.json").file_size
    report = {"source": str(args.source), "verified_copy": str(output),
                      "runs": len(identities), "semantic_identities_equal": True,
                      "load_legacy_s": loaded_s, "save_and_verify_s": saved_s, "reopen_s": reopened_s,
                      "original_bytes": args.source.stat().st_size, "new_bytes": output.stat().st_size,
                      "new_manifest_bytes": manifest_bytes}
    if args.shared:
        from cervical_imu_lab.persistence.shared_measurements_bundle import load_shared_measurements
        from cervical_imu_lab.services.processing_geometry import _freeze
        shared = load_shared_measurements(args.shared)
        dataset = next(iter(shared["datasets"].values()))
        metadata = dataset["tracking"]["metadata"]
        graph = {f"trial_{i}": {"tracking_provenance": _freeze(metadata)} for i in range(7)}
        target = output.parent / "seven_trial_provenance.zip"
        started = perf_counter()
        save_tracking_bundle(graph, target)
        elapsed = perf_counter() - started
        restored = load_tracking_bundle(target)
        assert restored == graph
        with zipfile.ZipFile(target) as archive:
            report["seven_trial_stress_check"] = {
                "exact_equality": True, "save_and_verify_s": elapsed,
                "archive_bytes": target.stat().st_size,
                "manifest_bytes": archive.getinfo("manifest.json").file_size,
                "uncompressed_bytes": sum(item.file_size for item in archive.infolist()),
                "output": str(target),
            }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
