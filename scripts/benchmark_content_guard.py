"""Read-only before/after benchmark against the checked-in content guard."""

import argparse
import json
import subprocess
from collections import Counter
from dataclasses import fields, is_dataclass
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter, thread_time

import numpy as np

from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle
from cervical_imu_lab.services.session_verification import _content_guard


def profile(value):
    counts = Counter()
    seen = set()

    def visit(v):
        kind = type(v)
        counts[kind.__name__] += 1
        if kind in (str, int, float, bool, type(None)):
            return
        if id(v) in seen:
            counts["shared"] += 1
            return
        seen.add(id(v))
        if isinstance(v, np.ndarray):
            counts["array_bytes"] += v.nbytes
        elif isinstance(v, dict):
            for child in v.values():
                visit(child)
        elif isinstance(v, (list, tuple)):
            for child in v:
                visit(child)
        elif is_dataclass(v):
            for field in fields(v):
                visit(getattr(v, field.name))

    visit(value)
    return dict(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--candidate-only", action="store_true")
    parser.add_argument("--verify-identities", action="store_true")
    parser.add_argument("--baseline-ref", default="5c5e6a46c956d0e3f829b0fe6c9efa5284338882")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Never overwrite a benchmark receipt")
    start = perf_counter()
    run = load_tracking_bundle(args.archive)
    print(f"Loaded {run.run_id} in {perf_counter() - start:.3f}s", flush=True)
    facts = {
        "archive": str(args.archive.resolve()),
        "run_id": run.run_id,
        "load_seconds": perf_counter() - start,
        "fields": {},
    }
    if args.profile_only:
        for f in fields(run):
            facts["fields"][f.name] = profile(getattr(run, f.name))
        print(json.dumps(facts["fields"]), flush=True)
    if not args.profile_only:
        source = subprocess.check_output(
            ["git", "show",
             f"{args.baseline_ref}:local app/src/cervical_imu_lab/services/session_verification.py"],
            text=True,
            encoding="utf-8",
        )
        namespace = {
            "__name__": "cervical_imu_lab.services._baseline_guard",
            "__package__": "cervical_imu_lab.services",
        }
        exec(compile(source, "<baseline-session-verification>", "exec"), namespace)
        facts["baseline_source_sha256"] = sha256(source.encode("utf-8")).hexdigest()
        facts["baseline_ref"] = args.baseline_ref
        functions = (
            (("candidate", _content_guard),)
            if args.candidate_only
            else (("baseline", namespace["_content_guard"]), ("candidate", _content_guard))
        )
        for name, function in functions:
            stats = {}
            print(f"Starting {name} complete Publication content pass", flush=True)
            start = perf_counter()
            cpu = thread_time()
            digest = function(run, equivalent_mappings=True, equivalent_sequences=True, metrics=stats)
            facts[name] = {
                "seconds": perf_counter() - start,
                "cpu_seconds": thread_time() - cpu,
                "guard": digest,
                "metrics": stats,
            }
            print(json.dumps({name: facts[name]}), flush=True)
    if args.verify_identities:
        from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
        from cervical_imu_lab.services.stage14_publication import _uncached_result_sha256

        history = json.loads((args.archive.parent.parent / "history.json").read_text())
        record = next(r for r in history["runs"] if r["run_id"] == run.run_id)
        with args.archive.open("rb") as stream:
            archive_hash = file_digest(stream, "sha256").hexdigest()
        assert archive_hash == record["receipt"]["sha256"]
        verified = {}
        for contract, function in (
            ("cervical_imu_lab.run_result_bundle.v1", run_result_semantic_sha256),
            ("stage14.figure_result.v1", _uncached_result_sha256),
        ):
            print(f"Verify unchanged saved identity: {contract}", flush=True)
            start = perf_counter()
            actual = function(run)
            assert actual == record["identities"][contract]
            verified[contract] = {"sha256": actual, "matches_saved": True, "seconds": perf_counter() - start}
            print(json.dumps(verified[contract]), flush=True)
        facts["saved_identity_verification"] = verified
        facts["archive_sha256"] = archive_hash
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(facts, stream, indent=2)


if __name__ == "__main__":
    main()
