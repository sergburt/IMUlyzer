"""Complete an internal, non-release TAP pack after isolated inference succeeds.

Input profiles must already be staged in output/profiles/{torch,jax}. Checkpoints
are copied, never moved or altered. The research registrations remain untouched.
Relative registrations allow the candidate to move without the original machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assemble(output, runtime_root, evidence):
    if (output / "runtimes").exists() or (output / "checkpoints").exists():
        raise FileExistsError("Refusing to overwrite an assembled candidate")
    audit = json.loads((evidence / "audit.json").read_text(encoding="utf-8"))
    if len(audit["models"]) != 8:
        raise ValueError("Expected the eight explicitly audited TAP configurations")
    required = sum(m["bytes"] for m in audit["models"])
    if shutil.disk_usage(output).free < required + 3_000_000_000:
        raise ValueError("Insufficient space while preserving a 3 GB reserve")
    prepared = []
    for model in audit["models"]:
        if not model["manifest_matches"] or not model["official_object_matches"]:
            raise ValueError("Checkpoint provenance is incomplete")
        manifest_file = runtime_root / model["manifest"]
        if sha(manifest_file) != model["manifest_sha256"]:
            raise ValueError("Research registration changed since audit")
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        resolution = payload["model_options"]["resolution"]
        smoke_file = evidence / "inference" / f"{model['backend']}-{resolution}.json"
        smoke = json.loads(smoke_file.read_text(encoding="utf-8"))
        if (smoke["checkpoint_sha256"] != model["sha256"] or not smoke.get("isolated_runtime")
                or not any(c["resolution"] == resolution for c in smoke["cases"])):
            raise ValueError("Missing checkpoint-bound isolated inference")
        profile = "jax" if model["backend"] == "tapir_online" else "torch"
        candidate = json.loads((output / "profiles" / profile / "candidate.json").read_text(encoding="utf-8"))
        if candidate["repository_commit"] != model["repository_commit"]:
            raise ValueError("Candidate source commit differs from the model audit")
        prepared.append((model, payload, profile, smoke_file))
    checkpoints = output / "checkpoints"
    checkpoints.mkdir()
    records = []
    for model, payload, profile, smoke_file in prepared:
        source = Path(payload["checkpoint_path"])
        target = checkpoints / model["checkpoint"]
        shutil.copy2(source, target)
        if sha(target) != model["sha256"]:
            raise ValueError("Checkpoint copy hash mismatch")
        registration = output / "runtimes" / model["manifest"]
        registration.parent.mkdir(parents=True, exist_ok=True)
        prefix = f"../../profiles/{profile}"
        payload.update(
            python_executable=f"{prefix}/python/python.exe",
            worker_script=f"{prefix}/worker_source/cervical_imu_lab/video/backends/neural_worker.py",
            repository_root=f"{prefix}/tapnet",
            checkpoint_path=f"../../checkpoints/{target.name}",
            package_status="internal candidate; NOT cleared for distribution",
        )
        payload["model_options"].pop("installation_smoke_report", None)
        payload["model_options"]["installation_smoke_resolutions"] = [payload["model_options"]["resolution"]]
        registration.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        records.append({"manifest": registration.relative_to(output).as_posix(),
                        "checkpoint_sha256": model["sha256"], "origin": model["origin"],
                        "inference_report_sha256": sha(smoke_file)})
    shutil.copytree(evidence, output / "evidence")
    report = {
        "release_cleared": False,
        "scope": "internal candidate; local synthetic inference, not clean Windows or article reproduction",
        "excluded_upstream": ["CoTracker3", "SpatialTrackerV2"],
        "models": records,
        "open_gates": ["native licence and corresponding-source closure",
                       "distributor/rightsholder approval of proprietary GPU terms and project licensing",
                       "final clean Windows/Public-session qualification explicitly deferred"],
    }
    (output / "package.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate": str(output), "models": len(records), "release_cleared": False}),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    assemble(args.output.resolve(), args.runtime_root.resolve(), args.evidence.resolve())
