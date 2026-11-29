"""Explicitly registered, session-scoped rescued Methods executions.

Sidecars never revise CURRENT or replace an existing session snapshot. Opening
Methods imports them into the ordinary result registry; the next session save
then includes those executions in the portable session itself.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4

from cervical_imu_lab.services.comparison_registry import comparison_execution_key

from .comparison_bundle import load_comparison_bundle
from .comparison_compact import export_compact_bundle
from .hashing import hash_file

SCHEMA = "cervical_imu_lab.methods_recovery.v1"


def register_recovered_result(session_directory, result):
    directory = Path(session_directory).resolve()
    session = json.loads((directory / "session.json").read_text(encoding="utf-8"))
    if session["session_id"] != directory.name:
        raise ValueError("Recovery session identity differs from directory")
    identity = comparison_execution_key(result)
    root = directory / "recovered_methods"
    root.mkdir(exist_ok=True)
    stem = identity.split("@", 1)[1]
    bundle = export_compact_bundle(result, root / f"{stem}.imucmp")
    descriptor = {
        "schema": SCHEMA,
        "session_id": session["session_id"],
        "execution_key": identity,
        "bundle": bundle.name,
        "sha256": hash_file(bundle),
    }
    temporary = root / f".{uuid4().hex}.tmp"
    try:
        temporary.write_text(json.dumps(descriptor, indent=2), encoding="utf-8")
        os.replace(temporary, root / f"{stem}.json")
    finally:
        temporary.unlink(missing_ok=True)
    return bundle


def load_recovered_results(snapshot_root, existing=(), checkpoint=lambda: None):
    snapshot = Path(snapshot_root).resolve()
    if snapshot.parent.name != "snapshots":
        return {}
    session = snapshot.parent.parent
    root = session / "recovered_methods"
    if not root.is_dir():
        return {}
    record = json.loads((session / "session.json").read_text(encoding="utf-8"))
    if record["session_id"] != session.name:
        raise ValueError("Recovery session identity mismatch")
    results = {}
    for path in sorted(root.glob("*.json")):
        checkpoint()
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("schema") != SCHEMA or row.get("session_id") != session.name:
            raise ValueError("Recovery belongs to a different session")
        key = row["execution_key"]
        if key in existing:
            continue  # Already included in the independently verified snapshot.
        bundle = root / row["bundle"]
        if bundle.resolve().parent != root.resolve() or bundle.suffix != ".imucmp":
            raise ValueError("Unsafe Methods recovery bundle path")
        if hash_file(bundle) != row["sha256"]:
            raise ValueError("Recovered Methods bundle changed")
        result = load_comparison_bundle(bundle)
        if comparison_execution_key(result) != key:
            raise ValueError("Recovered Methods execution receipt mismatch")
        results[key] = result
    return results
