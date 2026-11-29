"""Read-only saved-session preparation benchmark, without creating a GUI.

Uses the production private snapshot lease and metadata preparation path. Never
sets the last-opened pointer, modifies a session or resolves a numerical RUN.
This measures preparation, not window construction, drawing or user responsiveness.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import MethodType, SimpleNamespace
from unittest.mock import patch

from cervical_imu_lab.persistence.session_history import RunHistoryCatalogue
from cervical_imu_lab.persistence.session_store import SessionStore
from cervical_imu_lab.persistence.verified_files import verified_file_hashes
from cervical_imu_lab.ui.session_controller import SessionController


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("session_id")
    parser.add_argument("--revision", type=int)
    args = parser.parse_args()
    library = args.library.resolve(strict=True)
    # Avoid even library initialization: this diagnostic can only read an
    # existing store. All production reads still use the normal strict API.
    store = object.__new__(SessionStore)
    store.root = library
    original = library / "items" / args.session_id / "CURRENT.json"
    before = sha256(original.read_bytes()).hexdigest()
    owner = SimpleNamespace(store=store)
    owner._prepare_owned_snapshot = MethodType(SessionController._prepare_owned_snapshot, owner)
    prepared = None
    started = perf_counter()
    try:
        with verified_file_hashes(), patch.object(
            RunHistoryCatalogue, "resolve", side_effect=AssertionError("Metadata path decoded a RUN")
        ):
            outcome = SessionController._prepare_open(owner, args.session_id, args.revision)
            prepared = outcome[-1]
            elapsed = perf_counter() - started
            catalogue = prepared.graph["_history_catalogue"]
            assert prepared.metadata_only
            assert all(catalogue.state(identity) == "unloaded" for identity in catalogue)
            assert sha256(original.read_bytes()).hexdigest() == before
            print(json.dumps({
                "phase": "verified_private_snapshot_and_metadata_preparation",
                "seconds": round(elapsed, 3), "revision": outcome[3]["revision"],
                "run_descriptors": len(catalogue), "numerical_runs_loaded": 0,
                "snapshot_files": len(prepared.files),
                "snapshot_bytes": sum((prepared.root / name).stat().st_size for name in prepared.files),
                "original_current_sha256": before,
                "scope": "No GUI construction, drawing, raw-input or numerical RUN loading",
            }, sort_keys=True))
    finally:
        if prepared is not None and prepared.snapshot_lease is not None:
            prepared.snapshot_lease.close()


if __name__ == "__main__":
    main()
