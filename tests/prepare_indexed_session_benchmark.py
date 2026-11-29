"""Build disposable legacy/indexed benchmark libraries; never migrate user data.

Ancestor manifests are copied solely to preserve SessionStore's history chain;
their historical payloads/artifacts are intentionally not copied. Only the
original head and new indexed head are openable benchmark snapshots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from cervical_imu_lab.persistence.session_history import load_session_history, save_session_history
from cervical_imu_lab.persistence.session_store import SessionStore, _hash, _inventory, _safe_relative
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle
from cervical_imu_lab.services.session_verification import session_verification_scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("session_id")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--video-only",
        action="store_true",
        help="Index only tracking from an already-indexed disposable RUN library",
    )
    args = parser.parse_args()
    canonical = args.canonical.resolve(strict=True)
    requested = args.output.resolve()
    if requested.is_relative_to(canonical) or canonical.is_relative_to(requested):
        raise ValueError("Benchmark output must be separate from canonical library")
    output = requested
    suffix = 1
    while output.exists():
        suffix += 1
        output = requested.with_name(f"{requested.name}-{suffix}")
    output.mkdir(parents=True)
    started = perf_counter()

    def progress(message):
        print(f"{perf_counter() - started:.1f}s {message}", flush=True)

    source = SessionStore(canonical)
    progress("Reading and verifying canonical head, read-only")
    payload, snapshot, record, manifest = source.load_snapshot(args.session_id, include_manifest=True)
    revision = record["revision"]
    item = snapshot.parent.parent
    metadata = [item / "session.json", item / "CURRENT.json", canonical / "last_saved.json"]
    original_metadata = {str(path.relative_to(canonical)): _hash(path) for path in metadata}
    original_manifest_hash = _hash(snapshot / "manifest.json")
    chain = source.history(args.session_id)
    headers = {row["revision"]: snapshot.parent / f"{row['revision']:08d}" / "manifest.json" for row in chain}
    header_hashes = {str(key): _hash(path) for key, path in headers.items()}
    if json.loads((canonical / "last_saved.json").read_text())["session_id"] != args.session_id:
        raise ValueError("Canonical startup pointer is not this session; refusing to invent one")

    def copy_library(name):
        destination = output / name
        target_item = destination / "items" / args.session_id
        target_item.mkdir(parents=True)
        for path in metadata:
            target = destination / path.relative_to(canonical)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)  # Ordinary copy; never hard-link canonical bytes.
        for key, path in headers.items():
            target = target_item / "snapshots" / f"{key:08d}" / "manifest.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        copied_snapshot = target_item / "snapshots" / f"{revision:08d}"
        for relative in manifest["files"]:
            target = copied_snapshot / _safe_relative(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(snapshot / _safe_relative(relative), target)
        store = SessionStore(destination)
        store.load_snapshot(args.session_id)
        return store

    if args.video_only:
        from cervical_imu_lab.persistence.video_history import load_video_history, save_video_history
        from cervical_imu_lab.video.models import TrackingResult

        if Path(payload["result_graph"]).suffix != ".json":
            raise ValueError("Video-only preparation requires an existing indexed RUN graph")
        old_tracking = payload["video"]["tracking_bundle"]
        if Path(old_tracking).suffix == ".json":
            raise ValueError("Video-only source is already indexed")
        indexed = copy_library("indexed-video-library")
        copied_payload, copied_source, _ = indexed.load_snapshot(args.session_id)
        graph = load_tracking_bundle(copied_source / _safe_relative(old_tracking))
        progress("Decoded only original tracking graph; RUNs remain unopened byte copies")
        updated = json.loads(json.dumps(copied_payload))
        updated["video"]["tracking_bundle"] = "video_tracking_history.json"

        def array_receipt(value):
            return {
                field.name: {
                    "dtype": str(array.dtype),
                    "shape": list(array.shape),
                    "sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
                    "nan_count": int(np.isnan(array).sum()) if array.dtype.kind in "fc" else 0,
                }
                for field in fields(value)
                if isinstance((array := getattr(value, field.name)), np.ndarray)
            }

        expected = {}
        for value in [
            *(graph.get("tapnext_revisions") or ()),
            *(item for rows in (graph.get("tapnext_mode_history") or {}).values() for item in rows),
        ]:
            if isinstance(value, TrackingResult):
                identity = (value.metadata.get("tracking_revision") or {}).get("id")
                expected.setdefault(str(identity) if identity else value.backend_id, array_receipt(value))

        def tracking_artifacts(staging):
            for relative in manifest["files"]:
                if relative in ("payload.json", old_tracking):
                    continue
                target = staging / _safe_relative(relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(copied_source / _safe_relative(relative), target)
            save_video_history(graph, staging / updated["video"]["tracking_bundle"])

        with session_verification_scope():
            saved = indexed.save_snapshot(
                args.session_id, updated, tracking_artifacts, expected_revision=revision
            )
            final_payload, final_root, _, final_manifest = indexed.load_snapshot(
                args.session_id, include_manifest=True
            )
            loaded = load_video_history(final_root / final_payload["video"]["tracking_bundle"])
            catalogue = loaded["_history_catalogue"]
            entry_receipts = []
            for descriptor in catalogue.descriptors.values():
                resolved = catalogue.resolve(descriptor)
                identity = (resolved.metadata.get("tracking_revision") or {}).get("id")
                arrays = array_receipt(resolved)
                assert arrays == expected[str(identity) if identity else resolved.backend_id]
                entry_receipts.append({**descriptor.to_dict(), "arrays": arrays})
        unchanged = {
            key: value
            for key, value in manifest["files"].items()
            if key not in ("payload.json", old_tracking)
        }
        assert all(final_manifest["files"][key] == value for key, value in unchanged.items())
        assert _inventory(snapshot) == manifest["files"]
        assert _hash(snapshot / "manifest.json") == original_manifest_hash
        assert all(_hash(canonical / key) == digest for key, digest in original_metadata.items())
        assert all(_hash(headers[int(key)]) == digest for key, digest in header_hashes.items())
        assert _inventory(copied_source) == manifest["files"]
        run_index = json.loads((final_root / final_payload["result_graph"]).read_text())
        report = {
            "schema": "cervical_imu_lab.disposable_tracking_benchmark.v1",
            "purpose": "Disposable benchmark input only; no canonical migration",
            "source_library": str(canonical),
            "source_revision": revision,
            "session_id": args.session_id,
            "source_manifest": manifest,
            "source_metadata_sha256": original_metadata,
            "ancestor_manifest_sha256": header_hashes,
            "indexed_library": str(indexed.root),
            "indexed_revision": saved["revision"],
            "indexed_manifest": final_manifest,
            "tracking_entries": entry_receipts,
            "run_entries_unchanged": run_index["runs"],
            "run_artifact_decodes": 0,
            "non_tracking_artifacts_byte_identical": True,
            "source_and_copied_revision_rechecked_unchanged": True,
            "tracking_arrays_dtype_missingness_verified": True,
            "elapsed_seconds": perf_counter() - started,
        }
        (output / "PREPARATION.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        progress(f"READY {output / 'PREPARATION.json'}")
        return

    legacy = copy_library("legacy-library")
    indexed = copy_library("indexed-library")
    progress(f"Copied revision {revision} twice; older revisions copied as manifest headers only")
    legacy_payload, copied_source, _ = legacy.load_snapshot(args.session_id)
    graph_path = _safe_relative(legacy_payload["result_graph"])
    graph = load_tracking_bundle(copied_source / graph_path)
    progress(f"Decoded original graph containing {len(graph['runs'])} RUNs")
    updated = json.loads(json.dumps(legacy_payload))
    updated.update(schema="cervical_imu_lab.workspace_session.v2", result_graph="workspace/history.json")

    def artifacts(staging):
        for relative in manifest["files"]:
            if relative in ("payload.json", legacy_payload["result_graph"]):
                continue
            target = staging / _safe_relative(relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(copied_source / _safe_relative(relative), target)
        save_session_history(graph, staging / updated["result_graph"])
        progress("Indexed all exact original RUNs and saved both numerical hash contracts")

    progress("Creating only a NEW disposable indexed revision")
    with session_verification_scope() as verification:
        indexed_record = indexed.save_snapshot(
            args.session_id, updated, artifacts, expected_revision=revision
        )
        counters = verification.statistics()
    indexed_payload, indexed_snapshot, _, indexed_manifest = indexed.load_snapshot(
        args.session_id, include_manifest=True
    )
    catalogue = load_session_history(indexed_snapshot / indexed_payload["result_graph"])["runs"]
    # These checks re-read canonical bytes after preparation; no canonical write
    # APIs are called anywhere in this helper.
    if (
        _inventory(snapshot) != manifest["files"]
        or _hash(snapshot / "manifest.json") != original_manifest_hash
    ):
        raise ValueError("Canonical source snapshot changed during preparation")
    if any(_hash(canonical / key) != digest for key, digest in original_metadata.items()):
        raise ValueError("Canonical metadata changed during preparation; review external writer")
    if any(_hash(headers[int(key)]) != digest for key, digest in header_hashes.items()):
        raise ValueError("Canonical history header changed during preparation")
    original_copy = indexed._directory(args.session_id) / "snapshots" / f"{revision:08d}"
    if (
        _inventory(original_copy) != manifest["files"]
        or _hash(original_copy / "manifest.json") != original_manifest_hash
    ):
        raise ValueError("Copied historical revision changed during conversion")
    preserved = {
        key: value
        for key, value in indexed_manifest["files"].items()
        if key in manifest["files"] and key not in ("payload.json", legacy_payload["result_graph"])
    }
    if any(value != manifest["files"][key] for key, value in preserved.items()):
        raise ValueError("Non-RUN artifact changed during conversion")
    report = {
        "schema": "cervical_imu_lab.disposable_indexed_benchmark.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "purpose": "Disposable benchmark input, not user-session migration",
        "canonical_library": str(canonical),
        "session_id": args.session_id,
        "source_revision": revision,
        "source_manifest": manifest,
        "source_manifest_sha256": original_manifest_hash,
        "source_metadata_sha256": original_metadata,
        "ancestor_manifest_sha256": header_hashes,
        "legacy_library": str(legacy.root),
        "legacy_revision": revision,
        "indexed_library": str(indexed.root),
        "indexed_revision": indexed_record["revision"],
        "indexed_manifest": indexed_manifest,
        "indexed_index_sha256": _hash(indexed_snapshot / indexed_payload["result_graph"]),
        "runs": [value.to_dict() for value in catalogue.descriptors.values()],
        "non_run_artifacts_byte_identical": True,
        "canonical_bytes_rechecked_unchanged": True,
        "old_copied_revision_rechecked_unchanged": True,
        "ancestor_payloads_copied": False,
        "payload_changes": {"schema": updated["schema"], "result_graph": updated["result_graph"]},
        "hash_verification": counters,
        "elapsed_seconds": perf_counter() - started,
    }
    (output / "PREPARATION.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    progress(f"READY {output / 'PREPARATION.json'}")


if __name__ == "__main__":
    main()
