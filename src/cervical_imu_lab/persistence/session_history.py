"""Indexed, independently readable RUN history for new session snapshots.

An entry is a descriptor, never a transparent numerical proxy. Resolving an
exact ID returns a normal RunResult after owned-byte, codec and descriptor checks.
Strict callers also recompute scientific identities; trusted local Fast load
reuses saved identities without claiming deep verification. Legacy files are unchanged.
Saving carries every unvisited prior artifact forward byte-for-byte.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
import weakref
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult

from .tracking_bundle import SCHEMA as TRACKING_SCHEMA
from .tracking_bundle import load_tracking_bundle, save_tracking_bundle

SCHEMA = "cervical_imu_lab.session_history_catalog.v1"
_MAX_INDEX_BYTES = 32 * 1024**2
_MAX_ENTRIES = 10_000
_MAX_ARTIFACT_BYTES = 8 * 1024**3
_MAX_TEXT = 4096
_CONTRACTS = ("cervical_imu_lab.run_result_bundle.v1", "stage14.figure_result.v1")


class HistoryIntegrityError(ValueError):
    pass


class HistoryMissingInput(FileNotFoundError):
    pass


def _check_digest(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise HistoryIntegrityError("Invalid history SHA-256")
    return value


def _text(value, name):
    if not isinstance(value, str) or len(value) > _MAX_TEXT:
        raise HistoryIntegrityError(f"Invalid history {name}")
    return value


def _positive_size(value, name):
    if type(value) is not int or not 0 < value <= _MAX_ARTIFACT_BYTES:
        raise HistoryIntegrityError(f"Invalid history {name}")
    return value


def _safe_path(root, relative):
    if not isinstance(relative, str) or "\\" in relative:
        raise HistoryIntegrityError("Invalid history artifact path")
    parts = PurePosixPath(relative).parts
    if not parts or PurePosixPath(relative).is_absolute() or any(p in {".", ".."} or ":" in p for p in parts):
        raise HistoryIntegrityError("History artifact escapes its snapshot")
    candidate = root
    for part in parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise HistoryIntegrityError("History artifacts cannot be symlinks")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise HistoryIntegrityError("History artifact escapes its snapshot")
    return candidate


def _receipt_path(root, receipt, folder):
    digest = _check_digest(receipt.get("sha256"))
    if receipt.get("artifact") != f"{folder}/{digest}.zip":
        raise HistoryIntegrityError("History artifact name does not match its byte identity")
    if receipt.get("codec") != TRACKING_SCHEMA:
        raise HistoryIntegrityError("Unsupported history artifact codec")
    _positive_size(receipt.get("bytes"), "artifact size")
    _positive_size(receipt.get("uncompressed_bytes"), "uncompressed size")
    return _safe_path(root, receipt["artifact"])


def _verified_spool(path, receipt, checkpoint):
    """Decode the same owned bytes that were verified, not a subsequently reopened path."""
    if not path.is_file():
        raise HistoryMissingInput(f"Missing history artifact: {path}")
    if path.stat().st_size != receipt["bytes"]:
        raise HistoryIntegrityError(f"History artifact size mismatch: {path.name}")
    stream = tempfile.SpooledTemporaryFile(max_size=16 * 1024**2)
    digest, count = hashlib.sha256(), 0
    try:
        with path.open("rb") as source:
            while block := source.read(1024**2):
                checkpoint()
                count += len(block)
                if count > receipt["bytes"]:
                    raise HistoryIntegrityError(f"History artifact changed while reading: {path.name}")
                digest.update(block)
                stream.write(block)
        if count != receipt["bytes"] or digest.hexdigest() != receipt["sha256"]:
            raise HistoryIntegrityError(f"History artifact checksum mismatch: {path.name}")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            if sum(row.file_size for row in archive.infolist()) != receipt["uncompressed_bytes"]:
                raise HistoryIntegrityError(f"History archive size receipt mismatch: {path.name}")
        stream.seek(0)
        checkpoint()
        return stream
    except BaseException:
        stream.close()
        raise


def _scientific_identities(result):
    from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
    from cervical_imu_lab.services.scientific_identity import _result_sha256

    return run_result_semantic_sha256(result), _result_sha256(result)


@dataclass(frozen=True, slots=True)
class RunHistoryDescriptor:
    run_id: str
    generation_id: int
    completed_at: datetime
    algorithm_name: str
    algorithm_version: str
    mode: RunMode
    evidence_tier: EvidenceTier
    frame: str
    position_unit: str
    angle_unit: str
    trial_ids: tuple[str, ...]
    warnings: tuple[str, ...]
    artifact: str
    artifact_sha256: str
    size_bytes: int
    uncompressed_bytes: int
    bundle_sha256: str
    publication_sha256: str

    @property
    def selected_trial_count(self):
        return len(self.trial_ids)

    @property
    def receipt(self):
        return {
            "artifact": self.artifact,
            "sha256": self.artifact_sha256,
            "bytes": self.size_bytes,
            "uncompressed_bytes": self.uncompressed_bytes,
            "codec": TRACKING_SCHEMA,
        }

    def to_dict(self):
        return {
            "run_id": self.run_id,
            "generation_id": self.generation_id,
            "completed_at": self.completed_at.isoformat(),
            "algorithm_name": self.algorithm_name,
            "algorithm_version": self.algorithm_version,
            "mode": self.mode.value,
            "evidence_tier": self.evidence_tier.value,
            "frame": self.frame,
            "position_unit": self.position_unit,
            "angle_unit": self.angle_unit,
            "trial_ids": list(self.trial_ids),
            "warnings": list(self.warnings),
            "receipt": self.receipt,
            "identities": {_CONTRACTS[0]: self.bundle_sha256, _CONTRACTS[1]: self.publication_sha256},
            "dependencies": [],  # This version stores self-contained RUN artifacts.
        }

    @classmethod
    def from_dict(cls, row, root):
        if not isinstance(row, dict) or row.get("dependencies") != []:
            raise HistoryIntegrityError("Unsupported history entry/dependencies")
        if set(row) != {
            "run_id",
            "generation_id",
            "completed_at",
            "algorithm_name",
            "algorithm_version",
            "mode",
            "evidence_tier",
            "frame",
            "position_unit",
            "angle_unit",
            "trial_ids",
            "warnings",
            "receipt",
            "identities",
            "dependencies",
        }:
            raise HistoryIntegrityError("History descriptor fields differ from its schema")
        receipt = row["receipt"]
        if not isinstance(receipt, dict):
            raise HistoryIntegrityError("Invalid history storage receipt")
        _receipt_path(root, receipt, "history_runs")
        identities = row["identities"]
        if not isinstance(identities, dict) or set(identities) != set(_CONTRACTS):
            raise HistoryIntegrityError("History scientific identity contracts are incomplete")
        if type(row["generation_id"]) is not int or row["generation_id"] < 0:
            raise HistoryIntegrityError("Invalid history generation")
        for key in ("trial_ids", "warnings"):
            if not isinstance(row[key], list) or len(row[key]) > _MAX_ENTRIES:
                raise HistoryIntegrityError(f"Invalid history {key}")
            for value in row[key]:
                _text(value, key)
        if len(set(row["trial_ids"])) != len(row["trial_ids"]):
            raise HistoryIntegrityError("Duplicate history trial ID")
        try:
            return cls(
                _text(row["run_id"], "RUN ID"),
                row["generation_id"],
                datetime.fromisoformat(_text(row["completed_at"], "completion time")),
                _text(row["algorithm_name"], "algorithm name"),
                _text(row["algorithm_version"], "algorithm version"),
                RunMode(row["mode"]),
                EvidenceTier(row["evidence_tier"]),
                _text(row["frame"], "frame"),
                _text(row["position_unit"], "position unit"),
                _text(row["angle_unit"], "angle unit"),
                tuple(row["trial_ids"]),
                tuple(row["warnings"]),
                receipt["artifact"],
                receipt["sha256"],
                receipt["bytes"],
                receipt["uncompressed_bytes"],
                _check_digest(identities[_CONTRACTS[0]]),
                _check_digest(identities[_CONTRACTS[1]]),
            )
        except (TypeError, ValueError) as exc:
            raise HistoryIntegrityError(f"Invalid history descriptor: {exc}") from exc


RunHistoryEntry = RunHistoryDescriptor


class RunHistoryCatalogue(Mapping):
    """Descriptor catalogue with explicit exact-ID resolution and bounded ownership.

    Iteration yields IDs only. ``items()/values()`` inherited from Mapping will
    resolve entries; startup must instead inspect ``descriptors`` and resolve its
    chosen active closure once. Numerical APIs never receive descriptor objects.
    """

    def __init__(
        self, root, descriptors, *, max_cached_runs=3, max_cache_bytes=512 * 1024**2,
        checkpoint=None, verification="deep"
    ):
        if verification not in {"fast", "deep"}:
            raise ValueError("Unknown history verification policy")
        self.verification = verification
        self.root = Path(root).resolve()
        self.descriptors = MappingProxyType(dict(descriptors))
        self.max_cached_runs = max(0, int(max_cached_runs))
        self.max_cache_bytes = max(0, int(max_cache_bytes))
        self._checkpoint = checkpoint or (lambda: None)
        self._cache = OrderedDict()
        # Reuse a sealed result held by a workspace even if too large for the
        # catalogue's strong LRU. No ownership or historical data is discarded.
        self._live = weakref.WeakValueDictionary()
        self._cache_bytes = 0
        self._states = {identity: "unloaded" for identity in descriptors}
        self._lock = threading.RLock()

    def __iter__(self):
        return iter(self.descriptors)

    def __len__(self):
        return len(self.descriptors)

    def __contains__(self, identity):
        # collections.abc.Mapping's default would call __getitem__/resolve.
        return identity in self.descriptors

    def __getitem__(self, identity):
        return self.resolve(identity)

    def descriptor(self, identity):
        return self.descriptors[identity]

    def state(self, identity):
        return self._states[identity]

    def resident_values(self):
        with self._lock:
            return tuple(value for value, _ in self._cache.values())

    def resolve_many(self, identities):
        return {identity: self.resolve(identity) for identity in dict.fromkeys(identities)}

    def verify_files(self):
        for entry in self.descriptors.values():
            self._checkpoint()
            path = _receipt_path(self.root, entry.receipt, "history_runs")
            with _verified_spool(path, entry.receipt, self._checkpoint):
                pass  # Byte integrity only; an unloaded descriptor is not scientific verification.

    def resolve(self, identity):
        from concurrent.futures import CancelledError

        from cervical_imu_lab.loading_diagnostics import loading_stage
        from cervical_imu_lab.services.immutable_result import seal_result

        with self._lock:
            descriptor = self.descriptors[identity]
            self._states[identity] = "loading"
            try:
                self._checkpoint()
                path = _receipt_path(self.root, descriptor.receipt, "history_runs")
                with _verified_spool(path, descriptor.receipt, self._checkpoint) as stream:
                    cached = self._cache.get(identity)
                    result = self._live.get(identity)
                    if result is None:
                        decoded = load_tracking_bundle(stream)
                        with loading_stage("Seal owned immutable RUN"):
                            result = seal_result(decoded, checkpoint=self._checkpoint)
                        del decoded
                        from .canonical_json import cooperative_json_scope

                        with cooperative_json_scope(self._checkpoint):
                            self._verify_result(result, descriptor, deep=self.verification == "deep")
                        if self.verification == "fast":
                            from cervical_imu_lab.services.immutable_result import bind_saved_identities

                            bind_saved_identities(
                                result, artifact_sha256=descriptor.artifact_sha256,
                                identities=dict(zip(_CONTRACTS, (
                                    descriptor.bundle_sha256, descriptor.publication_sha256,
                                ), strict=True)),
                            )
                        self._live[identity] = result
                self._checkpoint()
                if cached is None:
                    # Conservative working-set estimate, not an exact RSS measurement.
                    weight = descriptor.uncompressed_bytes * 4
                    if self.max_cached_runs and weight <= self.max_cache_bytes:
                        self._cache[identity] = (result, weight)
                        self._cache_bytes += weight
                        while (
                            len(self._cache) > self.max_cached_runs
                            or self._cache_bytes > self.max_cache_bytes
                        ):
                            old, (_, old_weight) = self._cache.popitem(last=False)
                            self._cache_bytes -= old_weight
                            self._states[old] = "verified_evicted"
                else:
                    self._cache.move_to_end(identity)
                self._states[identity] = (
                    "verified_resident" if identity in self._cache else "verified_evicted"
                )
                return result
            except HistoryMissingInput:
                self._states[identity] = "missing"
                raise
            except CancelledError:
                self._states[identity] = "cancelled"
                raise
            except BaseException:
                self._states[identity] = "invalid"
                raise

    @staticmethod
    def _verify_result(result, descriptor, *, deep=True):
        if not isinstance(result, RunResult) or result.run_id != descriptor.run_id:
            raise HistoryIntegrityError("History artifact has a different RUN identity")
        facts = (
            result.generation_id,
            result.completed_at,
            result.algorithm_name,
            result.algorithm_version,
            result.mode,
            result.evidence_tier,
            result.frame,
            result.position_unit,
            result.angle_unit,
            tuple(result.trial_series),
            tuple(result.warnings),
        )
        declared = (
            descriptor.generation_id,
            descriptor.completed_at,
            descriptor.algorithm_name,
            descriptor.algorithm_version,
            descriptor.mode,
            descriptor.evidence_tier,
            descriptor.frame,
            descriptor.position_unit,
            descriptor.angle_unit,
            descriptor.trial_ids,
            descriptor.warnings,
        )
        if facts != declared:
            raise HistoryIntegrityError(f"History descriptor disagrees with saved RUN: {descriptor.run_id}")
        expected = (descriptor.bundle_sha256, descriptor.publication_sha256)
        if deep and _scientific_identities(result) != expected:
            raise HistoryIntegrityError(f"History scientific identity mismatch: {descriptor.run_id}")


def _receipt(path, relative):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            digest.update(block)
    with zipfile.ZipFile(path) as archive:
        uncompressed = sum(row.file_size for row in archive.infolist())
    return {
        "artifact": relative,
        "sha256": digest.hexdigest(),
        "bytes": path.stat().st_size,
        "uncompressed_bytes": uncompressed,
        "codec": TRACKING_SCHEMA,
    }


def _write_artifact(value, root, folder, checkpoint):
    checkpoint()
    destination = root / folder
    destination.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".history-", suffix=".zip", dir=destination)
    os.close(fd)
    temporary = Path(temporary)
    try:
        save_tracking_bundle(value, temporary)
        checkpoint()
        receipt = _receipt(temporary, "")
        receipt["artifact"] = f"{folder}/{receipt['sha256']}.zip"
        target = _receipt_path(root, receipt, folder)
        if target.exists():
            with _verified_spool(target, receipt, checkpoint):
                pass
        else:
            os.replace(temporary, target)
        return receipt
    finally:
        temporary.unlink(missing_ok=True)


def _copy_artifact(previous, descriptor, root, checkpoint):
    receipt = descriptor.receipt
    source = _receipt_path(previous.root, receipt, "history_runs")
    target = _receipt_path(root, receipt, "history_runs")
    target.parent.mkdir(parents=True, exist_ok=True)
    with _verified_spool(source, receipt, checkpoint) as owned:
        if target.exists():
            with _verified_spool(target, receipt, checkpoint):
                pass
            return
        fd, temporary = tempfile.mkstemp(prefix=".carry-forward-", dir=target.parent)
        temporary = Path(temporary)
        try:
            with os.fdopen(fd, "wb") as output:
                while block := owned.read(1024**2):
                    checkpoint()
                    output.write(block)
                output.flush()
                os.fsync(output.fileno())
            with _verified_spool(temporary, receipt, checkpoint):
                pass
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


def save_session_history(graph, index_path, *, previous=None, checkpoint=None):
    """Write a new indexed snapshot, unioning all untouched prior history.

    The caller's SessionStore transaction owns staging/commit/cleanup. This
    function publishes its index only after all described files verify. Never
    point it at an existing snapshot/index to migrate in place.
    """
    checkpoint = checkpoint or (lambda: None)
    index_path = Path(index_path).resolve()
    if index_path.exists():
        raise FileExistsError(index_path)
    root = index_path.parent
    root.mkdir(parents=True, exist_ok=True)
    supplied = graph.get("runs")
    if isinstance(supplied, RunHistoryCatalogue):
        if previous is not None and previous is not supplied:
            raise HistoryIntegrityError("Ambiguous prior RUN catalogues")
        previous = supplied
        supplied = {item.run_id: item for item in supplied.resident_values()}
    if not isinstance(supplied, Mapping):
        raise HistoryIntegrityError("History save requires a materialized RUN mapping")
    entries = dict(previous.descriptors) if previous is not None else {}
    if len(set(entries) | set(supplied)) > _MAX_ENTRIES:
        raise HistoryIntegrityError("History entry count exceeds safety limit")
    for identity, result in supplied.items():
        checkpoint()
        if not isinstance(result, RunResult) or result.run_id != identity:
            raise HistoryIntegrityError("History key differs from its RUN identity")
        if identity in entries:
            RunHistoryCatalogue._verify_result(result, entries[identity])
            continue
        # Older/live producers can still supply mutable JSON provenance. The
        # codec must clone mutable lists on each reference when reopening; a
        # full video embedded in many trial/estimator contexts then expands to
        # gigabytes despite a small deduplicated ZIP. RUN evidence is immutable
        # by contract: seal a PRIVATE snapshot before encoding, as we already
        # do on resolution. Packed tuple buffers can safely be shared by the
        # decoder. Never change the caller's result, skip verification, or raise
        # the memory limit. Already sealed RUNs are returned unchanged.
        from cervical_imu_lab.services.immutable_result import seal_result

        result = seal_result(result, checkpoint=checkpoint)
        scientific = _scientific_identities(result)
        receipt = _write_artifact(result, root, "history_runs", checkpoint)
        entries[identity] = RunHistoryDescriptor(
            identity,
            result.generation_id,
            result.completed_at,
            result.algorithm_name,
            result.algorithm_version,
            result.mode,
            result.evidence_tier,
            result.frame,
            result.position_unit,
            result.angle_unit,
            tuple(result.trial_series),
            tuple(result.warnings),
            receipt["artifact"],
            receipt["sha256"],
            receipt["bytes"],
            receipt["uncompressed_bytes"],
            *scientific,
        )
    if previous is not None:
        for entry in previous.descriptors.values():
            checkpoint()
            _copy_artifact(previous, entry, root, checkpoint)
    state = {name: value for name, value in graph.items() if name != "runs"}
    _validate_references(state, entries)
    state_receipt = _write_artifact(state, root, "history_state", checkpoint)
    payload = {
        "schema": SCHEMA,
        "state": state_receipt,
        "runs": [entries[identity].to_dict() for identity in sorted(entries)],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) > _MAX_INDEX_BYTES:
        raise HistoryIntegrityError("History index exceeds safety limit")
    fd, temporary = tempfile.mkstemp(prefix=".history-index-", dir=root)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
        checkpoint()
        os.replace(temporary, index_path)
    finally:
        temporary.unlink(missing_ok=True)
    return index_path


def _validate_references(state, entries):
    if not isinstance(state, dict) or "runs" in state:
        raise HistoryIntegrityError("Invalid history workspace state")
    ids = [state.get(key) for key in ("current_id", "publication_current_id", "stage_k_run_id")]
    for key in ("ledger_ids", "kept_preview_ids", "comparison_source_ids"):
        ids.extend(state.get(key, ()))
    ids.extend(row[1] for row in state.get("publication_sources", ()))
    if any(identity is not None and identity not in entries for identity in ids):
        raise HistoryIntegrityError("Workspace selection refers to a missing history descriptor")


def load_session_history(
    index_path, *, verify_all=True, max_cached_runs=3, max_cache_bytes=512 * 1024**2,
    checkpoint=None, verification="deep"
):
    checkpoint = checkpoint or (lambda: None)
    path = Path(index_path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > _MAX_INDEX_BYTES:
        raise HistoryIntegrityError("Missing, symlinked or oversized history index")

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise HistoryIntegrityError("Duplicate history JSON key")
            result[key] = value
        return result

    payload = json.loads(path.read_bytes(), object_pairs_hook=unique_pairs)
    if (
        not isinstance(payload, dict)
        or set(payload) != {"schema", "state", "runs"}
        or payload["schema"] != SCHEMA
    ):
        raise HistoryIntegrityError("Unsupported session history index schema")
    if not isinstance(payload["runs"], list) or len(payload["runs"]) > _MAX_ENTRIES:
        raise HistoryIntegrityError("Invalid history entry inventory")
    root, descriptors = path.parent.resolve(), {}
    for row in payload["runs"]:
        checkpoint()
        descriptor = RunHistoryDescriptor.from_dict(row, root)
        if not descriptor.run_id or descriptor.run_id in descriptors:
            raise HistoryIntegrityError("Duplicate or empty history RUN ID")
        descriptors[descriptor.run_id] = descriptor
    state_receipt = payload["state"]
    if not isinstance(state_receipt, dict):
        raise HistoryIntegrityError("Invalid history state receipt")
    state_path = _receipt_path(root, state_receipt, "history_state")
    with _verified_spool(state_path, state_receipt, checkpoint) as owned:
        state = load_tracking_bundle(owned)
    _validate_references(state, descriptors)
    catalogue = RunHistoryCatalogue(
        root,
        descriptors,
        max_cached_runs=max_cached_runs,
        max_cache_bytes=max_cache_bytes,
        checkpoint=checkpoint,
        verification=verification,
    )
    if verify_all:
        catalogue.verify_files()
    return {**state, "runs": catalogue}


def deep_verify_saved_history(index_path, *, checkpoint=None, verified_artifacts=None):
    """Fresh decode: never audit using Fast-load receipts or live cached objects.

    Optional deduplication belongs to ONE import operation after each snapshot's
    file integrity was checked. It is not a persistent trust/approval flag.
    """
    checkpoint = checkpoint or (lambda: None)
    verified = verified_artifacts if verified_artifacts is not None else set()
    graph = load_session_graph(index_path, verify_all=True, max_cached_runs=0,
                               checkpoint=checkpoint, verification="deep")
    runs = graph["runs"]
    count = 0
    if isinstance(runs, RunHistoryCatalogue):
        for identity, descriptor in runs.descriptors.items():
            checkpoint()
            key = descriptor
            if key not in verified:
                result = runs.resolve(identity)
                del result
                checkpoint()
                verified.add(key)
            count += 1
    else:
        for result in runs.values():
            checkpoint()
            _scientific_identities(result)
            count += 1
    return count


def load_session_graph(path, **kwargs):
    """Dispatch only the explicit indexed envelope; legacy ZIP readers stay strict."""
    path = Path(path)
    if path.suffix.casefold() == ".json":
        return load_session_history(path, **kwargs)
    graph = load_tracking_bundle(path)
    # Legacy archives still decode once through their strict codec; sealing is
    # a private in-memory preparation, never a rewrite of historical evidence.
    if isinstance(graph, dict) and isinstance(graph.get("runs"), Mapping):
        from cervical_imu_lab.services.immutable_result import seal_result

        checkpoint = kwargs.get("checkpoint") or (lambda: None)
        graph["runs"] = {key: seal_result(value, checkpoint=checkpoint)
                         for key, value in graph["runs"].items()}
    return graph
