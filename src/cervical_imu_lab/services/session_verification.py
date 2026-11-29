"""Verification reuse for sealed RUNs and content-guarded mutable inputs.

Frozen dataclasses do not freeze nested dictionaries or NumPy buffers. Ordinary
inputs therefore fingerprint their current complete content. Only a receipt
from immutable_result's private deep-sealing boundary permits constant-time
reuse; object identity and RUN names alone never prove immutability. The guard is deliberately *not*
a persisted scientific identity. Published hashes retain their original byte
contracts. Load-scoped worker/dispatcher ownership must not outlive its load.
Bounded digest receipts alone may be forked into a workspace-owned cache; each
later lookup still guards the complete current input under the same contract.
The coordinator must retain exclusive ownership while a digest is computed;
pre/post guards cannot make concurrently edited scientific arrays transactional.
"""

from __future__ import annotations

import json
import marshal
import sys
import threading
from collections import Counter, OrderedDict
from collections.abc import Mapping
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from time import perf_counter, thread_time
from types import MappingProxyType

import numpy as np

from cervical_imu_lab.loading_diagnostics import loading_event, loading_stage
from cervical_imu_lab.persistence.canonical_json import cooperative_json_scope

from .guard_hash import BufferedGuardSHA256
from .guard_sequences import scalar_tree_bytes

_scope = ContextVar("session_loading_verification", default=None)
_dispatcher = ContextVar("session_loading_verification_dispatcher", default=None)
_SCALARS = (str, int, float, bool, type(None))
_JSON_MAPPING_CONTRACTS = frozenset({
    "cervical_imu_lab.run_result_bundle.v1",
    "stage14.figure_result.v1",
})


def _content_guard(value, checkpoint=lambda: None, *, equivalent_mappings=False,
                   equivalent_sequences=False, metrics=None) -> str:
    """Conservative structural fingerprint, without scientific serialization.

    Container/type and length framing prevents ambiguous concatenations. Native
    containers use the C marshal encoder (encoding only; never loading
    executable data); numerical buffers bypass scalar Python conversion.
    Unsupported values disable reuse instead of guessing identity. Marshal v2
    avoids reference-count/sharing flags: equal content stays stable when UI
    bindings add or remove references. This is an in-process guard only.

    For the two explicitly declared scientific JSON contracts, mapping wrappers
    and insertion order are not content. Normalizing their traversal lets a
    complete-cohort read-only projection reuse the original verified identity.
    Other contracts retain conservative container distinctions.
    """
    digest = BufferedGuardSHA256(metrics=metrics)
    active = set()

    def block(tag, payload):
        if metrics is not None:
            size = len(payload)
            bucket = "small_payloads" if size < 2048 else (
                "medium_payloads" if size < 65536 else "large_payloads")
            metrics[bucket] = metrics.get(bucket, 0) + 1
            metrics["payload_bytes"] = metrics.get("payload_bytes", 0) + size
        digest.update(tag)
        digest.update(str(len(payload)).encode("ascii"))
        digest.update(b":")
        digest.update(payload)

    def visit(item):
        kind = type(item)
        if kind in _SCALARS:
            block(b"S", json.dumps(item, ensure_ascii=True).encode("ascii"))
            return
        checkpoint()
        if kind not in (dict, tuple, list) and is_dataclass(item) and isinstance(
            item, (Mapping, tuple, list, np.ndarray, np.generic, Enum, Path, datetime, str, int, float)
        ):
            # Publication encodes dataclass fields before mappings/sequences;
            # the bundle contract can encode their mapping/sequence/scalar
            # representation instead. Do not guess which view is complete.
            raise TypeError("hybrid dataclass verification input")
        if (kind in (dict, tuple, list)
                and not (equivalent_mappings and kind is dict)
                and not equivalent_sequences):
            try:
                encoded = marshal.dumps(item, 2)
            except ValueError:
                # A nested array/path/enum needs the explicit typed traversal.
                pass
            else:
                block(b"R", encoded)
                return
        key = id(item)
        if key in active:
            raise TypeError("cyclic verification input")
        active.add(key)
        try:
            if isinstance(item, Enum):
                block(b"E", (kind.__module__ + "." + kind.__qualname__).encode())
                visit(item.value)
            elif isinstance(item, np.ndarray):
                if kind is not np.ndarray or item.dtype.hasobject:
                    raise TypeError("object-array verification input")
                # NPY identity includes storage order as well as dtype/shape.
                # Array subclasses can override scientific serialization, so
                # they deliberately take the uncached path above.
                block(b"A", repr((item.dtype.descr, item.shape, item.flags.f_contiguous)).encode())
                contiguous = np.ascontiguousarray(item)
                block(b"B", memoryview(contiguous.reshape(-1)).cast("B"))
            elif isinstance(item, np.generic):
                block(b"N", item.dtype.str.encode())
                visit(item.item())
            elif isinstance(item, Mapping):
                if kind not in (dict, MappingProxyType):
                    # A custom Mapping may also carry dataclass fields or
                    # override behavior relevant to a scientific serializer.
                    # Only the two plain mapping wrappers are interchangeable.
                    raise TypeError("custom mapping verification input")
                block(b"M", str(len(item)).encode())
                items = item.items()
                if equivalent_mappings:
                    # Both scientific serializers stringify mapping keys and
                    # sort canonical JSON keys. Stable sorting preserves the
                    # order of colliding stringified keys rather than treating
                    # their last-value-wins behavior as interchangeable.
                    items = sorted(items, key=lambda pair: str(pair[0]))
                for name, child in items:
                    visit(name)
                    visit(child)
            elif kind in (tuple, list):
                tag = b"L" if equivalent_sequences else (b"T" if kind is tuple else b"L")
                if equivalent_sequences:
                    # Publication treats list and tuple trees alike. Batch
                    # native scalar trees through the C JSON encoder instead
                    # of millions of individual framed row/scalar operations.
                    # This changes only an ephemeral guard format, never a
                    # persisted scientific hash. Every value is still read on
                    # EVERY pass; no identity-based mutable-object memoization.
                    block(b"Q", str(len(item)).encode())
                    for start in range(0, len(item), 256):
                        checkpoint()
                        chunk = item[start:start + 256]
                        encoded = scalar_tree_bytes(chunk, checkpoint)
                        if encoded is None:
                            for child in chunk:
                                visit(child)
                        else:
                            block(b"J", encoded)
                            if metrics is not None:
                                batches = metrics.get("scalar_tree_batches", 0)
                                metrics["scalar_tree_batches"] = batches + 1
                elif all(type(child) in _SCALARS for child in item):
                    block(tag, json.dumps(item, ensure_ascii=True, separators=(",", ":")).encode("ascii"))
                else:
                    block(tag, str(len(item)).encode())
                    for child in item:
                        visit(child)
            elif isinstance(item, datetime):
                block(b"D", item.isoformat().encode())
            elif isinstance(item, Path):
                block(b"P", str(item).encode())
            elif is_dataclass(item) and not isinstance(item, type):
                block(b"C", (kind.__module__ + "." + kind.__qualname__).encode())
                for field in fields(item):
                    block(b"F", field.name.encode())
                    visit(getattr(item, field.name))
            else:
                raise TypeError("unsupported verification input")
        finally:
            active.remove(key)

    visit(value)
    return digest.hexdigest()


class SessionVerificationCache:
    """Content-checked digest cache; no decoded RUNs or buffers are retained."""

    def __init__(self, max_entries=128, cancel=None):
        self.max_entries = max(1, int(max_entries))
        self.entries = OrderedDict()
        self.counts = Counter()
        self.caller_counts = Counter()
        self.guard_seconds = 0.0
        self.compute_seconds = 0.0
        self._lock = threading.RLock()
        self.cancel = cancel

    def checkpoint(self):
        if self.cancel is not None and self.cancel.is_set():
            raise CancelledError()

    def fork_receipts(self, *, cancel=None):
        """Copy bounded content proofs, never inputs, counters or worker ownership.

        The recipient must still compute the complete current content guard on
        every use. Its cancellation event and lifetime are independent of the
        original load; a later GUI catalogue must not retain the load runner.
        """
        with self._lock:
            detached = SessionVerificationCache(self.max_entries, cancel=cancel)
            detached.entries = self.entries.copy()
        return detached

    def _count(self, contract, event, caller):
        self.counts[(contract, event)] += 1
        key = (str(contract), caller, event)
        if key not in self.caller_counts and len(self.caller_counts) >= 256:
            key = ("other", "other", event)
        self.caller_counts[key] += 1

    def _guard(self, value, equivalent_mappings, contract, caller, phase):
        started, cpu_started = perf_counter(), thread_time()
        metrics = {}
        completed = False
        try:
            with loading_stage(phase):
                result = _content_guard(value, self.checkpoint,
                                        equivalent_mappings=equivalent_mappings,
                                        # Publication encodes lists and tuples identically.
                                        # This permits immutable preview copies to reuse a
                                        # loaded proof; bundle/NPY contracts stay conservative.
                                        equivalent_sequences=contract == "stage14.figure_result.v1",
                                        metrics=metrics)
            completed = True
            return result
        finally:
            elapsed = perf_counter() - started
            self.guard_seconds += elapsed
            loading_event("Scientific guard operation statistics", phase=phase,
                          contract=str(contract), caller=caller, completed=completed,
                          elapsed_seconds=round(elapsed, 6),
                          thread_cpu_seconds=round(thread_time() - cpu_started, 6),
                          **metrics)

    def digest(self, contract, value, compute, *, caller="direct"):
        with self._lock:
            from .immutable_result import is_sealed_result, sealed_digest

            if is_sealed_result(value):
                self._count(contract, "immutable", caller)
                return sealed_digest(contract, value, compute, self.checkpoint)[1]
            equivalent_mappings = contract in _JSON_MAPPING_CONTRACTS
            cacheable = True
            try:
                self.checkpoint()
                guard = self._guard(value, equivalent_mappings, contract, caller,
                                    "Verify current scientific content guard")
            except (TypeError, ValueError, OverflowError):
                self._count(contract, "uncacheable", caller)
                cacheable = False
            if not cacheable:
                self.checkpoint()
                started = perf_counter()
                try:
                    with loading_stage("Compute uncached scientific identity"):
                        result = compute()
                finally:
                    self.compute_seconds += perf_counter() - started
                self.checkpoint()
                return result
            self.checkpoint()
            key = (str(contract), guard)
            if key in self.entries:
                self._count(contract, "hit", caller)
                self.entries.move_to_end(key)
                return self.entries[key]
            self._count(contract, "miss", caller)
            started = perf_counter()
            try:
                with loading_stage("Compute scientific identity"):
                    result = compute()
            finally:
                self.compute_seconds += perf_counter() - started
            self.checkpoint()
            # A worker/UI handoff must not associate a digest with inputs that
            # changed while that digest was calculated. Locks serialize cache
            # users; this second full guard additionally catches input writers
            # outside the cache (including NumPy buffers shared with callers).
            after = self._guard(value, equivalent_mappings, contract, caller,
                                "Verify scientific content after identity calculation")
            self.checkpoint()
            if after != guard:
                self._count(contract, "changed_during_verification", caller)
                raise ValueError("Verification input changed during calculation; retry loading")
            self.entries[key] = result
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)
            return result

    def statistics(self):
        return {
            "counts": {f"{contract}:{event}": count for (contract, event), count in self.counts.items()},
            "caller_counts": [
                {"contract": contract, "caller": caller, "event": event, "count": count}
                for (contract, caller, event), count in sorted(self.caller_counts.items())
            ],
            "entries": len(self.entries),
            "guard_seconds": round(self.guard_seconds, 6),
            "compute_seconds": round(self.compute_seconds, 6),
        }


@contextmanager
def session_verification_scope(existing=None, *, cancel=None, dispatch=None):
    """Install one load's cache and optional data-only worker dispatcher.

    The caller owns GUI-thread identification, event-loop/reentrancy guards and
    worker lifecycle. Its dispatcher must execute directly when already on a
    worker. Copy the context at thread handoff to preserve this scope.
    """
    cache = existing if existing is not None else SessionVerificationCache(cancel=cancel)
    token = _scope.set(cache)
    dispatch_token = _dispatcher.set(dispatch)
    try:
        with cooperative_json_scope(cache.checkpoint):
            yield cache
    finally:
        _dispatcher.reset(dispatch_token)
        _scope.reset(token)


def verified_digest(contract, value, compute):
    cache = _scope.get()
    if cache is None:
        from .immutable_result import sealed_digest

        handled, digest = sealed_digest(contract, value, compute)
        if handled:
            return digest
        return compute()
    dispatch = _dispatcher.get()
    caller = _verification_caller()
    # Never acquire the cache lock before dispatch: the GUI thread must not
    # hold it while waiting for a worker that needs that same lock.
    def operation():
        return cache.digest(contract, value, compute, caller=caller)

    return operation() if dispatch is None else dispatch(operation)


def fork_verification_receipts():
    """Detach only receipts from the active scope, or return an empty cache."""
    cache = _scope.get()
    return SessionVerificationCache() if cache is None else cache.fork_receipts()


def _verification_caller():
    """Bounded code-location attribution, never frame locals or source values."""
    frame = sys._getframe(1)
    wrappers = {__name__, "cervical_imu_lab.services.run_result_bundle",
                "cervical_imu_lab.services.scientific_identity",
                "cervical_imu_lab.services.scientific_figures",
                "cervical_imu_lab.services.figure_cache",
                "cervical_imu_lab.services.preview_snapshot"}
    try:
        for _ in range(16):
            if frame is None:
                break
            module = frame.f_globals.get("__name__", "")
            function = frame.f_code.co_name
            alias = (module == "cervical_imu_lab.services.analysis_selection"
                     and function == "result_semantic_sha256")
            if module.startswith("cervical_imu_lab.") and module not in wrappers and not alias:
                return f"{module}.{frame.f_code.co_name}"
            frame = frame.f_back
        return "external"
    finally:
        del frame


def prewarm_run_results(results, *, include_branches=True):
    """Verify caller-selected active RUNs in a worker, never execute estimators.

    Selection belongs to the restore coordinator. Do not pass every historical
    RUN merely because it is available. Branch reconstruction only binds saved
    arrays; no calculation or scientific evidence publication is performed.
    """
    from cervical_imu_lab.loading_diagnostics import loading_stage

    from .estimator_branches import iter_estimator_branches
    from .run_result_bundle import run_result_semantic_sha256
    from .scientific_identity import _result_sha256

    results = tuple(result for result in results if result is not None)
    for index, result in enumerate(results, 1):
        with loading_stage(f"Verify selected RUN {index}/{len(results)}"):
            run_result_semantic_sha256(result)
            _result_sha256(result)
            if include_branches:
                for branch in iter_estimator_branches(result).values():
                    _result_sha256(branch)
