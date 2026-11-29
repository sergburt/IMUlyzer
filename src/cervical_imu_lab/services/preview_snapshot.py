"""Preview caches sharing deeply immutable sources across jobs and consumers.

Mutable/live sources still use complete content guards before private copying.
Saved RUNs sealed by immutable_result reuse their shared instance and identity
without a second scan; a frozen dataclass alone never establishes that status.
"""

import json
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass, replace
from hashlib import sha256
from itertools import islice
from time import perf_counter
from types import MappingProxyType

import numpy as np

_scope = ContextVar("analysis_preview_verification", default=None)


def checkpoint():
    state = _scope.get()
    if state is not None and state["cancel"].is_set():
        raise CancelledError()


def scoped_json_sha256(value):
    """Avoid the monolithic C encoder holding the GIL during large UI jobs."""
    if _scope.get() is None:
        return None
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    chunks = encoder.iterencode(value)
    digest = sha256()
    while batch := tuple(islice(chunks, 4096)):
        checkpoint()
        digest.update("".join(batch).encode("utf-8"))
    checkpoint()
    return digest.hexdigest()


def memoized(kind, value, compute):
    checkpoint()
    state = _scope.get()
    if state is None:
        return compute()
    cache = state[kind]
    key = id(value)
    if key not in cache:
        cache[key] = (value, compute())  # Strong reference prevents identity reuse.
    return cache[key][1]


def _freeze(value, memo):
    from .immutable_result import seal_result
    from .models import RunResult

    if isinstance(value, RunResult):
        return seal_result(value, checkpoint=checkpoint)
    if type(value) in (str, int, float, bool, type(None)):
        return value
    checkpoint()
    key = id(value)
    if key in memo:
        return memo[key]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise ValueError("Object arrays are not supported in scientific preview snapshots")
        # Immutable bytes prevent setflags(write=True), including through views.
        copied = np.frombuffer(value.tobytes(order="C"), dtype=value.dtype).reshape(value.shape)
    elif isinstance(value, Mapping):
        copied = MappingProxyType({k: _freeze(v, memo) for k, v in value.items()})
    elif isinstance(value, (tuple, list)):
        copied = tuple(_freeze(v, memo) for v in value)
    elif is_dataclass(value) and not isinstance(value, type):
        copied = replace(
            value, **{f.name: _freeze(getattr(value, f.name), memo) for f in fields(value) if f.init}
        )
    else:
        raise TypeError(f"Unsupported scientific preview value: {type(value).__name__}")
    memo[key] = copied
    return copied


@contextmanager
def verification_scope(cancel, caches=None):
    """Cancellable hashing scope; callers must own immutable snapshot inputs."""
    token = _scope.set(
        {"cancel": cancel, **(caches if caches is not None else {"digests": {}, "branches": {}})}
    )
    try:
        yield
    finally:
        _scope.reset(token)


@contextmanager
def verified_preview_snapshot(result, cancel):
    with verification_scope(cancel):
        yield _freeze(result, {})


def memoized_data(key, compute, *, owner=None):
    """Only private verified preview scopes may retain derived figure data."""
    state = _scope.get()
    if state is None:
        return compute()
    checkpoint()
    cache = state.setdefault("figure_data", OrderedDict())
    if key not in cache:
        value = compute()
        checkpoint()
        cache[key] = (owner, value)  # Keep identity-keyed inputs alive until eviction.
        while len(cache) > 24:
            cache.popitem(last=False)
    cache.move_to_end(key)
    return cache[key][1]


def source_stamp(value):
    """Fast mutation guard, not a replacement for the canonical scientific digest."""
    from .immutable_result import sealed_source_stamp
    from .session_verification import _content_guard

    sealed = sealed_source_stamp(value)
    if sealed is not None:
        return sealed
    try:
        return _content_guard(value, checkpoint)
    except (TypeError, ValueError, OverflowError):
        # Retain conservative compatibility for unsupported custom metadata.
        return _fallback_source_stamp(value)


def _fallback_source_stamp(value):
    digest = sha256()
    seen = set()

    def visit(item):
        checkpoint()
        digest.update(type(item).__qualname__.encode())
        if isinstance(item, (np.ndarray, Mapping, list, tuple)) or is_dataclass(item):
            identity = id(item)
            if identity in seen:
                digest.update(str(identity).encode())
                return
            seen.add(identity)
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise ValueError("Object arrays are not supported in scientific preview snapshots")
            digest.update(str((item.dtype.str, item.shape)).encode())
            # Flatten first: memoryview cannot cast arrays with a zero-sized dimension.
            data = memoryview(np.ascontiguousarray(item).reshape(-1)).cast("B")
            for offset in range(0, len(data), 1024 * 1024):
                checkpoint()
                digest.update(data[offset : offset + 1024 * 1024])
        elif isinstance(item, Mapping):
            for key, child in item.items():
                visit(key)
                visit(child)
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)
        elif is_dataclass(item) and not isinstance(item, type):
            for field in fields(item):
                visit(getattr(item, field.name))
        else:
            digest.update(repr(item).encode("utf-8"))
        digest.update(b"\0")

    visit(value)
    return digest.hexdigest()


class PreviewCache:
    """Bounded immutable snapshots; serial worker ownership, never GUI-owned arrays."""

    def __init__(self):
        from .session_verification import SessionVerificationCache

        self.sources = OrderedDict()
        self.status = "Idle"
        self.timings = {}
        self.receipts = SessionVerificationCache()

    def retain_verification(self):
        """Call only at settled registration/load boundaries, not reentrant UI callbacks."""
        from .session_verification import fork_verification_receipts

        receipts = fork_verification_receipts()
        if receipts.entries:
            self.receipts = receipts

    @contextmanager
    def source(self, result, expected_sha, cancel):
        from .analysis_selection import result_semantic_sha256
        from .session_verification import session_verification_scope

        start = perf_counter()
        self.status = "Checking source"
        key = (id(result), expected_sha)
        with verification_scope(cancel):
            stamp = source_stamp(result)
        entry = self.sources.get(key)
        if entry is not None and entry[1] != stamp:
            del self.sources[key]
            raise ValueError("Analysis has a changed source; register a new result revision")
        if entry is None:
            self.status = "Preparing immutable source"
            caches = {"digests": {}, "branches": {}, "figure_data": OrderedDict()}
            receipts = self.receipts.fork_receipts(cancel=cancel)
            with session_verification_scope(receipts), verification_scope(cancel, caches):
                snapshot = _freeze(result, {})
                if result_semantic_sha256(snapshot) != expected_sha or source_stamp(result) != stamp:
                    raise ValueError("Analysis has a changed source; register a new result revision")
            self.receipts = receipts.fork_receipts()
            entry = (result, stamp, snapshot, caches)
            self.sources[key] = entry
            while len(self.sources) > 2:
                self.sources.popitem(last=False)
        self.sources.move_to_end(key)
        self.timings = {"source_preparation_s": perf_counter() - start}
        receipts = self.receipts.fork_receipts(cancel=cancel)
        with session_verification_scope(receipts), verification_scope(cancel, entry[3]):
            yield entry[2]
        self.receipts = receipts.fork_receipts()
