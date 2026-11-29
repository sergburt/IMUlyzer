"""Byte-identical canonical JSON with cooperative loading-time encoding.

An unbounded C call can hold the GIL for many seconds; scalar-by-scalar Python
encoding is much slower. During loading use bounded native subtree batches,
with the original incremental encoder as fallback. Exact JSON bytes remain
unchanged, and cancellation/yield points remain between bounded units.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic, perf_counter, sleep

from cervical_imu_lab.loading_diagnostics import loading_event, loading_stage

_scope = ContextVar("cooperative_canonical_json", default=None)
_OPTIONS = {"sort_keys": True, "separators": (",", ":"), "ensure_ascii": False, "allow_nan": False}


@contextmanager
def cooperative_json_scope(checkpoint=None):
    """Activate cancellable/yielding encoding on this context and its copies."""
    previous = _scope.get()

    def check():
        if previous is not None:
            previous()
        if checkpoint is not None:
            checkpoint()

    token = _scope.set(check)
    try:
        yield
    finally:
        _scope.reset(token)


def cooperative_json_active():
    return _scope.get() is not None


def cooperative_checkpoint():
    """Check cancellation in data readers sharing the loading context."""
    checkpoint = _scope.get()
    if checkpoint is not None:
        checkpoint()


def cooperative_json_loads(value, **kwargs):
    """Use stdlib number decoding with bounded loading-time yield points.

    Native JSON parsing holds the GIL for an entire large numeric member. Its
    documented number callbacks allow cancellation/yielding without changing the
    grammar, number conversions, duplicate-key policy or returned containers.
    Large individual strings and numeric-free documents remain native operations.
    """
    checkpoint = _scope.get()
    if checkpoint is None:
        return json.loads(value, **kwargs)
    checkpoint()
    if kwargs.get("cls") not in (None, json.JSONDecoder):
        # A decoder subclass can establish its own conversion defaults; do not
        # override that contract merely to add cooperative callback points.
        result = json.loads(value, **kwargs)
        checkpoint()
        return result
    remaining, next_yield = 1024, monotonic()

    def parse(converter):
        def number(raw):
            nonlocal remaining, next_yield
            remaining -= 1
            if remaining <= 0:
                remaining = 1024
                checkpoint()
                now = monotonic()
                if now >= next_yield:
                    sleep(0)
                    next_yield = now + .01
            return converter(raw)
        return number

    options = dict(kwargs)
    options["parse_int"] = parse(options.get("parse_int") or int)
    options["parse_float"] = parse(options.get("parse_float") or float)
    result = json.loads(value, **options)
    checkpoint()
    return result


def _utf8_chunks(value, *, ensure_ascii=False):
    from .native_json_chunks import native_json_chunks

    checkpoint = _scope.get()
    encoder = json.JSONEncoder(**{**_OPTIONS, "ensure_ascii": ensure_ascii})
    next_yield = monotonic()

    def check():
        nonlocal next_yield
        if checkpoint is not None:
            checkpoint()
            now = monotonic()
            if now >= next_yield:
                # Let the main thread process paints/timers even if this
                # worker immediately starts another Python-heavy operation.
                sleep(0)
                next_yield = now + 0.01

    yield from native_json_chunks(value, encoder, check)


def canonical_json_bytes(value, *, ensure_ascii=False):
    if not cooperative_json_active():
        return json.dumps(value, **{**_OPTIONS, "ensure_ascii": ensure_ascii}).encode("utf-8")
    return b"".join(_utf8_chunks(value, ensure_ascii=ensure_ascii))


def canonical_json_sha256(value, *, ensure_ascii=False):
    if not cooperative_json_active():
        return hashlib.sha256(canonical_json_bytes(value, ensure_ascii=ensure_ascii)).hexdigest()
    digest = hashlib.sha256()
    digest_seconds, payload_bytes, chunks = 0.0, 0, 0
    started, completed = perf_counter(), False
    try:
        with loading_stage("Encode and digest canonical JSON", nested_only=True):
            for chunk in _utf8_chunks(value, ensure_ascii=ensure_ascii):
                before = perf_counter()
                digest.update(chunk)
                digest_seconds += perf_counter() - before
                payload_bytes += len(chunk)
                chunks += 1
        result = digest.hexdigest()
        completed = True
        return result
    finally:
        elapsed = perf_counter() - started
        loading_event("Canonical JSON operation statistics", completed=completed,
                      elapsed_seconds=round(elapsed, 6),
                      digest_seconds=round(digest_seconds, 6),
                      encoding_and_wait_seconds=round(max(0.0, elapsed - digest_seconds), 6),
                      payload_bytes=payload_bytes, chunks=chunks)
