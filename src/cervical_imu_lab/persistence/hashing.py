"""Canonical serialization and SHA-256 helpers for scientific provenance."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from .canonical_json import (
    canonical_json_bytes,
    canonical_json_sha256,
    cooperative_json_active,
    cooperative_json_scope,
)

_cancellation = ContextVar("canonical_hash_cancellation", default=None)


@contextmanager
def cancellable_hashing(cancelled):
    """Worker-local cancellation; canonical bytes and scientific identities are unchanged."""
    token = _cancellation.set(cancelled)
    try:
        yield
    finally:
        _cancellation.reset(token)


def _checkpoint():
    cancelled = _cancellation.get()
    if cancelled is not None and cancelled():
        raise CancelledError()


def canonicalize(value: Any) -> Any:
    # Numeric tracking arrays represented as JSON lists contain millions of
    # these leaves. Avoid dataclass/Mapping/NumPy dispatch for each scalar.
    kind = type(value)
    if kind in (str, int, bool, type(None)):
        return value
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("non-finite values cannot be serialized canonically")
        return value
    _checkpoint()
    if kind is dict:
        return {
            str(key): canonicalize(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if kind in (tuple, list):
        return [canonicalize(item) for item in value]
    if is_dataclass(value):
        return {field.name: canonicalize(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (Mapping, MappingProxyType)):
        return {
            str(key): canonicalize(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [canonicalize(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("non-finite values cannot be serialized canonically")
    return value


def canonical_json(value: Any, *, indent: int | None = None) -> str:
    if indent is None and cooperative_json_active():
        return canonical_json_bytes(canonicalize(value)).decode("utf-8")
    return json.dumps(
        canonicalize(value),
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        ensure_ascii=False,
        indent=indent,
        allow_nan=False,
    )


def hash_object(value: Any) -> str:
    if cooperative_json_active():
        _checkpoint()
        with cooperative_json_scope(_checkpoint):
            result = canonical_json_sha256(canonicalize(value))
        _checkpoint()
        return result
    if _cancellation.get() is not None:
        # Stream in a worker scope, avoiding a giant C encoder/GIL hold and
        # allowing a changed selection or shutdown to interrupt verification.
        from itertools import islice

        encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        chunks = encoder.iterencode(canonicalize(value))
        digest = hashlib.sha256()
        while batch := tuple(islice(chunks, 4096)):
            _checkpoint()
            digest.update("".join(batch).encode("utf-8"))
        _checkpoint()
        return digest.hexdigest()
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def hash_file(path: str | Path) -> str:
    from .verified_files import scoped_file_hash

    verified = scoped_file_hash(path)
    if verified is not None:
        return verified
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = ["canonical_json", "canonicalize", "hash_file", "hash_object"]
