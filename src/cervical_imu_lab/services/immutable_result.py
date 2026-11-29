"""App-owned, deeply immutable RUNs with lifetime-bound scientific receipts.

Only copies made here qualify: a frozen dataclass or read-only ndarray supplied
by a caller is insufficient. Data buffers use immutable bytes (not a write flag),
array metadata is protected, and mutable aliases are not retained. The exact
RunResult class and scientific serializers are unchanged. A Python caller
deliberately bypassing frozen fields via object.__setattr__ is outside this
ordinary-application immutability boundary, as with frozen dataclasses generally.
"""

from __future__ import annotations

import threading
import weakref
from dataclasses import fields, is_dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path, PurePath
from types import MappingProxyType
from uuid import uuid4

import numpy as np

from .models import RunResult

_records = {}
_lock = threading.RLock()


def _plain_dtype(dtype):
    if dtype.hasobject or dtype.metadata:
        return False
    if dtype.subdtype and not _plain_dtype(dtype.subdtype[0]):
        return False
    return not dtype.fields or all(_plain_dtype(field[0]) for field in dtype.fields.values())


class _ImmutableArray(np.ndarray):
    """Normal numerical array operations; no in-place data/metadata changes."""

    def __setattr__(self, name, value):
        raise TypeError("Saved scientific arrays are immutable")

    def __delattr__(self, name):
        raise TypeError("Saved scientific arrays are immutable")

    def __setitem__(self, key, value):
        raise TypeError("Saved scientific arrays are immutable")

    def resize(self, *args, **kwargs):
        raise TypeError("Saved scientific arrays are immutable")

    def __setstate__(self, state):
        raise TypeError("Saved scientific arrays are immutable")

    def copy(self, order="C"):
        # Explicit copies are ordinary, writable working buffers, not receipts.
        return np.asarray(self).copy(order=order)


class _Receipt:
    def __init__(self, result, nodes):
        identity = id(result)

        def discard(reference):
            with _lock:
                record = _records.get(identity)
                if record is not None and record.reference is reference:
                    del _records[identity]

        self.reference = weakref.ref(result, discard)
        self.stamp = "sealed-run:" + uuid4().hex
        self.nodes = nodes
        self.digests = {}
        self.saved_digests = {}
        self.saved_artifact_sha256 = None
        self.derived = {}
        self.lock = threading.RLock()


def _receipt(value):
    with _lock:
        record = _records.get(id(value))
        return record if record is not None and record.reference() is value else None


def is_sealed_result(value):
    return _receipt(value) is not None


def sealed_source_stamp(value):
    record = _receipt(value)
    return None if record is None else record.stamp


def sealed_digest(contract, value, compute, checkpoint=lambda: None):
    """Reuse computed identities, or byte-bound saved identities in Fast load."""
    record = _receipt(value)
    if record is None:
        return False, None
    with record.lock:
        checkpoint()
        if contract in record.saved_digests:
            return True, record.saved_digests[contract]
        if contract not in record.digests:
            digest = compute()
            checkpoint()
            record.digests[contract] = digest
        return True, record.digests[contract]


def bind_saved_identities(value, *, artifact_sha256, identities):
    """Internal Fast-load boundary, AFTER verified-byte decoding and descriptor checks.

    These are saved identities, not fresh scientific verification. Deep audit
    must decode a fresh result without this binding. Never bind mutable inputs
    or derived/replaced RUNs; receipts belong only to this exact sealed object.
    """
    contracts = {"cervical_imu_lab.run_result_bundle.v1", "stage14.figure_result.v1"}
    record = _receipt(value)
    if record is None or set(identities) != contracts:
        raise ValueError("Saved identities require an owned immutable RUN and exact contracts")
    for digest in (artifact_sha256, *identities.values()):
        if not isinstance(digest, str) or len(digest) != 64 or any(
            char not in "0123456789abcdef" for char in digest
        ):
            raise ValueError("Invalid saved identity digest")
    with record.lock:
        if record.saved_digests or record.digests:
            raise ValueError("Cannot replace an existing identity receipt")
        record.saved_digests = dict(identities)
        record.saved_artifact_sha256 = artifact_sha256


def sealed_derived(value, key, compute):
    """Memoize immutable children only for a sealed parent's lifetime."""
    record = _receipt(value)
    if record is None:
        return compute()
    with record.lock:
        if key not in record.derived:
            record.derived[key] = compute()
        # Do not expose the cached mutable lookup container.
        return dict(record.derived[key])


def seal_result(result, *, trusted_source=None, checkpoint=lambda: None):
    """Copy and seal a private RUN, or reuse an already sealed RUN unchanged.

    trusted_source only permits sharing subtrees previously frozen here. It
    cannot grant identity receipts to a dataclasses.replace() result. Unsupported
    custom objects fail closed; no opaque mutable values are passed through.
    """
    if type(result) is not RunResult:
        raise TypeError("Only an exact RunResult can be sealed")
    if is_sealed_result(result):
        checkpoint()
        return result
    parent = _receipt(trusted_source)
    trusted = parent.nodes if parent is not None else {}
    memo, active, nodes = {}, set(), {}
    from cervical_imu_lab.persistence.tracking_bundle import _types

    registry = _types()

    def freeze(value):
        kind = type(value)
        if kind in (str, int, float, bool, bytes, type(None)):
            return value
        checkpoint()
        identity = id(value)
        if identity in trusted and trusted[identity] is value:
            nodes[identity] = value
            return value
        if identity in memo:
            return memo[identity]
        if identity in active:
            raise TypeError("Cyclic data cannot be sealed")
        active.add(identity)
        try:
            if kind in (np.ndarray, _ImmutableArray):
                if not _plain_dtype(value.dtype):
                    raise TypeError("Object arrays or custom dtype metadata cannot be sealed")
                # The bundle hashes NPY bytes; preserve its C/F storage policy.
                order = "F" if value.flags.f_contiguous and not value.flags.c_contiguous else "C"
                array = np.frombuffer(value.tobytes(order=order), dtype=value.dtype)
                copied = array.reshape(value.shape, order=order).view(_ImmutableArray)
            elif isinstance(value, np.generic):
                if kind is not value.dtype.type or not _plain_dtype(value.dtype):
                    raise TypeError("Custom/object scalars or dtype metadata cannot be sealed")
                # np.void structured scalars can otherwise expose writable
                # fields despite being instances of np.generic.
                copied = np.frombuffer(value.tobytes(), dtype=value.dtype, count=1)[0]
            elif kind in (dict, MappingProxyType):
                copied = MappingProxyType({freeze(key): freeze(child) for key, child in value.items()})
            elif kind in (tuple, list):
                copied = tuple(freeze(child) for child in value)
            elif isinstance(value, Enum):
                # Serialized enums are a fixed allowlisted part of the codec.
                name = f"{kind.__module__}.{kind.__qualname__}"
                if registry.get(name) is not kind:
                    raise TypeError("Unknown enumeration cannot be sealed")
                freeze(value.value)
                copied = value
            elif kind is datetime:
                if value.tzinfo is not None and type(value.tzinfo) is not timezone:
                    raise TypeError("Custom mutable timezone cannot be sealed")
                copied = value
            elif isinstance(value, PurePath) and kind in {type(Path()), type(PurePath())}:
                copied = value
            elif is_dataclass(value) and not isinstance(value, type):
                if not kind.__dataclass_params__.frozen or hasattr(value, "__dict__"):
                    raise TypeError("Only frozen slotted dataclasses can be sealed")
                name = f"{kind.__module__}.{kind.__qualname__}"
                if registry.get(name) is not kind:
                    raise TypeError("Unknown dataclass cannot be sealed")
                frozen = {field.name: freeze(getattr(value, field.name)) for field in fields(value)}
                copied = replace(value, **{field.name: frozen[field.name]
                                           for field in fields(value) if field.init})
                # Post-init must not reintroduce mutable/aliased values.
                for name, child in frozen.items():
                    object.__setattr__(copied, name, child)
            else:
                raise TypeError(f"Unsupported immutable result value: {kind.__name__}")
            memo[identity] = copied
            # Sharing branch mappings/arrays does not require retaining a
            # second per-row index of huge nested numeric tuple trees.
            if kind not in (tuple, list) or len(value) >= 256:
                nodes[id(copied)] = copied
            return copied
        finally:
            active.remove(identity)

    sealed = freeze(result)
    nodes.pop(id(sealed), None)  # Weak receipt must never keep its owner alive.
    with _lock:
        _records[id(sealed)] = _Receipt(sealed, nodes)
    return sealed
