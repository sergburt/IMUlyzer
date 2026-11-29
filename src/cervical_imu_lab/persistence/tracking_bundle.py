"""Lossless, pickle-free session artifacts with an explicit model allowlist.

This is storage, not scientific qualification. Loading never promotes evidence,
launches inference, or imports a class named by an untrusted archive.
"""

from __future__ import annotations

import io
import math
import os
import sys
import tempfile
import zipfile
from collections import Counter
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import datetime
from enum import Enum
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from cervical_imu_lab.loading_diagnostics import loading_event, loading_stage

from .canonical_json import canonical_json_bytes, cooperative_checkpoint, cooperative_json_loads

LEGACY_SCHEMA = "cervical_imu_lab.session_result_graph.v1"
SCHEMA = "cervical_imu_lab.session_result_graph.v2"
_MAX_BYTES = 8 * 1024**3
_MAX_MEMBERS = 65536
_MAX_DECODE_NODES = 10_000_000
# Numeric tracking sequences are data buffers, like ndarray members, not
# millions of independent graph objects. Bound their actual materialization
# separately, including cloned list containers, rather than disabling limits.
_MAX_EXPANDED_BYTES = 8 * 1024**3


def _packed_sequence_profile(value, depth=0, checkpoint=lambda: None):
    """Validate once; return parsed storage, list-copy and tuple-copy budgets."""
    if depth > 100:
        raise ValueError("result graph nesting exceeds safety limit")
    if isinstance(value, list):
        parsed = sys.getsizeof(value)
        list_copy = sys.getsizeof([]) + 8 * len(value)
        tuple_copy = sys.getsizeof(()) + 8 * len(value)
        for index, child in enumerate(value):
            if index % 1024 == 0:
                checkpoint()
            child_parsed, child_lists, child_tuples = _packed_sequence_profile(child, depth + 1, checkpoint)
            parsed += child_parsed
            list_copy += child_lists
            tuple_copy += child_tuples
        return parsed, list_copy, tuple_copy
    if value is None or type(value) in (str, bool, int) or type(value) is float and math.isfinite(value):
        return sys.getsizeof(value), 0, 0
    raise ValueError("invalid packed sequence value")


def _copy_packed_sequence(value, container, depth=0, checkpoint=lambda: None):
    # Leaves were validated in the checksum-verified member. They are immutable;
    # only containers must be recreated to keep different RUNs independent.
    if depth > 100:
        raise ValueError("result graph nesting exceeds safety limit")
    if container is list:
        result = value.copy()
        for index, child in enumerate(value):
            if index % 1024 == 0:
                checkpoint()
            if isinstance(child, list):
                result[index] = _copy_packed_sequence(child, list, depth + 1, checkpoint)
        return result
    def children():
        for index, child in enumerate(value):
            if index % 1024 == 0:
                checkpoint()
            yield (_copy_packed_sequence(child, tuple, depth + 1, checkpoint)
                   if isinstance(child, list) else child)

    return tuple(children())


def _types() -> dict[str, type]:
    from cervical_imu_lab.domain.models import Severity
    from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
    from cervical_imu_lab.video import geometry_assistance as g
    from cervical_imu_lab.video.backends import offline_multipass as m
    from cervical_imu_lab.video.models import (
        HolderAnnotation,
        HolderEdge,
        HolderGeometryProfile,
        HolderPose,
        TrackingResult,
    )
    from cervical_imu_lab.video.neutral_cycles import (
        MotionCycle,
        NeutralEstimate,
        NeutralEventCandidate,
        NeutralReferencedOutputs,
    )
    from cervical_imu_lab.video.uncertainty import HolderPoseUncertainty, HolderUncertaintyBudget

    classes = (
        RunResult, RunMode, EvidenceTier, Severity, HolderGeometryProfile, HolderEdge,
        HolderAnnotation, HolderPose, TrackingResult, HolderPoseUncertainty,
        HolderUncertaintyBudget, g.GeometryEvidenceLabel, g.MeasuredHolderGeometry2D,
        g.MeasuredGeometrySet2D, g.GeometryAssistanceConfig, g.RawHolderGeometryHypothesis,
        g.UnconstrainedEdgeFit, g.GeometryFitScores, g.AssistedHolderPose2D,
        g.RejectedGeometryHypothesis, g.MissingGeometryMeasurement,
        g.GeometryAssistanceDecision, g.SoftInterHolderPriorScore,
        g.GeometryAssistanceBatch, g.GeometryAssistedTracking,
        m.HolderQualityMaps, m.ReacquisitionCandidate, m.NullReacquisitionHypothesis,
        m.ReacquisitionHypothesisSet, m.TemplateUpdateRecord, m.OfflineMultipassResult,
        MotionCycle, NeutralEstimate, NeutralEventCandidate, NeutralReferencedOutputs,
    )
    return {f"{cls.__module__}.{cls.__qualname__}": cls for cls in classes}


def _canonical(value: Any) -> bytes:
    return canonical_json_bytes(value)


def save_tracking_bundle(value: Any, path: str | Path) -> Path:
    """Atomically save an allowlisted result or nested result graph."""
    registry = _types()
    arrays: dict[str, bytes] = {}
    sequences: dict[str, bytes] = {}
    objects: dict[str, Any] = {}
    memo: dict[int, tuple[Any, Any]] = {}
    active: set[int] = set()

    def packed_sequence(item):
        # Preserve Python scalar types, nulls and tuple/list distinctions. Unlike
        # np.asarray, JSON never coerces mixed integers/floats or missing values.
        kind = type(item)
        def plain(value, level=0):
            if level > 100:
                return False
            if type(value) is kind:
                return all(plain(child, level + 1) for child in value)
            return (value is None or type(value) in (str, bool, int)
                    or type(value) is float and math.isfinite(value))
        if len(item) < 64 or not plain(item):
            return None
        raw = _canonical(item)
        member = f"sequences/{sha256(raw).hexdigest()}.json"
        sequences.setdefault(member, raw)
        return {"kind": "packed_sequence", "container": kind.__name__, "member": member}

    def encode(item: Any, depth: int = 0) -> Any:
        if depth > 100:
            raise ValueError("result graph nesting exceeds safety limit")
        # Most tracking metadata consists of Python numbers. Avoid dataclass /
        # ABC checks on every scalar (Enums must still use the allowlist below).
        if item is None or type(item) in (str, bool, int):
            return item
        if type(item) is float and math.isfinite(item):
            return item
        identity = id(item)
        if identity in active:
            raise ValueError("cyclic result graph is forbidden")
        if identity in memo:
            return memo[identity][1]
        active.add(identity)
        try:
            encoded = body(item, depth)
            if isinstance(encoded, dict) and encoded.get("kind") in {
                "model", "mapping", "tuple", "list", "set", "frozenset"
            }:
                key = sha256(_canonical(encoded)).hexdigest()
                objects.setdefault(key, encoded)
                encoded = {"kind": "ref", "id": key}
            # Keep objects alive: temporary np.generic conversions may otherwise
            # reuse an id while encoding the same graph.
            memo[identity] = (item, encoded)
            return encoded
        finally:
            active.remove(identity)

    def body(item: Any, depth: int) -> Any:
        def rec(child: Any) -> Any:
            return encode(child, depth + 1)
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise TypeError("object/pickle arrays are forbidden")
            stream = io.BytesIO()
            np.lib.format.write_array(stream, item, allow_pickle=False)
            raw = stream.getvalue()
            digest = sha256(raw).hexdigest()
            member = f"arrays/{digest}.npy"
            arrays[member] = raw
            return {"kind": "array", "member": member}
        if isinstance(item, np.generic):
            return rec(np.asarray(item)) | {"scalar": True}
        if isinstance(item, Enum):
            name = f"{type(item).__module__}.{type(item).__qualname__}"
            if registry.get(name) is not type(item):
                raise TypeError(f"enum not allowlisted: {name}")
            return {"kind": "enum", "type": name, "value": rec(item.value)}
        if is_dataclass(item) and not isinstance(item, type):
            name = f"{type(item).__module__}.{type(item).__qualname__}"
            if registry.get(name) is not type(item):
                raise TypeError(f"result class not allowlisted: {name}")
            return {"kind": "model", "type": name,
                    "fields": {field.name: rec(getattr(item, field.name))
                               for field in fields(item) if field.init}}
        if isinstance(item, Mapping):
            return {"kind": "mapping", "items": [[rec(k), rec(v)] for k, v in item.items()]}
        if isinstance(item, (tuple, list, set, frozenset)):
            kind = type(item).__name__
            if type(item) in (tuple, list):
                packed = packed_sequence(item)
                if packed is not None:
                    return packed
            children = [rec(child) for child in item]
            if kind in {"set", "frozenset"}:
                children.sort(key=_canonical)
            return {"kind": kind, "items": children}
        if isinstance(item, Path):
            return {"kind": "path", "value": str(item)}
        if isinstance(item, datetime):
            return {"kind": "datetime", "value": item.isoformat()}
        if isinstance(item, float) and not math.isfinite(item):
            return {"kind": "float", "value": "nan" if math.isnan(item) else
                    ("inf" if item > 0 else "-inf")}
        if item is None or isinstance(item, (str, bool, int, float)):
            return item
        raise TypeError(f"unsupported result value: {type(item).__name__}")

    root = encode(value)
    manifest = _canonical({"schema": SCHEMA, "root": root, "objects": objects,
                           "sequences": {name: {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
                                         for name, raw in sequences.items()},
                           "arrays": {name: {"sha256": sha256(raw).hexdigest(), "bytes": len(raw)}
                                      for name, raw in arrays.items()}})
    members = {**arrays, **sequences}
    if (len(manifest) > 128 * 1024**2 or len(members) + 1 > _MAX_MEMBERS
            or len(manifest) + sum(map(len, members.values())) > _MAX_BYTES):
        raise ValueError("result artifact exceeds safety limits")
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".writing",
                                     dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, raw in [("manifest.json", manifest), *sorted(members.items())]:
                    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                    info.compress_type = zipfile.ZIP_DEFLATED
                    archive.writestr(info, raw)
            output.flush()
            os.fsync(output.fileno())
        # The verification reader owns fresh buffers. Release the writer's
        # serialized bytes and memoized graph first, rather than retaining both
        # whole representations throughout the verified round trip.
        arrays.clear()
        sequences.clear()
        objects.clear()
        members.clear()
        memo.clear()
        del root, manifest, raw
        load_tracking_bundle(temporary)  # Verify exact bytes before publishing.
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return destination


class _ReadMetrics:
    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.seconds = Counter()
        self.counts = Counter()

    def measure(self, phase, operation, *args, **kwargs):
        self.checkpoint()
        started = perf_counter()
        try:
            return operation(*args, **kwargs)
        finally:
            self.seconds[phase] += perf_counter() - started
            self.counts[phase] += 1


def load_tracking_bundle(path: str | Path, *, checkpoint=None) -> Any:
    """Read exact artifact bytes with cancellable reconstruction and phase metrics."""
    metrics = _ReadMetrics(checkpoint or cooperative_checkpoint)
    started = perf_counter()
    completed = False
    try:
        with loading_stage("Decode verified result artifact"):
            result = _load_tracking_bundle(path, metrics)
        metrics.checkpoint()
        completed = True
        return result
    finally:
        loading_event(
            "Result artifact read statistics", completed=completed,
            elapsed_seconds=round(perf_counter() - started, 6),
            phase_seconds={key: round(value, 6) for key, value in metrics.seconds.items()},
            counts=dict(metrics.counts),
        )


def _load_tracking_bundle(path, metrics):
    """Verify hashes and reconstruct only explicitly allowed data models."""
    registry = _types()
    expanded_bytes = 0

    def reserve_bytes(count):
        nonlocal expanded_bytes
        expanded_bytes += count
        if expanded_bytes > _MAX_EXPANDED_BYTES:
            raise ValueError(
                f"expanded result graph memory budget exceeded "
                f"({expanded_bytes:,} estimated bytes; limit {_MAX_EXPANDED_BYTES:,})")

    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        metrics.counts.update(members=len(infos), compressed_bytes=sum(x.compress_size for x in infos),
                              stored_bytes=sum(x.file_size for x in infos))
        names = [info.filename for info in infos]
        if (len(infos) > _MAX_MEMBERS or len(set(names)) != len(names)
                or sum(info.file_size for info in infos) > _MAX_BYTES):
            raise ValueError("invalid or oversized result archive")
        if "manifest.json" not in names or archive.getinfo("manifest.json").file_size > 128 * 1024**2:
            raise ValueError("missing or oversized result manifest")
        manifest = metrics.measure("json_decode", cooperative_json_loads,
                                   metrics.measure("read_decompress", archive.read, "manifest.json"))
        if not isinstance(manifest, dict) or manifest.get("schema") not in {SCHEMA, LEGACY_SCHEMA}:
            raise ValueError("unsupported result archive schema")
        descriptors = manifest.get("arrays")
        sequence_descriptors = manifest.get("sequences", {}) if manifest["schema"] == SCHEMA else {}
        if (not isinstance(descriptors, dict) or not isinstance(sequence_descriptors, dict)
                or set(names) != {"manifest.json", *descriptors, *sequence_descriptors}):
            raise ValueError("result archive member inventory mismatch")
        sequences = {}
        sequence_profiles = {}
        for name, descriptor in sequence_descriptors.items():
            if not isinstance(descriptor, dict):
                raise ValueError("invalid sequence descriptor")
            raw = metrics.measure("read_decompress", archive.read, name)
            digest = metrics.measure("checksum", sha256, raw).hexdigest()
            if (name != f"sequences/{digest}.json" or descriptor.get("sha256") != digest
                    or descriptor.get("bytes") != len(raw)):
                raise ValueError("result sequence checksum mismatch")
            value = metrics.measure("json_decode", cooperative_json_loads, raw)
            if not isinstance(value, list):
                raise ValueError("invalid packed sequence root")
            profile = metrics.measure("sequence_validation", _packed_sequence_profile, value,
                                      checkpoint=metrics.checkpoint)
            reserve_bytes(profile[0])
            sequences[name], sequence_profiles[name] = value, profile
        arrays: dict[str, np.ndarray] = {}
        for name, descriptor in descriptors.items():
            if not isinstance(descriptor, dict):
                raise ValueError("invalid array descriptor")
            digest = str(descriptor.get("sha256", ""))
            if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                    or name != f"arrays/{digest}.npy"):
                raise ValueError("invalid result array identity")
            raw = metrics.measure("read_decompress", archive.read, name)
            if (len(raw) != descriptor.get("bytes")
                    or metrics.measure("checksum", sha256, raw).hexdigest() != digest):
                raise ValueError("result array checksum mismatch")
            stream = io.BytesIO(raw)
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _fortran, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError("unsupported result array format")
            # Check declared shape before NumPy allocates it. A tiny malicious
            # NPY header must not request a multi-terabyte allocation.
            if (dtype.hasobject or math.prod(shape) * dtype.itemsize != len(raw) - stream.tell()
                    or len(shape) > 32):
                raise ValueError("invalid or oversized result array shape")
            reserve_bytes(math.prod(shape) * dtype.itemsize)
            array = metrics.measure("array_decode", np.load, io.BytesIO(raw), allow_pickle=False)
            if not isinstance(array, np.ndarray) or array.dtype.hasobject:
                raise ValueError("result array must be a pickle-free ndarray")
            array.setflags(write=False)
            arrays[name] = array

    objects = manifest.get("objects", {}) if manifest["schema"] == SCHEMA else {}
    if not isinstance(objects, dict):
        raise ValueError("invalid result object inventory")
    for key, node in objects.items():
        if not isinstance(node, dict):
            raise ValueError("result object checksum mismatch")
        canonical = metrics.measure("canonicalization", _canonical, node)
        if metrics.measure("checksum", sha256, canonical).hexdigest() != key:
            raise ValueError("result object checksum mismatch")
    resolving = set()
    decoded_sequences = {}
    remaining_nodes = _MAX_DECODE_NODES

    def consume_node(estimated_bytes=128):
        nonlocal remaining_nodes
        remaining_nodes -= 1
        if remaining_nodes % 1024 == 0:
            metrics.checkpoint()
        if remaining_nodes < 0:
            raise ValueError(
                f"expanded result graph exceeds structural safety limit ({_MAX_DECODE_NODES:,} nodes)"
            )
        reserve_bytes(estimated_bytes)

    def decode(item: Any, depth: int = 0) -> Any:
        if depth > 100 or len(resolving) > 100:
            raise ValueError("result graph nesting exceeds safety limit")
        def rec(child: Any) -> Any:
            return decode(child, depth + 1)
        if item is None or isinstance(item, (str, int, float, bool)):
            # These immutable leaves already exist in the bounded, verified
            # manifest. Returning them does not allocate another graph object.
            return item
        if not isinstance(item, dict):
            raise ValueError("invalid result graph node")
        kind = item.get("kind")
        if kind == "ref":
            key = item.get("id")
            if key not in objects or key in resolving:
                raise ValueError("missing or cyclic result object reference")
            resolving.add(key)
            try:
                # Content deduplication must not alias two independently mutable
                # mappings/lists in different RUNs after reopening.
                return decode(objects[key], depth)
            finally:
                resolving.remove(key)
        # A reference is an edge, not a second reconstructed object. Count the
        # target above once per actual reconstruction, retaining independent
        # mutable containers across RUNs. Account for container capacity before
        # allocating it; scalar/reference leaves still occupy those slots.
        capacity = 128
        if kind == "mapping":
            capacity += 72 * len(item["items"])
        elif kind in {"list", "tuple", "set", "frozenset"}:
            capacity += (64 if kind in {"set", "frozenset"} else 8) * len(item["items"])
        elif kind == "model":
            capacity += 72 * len(item["fields"])
        consume_node(capacity)
        if kind == "packed_sequence":
            if item.get("container") not in {"tuple", "list"} or item.get("member") not in sequences:
                raise ValueError("invalid packed sequence reference")
            value = sequences[item["member"]]
            if not isinstance(value, list):
                raise ValueError("invalid packed sequence root")
            if item["container"] == "tuple":
                key = item["member"]
                if key not in decoded_sequences:
                    reserve_bytes(sequence_profiles[key][2])
                    decoded_sequences[key] = metrics.measure(
                        "sequence_copy", _copy_packed_sequence, value, tuple, depth, metrics.checkpoint)
                return decoded_sequences[key]
            reserve_bytes(sequence_profiles[item["member"]][1])
            return metrics.measure("sequence_copy", _copy_packed_sequence, value, list, depth,
                                   metrics.checkpoint)
        if kind == "array":
            array = arrays[item["member"]]
            return array[()] if item.get("scalar") else array
        if kind in {"model", "enum"}:
            cls = registry.get(item.get("type"))
            if cls is None:
                raise ValueError("result class is not allowlisted")
            if kind == "enum":
                if not issubclass(cls, Enum):
                    raise ValueError("invalid enum class")
                return cls(rec(item["value"]))
            saved_fields = dict(item["fields"])
            if cls.__name__ == "HolderGeometryProfile":
                saved_fields.setdefault("reference_edge_length_px", None)
            if not is_dataclass(cls) or set(saved_fields) != {f.name for f in fields(cls) if f.init}:
                raise ValueError("result model fields mismatch")
            return cls(**{key: rec(value) for key, value in saved_fields.items()})
        if kind == "mapping":
            return {rec(key): rec(value) for key, value in item["items"]}
        if kind in {"tuple", "list", "set", "frozenset"}:
            cls = {"tuple": tuple, "list": list, "set": set, "frozenset": frozenset}[kind]
            return cls(rec(child) for child in item["items"])
        if kind == "path":
            return Path(item["value"])
        if kind == "datetime":
            return datetime.fromisoformat(item["value"])
        if kind == "float" and item.get("value") in {"nan", "inf", "-inf"}:
            return float(item["value"])
        raise ValueError("unknown result graph node")

    try:
        return metrics.measure("graph_reconstruction", decode, manifest["root"])
    finally:
        # Sequence copies are nested within graph reconstruction; make these
        # two phase counters exclusive rather than double-counting their time.
        metrics.seconds["graph_reconstruction"] -= metrics.seconds["sequence_copy"]
        metrics.counts.update(decoded_nodes=_MAX_DECODE_NODES - remaining_nodes,
                              estimated_expanded_bytes=expanded_bytes)
