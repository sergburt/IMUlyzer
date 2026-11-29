"""Independent lazy tracking revisions; descriptors never contain trajectory arrays.

Only historical TAPNext lists are indexed here. Current/by-backend results and
other active diagnostics retain their existing typed state. A session currently
owns one active 3D sidecar: this format does not invent a historical sidecar list.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from types import MappingProxyType

import numpy as np

from cervical_imu_lab.video.model3d import tracking_result_sha256
from cervical_imu_lab.video.models import TrackingResult

from .session_history import (
    HistoryIntegrityError,
    HistoryMissingInput,
    _check_digest,
    _receipt_path,
    _verified_spool,
    _write_artifact,
)
from .tracking_bundle import load_tracking_bundle

SCHEMA = "cervical_imu_lab.session_tracking_history.v1"
_FOLDER = "tracking_history"
_MAX_ENTRIES = 10000
_MAX_INDEX_BYTES = 32 * 1024**2
_SMALL_FIELDS = ("id", "mode", "created_utc", "inputs_sha256", "legacy_unverified_inputs")


def _facts(result):
    revision = result.metadata.get("tracking_revision") or {}
    inputs = revision.get("inputs") or {}
    offline = result.metadata.get("offline_workbench_run") or {}
    correction = result.metadata.get("tapnext_corrections") or {}
    mode = str(revision.get("mode") or correction.get("correction_mode") or
               offline.get("tapnext_correction_mode") or
               ("forward_backward" if result.backend_id == "tapnext" else ""))
    if revision.get("inputs") is not None:
        from cervical_imu_lab.persistence.hashing import hash_object
        from cervical_imu_lab.video.measurement_dataset import json_safe

        if inputs.get("mode") != mode or hash_object(json_safe(inputs)) != revision.get("inputs_sha256"):
            raise HistoryIntegrityError("Tracking revision input identity mismatch")
    small_revision = {key: revision[key] for key in _SMALL_FIELDS if key in revision}
    sources = set()
    for container in (result.metadata, inputs, offline,
                      result.metadata.get("preprocessing") or {},
                      result.metadata.get("tracker_input_preprocessing") or {},
                      result.metadata.get("source_identity") or {}):
        if not isinstance(container, Mapping):
            continue
        for key in ("source_video_sha256", "video_sha256", "source_sha256"):
            if container.get(key):
                sources.add(str(container[key]).strip().lower())
    return {
        "backend_id": result.backend_id, "sensor_ids": list(result.sensor_ids),
        "tracking_sha256": tracking_result_sha256(result), "revision": small_revision,
        "mode": mode, "source_video_claims": sorted(sources),
        "legacy_unverified_inputs": bool(revision.get("legacy_unverified_inputs") or not inputs),
        "frame_count": len(result.frame_indices), "first_frame": int(result.frame_indices[0]),
        "last_frame": int(result.frame_indices[-1]),
        "first_s": float(result.timestamps_s[0]), "last_s": float(result.timestamps_s[-1]),
    }


@dataclass(frozen=True, slots=True)
class TrackingHistoryDescriptor:
    identity: str
    facts_json: str
    receipt_json: str

    @property
    def facts(self):
        return json.loads(self.facts_json)

    @property
    def receipt(self):
        return json.loads(self.receipt_json)

    @property
    def metadata(self):
        facts = self.facts
        value = {"tracking_revision": facts["revision"]}
        if len(facts["source_video_claims"]) == 1:
            value["source_video_sha256"] = facts["source_video_claims"][0]
        return value

    @property
    def backend_id(self):
        return self.facts["backend_id"]

    @property
    def sensor_ids(self):
        return tuple(self.facts["sensor_ids"])

    @property
    def tracking_sha256(self):
        return self.facts["tracking_sha256"]

    def to_dict(self):
        return {"identity": self.identity, "facts": self.facts, "receipt": self.receipt}

    @classmethod
    def from_dict(cls, value, root):
        if not isinstance(value, dict) or set(value) != {"identity", "facts", "receipt"}:
            raise HistoryIntegrityError("Invalid tracking history descriptor")
        identity, facts, receipt = value["identity"], value["facts"], value["receipt"]
        if not isinstance(receipt, dict):
            raise HistoryIntegrityError("Invalid tracking artifact receipt")
        if not isinstance(identity, str) or not identity or len(identity) > 512:
            raise HistoryIntegrityError("Invalid tracking history identity")
        if not isinstance(facts, dict) or set(facts) != {
            "backend_id", "sensor_ids", "tracking_sha256", "revision", "mode", "source_video_claims",
            "legacy_unverified_inputs", "frame_count", "first_frame", "last_frame", "first_s", "last_s",
        }:
            raise HistoryIntegrityError("Invalid tracking history facts")
        if (not isinstance(facts["backend_id"], str) or not facts["backend_id"]
                or not isinstance(facts["mode"], str)
                or facts["mode"] not in {"", "forward_only", "forward_backward"}
                or (facts["backend_id"] == "tapnext" and not facts["mode"])
                or not isinstance(facts["revision"], dict) or set(facts["revision"]) - set(_SMALL_FIELDS)
                or not isinstance(facts["sensor_ids"], list) or not facts["sensor_ids"]
                or any(not isinstance(item, str) for item in facts["sensor_ids"])
                or type(facts["legacy_unverified_inputs"]) is not bool
                or not isinstance(facts["source_video_claims"], list)
                or any(not isinstance(item, str) for item in facts["source_video_claims"])):
            raise HistoryIntegrityError("Invalid tracking history metadata")
        if len(set(facts["sensor_ids"])) != len(facts["sensor_ids"]):
            raise HistoryIntegrityError("Duplicate tracking holder identity")
        for field in ("id", "mode", "created_utc", "inputs_sha256"):
            item = facts["revision"].get(field)
            if item is not None and (not isinstance(item, str) or len(item) > 512):
                raise HistoryIntegrityError("Invalid tracking revision metadata")
        if facts["revision"].get("mode") not in (None, facts["mode"]):
            raise HistoryIntegrityError("Tracking revision mode differs from descriptor")
        _check_digest(facts["tracking_sha256"])
        if (any(type(facts[key]) is not int for key in ("frame_count", "first_frame", "last_frame"))
                or facts["frame_count"] <= 0 or not 0 <= facts["first_frame"] <= facts["last_frame"]
                or facts["frame_count"] > facts["last_frame"] - facts["first_frame"] + 1
                or any(type(facts[key]) not in (int, float) or not np.isfinite(facts[key])
                       for key in ("first_s", "last_s"))):
            raise HistoryIntegrityError("Invalid tracking history frame bounds")
        if ((facts["frame_count"] > 1 and facts["first_s"] >= facts["last_s"])
                or (facts["frame_count"] == 1 and (facts["first_s"] != facts["last_s"]
                                                  or facts["first_frame"] != facts["last_frame"]))):
            raise HistoryIntegrityError("Inconsistent tracking history bounds")
        _receipt_path(root, receipt, _FOLDER)
        expected = "revision:" + str(facts["revision"]["id"]) if facts["revision"].get("id") else (
            "legacy:" + receipt["sha256"])
        if identity != expected:
            raise HistoryIntegrityError("Tracking descriptor revision identity mismatch")
        encoded = json.dumps(facts, sort_keys=True, allow_nan=False)
        if len(encoded.encode("utf-8")) > 32768:
            raise HistoryIntegrityError("Oversized tracking descriptor")
        return cls(identity, encoded, json.dumps(receipt, sort_keys=True))


class TrackingHistoryCatalogue:
    def __init__(self, root, descriptors, *, checkpoint=None):
        self.root = Path(root).resolve()
        self.descriptors = MappingProxyType(dict(descriptors))
        self._checkpoint = checkpoint or (lambda: None)
        self._states = {key: "unloaded" for key in descriptors}
        self._lock = RLock()

    def state(self, identity):
        return self._states[identity]

    def verify_files(self):
        for descriptor in self.descriptors.values():
            self._checkpoint()
            with _verified_spool(_receipt_path(self.root, descriptor.receipt, _FOLDER),
                                 descriptor.receipt, self._checkpoint):
                pass

    def resolve(self, value):
        identity = value.identity if isinstance(value, TrackingHistoryDescriptor) else value
        with self._lock:
            descriptor = self.descriptors[identity]
            if isinstance(value, TrackingHistoryDescriptor) and value != descriptor:
                raise HistoryIntegrityError("Tracking descriptor differs from its owned catalogue")
            self._states[identity] = "loading"
            try:
                self._checkpoint()
                with _verified_spool(_receipt_path(self.root, descriptor.receipt, _FOLDER),
                                     descriptor.receipt, self._checkpoint) as owned:
                    # Do not retain mutable numerical objects: even a full tracking
                    # digest omits some optional diagnostic arrays/metadata. Active
                    # consumers own their selected typed result; this catalogue
                    # retains only receipts and verifies fresh owned bytes per use.
                    result = load_tracking_bundle(owned, checkpoint=self._checkpoint)
                if not isinstance(result, TrackingResult) or _facts(result) != descriptor.facts:
                    raise HistoryIntegrityError("Tracking artifact disagrees with descriptor")
                self._checkpoint()
                self._states[identity] = "verified_evicted"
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


def _copy_entry(previous, descriptor, root, checkpoint):
    receipt = descriptor.receipt
    source = _receipt_path(previous.root, receipt, _FOLDER)
    target = _receipt_path(root, receipt, _FOLDER)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _verified_spool(source, receipt, checkpoint) as owned:
        if target.exists():
            with _verified_spool(target, receipt, checkpoint):
                return
        fd, name = tempfile.mkstemp(prefix=".tracking-carry-", dir=target.parent)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as output:
                while block := owned.read(1024**2):
                    checkpoint()
                    output.write(block)
            with _verified_spool(temporary, receipt, checkpoint):
                pass
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


def save_video_history(graph, index_path, *, previous=None, checkpoint=None):
    """Write only a new staging index, carrying unvisited archives unchanged."""
    checkpoint = checkpoint or (lambda: None)
    index_path = Path(index_path).resolve()
    if index_path.exists():
        raise FileExistsError(index_path)
    root = index_path.parent
    root.mkdir(parents=True, exist_ok=True)
    entries = dict(previous.descriptors) if previous is not None else {}
    seen = {}

    def reference(value):
        if value is None:
            return None
        if isinstance(value, TrackingHistoryDescriptor):
            if previous is None or previous.descriptors.get(value.identity) != value:
                raise HistoryIntegrityError("Historical tracking has no exact backing catalogue")
            return value.identity
        if not isinstance(value, TrackingResult):
            raise HistoryIntegrityError("Tracking history requires typed tracking results")
        if id(value) in seen:
            return seen[id(value)]
        facts = _facts(value)
        receipt = _write_artifact(value, root, _FOLDER, checkpoint)
        identity = ("revision:" + str(facts["revision"]["id"]) if facts["revision"].get("id")
                    else "legacy:" + receipt["sha256"])
        descriptor = TrackingHistoryDescriptor.from_dict(
            {"identity": identity, "facts": facts, "receipt": receipt}, root)
        if identity in entries and entries[identity] != descriptor:
            raise HistoryIntegrityError("Tracking revision ID has changed saved content")
        entries[identity] = descriptor
        seen[id(value)] = identity
        return identity

    state = {key: value for key, value in graph.items() if key != "_history_catalogue"}
    state["tapnext_revisions"] = [reference(value) for value in graph.get("tapnext_revisions") or ()]
    state["tapnext_mode_history"] = {
        mode: [reference(value) for value in rows]
        for mode, rows in (graph.get("tapnext_mode_history") or {}).items()
    }
    if len(entries) > _MAX_ENTRIES:
        raise HistoryIntegrityError("Tracking history count exceeds safety limit")
    if previous is not None:
        for descriptor in previous.descriptors.values():
            checkpoint()
            _copy_entry(previous, descriptor, root, checkpoint)
    state_receipt = _write_artifact(state, root, "tracking_state", checkpoint)
    payload = {"schema": SCHEMA, "state": state_receipt,
               "entries": [entries[key].to_dict() for key in sorted(entries)]}
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    if len(encoded) > _MAX_INDEX_BYTES:
        raise HistoryIntegrityError("Tracking history index exceeds safety limit")
    with index_path.open("xb") as stream:
        checkpoint()
        stream.write(encoded)
    return index_path


def load_video_history(index_path, *, checkpoint=None):
    checkpoint = checkpoint or (lambda: None)
    index_path = Path(index_path)
    if index_path.is_symlink() or index_path.stat().st_size > _MAX_INDEX_BYTES:
        raise HistoryIntegrityError("Linked or oversized tracking history index")

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise HistoryIntegrityError("Duplicate tracking history JSON key")
            value[key] = item
        return value

    payload = json.loads(index_path.read_bytes(), object_pairs_hook=unique)
    if (not isinstance(payload, dict) or set(payload) != {"schema", "state", "entries"}
            or payload["schema"] != SCHEMA or not isinstance(payload["entries"], list)
            or len(payload["entries"]) > _MAX_ENTRIES):
        raise HistoryIntegrityError("Invalid tracking history index")
    root, entries = index_path.parent.resolve(), {}
    for row in payload["entries"]:
        checkpoint()
        descriptor = TrackingHistoryDescriptor.from_dict(row, root)
        if descriptor.identity in entries:
            raise HistoryIntegrityError("Duplicate tracking revision identity")
        entries[descriptor.identity] = descriptor
    receipt = payload["state"]
    if not isinstance(receipt, dict):
        raise HistoryIntegrityError("Invalid tracking state receipt")
    with _verified_spool(_receipt_path(root, receipt, "tracking_state"), receipt, checkpoint) as owned:
        graph = load_tracking_bundle(owned, checkpoint=checkpoint)
    if not isinstance(graph, dict):
        raise HistoryIntegrityError("Invalid tracking workspace state")
    catalogue = TrackingHistoryCatalogue(root, entries, checkpoint=checkpoint)
    catalogue.verify_files()

    def entry(identity):
        if identity is None:
            return None
        if not isinstance(identity, str) or identity not in entries:
            raise HistoryIntegrityError("Tracking history selection has no descriptor")
        return entries[identity]

    graph["tapnext_revisions"] = [entry(key) for key in graph.get("tapnext_revisions") or ()]
    graph["tapnext_mode_history"] = {
        mode: [entry(key) for key in rows]
        for mode, rows in (graph.get("tapnext_mode_history") or {}).items()
    }
    graph["_history_catalogue"] = catalogue
    return graph
