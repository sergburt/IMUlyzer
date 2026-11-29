"""Bounded, checksummed shared evidence records; legacy single-document reads."""

import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

LEGACY_SCHEMA = "cervical_imu_lab.shared_measurements_bundle.v1"
SCHEMA = "cervical_imu_lab.shared_measurements_bundle.v2"
MAX_BYTES = 512 * 1024**2  # Per record, and the legacy single JSON document.
MAX_TOTAL_BYTES = 4 * 1024**3
MAX_MANIFEST_BYTES = 16 * 1024**2
MAX_RECORDS = 100_000


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":")).encode("utf-8")


def _write(archive, name, raw):
    info = zipfile.ZipInfo(name)  # Fixed timestamp permits unchanged-save deduplication.
    info.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(info, raw)


def save_shared_measurements(payload, path):
    """Split top-level mappings by record without changing any registry contents.

    Datasets, figures and comparisons remain independent complete JSON records.
    Avoid materializing the entire historical registry as one giant JSON string.
    Publish atomically so serialization/disk failures cannot overwrite a prior save.
    """
    if not isinstance(payload, dict) or any(not isinstance(key, str) for key in payload):
        raise ValueError("Shared measurements must be a JSON object with string keys")
    path = Path(path)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w+b") as stream, zipfile.ZipFile(
            stream, "w", compression=zipfile.ZIP_DEFLATED,
        ) as archive:
            fields, total, count = [], 0, 0

            def document(value):
                nonlocal total, count
                if count >= MAX_RECORDS:
                    raise ValueError("Too many shared measurements records")
                raw = _json_bytes(value)
                if len(raw) > MAX_BYTES:
                    raise ValueError("Shared video measurement record exceeds the archive safety limit")
                total += len(raw)
                if total > MAX_TOTAL_BYTES:
                    raise ValueError("Shared video measurements exceed the total archive safety limit")
                name = f"records/{count:06d}.json"
                count += 1
                _write(archive, name, raw)
                return {"member": name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

            for key in sorted(payload):
                value = payload[key]
                if isinstance(value, dict):
                    if any(not isinstance(item, str) for item in value):
                        raise ValueError("Shared measurements record keys must be strings")
                    fields.append({"key": key, "kind": "mapping", "items": [
                        {"key": item, "document": document(value[item])} for item in sorted(value)
                    ]})
                else:
                    fields.append({"key": key, "kind": "value", "document": document(value)})
            manifest = _json_bytes({"schema": SCHEMA, "bytes": total, "fields": fields})
            if len(manifest) > MAX_MANIFEST_BYTES:
                raise ValueError("Oversized shared measurements manifest")
            _write(archive, "manifest.json", manifest)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_document(archive, descriptor):
    if not isinstance(descriptor, dict):
        raise ValueError("Invalid shared measurements record descriptor")
    name = descriptor.get("member")
    info = archive.getinfo(name)
    size = descriptor.get("bytes")
    if type(size) is not int or size < 0 or size > MAX_BYTES or info.file_size != size:
        raise ValueError("Oversized or inconsistent shared measurements document")
    raw = archive.read(name)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != descriptor.get("sha256"):
        raise ValueError("Shared measurements archive checksum mismatch")
    return json.loads(raw)


def _load_legacy(archive, descriptor, names):
    if names != {"manifest.json", "measurements.json"}:
        raise ValueError("Invalid shared measurements archive inventory")
    if archive.getinfo("manifest.json").file_size > 4096:
        raise ValueError("Oversized shared measurements manifest")
    payload = _read_document(archive, {**descriptor, "member": "measurements.json"})
    if not isinstance(payload, dict):
        raise ValueError("Shared measurements must be a JSON object")
    return payload


def _load_records(archive, manifest, names):
    fields = manifest.get("fields")
    if not isinstance(fields, list):
        raise ValueError("Invalid shared measurements fields")
    expected, seen_keys, total, records = {"manifest.json"}, set(), 0, []
    # Validate the complete inventory and resource budget BEFORE decompressing records.
    for field in fields:
        if not isinstance(field, dict) or not isinstance(field.get("key"), str):
            raise ValueError("Invalid shared measurements field")
        key = field["key"]
        if key in seen_keys:
            raise ValueError("Duplicate shared measurements field")
        seen_keys.add(key)
        kind = field.get("kind")
        if kind == "mapping" and isinstance(field.get("items"), list):
            items = field["items"]
            keys = [item.get("key") if isinstance(item, dict) else None for item in items]
            if any(not isinstance(item, str) for item in keys) or len(keys) != len(set(keys)):
                raise ValueError("Invalid or duplicate shared measurements record keys")
        elif kind == "value":
            items = [field]
        else:
            raise ValueError("Invalid shared measurements field kind")
        for item in items:
            document = item.get("document")
            if not isinstance(document, dict):
                raise ValueError("Invalid shared measurements record descriptor")
            name = document.get("member")
            size = document.get("bytes")
            if name != f"records/{len(records):06d}.json" or name not in names:
                raise ValueError("Invalid shared measurements archive inventory")
            if (type(size) is not int or not 0 <= size <= MAX_BYTES
                    or archive.getinfo(name).file_size != size):
                raise ValueError("Oversized or inconsistent shared measurements document")
            total += size
            expected.add(name)
            records.append(document)
    if names != expected or len(records) > MAX_RECORDS:
        raise ValueError("Invalid shared measurements archive inventory")
    if total > MAX_TOTAL_BYTES or type(manifest.get("bytes")) is not int or total != manifest["bytes"]:
        raise ValueError("Oversized or inconsistent shared measurements archive")
    payload = {}
    for field in fields:
        payload[field["key"]] = (
            {item["key"]: _read_document(archive, item["document"]) for item in field["items"]}
            if field["kind"] == "mapping" else _read_document(archive, field["document"])
        )
    return payload


def load_shared_measurements(path):
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = {item.filename for item in infos}
        if (not infos or len(infos) > MAX_RECORDS + 1 or len(names) != len(infos)
                or "manifest.json" not in names):
            raise ValueError("Invalid shared measurements archive inventory")
        if archive.getinfo("manifest.json").file_size > MAX_MANIFEST_BYTES:
            raise ValueError("Oversized shared measurements manifest")
        manifest = json.loads(archive.read("manifest.json"))
        if not isinstance(manifest, dict):
            raise ValueError("Unsupported shared measurements archive schema")
        if manifest.get("schema") == LEGACY_SCHEMA:
            return _load_legacy(archive, manifest, names)
        if manifest.get("schema") == SCHEMA:
            return _load_records(archive, manifest, names)
        raise ValueError("Unsupported shared measurements archive schema")
