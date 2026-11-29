"""Lossless, content-addressed Methods rescue. JSON/NPY only, never pickle.

The format factors canonical metadata bytes without changing their contents.
The receipt digest is computed by the original app's exact v1 contracts.
"""

import gzip
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

SCHEMA = "cervical_imu_lab.imu_comparison_compact.v2"
MAX_BYTES = 8 * 1024**3
MAX_BLOB_BYTES = 1024**3


def checked_sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid content identifier")
    return value


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_new(path, data):
    with open(path, "xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class Blobs:
    def __init__(self, root, writing=False):
        self.root = Path(root)
        self.memo = {}
        self.owners = []  # Prevent id reuse for temporary mappings during export.
        self.cache = {}
        self.cache_bytes = 0
        if writing:
            self.root.mkdir(exist_ok=False)

    def put(self, value, depth=0):
        container = isinstance(value, (Mapping, list, tuple))
        if container and id(value) in self.memo:
            return self.memo[id(value)]
        if isinstance(value, Mapping) and depth < 3:
            encoded = ["map", {key: self.put(item, depth + 1) for key, item in sorted(value.items())}]
        else:
            data = canonical(value)
            sha = digest(data)
            path = self.root / (sha + ".json.gz")
            if not path.exists():
                write_new(path, gzip.compress(data, compresslevel=1, mtime=0))
            encoded = ["blob", sha]
        if container:
            self.memo[id(value)] = encoded
            self.owners.append(value)
        return encoded

    def put_bytes(self, data):
        sha = digest(data)
        path = self.root / (sha + ".json.gz")
        if not path.exists():
            write_new(path, gzip.compress(data, compresslevel=1, mtime=0))
        return sha

    def get(self, sha):
        checked_sha(sha)
        if sha in self.cache:
            return self.cache[sha]
        with gzip.open(self.root / (sha + ".json.gz"), "rb") as stream:
            data = stream.read(MAX_BLOB_BYTES + 1)
        if len(data) > MAX_BLOB_BYTES:
            raise ValueError("Comparison metadata blob exceeds size limit")
        if digest(data) != sha:
            raise ValueError("Metadata blob checksum mismatch: " + sha)
        if len(data) < 64 * 1024 * 1024:
            if self.cache_bytes + len(data) > 192 * 1024 * 1024:
                self.cache.clear()
                self.cache_bytes = 0
            self.cache[sha] = data
            self.cache_bytes += len(data)
        return data

    def chunks(self, encoded):
        kind, value = encoded
        if kind == "blob":
            yield self.get(value)
        elif kind == "map":
            yield b"{"
            for index, (key, node) in enumerate(sorted(value.items())):
                if index:
                    yield b","
                yield canonical(key)
                yield b":"
                yield from self.chunks(node)
            yield b"}"
        else:
            raise ValueError("Unknown metadata encoding")


def output_digest(row, blobs):
    sha = hashlib.sha256()
    descriptors = {key: value["descriptor"] for key, value in row["arrays"].items()}
    sha.update(b'{"arrays":' + canonical(descriptors) + b',"metadata":')
    for chunk in blobs.chunks(row["metadata"]):
        sha.update(chunk)
    sha.update(b',"missing_observation_count":' + canonical(row["missing_observation_count"]))
    sha.update(b',"valid_observation_count":' + canonical(row["valid_observation_count"]) + b"}")
    return sha.hexdigest()


def identities(header, rows):
    science = []
    execution = []
    for row in rows:
        available = row["status"] in ("completed", "cached")
        science.append(
            {
                "attempt_sha256": row["attempt_sha256"],
                "state": "available" if available else row["status"],
                "message": "" if available else row["message"],
                "exception_type": "" if available else row["exception_type"],
                "output_sha256": row["output_sha256"],
            }
        )
        execution.append(
            {
                k: row[k]
                for k in (
                    "attempt_sha256",
                    "status",
                    "runtime_seconds",
                    "message",
                    "exception_type",
                    "output_sha256",
                )
            }
        )
    sci = digest(
        canonical(
            {
                "schema": "cervical_imu_lab.imu_comparison_result_identity.v1",
                "manifest_sha256": header["manifest_sha256"],
                "run_state": header["state"],
                "records": science,
            }
        )
    )
    receipt = digest(
        canonical(
            {
                "schema": "cervical_imu_lab.comparison_execution_receipt.v1",
                "manifest_sha256": header["manifest_sha256"],
                "scientific_sha256": sci,
                "state": header["state"],
                "runtime_seconds": header["runtime_seconds"],
                "records": execution,
            }
        )
    )
    return sci, receipt


def export_rescue(result, root, execution_key):
    root = Path(root)
    root.mkdir(exist_ok=False)
    arrays_root = root / "arrays"
    arrays_root.mkdir()
    blobs = Blobs(root / "metadata", writing=True)
    manifest = result.manifest._base_dict()
    manifest.update(manifest_sha256=result.manifest.manifest_sha256, run_id=result.manifest.run_id)
    snapshots = [
        {"name": s.name, "sha256": blobs.put_bytes(s.canonical_json.encode("utf-8"))}
        for s in result.manifest.evidence_snapshots
    ]
    header = {
        "schema": SCHEMA,
        "execution_key": execution_key,
        "manifest": manifest,
        "snapshots": snapshots,
        "manifest_sha256": result.manifest.manifest_sha256,
        "state": result.state.value,
        "runtime_seconds": result.runtime_seconds,
        "record_count": len(result.records),
    }
    write_new(root / "header.json", canonical(header))
    rows = []
    started = time.monotonic()
    # Write every numerical array first, so scientific trajectories are preserved early.
    for record in result.records:
        row = {
            "ordinal": record.attempt.ordinal,
            "trial_id": record.attempt.trial_id,
            "role": record.attempt.role,
            "attempt_sha256": record.attempt.attempt_sha256,
            "status": record.status.value,
            "runtime_seconds": record.runtime_seconds,
            "message": record.message,
            "exception_type": record.exception_type,
            "output_sha256": None,
            "arrays": {},
        }
        if record.output is not None:
            row.update(
                valid_observation_count=record.output.valid_observation_count,
                missing_observation_count=record.output.missing_observation_count,
            )
            for name, array in sorted(record.output.arrays.items()):
                a = np.ascontiguousarray(array)
                if a.dtype.hasobject:
                    raise TypeError("Object arrays are forbidden")
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, a, allow_pickle=False)
                data = buffer.getvalue()
                sha = digest(data)
                path = arrays_root / (sha + ".npy")
                if not path.exists():
                    write_new(path, data)
                row["arrays"][name] = {
                    "file": sha + ".npy",
                    "npy_sha256": sha,
                    "descriptor": {
                        "dtype": a.dtype.str,
                        "shape": list(a.shape),
                        "bytes_sha256": digest(a.tobytes(order="C")),
                        "nbytes": int(a.nbytes),
                    },
                }
        rows.append(row)
    with open(root / "records.jsonl", "xb") as journal:
        for record, row in zip(result.records, rows, strict=True):
            if record.output is not None:
                row["metadata"] = blobs.put(record.output.metadata)
                row["output_sha256"] = record.output.output_sha256
            journal.write(canonical(row) + b"\n")
        journal.flush()
        os.fsync(journal.fileno())
    sci, receipt = identities(header, rows)
    if execution_key.split("@", 1)[1] != receipt:
        raise ValueError("Rescue does not match original execution receipt")
    done = {
        "records": len(rows),
        "scientific_sha256": sci,
        "execution_sha256": receipt,
        "elapsed_s": time.monotonic() - started,
        "header_sha256": digest((root / "header.json").read_bytes()),
        "records_sha256": digest((root / "records.jsonl").read_bytes()),
    }
    write_new(root / "COMPLETE.json", canonical(done))
    return done


def verify_rescue(root, *, _return_state=False):
    root = Path(root)
    done = json.loads((root / "COMPLETE.json").read_bytes())
    header_bytes = (root / "header.json").read_bytes()
    rows_bytes = (root / "records.jsonl").read_bytes()
    if not (digest(header_bytes) == done["header_sha256"]):
        raise ValueError("Comparison archive integrity check failed")
    if not (digest(rows_bytes) == done["records_sha256"]):
        raise ValueError("Comparison archive integrity check failed")
    header = json.loads(header_bytes)
    if header.get("schema") not in (SCHEMA, "imulyzer_lossless_methods_rescue.v1"):
        raise ValueError("Unsupported compact comparison schema")
    rows = [json.loads(line) for line in rows_bytes.splitlines()]
    if not (len(rows) == header["record_count"] == done["records"]):
        raise ValueError("Comparison archive integrity check failed")
    from cervical_imu_lab.estimation.comparison_runner import build_attempts
    from cervical_imu_lab.persistence.comparison_bundle import _parse_manifest

    blobs = Blobs(root / "metadata")
    snapshots = None
    if header["schema"] == SCHEMA:
        from cervical_imu_lab.estimation.comparison_specs import EvidenceSnapshot

        snapshots = tuple(
            EvidenceSnapshot(s["name"], blobs.get(s["sha256"]).decode("utf-8")) for s in header["snapshots"]
        )
        if any(s.sha256 != row["sha256"] for s, row in zip(snapshots, header["snapshots"], strict=True)):
            raise ValueError("Noncanonical evidence snapshot")
    manifest = _parse_manifest(header["manifest"], snapshots=snapshots)
    if not (manifest.manifest_sha256 == header["manifest_sha256"]):
        raise ValueError("Comparison archive integrity check failed")
    attempts = build_attempts(manifest)
    if not (len(attempts) == len(rows)):
        raise ValueError("Comparison archive integrity check failed")
    checked = {}
    for attempt, row in zip(attempts, rows, strict=True):
        if not (attempt.attempt_sha256 == row["attempt_sha256"]):
            raise ValueError("Comparison archive integrity check failed")
        if not (
            attempt.ordinal == row["ordinal"]
            and attempt.trial_id == row["trial_id"]
            and attempt.role == row["role"]
        ):
            raise ValueError("Comparison archive integrity check failed")
        for entry in row["arrays"].values():
            filename = entry["file"]
            checked_sha(entry["npy_sha256"])
            if not (filename == entry["npy_sha256"] + ".npy"):
                raise ValueError("Comparison archive integrity check failed")
            if filename not in checked:
                data = (root / "arrays" / filename).read_bytes()
                if not (digest(data) == entry["npy_sha256"]):
                    raise ValueError("Comparison archive integrity check failed")
                a = np.load(io.BytesIO(data), allow_pickle=False)
                checked[filename] = {
                    "dtype": a.dtype.str,
                    "shape": list(a.shape),
                    "bytes_sha256": digest(a.tobytes(order="C")),
                    "nbytes": int(a.nbytes),
                }
            if not (checked[filename] == entry["descriptor"]):
                raise ValueError("Comparison archive integrity check failed")
        if row["output_sha256"] is not None:
            if not (output_digest(row, blobs) == row["output_sha256"]):
                raise ValueError("Comparison archive integrity check failed")
    sci, receipt = identities(header, rows)
    if not (
        sci == done["scientific_sha256"]
        and receipt == done["execution_sha256"] == header["execution_key"].split("@")[1]
    ):
        raise ValueError("Comparison archive integrity check failed")
    report = {"verified": True, "records": len(rows), "unique_array_files": len(checked), **done}
    if _return_state:
        return report, header, rows, manifest
    return report


def load_rescue(root):
    """Return a normal ComparisonRunResult, preserving shared immutable metadata."""
    root = Path(root)
    report, header, rows, manifest = verify_rescue(root, _return_state=True)
    from cervical_imu_lab.estimation.comparison_runner import (
        AttemptOutput,
        AttemptRecord,
        AttemptStatus,
        ComparisonRunResult,
        RunState,
        _FrozenMetadata,
        build_attempts,
        freeze_shared_metadata,
    )

    # Evidence is already independently parsed and validated above; do not parse
    # the same 362 MB manifest again simply to construct the result.
    del header["manifest"]
    blobs = Blobs(root / "metadata")
    decoded = {}

    def decode(node):
        kind, value = node
        if kind == "blob":
            if value not in decoded:
                decoded[value] = freeze_shared_metadata(json.loads(blobs.get(value)))
            return decoded[value]
        # Every child has already been owned and recursively frozen above.
        # Re-freezing would recopy huge immutable tuple blobs for every attempt.
        return _FrozenMetadata({key: decode(item) for key, item in value.items()})

    records = []
    for attempt, row in zip(build_attempts(manifest), rows, strict=True):
        output = None
        if row["output_sha256"] is not None:
            arrays = {
                name: np.load(root / "arrays" / entry["file"], allow_pickle=False)
                for name, entry in row["arrays"].items()
            }
            output = AttemptOutput(
                arrays,
                decode(row["metadata"]),
                row["valid_observation_count"],
                row["missing_observation_count"],
            )
            object.__setattr__(output, "_output_digest", row["output_sha256"])
        records.append(
            AttemptRecord(
                attempt,
                AttemptStatus(row["status"]),
                row["runtime_seconds"],
                output,
                row["message"],
                row["exception_type"],
            )
        )
    result = ComparisonRunResult(
        manifest, RunState(header["state"]), tuple(records), header["runtime_seconds"]
    )
    object.__setattr__(result, "_scientific_digest", report["scientific_sha256"])
    object.__setattr__(result, "_execution_digest", report["execution_sha256"])
    return result


def _extract(source, root):
    """Bounded, allow-listed extraction; never interpret archive paths."""
    with zipfile.ZipFile(source) as archive:
        infos = archive.infolist()
        names = [i.filename for i in infos]
        allowed = re.compile(
            r"(?:header\.json|records\.jsonl|COMPLETE\.json|arrays/[0-9a-f]{64}\.npy|metadata/[0-9a-f]{64}\.json\.gz)"
        )
        if (
            len(infos) > 20000
            or len(set(names)) != len(names)
            or any(not allowed.fullmatch(n) for n in names)
        ):
            raise ValueError("Unsafe or duplicate compact comparison members")
        if sum(i.file_size for i in infos) > MAX_BYTES:
            raise ValueError("Comparison exceeds size limit")
        for item in infos:
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Comparison symlinks are forbidden")
            target = root / item.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)


def load_compact_bundle(path):
    from .hashing import hash_file

    path = Path(path).resolve()
    before = hash_file(path)
    with tempfile.TemporaryDirectory(prefix="imulyzer-methods-read-") as directory:
        _extract(path, Path(directory))
        result = load_rescue(directory)
    if hash_file(path) != before:
        raise ValueError("Comparison changed while loading")
    object.__setattr__(result, "_bundle_source", (str(path), before))
    return result


def export_compact_bundle(result, path):
    """Atomically publish a verified bundle, reusing immutable saved bytes."""
    from cervical_imu_lab.services.comparison_registry import comparison_execution_key

    from .hashing import hash_file

    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".methods-write-", dir=path.parent) as directory:
        temporary = Path(directory) / "result.imucmp"
        source = result._bundle_source
        if source and Path(source[0]).is_file() and hash_file(source[0]) == source[1]:
            shutil.copyfile(source[0], temporary)
            if hash_file(temporary) != source[1]:
                raise ValueError("Copied Methods bundle checksum mismatch")
        else:
            root = Path(directory) / "contents"
            export_rescue(result, root, comparison_execution_key(result))
            # Verify the independently encoded scientific values before publication.
            verify_rescue(root)
            with zipfile.ZipFile(
                temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as archive:
                for member in sorted(root.rglob("*")):
                    if member.is_file():
                        archive.write(member, member.relative_to(root).as_posix())
            with zipfile.ZipFile(temporary) as archive:
                if archive.testzip() is not None:
                    raise ValueError("Written comparison ZIP failed CRC verification")
        checksum = hash_file(temporary)
        os.replace(temporary, path)
    object.__setattr__(result, "_bundle_source", (str(path), checksum))
    return path
