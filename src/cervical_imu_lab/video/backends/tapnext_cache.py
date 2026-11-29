"""Exact-input, atomic raw-pass cache. Never cache fused validity or geometry.

Only complete numeric records are reusable. Cache failures are performance misses,
not tracking failures. Cache files are separate from saved scientific evidence.
"""

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from uuid import uuid4
import zipfile

import numpy as np

from cervical_imu_lab.video.processing_log import event, measure

VERSION = "tapnext_exact_raw_pass_v1"
ROOT_ENV = "CERVICAL_IMU_TAPNEXT_CACHE_ROOT"
MAX_RECORD_BYTES = 64 * 1024 * 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return sha256(canonical(value)).hexdigest()


def cache_root():
    from .neural_protocol import default_runtime_root
    return Path(os.environ.get(ROOT_ENV) or default_runtime_root().parent / "tapnext_pass_cache")


def array_digest(array):
    value = np.ascontiguousarray(array)
    return sha256(value.tobytes()).hexdigest()


def software_identity(manifest):
    """Include actual local source contents, not merely a declared git commit."""
    own = Path(__file__).parent
    files = [("worker/" + name, own / name) for name in
             ("neural_worker.py", "neural_protocol.py", "tapnext_corrections.py", "tapnext_cache.py")]
    package = Path(manifest.repository_root) / "tapnet"
    upstream = sorted(package.rglob("*.py"))
    if not upstream:
        raise ValueError("Cannot verify TAPNext source files for cache identity")
    files += [("upstream/" + p.relative_to(package).as_posix(), p) for p in upstream]
    return digest([(name, sha256(path.read_bytes()).hexdigest()) for name, path in files])


class PassCache:
    def __init__(self, frames, payload, manifest, execution):
        self.root = cache_root()
        self.payload = payload
        self.enabled = False
        self.common = None
        self.frame_hashes = []
        context = payload.get("cache_context")
        if not payload.get("reuse_pass_cache", True) or not context:
            return
        try:
            source = context.get("source_sha256", "")
            if len(source) != 64 or any(c not in "0123456789abcdef" for c in source):
                raise ValueError("Verified video identity is required for pass reuse")
            with measure("pass_cache_input_verification", frames=len(frames)):
                self.common = {
                    "version": VERSION, "input": context,
                    "runtime": manifest.runtime_identity(), "execution": execution,
                    "software_sha256": software_identity(manifest),
                    "prepared_shape": list(frames.shape[1:]), "dtype": str(frames.dtype),
                }
                canonical(self.common)
                self.frame_hashes = [array_digest(frame) for frame in frames]
            self.enabled = True
        except (OSError, ValueError, TypeError) as exc:
            event("pass_cache_unavailable", reason=str(exc))

    def identity(self, sequence, queries, origin, roi_shape, *, holder, direction, correction_policy=None):
        if not self.enabled:
            return None
        result = {"common": self.common, "holder": holder, "direction": direction,
                "frames": [[int(self.payload["frame_indices"][i]),
                            float(self.payload["timestamps_s"][i]), self.frame_hashes[i]] for i in sequence],
                "queries_float32": np.asarray(queries, dtype=np.float32).tolist(),
                "roi_origin": list(origin), "roi_shape": list(roi_shape)}
        if correction_policy is not None:
            result["correction_policy"] = correction_policy
        return result

    def path(self, identity):
        key = digest(identity)
        return self.root / key[:2] / (key + ".npz")

    def load(self, identity):
        if identity is None:
            return None
        path = self.path(identity)
        try:
            with zipfile.ZipFile(path) as archive:
                if set(archive.namelist()) != {"tracks.npy", "visible.npy", "confidence.npy", "record.npy"}:
                    raise ValueError("Unexpected cache members")
                if sum(i.file_size for i in archive.infolist()) > MAX_RECORD_BYTES:
                    raise ValueError("Oversized pass cache record")
            with np.load(path, allow_pickle=False) as data:
                record = json.loads(data["record"].tobytes().decode("utf-8"))
                arrays = {key: data[key].copy() for key in ("tracks", "visible", "confidence")}
            if record["identity"] != identity or record["key"] != digest(identity):
                raise ValueError("Pass identity mismatch")
            if record["array_sha256"] != {k: array_digest(v) for k, v in arrays.items()}:
                raise ValueError("Pass array digest mismatch")
            self.validate(identity, arrays)
            if not isinstance(record["metadata"], dict) or not np.isfinite(record["elapsed_s"]) or record["elapsed_s"] < 0:
                raise ValueError("Invalid cached pass metadata")
            return arrays["tracks"], arrays["visible"], arrays["confidence"], record
        except FileNotFoundError:
            return None
        except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile, EOFError) as exc:
            event("pass_cache_rejected", key=path.stem, reason=str(exc))
            return None

    @staticmethod
    def validate(identity, arrays):
        shape = (len(identity["frames"]), len(identity["queries_float32"]))
        tracks, visible, confidence = (arrays[k] for k in ("tracks", "visible", "confidence"))
        if (tracks.shape != (*shape, 2) or visible.shape != shape or confidence.shape != shape
                or tracks.dtype != np.float64 or visible.dtype != np.bool_ or confidence.dtype != np.float64
                or not np.isfinite(tracks[visible]).all() or not np.isfinite(confidence).all()
                or np.any((confidence < 0) | (confidence > 1))):
            raise ValueError("Invalid raw pass arrays")

    def save(self, identity, result, elapsed):
        if identity is None:
            return None
        path, temporary = self.path(identity), None
        try:
            arrays = dict(zip(("tracks", "visible", "confidence"), result[:3], strict=True))
            self.validate(identity, arrays)
            record = {"key": path.stem, "identity": identity, "metadata": result[3],
                      "array_sha256": {k: array_digest(v) for k, v in arrays.items()},
                      "elapsed_s": elapsed, "origin_request_id": self.payload.get("request_id"),
                      "created_utc": datetime.now(timezone.utc).isoformat()}
            encoded = np.frombuffer(canonical(record), dtype=np.uint8)
            if sum(a.nbytes for a in arrays.values()) + encoded.nbytes > MAX_RECORD_BYTES - 4096:
                raise ValueError("Pass is too large for cache")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.stem + "." + uuid4().hex + ".tmp")
            with temporary.open("xb") as stream:
                np.savez(stream, **arrays, record=encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            return record
        except (OSError, ValueError, TypeError) as exc:
            event("pass_cache_write_failed", key=path.stem, reason=str(exc))
            return None
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass


def publish_status(payload, **status):
    """Atomic small IPC status; no stdout parsing and no scientific authority."""
    event("pass_cache_status", **status)
    path = Path(payload["output_directory"]) / "pass-cache-status.json"
    temporary = path.with_name("pass-cache-status." + uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(canonical(status))
        os.replace(temporary, path)
    except OSError:
        pass
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
