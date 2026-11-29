"""Owned snapshot bytes and load-scoped file hashes protected against mutation.

Only Windows deny-write/delete handles permit hash reuse. A timestamp is never
an integrity receipt. Other platforms and files which cannot be leased retain
fresh SHA-256 reads. Snapshot copies never link to or modify saved sessions.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import RLock

from .session_store import MAX_JSON_BYTES, SessionCorruptError, _linked, _safe_relative

_scope = ContextVar("verified_file_hash_scope", default=None)
_BLOCK = 1024 * 1024


def _check(checkpoint):
    if checkpoint is not None:
        checkpoint()


def _plain_path(path):
    path = Path(os.path.abspath(path))
    for part in (path, *path.parents):
        if _linked(part):
            raise OSError(f"File leases do not follow linked paths: {part}")
    return path


def _key(path):
    return os.path.normcase(os.path.abspath(path))


def _fresh_hash(path, checkpoint=None, *, on_bytes=None):
    digest = hashlib.sha256()
    _check(checkpoint)
    with Path(path).open("rb") as stream:
        while block := stream.read(_BLOCK):
            _check(checkpoint)
            digest.update(block)
            if on_bytes is not None:
                on_bytes(len(block))
    _check(checkpoint)
    return digest.hexdigest()


def _windows_handle(path, *, directory=False):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    create.restype = wintypes.HANDLE
    # Directories can still accept ordinary reads/writes of their children;
    # denying DELETE prevents an ancestor rename from changing the held path.
    handle = create(str(path), 0x80 if directory else 0x80000000,
                    3 if directory else 1, None, 3,
                    0x02000000 if directory else 0x80, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def _close_handle(handle):
    import ctypes
    from ctypes import wintypes

    close = ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle
    close.argtypes = (wintypes.HANDLE,)
    close.restype = wintypes.BOOL
    close(handle)


class VerifiedFileLease:
    """SHA-256 of a held, non-writable, non-replaceable Windows file.

    Close explicitly. Keeping this object alive intentionally prevents writes
    to its file; external recordings must only be leased during loading.
    """

    def __init__(self, path, *, checkpoint=None, _lock_directories=True):
        self.path = _plain_path(path)
        self._stream = None
        self._directories = []
        self._lock = RLock()
        if os.name != "nt":
            raise OSError("Mandatory file leases are only available on Windows")
        try:
            import msvcrt

            # Lock all ancestors, then check paths again before opening the file.
            if _lock_directories:
                for parent in reversed(self.path.parents):
                    self._directories.append(_windows_handle(parent, directory=True))
            _plain_path(self.path)
            handle = _windows_handle(self.path)
            try:
                fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            except BaseException:
                _close_handle(handle)
                raise
            self._stream = os.fdopen(fd, "rb")
            stat = os.fstat(self._stream.fileno())
            self.identity = (stat.st_dev, stat.st_ino)
            self.size = stat.st_size
            digest = hashlib.sha256()
            _check(checkpoint)
            while block := self._stream.read(_BLOCK):
                _check(checkpoint)
                digest.update(block)
            self.sha256 = digest.hexdigest()
            self.assert_intact()
            _check(checkpoint)
        except BaseException:
            self.close()
            raise

    def assert_intact(self):
        with self._lock:
            if self._stream is None:
                raise RuntimeError("Verified file lease has been closed")
            current = self.path.stat()
            if (current.st_dev, current.st_ino) != self.identity:
                raise SessionCorruptError("Leased file path changed during loading")

    def close(self):
        with self._lock:
            if self._stream is not None:
                self._stream.close()
                self._stream = None
            for handle in reversed(self._directories):
                _close_handle(handle)
            self._directories.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def _names(root, checkpoint=None):
    names = set()
    if _linked(root):
        raise SessionCorruptError("Linked snapshot directory")
    for path in root.rglob("*"):
        _check(checkpoint)
        if _linked(path):
            raise SessionCorruptError("Linked snapshot artifact")
        if path.is_file():
            name = path.relative_to(root).as_posix()
            _safe_relative(name)
            names.add(name)
        elif not path.is_dir():
            raise SessionCorruptError("Snapshot artifacts must be ordinary files")
    return names


class VerifiedSnapshotLease:
    """Private copied snapshot retained until its last live/lazy consumer retires."""

    @classmethod
    def capture(cls, directory, *, expected_manifest, expected_files=None,
                checkpoint=None, max_bytes=20 * 1024**3, max_files=100_000):
        source = _plain_path(directory)
        # Detach the receipt, so later caller mutation cannot amend validation.
        manifest = json.loads(json.dumps(expected_manifest, allow_nan=False))
        receipts = manifest.get("files")
        if not isinstance(receipts, dict) or "payload.json" not in receipts:
            raise SessionCorruptError("Snapshot receipt has no payload inventory")
        if expected_files is not None and receipts != expected_files:
            raise SessionCorruptError("Snapshot receipt inventories disagree")
        if len(receipts) + 1 > max_files:
            raise SessionCorruptError("Snapshot file count exceeds safety limit")
        total = 0
        for name, receipt in receipts.items():
            _safe_relative(name)
            if name == "manifest.json" or not isinstance(receipt, dict):
                raise SessionCorruptError("Invalid snapshot file receipt")
            size, digest = receipt.get("size"), receipt.get("sha256")
            if (type(size) is not int or size < 0 or not isinstance(digest, str)
                    or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)):
                raise SessionCorruptError("Invalid snapshot file size/hash receipt")
            total += size
        if total > max_bytes:
            raise SessionCorruptError("Snapshot size exceeds safety limit")
        names = set(receipts) | {"manifest.json"}
        if _names(source, checkpoint) != names:
            raise SessionCorruptError("Snapshot file inventory changed before copying")
        self = cls()
        self._temporary = tempfile.TemporaryDirectory(prefix="cervical-session-verified-")
        self.root = Path(self._temporary.name).resolve()
        self.files = {}
        self.bytes_verified = 0
        self._leases = {}
        self._directories = {}
        self._closed = False
        try:
            for name in sorted(names):
                _check(checkpoint)
                src, dst = source / _safe_relative(name), self.root / _safe_relative(name)
                _plain_path(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                if os.name == "nt":
                    for parent in reversed(dst.parents):
                        if parent not in self._directories:
                            self._directories[parent] = _windows_handle(parent, directory=True)
                limit = MAX_JSON_BYTES if name == "manifest.json" else receipts[name]["size"]
                digest, count = hashlib.sha256(), 0
                with src.open("rb") as incoming, dst.open("xb") as outgoing:
                    while block := incoming.read(_BLOCK):
                        _check(checkpoint)
                        count += len(block)
                        if count > limit:
                            raise SessionCorruptError(f"Snapshot file changed/oversized: {name}")
                        digest.update(block)
                        outgoing.write(block)
                if name == "manifest.json":
                    if json.loads(dst.read_text(encoding="utf-8")) != manifest:
                        raise SessionCorruptError("Snapshot manifest changed after verification")
                elif count != receipts[name]["size"] or digest.hexdigest() != receipts[name]["sha256"]:
                    raise SessionCorruptError(f"Snapshot bytes changed after verification: {name}")
                # Re-read the actual owned file under its mandatory lease. This
                # checks persisted copy bytes, not merely the incoming stream.
                if os.name == "nt":
                    lease = VerifiedFileLease(dst, checkpoint=checkpoint, _lock_directories=False)
                    self._leases[name] = lease
                    actual = lease.sha256
                else:
                    actual = _fresh_hash(dst, checkpoint)
                if actual != digest.hexdigest():
                    raise SessionCorruptError(f"Owned snapshot copy changed: {name}")
                self.bytes_verified += count * 2  # Incoming copy and actual persisted owned bytes.
                self.files[name] = actual
            if _names(source, checkpoint) != names:
                raise SessionCorruptError("Snapshot file inventory changed during copying")
            self.assert_intact(checkpoint=checkpoint)
            return self
        except BaseException:
            self.close()
            raise

    def assert_intact(self, *, checkpoint=None):
        if self._closed:
            raise RuntimeError("Verified snapshot lease has been closed")
        if _names(self.root, checkpoint) != set(self.files):
            raise SessionCorruptError("Owned snapshot file inventory changed")
        for name, digest in self.files.items():
            _check(checkpoint)
            lease = self._leases.get(name)
            if lease is not None:
                lease.assert_intact()
            elif _fresh_hash(self.root / name, checkpoint) != digest:
                raise SessionCorruptError("Owned snapshot bytes changed")

    def hash_file(self, path, *, checkpoint=None):
        if self._closed:
            raise RuntimeError("Verified snapshot lease has been closed")
        relative = Path(os.path.abspath(path)).relative_to(self.root).as_posix()
        if relative not in self.files:
            raise SessionCorruptError("File is not in the verified snapshot")
        _check(checkpoint)
        lease = self._leases.get(relative)
        if lease is not None:
            lease.assert_intact()
            return lease.sha256
        actual = _fresh_hash(path, checkpoint)
        if actual != self.files[relative]:
            raise SessionCorruptError("Owned snapshot bytes changed")
        return actual

    def close(self):
        if not self._closed:
            for lease in reversed(tuple(self._leases.values())):
                lease.close()
            self._leases.clear()
            for handle in reversed(tuple(self._directories.values())):
                _close_handle(handle)
            self._directories.clear()
            self._closed = True
        # TemporaryDirectory owns this exact newly-created directory only.
        # A consumer-held read handle can make Windows cleanup fail. Repeated
        # close may retry cleanup, but can never make the closed receipt usable.
        self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


class VerifiedFileHashScope:
    """Bounded, loading-only source leases; owned snapshots have separate owners."""

    def __init__(self, *, checkpoint=None, max_leases=128):
        self.checkpoint = checkpoint
        self.max_leases = max_leases
        self._leases = {}
        self._snapshots = []
        self._closed = False
        self._lock = RLock()
        self._statistics = {"hits": 0, "source_misses": 0, "snapshot_hits": 0,
                            "fallback_reads": 0, "bytes_verified": 0}

    def add_snapshot(self, snapshot):
        with self._lock:
            if self._closed:
                raise RuntimeError("File hash scope has been closed")
            snapshot.assert_intact(checkpoint=self.checkpoint)
            if not any(value is snapshot for value in self._snapshots):
                self._snapshots.append(snapshot)
                self._statistics["bytes_verified"] += snapshot.bytes_verified

    def hash_file(self, path):
        with self._lock:
            if self._closed:
                raise RuntimeError("File hash scope has been closed")
            _check(self.checkpoint)
            key = _key(path)
            for snapshot in self._snapshots:
                if Path(os.path.abspath(path)).is_relative_to(snapshot.root):
                    result = snapshot.hash_file(path, checkpoint=self.checkpoint)
                    self._statistics["snapshot_hits"] += 1
                    return result
            lease = self._leases.get(key)
            if lease is not None:
                lease.assert_intact()
                self._statistics["hits"] += 1
                return lease.sha256
            self._statistics["source_misses"] += 1
            if len(self._leases) < self.max_leases:
                try:
                    lease = VerifiedFileLease(path, checkpoint=self.checkpoint)
                except OSError:
                    pass  # No enforceable lease means no reusable receipt.
                else:
                    self._leases[key] = lease
                    self._statistics["bytes_verified"] += lease.size
                    return lease.sha256
            self._statistics["fallback_reads"] += 1
            return _fresh_hash(path, self.checkpoint, on_bytes=self._count_bytes)

    def _count_bytes(self, count):
        self._statistics["bytes_verified"] += count

    def statistics(self):
        """Bounded counts only: hits are source hits; owned hits are separate.

        Byte count includes both incoming/owned snapshot verification passes,
        first leased source verification, and fallback streaming reads. It is
        not a claim that repeated guard checks read those bytes again.
        """
        with self._lock:
            return dict(self._statistics)

    def close(self):
        with self._lock:
            for lease in self._leases.values():
                lease.close()
            self._leases.clear()
            self._snapshots.clear()
            self._closed = True


@contextmanager
def verified_file_hashes(*, checkpoint=None, max_leases=128):
    scope = VerifiedFileHashScope(checkpoint=checkpoint, max_leases=max_leases)
    token = _scope.set(scope)
    try:
        yield scope
    finally:
        _scope.reset(token)
        try:
            from cervical_imu_lab.loading_diagnostics import loading_event

            loading_event("Session file verification statistics", **scope.statistics())
        finally:
            scope.close()


def scoped_file_hash(path):
    """None outside the opt-in load scope; never weaken the ordinary hash path."""
    scope = _scope.get()
    return None if scope is None else scope.hash_file(path)


def register_snapshot(snapshot):
    """Associate owned files with the active load scope without taking ownership."""
    scope = _scope.get()
    if scope is not None:
        scope.add_snapshot(snapshot)
    else:
        snapshot.assert_intact()
