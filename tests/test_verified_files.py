"""Mutation/ownership boundaries for prepared file handoffs, not timestamp caches."""

import hashlib
import json
import os
from concurrent.futures import CancelledError
from pathlib import Path

import pytest

from cervical_imu_lab.persistence import verified_files as module
from cervical_imu_lab.persistence.hashing import hash_file
from cervical_imu_lab.persistence.session_store import SessionCorruptError
from cervical_imu_lab.persistence.verified_files import (
    VerifiedFileLease,
    VerifiedSnapshotLease,
    verified_file_hashes,
)


def _snapshot(tmp_path):
    root = tmp_path / "saved"
    root.mkdir()
    values = {"payload.json": b'{"schema_version": 1}', "artifacts/data.bin": b"scientific evidence"}
    receipts = {}
    for name, value in values.items():
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(value)
        receipts[name] = {"size": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    manifest = {"schema_version": 1, "session_id": "example", "revision": 2, "files": receipts}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, manifest


def test_owned_snapshot_uses_copy_and_original_changes_do_not_affect_it(tmp_path):
    root, manifest = _snapshot(tmp_path)
    with VerifiedSnapshotLease.capture(root, expected_manifest=manifest) as lease:
        copied = lease.root
        original = root / "artifacts/data.bin"
        owned = copied / "artifacts/data.bin"
        assert os.stat(original).st_ino != os.stat(owned).st_ino
        original.write_bytes(b"modified externally")
        (root / "payload.json").unlink()
        assert owned.read_bytes() == b"scientific evidence"
        lease.assert_intact()
        assert lease.hash_file(owned) == manifest["files"]["artifacts/data.bin"]["sha256"]
    assert not copied.exists()
    assert original.read_bytes() == b"modified externally"
    with pytest.raises(RuntimeError, match="closed"):
        lease.hash_file(owned)


@pytest.mark.parametrize("change", ["bytes", "same_size", "manifest", "additional", "missing"])
def test_capture_rejects_source_changed_after_verification(tmp_path, change):
    root, manifest = _snapshot(tmp_path)
    path = root / "artifacts/data.bin"
    if change == "bytes":
        path.write_bytes(b"changed")
    elif change == "same_size":
        original_stat = path.stat()
        path.write_bytes(b"x" * original_stat.st_size)
        os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    elif change == "manifest":
        changed = dict(manifest, revision=3)
        (root / "manifest.json").write_text(json.dumps(changed), encoding="utf-8")
    elif change == "additional":
        (root / "unknown.bin").write_bytes(b"unknown")
    else:
        path.unlink()
    with pytest.raises(SessionCorruptError, match="changed"):
        VerifiedSnapshotLease.capture(root, expected_manifest=manifest)


def test_capture_cancel_discards_only_temporary_copy(tmp_path, monkeypatch):
    root, manifest = _snapshot(tmp_path)
    created = []
    temporary = module.tempfile.TemporaryDirectory

    def temp(*args, **kwargs):
        result = temporary(*args, **kwargs)
        created.append(Path(result.name))
        return result

    monkeypatch.setattr(module.tempfile, "TemporaryDirectory", temp)
    calls = 0

    def checkpoint():
        nonlocal calls
        calls += 1
        if calls == 6:
            raise CancelledError()

    with pytest.raises(CancelledError):
        VerifiedSnapshotLease.capture(root, expected_manifest=manifest, checkpoint=checkpoint)
    assert created and all(not path.exists() for path in created)
    assert (root / "artifacts/data.bin").read_bytes() == b"scientific evidence"


@pytest.mark.parametrize("name", ["../outside", "C:/outside", "aux\\data.bin", "manifest.json"])
def test_unsafe_snapshot_receipts_rejected(tmp_path, name):
    root, manifest = _snapshot(tmp_path)
    manifest["files"][name] = {"size": 0, "sha256": "0" * 64}
    with pytest.raises(SessionCorruptError):
        VerifiedSnapshotLease.capture(root, expected_manifest=manifest)


@pytest.mark.skipif(os.name != "nt", reason="Windows mandatory sharing leases")
def test_file_lease_blocks_write_replace_and_parent_rename_but_allows_reads(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    path = root / "video.mov"
    path.write_bytes(b"movie")
    with VerifiedFileLease(path) as lease:
        assert lease.sha256 == hashlib.sha256(b"movie").hexdigest()
        assert path.read_bytes() == b"movie"
        with pytest.raises(OSError):
            path.write_bytes(b"other")
        with pytest.raises(OSError):
            path.unlink()
        with pytest.raises(OSError):
            root.rename(tmp_path / "replacement")
        lease.assert_intact()
    path.write_bytes(b"allowed after release")


@pytest.mark.skipif(os.name != "nt", reason="Windows mandatory sharing leases")
def test_owned_files_locked_until_snapshot_release(tmp_path):
    root, manifest = _snapshot(tmp_path)
    lease = VerifiedSnapshotLease.capture(root, expected_manifest=manifest)
    try:
        with pytest.raises(OSError):
            (lease.root / "artifacts/data.bin").write_bytes(b"change")
        with pytest.raises(OSError):
            lease.root.rename(lease.root.with_name(lease.root.name + "-moved"))
    finally:
        lease.close()
    lease.close()


def test_unavailable_lease_never_reuses_hash(tmp_path, monkeypatch):
    path = tmp_path / "value.bin"
    path.write_bytes(b"aaaa")

    def unavailable(*_args, **_kwargs):
        raise OSError("busy or unsupported")

    monkeypatch.setattr(module, "VerifiedFileLease", unavailable)
    with verified_file_hashes():
        first = hash_file(path)
        original_stat = path.stat()
        path.write_bytes(b"bbbb")
        os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        second = hash_file(path)
    assert first != second


@pytest.mark.skipif(os.name != "nt", reason="Windows mandatory sharing leases")
def test_hash_scope_reuses_only_held_files_and_releases_at_exit(tmp_path, monkeypatch):
    path = tmp_path / "value.bin"
    path.write_bytes(b"value")
    leases = []
    original = module.VerifiedFileLease

    def make_lease(*args, **kwargs):
        result = original(*args, **kwargs)
        leases.append(result)
        return result

    monkeypatch.setattr(module, "VerifiedFileLease", make_lease)
    with verified_file_hashes() as scope:
        first = hash_file(path)
        assert hash_file(path) == first
        assert len(leases) == 1
        assert scope.statistics() == {"hits": 1, "source_misses": 1, "snapshot_hits": 0,
                                      "fallback_reads": 0, "bytes_verified": len(b"value")}
        with pytest.raises(OSError):
            path.write_bytes(b"other")
    path.write_bytes(b"other")
    assert hash_file(path) != first
    with pytest.raises(RuntimeError, match="closed"):
        scope.hash_file(path)


def test_scope_snapshot_owner_is_not_closed_with_scope(tmp_path):
    root, manifest = _snapshot(tmp_path)
    with VerifiedSnapshotLease.capture(root, expected_manifest=manifest) as lease:
        with verified_file_hashes() as scope:
            scope.add_snapshot(lease)
            path = lease.root / "artifacts/data.bin"
            assert hash_file(path) == manifest["files"]["artifacts/data.bin"]["sha256"]
            assert scope.statistics()["snapshot_hits"] == 1
            assert scope.statistics()["source_misses"] == 0
            assert scope.statistics()["bytes_verified"] == lease.bytes_verified
        lease.assert_intact()
        assert path.read_bytes() == b"scientific evidence"


def test_scope_bound_falls_back_to_fresh_hash(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"first")
    with verified_file_hashes(max_leases=0):
        first = hash_file(path)
        path.write_bytes(b"second")
        assert hash_file(path) != first


def test_scope_hit_still_honours_cancellation(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"first")
    cancel = False

    def checkpoint():
        if cancel:
            raise CancelledError()

    with verified_file_hashes(checkpoint=checkpoint):
        hash_file(path)
        cancel = True
        with pytest.raises(CancelledError):
            hash_file(path)


def test_closed_snapshot_cleanup_can_retry_without_revalidating(tmp_path, monkeypatch):
    root, manifest = _snapshot(tmp_path)
    lease = VerifiedSnapshotLease.capture(root, expected_manifest=manifest)
    cleanup = lease._temporary.cleanup

    def busy():
        raise PermissionError("consumer handle still open")

    monkeypatch.setattr(lease._temporary, "cleanup", busy)
    with pytest.raises(PermissionError):
        lease.close()
    with pytest.raises(RuntimeError, match="closed"):
        lease.assert_intact()
    monkeypatch.setattr(lease._temporary, "cleanup", cleanup)
    lease.close()
    assert not lease.root.exists()
