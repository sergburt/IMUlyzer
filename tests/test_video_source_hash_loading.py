"""Loading dispatch changes scheduling, never source identity checks."""

import hashlib
import os
from contextvars import ContextVar
from threading import get_ident
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QMainWindow

from cervical_imu_lab.persistence import hashing
from cervical_imu_lab.ui.session_load_io import SessionLoadIO
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench


def test_source_hash_loading_worker_preserves_context_and_exact_bytes(qtbot, tmp_path, monkeypatch):
    path = tmp_path / "source.bin"
    content = b"exact video bytes\x00\xff" * 90000
    path.write_bytes(content)
    owner = get_ident()
    calls = []
    marker = ContextVar("source-hash-test", default=None)
    original = hashing.hash_file

    def observe(source):
        calls.append((get_ident(), marker.get()))
        return original(source)

    monkeypatch.setattr(hashing, "hash_file", observe)
    expected = hashlib.sha256(content).hexdigest()
    assert VideoTrackingWorkbench._source_sha256(path) == expected
    assert calls == [(owner, None)]
    window = QMainWindow()
    qtbot.addWidget(window)
    token = marker.set("same verification context")
    try:
        with SessionLoadIO(window) as io:
            io.begin_install()
            assert VideoTrackingWorkbench._source_sha256(path) == expected
        assert calls[-1][0] != owner
        assert calls[-1][1] == "same verification context"
    finally:
        marker.reset(token)
    assert VideoTrackingWorkbench._source_sha256(path) == expected
    assert calls[-1] == (owner, None)


def test_source_hash_rechecks_same_size_and_mtime_bytes(qtbot, tmp_path):
    path = tmp_path / "source.bin"
    path.write_bytes(b"original")
    stat = path.stat()
    window = QMainWindow()
    qtbot.addWidget(window)
    with SessionLoadIO(window) as io:
        io.begin_install()
        first = VideoTrackingWorkbench._source_sha256(path)
        path.write_bytes(b"modified")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert path.stat().st_size == stat.st_size
        assert path.stat().st_mtime_ns == stat.st_mtime_ns
        second = VideoTrackingWorkbench._source_sha256(path)
    assert first == hashlib.sha256(b"original").hexdigest()
    assert second == hashlib.sha256(b"modified").hexdigest()
    assert second != first


def test_source_hash_read_error_propagates_from_loading_worker(qtbot, tmp_path):
    window = QMainWindow()
    qtbot.addWidget(window)
    with pytest.raises(FileNotFoundError):
        with SessionLoadIO(window) as io:
            io.begin_install()
            VideoTrackingWorkbench._source_sha256(tmp_path / "missing.bin")
    assert io.state == "Failed"


def test_loading_rejects_annotation_identity_before_decoder_or_points(qtbot, tmp_path):
    path = tmp_path / "changed-source.bin"
    path.write_bytes(b"changed footage")
    window = QMainWindow()
    qtbot.addWidget(window)
    # Only the hash accessor is needed before the mismatch guard. Accessing a
    # decoder or annotation widget would fail this deliberately minimal owner.
    owner = SimpleNamespace(_source_sha256=VideoTrackingWorkbench._source_sha256)
    payload = {"source_video": str(path), "source_video_sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        with SessionLoadIO(window) as io:
            io.begin_install()
            VideoTrackingWorkbench.load_session(owner, tmp_path / "session.json", setup_payload=payload)
