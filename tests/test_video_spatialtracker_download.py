"""Mocked HTTP tests for pinned checkpoint download publication; no network."""

from __future__ import annotations

import importlib.util
from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def downloader(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "tools" / "download_spatialtracker_checkpoints.py"
    spec = importlib.util.spec_from_file_location("spatial_download_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "monotonic", lambda: 0.0)
    return module


class FakeResponse:
    def __init__(self, chunks, *, status=206, content_range=None):
        self.chunks = chunks
        self.status_code = status
        self.headers = {} if content_range is None else {"Content-Range": content_range}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        pass

    def iter_content(self, _chunk_size):
        yield from self.chunks


class FakeSession:
    def __init__(self, response=None):
        self.response = response
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if self.response is None:
            pytest.fail("unexpected HTTP request")
        return self.response


def test_resumed_range_is_exact_and_published_only_after_complete_digest(downloader, tmp_path):
    payload = b"pinned-checkpoint-bytes"
    destination = tmp_path / "model.safetensors"
    partial = destination.with_suffix(".safetensors.part")
    partial.write_bytes(payload[:7])
    session = FakeSession(FakeResponse(
        [payload[7:11], payload[11:]], content_range=f"bytes 7-{len(payload) - 1}/{len(payload)}",
    ))
    downloader.download_file(session, "https://example.invalid/pinned", destination,
                             len(payload), sha256(payload).hexdigest(), 1.0)
    assert destination.read_bytes() == payload
    assert not partial.exists()
    assert len(session.calls) == 1
    assert session.calls[0][1]["headers"] == {"Range": f"bytes=7-{len(payload) - 1}"}
    assert session.calls[0][1]["stream"] is True
    assert session.calls[0][1]["timeout"] == (15, 30)


@pytest.mark.parametrize("violation", ("wrong_range", "ignored_resume", "extra_bytes", "short_body"))
def test_http_range_violations_never_publish_unverified_checkpoint(downloader, tmp_path, violation):
    destination = tmp_path / "weights.bin"
    partial = destination.with_suffix(".bin.part")
    payload = b"abcdef"
    if violation == "wrong_range":
        response = FakeResponse([payload], content_range="bytes 0-4/6")
        error = ValueError
    elif violation == "ignored_resume":
        partial.write_bytes(payload[:2])
        response = FakeResponse([payload], status=200)
        error = ValueError
    elif violation == "extra_bytes":
        response = FakeResponse([payload, b"extra"], content_range="bytes 0-5/6")
        error = ValueError
    else:
        response = FakeResponse([payload[:3]], content_range="bytes 0-5/6")
        error = OSError
    with pytest.raises(error):
        downloader.download_file(FakeSession(response), "https://example.invalid/pinned", destination,
                                 len(payload), sha256(payload).hexdigest(), 1.0)
    assert not destination.exists()
    if violation == "ignored_resume":
        assert partial.read_bytes() == payload[:2]
    elif violation == "short_body":
        assert partial.read_bytes() == payload[:3]


def test_whole_file_hash_mismatch_retains_partial_without_publishing(downloader, tmp_path):
    destination = tmp_path / "weights.bin"
    payload = b"abcdef"
    response = FakeResponse([b"ABCDEF"], content_range="bytes 0-5/6")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        downloader.download_file(FakeSession(response), "https://example.invalid/pinned", destination,
                                 len(payload), sha256(payload).hexdigest(), 1.0)
    assert not destination.exists()
    assert destination.with_suffix(".bin.part").read_bytes() == b"ABCDEF"


@pytest.mark.parametrize("existing", (b"abcdef", b"ABCDEF", b"abc"))
def test_completed_files_are_verified_and_never_overwritten(downloader, tmp_path, existing):
    destination = tmp_path / "weights.bin"
    destination.write_bytes(existing)
    session = FakeSession()
    if existing == b"abcdef":
        downloader.download_file(session, "https://example.invalid/pinned", destination,
                                 6, sha256(b"abcdef").hexdigest(), 1.0)
    else:
        with pytest.raises(ValueError, match="existing file differs"):
            downloader.download_file(session, "https://example.invalid/pinned", destination,
                                     6, sha256(b"abcdef").hexdigest(), 1.0)
    assert not session.calls
    assert destination.read_bytes() == existing
    assert not destination.with_suffix(".bin.part").exists()


def test_large_download_rejects_unbounded_full_body_response(downloader, tmp_path):
    destination = tmp_path / "weights.bin"
    session = FakeSession(FakeResponse([], status=200))
    with pytest.raises(ValueError, match="bounded range"):
        downloader.download_file(session, "https://example.invalid/pinned", destination,
                                 16 * 1024 * 1024 + 1, "unused-before-hash", 1.0)
    assert not destination.exists()
    assert destination.with_suffix(".bin.part").stat().st_size == 0


def test_new_destination_during_download_is_not_overwritten(downloader, tmp_path):
    destination = tmp_path / "weights.bin"

    def chunks():
        yield b"abcdef"
        destination.write_bytes(b"another writer's result")

    session = FakeSession(FakeResponse(chunks(), content_range="bytes 0-5/6"))
    with pytest.raises(FileExistsError, match="destination appeared"):
        downloader.download_file(session, "https://example.invalid/pinned", destination,
                                 6, sha256(b"abcdef").hexdigest(), 1.0)
    assert destination.read_bytes() == b"another writer's result"
    assert destination.with_suffix(".bin.part").read_bytes() == b"abcdef"
