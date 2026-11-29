"""Focused unit tests for optional isolated learned tracking runtimes."""

from __future__ import annotations

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from cervical_imu_lab.video.backends.cotracker import CoTracker3Tracker
from cervical_imu_lab.video.backends.neural_protocol import (
    PROTOCOL_VERSION,
    RUNTIME_ROOT_ENV,
    NeuralRuntimeManifest,
    current_worker_script,
    default_runtime_root,
)
from cervical_imu_lab.video.backends.neural_worker import (
    _cotracker_online_windows,
    _prepare_roi,
    _restore_source_coordinates,
    _tapnext_support_points,
)
from cervical_imu_lab.video.backends.registry import get_backend, list_backends
from cervical_imu_lab.video.backends.tapir import TAPIRTracker
from cervical_imu_lab.video.backends.tapnext import TAPNextTracker


def _manifest(
    tmp_path: Path,
    *,
    backend_id: str,
    model_variant: str,
    model_options: dict[str, object] | None = None,
    write_to_runtime_root: bool = False,
) -> NeuralRuntimeManifest:
    repository = tmp_path / f"{backend_id}-repository"
    repository.mkdir(parents=True, exist_ok=True)
    checkpoint = tmp_path / f"{backend_id}.checkpoint"
    checkpoint.write_bytes(f"validated-{backend_id}-checkpoint".encode())
    payload = {
        "backend_id": backend_id,
        "model_variant": model_variant,
        "python_executable": sys.executable,
        "worker_script": str(current_worker_script()),
        "repository_root": str(repository),
        "repository_url": f"https://example.invalid/{backend_id}",
        "repository_commit": "1" * 40,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "device": "cpu",
        "validated": True,
        "protocol_version": PROTOCOL_VERSION,
        "model_options": model_options or {},
    }
    if write_to_runtime_root:
        manifest_path = tmp_path / backend_id / "manifest.json"
    else:
        manifest_path = tmp_path / f"{backend_id}.manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    return NeuralRuntimeManifest.from_path(manifest_path, expected_backend_id=backend_id)


def test_default_runtime_root_is_outside_project_and_can_be_overridden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(RUNTIME_ROOT_ENV, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    assert default_runtime_root() == (
        tmp_path / "LocalAppData" / "CervicalIMULab" / "runtimes"
    ).resolve()

    override = tmp_path / "scientific-runtime-override"
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(override))
    assert default_runtime_root() == override.resolve()


def test_deterministic_roi_and_inverse_coordinate_restoration(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        backend_id="tapir",
        model_variant="bootstapir",
        model_options={"roi_enabled": True, "roi_margin_px": 20, "roi_min_size_px": 128},
    )
    frames = np.zeros((3, 480, 640, 3), dtype=np.uint8)
    queries = np.column_stack(
        (
            np.linspace(280.0, 330.0, 16),
            np.linspace(130.0, 260.0, 16),
        )
    )
    roi, local, origin, metadata = _prepare_roi(frames, queries, manifest)

    assert roi.shape[0] == frames.shape[0]
    assert roi.shape[1] < frames.shape[1]
    assert roi.shape[2] < frames.shape[2]
    assert metadata["enabled"] is True
    assert metadata["origin_xy"] == list(origin)
    np.testing.assert_allclose(local, queries - np.asarray(origin))
    local_tracks = np.repeat(local[None, :, :], 3, axis=0)
    np.testing.assert_allclose(
        _restore_source_coordinates(local_tracks, origin),
        np.repeat(queries[None, :, :], 3, axis=0),
    )


def test_tapnext_support_queries_never_replace_or_reorder_endpoints(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path,
        backend_id="tapnext",
        model_variant="tapnextpp",
        model_options={
            "tapnext_support_points_xy": [[110.0, 215.0], [150.0, 245.0]],
            "tapnext_support_grid_size": 2,
        },
    )
    endpoints = np.arange(32, dtype=np.float32).reshape(16, 2)
    combined, support_count, metadata = _tapnext_support_points(
        endpoints,
        (200, 300),
        manifest,
        (100, 200),
    )

    np.testing.assert_array_equal(combined[:16], endpoints)
    assert support_count == 6
    assert metadata["endpoint_query_slice"] == [0, 16]
    assert metadata["support_query_slice"] == [16, 22]
    assert metadata["endpoint_order_preserved"] is True


@pytest.mark.parametrize(
    ("frame_count", "window_length", "expected"),
    [
        (1, 16, ((0, 1),)),
        (16, 16, ((0, 16),)),
        (17, 16, ((0, 16), (8, 17))),
        (45, 16, ((0, 16), (8, 24), (16, 32), (24, 40), (32, 45))),
    ],
)
def test_cotracker_online_windows_are_bounded_and_end_exactly_at_t(
    frame_count: int,
    window_length: int,
    expected: tuple[tuple[int, int], ...],
) -> None:
    windows = _cotracker_online_windows(frame_count, window_length)
    assert windows == expected
    assert all(0 < stop - start <= window_length for start, stop in windows)
    assert windows[-1][1] == frame_count


@pytest.mark.parametrize(
    ("backend_id", "variant", "expected_type"),
    [
        ("tapir", "tapir", TAPIRTracker),
        ("tapnext", "tapnextpp", TAPNextTracker),
        ("cotracker3", "cotracker3_online", CoTracker3Tracker),
    ],
)
def test_registry_exposes_only_validated_isolated_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend_id: str,
    variant: str,
    expected_type: type[object],
) -> None:
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(tmp_path))
    _manifest(
        tmp_path,
        backend_id=backend_id,
        model_variant=variant,
        write_to_runtime_root=True,
    )

    info = {item.id: item for item in list_backends()}[backend_id]
    assert info.available is True
    assert info.reason == ""
    backend = get_backend(backend_id)
    assert isinstance(backend, expected_type)
    assert backend.runtime is not None
    assert backend.runtime.manifest_path == tmp_path / backend_id / "manifest.json"


def test_registry_rejects_manifest_with_missing_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(tmp_path))
    manifest = _manifest(
        tmp_path,
        backend_id="tapir",
        model_variant="bootstapir",
        write_to_runtime_root=True,
    )
    manifest.checkpoint_path.unlink()

    info = {item.id: item for item in list_backends()}["tapir"]
    assert info.available is False
    assert "manifest is invalid" in info.reason
