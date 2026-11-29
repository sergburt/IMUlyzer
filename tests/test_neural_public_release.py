"""Public package boundaries and movable registrations; no real model downloads."""

import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from cervical_imu_lab.video.backends.neural_protocol import NeuralRuntimeManifest


def test_relative_runtime_paths_follow_manifest_when_package_moves(tmp_path, monkeypatch):
    root = tmp_path / "original"
    registration = root / "tapnext"
    registration.mkdir(parents=True)
    for name in ("python.exe", "worker.py", "checkpoint.pt"):
        (root / name).write_bytes(b"test fixture")
    (root / "repo").mkdir()
    payload = {
        "backend_id": "tapnext", "model_variant": "tapnextpp", "protocol_version": 1,
        "python_executable": "../python.exe", "worker_script": "../worker.py",
        "checkpoint_path": "../checkpoint.pt", "repository_root": "../repo",
        "repository_url": "https://github.com/google-deepmind/tapnet", "repository_commit": "a" * 40,
        "checkpoint_sha256": "b" * 64, "device": "cuda", "validated": True,
    }
    (registration / "manifest.json").write_text(json.dumps(payload))
    moved = tmp_path / "moved package"
    shutil.copytree(root, moved)
    monkeypatch.chdir(tmp_path)
    loaded = NeuralRuntimeManifest.from_path(moved / "tapnext/manifest.json")
    for path in (loaded.python_executable, loaded.worker_script,
                 loaded.checkpoint_path, loaded.repository_root):
        assert path.is_relative_to(moved)


@pytest.mark.parametrize("available", [False, True])
def test_restricted_selector_placeholders_preserve_local_installs(qtbot, tmp_path, monkeypatch, available):
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench
    from cervical_imu_lab.video.backends import registry

    monkeypatch.setattr(registry, "list_backends", lambda: tuple(
        SimpleNamespace(id=key, display_name=name, available=available, reason="local runtime required")
        for key, name in (("cotracker3", "CoTracker3"), ("spatialtrackerv2", "SpatialTrackerV2"))
    ))
    widget = VideoTrackingWorkbench(repo_root=tmp_path)
    qtbot.addWidget(widget)
    try:
        assert widget.backend_combo.count() == 2
        for i in range(2):
            assert ("Requires local installation" in widget.backend_combo.itemText(i)) is not available
            assert widget.backend_combo.itemData(i)["available"] is available
    finally:
        widget.shutdown()


def test_public_build_recipes_exclude_restricted_upstream_modules():
    root = Path(__file__).resolve().parents[1]
    for filename in ("build_windows.ps1", "build_windows_bundle.ps1"):
        text = (root / filename).read_text(encoding="utf-8")
        for module in ("cotracker", "spatracker", "spatracker_v2"):
            assert module in text


def test_staged_runtime_allowlists_exclude_restricted_and_installer_packages():
    path = Path(__file__).resolve().parents[1] / "scripts/stage_tap_runtime.py"
    spec = importlib.util.spec_from_file_location("stage_tap_runtime_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    forbidden = {"cotracker", "spatracker", "spatracker-v2", "spatialtrackerv2", "pip", "setuptools"}
    assert not forbidden.intersection(module.TORCH)
    assert not forbidden.intersection(module.JAX)
    assert {"torch", "torchvision"}.issubset(module.TORCH)
    assert {"jax", "jaxlib", "dm-haiku"}.issubset(module.JAX)
