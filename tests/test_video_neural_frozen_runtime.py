"""Frozen GUI -> external isolated Python, without importing a PyInstaller archive."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.video.backends import neural_protocol as protocol


def stage_worker_sources(tmp_path):
    source = Path(protocol.__file__).resolve().parents[3]
    root = tmp_path / "bundle" / "cervical_worker_source"
    for name in protocol.WORKER_SOURCE_FILES:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)
    return root


def frozen(monkeypatch, source_root):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(source_root.parent), raising=False)


def test_source_current_worker_is_launched_as_module_and_custom_is_preserved(tmp_path, monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    request = tmp_path / "request.json"
    manifest = SimpleNamespace(
        worker_script=protocol.current_worker_script(), python_executable=sys.executable
    )
    command = protocol.isolated_worker_command(manifest, request)
    assert command[1:3] == ["-m", "cervical_imu_lab.video.backends.neural_worker"]
    custom = tmp_path / "neural_worker.py"
    custom.write_text("# intentionally custom worker\n")
    manifest.worker_script = custom
    assert protocol.isolated_worker_command(manifest, request)[1] == str(custom)


def test_frozen_source_and_standard_manifest_are_matched_by_bytes_not_basename(tmp_path, monkeypatch):
    source_worker = protocol.current_worker_script()
    staged = stage_worker_sources(tmp_path)
    frozen(monkeypatch, staged)
    assert protocol.isolated_worker_source_root() == staged
    assert protocol.current_worker_script() == staged / "cervical_imu_lab/video/backends/neural_worker.py"
    manifest = SimpleNamespace(worker_script=source_worker, python_executable=sys.executable)
    assert protocol.isolated_worker_command(manifest, tmp_path / "request.json")[1] == "-m"
    manifest.worker_script = protocol.current_worker_script()
    assert protocol.isolated_worker_command(manifest, tmp_path / "request.json")[1] == "-m"
    # Even a custom script at an identical package suffix must not be overridden.
    custom = tmp_path / "custom" / "cervical_imu_lab/video/backends/neural_worker.py"
    custom.parent.mkdir(parents=True)
    custom.write_bytes(source_worker.read_bytes() + b"\n# custom runtime extension\n")
    manifest.worker_script = custom
    assert protocol.isolated_worker_command(manifest, tmp_path / "request.json")[1] == str(custom)


def test_frozen_missing_source_tree_fails_explicitly(tmp_path, monkeypatch):
    frozen(monkeypatch, tmp_path / "missing")
    with pytest.raises(RuntimeError, match="missing importable isolated-worker sources"):
        protocol.isolated_worker_source_root()


def test_external_python_imports_exact_bundled_worker_without_workspace_or_gui(tmp_path, monkeypatch):
    staged = stage_worker_sources(tmp_path)
    frozen(monkeypatch, staged)
    repository = tmp_path / "external_model_repository"
    repository.mkdir()
    monkeypatch.delenv("PYTHONPATH", raising=False)
    environment = protocol.isolated_python_environment(repository)
    assert environment["PYTHONPATH"].split(os.pathsep) == [str(staged), str(repository)]
    # Test Python may obtain numpy from user site; the real registered neural
    # runtime owns numpy. Add only that dependency location, not application src.
    environment["PYTHONPATH"] += os.pathsep + str(Path(np.__file__).resolve().parent.parent)
    program = (
        "import json, sys; "
        "import cervical_imu_lab.video.backends.neural_worker as w; "
        "from cervical_imu_lab.video.backends.tapnext_corrections import CORRECTION_VERSION; "
        "print(json.dumps({'worker': w.__file__, 'corrections': CORRECTION_VERSION, "
        "'loaded_heavy': [m for m in ('torch','PySide6','scipy','cv2') if m in sys.modules]}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        env=environment,
        cwd=repository,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    payload = json.loads(result.stdout)
    assert Path(payload["worker"]).resolve() == protocol.current_worker_script()
    assert payload["corrections"] == "tapnext_reviewed_bidirectional_v1"
    assert payload["loaded_heavy"] == []


def test_windows_bundle_declares_every_minimal_source_file():
    source = Path(protocol.__file__).resolve().parents[3]
    script = (source.parent / "build_windows_bundle.ps1").read_text(encoding="utf-8")
    for name in protocol.WORKER_SOURCE_FILES:
        windows_name = name.replace("/", "\\")
        destination = "cervical_worker_source/" + str(Path(name).parent).replace("\\", "/")
        assert f'--add-data "$PSScriptRoot\\src\\{windows_name}:{destination}"' in script
