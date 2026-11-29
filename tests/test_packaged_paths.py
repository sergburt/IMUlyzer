"""Configuration roots for source and portable Windows layouts."""

import sys
from types import SimpleNamespace
from pathlib import Path

from cervical_imu_lab import __main__ as entrypoint


def test_frozen_app_root_is_executable_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "CervicalIMULab.exe"))
    assert entrypoint._app_root() == tmp_path.resolve()


def test_source_app_root_is_unchanged(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert entrypoint._app_root() == Path(entrypoint.__file__).resolve().parents[2]


def test_packaged_diagnostics_dispatch(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    received = []
    monkeypatch.setitem(sys.modules, "cervical_imu_lab.release_diagnostics",
                        SimpleNamespace(run=lambda output: received.append(output) or 7))
    assert entrypoint.main(["--validate-release", str(tmp_path)]) == 7
    assert received == [tmp_path]
