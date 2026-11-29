"""Diagnostic CLI dispatch and durable evidence without touching a model runtime."""

from __future__ import annotations

import builtins
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from cervical_imu_lab import __main__ as entrypoint
from cervical_imu_lab.video import tapnext_diagnostic as diagnostic
from cervical_imu_lab.video.backends import neural_protocol


def test_parser_accepts_diagnostic_output_path(tmp_path):
    output = tmp_path / "compiled smoke"
    parsed = entrypoint._parser().parse_args(["--validate-tapnext-corrections", str(output)])
    assert parsed.validate_tapnext_corrections == output
    assert not parsed.demo


def test_diagnostic_dispatch_precedes_adapter_and_qt_imports(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "cervical_imu_lab.video.tapnext_diagnostic",
        SimpleNamespace(run=lambda output: calls.append(output) or 19),
    )
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith(
            ("cervical_imu_lab.core_adapter", "cervical_imu_lab.services", "cervical_imu_lab.ui", "PySide6")
        ):
            raise AssertionError("diagnostic must dispatch without adapter or Qt imports")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    output = tmp_path / "smoke"
    assert entrypoint.main(["--validate-tapnext-corrections", str(output)]) == 19
    assert calls == [output]
    assert not output.exists()


@pytest.mark.parametrize("fails", [False, True])
def test_diagnostic_records_frozen_dispatch_and_failure_without_environment_mutation(
    tmp_path, monkeypatch, fails
):
    source_root = tmp_path / "bundle" / "cervical_worker_source"
    monkeypatch.setattr(neural_protocol, "isolated_worker_source_root", lambda: source_root)
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    def exercise(output):
        assert output.is_dir()
        if fails:
            raise RuntimeError("simulated external runtime failure")
        return {"status": "PASS", "runtime": {"backend_id": "tapnext", "device": "cuda"}}

    monkeypatch.setattr(diagnostic, "_exercise", exercise)
    environment = dict(os.environ)
    output = tmp_path / "new-report"
    assert diagnostic.run(output) == (1 if fails else 0)
    report = json.loads((output / "report.json").read_text())
    assert report["frozen"] is True
    assert report["worker_source_root"] == str(source_root)
    assert Path(report["executable"]) == Path(sys.executable).resolve()
    assert report["status"] == ("FAIL" if fails else "PASS")
    if fails:
        assert "simulated external runtime failure" in report["error"]
        assert "RuntimeError" in report["traceback"]
    assert dict(os.environ) == environment


def test_diagnostic_never_overwrites_existing_evidence(tmp_path, monkeypatch):
    output = tmp_path / "accepted"
    output.mkdir()
    report = output / "report.json"
    report.write_text("accepted original evidence")

    def forbidden(output):
        raise AssertionError("existing output must be rejected before any model operation")

    monkeypatch.setattr(diagnostic, "_exercise", forbidden)
    assert diagnostic.run(output) == 2
    assert report.read_text() == "accepted original evidence"
