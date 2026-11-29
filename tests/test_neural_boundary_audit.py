"""Evidence recorder tests; these are not legal-compatibility tests."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "audit_neural_boundary", ROOT / "scripts/audit_neural_boundary.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def test_source_evidence_never_grants_clearance():
    report = AUDIT.audit(ROOT)
    assert report["release_cleared"] is False
    assert report["candidate_worker_copies_match"] is None
    assert report["candidate_comparison_performed"] is False
    assert report["worker_source_count"] == len(report["worker_sources"])
    assert "cervical_imu_lab/video/models.py" in report["worker_sources"]
    assert report["explicit_qt_imports_in_worker_sources"] == []


def test_missing_candidate_is_not_a_passing_comparison(tmp_path):
    report = AUDIT.audit(ROOT, tmp_path)
    assert report["candidate_worker_copies_match"] is False
    assert all(row["sha256"] is None for row in report["candidate_worker_comparisons"])


@pytest.mark.parametrize("value", ["('../outside.py',)", "()", "('a.py', 'a.py')"])
def test_invalid_worker_list_is_rejected(tmp_path, value):
    path = tmp_path / "protocol.py"
    path.write_text(f"WORKER_SOURCE_FILES = {value}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        AUDIT.worker_files(path)


def test_imports_are_static_and_nested_imports_are_included(tmp_path):
    path = tmp_path / "sample.py"
    path.write_text("raise RuntimeError('must not execute')\ndef f():\n    import torch\n", encoding="utf-8")
    record = AUDIT.inspect_python(path)
    assert record["explicit_imports"] == [{"module": "torch", "line": 3}]
    assert record["symbols"] == [{"name": "f", "line": 2, "end_line": 3}]
