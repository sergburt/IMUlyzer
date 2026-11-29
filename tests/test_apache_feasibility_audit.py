"""Test evidence bookkeeping, not legal clearance or a requalified GUI."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


AUDIT = load_script("audit_apache_feasibility")
PROBE = load_script("probe_apache_qt_boundary")


def test_review_map_has_no_duplicate_components():
    names = [name for names in AUDIT.ROUTES.values() for name in names.split()]
    assert len(names) == len(set(names))


def test_unreviewed_is_not_inferred_compatible():
    assert AUDIT.route("unknown-package").startswith("UNREVIEWED")
    assert "LGPL" in AUDIT.route("PySide6_Addons")
    assert "exception" in AUDIT.route("PyInstaller")
    assert "GPL Qt import" in AUDIT.route("QtPy")


def test_native_check_distinguishes_changed_missing_and_matching(tmp_path):
    matching = tmp_path / "matching.dll"
    matching.write_bytes(b"fixture")
    changed = tmp_path / "changed.dll"
    changed.write_bytes(b"different")
    expected = AUDIT.sha(matching)
    result = AUDIT.native_check(tmp_path, [
        {"path": name, "sha256": expected}
        for name in ("matching.dll", "changed.dll", "missing.dll")
    ])
    assert result == {"checked": 3, "missing": ["missing.dll"], "changed": ["changed.dll"]}


def test_import_scan_reads_nested_imports_without_executing(tmp_path):
    (tmp_path / "sample.py").write_text(
        "raise RuntimeError('must not execute')\n"
        "from PySide6 import QtWidgets\n"
        "def f():\n    import qtpy.QtDataVisualization\n",
        encoding="utf-8",
    )
    assert AUDIT.qt_imports(tmp_path) == [
        {"path": "sample.py", "line": 2, "module": "PySide6.QtWidgets"},
        {"path": "sample.py", "line": 4, "module": "qtpy.QtDataVisualization"},
    ]


@pytest.mark.parametrize("name", ["qtpy.QtDataVisualization", "PySide6.QtDataVisualization"])
def test_probe_blocks_only_targeted_optional_modules(name):
    finder = PROBE.BlockDataVisualization()
    with pytest.raises(ModuleNotFoundError):
        finder.find_spec(name)
    assert finder.find_spec("PySide6.QtWidgets") is None

