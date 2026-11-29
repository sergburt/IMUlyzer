"""Regression checks for the selected application licence and Qt exclusions."""

import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location(
    "check_apache_payload", ROOT / "scripts/check_apache_payload.py"
)
POLICY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(POLICY)


def test_application_license_and_owner():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == {"text": "Apache-2.0"}
    assert project["authors"] == [{"name": "Sergejs Burtovojs"}]
    assert "END OF TERMS AND CONDITIONS" in (ROOT / "LICENSE").read_text()
    assert "Sergejs Burtovojs" in (ROOT / "NOTICE").read_text()


@pytest.mark.parametrize(
    "name",
    [
        "PySide6/Qt6DataVisualization.dll",
        "PySide6/QtDataVisualization.pyd",
        "PySide6/Qt6VirtualKeyboard.dll",
        "PySide6/plugins/qtvirtualkeyboardplugin.dll",
    ],
)
def test_forbidden_native_payload_rejected(tmp_path, name):
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="GPL-only"):
        POLICY.check(tmp_path)


def test_frozen_python_wrapper_rejected(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    analysis = tmp_path / "Analysis-00.toc"
    analysis.write_text(repr([("qtpy.QtDataVisualization", "unused.py", "PYMODULE")]))
    with pytest.raises(ValueError, match="frozen"):
        POLICY.check(bundle, analysis)


def test_retained_source_notices_are_not_binary_inclusion(tmp_path):
    license_dir = tmp_path / "licensing"
    license_dir.mkdir()
    (license_dir / "Qt6DataVisualization-LICENSE.txt").write_text("retained source notice")
    assert POLICY.check(tmp_path)["known_gpl_qt_exclusions"] == "PASS"
    assert POLICY.check(tmp_path)["release_cleared"] is False


def test_both_build_recipes_enforce_qt_policy():
    for name in ("build_windows.ps1", "build_windows_bundle.ps1"):
        text = (ROOT / name).read_text()
        assert "qtpy.QtDataVisualization" in text
        assert "PySide6.QtDataVisualization" in text
        assert "check_apache_payload.py" in text
        assert "LICENSE_SCOPE.md" in text


def test_qtgui_hook_preserves_other_plugins(monkeypatch):
    import types

    qt = types.ModuleType("PyInstaller.utils.hooks.qt")
    qt.add_qt6_dependencies = lambda _: (
        [],
        [
            ("C:/Qt/qtvirtualkeyboardplugin.dll", "plugins"),
            ("C:/Qt/qwindows.dll", "platforms"),
        ],
        [],
    )
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks.qt", qt)
    spec = importlib.util.spec_from_file_location(
        "hook_qtgui", ROOT / "scripts/pyinstaller_hooks/hook-PySide6.QtGui.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.binaries == [("C:/Qt/qwindows.dll", "platforms")]
