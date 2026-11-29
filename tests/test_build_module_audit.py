import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("build_module_audit", SCRIPTS / "audit_pyinstaller_modules.py")
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)


def installation(root, name, version):
    root.mkdir()
    (root / "module.py").write_text("# test fixture\n")
    return SimpleNamespace(
        metadata={"Name": name}, version=version, files=[Path("module.py")],
        locate_file=lambda item: root / item,
    )


def setup_metadata(monkeypatch, items):
    monkeypatch.setattr(audit_module.metadata, "distributions", lambda: items)
    monkeypatch.setattr(audit_module.metadata, "packages_distributions", lambda: {})
    monkeypatch.setattr(audit_module, "collect_distribution", lambda name, dist, out: {
        "name": name, "version": dist.version, "root": str(dist.locate_file("")),
    })


def test_duplicate_metadata_does_not_hide_actual_source_owner(tmp_path, monkeypatch):
    actual = installation(tmp_path / "tools", "packaging", "26.0")
    shadow = installation(tmp_path / "venv", "packaging", "26.0")
    boot = installation(tmp_path / "boot", "pyinstaller", "6.22.2")
    setup_metadata(monkeypatch, [actual, shadow, boot])
    analysis = tmp_path / "Analysis.toc"
    analysis.write_text(repr([("packaging", str(actual.locate_file("module.py")), "PYMODULE")]))
    result = audit_module.audit(analysis, tmp_path / "result")
    assert result["unresolved_entries"] == []
    assert result["entries"][0]["owners"] == ["packaging"]
    assert result["components"][0]["root"] == str(tmp_path / "tools")


def test_build_mixing_installations_requires_explicit_review(tmp_path, monkeypatch):
    first = installation(tmp_path / "first", "example", "1")
    second = installation(tmp_path / "second", "example", "2")
    setup_metadata(monkeypatch, [first, second])
    analysis = tmp_path / "Analysis.toc"
    analysis.write_text(repr([
        ("example.a", str(first.locate_file("module.py")), "PYMODULE"),
        ("example.b", str(second.locate_file("module.py")), "PYMODULE"),
    ]))
    with pytest.raises(ValueError, match="mixes installations"):
        audit_module.audit(analysis, tmp_path / "result")


@pytest.mark.parametrize("name", ["cotracker", "spatracker_v2", "spatialtrackerv2"])
def test_public_build_rejects_restricted_tracker(tmp_path, monkeypatch, name):
    tracker = installation(tmp_path / "tracker", name, "3.0")
    setup_metadata(monkeypatch, [tracker])
    analysis = tmp_path / "Analysis.toc"
    analysis.write_text(repr([(f"{name}.predictor", str(tracker.locate_file("module.py")), "PYMODULE")]))
    with pytest.raises(ValueError, match="Restricted tracker"):
        audit_module.audit(analysis, tmp_path / "result")


def test_light_runtime_hook_has_explicit_application_ownership(tmp_path, monkeypatch):
    boot = installation(tmp_path / "boot", "pyinstaller", "6.22.2")
    setup_metadata(monkeypatch, [boot])
    hook = audit_module.APP_ROOT / "scripts/pyinstaller_hooks/runtime_light_portable.py"
    analysis = tmp_path / "Analysis.toc"
    analysis.write_text(repr([("runtime_light_portable", str(hook), "PYSOURCE")]))
    result = audit_module.audit(analysis, tmp_path / "result")
    assert not result["unresolved_entries"]
    assert result["entries"][0]["owners"] == ["imulyzer"]
