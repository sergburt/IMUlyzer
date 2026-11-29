"""Release evidence tools must distinguish evidence from permission."""

import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_source_cache_rejects_bad_basename_and_changed_existing_archive(tmp_path):
    cache = load("release_source_cache")
    with pytest.raises(ValueError, match="basename"):
        cache.download(tmp_path, "../escape", "https://example.org/source")
    (tmp_path / "source.tar").write_bytes(b"old")
    with pytest.raises(ValueError, match="does not match"):
        cache.download(tmp_path, "source.tar", "https://example.org/source", "bad")
    assert (tmp_path / "source.tar").read_bytes() == b"old"


def test_source_cache_checks_download_hash_before_promoting(tmp_path, monkeypatch):
    cache = load("release_source_cache")
    monkeypatch.setattr(cache, "urlopen", lambda *a, **kw: io.BytesIO(b"downloaded"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        cache.download(tmp_path, "source.tar", "https://example.org/source", "bad")
    assert not (tmp_path / "source.tar").exists()
    assert (tmp_path / "source.tar.partial").is_file()


def test_archive_extraction_rejects_traversal(tmp_path):
    cache = load("release_source_cache")
    archive = tmp_path / "bad.tar"
    with tarfile.open(archive, "w") as tar:
        member = tarfile.TarInfo("../escape.txt")
        member.size = 4
        tar.addfile(member, io.BytesIO(b"evil"))
    with pytest.raises(tarfile.TarError):
        cache.extract(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_certifi_comparison_does_not_accept_a_changed_covered_file(tmp_path):
    review = load("inspect_source_packages")
    sources = tmp_path / "sources"
    sources.mkdir()
    archive = sources / "certifi-1.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("certifi-1/certifi/core.py")
        member.size = 8
        tar.addfile(member, io.BytesIO(b"original"))
    (sources / "source-manifest.json").write_text(
        json.dumps({archive.name: {"sha256": review.digest(archive)}})
    )
    installed = tmp_path / "installed"
    installed.mkdir()
    (installed / "core.py").write_bytes(b"changed")
    report = review.inspect(sources, tmp_path / "out", installed)
    assert report["certifi_files"][0]["identical"] is False


def test_native_scan_reports_invalid_pe_and_preserves_evidence(tmp_path):
    pytest.importorskip("pefile")
    scan = load("audit_release_payload")
    root = tmp_path / "payload"
    root.mkdir()
    (root / "unknown.dll").write_bytes(b"not a PE")
    output = tmp_path / "report"
    report = scan.inspect_payload(root, output, [])
    assert report["unmatched_native_files"] == ["unknown.dll"]
    assert report["native_files"][0]["error"] == "PEFormatError"
    assert report["release_status"].startswith("BLOCKED")
    assert str(tmp_path) not in json.dumps(report)
    with pytest.raises(ValueError, match="new/empty"):
        scan.inspect_payload(root, output, [])


def test_pyinstaller_entries_are_structural_not_code():
    scanner = load("audit_pyinstaller_modules")
    value = [[("module", "source.py", "PYMODULE")], ("bad", "ignored", "OTHER")]
    assert list(scanner.entries(value)) == [("module", "source.py", "PYMODULE")]


def test_evidence_assembly_checks_sources_and_does_not_copy_unlisted_files(tmp_path):
    builder = load("assemble_release_evidence")
    audit = tmp_path / "audit"
    source = audit / "sources"
    source.mkdir(parents=True)
    archive = source / "source.tar.gz"
    archive.write_bytes(b"source archive fixture")
    (source / "unlisted-secret.txt").write_text("do not copy")
    (source / "source-manifest.json").write_text(
        json.dumps({archive.name: {"sha256": builder.digest(archive)}})
    )
    modules = audit / "final-build-module-audit"
    modules.mkdir()
    (modules / "build-module-inventory.json").write_text('{"components": []}')
    review = audit / "final-source-review"
    review.mkdir()
    (review / "source-review.json").write_text(
        json.dumps({"archives": [{"archive": archive.name, "notices": []}]})
    )
    (audit / "legal-reference-cache").mkdir()
    bundle = tmp_path / "bundle"
    licensing = bundle / "licensing"
    licensing.mkdir(parents=True)
    (licensing / "dependency-inventory.json").write_text("{}")
    (licensing / "THIRD_PARTY_NOTICES.md").write_text("Original notices\n")
    target = builder.assemble(audit, bundle)
    assert (target / "sources" / archive.name).read_bytes() == archive.read_bytes()
    assert not (target / "sources/unlisted-secret.txt").exists()
    assert "BLOCKED" in (target / "ASSEMBLY.json").read_text()
    with pytest.raises(ValueError, match="must be new"):
        builder.assemble(audit, bundle)
