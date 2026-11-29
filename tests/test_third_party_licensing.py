"""License evidence collection must not silently confer release clearance."""

import importlib.metadata as metadata
import importlib.util
import json
from email.message import Message
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_third_party.py"
spec = importlib.util.spec_from_file_location("third_party_collector", SCRIPT)
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


class Distribution:
    def __init__(self, root, name="demo", version="1.0", requires=None, files=None):
        self.root, self.version = root, version
        self.requires, self.files = requires or [], files or []
        self.metadata = Message()
        self.metadata["Name"] = name
        self.metadata["License-Expression"] = "MIT"
        self.metadata["Home-page"] = "https://example.org/project"

    def locate_file(self, path):
        return self.root / path


def test_closure_honors_markers_extras_and_versions(tmp_path):
    items = {
        "a": Distribution(tmp_path, requires=["b[render]", "skip; python_version < '2'"]),
        "b": Distribution(tmp_path, requires=["c>=2; extra == 'render'", "skip; extra == 'other'"]),
        "c": Distribution(tmp_path),
    }
    found, issues = collector.dependency_closure(["a"], items.__getitem__)
    assert set(found) == {"a", "b", "c"}
    assert issues == ["Version mismatch: c 1.0, needs >=2"]


def test_missing_distribution_is_reported():
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    found, issues = collector.dependency_closure(["missing"], missing)
    assert not found
    assert issues == ["Missing dependency: missing"]


@pytest.mark.parametrize(
    "name",
    [
        "LICENSE",
        "LICENSE.txt",
        "COPYING_QHULL.txt",
        "NOTICE.md",
        "LICENSE_DEJAVU",
        "FTL.TXT",
        "GPLv2.TXT",
        "README.ijg",
        "README.freetype",
    ],
)
def test_license_names(name):
    assert collector.license_file(Path(name))


@pytest.mark.parametrize(
    "name",
    [
        "AUTHORS.pyc",
        "AUTHORS.py",
        "haarcascade_license_plate.xml",
        "module.pyd",
        "authors.csv.sha512",
        "LICENSE.sha256",
    ],
)
def test_non_license_names(name):
    assert not collector.license_file(Path(name))


@pytest.mark.parametrize(
    "url", ["C:/Users/person/repo", "file:///private", "https://a:b@host/path", "https://host/?token=secret"]
)
def test_private_urls_rejected(url):
    assert collector.public_url(url) is None


def test_copies_exact_notices_and_hashes_native_files_without_traversal(tmp_path):
    base = tmp_path / "site"
    base.mkdir()
    (base / "LICENSE.txt").write_bytes(b"Copyright Example\r\nMIT license evidence\r\n")
    (base / "example.dll").write_bytes(b"native fixture")
    (tmp_path / "NOTICE.txt").write_text("must not leak")
    dist = Distribution(base, files=["LICENSE.txt", "example.dll", "../NOTICE.txt"])
    output = tmp_path / "output"
    value = collector.collect_distribution("demo", dist, output)
    assert len(value["license_files"]) == 1
    copied = output / value["license_files"][0]["path"]
    assert copied.read_bytes() == (base / "LICENSE.txt").read_bytes()
    assert value["native_files"][0]["sha256"] == collector.digest(base / "example.dll")
    assert str(tmp_path) not in json.dumps(value)


def test_existing_evidence_is_not_overwritten(tmp_path):
    file = tmp_path / "prior.json"
    file.write_text("preserve")
    with pytest.raises(ValueError, match="empty/new"):
        collector.collect(tmp_path)
    assert file.read_text() == "preserve"


def test_model_inventory_verifies_bytes_without_copying_weights(tmp_path):
    root = tmp_path / "runtimes"
    runtime = root / "tapnext"
    runtime.mkdir(parents=True)
    checkpoint = runtime / "weights.bin"
    checkpoint.write_bytes(b"checkpoint fixture")
    (runtime / "LICENSE").write_text("Apache license fixture")
    (runtime / "manifest.json").write_text(
        json.dumps(
            {
                "backend_id": "tapnext",
                "model_variant": "tapnextpp",
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": collector.digest(checkpoint),
                "repository_root": str(runtime),
                "repository_url": "https://example.org/model",
                "repository_commit": "commit",
            }
        )
    )
    output = tmp_path / "out"
    values = collector.collect_models(root, output)
    assert values[0]["checkpoint_matches"]
    assert "NOT included" in values[0]["scope"]
    assert str(tmp_path) not in json.dumps(values)
    assert not list(output.rglob("*.bin"))


def test_final_bundle_inventory_does_not_confuse_candidates_and_shipped_files(tmp_path, monkeypatch):
    monkeypatch.setattr(collector, "dependency_closure", lambda _: ({}, []))
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "app.exe").write_bytes(b"executable fixture")
    output = bundle / "licensing"
    result = collector.collect(output, bundle_root=bundle)
    assert result["bundle_scanned"]
    assert result["components"] == []
    assert result["bundle_native_files"][0]["path"] == "app.exe"
    assert result["bundle_native_files"][0]["exact_installed_hash_matches"] == []
    assert result["release_status"].startswith("BLOCKED")
    assert "NOT CLEARED" in (output / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")


def test_licenseref_is_preserved_as_evidence():
    assert collector.license_file(Path("LicenseRef-Qt-Commercial.txt"))


@pytest.mark.parametrize(
    "configuration,license_text",
    [
        ("--enable-libx264 --enable-libx265", "LGPL version 3 or later"),
        ("--enable-nonfree", "nonfree and unredistributable"),
        ("--enable-gpl", "LGPL version 2.1 or later"),
        ("", ""),
    ],
)
def test_known_video_license_conflicts_are_blocked(configuration, license_text):
    with pytest.raises(ValueError):
        collector.check_video_configuration({"configuration": configuration, "license": license_text})


def test_audited_decoder_configuration_passes_conflict_check():
    collector.check_video_configuration(
        {
            "configuration": "--enable-shared --disable-gpl --disable-nonfree --disable-version3",
            "license": "LGPL version 2.1 or later",
        }
    )


def test_upstream_evidence_requires_exact_version_and_hash(tmp_path):
    source = tmp_path / "evidence"
    source.mkdir()
    text = source / "LICENSE"
    text.write_bytes(b"license fixture")
    (source / "manifest.json").write_text(
        json.dumps(
            [
                {
                    "component": "demo",
                    "version": "1.0",
                    "path": "LICENSE",
                    "sha256": collector.digest(text),
                    "source_url": "https://example.org/version/LICENSE",
                    "role": "license text",
                }
            ]
        )
    )
    assert collector.upstream_evidence(source, tmp_path / "out", [{"name": "demo", "version": "2.0"}]) == []
    result = collector.upstream_evidence(source, tmp_path / "out", [{"name": "demo", "version": "1.0"}])
    assert result[0]["scope"].endswith("NOT complete corresponding source")
    text.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash validation"):
        collector.upstream_evidence(source, tmp_path / "out", [{"name": "demo", "version": "1.0"}])
