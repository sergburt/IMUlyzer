import importlib.util
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("source_inspector", SCRIPTS / "inspect_source_packages.py")
inspector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inspector)
verify_spec = importlib.util.spec_from_file_location(
    "delivery_verifier", SCRIPTS / "verify_assembled_release.py"
)
verifier = importlib.util.module_from_spec(verify_spec)
verify_spec.loader.exec_module(verifier)


@pytest.mark.parametrize("kind", ["tar", "zip"])
def test_notices_from_both_archive_types_stay_inside_output(tmp_path, kind):
    sources = tmp_path / "sources"
    sources.mkdir()
    archive = sources / ("example." + kind)
    payload = b"Full license fixture"
    if kind == "tar":
        with tarfile.open(archive, "w") as stream:
            member = tarfile.TarInfo("../../LICENSE.txt")
            member.size = len(payload)
            stream.addfile(member, io.BytesIO(payload))
    else:
        with zipfile.ZipFile(archive, "w") as stream:
            stream.writestr("../../LICENSE.txt", payload)
    (sources / "source-manifest.json").write_text(
        json.dumps(
            {
                archive.name: {"sha256": inspector.digest(archive)},
            }
        )
    )
    output = tmp_path / "review"
    report = inspector.inspect(sources, output, tmp_path / "certifi")
    notice = report["archives"][0]["notices"][0]
    retained = (output / notice["path"]).resolve()
    assert retained.is_relative_to(output.resolve())
    assert retained.read_bytes() == payload
    assert not (tmp_path / "LICENSE.txt").exists()


def test_changed_source_is_not_accepted(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    (sources / "example.tar").write_bytes(b"changed")
    (sources / "source-manifest.json").write_text(
        json.dumps(
            {
                "example.tar": {"sha256": "0" * 64},
            }
        )
    )
    with pytest.raises(ValueError, match="missing or altered"):
        inspector.inspect(sources, tmp_path / "review", tmp_path / "certifi")


def test_delivery_verification_rejects_changed_and_escaped_files(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    artifact = root / "LICENSE"
    artifact.write_bytes(b"original notice")
    row = {"path": "LICENSE", "sha256": verifier.digest(artifact)}
    assert verifier.checked(root, row) == artifact
    artifact.write_bytes(b"modified notice")
    with pytest.raises(ValueError, match="hash changed"):
        verifier.checked(root, row)
    outside = tmp_path / "outside"
    outside.write_bytes(b"outside")
    with pytest.raises(ValueError, match="escaped"):
        verifier.checked(root, {"path": "../outside", "sha256": verifier.digest(outside)})


def test_reused_notices_must_match_original_hashes(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    archive = sources / "example.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("example/LICENSE", b"Exact notice")
    (sources / "source-manifest.json").write_text(
        json.dumps({archive.name: {"sha256": inspector.digest(archive)}})
    )
    initial = tmp_path / "initial"
    report = inspector.inspect(sources, initial, tmp_path / "certifi")
    repeated = inspector.inspect(sources, tmp_path / "reused", tmp_path / "certifi", initial)
    assert repeated == report
    notice = report["archives"][0]["notices"][0]
    (initial / notice["path"]).write_bytes(b"Changed notice")
    with pytest.raises(ValueError, match="Reused notice"):
        inspector.inspect(sources, tmp_path / "tampered", tmp_path / "certifi", initial)
