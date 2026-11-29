"""Fail-closed source collection and inference-only packaging boundaries."""
import importlib
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def source_tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("collect_neural_source_evidence")


@pytest.mark.parametrize("name", ["LICENSE", "COPYING.MPL2", "third-party-programs.txt", "THIRD_PARTY.txt"])
def test_nested_notice_names_are_collected(source_tools, name):
    assert source_tools.is_notice(name)


def test_source_download_failure_is_not_success(source_tools, tmp_path, monkeypatch):
    def failed(*args, **kwargs):
        raise OSError("offline fixture")
    monkeypatch.setattr(source_tools, "urlopen", failed)
    record = source_tools.acquire("tqdm", "4.70.0", tmp_path)
    assert record["status"] == "incomplete"
    assert "offline fixture" in record["error"]


def test_collection_fails_closed_and_retains_report(source_tools, tmp_path, monkeypatch):
    candidate = tmp_path / "candidate"
    (candidate / "licensing").mkdir(parents=True)
    (candidate / "licensing/dependency-inventory.json").write_text(json.dumps([
        {"components": [{"name": "tqdm", "version": "4.70.0"}]}]), encoding="utf-8")
    monkeypatch.setattr(source_tools, "acquire", lambda *a: {
        "name": "tqdm", "status": "incomplete", "error": "fixture failure"})
    output = tmp_path / "evidence"
    with pytest.raises(RuntimeError, match="incomplete"):
        source_tools.collect(candidate, output)
    assert json.loads((output / "source-manifest.json").read_text())["release_cleared"] is False


def test_source_delivery_does_not_copy_proprietary_binary_archives(source_tools, tmp_path):
    module = importlib.import_module("attach_neural_source_supplement")
    (tmp_path / "source-manifest.json").write_text(json.dumps({"components": []}))
    (tmp_path / "embedded-manifest.json").write_text(json.dumps({"archives": [
        {"component": "mkl-static", "filename": "mkl.whl", "sha256": "a" * 64},
        {"component": "legacy-nvtx", "filename": "NvToolsExt.7z", "sha256": "b" * 64},
        {"component": "intel-openmp-redist", "filename": "openmp.nupkg", "sha256": "c" * 64},
    ]}))
    _, _, files = module.check_sources(tmp_path)
    assert files == {}


def test_source_delivery_rejects_hash_mismatch(source_tools, tmp_path):
    module = importlib.import_module("attach_neural_source_supplement")
    (tmp_path / "sources").mkdir()
    (tmp_path / "sources/eigen.tar.gz").write_bytes(b"changed fixture")
    (tmp_path / "source-manifest.json").write_text(json.dumps({"components": []}))
    (tmp_path / "embedded-manifest.json").write_text(json.dumps({"archives": [
        {"component": "eigen", "filename": "eigen.tar.gz", "sha256": "a" * 64},
    ]}))
    with pytest.raises(ValueError, match="hash mismatch"):
        module.check_sources(tmp_path)


def test_optional_cuda_omissions_are_exact_hash_pinned(source_tools):
    module = importlib.import_module("stage_tap_runtime")
    assert set(module.OPTIONAL_CUDA_EXCLUSIONS) == {
        "torch/lib/nvperf_host.dll", "torch/lib/cusolverMg64_11.dll", "torch/lib/nvToolsExt64_1.dll"}
    assert all(len(digest) == 64 for digest in module.OPTIONAL_CUDA_EXCLUSIONS.values())


def test_loaded_native_modules_snapshot_contains_python_runtime(monkeypatch):
    if sys.platform != "win32":
        pytest.skip("Windows DLL snapshot")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    module = importlib.import_module("validate_tracker_variant_runtime")
    paths = module.loaded_native_modules()
    # A Windows Store venv launcher need not equal the actual process image.
    expected = f"python{sys.version_info.major}{sys.version_info.minor}.dll"
    assert any(Path(p).name.casefold() == expected for p in paths)
