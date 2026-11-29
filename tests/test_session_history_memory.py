"""Session commits must not expand repeated frozen video evidence per trial."""

import json
import zipfile
from dataclasses import replace

import pytest
from test_run_result_bundle import _result

from cervical_imu_lab.persistence import session_history as history
from cervical_imu_lab.persistence import tracking_bundle as bundle
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.services.scientific_identity import _result_sha256


def repeated_video_run():
    # The RUN input uses mutable JSON lists, including repeated references to
    # identical full-video evidence in multiple trial/estimator contexts.
    points = [[float(i), i + .125, None, True] for i in range(1000)]
    result = _result()
    return replace(result, diagnostics={
        **result.diagnostics,
        "video_contexts": {f"trial-{i}": {"points": points} for i in range(80)},
    })


def test_save_and_cold_reopen_repeated_run_under_same_memory_limit(tmp_path, monkeypatch):
    result = repeated_video_run()
    identities = run_result_semantic_sha256(result), _result_sha256(result)
    # Small bounded reproduction of the 8 GiB production failure. Keep the
    # safety limit, and prove ordinary mutable bundle cloning still enforces it.
    monkeypatch.setattr(bundle, "_MAX_EXPANDED_BYTES", 2 * 1024**2)
    with pytest.raises(ValueError, match="expanded.*memory budget"):
        bundle.save_tracking_bundle(result, tmp_path / "unsealed.zip")

    index = tmp_path / "snapshot" / "history.json"
    history.save_session_history({"runs": {result.run_id: result},
                                  "current_id": result.run_id}, index)
    restored = history.load_session_history(index)["runs"].resolve(result.run_id)
    assert (run_result_semantic_sha256(restored), _result_sha256(restored)) == identities
    points = restored.diagnostics["video_contexts"]["trial-0"]["points"]
    assert points[7] == (7., 7.125, None, True)
    with pytest.raises(TypeError):
        points[7][0] = 999
    # The application-owned input was not frozen/mutated in place by saving.
    original = result.diagnostics["video_contexts"]["trial-0"]["points"]
    assert isinstance(original, list) and isinstance(original[0], list)
    original[7][0] = 999
    assert points[7][0] == 7.
    payload = json.loads(index.read_bytes())
    with zipfile.ZipFile(index.parent / payload["runs"][0]["receipt"]["artifact"]) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    packed = [v for node in manifest["objects"].values()
              for pair in node.get("items", []) if isinstance(pair, list)
              for v in pair if isinstance(v, dict) and v.get("kind") == "packed_sequence"]
    assert packed and all(v["container"] == "tuple" for v in packed)


def test_sealed_runs_are_reused_without_another_freeze(tmp_path, monkeypatch):
    from cervical_imu_lab.services.immutable_result import seal_result

    result = seal_result(_result())
    original_write = history._write_artifact
    seen = []

    def write(value, *args):
        if type(value) is type(result):
            seen.append(value)
        return original_write(value, *args)

    monkeypatch.setattr(history, "_write_artifact", write)
    history.save_session_history({"runs": {result.run_id: result}}, tmp_path / "history.json")
    assert seen == [result]


def test_session_transaction_commits_compact_run_and_retains_prior_revision(tmp_path, monkeypatch):
    from cervical_imu_lab.persistence.session_store import SessionStore

    store = SessionStore(tmp_path / "library")
    record = store.create_session("Memory regression", "imu")
    identity = record["session_id"]
    store.save_snapshot(identity, {"schema_version": 1}, expected_revision=0)
    original = store.load_snapshot(identity)[1]
    original_manifest = (original / "manifest.json").read_bytes()
    result = repeated_video_run()
    monkeypatch.setattr(bundle, "_MAX_EXPANDED_BYTES", 2 * 1024**2)

    def capture(folder):
        history.save_session_history({"runs": {result.run_id: result},
                                      "current_id": result.run_id}, folder / "history.json")

    saved = store.save_snapshot(identity, {"schema_version": 1}, capture, expected_revision=1)
    assert saved["revision"] == 2
    assert (original / "manifest.json").read_bytes() == original_manifest
    _, reopened, _ = store.load_snapshot(identity)
    catalogue = history.load_session_history(reopened / "history.json")["runs"]
    assert catalogue.resolve(result.run_id).run_id == result.run_id

    # A genuinely over-budget result must still abort without advancing CURRENT.
    monkeypatch.setattr(bundle, "_MAX_EXPANDED_BYTES", 1000)
    with pytest.raises(ValueError, match="memory budget"):
        store.save_snapshot(identity, {"schema_version": 1}, capture, expected_revision=2)
    assert store.load_snapshot(identity)[2]["revision"] == 2
