"""Fast load is byte-verified identity reuse, not deep scientific approval."""

import json
from dataclasses import replace

import pytest
from test_session_history import _graph, _save

from cervical_imu_lab.persistence import session_history as history
from cervical_imu_lab.persistence.session_store import SessionStore
from cervical_imu_lab.services.immutable_result import bind_saved_identities, seal_result, sealed_digest
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.services.scientific_identity import _result_sha256


def test_fast_load_reuses_both_saved_identities_without_content_passes(tmp_path, monkeypatch):
    path, _ = _save(tmp_path)

    def unexpected(*args):
        raise AssertionError("Fast load must not rebuild scientific content")

    monkeypatch.setattr(history, "_scientific_identities", unexpected)
    catalogue = history.load_session_history(path, verification="fast")["runs"]
    result = catalogue.resolve("RUN-0")
    descriptor = catalogue.descriptor("RUN-0")
    from cervical_imu_lab.services import run_result_bundle, scientific_identity

    monkeypatch.setattr(run_result_bundle, "_manifest_payload", unexpected)
    monkeypatch.setattr(scientific_identity, "_uncached_result_sha256", unexpected)
    assert run_result_semantic_sha256(result) == descriptor.bundle_sha256
    assert _result_sha256(result) == descriptor.publication_sha256
    from cervical_imu_lab.services.session_verification import session_verification_scope

    with session_verification_scope():
        assert run_result_semantic_sha256(result) == descriptor.bundle_sha256
        assert _result_sha256(result) == descriptor.publication_sha256
    changed = seal_result(replace(result, generation_id=999), trusted_source=result)
    assert sealed_digest("stage14.figure_result.v1", changed, lambda: "new identity") == (
        True, "new identity",
    )


def test_deep_audit_does_not_reuse_fast_receipts_and_preserves_files(tmp_path):
    path, _ = _save(tmp_path)
    payload = json.loads(path.read_text())
    payload["runs"][0]["identities"]["stage14.figure_result.v1"] = "0" * 64
    path.write_text(json.dumps(payload))
    before = {p: p.read_bytes() for p in path.parent.rglob("*") if p.is_file()}
    catalogue = history.load_session_history(path, verification="fast")["runs"]
    result = catalogue.resolve("RUN-0")
    assert _result_sha256(result) == "0" * 64  # Saved identity, explicitly NOT recomputed.
    with pytest.raises(history.HistoryIntegrityError, match="scientific identity mismatch"):
        history.deep_verify_saved_history(path)
    assert all(p.read_bytes() == content for p, content in before.items())


@pytest.mark.parametrize("damage", ["bytes", "metadata"])
def test_fast_still_rejects_byte_or_descriptor_corruption(tmp_path, damage):
    path, _ = _save(tmp_path)
    payload = json.loads(path.read_text())
    if damage == "metadata":
        payload["runs"][0]["frame"] = "wrong frame"
        path.write_text(json.dumps(payload))
    else:
        artifact = path.parent / payload["runs"][0]["receipt"]["artifact"]
        data = bytearray(artifact.read_bytes())
        data[-1] ^= 1
        artifact.write_bytes(data)
    with pytest.raises(history.HistoryIntegrityError):
        history.load_session_history(path, verification="fast")["runs"].resolve("RUN-0")


def test_deep_verification_and_cancel(tmp_path):
    path, _ = _save(tmp_path)
    assert history.deep_verify_saved_history(path) == 3
    from concurrent.futures import CancelledError

    def cancel():
        raise CancelledError()

    with pytest.raises(CancelledError):
        history.deep_verify_saved_history(path, checkpoint=cancel)


@pytest.mark.parametrize("tamper", [False, True])
def test_import_deep_checks_even_with_archive_claiming_verified(tmp_path, tamper):
    store = SessionStore(tmp_path / "source")
    record = store.create_session("test")

    def artifacts(root):
        path = root / "workspace" / "history.json"
        history.save_session_history(_graph(1), path)
        if tamper:
            payload = json.loads(path.read_text())
            payload["runs"][0]["identities"]["stage14.figure_result.v1"] = "0" * 64
            path.write_text(json.dumps(payload))

    store.save_snapshot(record["session_id"], {"result_graph": "workspace/history.json"}, artifacts, 0)
    session_json = store.root / "items" / record["session_id"] / "session.json"
    metadata = json.loads(session_json.read_text())
    metadata["imported_runs_deep_verified"] = True
    session_json.write_text(json.dumps(metadata))
    archive = store.export_session(record["session_id"], tmp_path / "export.zip")
    target = SessionStore(tmp_path / "target")
    if tamper:
        with pytest.raises(history.HistoryIntegrityError, match="scientific identity mismatch"):
            target.import_session(archive)
        assert not list((target.root / "items").iterdir())
    else:
        imported = target.import_session(archive)
        assert imported["imported_runs_deep_verified"] is True


def test_new_runs_still_calculate_both_scientific_identities(tmp_path, monkeypatch):
    calls = []
    original = history._scientific_identities

    def counted(result):
        calls.append(result.run_id)
        return original(result)

    monkeypatch.setattr(history, "_scientific_identities", counted)
    path, _ = _save(tmp_path, _graph(1))
    assert calls == ["RUN-0"]
    catalogue = history.load_session_history(path, verification="fast")["runs"]
    original_result = catalogue.resolve("RUN-0")
    replacement = replace(original_result, generation_id=900)
    with pytest.raises(history.HistoryIntegrityError, match="disagrees"):
        history.save_session_history({**_graph(1), "runs": {"RUN-0": replacement}},
                                     tmp_path / "changed" / "history.json", previous=catalogue)


def test_saved_identity_binding_rejects_mutable_and_rebinding():
    result = _graph(1)["runs"]["RUN-0"]
    identities = {contract: "a" * 64 for contract in history._CONTRACTS}
    with pytest.raises(ValueError, match="immutable RUN"):
        bind_saved_identities(result, artifact_sha256="b" * 64, identities=identities)
    owned = seal_result(result)
    bind_saved_identities(owned, artifact_sha256="b" * 64, identities=identities)
    with pytest.raises(ValueError, match="existing identity receipt"):
        bind_saved_identities(owned, artifact_sha256="c" * 64, identities=identities)
