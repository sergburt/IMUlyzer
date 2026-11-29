import json
import zipfile

import pytest

from cervical_imu_lab.persistence.session_store import (
    SessionConflictError,
    SessionCorruptError,
    SessionStore,
    SessionStoreError,
)


@pytest.fixture
def store(tmp_path):
    return SessionStore(tmp_path / "library")


def saved(store):
    record = store.create_session("Experiment")

    def artifacts(path):
        (path / "results").mkdir()
        (path / "results" / "run.bin").write_bytes(b"scientific result\0\xff")

    return store.save_snapshot(
        record["session_id"], {"settings": {"window": 512}, "workflow": {"done": True}}, artifacts, 0
    )


def test_roundtrip_revision_and_last_saved(store):
    record = saved(store)
    session_id = record["session_id"]
    payload, path, loaded = store.load_snapshot(session_id)
    assert payload["settings"]["window"] == 512
    assert (path / "results" / "run.bin").read_bytes() == b"scientific result\0\xff"
    assert loaded["revision"] == 1
    assert store.last_saved_session_id() == session_id
    store.save_snapshot(session_id, {"settings": {"window": 256}}, expected_revision=1)
    assert store.load_snapshot(session_id)[0]["settings"]["window"] == 256
    assert store.load_snapshot(session_id, 1)[0] == payload
    assert [r["revision"] for r in store.history(session_id)] == [2, 1]


def test_creation_does_not_replace_last_saved(store):
    first = saved(store)
    second = store.create_session("New")
    assert second["revision"] == 0
    assert store.last_saved_session_id() == first["session_id"]


def test_writer_failure_preserves_current_and_cleans_staging(store):
    record = saved(store)

    def failure(path):
        (path / "partial.bin").write_bytes(b"partial")
        raise RuntimeError("Interrupted serializer")

    with pytest.raises(RuntimeError, match="Interrupted"):
        store.save_snapshot(record["session_id"], {"x": 2}, failure)
    assert store.get_record(record["session_id"])["revision"] == 1
    assert store.load_snapshot(record["session_id"])[0]["settings"]["window"] == 512
    assert not list(store.root.rglob(".staging-*"))
    assert not (store.root / ".writer.lock").exists()


def test_failed_commit_keeps_old_pointer_and_orphan_is_not_history(store, monkeypatch):
    import cervical_imu_lab.persistence.session_store as module

    record = saved(store)
    real_atomic = module._atomic_json

    def failure(path, value):
        if path.name == "CURRENT.json":
            raise OSError("disk failure")
        return real_atomic(path, value)

    monkeypatch.setattr(module, "_atomic_json", failure)
    with pytest.raises(OSError):
        store.save_snapshot(record["session_id"], {"x": 2})
    assert store.get_record(record["session_id"])["revision"] == 1
    with pytest.raises(SessionStoreError, match="committed"):
        store.load_snapshot(record["session_id"], 2)
    monkeypatch.setattr(module, "_atomic_json", real_atomic)
    updated = store.save_snapshot(record["session_id"], {"x": 3})
    assert updated["revision"] == 3
    assert [row["revision"] for row in store.history(record["session_id"])] == [3, 1]


def test_conflict_and_lock_do_not_mutate(store):
    record = saved(store)
    with pytest.raises(SessionConflictError, match="newer"):
        store.save_snapshot(record["session_id"], {}, expected_revision=0)
    (store.root / ".writer.lock").write_text("existing lock")
    with pytest.raises(SessionConflictError, match="locked"):
        store.save_snapshot(record["session_id"], {})
    assert (store.root / ".writer.lock").read_text() == "existing lock"
    assert store.get_record(record["session_id"])["revision"] == 1


@pytest.mark.parametrize("corruption", ["modify", "extra", "missing"])
def test_hash_validation(store, corruption):
    record = saved(store)
    _, path, _ = store.load_snapshot(record["session_id"])
    artifact = path / "results" / "run.bin"
    if corruption == "modify":
        artifact.write_bytes(b"changed")
    elif corruption == "missing":
        artifact.unlink()
    else:
        (path / "extra.txt").write_text("extra")
    with pytest.raises(SessionCorruptError, match="validation"):
        store.load_snapshot(record["session_id"])


def test_rename_archive_trash_restore_never_deletes_external(store, tmp_path):
    external = tmp_path / "original.mov"
    external.write_bytes(b"original")
    record = store.create_session("Initial")
    session_id = record["session_id"]
    store.save_snapshot(session_id, {"video_path": str(external)})
    assert store.rename(session_id, "Renamed")["name"] == "Renamed"
    store.archive(session_id)
    assert store.list_sessions() == []
    assert len(store.list_sessions(include_archived=True)) == 1
    with pytest.raises(SessionStoreError, match="unarchive"):
        store.save_snapshot(session_id, {})
    store.restore(session_id)
    store.trash(session_id)
    assert store.last_saved_session_id() is None
    assert len(store.list_sessions(include_trash=True)) == 1
    assert store.load_snapshot(session_id)[0]["video_path"] == str(external)
    store.restore(session_id)
    assert len(store.list_sessions()) == 1
    assert external.read_bytes() == b"original"


def test_recovery_is_separate_from_saved_snapshot(store):
    record = saved(store)
    session_id = record["session_id"]
    store.save_recovery(session_id, {"draft": True})
    assert store.load_recovery(session_id)["payload"] == {"draft": True}
    assert store.load_recovery(session_id)["base_revision"] == 1
    assert "draft" not in store.load_snapshot(session_id)[0]
    assert store.get_record(session_id)["revision"] == 1
    store.clear_recovery(session_id)
    assert store.load_recovery(session_id) is None


def test_duplicate_and_template_do_not_inherit_identity_or_completion(store):
    original = saved(store)
    duplicate = store.duplicate(original["session_id"])
    assert duplicate["session_id"] != original["session_id"]
    _, path, _ = store.load_snapshot(duplicate["session_id"])
    assert (path / "results" / "run.bin").exists()
    template = store.duplicate(original["session_id"], "Settings only", template_only=True)
    payload, path, _ = store.load_snapshot(template["session_id"])
    assert payload["settings"] == {"window": 512}
    assert "workflow" not in payload
    assert not (path / "results").exists()


def test_export_import_new_identity_and_all_revisions(store, tmp_path):
    original = saved(store)
    store.save_snapshot(original["session_id"], {"second": True})
    archive = store.export_session(
        original["session_id"], tmp_path / "experiment.zip", include_history=True
    )
    imported = store.import_session(archive, "Imported")
    assert imported["session_id"] != original["session_id"]
    assert imported["name"] == "Imported"
    assert store.load_snapshot(imported["session_id"])[0] == {"second": True}
    _, path, _ = store.load_snapshot(imported["session_id"], 1)
    assert (path / "results" / "run.bin").read_bytes() == b"scientific result\0\xff"
    assert len(store.history(imported["session_id"])) == 2


def test_export_defaults_to_latest_complete_revision(store, tmp_path, monkeypatch):
    original = saved(store)
    session_id = original["session_id"]

    def artifacts(path):
        (path / "retained").mkdir()
        (path / "retained" / "earlier-run.bin").write_bytes(b"retained scientific run")
        (path / "latest-run.bin").write_bytes(b"latest scientific run")

    store.save_snapshot(session_id, {"second": True}, artifacts)
    directory = store.root / "items" / session_id
    before = {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    # Latest-only export must neither traverse nor validate older revisions.
    with monkeypatch.context() as patch:
        patch.setattr(store, "history", lambda *_: pytest.fail("walked old revision history"))
        archive = store.export_session(session_id, tmp_path / "latest.zip")
    assert before == {
        p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()
    }
    with zipfile.ZipFile(archive) as stream:
        assert not any(n.startswith("snapshots/00000001/") for n in stream.namelist())
        manifest = json.loads(stream.read("snapshots/00000002/manifest.json"))
        assert manifest["parent_revision"] == 0
        assert manifest["revision"] == 2
    imported = store.import_session(archive)
    identity = imported["session_id"]
    assert [r["revision"] for r in store.history(identity)] == [2]
    payload, snapshot, _ = store.load_snapshot(identity)
    assert payload == {"second": True}
    assert (snapshot / "retained" / "earlier-run.bin").read_bytes() == b"retained scientific run"
    assert (snapshot / "latest-run.bin").read_bytes() == b"latest scientific run"
    store.save_snapshot(identity, {"third": True}, expected_revision=2)
    assert [r["revision"] for r in store.history(identity)] == [3, 2]
    assert [r["revision"] for r in store.history(session_id)] == [2, 1]


def test_latest_export_does_not_require_old_snapshot_artifacts(store, tmp_path):
    original = saved(store)
    identity = original["session_id"]
    _, old_snapshot, _ = store.load_snapshot(identity)
    store.save_snapshot(identity, {"latest": True})
    (old_snapshot / "results" / "run.bin").write_bytes(b"corrupt older revision")
    archive = store.export_session(identity, tmp_path / "latest.zip")
    imported = store.import_session(archive)
    assert store.load_snapshot(imported["session_id"])[0] == {"latest": True}
    with pytest.raises(SessionCorruptError, match="validation"):
        store.export_session(identity, tmp_path / "history.zip", include_history=True)


def test_latest_export_rejects_corruption_without_replacing_destination(store, tmp_path):
    record = saved(store)
    identity = record["session_id"]
    _, snapshot, _ = store.load_snapshot(identity)
    destination = tmp_path / "existing.zip"
    destination.write_bytes(b"previous export")
    (snapshot / "results" / "run.bin").write_bytes(b"corrupt latest revision")
    with pytest.raises(SessionCorruptError, match="validation"):
        store.export_session(identity, destination)
    assert destination.read_bytes() == b"previous export"
    assert not list(tmp_path.glob(".existing.zip.*.tmp"))


@pytest.mark.parametrize(
    "name", ["../escape", "/escape", "D:/escape", "a\\escape", "a/../escape", "a./escape"]
)
def test_import_rejects_unsafe_paths(store, tmp_path, name):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        entry = zipfile.ZipInfo("placeholder")
        entry.filename = name  # Prevent Windows ZipInfo constructor normalizing backslashes.
        stream.writestr(entry, "bad")
    with pytest.raises(SessionCorruptError, match="Unsafe"):
        store.import_session(archive)
    assert store.list_sessions() == []
    assert not list((store.root / "items").iterdir())


def test_import_rejects_symlink_and_size_limit(store, tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        info = zipfile.ZipInfo("link")
        info.create_system = 3
        info.external_attr = 0o120777 << 16
        stream.writestr(info, "../../outside")
    with pytest.raises(SessionCorruptError, match="linked"):
        store.import_session(archive)
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("oversized", "12345")
    store.MAX_ARCHIVE_BYTES = 4
    with pytest.raises(SessionStoreError, match="limits"):
        store.import_session(archive)


def test_import_rejects_duplicate_paths(store, tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("ABC", "a")
        stream.writestr("abc", "b")
    with pytest.raises(SessionCorruptError, match="Duplicate"):
        store.import_session(archive)


def test_import_rejects_corrupted_artifact(store, tmp_path):
    record = saved(store)
    archive = store.export_session(record["session_id"], tmp_path / "good.zip")
    corrupt = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(archive) as source, zipfile.ZipFile(corrupt, "w") as target:
        for entry in source.infolist():
            target.writestr(entry, b"corrupt" if entry.filename.endswith("run.bin") else source.read(entry))
    with pytest.raises(SessionCorruptError, match="validation"):
        store.import_session(corrupt)
    assert len(store.list_sessions()) == 1


@pytest.mark.parametrize("session_id", ["../x", "", "not-a-uuid"])
def test_invalid_identity_rejected(store, session_id):
    with pytest.raises(SessionStoreError, match="Invalid session ID"):
        store.get_record(session_id)


def test_rejects_reserved_artifact_and_nonfinite_payload(store):
    record = saved(store)
    with pytest.raises(SessionStoreError, match="reserved"):
        store.save_snapshot(record["session_id"], {}, lambda p: (p / "payload.json").write_text("{}"))
    with pytest.raises(ValueError):
        store.save_snapshot(record["session_id"], {"x": float("nan")})
    assert store.get_record(record["session_id"])["revision"] == 1


def test_export_refuses_library_target(store):
    record = saved(store)
    with pytest.raises(SessionStoreError, match="outside"):
        store.export_session(record["session_id"], store.root / "overwrite.zip")


def test_corrupt_current_pointer(store):
    record = saved(store)
    directory = store.root / "items" / record["session_id"]
    (directory / "CURRENT.json").write_text(json.dumps({"revision": "../outside", "saved_at": "now"}))
    with pytest.raises(SessionCorruptError, match="revision"):
        store.get_record(record["session_id"])
    assert store.last_saved_session_id() is None


def test_startup_pointer_failure_is_not_reported_as_failed_snapshot(store, monkeypatch):
    import cervical_imu_lab.persistence.session_store as module

    record = saved(store)
    real_atomic = module._atomic_json

    def failure(path, value):
        if path.name == "last_saved.json":
            raise OSError("pointer failure")
        return real_atomic(path, value)

    monkeypatch.setattr(module, "_atomic_json", failure)
    updated = store.save_snapshot(record["session_id"], {"new": True}, expected_revision=1)
    assert updated["revision"] == 2
    assert "startup_restore_warning" in updated
    assert store.load_snapshot(record["session_id"])[0] == {"new": True}


def test_unchanged_artifact_dedup_fallback_retains_copy(store, monkeypatch):
    import cervical_imu_lab.persistence.session_store as module

    record = saved(store)

    def unsupported_link(*args):
        raise OSError("filesystem does not support links")

    def artifacts(path):
        (path / "results").mkdir()
        (path / "results" / "run.bin").write_bytes(b"scientific result\0\xff")

    monkeypatch.setattr(module.os, "link", unsupported_link)
    store.save_snapshot(record["session_id"], {"changed_settings": True}, artifacts)
    _, current, _ = store.load_snapshot(record["session_id"])
    _, original, _ = store.load_snapshot(record["session_id"], 1)
    assert (current / "results" / "run.bin").read_bytes() == (original / "results" / "run.bin").read_bytes()
    assert not list(current.rglob(".dedup-*"))


def test_invalid_metadata_does_not_crash_library_listing(store):
    record = saved(store)
    metadata_path = store.root / "items" / record["session_id"] / "session.json"
    metadata = json.loads(metadata_path.read_text())
    del metadata["archived"]
    metadata_path.write_text(json.dumps(metadata))
    assert store.list_sessions() == []
    with pytest.raises(SessionCorruptError, match="metadata"):
        store.get_record(record["session_id"])
    problems = store.library_diagnostics()
    assert any(row["session_id"] == record["session_id"] for row in problems)
    assert metadata_path.exists()  # Diagnostics never repair or remove data.
