"""Large video registries are artifacts; legacy inline snapshots remain readable."""

import hashlib
import json
import zipfile

import pytest
from test_session_video import VideoTab
from test_shared_video_measurement_invariants import dataset_fixture

from cervical_imu_lab.persistence import session_store, shared_measurements_bundle
from cervical_imu_lab.persistence.session_store import SessionCorruptError, SessionStore, SessionStoreError
from cervical_imu_lab.persistence.shared_measurements_bundle import (
    load_shared_measurements,
    save_shared_measurements,
)
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.ui.session_video import capture_video, load_video_results, restore_video


def video_tab():
    tab = VideoTab()
    tab.shared_video_registry = SharedVideoRegistry()
    tab.shared_video_registry.publish_dataset(dataset_fixture(missing=True))
    return tab


def test_shared_registry_artifact_roundtrip_and_detached_resave(tmp_path):
    source = video_tab()
    expected = source.shared_video_registry.to_dict()
    payload = capture_video(source, tmp_path / "first")
    assert "shared_measurements" not in payload
    assert payload["shared_measurements_bundle"] == "shared_video_measurements.zip"
    assert len(json.dumps(payload)) < 2000
    archive = tmp_path / "first" / payload["shared_measurements_bundle"]
    assert load_shared_measurements(archive) == expected
    target = VideoTab(missing=True)
    target.shared_video_registry = SharedVideoRegistry()
    target._tracking_result = None
    target._tracking_results_by_backend = {}
    restore_video(target, payload, tmp_path / "first")
    assert target.shared_video_registry.to_dict() == expected
    assert target._session_detached_tracking
    copied = capture_video(target, tmp_path / "second")
    second = tmp_path / "second" / copied["shared_measurements_bundle"]
    assert load_shared_measurements(second) == expected
    assert second.read_bytes() == archive.read_bytes()


def test_legacy_inline_registry_still_restores_without_recalculation(tmp_path):
    source = video_tab()
    payload = capture_video(source, tmp_path)
    payload.pop("shared_measurements_bundle")
    payload["shared_measurements"] = source.shared_video_registry.to_dict()
    target = video_tab()
    restore_video(target, payload, tmp_path)
    assert target.shared_video_registry.to_dict() == payload["shared_measurements"]


@pytest.mark.parametrize("case", ["escape", "missing", "corrupt", "oversized", "registry_identity"])
def test_preflight_rejects_invalid_shared_artifact(tmp_path, monkeypatch, case):
    tab = video_tab()
    payload = capture_video(tab, tmp_path)
    path = tmp_path / payload["shared_measurements_bundle"]
    if case == "escape":
        payload["shared_measurements_bundle"] = "../outside.zip"
    elif case == "missing":
        payload["shared_measurements_bundle"] = "missing.zip"
    elif case == "oversized":
        monkeypatch.setattr(shared_measurements_bundle, "MAX_BYTES", 100)
    elif case == "registry_identity":
        state = tab.shared_video_registry.to_dict()
        state["sha256"] = "changed"
        save_shared_measurements(state, path)
    else:
        with zipfile.ZipFile(path) as archive:
            manifest = archive.read("manifest.json")
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("manifest.json", manifest)
            archive.writestr("measurements.json", "{}")
    # Even a valid inline copy must not mask a broken declared artifact.
    payload["shared_measurements"] = tab.shared_video_registry.to_dict()
    with pytest.raises(ValueError):
        load_video_results(payload, tmp_path)


def test_legacy_large_payload_is_read_only_after_hash_validation(tmp_path, monkeypatch):
    store = SessionStore(tmp_path / "library")
    record = store.create_session("Legacy large inline session")
    monkeypatch.setattr(session_store, "MAX_JSON_BYTES", 20000)
    payload = {"legacy_data": "x" * 12000}
    store.save_snapshot(record["session_id"], payload)
    monkeypatch.setattr(session_store, "MAX_JSON_BYTES", 4000)
    loaded, directory, _ = store.load_snapshot(record["session_id"])
    assert loaded == payload
    with pytest.raises(SessionCorruptError, match="Oversized"):
        session_store._read_json(directory / "payload.json")
    monkeypatch.setattr(session_store, "MAX_LEGACY_PAYLOAD_BYTES", 6000)
    with pytest.raises(SessionCorruptError, match="Oversized"):
        store.load_snapshot(record["session_id"])
    monkeypatch.setattr(session_store, "MAX_LEGACY_PAYLOAD_BYTES", 20000)
    (directory / "payload.json").write_text(json.dumps({"legacy_data": "changed"}))
    with pytest.raises(SessionCorruptError, match="inventory|SHA-256"):
        store.load_snapshot(record["session_id"])


def test_oversized_post_capture_payload_does_not_commit(tmp_path, monkeypatch):
    store = SessionStore(tmp_path / "library")
    record = store.create_session("Keep previous revision")
    store.save_snapshot(record["session_id"], {"saved": True})
    monkeypatch.setattr(session_store, "MAX_JSON_BYTES", 4000)
    payload = {}

    def capture(_directory):
        payload["large_artifact_mistakenly_inlined"] = "x" * 5000

    with pytest.raises(SessionStoreError, match="Previous save retained"):
        store.save_snapshot(record["session_id"], payload, capture, expected_revision=1)
    assert store.get_record(record["session_id"])["revision"] == 1
    assert store.load_snapshot(record["session_id"])[0] == {"saved": True}


def test_legacy_v1_bundle_remains_readable(tmp_path):
    payload = video_tab().shared_video_registry.to_dict()
    raw = shared_measurements_bundle._json_bytes(payload)
    path = tmp_path / "legacy.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({
            "schema": shared_measurements_bundle.LEGACY_SCHEMA,
            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
        }))
        archive.writestr("measurements.json", raw)
    assert load_shared_measurements(path) == payload


def test_large_history_is_split_losslessly_and_deterministically(tmp_path, monkeypatch):
    monkeypatch.setattr(shared_measurements_bundle, "MAX_BYTES", 256)
    payload = {"schema": "example", "datasets": {f"revision-{i}": "x" * 200 for i in range(10)},
               "active": "revision-9", "empty": {}, "missing": None, "list": [False, 1.5, "Ü"]}
    assert len(json.dumps(payload)) > shared_measurements_bundle.MAX_BYTES
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    save_shared_measurements(payload, first)
    save_shared_measurements(payload, second)
    assert first.read_bytes() == second.read_bytes()
    assert load_shared_measurements(first) == payload
    with zipfile.ZipFile(first) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["schema"] == shared_measurements_bundle.SCHEMA
        assert "measurements.json" not in archive.namelist()


@pytest.mark.parametrize("limit", ["MAX_BYTES", "MAX_TOTAL_BYTES", "MAX_MANIFEST_BYTES", "MAX_RECORDS"])
def test_writer_limit_keeps_previous_archive(tmp_path, monkeypatch, limit):
    path = tmp_path / "keep.zip"
    save_shared_measurements({"saved": True}, path)
    before = path.read_bytes()
    monkeypatch.setattr(shared_measurements_bundle, limit, 10 if limit != "MAX_RECORDS" else 1)
    with pytest.raises(ValueError):
        save_shared_measurements({"datasets": {"first": "x" * 20, "second": "y" * 20}}, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_disk_failure_keeps_previous_archive(tmp_path, monkeypatch):
    path = tmp_path / "keep.zip"
    save_shared_measurements({"saved": True}, path)
    before = path.read_bytes()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(shared_measurements_bundle, "_write", fail)
    with pytest.raises(OSError, match="disk full"):
        save_shared_measurements({"new": True}, path)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("case", ["checksum", "size", "total", "missing", "unexpected", "duplicate_member",
                                 "duplicate_field", "duplicate_key", "traversal", "oversized_total"])
def test_record_archive_rejects_corruption_before_use(tmp_path, monkeypatch, case):
    path = tmp_path / "bad.zip"
    save_shared_measurements({"datasets": {"first": "x" * 200, "second": "y" * 200}}, path)
    with zipfile.ZipFile(path) as archive:
        members = {item.filename: archive.read(item) for item in archive.infolist()}
    manifest = json.loads(members.pop("manifest.json"))
    items = manifest["fields"][0]["items"]
    if case == "checksum":
        items[0]["document"]["sha256"] = "0" * 64
    elif case == "size":
        items[0]["document"]["bytes"] += 1
    elif case == "total":
        manifest["bytes"] += 1
    elif case == "missing":
        members.pop(items[0]["document"]["member"])
    elif case == "unexpected":
        members["unexpected.json"] = b"{}"
    elif case == "duplicate_field":
        manifest["fields"].append(manifest["fields"][0])
    elif case == "duplicate_key":
        items[1]["key"] = items[0]["key"]
    elif case == "traversal":
        items[0]["document"]["member"] = "../outside.json"
    elif case == "oversized_total":
        monkeypatch.setattr(shared_measurements_bundle, "MAX_TOTAL_BYTES", 300)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, raw in members.items():
            archive.writestr(name, raw)
        if case == "duplicate_member":
            with pytest.warns(UserWarning, match="Duplicate"):
                archive.writestr("records/000000.json", b"{}")
    with pytest.raises(ValueError):
        load_shared_measurements(path)
