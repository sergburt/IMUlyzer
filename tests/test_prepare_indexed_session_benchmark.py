import json
import sys

from prepare_indexed_session_benchmark import main
from test_session_history import _graph

from cervical_imu_lab.persistence.session_history import load_session_history
from cervical_imu_lab.persistence.session_store import SessionStore
from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle


def test_preparation_preserves_source_and_only_copies_head_artifacts(tmp_path, monkeypatch):
    canonical = SessionStore(tmp_path / "canonical")
    identity = canonical.create_session("Benchmark source")["session_id"]
    graph = _graph(2)
    payload = {
        "schema": "cervical_imu_lab.workspace_session.v1",
        "result_graph": "results.zip",
        "settings": {"exact": "kept"},
    }

    def artifacts(root):
        save_tracking_bundle(graph, root / "results.zip")
        (root / "other.bin").write_bytes(b"unchanged evidence")

    canonical.save_snapshot(identity, payload, artifacts)
    canonical.save_snapshot(identity, payload, artifacts)
    before = {
        str(path.relative_to(canonical.root)): path.read_bytes()
        for path in canonical.root.rglob("*")
        if path.is_file()
    }
    output = tmp_path / "benchmark"
    monkeypatch.setattr(sys, "argv", ["prepare", str(canonical.root), identity, str(output)])
    main()
    report = json.loads((output / "PREPARATION.json").read_text())
    assert report["legacy_revision"] == 2 and report["indexed_revision"] == 3
    assert report["canonical_bytes_rechecked_unchanged"]
    for name in ("legacy-library", "indexed-library"):
        item = output / name / "items" / identity
        assert list((item / "snapshots" / "00000001").iterdir()) == [
            item / "snapshots" / "00000001" / "manifest.json"
        ]
    indexed = SessionStore(output / "indexed-library")
    loaded_payload, root, _ = indexed.load_snapshot(identity)
    assert loaded_payload["settings"] == payload["settings"]
    history = load_session_history(root / loaded_payload["result_graph"])["runs"]
    assert set(history) == set(graph["runs"])
    assert all(history.state(key) == "unloaded" for key in history)
    after = {
        str(path.relative_to(canonical.root)): path.read_bytes()
        for path in canonical.root.rglob("*")
        if path.is_file()
    }
    assert before == after


def test_video_only_preparation_keeps_run_bytes_without_decoding(tmp_path, monkeypatch):
    import prepare_indexed_session_benchmark as preparation
    from test_video_history import graph as video_graph

    from cervical_imu_lab.persistence.session_history import save_session_history

    source = SessionStore(tmp_path / "source")
    identity = source.create_session("Indexed benchmark source")["session_id"]
    payload = {
        "schema": "cervical_imu_lab.workspace_session.v2",
        "result_graph": "workspace/history.json",
        "video": {"tracking_bundle": "video_tracking.zip"},
    }

    def artifacts(root):
        save_session_history(_graph(2), root / payload["result_graph"])
        save_tracking_bundle(video_graph(3), root / "video_tracking.zip")

    source.save_snapshot(identity, payload, artifacts)
    before = {str(path.relative_to(source.root)): path.read_bytes()
              for path in source.root.rglob("*") if path.is_file()}
    actual_decode = preparation.load_tracking_bundle
    calls = []

    def only_tracking(path, *args, **kwargs):
        assert path.name == "video_tracking.zip"
        calls.append(path)
        return actual_decode(path, *args, **kwargs)

    monkeypatch.setattr(preparation, "load_tracking_bundle", only_tracking)
    output = tmp_path / "video-benchmark"
    monkeypatch.setattr(sys, "argv", ["prepare", str(source.root), identity, str(output), "--video-only"])
    main()
    report = json.loads((output / "PREPARATION.json").read_text())
    assert len(calls) == 1
    assert report["indexed_revision"] == 2
    assert report["run_artifact_decodes"] == 0
    assert len(report["tracking_entries"]) == 3
    assert report["non_tracking_artifacts_byte_identical"]
    assert report["tracking_arrays_dtype_missingness_verified"]
    after = {str(path.relative_to(source.root)): path.read_bytes()
             for path in source.root.rglob("*") if path.is_file()}
    assert before == after
