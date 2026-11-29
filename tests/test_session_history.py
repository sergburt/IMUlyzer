from __future__ import annotations

import json
import zipfile
from concurrent.futures import CancelledError
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from test_run_result_bundle import _result

from cervical_imu_lab.persistence import session_history as history
from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle
from cervical_imu_lab.services.models import RunMode, RunResult
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.services.scientific_identity import _result_sha256


def _graph(count=3):
    runs = {}
    for index in range(count):
        result = replace(_result(), run_id=f"RUN-{index}", generation_id=index)
        result.trial_series["E1_1"][1] = float("nan")
        runs[result.run_id] = result
    return {
        "runs": runs,
        "ledger_ids": list(runs),
        "current_id": "RUN-0",
        "comparison_source_ids": [],
        "publication_sources": [],
        "publication_current_id": None,
        "stage_k_run_id": None,
        "kept_preview_ids": [],
        "context_proxy_time": np.arange(4.0),
    }


def _save(tmp_path, graph=None):
    graph = graph or _graph()
    path = tmp_path / "first" / "history.json"
    history.save_session_history(graph, path)
    return path, graph


def test_catalogue_is_lazy_and_resolution_returns_verified_numerical_result(tmp_path, monkeypatch):
    path, graph = _save(tmp_path)
    calls = []
    original = history.load_tracking_bundle

    def counted(stream):
        calls.append(stream)
        return original(stream)

    monkeypatch.setattr(history, "load_tracking_bundle", counted)
    restored = history.load_session_graph(path)
    catalogue = restored["runs"]
    assert isinstance(catalogue, history.RunHistoryCatalogue)
    assert list(catalogue) == list(graph["runs"])
    assert len(calls) == 1  # Small workspace state only, even with full byte verification.
    assert "RUN-1" in catalogue and "absent" not in catalogue
    assert "RUN-1" in catalogue.keys()
    assert len(calls) == 1
    assert catalogue.state("RUN-1") == "unloaded"
    descriptor = catalogue.descriptor("RUN-1")
    assert descriptor.mode is RunMode.COMMITTED
    assert descriptor.selected_trial_count == 2
    assert descriptor.position_unit == "mm"
    assert len(calls) == 1
    result = catalogue.resolve("RUN-1")
    assert isinstance(result, RunResult)
    assert len(calls) == 2
    assert catalogue.state("RUN-1") == "verified_resident"
    assert np.isnan(result.trial_series["E1_1"][1])
    assert result.arrays["labels"].dtype == graph["runs"]["RUN-1"].arrays["labels"].dtype
    assert run_result_semantic_sha256(result) == run_result_semantic_sha256(graph["runs"]["RUN-1"])
    assert _result_sha256(result) == descriptor.publication_sha256
    assert catalogue.resolve("RUN-1") is result
    assert len(calls) == 2


def test_unvisited_history_carries_forward_exact_bytes_and_survives_export(tmp_path, monkeypatch):
    path, _ = _save(tmp_path)
    state = history.load_session_history(path)
    previous = state["runs"]
    before = {key: (path.parent / entry.artifact).read_bytes() for key, entry in previous.descriptors.items()}
    original_loader = history.load_tracking_bundle

    def no_decode(_):
        raise AssertionError("Carry-forward must not decode an unvisited RUN")

    monkeypatch.setattr(history, "load_tracking_bundle", no_decode)
    new_path = tmp_path / "second" / "history.json"
    history.save_session_history({**state, "runs": {}}, new_path, previous=previous)
    assert all(previous.state(key) == "unloaded" for key in previous)
    for key, entry in previous.descriptors.items():
        assert (new_path.parent / entry.artifact).read_bytes() == before[key]
    monkeypatch.setattr(history, "load_tracking_bundle", original_loader)
    # Session export inventories every snapshot file; no entry needs visiting.
    exported = tmp_path / "export.zip"
    with zipfile.ZipFile(exported, "w") as archive:
        for file in new_path.parent.rglob("*"):
            if file.is_file():
                archive.write(file, file.relative_to(new_path.parent).as_posix())
    with zipfile.ZipFile(exported) as archive:
        archive.extractall(tmp_path / "imported")
    imported = history.load_session_history(tmp_path / "imported" / "history.json")["runs"]
    assert set(imported) == set(previous)
    for key in imported:
        assert imported.descriptor(key) == previous.descriptor(key)
        assert imported.resolve(key).run_id == key


@pytest.mark.parametrize("failure", ["missing", "corrupt"])
def test_missing_and_corrupt_exact_inputs_are_named_not_substituted(tmp_path, failure):
    path, _ = _save(tmp_path)
    catalogue = history.load_session_history(path, verify_all=False)["runs"]
    target = path.parent / catalogue.descriptor("RUN-2").artifact
    if failure == "missing":
        target.unlink()
        expected = history.HistoryMissingInput
    else:
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 1
        target.write_bytes(data)
        expected = history.HistoryIntegrityError
    with pytest.raises(expected, match="history artifact|History artifact"):
        catalogue.resolve("RUN-2")
    assert catalogue.state("RUN-2") == ("missing" if failure == "missing" else "invalid")
    assert catalogue.state("RUN-0") == "unloaded"


@pytest.mark.parametrize("field", ["completed_at", "scientific_identity", "run_id"])
def test_descriptor_revision_and_identity_mismatches_rejected(tmp_path, field):
    path, _ = _save(tmp_path)
    payload = json.loads(path.read_text())
    row = payload["runs"][1]
    if field == "completed_at":
        row[field] = "2025-01-01T00:00:00+00:00"
    elif field == "scientific_identity":
        row["identities"]["stage14.figure_result.v1"] = "0" * 64
    else:
        row["run_id"] = "unrelated-revision"
    path.write_text(json.dumps(payload))
    if field == "run_id":
        with pytest.raises(history.HistoryIntegrityError, match="missing history descriptor"):
            history.load_session_history(path)
    else:
        catalogue = history.load_session_history(path)["runs"]
        with pytest.raises(history.HistoryIntegrityError, match="disagrees|identity mismatch"):
            catalogue.resolve("RUN-1")


def test_decoding_uses_owned_verified_bytes_not_a_reopened_mutable_file(tmp_path, monkeypatch):
    path, _ = _save(tmp_path)
    catalogue = history.load_session_history(path)["runs"]
    target = path.parent / catalogue.descriptor("RUN-1").artifact
    original = history.load_tracking_bundle

    def change_source_after_verified_read(owned):
        target.write_bytes(b"changed after verified read")
        return original(owned)

    monkeypatch.setattr(history, "load_tracking_bundle", change_source_after_verified_read)
    assert catalogue.resolve("RUN-1").run_id == "RUN-1"
    with pytest.raises(history.HistoryIntegrityError, match="size mismatch"):
        catalogue.resolve("RUN-1")


def test_cache_is_bounded_and_mutated_resident_cannot_become_verified(tmp_path):
    path, _ = _save(tmp_path)
    catalogue = history.load_session_history(path, max_cached_runs=1)["runs"]
    first = catalogue.resolve("RUN-0")
    catalogue.resolve("RUN-1")
    assert catalogue.state("RUN-0") == "verified_evicted"
    assert len(catalogue.resident_values()) == 1
    assert first.run_id == "RUN-0"  # Eviction drops cache ownership, never live callers.
    resident = catalogue.resolve("RUN-1")
    with pytest.raises(TypeError, match="mappingproxy"):
        resident.context["review"]["status"] = "changed"
    assert catalogue.resolve("RUN-1") is resident
    uncached = history.load_session_history(path, max_cache_bytes=0)["runs"]
    assert uncached.resolve("RUN-2").run_id == "RUN-2"
    assert not uncached.resident_values()
    assert uncached.state("RUN-2") == "verified_evicted"


def test_unchanged_id_cannot_silently_replace_historical_numerical_content(tmp_path):
    path, graph = _save(tmp_path)
    catalogue = history.load_session_history(path)["runs"]
    original_index = path.read_bytes()
    changed = replace(graph["runs"]["RUN-0"], parameters={"different": True})
    new_path = tmp_path / "second" / "history.json"
    with pytest.raises(history.HistoryIntegrityError, match="identity mismatch"):
        history.save_session_history({**graph, "runs": {"RUN-0": changed}}, new_path, previous=catalogue)
    assert not new_path.exists()
    assert path.read_bytes() == original_index


def test_cancellation_discards_incomplete_output_without_changing_previous_snapshot(tmp_path):
    path, state = _save(tmp_path)
    original_index = path.read_bytes()
    stop = Event()

    def checkpoint():
        if stop.is_set():
            raise CancelledError()

    catalogue = history.load_session_history(path, checkpoint=checkpoint)["runs"]
    stop.set()
    with pytest.raises(CancelledError):
        catalogue.resolve("RUN-0")
    assert catalogue.state("RUN-0") == "cancelled"
    new_path = tmp_path / "cancelled" / "history.json"
    with pytest.raises(CancelledError):
        history.save_session_history(state, new_path, checkpoint=checkpoint)
    assert not new_path.exists()
    assert path.read_bytes() == original_index


@pytest.mark.parametrize("mutation", ["duplicate", "traversal", "codec", "schema", "dependencies"])
def test_invalid_catalogue_contracts_are_rejected(tmp_path, mutation):
    path, _ = _save(tmp_path)
    payload = json.loads(path.read_text())
    if mutation == "duplicate":
        payload["runs"].append(payload["runs"][0])
    elif mutation == "traversal":
        payload["runs"][0]["receipt"]["artifact"] = "../outside.zip"
    elif mutation == "codec":
        payload["runs"][0]["receipt"]["codec"] = "unsupported-codec"
    elif mutation == "schema":
        payload["schema"] = "unknown"
    else:
        payload["runs"][0]["dependencies"] = ["RUN-1"]
    path.write_text(json.dumps(payload))
    with pytest.raises(history.HistoryIntegrityError):
        history.load_session_history(path)


def test_legacy_graph_is_loaded_without_migration_or_rewriting(tmp_path):
    graph = _graph()
    path = tmp_path / "results.zip"
    save_tracking_bundle(graph, path)
    original = path.read_bytes()
    loaded = history.load_session_graph(path)
    assert type(loaded["runs"]) is dict
    assert loaded["runs"]["RUN-0"].run_id == "RUN-0"
    assert path.read_bytes() == original
    assert sorted(item.name for item in tmp_path.iterdir()) == ["results.zip"]
