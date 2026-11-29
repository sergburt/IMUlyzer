"""Large legitimate video data is not an exponentially expanding object graph."""

import copy

import numpy as np
import pytest

from cervical_imu_lab.persistence import tracking_bundle as bundle


def test_more_than_ten_million_packed_values_roundtrip_without_cross_run_aliases(tmp_path):
    coordinates = [float(index) / 10 for index in range(60_000)]
    graph = {f"run-{index}": {"coordinates": coordinates} for index in range(180)}
    path = bundle.save_tracking_bundle(graph, tmp_path / "large-session.zip")
    restored = bundle.load_tracking_bundle(path)
    assert sum(len(run["coordinates"]) for run in restored.values()) == 10_800_000
    assert restored == graph
    restored["run-179"]["coordinates"][0] = -999
    assert restored["run-0"]["coordinates"][0] == 0.0
    assert path.stat().st_size < 200_000


def test_packed_values_use_memory_budget_not_structural_node_budget(tmp_path, monkeypatch):
    values = [[i, i + .1, None, True, "point", 2**70] for i in range(200)]
    frozen = copy.deepcopy(values)
    monkeypatch.setattr(bundle, "_MAX_DECODE_NODES", 30)
    restored = bundle.load_tracking_bundle(bundle.save_tracking_bundle(
        {"values": values}, tmp_path / "numeric.zip"))
    assert restored["values"] == frozen
    assert type(restored["values"][0][0]) is int
    assert type(restored["values"][0][1]) is float


def test_repeated_packed_buffers_still_have_an_expansion_limit(tmp_path, monkeypatch):
    values = list(range(2000))
    path = bundle.save_tracking_bundle([{"values": values} for _ in range(50)], tmp_path / "copies.zip")
    parsed, one_copy, _ = bundle._packed_sequence_profile(values)
    monkeypatch.setattr(bundle, "_MAX_EXPANDED_BYTES", parsed + 2 * one_copy + 10_000)
    with pytest.raises(ValueError, match="expanded.*memory budget"):
        bundle.load_tracking_bundle(path)


def test_memory_guard_precedes_numpy_allocation(tmp_path, monkeypatch):
    path = bundle.save_tracking_bundle(np.zeros(2000), tmp_path / "arrays.zip")
    monkeypatch.setattr(bundle, "_MAX_EXPANDED_BYTES", 100)
    monkeypatch.setattr(np, "load", lambda *_a, **_k: pytest.fail("Allocated oversized array"))
    with pytest.raises(ValueError, match="memory budget"):
        bundle.load_tracking_bundle(path)


def test_failed_verification_preserves_previous_archive(tmp_path, monkeypatch):
    path = bundle.save_tracking_bundle({"old": True}, tmp_path / "retained.zip")
    before = path.read_bytes()
    monkeypatch.setattr(bundle, "_MAX_EXPANDED_BYTES", 1000)
    with pytest.raises(ValueError, match="memory budget"):
        bundle.save_tracking_bundle({"new": list(range(2000))}, path)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.writing"))


def test_repeated_scalar_metadata_counts_objects_not_references_or_leaves(tmp_path, monkeypatch):
    # Processing repeats frozen provenance across trials. The stored immutable
    # leaves are shared; each restored dictionary must still be independent.
    metadata = {f"field-{i}": i + .25 for i in range(80)}
    graph = [metadata for _ in range(20)]
    monkeypatch.setattr(bundle, "_MAX_DECODE_NODES", 21)  # 1 list + 20 mappings.
    path = bundle.save_tracking_bundle(graph, tmp_path / "provenance.zip")
    restored = bundle.load_tracking_bundle(path)
    assert restored == graph
    restored[0]["field-0"] = -1
    assert restored[1]["field-0"] == metadata["field-0"] == .25
    monkeypatch.setattr(bundle, "_MAX_DECODE_NODES", 20)
    with pytest.raises(ValueError, match="structural safety limit"):
        bundle.load_tracking_bundle(path)


def test_scalar_container_capacity_is_charged_before_allocation(tmp_path, monkeypatch):
    graph = {f"field-{i}": i for i in range(1000)}
    path = bundle.save_tracking_bundle(graph, tmp_path / "wide.zip")
    monkeypatch.setattr(bundle, "_MAX_EXPANDED_BYTES", 10_000)
    with pytest.raises(ValueError, match="memory budget"):
        bundle.load_tracking_bundle(path)


def test_exponential_reference_expansion_remains_bounded(tmp_path, monkeypatch):
    graph = {"value": 1}
    for _ in range(8):
        graph = [graph, graph]
    path = bundle.save_tracking_bundle(graph, tmp_path / "expanding.zip")
    monkeypatch.setattr(bundle, "_MAX_DECODE_NODES", 100)
    with pytest.raises(ValueError, match="structural safety limit"):
        bundle.load_tracking_bundle(path)


def test_reference_only_chain_cannot_evade_depth_guard(tmp_path):
    import json
    import zipfile
    from hashlib import sha256

    node = {"kind": "mapping", "items": []}
    objects = {}
    for _ in range(105):
        key = sha256(bundle._canonical(node)).hexdigest()
        objects[key] = node
        node = {"kind": "ref", "id": key}
    path = tmp_path / "deep.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({
            "schema": bundle.SCHEMA, "root": node, "objects": objects, "arrays": {}, "sequences": {},
        }))
    with pytest.raises(ValueError, match="nesting exceeds safety limit"):
        bundle.load_tracking_bundle(path)
