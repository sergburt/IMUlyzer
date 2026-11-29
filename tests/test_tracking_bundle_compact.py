import copy
import json
import zipfile

import pytest

from cervical_imu_lab.persistence import tracking_bundle as bundle


def test_repeated_trial_provenance_is_stored_once_losslessly(tmp_path):
    values = tuple((i, i + .25, None if i % 7 == 0 else i * .1, "observed", True, 2**70)
                   for i in range(1000))
    evidence = {"raw_tracks": values, "source": "video-sha", "nested": {"confidence": values}}
    graph = {f"E1_{i}": {"raw_tracks": tuple(tuple(list(row)) for row in values),
                         "source": "video-sha", "nested": {"confidence": values}}
             for i in range(20)}
    one = bundle.save_tracking_bundle({"E1_0": evidence}, tmp_path / "one.zip")
    many = bundle.save_tracking_bundle(graph, tmp_path / "many.zip")
    restored = bundle.load_tracking_bundle(many)
    assert restored == graph
    assert type(restored["E1_0"]["raw_tracks"]) is tuple
    assert type(restored["E1_0"]["raw_tracks"][0][0]) is int
    assert type(restored["E1_0"]["raw_tracks"][0][1]) is float
    assert many.stat().st_size < one.stat().st_size * 1.2
    with zipfile.ZipFile(many) as archive:
        assert len([name for name in archive.namelist() if name.startswith("sequences/")]) == 1
        assert archive.getinfo("manifest.json").file_size < 12000


def test_dedup_does_not_alias_mutable_containers_across_results(tmp_path):
    values = [[i, None, float(i)] for i in range(70)]
    graph = {"old": {"values": values}, "new": {"values": copy.deepcopy(values)}}
    result = bundle.load_tracking_bundle(bundle.save_tracking_bundle(graph, tmp_path / "results.zip"))
    result["new"]["values"][0][0] = 999
    assert result["old"]["values"][0][0] == 0


def test_legacy_inline_graph_remains_readable(tmp_path):
    path = tmp_path / "legacy.zip"
    manifest = {"schema": bundle.LEGACY_SCHEMA, "arrays": {},
                "root": {"kind": "mapping", "items": [["evidence", {"kind": "tuple", "items": [1, 1.5, None]}]]}}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
    assert bundle.load_tracking_bundle(path) == {"evidence": (1, 1.5, None)}


@pytest.mark.parametrize("part", ["objects", "sequences"])
def test_modified_deduplicated_evidence_is_rejected(tmp_path, part):
    path = bundle.save_tracking_bundle({"values": tuple(range(100))}, tmp_path / "bad.zip")
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    if part == "objects":
        manifest = json.loads(members["manifest.json"])
        next(iter(manifest["objects"].values()))["kind"] = "unknown"
        members["manifest.json"] = json.dumps(manifest).encode()
    else:
        name = next(name for name in members if name.startswith("sequences/"))
        members[name] = members[name].replace(b"0", b"9", 1)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="checksum"):
        bundle.load_tracking_bundle(path)


def test_cycle_and_expansion_limits(tmp_path, monkeypatch):
    value = []
    value.append(value)
    with pytest.raises(ValueError, match="cyclic"):
        bundle.save_tracking_bundle(value, tmp_path / "cycle.zip")
    path = bundle.save_tracking_bundle([{"value": i} for i in range(10)], tmp_path / "bounded.zip")
    monkeypatch.setattr(bundle, "_MAX_DECODE_NODES", 10)
    with pytest.raises(ValueError, match="expanded"):
        bundle.load_tracking_bundle(path)
