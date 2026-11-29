import json
import zipfile
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle, save_tracking_bundle
from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult


def tracking_result(backend="tapnext"):
    endpoints = np.array([[[[0., 0.], [0., 2.]]], [[[np.nan, np.nan], [np.nan, np.nan]]]])
    return TrackingResult(
        backend_id=backend, sensor_ids=("S1",), frame_indices=np.array([0, 1]),
        timestamps_s=np.array([0., .1]), endpoints_xy=endpoints,
        centers_xy=np.array([[[0., 1.]], [[np.nan, np.nan]]]),
        orientation_rad=np.array([[np.pi / 2], [np.nan]]),
        confidence=np.array([[.8], [0.]]), valid=np.array([[True], [False]]),
        profile=HolderGeometryProfile("test", 2., sensor_ids=("S1",)),
        metadata={"tapnext_baseline_result": {"confidence": np.array([.2, np.nan], dtype=np.float32)},
                  "counts": np.array([1, 2], dtype=np.int16), "missing": float("nan"),
                  "source": Path("source.mov"), "scalar": np.uint16(24)},
    )


def test_tracking_roundtrip_preserves_arrays_metadata_and_missingness(tmp_path):
    result = tracking_result()
    path = save_tracking_bundle({"current": result, "older": (result,)}, tmp_path / "result.zip")
    restored = load_tracking_bundle(path)["current"]
    for item in fields(result):
        expected = getattr(result, item.name)
        actual = getattr(restored, item.name)
        if isinstance(expected, np.ndarray):
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
    assert restored.profile == result.profile
    assert restored.metadata["counts"].dtype == np.int16
    assert restored.metadata["tapnext_baseline_result"]["confidence"].dtype == np.float32
    assert isinstance(restored.metadata["scalar"], np.uint16)
    assert np.isnan(restored.metadata["missing"])
    assert not restored.endpoints_xy.flags.writeable


def test_preview_roundtrip_does_not_promote_mode_or_evidence(tmp_path):
    result = RunResult(
        generation_id=2, run_id="preview2", mode=RunMode.PREVIEW,
        evidence_tier=EvidenceTier.EXPLORATORY, algorithm_name="test", algorithm_version="1",
        frame="test", position_unit="mm", angle_unit="deg", time_s=np.array([0., 1.]),
        positions=np.zeros((2, 1, 3)), orientations_deg=np.zeros((2, 1)),
        signal_series={}, trial_series={}, metrics={}, diagnostics={}, parameters={},
        completed_at=datetime(2026, 9, 12, tzinfo=UTC),
    )
    restored = load_tracking_bundle(save_tracking_bundle(result, tmp_path / "preview.zip"))
    assert restored.mode is RunMode.PREVIEW
    assert restored.evidence_tier is EvidenceTier.EXPLORATORY
    assert restored.completed_at == result.completed_at


def test_multipass_and_geometry_evidence_roundtrip(tmp_path):
    from cervical_imu_lab.video.backends.offline_multipass import HolderQualityMaps, OfflineMultipassResult
    from cervical_imu_lab.video.geometry_assistance import GeometryAssistanceBatch, GeometryAssistedTracking
    result = tracking_result("offline_multipass")
    kwargs = {f.name: np.zeros((2, 1)) for f in fields(HolderQualityMaps)}
    kwargs.update(sensor_ids=result.sensor_ids, frame_indices=result.frame_indices,
                  source_pts=np.array([0, 100]))
    quality = HolderQualityMaps(**kwargs)
    multipass = OfflineMultipassResult(np.array([0, 100]), result, result, result, None, quality, (), ())
    geometry = GeometryAssistedTracking(result, result, GeometryAssistanceBatch("a" * 64, (), (), {}, {}))
    restored = load_tracking_bundle(save_tracking_bundle(
        {"multipass": multipass, "geometry": geometry}, tmp_path / "all.zip"))
    assert restored["multipass"].available_representations() == ("forward", "reverse", "fused")
    np.testing.assert_array_equal(restored["multipass"].fused.endpoints_xy, result.endpoints_xy)
    assert restored["geometry"].evidence.source_video_sha256 == "a" * 64


def test_refuses_object_array_and_unknown_class_without_overwriting(tmp_path):
    path = save_tracking_bundle(tracking_result(), tmp_path / "existing.zip")
    before = path.read_bytes()
    with pytest.raises(TypeError, match="object/pickle"):
        save_tracking_bundle(np.array([object()], dtype=object), path)
    with pytest.raises(TypeError, match="unsupported"):
        save_tracking_bundle(object(), path)
    assert path.read_bytes() == before


def test_tampered_array_rejected(tmp_path):
    path = save_tracking_bundle(tracking_result(), tmp_path / "valid.zip")
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    name = next(name for name in members if name.endswith(".npy"))
    members[name] = members[name][:-1] + bytes([members[name][-1] ^ 1])
    bad = tmp_path / "tampered.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        for name, raw in members.items():
            archive.writestr(name, raw)
    with pytest.raises(ValueError, match="checksum"):
        load_tracking_bundle(bad)


def test_unknown_class_from_archive_cannot_import_or_construct(tmp_path):
    path = save_tracking_bundle(None, tmp_path / "bad.zip")
    manifest = {"schema": "cervical_imu_lab.session_result_graph.v1", "arrays": {},
                "root": {"kind": "model", "type": "subprocess.Popen", "fields": {}}}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
    with pytest.raises(ValueError, match="allowlisted"):
        load_tracking_bundle(path)


def test_deterministic_container_bytes(tmp_path):
    result = tracking_result()
    one = save_tracking_bundle(result, tmp_path / "one.zip")
    two = save_tracking_bundle(result, tmp_path / "two.zip")
    assert one.read_bytes() == two.read_bytes()


def test_real_corpus_qc_severity_roundtrip(tmp_path):
    from threading import Event

    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
    from cervical_imu_lab.domain.models import Severity
    from cervical_imu_lab.services.models import RunRequest

    app_root = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(app_root.parent, app_root=app_root)
    parameters = {spec.key: spec.default for spec in adapter.parameter_specs()}
    parameters["preview_phase_samples"] = 101
    request = RunRequest(generation_id=1, mode=RunMode.PREVIEW, parameters=parameters,
                         selected_trials=("E1_1",), active_trial="E1_1")
    result = adapter.compute(request, Event(), lambda *_: None)
    flags = result.diagnostics["quality_control"]["flags"]
    assert flags and all(isinstance(flag["severity"], Severity) for flag in flags)
    restored = load_tracking_bundle(save_tracking_bundle(result, tmp_path / "real-core.zip"))
    assert restored.diagnostics["quality_control"]["flags"] == flags
    assert all(isinstance(flag["severity"], Severity)
               for flag in restored.diagnostics["quality_control"]["flags"])
    assert restored.mode is RunMode.PREVIEW
    np.testing.assert_array_equal(restored.positions, result.positions)
    for key, value in result.arrays.items():
        np.testing.assert_array_equal(restored.arrays[key], value)
    # Exercise the immutable session commit boundary, not only a standalone ZIP.
    from cervical_imu_lab.persistence.session_store import SessionStore
    store = SessionStore(tmp_path / "library")
    record = store.create_session("Real QC result", "imu")
    saved = store.save_snapshot(record["session_id"], {"schema_version": 1},
                                lambda folder: save_tracking_bundle(result, folder / "result.zip"),
                                expected_revision=0)
    _, folder, reopened = store.load_snapshot(record["session_id"])
    assert reopened["revision"] == saved["revision"] == 1
    assert load_tracking_bundle(folder / "result.zip").diagnostics["quality_control"]["flags"] == flags


def test_severity_is_allowlisted_but_unknown_enum_is_not(tmp_path):
    from enum import StrEnum

    from cervical_imu_lab.domain.models import Severity

    restored = load_tracking_bundle(save_tracking_bundle(list(Severity), tmp_path / "qc.zip"))
    assert all(a is b for a, b in zip(restored, Severity, strict=True))

    class Unknown(StrEnum):
        WARNING = "warning"

    with pytest.raises(TypeError, match="enum not allowlisted"):
        save_tracking_bundle(Unknown.WARNING, tmp_path / "unknown.zip")
