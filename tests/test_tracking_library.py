"""Reusable frozen tracking, exact source checks, and stable Processing choices."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QCheckBox
from test_processing_geometry import GeometryAdapter
from test_shared_video_measurement_invariants import frozen_alignment
from test_shared_video_workbench_integration import shared_window  # noqa: F401
from test_video_trial_initialization import dataset, rehash

from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.services.tracking_library import TrackingLibrary, seed_snapshot
from cervical_imu_lab.services.video_trial_geometry import trial_start_geometry
from cervical_imu_lab.ui.processing_geometry import ProcessingGeometryControls


def reviewed_revision():
    value = revision()
    value["tracking"]["metadata"]["tracking_revision"]["inputs"] = {
        "manual_references": [
            {"frame_index": frame, "sensor_id": "S1", "endpoints_xy": [[12.5, 22.5], [32.5, 42.5]]}
            for frame in range(2500)
        ],
    }
    return rehash(value)


def revision(number=1, *, mode="forward_backward", video="b" * 64):
    value = dataset()
    value["video_identity"]["sha256"] = video
    value["initial_geometry"]["metadata"]["source_video_sha256"] = video
    value["tracking"]["metadata"]["source_video_sha256"] = video
    value["tracking"]["backend_id"] = "tapnext"
    value["tracking"]["metadata"]["tracking_revision"] = {
        "id": f"revision-{number}",
        "mode": mode,
        "created_utc": f"2026-09-{number:02d}T10:00:00+00:00",
    }
    return rehash(value)


def test_library_roundtrip_idempotent_and_cross_session(tmp_path):
    source = revision()
    original = deepcopy(source)
    library = TrackingLibrary(tmp_path)
    first = library.add(source)
    assert library.add(source) == first
    cold = TrackingLibrary(tmp_path)
    assert cold.load(source["dataset_sha256"], "b" * 64) == source == original
    assert len(list(tmp_path.glob("*.zip"))) == 1
    assert len(cold.list()[0]) == 1
    assert first["geometry"] == seed_snapshot(source)


def test_large_reviewed_revision_roundtrip_keeps_provenance_and_integrity_checks(tmp_path):
    import json

    source = reviewed_revision()
    original = deepcopy(source)
    library = TrackingLibrary(tmp_path)
    row = library.add(source)
    path = tmp_path / (row["dataset_sha256"] + ".json")
    before = path.read_bytes()
    assert 128 * 1024 < len(before) < 16 * 1024**2
    cold = TrackingLibrary(tmp_path)
    assert cold.list() == ([row], [])
    assert cold.load(source["dataset_sha256"], "b" * 64) == original == source
    assert cold.add(source) == row
    assert path.read_bytes() == before
    with pytest.raises(ValueError, match="another video"):
        cold.load(source["dataset_sha256"], "c" * 64)
    row["geometry"]["metadata"]["tracking_revision"]["inputs"]["manual_references"][0]["frame_index"] = 999
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="identity mismatch"):
        cold.load(source["dataset_sha256"], "b" * 64)


def test_descriptor_limit_accepts_exact_boundary_and_rejects_one_byte_over(tmp_path, monkeypatch):
    import cervical_imu_lab.services.tracking_library as module

    library = TrackingLibrary(tmp_path)
    row = library.add(revision())
    path = tmp_path / (row["dataset_sha256"] + ".json")
    size = path.stat().st_size
    monkeypatch.setattr(module, "MAX_DESCRIPTOR_BYTES", size)
    assert library.descriptor(row["dataset_sha256"]) == row
    # Still valid JSON, but now exceeds the byte bound.
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Oversized"):
        library.descriptor(row["dataset_sha256"])


def test_oversized_descriptor_write_rejected_before_archive_publication(tmp_path, monkeypatch):
    import cervical_imu_lab.services.tracking_library as module

    library = TrackingLibrary(tmp_path)
    library.add(revision())
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    monkeypatch.setattr(module, "MAX_DESCRIPTOR_BYTES", 100)
    def unexpected_archive_write(*args):
        pytest.fail("descriptor limit must be checked before writing an archive")
    monkeypatch.setattr(module, "save_shared_measurements", unexpected_archive_write)
    with pytest.raises(ValueError, match="Oversized"):
        library.add(revision(2))
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_both_modes_and_video_identity_guard(tmp_path):
    library = TrackingLibrary(tmp_path)
    for value in (revision(), revision(2, mode="forward_only")):
        library.add(value)
    rows, errors = library.list()
    assert not errors
    assert [r["mode"] for r in rows] == ["forward_only", "forward_backward"]
    with pytest.raises(ValueError, match="another video"):
        library.load(rows[0]["dataset_sha256"], "c" * 64)
    with pytest.raises(ValueError, match="identity"):
        library.load("../payload", "b" * 64)


def test_corrupted_descriptor_and_failed_write_not_published(tmp_path, monkeypatch):
    import cervical_imu_lab.services.tracking_library as module

    library = TrackingLibrary(tmp_path)
    source = revision()
    monkeypatch.setattr(
        module, "save_shared_measurements", lambda *_: (_ for _ in ()).throw(OSError("disk full"))
    )
    with pytest.raises(OSError, match="disk full"):
        library.add(source)
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    row = library.add(source)
    path = tmp_path / (row["dataset_sha256"] + ".json")
    path.write_text(path.read_text().replace("Forward", "BROKEN").replace("forward_backward", "forward_only"))
    assert library.list()[0] == []
    assert "identity mismatch" in library.list()[1][0]


def test_incomplete_legacy_mapping_retained_but_not_offered_as_compatible(tmp_path):
    source = revision()
    source["initial_geometry"]["metadata"].pop("investigator_reviewed")
    rehash(source)
    row = TrackingLibrary(tmp_path).add(source)
    assert row["geometry"] is None
    assert "Reviewed mapping" in row["unavailable_reason"]
    assert list(tmp_path.glob("*.zip"))


def test_draft_view_does_not_duplicate_or_modify_strict_library_revision(tmp_path):
    strict = revision()
    draft = deepcopy(strict)
    draft["draft_calculations"] = {"enabled": True, "inclusion_mask": []}
    rehash(draft)
    original = deepcopy(draft)
    library = TrackingLibrary(tmp_path)
    first = library.add(strict)
    assert library.add(draft) == first
    assert draft == original
    assert len(list(tmp_path.glob("*.zip"))) == 1


class Context(QObject):
    alignmentChanged = Signal()

    def __init__(self):
        super().__init__()
        self._video_path = Path("E1.MOV")
        self._video_sources = {"E1": "E1.MOV"}


def build_controls(qtbot, tmp_path, monkeypatch, registry=None, *, suspended=False):
    from cervical_imu_lab.video import trial_alignment

    monkeypatch.setattr(
        trial_alignment,
        "inspect_video",
        lambda path: {
            **revision(video=("c" if Path(path).stem == "E2" else "b") * 64)["video_identity"],
            "path": str(path),
        },
    )
    controls = ProcessingGeometryControls()
    qtbot.addWidget(controls)
    video = SimpleNamespace(
        allow_yellow_predictions=QCheckBox(),
        video_geometry_provider=lambda: (_ for _ in ()).throw(ValueError("edited mapping")),
    )
    controls.bind(GeometryAdapter(), video)
    context = Context()
    registry = registry or SharedVideoRegistry()
    controls.bind_tracking_library(context, registry, tmp_path, suspended=suspended)
    return controls, context, registry


def settle(qtbot, manager):
    qtbot.waitUntil(lambda: not manager._pending, timeout=20000)


def test_processing_loads_revision_with_large_manual_correction_history(qtbot, tmp_path, monkeypatch):
    source = reviewed_revision()
    TrackingLibrary(tmp_path).add(source)
    controls, context, registry = build_controls(qtbot, tmp_path, monkeypatch)
    manager = controls.tracking_library
    try:
        settle(qtbot, manager)
        controls.source.setCurrentIndex(1)
        assert manager.capture() == {"b" * 64: source["dataset_sha256"]}
        assert controls.request_datasets() == {source["dataset_sha256"]: source}
        assert controls.request_snapshot()["metadata"]["tracking_dataset_sha256"] == source["dataset_sha256"]
        assert registry.runs == {}
    finally:
        manager.shutdown()


def test_restore_gate_prevents_library_racing_saved_registry(qtbot, tmp_path, monkeypatch):
    first, newer = revision(), revision(2, mode="forward_only")
    library = TrackingLibrary(tmp_path)
    library.add(first)
    library.add(newer)
    controls, context, registry = build_controls(qtbot, tmp_path, monkeypatch, suspended=True)
    manager = controls.tracking_library
    try:
        manager.restore({"b" * 64: first["dataset_sha256"]})
        context.alignmentChanged.emit()
        manager.refresh()
        manager._resolve()
        manager._poll()
        assert not manager._pending and not manager._timer.isActive()
        assert registry.datasets == {}  # Saved adoption still has an empty owner.
        registry.register_dataset(first)  # Simulate exact saved registry installation.
        assert not manager._pending
        manager.set_suspended(False)
        settle(qtbot, manager)
        assert manager.capture()["b" * 64] == first["dataset_sha256"]
        assert controls.request_datasets() == {first["dataset_sha256"]: first}
        assert newer["dataset_sha256"] not in registry.datasets
    finally:
        manager.shutdown()


def test_latest_default_sticky_selection_and_frozen_mapping(qtbot, tmp_path, monkeypatch):
    library = TrackingLibrary(tmp_path)
    first, second = revision(), revision(2, mode="forward_only")
    library.add(first)
    library.add(second)
    controls, context, registry = build_controls(qtbot, tmp_path, monkeypatch)
    manager = controls.tracking_library
    try:
        settle(qtbot, manager)
        assert manager.capture() == {"b" * 64: second["dataset_sha256"]}
        assert controls.source.currentData() == "workbook"  # Availability does not switch geometry.
        controls.source.setCurrentIndex(1)
        controls.refresh(offer_draft=True)  # Mutable editor is invalid, frozen revision is still valid.
        assert controls.request_snapshot()["metadata"]["tracking_dataset_sha256"] == second["dataset_sha256"]
        assert controls.request_datasets() == {second["dataset_sha256"]: second}
        index = controls.tracking_results.findData(first["dataset_sha256"])
        manager.choose(index)
        settle(qtbot, manager)
        assert controls.request_datasets() == {first["dataset_sha256"]: first}
        third = revision(3)
        library.add(third)
        manager.refresh()
        settle(qtbot, manager)
        assert manager.capture()["b" * 64] == first["dataset_sha256"]
        assert len(registry.datasets) == 2
        assert registry.runs == {}  # Selection cannot bind/alter a historical RUN.
    finally:
        manager.shutdown()


def test_shutdown_detaches_loader_and_discards_late_callbacks(qtbot, tmp_path, monkeypatch):
    from threading import Event

    controls, _context, registry = build_controls(qtbot, tmp_path, monkeypatch)
    manager = controls.tracking_library
    settle(qtbot, manager)
    started, release = Event(), Event()
    accepted = []

    def load_data():
        started.set()
        release.wait(5)
        return "late result"

    manager._submit(("test", "pending"), load_data, accepted.append)
    future = manager._pending[("test", "pending")][0]
    try:
        assert started.wait(2)
        manager.shutdown()
        assert not manager._timer.isActive()
        assert manager.index not in registry._dataset_listeners
        assert not manager._pending
        manager.shutdown()  # Repeated teardown is safe.
        release.set()
        assert future.result(timeout=2) == "late result"
        manager._poll()
        assert accepted == []
        manager.index(revision())
        assert not manager._pending
    finally:
        release.set()
        manager.shutdown()


def test_per_experiment_choices_and_restore_missing_revision_fail_closed(qtbot, tmp_path, monkeypatch):
    library = TrackingLibrary(tmp_path)
    e1, e2 = revision(), revision(2, video="c" * 64)
    library.add(e1)
    library.add(e2)
    controls, context, registry = build_controls(qtbot, tmp_path, monkeypatch)
    manager = controls.tracking_library
    try:
        context._video_sources["E2"] = "E2.MOV"
        context._video_path = Path("E2.MOV")
        manager.refresh()
        settle(qtbot, manager)
        assert manager.active_video() == "c" * 64
        assert len(controls.request_datasets()) == 2
        saved = manager.capture()
        manager.restore(saved)
        settle(qtbot, manager)
        assert manager.capture() == saved
        manager.restore({"b" * 64: "f" * 64, "c" * 64: e2["dataset_sha256"]})
        settle(qtbot, manager)
        with pytest.raises(ValueError, match="unavailable or loading"):
            controls.request_datasets()
        assert manager.capture()["b" * 64] == "f" * 64  # Never replace an unavailable explicit choice.
    finally:
        manager.shutdown()


def test_session_registry_indexing_and_historical_binding_preserved(qtbot, tmp_path, monkeypatch):
    registry = SharedVideoRegistry()
    first, second = revision(), revision(2, mode="forward_only")
    registry.bind("old-run", "E1_1", first, frozen_alignment())
    original = registry.resolve("old-run", "E1_1")
    controls, context, registry = build_controls(qtbot, tmp_path, monkeypatch, registry)
    manager = controls.tracking_library
    try:
        registry.publish_dataset(second)
        settle(qtbot, manager)
        assert manager.capture()["b" * 64] == second["dataset_sha256"]
        assert registry.resolve("old-run", "E1_1") == original
        assert trial_start_geometry(manager.loaded[second["dataset_sha256"]], frozen_alignment())
    finally:
        manager.shutdown()


def test_restored_choice_waits_for_reindex_and_does_not_pick_latest(qtbot, tmp_path, monkeypatch):
    first, second = revision(), revision(2, mode="forward_only")
    registry = SharedVideoRegistry()
    registry.register_dataset(first)
    registry.register_dataset(second)
    controls, context, registry = build_controls(qtbot, tmp_path, monkeypatch, registry)
    manager = controls.tracking_library
    try:
        manager.restore({"b" * 64: first["dataset_sha256"]})
        settle(qtbot, manager)
        assert manager.capture() == {"b" * 64: first["dataset_sha256"]}
        assert controls.request_datasets() == {first["dataset_sha256"]: first}
        assert TrackingLibrary(tmp_path).load(first["dataset_sha256"], "b" * 64) == first
    finally:
        manager.shutdown()


def test_default_waits_for_catalog_not_just_old_session_dataset(qtbot, tmp_path, monkeypatch):
    registry = SharedVideoRegistry()
    first, newer = revision(), revision(2, mode="forward_only")
    registry.register_dataset(first)
    TrackingLibrary(tmp_path).add(newer)
    controls, context, registry = build_controls(qtbot, tmp_path, monkeypatch, registry)
    manager = controls.tracking_library
    try:
        settle(qtbot, manager)
        assert manager.capture()["b" * 64] == newer["dataset_sha256"]
        registry.restore(SharedVideoRegistry().to_dict())
        manager.restore(manager.capture())
        settle(qtbot, manager)
        assert newer["dataset_sha256"] in registry.datasets  # Portable save after switching sessions.
    finally:
        manager.shutdown()


def test_both_restored_histories_index_their_frozen_mapping(qtbot, tmp_path, monkeypatch):
    from dataclasses import replace

    import numpy as np

    from cervical_imu_lab.video.measurement_dataset import tracking_from_dataset

    first, second = revision(), revision(2, mode="forward_only")
    tracks = [
        replace(
            tracking_from_dataset(item),
            metadata={**item["tracking"]["metadata"], "shared_initial_geometry": item["initial_geometry"]},
        )
        for item in (first, second)
    ]
    tab = SimpleNamespace(
        _video_sha256="b" * 64,
        _video_path=Path("E1.MOV"),
        _timestamps=np.array([0.0, 0.1, 0.2, 0.3, 0.4]),
        _tracking_result=tracks[0],
        _tracking_results_by_backend={"tapnext": tracks[0]},
        _tapnext_result_revisions=tracks,
        _tapnext_mode_history={"forward_backward": [tracks[0]], "forward_only": [tracks[1]]},
    )
    controls, context, registry = build_controls(qtbot, tmp_path, monkeypatch)
    manager = controls.tracking_library
    try:
        manager.index_history(tab)
        settle(qtbot, manager)
        rows, errors = manager.library.list()
        assert not errors and len(rows) == 2
        selected = manager.loaded[manager.capture()["b" * 64]]
        assert selected["tracking"]["metadata"]["tracking_revision"]["mode"] == "forward_only"
        assert selected["initial_geometry"] == second["initial_geometry"]
    finally:
        manager.shutdown()


def test_changed_video_file_requires_new_identity(qtbot, tmp_path, monkeypatch):
    TrackingLibrary(tmp_path / "library").add(revision())
    controls, context, registry = build_controls(qtbot, tmp_path / "library", monkeypatch)
    manager = controls.tracking_library
    try:
        path = tmp_path / "E1.MOV"
        path.write_bytes(b"original")
        context._video_path = path
        context._video_sources = {"E1": str(path)}
        manager.refresh()
        settle(qtbot, manager)
        assert controls.request_datasets()
        path.write_bytes(b"changed source bytes")
        with pytest.raises(ValueError, match="Linked video changed"):
            controls.request_datasets()
    finally:
        manager.shutdown()


def test_new_run_quick_views_resolve_frozen_revision_without_editor_tracking(monkeypatch):
    from dataclasses import replace

    import numpy as np
    from test_shared_video_measurement_invariants import retained_run

    from cervical_imu_lab.ui.shared_video_controller import refresh_shared_measurements

    value = revision()
    run = replace(
        retained_run(),
        run_id="new-video-run",
        context={
            **retained_run().context,
            "processing_tracking_selections": {"b" * 64: value["dataset_sha256"]},
            "processing_video_datasets": {value["dataset_sha256"]: value},
        },
    )
    registry = SharedVideoRegistry()
    seen = {}
    tab = SimpleNamespace(
        shared_video_registry=registry,
        _tracking_result=None,
        _imu_run=run,
        trial_combo=SimpleNamespace(currentData=lambda: "E1_1"),
        backend_combo=SimpleNamespace(currentData=lambda: {"id": "tapnext"}),
        _imu_identity="exact-run-identity",
        _imu_branches={},
        _video_sha256="b" * 64,
        imu_estimator_selector=SimpleNamespace(checked_data=lambda: ["causal_vqf"]),
        shared_plots=SimpleNamespace(
            set_measurements=lambda dataset, records, **kw: seen.update(
                dataset=dataset, records=records, reason=kw["reason"]
            )
        ),
        _timestamps=np.array([]),
    )
    refresh_shared_measurements(tab)
    assert seen["dataset"] == value
    assert len(seen["records"]) == 1 and seen["records"][0]["available"]
    assert "frozen tracking revision" in seen["reason"]
    original = deepcopy(registry.resolve(run.run_id, "E1_1"))
    registry.publish_dataset(revision(2, mode="forward_only"))
    refresh_shared_measurements(tab)
    assert seen["dataset"] == value
    assert registry.resolve(run.run_id, "E1_1") == original


def test_processing_choice_full_session_roundtrip(shared_window, qtbot, tmp_path):  # noqa: F811
    from cervical_imu_lab.ui.session_bindings import capture_workspace, restore_workspace

    window, run, build = shared_window
    video = window.video_tracking_tab
    value = deepcopy(video._shared_dataset_cache)
    value["initial_geometry"].update(
        investigator_reviewed=True, profile={**value["tracking"]["profile"], "dimensions_verified": True}
    )
    value["tracking"]["metadata"]["tracking_revision"] = {
        "id": "portable-revision",
        "mode": "forward_only",
        "created_utc": "2026-09-18T10:00:00+00:00",
    }
    rehash(value)
    window.shared_video_registry.register_dataset(value)
    controls = window.algorithm_tab.geometry_controls
    manager = controls.tracking_library
    manager.refresh()
    settle(qtbot, manager)
    manager.restore({value["video_identity"]["sha256"]: value["dataset_sha256"]})
    settle(qtbot, manager)
    assert controls.request_datasets() == {value["dataset_sha256"]: value}
    original = deepcopy(run.context)
    snapshot = tmp_path / "portable-tracking-session"
    payload = capture_workspace(window, snapshot)
    target = build()
    target.algorithm_tab.geometry_controls.tracking_library.library = TrackingLibrary(
        tmp_path / "empty-destination-library"
    )
    restore_workspace(target, payload, snapshot)
    restored = target.algorithm_tab.geometry_controls.tracking_library
    settle(qtbot, restored)
    assert restored.capture() == manager.capture()
    assert target.algorithm_tab.geometry_controls.request_datasets() == {value["dataset_sha256"]: value}
    assert restored.library.load(value["dataset_sha256"], value["video_identity"]["sha256"]) == value
    assert run.context == original
