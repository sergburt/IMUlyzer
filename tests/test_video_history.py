"""Independent historical trajectories stay unloaded until exact selection."""

import json
from concurrent.futures import CancelledError
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_tracking_bundle import tracking_result

from cervical_imu_lab.persistence import video_history as history
from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.ui.model3d_sources import local_tracking_sources


def revision(number=1, mode="forward_only"):
    value = tracking_result()
    inputs = {"mode": mode, "video_sha256": "a" * 64}
    return replace(value, metadata={**value.metadata, "tracking_revision": {
        "id": f"r{number}", "created_utc": f"2026-09-20T01:{number:02d}:00Z", "mode": mode,
        "inputs": inputs, "inputs_sha256": hash_object(inputs),
    }})


def graph(count=3):
    values = [revision(number) for number in range(1, count + 1)]
    return {"current": values[-1], "by_backend": {"tapnext": values[-1]},
            "tapnext_revisions": values[:-1], "tapnext_mode_history": {"forward_only": values},
            "tapnext_selected_revisions": {"forward_only": f"r{count}"}}


def test_open_decodes_only_state_and_explicit_selection_preserves_every_array(tmp_path, monkeypatch):
    from dataclasses import fields

    original = graph(5)
    index = history.save_video_history(original, tmp_path / "video_tracking_history.json")
    actual_load = history.load_tracking_bundle
    calls = []
    def decode(*args, **kwargs):
        calls.append(1)
        return actual_load(*args, **kwargs)
    monkeypatch.setattr(history, "load_tracking_bundle", decode)
    loaded = history.load_video_history(index)
    assert len(calls) == 1
    descriptor = loaded["tapnext_revisions"][0]
    assert isinstance(descriptor, history.TrackingHistoryDescriptor)
    assert not hasattr(descriptor, "endpoints_xy")
    catalogue = loaded["_history_catalogue"]
    assert catalogue.state(descriptor.identity) == "unloaded"
    value = catalogue.resolve(descriptor)
    assert len(calls) == 2
    for field in fields(value):
        before = getattr(original["tapnext_revisions"][0], field.name)
        if isinstance(before, np.ndarray):
            np.testing.assert_array_equal(getattr(value, field.name), before)
    assert np.isnan(value.metadata["missing"])
    np.testing.assert_array_equal(value.metadata["tapnext_baseline_result"]["confidence"],
                                  original["tapnext_revisions"][0].metadata["tapnext_baseline_result"]["confidence"])
    assert catalogue.state(descriptor.identity) == "verified_evicted"
    assert not hasattr(catalogue, "_cache")  # No retained numerical history ownership.


def test_unvisited_carry_forward_is_byte_identical_without_decode(tmp_path, monkeypatch):
    index = history.save_video_history(graph(), tmp_path / "before" / "index.json")
    loaded = history.load_video_history(index)
    catalogue = loaded["_history_catalogue"]
    before = {key: (catalogue.root / item.receipt["artifact"]).read_bytes()
              for key, item in catalogue.descriptors.items()}
    def forbidden(*args, **kwargs):
        raise AssertionError("carry-forward must not decode historical arrays")
    monkeypatch.setattr(history, "load_tracking_bundle", forbidden)
    target = history.save_video_history(loaded, tmp_path / "after" / "index.json", previous=catalogue)
    for key, descriptor in catalogue.descriptors.items():
        assert (target.parent / descriptor.receipt["artifact"]).read_bytes() == before[key]
        assert (catalogue.root / descriptor.receipt["artifact"]).read_bytes() == before[key]


def test_source_listing_does_not_decode_and_sorts_dates_without_mode_priority(tmp_path, monkeypatch):
    values = graph(2)
    older = revision(1, "forward_backward")
    values["tapnext_mode_history"]["forward_backward"] = [older]
    values["tapnext_mode_history"]["forward_only"] = [revision(2)]
    values["tapnext_revisions"] = [older]
    loaded = history.load_video_history(history.save_video_history(values, tmp_path / "index.json"))
    def forbidden(*args, **kwargs):
        raise AssertionError("listing must not decode trajectories")
    monkeypatch.setattr(history, "load_tracking_bundle", forbidden)
    tab = SimpleNamespace(_video_sha256="a" * 64, _timestamps=np.array([0., .1]),
                          _tapnext_mode_history=loaded["tapnext_mode_history"])
    rows = local_tracking_sources(tab)
    assert [row[2].metadata["tracking_revision"]["id"] for row in rows] == ["r2", "r1"]
    assert all("unloaded / unverified" in row[1] for row in rows)


def test_missing_and_changed_exact_revision_never_substitute(tmp_path):
    loaded = history.load_video_history(history.save_video_history(graph(), tmp_path / "index.json"))
    catalogue = loaded["_history_catalogue"]
    descriptor = loaded["tapnext_revisions"][0]
    path = catalogue.root / descriptor.receipt["artifact"]
    original = path.read_bytes()
    path.unlink()
    with pytest.raises(history.HistoryMissingInput):
        catalogue.resolve(descriptor)
    assert catalogue.state(descriptor.identity) == "missing"
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(history.HistoryIntegrityError):
        catalogue.resolve(descriptor)
    assert catalogue.state(descriptor.identity) == "invalid"


def test_same_revision_changed_optional_diagnostics_cannot_overwrite_saved_history(tmp_path):
    path = history.save_video_history(graph(), tmp_path / "before" / "index.json")
    loaded = history.load_video_history(path)
    original = revision(1)
    changed = replace(original, metadata={**original.metadata, "additional_diagnostic": [1, 2, 3]})
    assert history.tracking_result_sha256(original) == history.tracking_result_sha256(changed)
    loaded["tapnext_revisions"] = [changed]
    with pytest.raises(history.HistoryIntegrityError, match="changed saved content"):
        history.save_video_history(loaded, tmp_path / "after" / "index.json",
                                   previous=loaded["_history_catalogue"])
    assert not (tmp_path / "after" / "index.json").exists()


def test_cancelled_selection_not_classified_as_corrupt(tmp_path):
    loaded = history.load_video_history(history.save_video_history(graph(), tmp_path / "index.json"))
    catalogue = loaded["_history_catalogue"]
    descriptor = loaded["tapnext_revisions"][0]
    def cancelled():
        raise CancelledError("cancelled")
    catalogue._checkpoint = cancelled
    with pytest.raises(CancelledError):
        catalogue.resolve(descriptor)
    assert catalogue.state(descriptor.identity) == "cancelled"


def test_duplicate_index_identity_rejected(tmp_path):
    index = history.save_video_history(graph(), tmp_path / "index.json")
    data = json.loads(index.read_bytes())
    data["entries"].append(data["entries"][0])
    index.write_text(json.dumps(data))
    with pytest.raises(history.HistoryIntegrityError, match="Duplicate tracking revision"):
        history.load_video_history(index)


def test_returned_optional_diagnostic_mutation_cannot_contaminate_next_resolution(tmp_path):
    loaded = history.load_video_history(history.save_video_history(graph(), tmp_path / "index.json"))
    catalogue = loaded["_history_catalogue"]
    descriptor = loaded["tapnext_revisions"][0]
    first = catalogue.resolve(descriptor)
    first.metadata["tapnext_baseline_result"]["confidence"].setflags(write=True)
    first.metadata["tapnext_baseline_result"]["confidence"][0] = 9
    second = catalogue.resolve(descriptor)
    assert second.metadata["tapnext_baseline_result"]["confidence"][0] != 9


def test_legacy_zip_reader_remains_supported(tmp_path):
    from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle
    from cervical_imu_lab.ui.session_video import load_video_results

    save_tracking_bundle(graph(), tmp_path / "legacy.zip")
    value = load_video_results({"schema": "cervical_imu_lab.session_video.v1",
                                "tracking_bundle": "legacy.zip"}, tmp_path)
    assert not isinstance(value["tapnext_revisions"][0], history.TrackingHistoryDescriptor)
    np.testing.assert_array_equal(value["current"].valid, graph()["current"].valid)


def test_exact_ui_resolution_checks_movie_timestamps_before_install(tmp_path, monkeypatch):
    from cervical_imu_lab.ui import video_history_loading as ui

    loaded = history.load_video_history(history.save_video_history(graph(), tmp_path / "index.json"))
    value = loaded["tapnext_revisions"][0]
    tab = SimpleNamespace(_session_tracking_catalogue=loaded["_history_catalogue"],
                          _video_sha256="a" * 64, _timestamps=np.array([0., .1]))
    monkeypatch.setattr(ui, "_resolve_in_worker", lambda _tab, _value, resolve: resolve())
    assert ui.resolve_tracking(tab, value).metadata["tracking_revision"]["id"] == "r1"
    tab._timestamps = np.array([0., .2])
    with pytest.raises(ValueError, match="timestamps differ"):
        ui.resolve_tracking(tab, value)
    tab._video_sha256 = "b" * 64
    with pytest.raises(ValueError, match="another"):
        ui.resolve_tracking(tab, value)


def test_ui_resolution_captures_source_binding_before_worker_dispatch(tmp_path, monkeypatch):
    from cervical_imu_lab.ui import video_history_loading as ui

    loaded = history.load_video_history(history.save_video_history(graph(), tmp_path / "index.json"))
    value = loaded["tapnext_revisions"][0]
    tab = SimpleNamespace(_session_tracking_catalogue=loaded["_history_catalogue"],
                          _video_sha256="a" * 64, _timestamps=np.array([0., .1]))
    def dispatch(_tab, _value, resolve):
        tab._timestamps[:] = [0., .2]
        tab._video_sha256 = "b" * 64
        return resolve()
    monkeypatch.setattr(ui, "_resolve_in_worker", dispatch)
    assert ui.resolve_tracking(tab, value).metadata["tracking_revision"]["id"] == "r1"


def test_standalone_tracking_worker_has_verification_scope(qtbot):
    from PySide6.QtWidgets import QWidget

    from cervical_imu_lab.services.session_verification import _scope
    from cervical_imu_lab.ui.video_history_loading import _resolve_in_worker

    tab = QWidget()
    qtbot.addWidget(tab)
    assert _resolve_in_worker(tab, SimpleNamespace(identity="scope-test"),
                              lambda: _scope.get() is not None)
    assert _scope.get() is None
    assert tab._session_restoring is False


def test_model3d_resolves_only_selected_descriptor_without_changing_video(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.ui.model3d_workspace import Model3DWorkspace
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench

    loaded = history.load_video_history(history.save_video_history(graph(), tmp_path / "index.json"))
    video = VideoTrackingWorkbench(repo_root=tmp_path)
    qtbot.addWidget(video)
    video._video_sha256 = "a" * 64
    video._timestamps = np.array([0., .1])
    video._tapnext_mode_history = loaded["tapnext_mode_history"]
    video._session_tracking_catalogue = loaded["_history_catalogue"]
    calls = []
    actual = video._session_tracking_catalogue.resolve
    def resolve(value):
        calls.append(value.identity)
        return actual(value)
    monkeypatch.setattr(video._session_tracking_catalogue, "resolve", resolve)
    panel = Model3DWorkspace(video)
    qtbot.addWidget(panel)
    try:
        assert panel.selected_revision_id() == "r3"
        assert panel.selected_tracking_result().metadata["tracking_revision"]["id"] == "r3"
        assert calls == ["revision:r3"]
        assert video._tracking_result is None
        panel.refresh_sources()
        assert calls == ["revision:r3"]
        panel.revision_combo.setCurrentIndex(1)
        assert panel.selected_tracking_result().metadata["tracking_revision"]["id"] == "r2"
        assert calls == ["revision:r3", "revision:r2"]
        assert video._tracking_result is None
    finally:
        panel.shutdown()
        video.shutdown()


def test_model3d_cancelled_selection_can_retry_same_revision(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.ui.model3d_workspace import Model3DWorkspace
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench

    loaded = history.load_video_history(history.save_video_history(graph(), tmp_path / "index.json"))
    tab = VideoTrackingWorkbench(repo_root=tmp_path)
    qtbot.addWidget(tab)
    tab._video_sha256 = "a" * 64
    tab._timestamps = np.array([0., .1])
    tab._tapnext_mode_history = loaded["tapnext_mode_history"]
    tab._session_tracking_catalogue = loaded["_history_catalogue"]
    panel = Model3DWorkspace(tab)
    qtbot.addWidget(panel)
    actual = tab._session_tracking_catalogue.resolve
    def cancelled(value):
        raise CancelledError("cancelled")
    panel._resolved_history_result = None
    monkeypatch.setattr(tab._session_tracking_catalogue, "resolve", cancelled)
    try:
        assert panel.selected_tracking_result() is None
        monkeypatch.setattr(tab._session_tracking_catalogue, "resolve", actual)
        assert panel.selected_tracking_result().metadata["tracking_revision"]["id"] == "r3"
    finally:
        panel.shutdown()
        tab.shutdown()


@pytest.mark.parametrize("change", [
    lambda row: row.update(receipt=None),
    lambda row: row["facts"].update(mode=[]),
    lambda row: row["facts"].update(sensor_ids=["S1", "S1"]),
    lambda row: row["facts"].update(first_s=100),
    lambda row: row["facts"].update(frame_count=100),
    lambda row: row["facts"]["revision"].update(id=[]),
])
def test_malformed_small_descriptor_fails_before_numerical_decode(tmp_path, change):
    index = history.save_video_history(graph(), tmp_path / "index.json")
    row = json.loads(index.read_bytes())["entries"][0]
    change(row)
    with pytest.raises(history.HistoryIntegrityError):
        history.TrackingHistoryDescriptor.from_dict(row, tmp_path)


def test_video_activation_installs_exact_arrays_and_missing_selection_clears_not_substitutes(
    qtbot, tmp_path, monkeypatch,
):
    from cervical_imu_lab.ui import video_tracking_history as ui
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench

    loaded = history.load_video_history(history.save_video_history(graph(), tmp_path / "index.json"))
    tab = VideoTrackingWorkbench(repo_root=tmp_path)
    qtbot.addWidget(tab)
    tab._video_sha256 = "a" * 64
    tab._timestamps = np.array([0., .1])
    tab._tapnext_mode_history = loaded["tapnext_mode_history"]
    tab._session_tracking_catalogue = loaded["_history_catalogue"]
    tab._tapnext_selected_revisions = {"forward_only": "r1"}
    tab.backend_combo.blockSignals(True)
    tab.backend_combo.setCurrentIndex(next(i for i in range(tab.backend_combo.count())
                                          if tab.backend_combo.itemData(i).get("id") == "tapnext"))
    tab.backend_combo.blockSignals(False)
    tab.correction_mode_combo.blockSignals(True)
    tab.correction_mode_combo.setCurrentIndex(tab.correction_mode_combo.findData("forward_only"))
    tab.correction_mode_combo.blockSignals(False)
    for name in ("_refresh_quality_plot", "show_frame", "_refresh_comparison", "_update_action_state"):
        monkeypatch.setattr(tab, name, lambda *args: None)
    try:
        ui.activate(tab)
        assert tab._tracking_result.metadata["tracking_revision"]["id"] == "r1"
        target = loaded["tapnext_mode_history"]["forward_only"][1]
        (tmp_path / target.receipt["artifact"]).unlink()
        tab._tapnext_selected_revisions["forward_only"] = "r2"
        ui.activate(tab)
        assert tab._tracking_result is None
        assert "unavailable" in tab.tracking_status.text()
        assert tab._tapnext_selected_revisions["forward_only"] == "r2"
    finally:
        tab.shutdown()


def test_real_indexed_video_relocation_retains_backing_after_scratch_cleanup(qtbot, tmp_path):
    import shutil

    from test_video_workbench import _matched_tracking_tab

    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.session_video import capture_video, load_video_results, relocate_video
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench

    source, _edges, trial = _matched_tracking_tab(qtbot, tmp_path)
    # Actual captured trajectory, not a fabricated movie/frame pairing.
    source._tapnext_result_revisions = [source._tracking_result]
    root = tmp_path / "snapshot"
    payload = capture_video(source, root)
    original_annotation = (root / "video_annotation.json").read_bytes()
    copied_movie = tmp_path / "relocated.mp4"
    shutil.copy2(source.video_path, copied_movie)
    target = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter(), (trial,))
    qtbot.addWidget(target)
    try:
        assert payload["tracking_bundle"] == "video_tracking_history.json"
        assert relocate_video(target, payload, root, copied_movie) == []
        descriptor = target._tapnext_result_revisions[0]
        assert target._session_tracking_catalogue.root == root.resolve()
        recovered = target._session_tracking_catalogue.resolve(descriptor)
        np.testing.assert_array_equal(recovered.endpoints_xy, source._tracking_result.endpoints_xy)
        assert (root / "video_annotation.json").read_bytes() == original_annotation
        resave_root = tmp_path / "resaved"
        resaved = capture_video(target, resave_root)
        reopened = load_video_results(resaved, resave_root)
        second_descriptor = reopened["tapnext_revisions"][0]
        assert (root / descriptor.receipt["artifact"]).read_bytes() == (
            resave_root / second_descriptor.receipt["artifact"]).read_bytes()
    finally:
        source.shutdown()
        target.shutdown()


def test_relocated_legacy_tracking_inputs_keep_the_original_receipt():
    from cervical_imu_lab.ui.video_tracking_history import revision_matches

    old = {"schema": "tapnext_tracking_inputs.v1", "model": {
        "checkpoint_path": "old.ckpt", "validated": True, "checkpoint_file_stamp": [42, 100],
        "checkpoint_sha256": "a" * 64, "model_options": {"resolution": 256}}}
    receipt = {"inputs": old, "inputs_sha256": hash_object(old)}
    current = {"schema": "tapnext_tracking_inputs.v2", "model": {
        "checkpoint_sha256": "a" * 64, "model_options": {"resolution": 256}, "worker_sha256": "b" * 64}}
    assert revision_matches(receipt, current)
    current["model"]["model_options"] = {"resolution": 512}
    assert not revision_matches(receipt, current)
    assert hash_object(receipt["inputs"]) == receipt["inputs_sha256"]
