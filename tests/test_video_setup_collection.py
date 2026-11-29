import json
from copy import deepcopy

import numpy as np
import pytest

from test_video_processing_handoff import mapped_tab  # noqa: F401
from test_video_source_sessions import add_correction
from test_video_workbench import _configure_profile, _map_edges, _synthetic_video, _GeometryRecordingAdapter
from test_model3d_model_library import load_models

from cervical_imu_lab.services.shared_video_registry import identity
from cervical_imu_lab.ui.model3d_workspace import Model3DWorkspace
from cervical_imu_lab.ui.video_setup import load_video_setup
from cervical_imu_lab.ui.video_setup_collection import save_collection, COLLECTION_SCHEMA
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench
from cervical_imu_lab.ui.session_video import capture_video, restore_video


@pytest.mark.parametrize("reject", [False, True])
def test_collection_entry_uses_saved_trial_before_timing_check(mapped_tab, monkeypatch, reject):
    from PySide6.QtCore import QSignalBlocker
    from cervical_imu_lab.ui import video_setup_collection as collection

    tab = mapped_tab
    before = tab.trial_combo.currentIndex()
    with QSignalBlocker(tab.trial_combo):
        tab.trial_combo.addItem("E1_2", "E1_2")
    entry = {"trial_id": "E1_2", "video_identity": {"sha256": tab._video_sha256}}

    def validate(*args, **kwargs):
        assert tab.trial_combo.currentData() == "E1_2"
        if reject:
            raise ValueError("invalid setup")
        return {"timing_restored": True}

    monkeypatch.setattr(collection, "load_video_setup", validate)
    if reject:
        with pytest.raises(ValueError, match="invalid setup"):
            collection.apply_entry(tab, entry, "unused.videosetup.json")
        assert tab.trial_combo.currentIndex() == before
    else:
        assert collection.apply_entry(tab, entry, "unused.videosetup.json")["timing_restored"]
        assert tab.trial_combo.currentData() == "E1_2"


def test_unconfigured_cad_setup_clears_previous_mesh_and_centre(mapped_tab, tmp_path, qtbot):
    tab = mapped_tab
    workspace = Model3DWorkspace(tab)
    qtbot.addWidget(workspace)
    empty_controls = deepcopy(workspace.alignment_panel.state())
    load_models(workspace.alignment_controller, tmp_path)
    assert workspace.alignment_controller.models
    assert workspace.alignment_panel.state()["sensor_center_mm"] is not None
    path = save_collection(tab, tmp_path / "unconfigured-cad")
    payload = json.loads(path.read_text(encoding="utf-8"))
    model = payload["sources"][tab._video_sha256]["model3d_setup"]
    model["library"] = None
    model["state"]["model_alignment"] = {"controls": empty_controls, "cad_sensor_centres": {}}
    payload["setup_sha256"] = identity({k: v for k, v in payload.items() if k != "setup_sha256"})
    path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        load_video_setup(tab, path)
        controller = workspace.alignment_controller
        assert controller.models == {} and controller.assignments == {}
        assert controller.selected_model is None
        assert controller._mesh is None and controller._centre is None
        controls = workspace.alignment_panel.state()
        for field in ("projection_plane", "cad_edge_vertex_indices", "mapped_model_edge_mm", "sensor_center_mm"):
            assert controls[field] == empty_controls[field]
        assert tab._tracking_result is None and tab._model3d_bundle is None
    finally:
        workspace.shutdown()


def test_retained_unconfigured_cad_does_not_inherit_previous_source(mapped_tab, tmp_path, qtbot):
    tab = mapped_tab
    workspace = Model3DWorkspace(tab)
    qtbot.addWidget(workspace)
    original = tab.video_path
    expected = deepcopy(workspace.alignment_panel.state())
    second = tmp_path / "E2.mp4"
    _synthetic_video(second, frames=19)
    try:
        assert tab.open_video(second)
        load_models(workspace.alignment_controller, tmp_path)
        workspace.alignment_panel.rotation_spin.setValue(13)
        assert workspace.alignment_panel.state()["sensor_center_mm"] is not None
        saved_models = set(workspace.alignment_controller.models)
        assert tab.open_video(original)
        controller = workspace.alignment_controller
        assert controller.models == {} and controller.assignments == {}
        assert controller._mesh is None and controller._centre is None
        actual = workspace.alignment_panel.state()
        for field in ("sensor_center_mm", "mesh_identity", "rotation_offset_deg",
                      "projection_plane", "cad_edge_vertex_indices"):
            assert actual[field] == expected[field]
        assert tab._model3d_bundle is None
        assert tab.open_video(second)
        assert set(controller.models) == saved_models
        controller.refresh()
        assert workspace.alignment_panel.state()["sensor_center_mm"] is not None, {
            "selected": controller.selected_model,
            "centres": {k: v["state"]["sensor_center_mm"] for k,v in controller.models.items()},
            "updating": controller._updating,
        }
        assert workspace.alignment_panel.rotation_spin.value() == 13
    finally:
        workspace.shutdown()


def test_all_series_video_and_cad_setup_roundtrip_without_results(mapped_tab, tmp_path, qtbot, monkeypatch):
    tab = mapped_tab
    w = Model3DWorkspace(tab)
    qtbot.addWidget(w)
    original = tab.video_path
    first_digest = tab._video_sha256
    correction = add_correction(tab)
    keys = load_models(w.alignment_controller, tmp_path)
    w.alignment_controller.assignments = {f"S{i}": keys[i % 2] for i in range(1, 9)}
    w.alignment_panel.rotation_spin.setValue(12)
    w.alignment_panel.offset_spin.setValue(3)
    tab.show_holder_contours.setChecked(False)
    first_state = deepcopy(w.alignment_panel.state())
    first_edges = deepcopy(tab.session_payload()["holder_edges"])
    second = tmp_path / "E2.mp4"
    edges = _synthetic_video(second, frames=19)
    assert tab.open_video(second)
    _configure_profile(tab)
    _map_edges(tab, edges)
    tab.roi_padding_spin.setValue(37)
    w.alignment_panel.rotation_spin.setValue(-23)
    w.alignment_panel.offset_spin.setValue(5)
    second_state = deepcopy(w.alignment_panel.state())
    second_digest = tab._video_sha256
    # Saving a setup must never call the full result/session serializer.
    monkeypatch.setattr(tab, "save_session", lambda *_: pytest.fail("Saved numerical results"))
    path = save_collection(tab, tmp_path / "all")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema"] == COLLECTION_SCHEMA
    assert set(payload["sources"]) == {first_digest, second_digest}
    text = path.read_text(encoding="utf-8")
    for forbidden in ("tracking_bundle", "paired_ab", "bundle_manifest", "pose_series_sha256",
                      "neutral_reference_analysis", "confirmed_sha256", "tracking_revision_id"):
        assert forbidden not in text
    assert len(list(tmp_path.glob("all*"))) == 1
    restored = VideoTrackingWorkbench(tmp_path, _GeometryRecordingAdapter(), tab._trials)
    qtbot.addWidget(restored)
    rw = Model3DWorkspace(restored)
    qtbot.addWidget(rw)
    try:
        assert load_video_setup(restored, path)["source_count"] == 2
        assert restored.video_path == second
        assert restored.roi_padding_spin.value() == 37
        for field in ("projection_plane", "cad_edge_vertex_indices", "rotation_offset_deg", "forward_back_offset_mm"):
            assert rw.alignment_panel.state()[field] == second_state[field]
        assert rw.alignment_controller._confirmed is None
        assert restored._tracking_result is None and restored._model3d_bundle is None
        assert restored.open_video(original)
        assert restored.session_payload()["holder_edges"] == first_edges
        assert restored._corrections[4]["S1"] == correction
        assert not restored.show_holder_contours.isChecked()
        for field in ("projection_plane", "cad_edge_vertex_indices", "rotation_offset_deg", "forward_back_offset_mm"):
            assert rw.alignment_panel.state()[field] == first_state[field]
        assert rw.alignment_controller.assignments == w.alignment_controller.assignments
        for key in keys:
            np.testing.assert_array_equal(rw.alignment_controller.models[key]["mesh"].vertices_mm,
                                          w.alignment_controller.models[key]["mesh"].vertices_mm)
        assert restored.open_video(second)
        assert rw.alignment_panel.rotation_spin.value() == -23
        assert restored._tracking_result is None and restored._model3d_bundle is None
    finally:
        rw.shutdown()
        restored.shutdown()
        w.shutdown()


def test_unvisited_imported_setups_resave_and_tampering_rejected(mapped_tab, tmp_path, qtbot):
    tab = mapped_tab
    e1 = tab.video_path
    original_digest = tab._video_sha256
    add_correction(tab)
    e2 = tmp_path / "E2.mp4"
    _synthetic_video(e2, frames=19)
    assert tab.open_video(e2)
    path = save_collection(tab, tmp_path / "all")
    other = VideoTrackingWorkbench(tmp_path, _GeometryRecordingAdapter(), tab._trials)
    qtbot.addWidget(other)
    try:
        load_video_setup(other, path)
        assert original_digest in other._pending_video_setups
        again = save_collection(other, tmp_path / "again")
        assert len(json.loads(again.read_text())["sources"]) == 2
        snapshot = tmp_path / "full-session"
        saved_session = capture_video(other, snapshot)
        other._pending_video_setups = {}
        assert restore_video(other, saved_session, snapshot) == []
        assert original_digest in other._pending_video_setups
        bad = json.loads(path.read_text())
        bad["sources"][original_digest]["state"]["holder_profile"]["edge_height_mm"] = 99
        path.write_text(json.dumps(bad))
        before = deepcopy(other.session_payload())
        with pytest.raises(ValueError, match="identity mismatch"):
            load_video_setup(other, path)
        assert other.session_payload() == before
        # A separately checksummed malformed setup must also be rejected before mutation.
        bad["sources"][original_digest]["state"]["tracking_result"] = {}
        bad["setup_sha256"] = identity({k: v for k, v in bad.items() if k != "setup_sha256"})
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="calculated results"):
            load_video_setup(other, path)
        assert other.video_path != e1
    finally:
        other.shutdown()


def test_collection_refuses_other_video_without_changing_setup(mapped_tab, tmp_path):
    tab = mapped_tab
    path = save_collection(tab, tmp_path / "one")
    other = tmp_path / "unrelated.mp4"
    _synthetic_video(other, frames=21)
    assert tab.open_video(other)
    assert tab._video_sha256 != json.loads(path.read_text())["active_video_sha256"]
    before = deepcopy(tab.session_payload())
    with pytest.raises(ValueError, match="matching videos"):
        load_video_setup(tab, path)
    assert tab.session_payload() == before
    assert not getattr(tab, "_pending_video_setups", {})
