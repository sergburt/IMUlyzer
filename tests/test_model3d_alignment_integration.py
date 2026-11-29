"""Frozen model-alignment inputs and confirmation boundaries at the workspace UI."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_model3d_sources import result
from test_model3d_workspace import workspace as workspace_base  # noqa: F401

from cervical_imu_lab.ui.model3d_alignment_binding import first_mapping_reference
from cervical_imu_lab.video.measurement_dataset import json_safe


def mapped_result(revision="mapped", *, mapping_frame=0):
    base = result(revision)
    profile = replace(base.profile, reference_edge_length_px=12.0)
    inputs = {
        "video_sha256": "a" * 64,
        "reference_frame": mapping_frame,
        "sensor_center_offset_applied": True,
        "profile": {
            "edge_height_mm": 12.0,
            "center_offset_parallel_mm": 0.0,
            "center_offset_normal_mm": 0.0,
            "facing_sign": 1,
            "reference_edge_length_px": 12.0,
            "dimensions_verified": True,
            "common_reference_edge": {
                "frame_index": mapping_frame,
                "timestamp_s": mapping_frame / 10,
                "video_sha256": "a" * 64,
                "endpoints_xy": [[0.0, 0.0], [0.0, 12.0]],
            },
        },
        "initial_edges": {"S1": {"lower_xy": [8.0, 5.0], "upper_xy": [8.0, 17.0]}},
    }
    return replace(
        base,
        profile=profile,
        metadata={"tracking_revision": {"id": revision, "mode": "forward_backward", "inputs": inputs}},
    )


@pytest.fixture
def aligned_workspace(workspace_base, monkeypatch):  # noqa: F811
    workspace = workspace_base
    video = workspace.video
    frozen = mapped_result()
    video._tapnext_mode_history = {"forward_backward": [frozen]}
    video._tracking_result = frozen
    workspace._selected_hash = None
    workspace._selected_revision = None
    mesh = SimpleNamespace(
        vertices_mm=np.array([[0.0, 0.0, 0.0], [0.0, 12.0, 0.0], [5.0, 0.0, 0.0], [5.0, 12.0, 0.0]]),
        faces=np.array([[0, 1, 2], [1, 2, 3]], dtype=int),
        mesh_sha256="d" * 64,
    )
    asset = SimpleNamespace(
        source_sha256="c" * 64,
        source_path="Holder.STEP",
        units="mm",
        landmarks=(SimpleNamespace(reviewed=True, role="imu_sensing_center", point_mm=(2.0, 6.0, 1.0)),),
    )
    video._model3d_preview_asset = asset
    video._model3d_preview_mesh = mesh
    monkeypatch.setattr(
        workspace.viewer,
        "cad_registration_payload",
        lambda: {
            "step_sha256": asset.source_sha256,
            "step_path": asset.source_path,
            "units": "mm",
            "review_state": "unreviewed",
        },
    )
    workspace.refresh_sources()
    controller = workspace.alignment_controller
    controller.refresh()
    picker = workspace.alignment_panel.edge_picker
    picker.selected_edge = (0, 1)
    picker.edgeSelected.emit((0, 1))
    workspace.show_frame(0)
    assert workspace.alignment_panel.confirm_button.isEnabled()
    return workspace


def test_first_mapping_uses_frozen_revision_and_may_precede_tracking():
    tracking = mapped_result()
    identity, mapped = first_mapping_reference(tracking, "a" * 64, [0.0, 0.1, 0.2, 0.3])
    assert identity["frame_index"] == 0
    assert 0 not in tracking.frame_indices
    assert identity["mm_per_px"] == 1
    np.testing.assert_array_equal(mapped["S1"][1], [8.0, 11.0])


def test_set_cad_centre_unblocks_and_persists_without_altering_tracking(aligned_workspace):
    from cervical_imu_lab.ui.cad_sensor_centre import load_landmark

    workspace = aligned_workspace
    controller = workspace.alignment_controller
    original = workspace.selected_tracking_result()
    original_identity = original.metadata["tracking_revision"]["id"]
    workspace.video._model3d_preview_asset.landmarks = ()
    controller._centre = None
    controller._reviewed_landmarks.clear()
    controller.refresh()
    assert not workspace.alignment_panel.confirm_button.isEnabled()
    assert workspace.alignment_panel.sensor_centre_button.isEnabled()
    controller.set_sensor_centre([1.0, 2.0, 3.0])
    assert workspace.alignment_panel.confirm_button.isEnabled()
    assert controller.registration_payload()["review_state"] == "unreviewed"
    assert workspace.selected_tracking_result() is original
    assert original.metadata["tracking_revision"]["id"] == original_identity
    np.testing.assert_array_equal(controller._centre, [1, 2, 3])
    assert load_landmark(workspace.video.repo_root, "c" * 64)["point_mm"] == [1, 2, 3]
    saved = deepcopy(controller.session_state())
    # Simulate loading a portable session on a machine without the local default.
    (workspace.video.repo_root / "CAD Landmarks" / ("c" * 64 + ".json")).unlink()
    controller._centre_records.clear()
    controller._reviewed_landmarks.clear()
    controller._centre = None
    controller._mesh_signature = None
    controller.restore_state(saved)
    np.testing.assert_array_equal(controller._centre, [1, 2, 3])
    assert workspace.alignment_panel.confirm_button.isEnabled()


def test_cad_centre_reused_after_revision_switch_and_fresh_lookup(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    controller = workspace.alignment_controller
    controller.set_sensor_centre([4, 5, 6])
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: None)
    controller.confirm()
    assert controller.registration_payload()["review_state"] == "reviewed"
    controller.set_sensor_centre([7, 8, 9])
    assert controller.registration_payload()["review_state"] == "unreviewed"
    # The new source-independent default overrides the mesh's older landmark,
    # but still requires new contour confirmation for the other revision.
    new_tracking = mapped_result("another-revision")
    monkeypatch.setattr(workspace, "selected_tracking_result", lambda: new_tracking)
    controller._centre_records.clear()
    controller._landmark_lookups.clear()
    controller._reviewed_landmarks.clear()
    controller._centre = None
    controller.refresh()
    np.testing.assert_array_equal(controller._centre, [7, 8, 9])
    assert controller.panel.state()["reference_identity"]["tracking_revision_id"] == "another-revision"


def test_cad_centre_dialog_cancel_has_no_effect(aligned_workspace, monkeypatch):
    from cervical_imu_lab.ui import model3d_alignment_controller as module

    controller = aligned_workspace.alignment_controller
    before = deepcopy(controller.session_state())

    class Cancelled:
        def __init__(self, *args, **kwargs):
            pass

        def exec(self):
            return module.QDialog.DialogCode.Rejected

        def deleteLater(self):
            pass

    monkeypatch.setattr(module, "CadSensorCentreDialog", Cancelled)
    aligned_workspace.alignment_panel.sensor_centre_button.click()
    assert controller.session_state() == before
    assert not (aligned_workspace.video.repo_root / "CAD Landmarks").exists()


def test_setup_ignores_live_video_mapping_and_geometry_edits(aligned_workspace):
    panel = aligned_workspace
    controller = panel.alignment_controller
    before = deepcopy(controller.session_state())
    panel.video._annotation_frame_index = 3
    panel.video._frame_index = 3
    panel.video.canvas.set_edge("S1", [1.0, 1.0], [2.0, 2.0], emit=False)
    controller.refresh()
    controller.seek_reference()
    assert panel._frame_index == 0
    assert controller.session_state() == before
    np.testing.assert_array_equal(controller._mapped["S1"][1], [8.0, 11.0])


def test_confirm_starts_once_and_busy_prevents_duplicate(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    starts = []

    def start():
        starts.append(workspace.alignment_controller.registration_payload())
        workspace.video._active_model3d_worker = SimpleNamespace()

    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", start)
    try:
        workspace.alignment_panel.confirm_button.click()
        workspace.alignment_panel.confirm_button.click()
        assert len(starts) == 1
        assert starts[0]["review_state"] == "reviewed"
        assert starts[0]["model_alignment"]["reference_identity"]["frame_index"] == 0
        assert not workspace.alignment_panel.confirm_button.isEnabled()
    finally:
        workspace.video._active_model3d_worker = None


def test_confirm_first_seeks_mapping_frame_without_starting(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    starts = []
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: starts.append(True))
    workspace.show_frame(2)
    workspace.alignment_controller.confirm()
    assert workspace._frame_index == 0
    assert starts == []
    workspace.alignment_controller.confirm()
    assert starts == [True]


def test_contour_visibility_is_display_only(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    controller = workspace.alignment_controller
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: None)
    controller.confirm()
    confirmed = controller._confirmed
    invalidations = []
    monkeypatch.setattr(workspace.video, "_invalidate_model3d_result", invalidations.append)
    workspace.alignment_panel.contour_checkbox.setChecked(False)
    workspace.alignment_panel.contour_checkbox.setChecked(True)
    assert invalidations == []
    assert controller._confirmed == confirmed
    assert controller.registration_payload()["review_state"] == "reviewed"


def test_revision_switch_revokes_confirmation_without_changing_video(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    controller = workspace.alignment_controller
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: None)
    controller.confirm()
    old = workspace.video._tracking_result
    newer = mapped_result("newer", mapping_frame=3)
    workspace.video._tapnext_mode_history["forward_backward"].append(newer)
    workspace.refresh_sources()
    index = next(
        i
        for i in range(workspace.revision_combo.count())
        if workspace.revision_combo.itemData(i)[1] == "newer"
    )
    workspace.revision_combo.setCurrentIndex(index)
    assert workspace.video._tracking_result is old
    assert controller._confirmed is None
    assert controller._reference["frame_index"] == 3


@pytest.mark.parametrize("setting", ["forward_back_offset_mm", "rotation_offset_deg"])
def test_saved_confirmation_restores_only_identical_calculation_inputs(
    aligned_workspace, monkeypatch, setting,
):
    workspace = aligned_workspace
    controller = workspace.alignment_controller
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: None)
    controller.confirm()
    saved = deepcopy(controller.session_state())
    controller._confirmed = None
    controller.restore_state(saved)
    assert controller.registration_payload()["review_state"] == "reviewed"
    changed = deepcopy(saved)
    changed["controls"][setting] += 1
    controller.restore_state(changed)
    assert controller.registration_payload()["review_state"] == "unreviewed"


def test_rotation_invalidates_confirmation_and_restores_with_session(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    controller = workspace.alignment_controller
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: None)
    controller.confirm()
    original = workspace.video._tracking_result
    invalidations = []
    monkeypatch.setattr(workspace.video, "_invalidate_model3d_result", invalidations.append)
    workspace.alignment_panel.rotation_spin.setValue(90)
    assert invalidations
    assert controller.registration_payload()["review_state"] == "unreviewed"
    assert workspace.video._tracking_result is original
    controller.confirm()
    saved = deepcopy(controller.session_state())
    workspace.alignment_panel.rotation_spin.setValue(-25)
    controller.restore_state(saved)
    assert workspace.alignment_panel.rotation_spin.value() == 90
    assert controller.registration_payload()["review_state"] == "reviewed"


def test_session_restore_and_setup_expansion_preserve_yz_mapping_and_confirmation(
    aligned_workspace, monkeypatch,
):
    from cervical_imu_lab.ui.session_widget_state import blocked_tree

    workspace = aligned_workspace
    panel = workspace.alignment_panel
    controller = workspace.alignment_controller
    builds, invalidations = [], []
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: builds.append(True))
    panel.projection_combo.setCurrentIndex(panel.projection_combo.findData("YZ"))
    panel.edge_picker.selected_edge = (0, 1)
    panel.edge_picker.edgeSelected.emit((0, 1))
    controller.confirm()
    saved = deepcopy(controller.session_state())
    assert controller.registration_payload()["review_state"] == "reviewed"
    tracking = workspace.selected_tracking_result()
    panel.projection_combo.setCurrentIndex(panel.projection_combo.findData("XY"))
    workspace.setup.set_collapsed(True)
    builds.clear()
    monkeypatch.setattr(workspace.video, "_invalidate_model3d_result", invalidations.append)
    with blocked_tree(workspace):
        controller.restore_state(saved)
    workspace.setup.set_collapsed(False)
    controller.refresh()
    assert panel.projection_combo.currentData() == panel.edge_picker.plane == "YZ"
    assert panel.edge_picker.selected_edge == (0, 1)
    assert controller.registration_payload()["review_state"] == "reviewed"
    assert controller.session_state() == saved
    assert workspace.selected_tracking_result() is tracking
    assert not builds and not invalidations


def test_two_vertex_registration_restores_exact_pair_and_zoom_keeps_confirmation(
    aligned_workspace, monkeypatch,
):
    from cervical_imu_lab.ui.model3d_alignment_controller import configuration_from_state

    workspace = aligned_workspace
    panel = workspace.alignment_panel
    controller = workspace.alignment_controller
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: None)
    panel.pick_mode_combo.setCurrentIndex(panel.pick_mode_combo.findData("vertices"))
    panel.edge_picker.selected_edge = (0, 3)  # not a feature edge
    panel.edge_picker.edgeSelected.emit((0, 3))
    controller.confirm()
    saved = deepcopy(controller.session_state())
    controller.restore_state(saved)
    assert panel.edge_picker.selected_edge == (0, 3)
    assert controller.registration_payload()["review_state"] == "reviewed"
    config = configuration_from_state(panel.state())
    assert config.mapped_model_edge_mm == ((0.0, 0.0, 0.0), (5.0, 12.0, 0.0))
    confirmed = controller._confirmed
    panel.zoom_in_button.click()
    panel.fit_button.click()
    assert controller._confirmed == confirmed
    assert controller.session_state() == saved


def test_snapping_change_revokes_confirmation_and_restores_exact_saved_choice(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    controller = workspace.alignment_controller
    panel = workspace.alignment_panel
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: None)
    controller.confirm()
    original = workspace.video._tracking_result
    panel.snap_point_combo.setCurrentIndex(panel.snap_point_combo.findData("edges"))
    assert controller.registration_payload()["review_state"] == "unreviewed"
    assert workspace.video._tracking_result is original
    controller.confirm()
    saved = deepcopy(controller.session_state())
    panel.snap_point_combo.setCurrentIndex(0)
    controller.restore_state(saved)
    assert panel.snap_point_combo.currentData() == "edges"
    assert controller.registration_payload()["review_state"] == "reviewed"


def test_confirmed_controls_build_exact_planar_workflow_request(aligned_workspace, monkeypatch, tmp_path):
    workspace = aligned_workspace
    video = workspace.video
    controller = workspace.alignment_controller
    asset = video._model3d_preview_asset
    step = tmp_path / "Holder.STEP"
    step.write_text("Synthetic STEP identity; request construction does not parse this fixture.")
    asset.source_path = str(step)
    monkeypatch.setattr(video, "_source_sha256", lambda path: asset.source_sha256)
    monkeypatch.setattr(video, "request_model3d_sidecar_build", lambda: None)
    video._reader.metadata = SimpleNamespace(
        upright_width_px=30,
        upright_height_px=20,
        presentation_pts=(0, 100, 200, 300),
        time_base_s=0.001,
        start_time_s=0.0,
    )
    workspace.alignment_panel.rotation_spin.setValue(-35.25)
    workspace.alignment_panel.snap_point_combo.setCurrentIndex(1)
    controller.confirm()
    request = video._model3d_workflow_request(controller.registration_payload())
    assert request.presentation_pts == (100, 200)
    assert request.expected_step_sha256 == asset.source_sha256
    assert request.planar_configuration.reference_frame_index == 0
    assert request.planar_configuration.reference_video_sha256 == "a" * 64
    assert request.planar_configuration.projection_plane == "XY"
    assert request.planar_configuration.fixed_pitch_rad == 0
    assert request.planar_configuration.fixed_yaw_rad == 0
    assert request.planar_configuration.default_depth_px == 0
    assert request.planar_configuration.rotation_offset_deg == -35.25
    assert request.planar_configuration.model_snap_point == "edges"
    assert next(p for p in request.landmarks if p.role == "imu_sensing_center").point_mm == (2.0, 6.0, 1.0)


def test_incompatible_cad_source_clears_old_readiness(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    controller = workspace.alignment_controller
    monkeypatch.setattr(
        workspace.viewer,
        "cad_registration_payload",
        lambda: {"step_sha256": "e" * 64, "step_path": "Other.STEP", "review_state": "unreviewed"},
    )
    controller.refresh()
    assert not workspace.alignment_panel.confirm_button.isEnabled()
    assert controller.registration_payload()["review_state"] == "unreviewed"


def test_same_mesh_from_another_cad_source_requires_fresh_confirmation(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    controller = workspace.alignment_controller
    monkeypatch.setattr(workspace.video, "request_model3d_sidecar_build", lambda: None)
    controller.confirm()
    saved = deepcopy(controller.session_state())
    workspace.video._model3d_preview_asset.source_sha256 = "e" * 64
    workspace.video._model3d_preview_asset.source_path = "DifferentHolder.STEP"
    controller.refresh()
    assert controller.registration_payload()["review_state"] == "unreviewed"
    controller.restore_state(saved)
    assert controller.registration_payload()["review_state"] == "unreviewed"


def test_missing_tracking_observation_has_no_playback_contour(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    contours = []
    monkeypatch.setattr(workspace.canvas, "set_model_contours", contours.append)
    workspace.alignment_controller.draw_contours(3)
    assert contours and all(value == {} for value in contours)


def test_invalid_tracking_holder_never_gets_a_contour(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    original = workspace.selected_tracking_result()
    missing = replace(
        original,
        valid=np.zeros_like(original.valid),
        endpoints_xy=np.full_like(original.endpoints_xy, np.nan),
        centers_xy=np.full_like(original.centers_xy, np.nan),
        orientation_rad=np.full_like(original.orientation_rad, np.nan),
    )
    monkeypatch.setattr(workspace, "selected_tracking_result", lambda: missing)
    contours = []
    monkeypatch.setattr(workspace.canvas, "set_model_contours", contours.append)
    workspace.alignment_controller.draw_contours(1)
    assert contours and all(value == {} for value in contours)


def test_manual_firstframe_contour_is_alignment_only(aligned_workspace, monkeypatch):
    workspace = aligned_workspace
    contours = []
    monkeypatch.setattr(workspace.canvas, "set_model_contours", contours.append)
    workspace.setup.set_collapsed(False)
    workspace.alignment_controller.draw_contours(0)
    assert contours[-1].keys() == {"S1"}
    contours.clear()
    workspace.setup.set_collapsed(True)
    assert contours and all(value == {} for value in contours)


def test_cad_without_reviewed_sensor_landmark_does_not_use_origin(aligned_workspace):
    workspace = aligned_workspace
    controller = workspace.alignment_controller
    # A genuinely different CAD identity must not inherit the old landmark.
    asset = workspace.video._model3d_preview_asset
    asset.source_sha256 = "f" * 64
    asset.landmarks = ()
    controller.refresh()
    assert controller._centre is None
    assert workspace.alignment_panel.state()["sensor_center_mm"] is None
    assert not workspace.alignment_panel.confirm_button.isEnabled()
    assert "sensor-centre landmark" in workspace.alignment_panel.status_label.text()


def test_reviewed_landmark_survives_same_source_async_mesh_preparation(workspace_base, monkeypatch):  # noqa: F811
    workspace = workspace_base
    controller = workspace.alignment_controller
    registration = {
        "step_sha256": "c" * 64,
        "step_path": "Holder.STEP",
        "review_state": "reviewed",
        "units": "m",
        "sensing_centre_xyz": [0.002, 0.006, 0.001],
    }
    monkeypatch.setattr(workspace.viewer, "cad_registration_payload", lambda: registration)
    assert workspace.video._model3d_preview_asset is None
    controller.refresh()
    np.testing.assert_array_equal(controller._reviewed_landmarks["c" * 64], [2.0, 6.0, 1.0])
    registration["review_state"] = "unreviewed"
    mesh = SimpleNamespace(
        vertices_mm=np.array([[0.0, 0.0, 0.0], [0.0, 12.0, 0.0], [5.0, 0.0, 0.0]]),
        faces=np.array([[0, 1, 2]], dtype=int),
        mesh_sha256="d" * 64,
    )
    asset = SimpleNamespace(source_sha256="c" * 64, source_path="Holder.STEP", units="m", landmarks=())
    workspace.video._model3d_preview_asset = asset
    workspace.video._model3d_preview_mesh = mesh
    controller.refresh()
    np.testing.assert_array_equal(controller._centre, [2.0, 6.0, 1.0])
    # Neither the same tessellation nor stale registration coordinates can
    # transfer this physical landmark's review to another CAD identity.
    asset.source_sha256 = "e" * 64
    registration["step_sha256"] = "e" * 64
    controller.refresh()
    assert controller._centre is None
    assert workspace.alignment_panel.state()["sensor_center_mm"] is None


@pytest.mark.parametrize(
    "bad_input,reason",
    [
        ("duplicate", "duplicate holder"),
        ("height", "edge_height_mm"),
        ("offset", "offset policy"),
        ("frame", "first mapping video frame"),
    ],
)
def test_inconsistent_saved_mapping_inputs_are_rejected(bad_input, reason):
    tracking = mapped_result()
    metadata = json_safe(tracking.metadata)
    inputs = metadata["tracking_revision"]["inputs"]
    if bad_input == "duplicate":
        edge = {"sensor_id": "S1", "lower_xy": [0.0, 0.0], "upper_xy": [0.0, 12.0]}
        inputs["initial_edges"] = [edge, deepcopy(edge)]
    elif bad_input == "height":
        inputs["profile"]["edge_height_mm"] = 15
    elif bad_input == "offset":
        inputs["profile"]["center_offset_normal_mm"] = 5
    else:
        inputs["profile"]["common_reference_edge"]["frame_index"] = 2
    tracking = replace(tracking, metadata=metadata)
    with pytest.raises(ValueError, match=reason):
        first_mapping_reference(tracking, "a" * 64, [0.0, 0.1, 0.2, 0.3])
