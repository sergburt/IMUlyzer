from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from PySide6.QtWidgets import QDialog, QDialogButtonBox
from test_model3d_alignment_integration import aligned_workspace  # noqa: F401
from test_model3d_multi_model import inputs
from test_model3d_workspace import workspace as workspace_base  # noqa: F401
from test_shared_video_workbench_integration import shared_window  # noqa: F401

from cervical_imu_lab.ui.model3d_library import SensorModelsDialog
from cervical_imu_lab.video.model3d import run_model3d_diagnostic_workflow


def load_models(controller, tmp_path):
    tracking, request = inputs(tmp_path)
    keys = []
    for key, single in request.models.items():
        asset, mesh, _ = run_model3d_diagnostic_workflow(tracking, single, _prepare_only=True)
        controller.add_model(asset, mesh)
        picker = controller.panel.edge_picker
        pair = next(
            edge
            for edge in picker.edges
            if np.linalg.norm(picker.vertices[edge[1], :2] - picker.vertices[edge[0], :2]) > 1e-6
        )
        picker.selected_edge = pair
        picker.edgeSelected.emit(pair)
        keys.append(key)
    return keys


def test_switch_model_preserves_each_mapping_and_builds_exact_request(
    aligned_workspace,  # noqa: F811
    tmp_path,
    monkeypatch,  # noqa: F811
):  # noqa: F811
    workspace = aligned_workspace
    controller, panel, video = workspace.alignment_controller, workspace.alignment_panel, workspace.video
    keys = load_models(controller, tmp_path)
    sensors = tuple(workspace.selected_tracking_result().sensor_ids)
    controller.assignments = {sensor: keys[column % 2] for column, sensor in enumerate(sensors)}
    controller.select_model(keys[0])
    panel.rotation_spin.setValue(12)
    first = deepcopy(panel.state())
    controller.select_model(keys[1])
    panel.rotation_spin.setValue(-23)
    second = deepcopy(panel.state())
    controller.select_model(keys[0])
    assert panel.state() == first
    controller.select_model(keys[1])
    assert panel.state() == second
    signature = controller._signature()
    controller._last_state = controller._confirmed = signature
    controller.select_model(keys[0])
    assert controller._confirmed == signature
    assert controller._signature() == signature
    video._reader.metadata = SimpleNamespace(
        upright_width_px=30,
        upright_height_px=20,
        presentation_pts=(0, 100, 200, 300),
        time_base_s=0.001,
        start_time_s=0.0,
    )
    request = video._model3d_workflow_request(controller.registration_payload())
    assert dict(request.assignments) == controller.assignments
    for key in set(controller.assignments.values()):
        assert request.models[key].expected_step_sha256 == key
        assert request.models[key].step_path == controller.models[key]["asset"].source_path
    panel.rotation_spin.setValue(20)
    assert controller.registration_payload()["review_state"] == "unreviewed"
    controller.set_sensor_centre([1, 2, 3])
    controller.select_model(keys[1])
    controller.select_model(keys[0])
    assert controller.panel.state()["sensor_center_mm"] == [1, 2, 3]
    controller.assignments[sensors[0]] = "missing-model"
    controller.refresh()
    assert not panel.confirm_button.isEnabled()
    assert f"{sensors[0]}: select a model" in panel.status_label.text()


def test_popup_assignment_and_coordinate_review_cancel_is_nonmutating(
    aligned_workspace,  # noqa: F811
    tmp_path,
    monkeypatch,  # noqa: F811
):  # noqa: F811
    controller = aligned_workspace.alignment_controller
    keys = load_models(controller, tmp_path)
    original = deepcopy(controller.library_states())
    dialog = SensorModelsDialog(controller.models, {"S1": keys[0], "S2": keys[1]}, ("S1", "S2"))
    assert dialog.assignments["S2"].currentData() == keys[1]
    dialog.assignments["S1"].setCurrentIndex(0)
    assert not dialog.buttons.button(QDialogButtonBox.StandardButton.Ok).isEnabled()
    dialog.centres[keys[0]] = [3, 4, 5]
    dialog.reject()
    assert controller.library_states() == original
    dialog.deleteLater()
    before = dict(controller.assignments)
    monkeypatch.setattr(SensorModelsDialog, "exec", lambda self: QDialog.DialogCode.Rejected)
    controller.edit_assignments()
    assert controller.assignments == before


def test_video_session_saves_catalogue_as_artifact_and_reopens(shared_window, tmp_path):  # noqa: F811
    import json

    from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle

    window, _, build = shared_window
    window.model3d_workspace.refresh_sources()
    controller = window.model3d_workspace.alignment_controller
    keys = load_models(controller, tmp_path)
    sensors = window.model3d_workspace.selected_tracking_result().sensor_ids
    controller.assignments = {sensor: keys[column % 2] for column, sensor in enumerate(sensors)}
    expected = controller.library_payload()
    path = window.video_tracking_tab.save_session(tmp_path / "saved_video.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    # Annotation serializer wraps the workspace payload; inspect its normal model descriptor.
    descriptor = payload.get("metadata", payload).get("model3d_diagnostic")
    if descriptor is None:
        descriptor = payload["ui_state"]["model3d_diagnostic"]
    artifact = tmp_path / descriptor["model_catalogue_artifact"]["path"]
    frozen = load_tracking_bundle(artifact)
    assert frozen["assignments"] == expected["assignments"]
    reopened = build()
    reopened.video_tracking_tab.load_session(path)
    actual = reopened.model3d_workspace.alignment_controller.library_payload()
    assert actual["assignments"] == expected["assignments"]
    for key in keys:
        np.testing.assert_array_equal(
            actual["models"][key]["vertices_mm"], expected["models"][key]["vertices_mm"]
        )
        assert (
            actual["models"][key]["state"]["cad_edge_vertex_indices"]
            == expected["models"][key]["state"]["cad_edge_vertex_indices"]
        )
