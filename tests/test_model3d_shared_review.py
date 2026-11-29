from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_model3d_alignment_integration import aligned_workspace  # noqa: F401
from test_model3d_workspace import workspace as workspace_base  # noqa: F401

from cervical_imu_lab.video.pending_review import pending_review, review_context


@pytest.fixture
def editable(aligned_workspace, monkeypatch):  # noqa: F811
    w = aligned_workspace
    w.video._annotation_frame_index = 0
    monkeypatch.setattr(w.video, "_reviewed_keyframes_selected", lambda: True)
    monkeypatch.setattr(w.video, "_refresh_annotation_table", lambda: None)
    monkeypatch.setattr(w.video, "_update_action_state", lambda: None)
    monkeypatch.setattr(w.video, "_refresh_centers", lambda: None)
    w.show_frame(1)
    return w


def test_3d_draft_then_review_is_shared_without_changing_tracking_or_video_playhead(editable):
    w = editable
    saved = w.selected_tracking_result()
    values = saved.endpoints_xy.copy()
    assert w.add_keyframe_button.isEnabled()
    w.canvas.edgeChanged.emit("S1", np.array([9., 6.]), np.array([9., 17.]))
    row = w.video._corrections[1]["S1"]
    assert not row["reviewed_keyframe"]
    assert w.video._frame_index == 0
    assert "Pending retracking" in w.review_status.text()
    np.testing.assert_array_equal(w.canvas.annotation_edges()["S1"], [[9, 6], [9, 17]])
    w.add_keyframe_button.click()
    assert row["reviewed_keyframe"] and row["source"] == "investigator_reviewed_keyframe"
    assert w.canvas._review_status["S1"]["status"] == ["blue", "blue"]
    assert w.video._frame_index == 0
    assert w.selected_tracking_result() is saved
    np.testing.assert_array_equal(saved.endpoints_xy, values)
    w.show_frame(2)
    w.show_frame(1)
    np.testing.assert_array_equal(w.canvas.annotation_edges()["S1"], [[9, 6], [9, 17]])


def test_video_edits_appear_in_3d_and_no_click_promotes_predictions(editable):
    w = editable
    w.add_keyframe_button.click()
    assert not w.video._corrections
    w.video._frame_index = 1
    w.video._edge_edited("S1", [10, 6], [10, 18])
    np.testing.assert_array_equal(w.canvas.annotation_edges()["S1"], [[10, 6], [10, 18]])
    w.video._store_reviewed_keyframe()
    assert w.canvas._review_status["S1"]["status"] == ["blue", "blue"]


def test_wrong_revision_busy_playback_and_initial_mapping_cannot_edit(editable):
    w = editable
    w.show_frame(0)
    assert not w.add_keyframe_button.isEnabled()
    w.show_frame(1)
    w._playing = True
    w.review_controller.refresh()
    assert not w.add_keyframe_button.isEnabled()
    w.pause()
    w.video._active_model3d_worker = object()
    w.review_controller.refresh()
    assert not w.add_keyframe_button.isEnabled()
    w.video._active_model3d_worker = None
    w.video._tracking_result = replace(
        w.video._tracking_result, metadata={"tracking_revision": {"id": "other"}},
    )
    w.review_controller.refresh()
    w.review_controller.edit("S1", [9, 6], [9, 17])
    assert not w.video._corrections
    assert not w.add_keyframe_button.isEnabled()


def test_contours_match_across_canvases_and_clear_for_missing_or_wrong_revision(editable):
    w = editable
    controller = w.alignment_controller
    controller.draw_contours(1)
    controller.draw_video_contours(1)
    assert w.canvas._model_contours and w.video.canvas._model_contours
    for a, b in zip(w.canvas._model_contours["S1"], w.video.canvas._model_contours["S1"], strict=True):
        np.testing.assert_array_equal(a, b)
    controller.draw_video_contours(3)
    assert not w.video.canvas._model_contours
    controller.draw_video_contours(1)
    w.video._tracking_result = replace(
        w.video._tracking_result, metadata={"tracking_revision": {"id": "other"}},
    )
    controller.draw_video_contours(1)
    assert not w.video.canvas._model_contours


def test_out_of_frame_and_degenerate_edits_are_not_recorded(editable):
    w = editable
    for lower, upper in (([-1, 5], [5, 8]), ([5, 5], [5, 5]), ([5, 5], [40, 8])):
        w.review_controller.edit("S1", lower, upper)
    assert not w.video._corrections


def test_video_holder_contours_toggle_is_immediate_and_display_only(editable):
    w = editable
    v = w.video
    v._frame_index = 1
    controller = w.alignment_controller
    saved = w.selected_tracking_result()
    endpoints = saved.endpoints_xy.copy()
    signature = controller._signature()
    confirmed = controller._confirmed
    corrections = deepcopy(v._corrections)
    controller.draw_contours(1)
    controller.draw_video_contours(1)
    assert v.show_holder_contours.isChecked()
    assert v.canvas._model_contours

    v.show_holder_contours.click()
    assert not v.canvas._model_contours
    assert w.canvas._model_contours
    controller.draw_video_contours(2)
    assert not v.canvas._model_contours
    v.show_holder_contours.click()
    assert v.canvas._model_contours
    assert v._frame_index == 1
    assert w.selected_tracking_result() is saved
    assert controller._signature() == signature
    assert controller._confirmed == confirmed
    assert v._corrections == corrections
    np.testing.assert_array_equal(saved.endpoints_xy, endpoints)


def test_video_holder_contours_independent_of_3d_visibility_and_hidden_when_blinded(editable):
    w = editable
    w.video._frame_index = 1
    w.alignment_panel.contour_checkbox.setChecked(False)
    assert not w.canvas._model_contours
    assert w.video.canvas._model_contours
    w.video._validation_annotation_mode = True
    w.alignment_controller.draw_video_contours(1)
    assert not w.video.canvas._model_contours
    w.video._validation_annotation_mode = False
    w.video.show_holder_contours.setChecked(False)
    w.video.show_holder_contours.setChecked(True)
    assert w.video.canvas._model_contours


def test_video_holder_contours_without_cad_is_safe(workspace_base):  # noqa: F811
    v = workspace_base.video
    v.show_holder_contours.setChecked(False)
    v.show_holder_contours.setChecked(True)
    assert not v.canvas._model_contours


def test_pending_status_clears_only_when_new_revision_freezes_same_references(editable):
    w = editable
    w.video.record_review_edge(1, "S1", [9, 6], [9, 17])
    w.video.store_reviewed_keyframe_at(1)
    context = review_context(w.video)
    old = w.selected_tracking_result().metadata
    assert pending_review(old, context)["changed_frames"] == [1]
    new = {"tracking_revision": {"inputs": deepcopy(context)}}
    assert pending_review(new, context)["status"] == "included"
    changed = deepcopy(context)
    changed["manual_references"] = {}
    assert pending_review(new, changed)["status"] == "pending"
    assert pending_review({}, context)["status"] == "unknown"
    new["tracking_revision"]["inputs"]["stop_frame"] = 0
    assert "outside the saved tracking range" in pending_review(new, context)["message"]


def test_real_endpoint_handle_movement_records_shared_draft_without_replacing_handle(editable):
    w = editable
    handle = w.canvas._handles[("S1", "lower")]
    handle.setPos(9, 6)
    assert w.video._corrections[1]["S1"]["lower_xy"] == [9, 6]
    assert w.canvas._handles[("S1", "lower")] is handle
    assert not w.video._corrections[1]["S1"]["reviewed_keyframe"]


def test_pending_comparison_is_cached_across_playback_frames(editable, monkeypatch):
    from cervical_imu_lab.ui import model3d_review

    calls = []
    original = model3d_review.pending_review
    monkeypatch.setattr(model3d_review, "pending_review", lambda *a: (calls.append(True), original(*a))[1])
    editable.review_controller._pending_key = None
    editable.show_frame(1)
    editable.show_frame(2)
    editable.show_frame(1)
    assert len(calls) == 1


def navigation_report(frames, depths, measured=None):
    values = np.asarray(depths, float)
    return SimpleNamespace(
        frame_indices=np.asarray(frames), projected_overlap_depth_mm=values,
        measured_pair=np.ones(values.shape, bool) if measured is None else np.asarray(measured, bool),
        status=np.full(values.shape, "clear"),
    )


def test_correction_navigation_is_ordered_pauses_and_preserves_video(editable):
    w = editable
    w.video.record_review_edge(1, "S1", [9, 6], [9, 17])
    w.video.store_reviewed_keyframe_at(1)
    w.video.record_review_edge(3, "S1", [10, 6], [10, 17])
    w.video._corrections[0] = {"S1": {"reviewed_keyframe": True}}
    w.video._corrections[2] = {"S1": {"source": "model_prediction"}}
    before = deepcopy(w.video._corrections)
    saved = w.selected_tracking_result()
    values = saved.endpoints_xy.copy()
    # Targets come from measured grading, not the manual keyframe list.
    # The second pair alone is sufficient; consecutive frames remain reachable.
    w._report = navigation_report([0, 1, 2, 3], [[0, 0], [0, 2], [6, 0], [0, 0]])
    w.show_frame(0)
    assert not w.previous_correction_button.isEnabled()
    assert w.next_correction_button.isEnabled()
    layout = w.add_keyframe_button.parentWidget().layout()
    # The buttons share the playback row, directly following Add/update.
    from PySide6.QtWidgets import QHBoxLayout
    bar = next(layout.itemAt(i).layout() for i in range(layout.count())
               if isinstance(layout.itemAt(i).layout(), QHBoxLayout))
    assert [bar.itemAt(i).widget() for i in range(4)] == [
        w.add_keyframe_button, w.previous_correction_button, w.next_correction_button, w.play_button,
    ]
    w._playing = True
    w.next_correction_button.click()
    assert w._frame_index == 1 and not w._playing
    assert not w.previous_correction_button.isEnabled()
    w.next_correction_button.click()
    assert w._frame_index == 2
    assert not w.next_correction_button.isEnabled()
    w.previous_correction_button.click()
    assert w._frame_index == 1
    assert w.video._frame_index == 0
    assert w.selected_tracking_result() is saved
    assert w.video._corrections == before
    np.testing.assert_array_equal(saved.endpoints_xy, values)


def test_correction_navigation_history_uses_selected_report_not_other_revision_drafts(editable, monkeypatch):
    from cervical_imu_lab.video.measurement_dataset import json_safe

    w = editable
    selected = w.selected_tracking_result()
    metadata = json_safe(selected.metadata)
    metadata["tracking_revision"]["inputs"]["manual_references"] = {
        "0": {"S1": {"reviewed_keyframe": True}},
        "2": {"S1": {"reviewed_keyframe": True}},
        "100": {"S1": {"reviewed_keyframe": True}},
    }
    selected = replace(selected, metadata=metadata)
    monkeypatch.setattr(w, "selected_tracking_result", lambda: selected)
    w.video._corrections[3] = {"S1": {"reviewed_keyframe": True}}
    w.video._tracking_result = replace(selected, metadata={"tracking_revision": {"id": "other"}})
    w._report = navigation_report([0, 2, 100], [[0], [np.nan], [6]])
    w.review_controller.refresh()
    assert w.review_controller.correction_frames() == [2]
    w.next_correction_button.click()
    assert w._frame_index == 2
    assert not w.next_correction_button.isEnabled()
    w.video._reader = None
    w.review_controller.refresh()
    assert not w.previous_correction_button.isEnabled()
    assert not w.next_correction_button.isEnabled()


def test_navigation_regrades_immediately_without_moving_or_changing_evidence(editable):
    w = editable
    report = navigation_report([0, 1, 2, 3], [[0], [1.999], [2], [4]])
    w._report = report
    w.show_frame(1)
    assert w.review_controller.correction_frames() == [2, 3]
    w.viewer.set_interference_scale(((0, "#0d9488"), (5, "#facc15")))
    assert w.review_controller.correction_frames() == []
    assert not w.next_correction_button.isEnabled()
    assert not w.previous_correction_button.isEnabled()
    assert w._frame_index == 1 and w._report is report
    w.viewer.set_interference_scale(((0, "#0d9488"), (4, "#facc15")))
    assert w.next_correction_button.isEnabled()
    w.next_correction_button.click()
    assert w._frame_index == 3
    np.testing.assert_array_equal(report.projected_overlap_depth_mm[:, 0], [0, 1.999, 2, 4])


def test_navigation_includes_unknown_model_only_and_legacy_metrics(editable):
    w = editable
    # One-row scale means every measured depth is clear; unknowns remain targets.
    w.viewer.set_interference_scale(((0, "#0d9488"),))
    w._report = navigation_report(
        [0, 1, 2, 3], [[0], [100], [0], [np.nan]], [[True], [True], [False], [True]],
    )
    assert w.review_controller.correction_frames() == [2, 3]
    w._report = navigation_report([0, 1, 2, 3], [[0], [0], [0], [0]])
    w._report.projected_overlap_depth_mm = None
    assert w.review_controller.correction_frames() == [0, 1, 2, 3]


def test_navigation_cache_invalidates_for_new_sidecar_and_missing_report(editable, monkeypatch):
    from cervical_imu_lab.ui import model3d_review

    w = editable
    w._report = navigation_report([0, 1, 2, 3], [[0], [0], [6], [0]])
    calls = []
    original = model3d_review.grade_values
    monkeypatch.setattr(model3d_review, "grade_values", lambda *a: (calls.append(True), original(*a))[1])
    w.show_frame(0)
    w.show_frame(1)
    assert calls == [True]
    assert w.review_controller.correction_frames() == [2]
    w._report = navigation_report([0, 1, 2, 3], [[0], [0], [0], [6]])
    assert w.review_controller.correction_frames() == [3]
    assert len(calls) == 2
    w._report = None
    w.review_controller.refresh()
    assert not w.next_correction_button.isEnabled()
    assert not w.previous_correction_button.isEnabled()
    assert "sidecar" in w.next_correction_button.toolTip()
    w.review_controller.seek_correction(1)
    assert w._frame_index == 1
