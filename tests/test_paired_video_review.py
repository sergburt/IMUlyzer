"""Focused invariants for the reusable paired A/B video reviewer."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from cervical_imu_lab.ui.model3d_viewer import HolderModelPose, Model3DFrame
from cervical_imu_lab.ui.paired_video_review import PairedVideoReviewWidget
from cervical_imu_lab.ui.video_canvas import VideoAnnotationCanvas


def _frame(value: int, *, width: int = 160, height: int = 100) -> np.ndarray:
    image = np.full((height, width, 3), value, dtype=np.uint8)
    image[:, :, 1] = np.arange(width, dtype=np.uint8)[None, :]
    return image


def test_paired_review_has_two_real_canvases_and_clear_profile_pts_labels(qtbot) -> None:
    widget = PairedVideoReviewWidget()
    qtbot.addWidget(widget)
    assert isinstance(widget.canvas_a, VideoAnnotationCanvas)
    assert isinstance(widget.canvas_b, VideoAnnotationCanvas)

    widget.set_profile_labels("OFF / original", "KLT · CLAHE")
    widget.set_synchronized_position(frame_index=42, pts=1260, timestamp_s=2.1)

    assert widget.profile_label_a.text() == "A · OFF / original"
    assert widget.profile_label_b.text() == "B · KLT · CLAHE"
    assert widget.synchronized_position() == (42, 1260, 2.1)
    assert widget.synchronized_position_label.text() == "frame 42 · PTS 1260 · 2.100000 s"
    assert not widget.synchronized_position_label.isHidden()


def test_branch_frames_never_fallback_to_or_copy_the_other_branch(qtbot) -> None:
    widget = PairedVideoReviewWidget()
    qtbot.addWidget(widget)
    frame_a = _frame(20)
    frame_b = _frame(220)
    widget.set_branch_frames(frame_a, frame_b, fit=True, frame_index=3, pts=109)

    assert widget.branch_has_frame("A") is True
    assert widget.branch_has_frame("B") is True
    assert widget.canvas_a.image_rgb is not None
    assert widget.canvas_b.image_rgb is not None
    assert float(widget.canvas_a.image_rgb[..., 0].mean()) == pytest.approx(20.0)
    assert float(widget.canvas_b.image_rgb[..., 0].mean()) == pytest.approx(220.0)
    assert widget.canvas_a.transform().m11() == pytest.approx(widget.canvas_b.transform().m11())

    widget.set_branch_frames(frame_a, None, frame_index=4, pts=112)
    assert widget.branch_has_frame("A") is True
    assert widget.branch_has_frame("B") is False
    assert widget.canvas_b.annotation_edges() == {}
    assert "no frame observation" in widget._pane_b.empty_label.text().lower()


def test_independent_branch_observations_preserve_visibility_confidence_and_provenance(
    qtbot,
) -> None:
    widget = PairedVideoReviewWidget()
    qtbot.addWidget(widget)
    widget.set_branch_frames(_frame(30), _frame(40))
    a_edges = {"S1": ((20.0, 50.0), (20.0, 30.0))}
    b_edges = {"S2": ((40.0, 70.0), (40.0, 48.0))}

    widget.set_branch_observations(
        "A",
        a_edges,
        centers={"S1": (24.0, 40.0)},
        visibility={"S1": True, "S3": False},
        confidence={"S1": 0.91, "S3": 0.0},
        endpoint_observed={"S1": (True, False)},
        observation_source={"S1": "partial_edge_model"},
    )
    widget.set_branch_observations(
        "B",
        b_edges,
        centers={"S2": (44.0, 59.0)},
        visibility={"S2": True},
        confidence={"S2": 0.62},
        endpoint_observed={"S2": (True, True)},
        observation_source={"S2": "reviewed_keyframe"},
    )

    branch_a = widget.branch_observation_snapshot("A")
    branch_b = widget.branch_observation_snapshot("B")
    assert set(branch_a["edges"]) == {"S1"}
    assert set(branch_b["edges"]) == {"S2"}
    assert branch_a["visibility"] == {"S1": True, "S3": False}
    assert branch_a["confidence"] == {"S1": pytest.approx(0.91), "S3": 0.0}
    assert branch_a["endpoint_observed"]["S1"] == (True, False)
    assert branch_a["observation_source"]["S1"] == "partial_edge_model"
    assert branch_b["observation_source"]["S2"] == "reviewed_keyframe"


def test_new_frame_and_new_overlay_remove_stale_or_missing_holder_geometry(qtbot) -> None:
    widget = PairedVideoReviewWidget()
    qtbot.addWidget(widget)
    widget.set_branch_frames(_frame(30), _frame(40))
    widget.set_branch_observations("A", {"S1": ((20, 50), (20, 30))})
    assert set(widget.canvas_a.annotation_edges()) == {"S1"}

    widget.set_branch_observations(
        "A",
        {"S2": ((40, 70), (40, 48))},
        visibility={"S1": False, "S2": True},
    )
    assert set(widget.canvas_a.annotation_edges()) == {"S2"}
    assert "S1" not in widget.branch_observation_snapshot("A")["edges"]

    widget.set_branch_frame("A", _frame(50))
    assert widget.canvas_a.annotation_edges() == {}
    cleared = widget.branch_observation_snapshot("A")
    assert cleared["centers"] == {}
    assert cleared["visibility"] == {}
    assert cleared["confidence"] == {}
    assert cleared["endpoint_observed"] == {}
    assert cleared["observation_source"] == {}
    widget.set_branch_observations("A", None, visibility={"S1": False})
    assert widget.canvas_a.annotation_edges() == {}
    assert widget.branch_observation_snapshot("A")["visibility"] == {"S1": False}


def test_view_intent_and_parent_owned_playback_signals_are_reusable(qtbot) -> None:
    widget = PairedVideoReviewWidget()
    qtbot.addWidget(widget)
    widget.resize(1000, 500)
    widget.show()
    widget.set_branch_frames(_frame(20), _frame(30), fit=True)
    widget.canvas_a.scale(1.37, 1.37)
    widget.synchronize_view_from("A")
    assert widget.canvas_b.fit_relative_zoom == pytest.approx(widget.canvas_a.fit_relative_zoom)

    with qtbot.waitSignal(widget.sharedSeekRequested, timeout=1000) as seek:
        widget.request_shared_seek(17)
    assert seek.args == [17]
    with qtbot.waitSignal(widget.sharedStepRequested, timeout=1000) as step:
        widget.request_shared_step(-1)
    assert step.args == [-1]
    with qtbot.waitSignal(widget.sharedPlaybackRequested, timeout=1000) as playback:
        widget.request_shared_playback(True)
    assert playback.args == [True]


def test_zoom_and_pan_intent_is_exact_for_unequal_panes_and_image_sizes(qtbot) -> None:
    widget = PairedVideoReviewWidget()
    qtbot.addWidget(widget)
    widget.resize(1100, 520)
    widget.show()
    widget.splitter.setSizes((720, 280))
    qtbot.wait(20)
    widget.set_branch_frames(
        _frame(20, width=320, height=180),
        _frame(30, width=640, height=360),
        fit=True,
    )

    widget.canvas_a.scale(1.85, 1.85)
    widget.canvas_a.centerOn(320.0 * 0.68, 180.0 * 0.37)
    widget.synchronize_view_from("A")

    assert widget.canvas_b.fit_relative_zoom == pytest.approx(
        widget.canvas_a.fit_relative_zoom, rel=1e-12
    )
    center_a = widget.canvas_a._normalized_view_center()
    center_b = widget.canvas_b._normalized_view_center()
    assert center_a is not None and center_b is not None
    normalized_error = np.abs(np.asarray(center_b) - np.asarray(center_a))
    target_size = np.asarray((640.0, 360.0))
    displayed_error_px = normalized_error * target_size * widget.canvas_b.transform().m11()
    assert np.max(displayed_error_px) <= 1.5  # Qt scrollbars are integer display pixels.


def test_branch_edit_signal_keeps_branch_identity(qtbot) -> None:
    widget = PairedVideoReviewWidget()
    qtbot.addWidget(widget)
    widget.set_branch_frames(_frame(20), _frame(30))
    widget.set_editable("B", True)
    with qtbot.waitSignal(widget.branchEdgeChanged, timeout=1000) as changed:
        widget.canvas_b.set_edge("S4", (60.0, 80.0), (60.0, 55.0))
    assert changed.args is not None
    assert changed.args[0:2] == ["B", "S4"]


@pytest.mark.parametrize("invalid", ("", "C", "raw"))
def test_invalid_branch_never_silently_routes_to_a_canvas(qtbot, invalid: str) -> None:
    widget = PairedVideoReviewWidget()
    qtbot.addWidget(widget)
    with pytest.raises(ValueError, match="'A' or 'B'"):
        widget.set_branch_frame(invalid, _frame(10))


def test_b_pane_can_switch_to_synchronized_model_without_changing_video_b(qtbot) -> None:
    class Provider:
        def frame_for(self, *, frame_index, pts, timestamp_s):
            return Model3DFrame(
                frame_index=frame_index,
                pts=pts,
                timestamp_s=timestamp_s,
                holders={
                    "S1": HolderModelPose(
                        "S1", np.eye(4), "tracker_derived", susceptibility="clear"
                    )
                },
            )

    widget = PairedVideoReviewWidget()
    qtbot.addWidget(widget)
    widget.set_model_pose_provider(Provider())
    widget.set_branch_frames(
        _frame(20),
        _frame(220),
        frame_index=7,
        pts=207,
        timestamp_s=0.233,
    )
    assert widget.branch_has_frame("B") is True
    before_b = np.asarray(widget.canvas_b.image_rgb).copy()

    with qtbot.waitSignal(widget.bViewModeChanged, timeout=1000) as changed:
        widget.set_b_view_mode("model3d")
    assert changed.args == ["model3d"]
    assert widget._pane_b.content_stack.currentWidget() is widget.model_viewer
    assert widget.model_viewer.current_frame is not None
    assert widget.model_viewer.current_frame.frame_index == 7

    widget.set_b_view_mode("video")
    np.testing.assert_array_equal(widget.canvas_b.image_rgb, before_b)
