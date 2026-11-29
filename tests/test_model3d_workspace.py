"""Dedicated 3D playback is independent of editable Video state."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_model3d_sources import result

from cervical_imu_lab.ui.model3d_workspace import Model3DWorkspace
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench


@pytest.fixture
def workspace(qtbot, tmp_path):
    video = VideoTrackingWorkbench(repo_root=tmp_path)
    qtbot.addWidget(video)
    original = result("earlier", "forward_backward")
    latest = result("latest", "forward_only", "2026-09-18T02:00:00Z")
    video._video_sha256 = "a" * 64
    video._video_path = tmp_path / "test.mov"
    video._timestamps = np.array([0.0, 0.1, 0.2, 0.3])
    video._tapnext_mode_history = {"forward_backward": [original], "forward_only": [latest]}
    video._tracking_result = original
    video._reader = SimpleNamespace(
        frame=lambda i: SimpleNamespace(
            image_rgb=np.full((20, 30, 3), i, np.uint8), pts=i * 100, timestamp_s=float(video._timestamps[i])
        ),
        close=lambda: None,
    )
    panel = Model3DWorkspace(video)
    qtbot.addWidget(panel)
    yield panel
    panel.shutdown()
    video._reader = None
    video.shutdown()


def test_revision_choice_distinguishes_equal_values_and_preserves_video(workspace):
    panel = workspace
    assert panel.selected_revision_id() == "latest"
    assert panel.video._tracking_result.metadata["tracking_revision"]["id"] == "earlier"
    assert panel.revision_combo.count() == 2
    panel.revision_combo.setCurrentIndex(1)
    assert panel.selected_revision_id() == "earlier"
    assert panel.selected_tracking_result() is panel.video._tracking_result
    assert panel.video._frame_index == 0
    assert panel.video.model3d_review_checkbox.isHidden()
    assert panel.video.paired_review.b_view_mode_combo.findData("model3d") == -1
    assert panel.setup.isAncestorOf(panel.alignment_panel)
    assert panel.viewer.registration_controls.isHidden()
    assert panel.viewer.pose_controls.isHidden()
    assert panel.setup.isAncestorOf(panel.video.build_model3d_sidecar_button)
    assert panel.camera.isAncestorOf(panel.viewer.display_controls)
    assert panel.viewer.display_controls.title() == ""
    assert not panel.setup.isAncestorOf(panel.viewer.display_controls)


def test_sidecar_progress_reaches_setup_and_clears_after_finish(workspace):
    video = workspace.video
    video._reader.metadata = SimpleNamespace(backend="pyav")
    video._active_model3d_worker = object()
    try:
        video._model3d_progress_changed(50, "Overlap · 15/60 frames")
        assert workspace.alignment_panel.status_label.text() == "Building sidecar… · Overlap · 15/60 frames"
        workspace.refresh_sidecar()
        assert "15/60 frames" in workspace.alignment_panel.status_label.text()
        assert video.model3d_progress.value() == 50
        video._model3d_finished()
        assert "Building sidecar" not in workspace.alignment_panel.status_label.text()
    finally:
        video._active_model3d_worker = None


def test_sidecar_worker_emits_concise_stages_and_frame_counts(monkeypatch, tmp_path):
    from threading import Event

    from cervical_imu_lab.ui.video_workbench import _Model3DDiagnosticWorker
    from cervical_imu_lab.video import model3d

    bundle = object()

    def workflow(*args, progress, **kwargs):
        for stage in ("discover", "ingest", "tessellate", "pose", "overlap_frames", "overlap"):
            progress(stage, 120, 3332, "internal hash or diagnostic detail")
        return bundle

    monkeypatch.setattr(model3d, "tracking_result_sha256", lambda result: "a" * 64)
    monkeypatch.setattr(model3d, "run_model3d_diagnostic_workflow", workflow)
    monkeypatch.setattr(model3d, "save_model3d_bundle_zip", lambda *args, **kwargs: tmp_path / "sidecar.zip")
    worker = _Model3DDiagnosticWorker(
        tracking_result=object(),
        workflow_request=SimpleNamespace(request_sha256="b" * 64),
        archive_path=tmp_path / "sidecar.zip",
        cancel_event=Event(),
    )
    messages, failures, results = [], [], []
    worker.signals.progress.connect(lambda percent, text: messages.append((percent, text)))
    worker.signals.failed.connect(lambda *args: failures.append(args))
    worker.signals.result.connect(results.append)
    worker.run()
    assert not failures
    assert results[0].bundle is bundle
    assert [text for _, text in messages] == [
        "Checking tracking inputs", "Registering CAD", "Preparing CAD mesh",
        "Calculating holder poses", "Preparing overlap analysis", "Overlap · 120/3,332 frames",
        "Checking results", "Saving sidecar", "Completed",
    ]
    assert [percent for percent, _ in messages] == sorted(percent for percent, _ in messages)


def test_reparented_model_is_visible_and_analysis_releases_space(workspace, qtbot):
    panel = workspace
    panel.resize(1280, 900)
    panel.show()
    qtbot.waitUntil(panel.viewer.isVisible)
    before = panel.vertical_splitter.sizes()[0]
    panel.analysis.set_collapsed(True)
    qtbot.waitUntil(lambda: panel.vertical_splitter.sizes()[0] > before)
    assert not panel.analysis.content_widget.isVisible()
    panel.setup.set_collapsed(False)
    assert panel.alignment_panel.isVisible()
    assert not panel.viewer.registration_controls.isVisible()


def test_removed_text_rows_do_not_take_workspace_space(workspace, qtbot):
    from PySide6.QtWidgets import QLabel

    panel = workspace
    panel.show()
    qtbot.waitUntil(panel.viewer.isVisible)
    for label in (
        panel.source_status,
        panel.sidecar_status,
        panel.analysis_panel.interpretation,
        panel.analysis_panel.status_label,
        panel.analysis_panel.frame_status,
        panel.viewer.frame_status,
        panel.viewer.overlap_status,
    ):
        assert label.isHidden()
    assert panel.viewer.findChild(QLabel, "model3DBoundary") is None
    assert not any(
        label.text() == "Source video · selected tracking revision · read-only"
        for label in panel.findChildren(QLabel)
    )
    assert panel.revision_combo.isVisible()
    assert panel.timeline.isVisible()
    assert panel.setup.title_label.text() == "Setup"
    assert panel.camera.title_label.text() == "View options"
    assert panel.analysis.title_label.text() == "Interferences analysis"
    from PySide6.QtWidgets import QPushButton

    assert not any(button.text() == "Refresh revisions" for button in panel.findChildren(QPushButton))
    assert not any("Planar model ·" in label.text() for label in panel.findChildren(QLabel))
    panel.show_frame(1)
    assert panel.viewer.frame_status.isHidden()
    assert panel.viewer.overlap_status.isHidden()


@pytest.mark.parametrize("signal_name", ["trackingCompleted", "mappingAvailabilityChanged"])
@pytest.mark.parametrize("pinned", [False, True])
def test_new_revisions_refresh_latest_but_preserve_explicit_selection(
    workspace, qtbot, signal_name, pinned,
):
    selected = workspace.selected_tracking_result()
    if pinned:
        workspace._automatic_revision = False
    newer = result("new-arrival", "forward_only", "2026-09-19T02:00:00Z")
    workspace.video._tapnext_mode_history["forward_only"].append(newer)
    signal = getattr(workspace.video, signal_name)
    signal.emit(newer) if signal_name == "trackingCompleted" else signal.emit()
    qtbot.waitUntil(lambda: workspace.revision_combo.count() == 3)
    assert workspace.selected_tracking_result() is (selected if pinned else newer)
    from PySide6.QtCore import Qt

    assert any("new-arrival" in workspace.revision_combo.itemData(i, Qt.ItemDataRole.ToolTipRole)
               for i in range(3))
    assert workspace.revision_combo.itemText(0).startswith("TAPNext++ · Forward-only · test · 2026-09-19")


def test_entering_workspace_refreshes_revisions_without_button(workspace, qtbot):
    workspace.video._tapnext_mode_history["forward_only"].append(
        result("loaded-later", "forward_only", "2026-09-19T02:00:00Z")
    )
    workspace.show()
    qtbot.waitUntil(lambda: workspace.revision_combo.count() == 3)


def test_shutdown_cancels_queued_revision_refresh(workspace):
    workspace.video.mappingAvailabilityChanged.emit()
    assert workspace._source_refresh_timer.isActive()
    workspace.shutdown()
    workspace.video.mappingAvailabilityChanged.emit()
    assert not workspace._source_refresh_timer.isActive()


def test_event_seek_updates_both_views_without_video_writer(workspace, monkeypatch):
    panel = workspace
    calls = []
    monkeypatch.setattr(panel.viewer, "show_synchronized_frame", lambda **kw: calls.append(kw))
    monkeypatch.setattr(panel.video, "show_frame", lambda *_a, **_k: pytest.fail("Editable Video seek"))
    panel.analysis_panel.frameSeekRequested.emit(2)
    assert calls == [{"frame_index": 2, "pts": 200, "timestamp_s": 0.2}]
    assert panel.frame_selector.value() == panel.timeline.value() == 2
    assert panel.canvas.image_rgb[0, 0, 0] == 2
    assert panel.video._frame_index == 0
    assert set(panel.canvas._edges) == {"S1"}
    assert panel.analysis_panel._frame_index == 2
    assert panel.analysis_panel._timestamp_s == 0.2
    panel.video.paired_review.set_synchronized_position(frame_index=1, pts=100, timestamp_s=0.1)
    assert len(calls) == 1  # Video's A/B playback is not another owner of the 3D playhead.
    panel.show_frame(3)  # Outside recorded tracking; clear rather than carry coordinates.
    assert not panel.canvas._edges


def test_revision_restore_and_missing_revision_never_defaults_to_latest(workspace):
    panel = workspace
    panel.revision_combo.setCurrentIndex(1)
    panel.show_frame(1)
    panel.viewer.azimuth_spin.setValue(35)
    panel.analysis.set_collapsed(True)
    state = panel.session_state()
    panel.revision_combo.setCurrentIndex(0)
    panel.viewer.azimuth_spin.setValue(10)
    panel.restore_state(state)
    assert panel.selected_revision_id() == "earlier"
    assert panel._frame_index == 1
    assert panel.viewer.azimuth_spin.value() == 35
    assert panel.analysis.is_collapsed
    panel.restore_state({**state, "tracking_revision_id": "removed"})
    assert panel.selected_tracking_result() is None
    assert "unavailable" in panel.revision_combo.currentText()


def test_legacy_ambiguous_revision_requires_explicit_choice(workspace):
    panel = workspace
    state = panel.session_state()
    state.pop("tracking_revision_id")
    panel.restore_state(state)
    assert panel.selected_tracking_result() is None
    assert "ambiguous" in panel.revision_combo.currentText()


def test_source_switch_does_not_show_old_revision(workspace):
    panel = workspace
    panel.video._video_sha256 = "b" * 64
    assert panel.selected_tracking_result() is None
    panel.refresh_sources()
    assert panel.selected_tracking_result() is None
    assert panel.revision_combo.currentText() == "Not processed"


def test_failed_decode_clears_both_views(workspace, monkeypatch):
    panel = workspace
    panel.show_frame(1)
    clears = []
    monkeypatch.setattr(panel.viewer, "clear_frame", clears.append)

    def fail(_index):
        raise ValueError("unavailable frame")

    panel.video._reader.frame = fail
    panel.show_frame(2)
    assert panel.video_stack.currentWidget() is panel.empty_video
    assert clears and "unavailable" in clears[-1]
    assert panel.analysis_panel._frame_index is None
    assert "unavailable" in panel.time_label.text()


def test_sidecar_revision_labels_and_mismatch_clear_pose(workspace, monkeypatch):
    panel = workspace
    pose = SimpleNamespace(tracking_result_sha256=panel._selected_hash, metadata={})
    bundle = SimpleNamespace(
        poses=pose, overlap=None, bundle_sha256="c" * 64, source_video_sha256=panel.video._video_sha256
    )
    panel.video._model3d_bundle = bundle
    panel.refresh_sidecar()
    assert "revision identity unrecorded" in panel.sidecar_status.text()
    pose.metadata = {"tracking_revision_id": "latest", "tracking_revision_mode": "forward_only"}
    panel.refresh_sidecar()
    assert "uses revision latest" in panel.sidecar_status.text()
    pose.metadata = {"tracking_revision_id": "earlier", "tracking_revision_mode": "forward_backward"}
    panel.refresh_sidecar()
    assert "not built or loaded" in panel.sidecar_status.text()
    clears = []
    monkeypatch.setattr(panel.viewer, "clear_frame", clears.append)
    panel.show_frame(1)
    assert clears and "does not match" in clears[-1]
    bundle.source_video_sha256 = "b" * 64
    assert not panel._sidecar_matches()


def test_completed_replacement_sidecar_has_playhead_without_extra_seek(
    workspace, qtbot, monkeypatch, tmp_path,
):
    from matplotlib.colors import to_rgb
    from test_model3d_overlap_panel import displayed_pixels
    from test_model3d_overlap_panel import report as report_fixture

    from cervical_imu_lab.services import model3d_figures
    from cervical_imu_lab.ui.style import COLORS
    from cervical_imu_lab.ui.video_workbench import _Model3DDiagnosticResult
    from cervical_imu_lab.video.model3d import tracking_revision_provenance

    panel, video = workspace, workspace.video
    panel.resize(1200, 800)
    panel.show()
    panel.analysis.set_collapsed(False)
    request = SimpleNamespace(request_sha256="e" * 64)
    monkeypatch.setattr(video, "_model3d_workflow_request", lambda _: request)
    monkeypatch.setattr(video, "set_model3d_series_context", lambda *args, **kwargs: None)
    monkeypatch.setattr(model3d_figures, "capture_source", lambda *args: {})
    base = report_fixture.__wrapped__()
    color = np.asarray(to_rgb(COLORS["orange"])) * 255
    for revision in ("earlier", "latest", "earlier"):
        selection = next(key for key in panel._sources if key[1] == revision)
        panel.revision_combo.setCurrentIndex(panel._revision_index(selection))
        panel.show_frame(1)
        report = replace(base, frame_indices=np.arange(4), timestamps_s=video._timestamps)
        bundle = SimpleNamespace(
            poses=SimpleNamespace(tracking_result_sha256=panel._selected_hash,
                                  metadata=tracking_revision_provenance(panel.selected_tracking_result())),
            overlap=report, mesh=None, cad_asset=None, bundle_sha256="c" * 64,
            source_video_sha256=video._video_sha256,
        )
        video._model3d_diagnostic_completed(_Model3DDiagnosticResult(
            bundle, tmp_path / "test-sidecar.zip", panel._selected_hash, request.request_sha256,
        ))
        qtbot.wait(30)  # No extra manual seek or redraw after completion.
        assert panel.analysis_panel.report is report
        assert panel.analysis_panel._playhead.get_xdata() == [.1, .1]
        pixels = displayed_pixels(panel.analysis_panel.timeline_canvas)
        mask = np.all(np.abs(pixels[:, :, :3].astype(float) - color) < 45, axis=2)
        axes = panel.analysis_panel._playhead.axes
        assert np.unique(np.nonzero(mask)[0]).size >= max(3, int(axes.bbox.height * .65))
        assert abs(np.nonzero(mask)[1].mean() - axes.transData.transform((.1, 0))[0]) < 3


def test_camera_changes_do_not_change_tracking_or_refresh_overlap(workspace, monkeypatch):
    panel = workspace
    selected = panel.selected_tracking_result()
    monkeypatch.setattr(panel.analysis_panel, "set_report", lambda _r: pytest.fail("Camera changed overlap"))
    panel.viewer.azimuth_spin.setValue(90)
    panel.viewer.elevation_spin.setValue(20)
    panel.viewer.zoom_spin.setValue(2)
    assert panel.selected_tracking_result() is selected


def test_changed_interference_scale_reopens_timeline_at_paused_frame(workspace, qtbot):
    from test_model3d_overlap_panel import displayed_pixels
    from test_model3d_overlap_panel import report as report_fixture

    panel = workspace
    panel.resize(1200, 800)
    panel.show()
    panel.show_frame(1)
    report = replace(report_fixture.__wrapped__(), frame_indices=np.arange(4),
                     timestamps_s=panel.video._timestamps)
    selected = panel.selected_tracking_result()
    digest = report.report_sha256
    panel.analysis_panel.set_report(report)
    qtbot.wait(30)
    panel.analysis.set_collapsed(True)
    qtbot.wait(30)
    # Same viewer setter and displaySettingsChanged signal used when accepting
    # the scale dialog. No frame seek after changing scale or reopening.
    panel.viewer.set_interference_scale(((0, "#008080"), (3, "#ffff00"), (7, "#ff0000")))
    panel.analysis.set_collapsed(False)
    qtbot.wait(50)
    analysis = panel.analysis_panel
    assert analysis._playhead.get_visible()
    assert analysis._playhead.get_xdata() == [.1, .1]
    assert not analysis._timeline_dirty
    painted = displayed_pixels(analysis.timeline_canvas)
    analysis.set_frame(None)
    cleared = displayed_pixels(analysis.timeline_canvas)
    assert np.count_nonzero(np.any(painted != cleared, axis=2)) > 500
    assert panel._frame_index == 1
    assert panel.selected_tracking_result() is selected
    assert report.report_sha256 == digest


def test_reference_edits_do_not_modify_selected_historical_data(workspace):
    panel = workspace
    selected = panel.selected_tracking_result()
    panel.video._tracking_result = replace(panel.video._tracking_result, metadata={"other": "current"})
    panel.refresh_sources()
    assert panel.selected_tracking_result() is selected
    np.testing.assert_array_equal(selected.valid, [[True], [True]])


def test_full_video_session_roundtrip_retains_selected_revision(qtbot, tmp_path):
    from test_video_workbench import _matched_tracking_tab

    from cervical_imu_lab.ui.session_video import capture_video, restore_video

    video, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    panel = Model3DWorkspace(video)
    qtbot.addWidget(panel)
    panel.show_frame(3)
    panel.viewer.azimuth_spin.setValue(23)
    before = panel.session_state()
    payload = capture_video(video, tmp_path / "snapshot")

    restored_video = VideoTrackingWorkbench(repo_root=tmp_path)
    qtbot.addWidget(restored_video)
    restored = Model3DWorkspace(restored_video)
    qtbot.addWidget(restored)
    warnings = restore_video(restored_video, payload, tmp_path / "snapshot")
    assert not warnings
    assert restored.selected_tracking_result() is not None
    assert restored.session_state()["tracking_sha256"] == before["tracking_sha256"]
    assert restored.session_state()["tracking_revision_id"] == before["tracking_revision_id"]
    assert restored._frame_index == 3
    assert restored.viewer.azimuth_spin.value() == 23
    np.testing.assert_array_equal(
        restored.selected_tracking_result().endpoints_xy, panel.selected_tracking_result().endpoints_xy
    )
    restored.shutdown()
    restored_video.shutdown()
    panel.shutdown()
    video.shutdown()
