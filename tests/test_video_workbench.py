"""Interactive holder-edge workbench tests with real PTS-indexed synthetic video."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult, TrialRecord
from cervical_imu_lab.ui.model3d_viewer import HolderModelPose, Model3DFrame
from cervical_imu_lab.ui.video_canvas import SENSOR_IDS, VideoAnnotationCanvas
from cervical_imu_lab.ui.video_workbench import (
    VideoTrackingWorkbench,
    _tracking_disagreement_review_candidates,
    _TrackingWorker,
)
from cervical_imu_lab.ui.workbench import WorkbenchWindow
from cervical_imu_lab.video.comparison import (
    external_angle_from_positions,
    holder_relative_orientation_changes_deg,
    holder_relative_positions,
)


class _GeometryRecordingAdapter:
    def __init__(self) -> None:
        self.centers: dict[str, np.ndarray] | None = None
        self.metadata: dict[str, object] | None = None

    def set_geometry_provider(self, provider):
        self.centers = {row.sensor_id: np.array([row.x_mm, -row.y_mm])
                        for row in provider.get_geometry().coordinates}
        self.metadata = provider.describe()

    def use_video_geometry(
        self,
        centers: dict[str, np.ndarray],
        *,
        metadata: dict[str, object] | None = None,
    ) -> dict[str, object]:
        self.centers = {sensor_id: np.asarray(point) for sensor_id, point in centers.items()}
        self.metadata = dict(metadata or {})
        return self.metadata

    def reset_geometry_provider(self) -> None:
        self.centers = None
        self.metadata = None

    def current_geometry_metadata(self) -> dict[str, object]:
        return dict(self.metadata or {"source_kind": "workbook"})


def _synthetic_video(path: Path, frames: int = 18) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    width, height = 352, 256
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (width, height),
    )
    if not writer.isOpened():
        pytest.skip("OpenCV cannot create a local MPEG-4 synthetic tracking fixture")

    initial: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for frame_index in range(frames):
        image = np.full((height, width, 3), 24, dtype=np.uint8)
        for holder_index, sensor_id in enumerate(SENSOR_IDS):
            horizontal = 94 + (holder_index % 3) * 19 + frame_index
            upper = 29 + holder_index * 26
            lower = upper + 13
            cv2.line(image, (horizontal, lower), (horizontal, upper), (225, 240, 245), 2)
            cv2.rectangle(image, (horizontal - 5, upper - 4), (horizontal + 5, upper + 3), (40, 210, 90), 1)
            cv2.rectangle(image, (horizontal - 5, lower - 3), (horizontal + 5, lower + 4), (230, 80, 35), 1)
            cv2.circle(image, (horizontal + 7, upper + 7), 2, (250, 250, 70), -1)
            if frame_index == 0:
                initial[sensor_id] = (
                    np.asarray((horizontal, lower), dtype=float),
                    np.asarray((horizontal, upper), dtype=float),
                )
        writer.write(image)
    writer.release()
    return initial


def _configure_profile(tab: VideoTrackingWorkbench) -> None:
    tab.edge_height_mm.setValue(20.0)
    tab.offset_parallel_mm.setValue(1.5)
    tab.offset_normal_mm.setValue(4.0)
    tab.geometry_verified.setChecked(True)


def test_video_header_omits_holder_proxy_badge_but_keeps_alignment(qtbot, tmp_path):
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    assert not hasattr(tab, "evidence_badge")
    assert not any("HOLDER PROXY" in label.text() for label in tab.findChildren(QLabel))
    assert tab.alignment_badge.text() == "Not Aligned"
    assert not tab.alignment_badge.isHidden()
    tab.shutdown()


def test_video_crop_and_jump_preserve_source_timeline(qtbot, tmp_path):
    folder = tmp_path / "measurments" / "video"
    folder.mkdir(parents=True)
    source = folder / "E1.mp4"
    _synthetic_video(source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    times = tab._timestamps.copy()
    tab.crop_start_input.setText("3")
    tab.crop_end_input.setText("10")
    tab.confirm_crop_button.click()
    assert tab._analysis_bounds() == (3, 10)
    assert (tab.start_frame_spin.value(), tab.stop_frame_spin.value()) == (3, 10)
    assert (tab.frame_slider.minimum(), tab.frame_slider.maximum()) == (3, 10)
    assert tab._frame_index == 3
    tab.jump_frame_input.setText("8")
    qtbot.keyClick(tab.jump_frame_input, Qt.Key.Key_Return)
    assert tab._frame_index == 8
    assert not tab._play_timer.isActive()
    tab.step_frame(100)
    assert tab._frame_index == 10
    tab.step_frame(-100)
    assert tab._frame_index == 3
    np.testing.assert_array_equal(tab._timestamps, times)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    tab.reset_crop_button.click()
    assert tab._analysis_bounds() == (0, len(times) - 1)
    assert tab._frame_index == 0


def test_video_crop_rejects_invalid_and_busy_changes(qtbot, tmp_path):
    folder = tmp_path / "measurments" / "video"
    folder.mkdir(parents=True)
    _synthetic_video(folder / "E1.mp4")
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    original = tab._analysis_bounds()
    for start, end in (("bad", "10"), ("8", "3"), ("-1", "5"), ("3", "9999"), ("3", "3")):
        tab.crop_start_input.setText(start)
        tab.crop_end_input.setText(end)
        tab._confirm_video_crop()
        assert tab._analysis_bounds() == original
    tab.crop_start_input.setText("3")
    tab.crop_end_input.setText("10")
    tab._active_worker = object()
    try:
        tab._confirm_video_crop()
        assert tab._analysis_bounds() == original
    finally:
        tab._active_worker = None
    tab._confirm_video_crop()
    for target in ("bad", "2", "11"):
        before = tab._frame_index
        tab.jump_frame_input.setText(target)
        tab._jump_to_source_frame()
        assert tab._frame_index == before


def test_video_crop_uses_persisted_markers_and_preserves_reference(qtbot, tmp_path):
    folder = tmp_path / "measurments" / "video"
    folder.mkdir(parents=True)
    edges = _synthetic_video(folder / "E1.mp4")
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    _configure_profile(tab)
    _map_edges(tab, edges)
    original_reference = tab._annotation_frame_index
    tab.crop_start_input.setText("3")
    tab.crop_end_input.setText("10")
    tab._confirm_video_crop()
    assert tab._annotation_frame_index == original_reference
    assert not tab.track_button.isEnabled()
    saved = tab.save_session(tmp_path / "crop_session.json")
    tab._reset_video_crop()
    tab.load_session(saved)
    assert tab._analysis_bounds() == (3, 10)
    assert tab.crop_start_input.text() == "3"
    assert tab.crop_end_input.text() == "10"
    assert tab.start_frame_spin.value() == 3
    assert tab.stop_frame_spin.value() == 10
    assert tab._annotation_frame_index == original_reference
    assert not tab.track_button.isEnabled()


def _map_edges(tab: VideoTrackingWorkbench, edges: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    tab.use_current_reference_frame()
    for sensor_id, (lower, upper) in edges.items():
        tab.canvas.set_edge(sensor_id, lower, upper)


def _matched_tracking_tab(
    qtbot,
    tmp_path: Path,
    *,
    direction: str = "F-to-E",
) -> tuple[VideoTrackingWorkbench, dict[str, tuple[np.ndarray, np.ndarray]], TrialRecord]:
    video_folder = tmp_path / "measurments" / "video"
    video_folder.mkdir(parents=True)
    video = video_folder / "E1.mp4"
    edges = _synthetic_video(video)
    trial = TrialRecord(
        trial_id="E1_2" if direction == "F-to-E" else "E1_1",
        series="E1",
        direction=direction,
        duration_s=0.4,
        sampling_hz=30.0,
    )
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter(), (trial,))
    qtbot.addWidget(tab)
    assert tab.video_path == video.resolve()
    assert tab.trial_combo.currentData() == trial.trial_id
    _configure_profile(tab)
    _map_edges(tab, edges)
    tab.stop_frame_spin.setValue(12)
    with qtbot.waitSignal(tab.trackingCompleted, timeout=15000):
        assert tab.start_tracking()
    qtbot.waitUntil(lambda: tab._active_worker is None, timeout=5000)
    return tab, edges, trial


def _matching_imu_result(tab: VideoTrackingWorkbench, trial: TrialRecord) -> RunResult:
    tracking = tab.tracking_result
    assert tracking is not None
    reference = len(tracking.frame_indices) - 1 if trial.direction == "F-to-E" else 0
    video_positions = holder_relative_positions(
        tracking,
        tracking.profile,
        reference_index=reference,
        x_anterior_sign=int(tab.camera_anterior_sign.currentData()),
    )
    imu_ids = tuple(reversed(tracking.sensor_ids))
    order = [tracking.sensor_ids.index(sensor_id) for sensor_id in imu_ids]
    imu_positions_xy = video_positions[:, order]
    imu_positions = np.pad(imu_positions_xy, ((0, 0), (0, 0), (0, 1)))
    geometric_angle = external_angle_from_positions(
        imu_positions_xy,
        sensor_ids=imu_ids,
        reference_index=reference,
    )
    published_model_angle = geometric_angle + 2.5
    video_rotation = holder_relative_orientation_changes_deg(
        tracking,
        reference_index=reference,
        x_anterior_sign=int(tab.camera_anterior_sign.currentData()),
    )
    imu_orientations = video_rotation[:, order]
    times = np.asarray(tracking.timestamps_s)
    from cervical_imu_lab.video.trial_alignment import capture_alignment, timeline_identity

    alignment = capture_alignment(trial.trial_id, times, "a" * 64, 0., {
        "path": str(tab.video_path), "sha256": tab._video_sha256,
        "timeline": timeline_identity(tab._timestamps),
    })
    return RunResult(
        generation_id=1,
        run_id="matched-video-scientific-regression",
        context={"trial_video_alignments": {trial.trial_id: alignment}},
        mode=RunMode.PREVIEW,
        evidence_tier=EvidenceTier.EXPLORATORY,
        algorithm_name="scientific-test-fixture",
        algorithm_version="1",
        frame="physiological_s8_relative",
        position_unit="mm",
        angle_unit="deg",
        time_s=times,
        positions=imu_positions,
        orientations_deg=imu_orientations,
        signal_series={"published external-angle model tangent": published_model_angle},
        trial_series={trial.trial_id: published_model_angle},
        metrics={},
        diagnostics={
            "active_trial": trial.trial_id,
            "sensor_ids": list(imu_ids),
            "per_trial_summary": {
                trial.trial_id: {
                    "curve_reference_sample": "end" if trial.direction == "F-to-E" else "start",
                    "sensor_ids_base_to_tip": list(imu_ids),
                }
            },
        },
        parameters={},
        arrays={
            f"trial_native_time::{trial.trial_id}": times,
            f"trial_native_external_angle::{trial.trial_id}": published_model_angle,
        },
    )


def test_completed_mov_tracking_retains_native_evidence_without_retired_bridge(qtbot, tmp_path: Path) -> None:
    tab, _edges, trial = _matched_tracking_tab(qtbot, tmp_path)
    result = tab.tracking_result
    assert result is not None and tab._reader is not None and tab.video_path is not None
    mov = tab.video_path.with_suffix(".MOV")
    mov.write_bytes(tab.video_path.read_bytes())
    source_hash = hashlib.sha256(mov.read_bytes()).hexdigest()
    tab._video_path = mov.resolve()
    tab._video_sha256 = source_hash
    tab._reader.metadata = replace(
        tab._reader.metadata,
        source_path=str(mov.resolve()),
        source_sha256=source_hash,
        source_size_bytes=mov.stat().st_size,
        source_mtime_ns=mov.stat().st_mtime_ns,
    )

    assert not hasattr(tab, "_stage_k_tracking_candidate")
    assert not hasattr(tab, "stageKTrackingReady")
    assert tab.tracking_result is result
    np.testing.assert_array_equal(result.timestamps_s, tab._timestamps[result.frame_indices])
    assert tab._reader.metadata.source_sha256 == source_hash
    assert tab._reader.metadata.presentation_pts[: result.frame_count]
    assert tab.trial_combo.currentData() == trial.trial_id
    assert hasattr(tab, "validation_layout")  # Video Stage E remains available.
    tab.shutdown()


def test_cross_backend_disagreement_only_schedules_review(qtbot, tmp_path: Path) -> None:
    tab, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    first = tab.tracking_result
    assert first is not None
    endpoints = np.asarray(first.endpoints_xy).copy()
    centers = np.asarray(first.centers_xy).copy()
    endpoints[:, 0, :, 0] += 6.0
    centers[:, 0, 0] += 6.0
    second = replace(
        first,
        backend_id="offline_multipass_klt_ecc",
        endpoints_xy=endpoints,
        centers_xy=centers,
    )

    candidates = _tracking_disagreement_review_candidates(first, second)

    assert len(candidates) == first.frame_count
    assert {item["sensor_id"] for item in candidates} == {"S1"}
    assert all(item["action"] == "investigator_review_requested" for item in candidates)
    assert all(item["trackers_averaged"] is False for item in candidates)
    assert all(item["accuracy_claimed"] is False for item in candidates)
    tab.shutdown()


def test_video_tab_preserves_active_indices_without_retired_workspaces(
    qtbot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "CERVICAL_IMU_NEURAL_RUNTIME_ROOT",
        str(tmp_path / "intentionally-empty-runtime-root"),
    )
    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    qtbot.addWidget(window)

    assert [window.tabs.tabText(index) for index in range(window.tabs.count())] == [
        "Sessions", "Data", "Processing", "Video", "3D", "Methods", "Analysis",
    ]
    assert window.model3d_workspace is window.tabs.widget(4)
    assert window.methods_workspace is window.tabs.widget(5)
    assert window.video_tracking_tab is window.tabs.widget(3)
    assert not hasattr(window, "stage_k_tab")
    assert not hasattr(window, "stage14_tab")
    assert not hasattr(window, "publications2_tab")
    tab = window.video_tracking_tab
    assert tab.edge_height_mm.value() == 0.0
    assert not tab.geometry_verified.isChecked()
    assert not tab.track_button.isEnabled()
    assert not tab.apply_geometry_button.isEnabled()
    assert tab.backend_combo.count() == 12
    choices = [tab.backend_combo.itemData(index) for index in range(tab.backend_combo.count())]
    assert [entry["id"] for entry in choices[:3]] == [
        "klt",
        "advanced_klt",
        "offline_multipass_klt_ecc",
    ]
    assert {entry["id"] for entry in choices[3:]} == {
        "tapir", "bootstapir", "tapir_online", "bootstapir_online", "tapnext", "cotracker3",
        "spatialtrackerv2", "tapnext_base", "bootstapnext",
    }
    assert [entry["available"] for entry in choices] == [
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]
    assert "rigid holder patch" in tab.backend_combo.currentText().lower()
    assert tab.patch_feature_spin.value() == 24
    assert tab.patch_depth_spin.value() == 7
    assert tab.reference_lock_checkbox.isChecked()
    assert tab.reference_interval_spin.value() == 12
    assert not tab.dense_edge_refinement_checkbox.isChecked()
    assert not tab.use_temporal_smoothing_checkbox.isChecked()
    assert tab.use_temporal_smoothing_checkbox.isEnabled()
    assert not hasattr(tab, "rigid_geometry_assistance_checkbox")
    assert not hasattr(tab, "ab_geometry_a_combo")
    assert not hasattr(tab, "ab_geometry_b_combo")
    advanced_index = next(
        index
        for index, entry in enumerate(choices)
        if entry["id"] == "advanced_klt"
    )
    tab.backend_combo.setCurrentIndex(advanced_index)
    assert tab.backend_combo.currentText() == "Advanced KLT"
    assert tab.use_temporal_smoothing_checkbox.isEnabled()
    assert tab.use_temporal_smoothing_checkbox.isChecked()
    assert not tab.reference_lock_checkbox.isEnabled()
    assert not tab.reference_interval_spin.isEnabled()
    offline_index = next(
        index
        for index, entry in enumerate(choices)
        if entry["id"] == "offline_multipass_klt_ecc"
    )
    tab.backend_combo.setCurrentIndex(offline_index)
    assert tab.backend_combo.currentText() == "Offline Multipass KLT/ECC"
    assert tab.multipass_representation_combo.isEnabled()
    assert tab.multipass_representation_combo.currentData() == "fused"
    assert not tab.use_temporal_smoothing_checkbox.isEnabled()
    assert tab.main_splitter.orientation() is Qt.Orientation.Horizontal
    assert tab.video_splitter.orientation() is Qt.Orientation.Vertical
    assert tab.analysis_tabs.count() == 8
    assert tab.analysis_tabs.tabText(5) == "Neutral reference / cycles"
    assert tab.analysis_tabs.tabText(6) == "Preprocessing A/B"
    assert tab.analysis_tabs.tabText(7) == "Stage E validation"
    assert "orientation" in tab.analysis_tabs.tabText(3).lower()
    assert "resize" in tab.video_splitter.handle(1).toolTip().lower()
    window.close()


def test_holder_annotation_section_collapses_and_enlarges_analysis(
    qtbot,
    tmp_path: Path,
) -> None:
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    tab.resize(1280, 820)
    tab.show()
    qtbot.wait(20)

    expanded_sizes = tab.video_splitter.sizes()
    assert tab.video_section.title_label.text() == "Video"
    tab.video_section.toggle_button.click()
    qtbot.wait(20)
    collapsed_sizes = tab.video_splitter.sizes()

    assert tab.video_section.is_collapsed
    assert tab.video_section.content_widget.isHidden()
    assert tab.video_section.toggle_button.text() == "Expand"
    assert collapsed_sizes[0] < expanded_sizes[0]
    assert collapsed_sizes[1] > expanded_sizes[1]

    tab.video_section.toggle_button.click()
    qtbot.wait(20)
    assert not tab.video_section.is_collapsed
    assert not tab.video_section.content_widget.isHidden()

    restored_sizes = tab.video_splitter.sizes()
    tab.analysis_section.toggle_button.click()
    qtbot.wait(20)
    collapsed_analysis_sizes = tab.video_splitter.sizes()
    assert tab.analysis_section.is_collapsed
    assert tab.analysis_section.content_widget.isHidden()
    assert tab.analysis_section.toggle_button.text() == "Expand"
    assert collapsed_analysis_sizes[0] > restored_sizes[0]
    assert collapsed_analysis_sizes[1] < restored_sizes[1]

    tab.analysis_section.toggle_button.click()
    qtbot.wait(20)
    assert not tab.analysis_section.is_collapsed
    assert not tab.analysis_section.content_widget.isHidden()
    tab.shutdown()


@pytest.mark.parametrize("backend_id", ("klt", "advanced_klt"))
def test_reviewed_klt_keyframe_promotes_only_manually_edited_drafts(
    qtbot, tmp_path: Path, backend_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    backend_index = next(
        index
        for index in range(tab.backend_combo.count())
        if (tab.backend_combo.itemData(index) or {}).get("id") == backend_id
    )
    tab.backend_combo.setCurrentIndex(backend_index)
    tab._annotation_frame_index = 0
    tab._frame_index = 4
    tab.start_frame_spin.setMaximum(8)
    tab.stop_frame_spin.setMaximum(8)
    tab.start_frame_spin.setValue(0)
    tab.stop_frame_spin.setValue(8)
    tab._tracking_result = object()
    monkeypatch.setattr(tab, "_update_action_state", lambda *_args: None)
    # This promotion-only test uses a sentinel, not a renderable TrackingResult.
    monkeypatch.setattr(tab, "_refresh_annotation_table", lambda: None)
    tab._corrections[4] = {
        "S1": {
            "visible": True,
            "lower_xy": (10.0, 20.0),
            "upper_xy": (10.0, 10.0),
            "source": "investigator_manual_keyframe_draft",
            "reviewed_keyframe": False,
        },
        # A visible automatic overlay must not be relabelled as investigator
        # evidence merely because the Add/update button was pressed.
        "S2": {
            "visible": True,
            "lower_xy": (20.0, 20.0),
            "upper_xy": (20.0, 10.0),
            "source": "tracker_prediction",
            "reviewed_keyframe": False,
        },
        # Previously reviewed evidence remains reviewed but is not counted as
        # a new manual correction in this action.
        "S3": {
            "visible": True,
            "lower_xy": (30.0, 20.0),
            "upper_xy": (30.0, 10.0),
            "source": "investigator_reviewed_keyframe",
            "reviewed_keyframe": True,
        },
    }

    tab._store_reviewed_keyframe()

    assert tab._corrections[4]["S1"]["source"] == "investigator_reviewed_keyframe"
    assert tab._corrections[4]["S1"]["reviewed_keyframe"] is True
    assert tab._corrections[4]["S2"]["source"] == "tracker_prediction"
    assert tab._corrections[4]["S2"]["reviewed_keyframe"] is False
    reviewed = tab._advanced_reviewed_keyframes()[4]
    assert tuple(edge.sensor_id for edge in reviewed) == ("S1", "S3")
    assert "frame 4: 2/8 holders" in tab.keyframe_status.text()
    tab.shutdown()


def test_annotation_canvas_maps_both_visible_endpoints_from_real_mouse_clicks(qtbot) -> None:
    canvas = VideoAnnotationCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(480, 320)
    canvas.show()
    canvas.set_frame(np.zeros((240, 320, 3), dtype=np.uint8), fit=True)
    QApplication.processEvents()
    canvas.fit_frame()

    lower = canvas.mapFromScene(80.0, 160.0)
    upper = canvas.mapFromScene(80.0, 120.0)
    qtbot.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=lower)
    qtbot.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=upper)

    assert canvas.completed_sensor_ids() == ("S1",)
    mapped_lower, mapped_upper = canvas.annotation_edges()["S1"]
    np.testing.assert_allclose(mapped_lower, (80.0, 160.0), atol=2.0)
    np.testing.assert_allclose(mapped_upper, (80.0, 120.0), atol=2.0)
    assert canvas.active_sensor == "S2"
    assert canvas.active_endpoint == "lower"


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("mapping_active", [False, True])
def test_roi_overlay_allows_endpoint_drag_without_placing_points(qtbot, locked, mapping_active):
    canvas = VideoAnnotationCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(640, 480)
    canvas.show()
    canvas.set_frame(np.zeros((240, 320, 3), dtype=np.uint8), fit=True)
    canvas.set_edge("S3", (100.0, 120.0), (100.0, 90.0))
    canvas.set_roi((60, 50, 140, 140), locked=locked)
    canvas.set_mapping_target("S1" if mapping_active else None)
    QApplication.processEvents()
    canvas.fit_frame()
    before = canvas.annotation_edges()
    placed = []
    canvas.endpointPlaced.connect(lambda *args: placed.append(args))
    start = canvas.mapFromScene(QPointF(100.0, 120.0))
    end = canvas.mapFromScene(QPointF(110.0, 125.0))
    qtbot.mousePress(canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(canvas.viewport(), end)
    qtbot.mouseRelease(canvas.viewport(), Qt.MouseButton.LeftButton, pos=end)
    QApplication.processEvents()
    assert not placed
    assert tuple(canvas.annotation_edges()) == ("S3",)
    lower, upper = canvas.annotation_edges()["S3"]
    np.testing.assert_allclose(lower, (110.0, 125.0), atol=1.0)
    np.testing.assert_array_equal(upper, before["S3"][1])


@pytest.mark.parametrize("with_roi", [False, True])
@pytest.mark.parametrize("previous_mapping_active", [False, True])
def test_loaded_map_stays_in_edit_mode_and_drag_roundtrips(
    qtbot, tmp_path, with_roi, previous_mapping_active
):
    video = tmp_path / "remap.mp4"
    edges = _synthetic_video(video, frames=9)
    source = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(source)
    assert source.open_video(video)
    _configure_profile(source)
    _map_edges(source, edges)
    if with_roi:
        source.canvas.set_roi((70, 15, 95, 230), locked=True)
        source.roi_lock_checkbox.setChecked(True)
    saved = source.save_session(tmp_path / "original.json")
    original_bytes = saved.read_bytes()
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    tab.resize(1700, 1000)
    tab.show()
    tab.canvas.set_mapping_target("S5" if previous_mapping_active else None, "upper")
    tab.load_session(saved)
    QApplication.processEvents()
    tab.canvas.fit_frame()
    assert tab.canvas.active_sensor is None
    assert not tab.canvas._mapping_enabled
    assert not tab.canvas._roi_drawing_enabled
    tab.holder_table.setCurrentCell(2, 0)
    assert tab.canvas.active_sensor is None  # Selecting mapped S3 must not arm placement.
    before = tab.canvas.annotation_edges()
    placed = []
    tab.canvas.endpointPlaced.connect(lambda *args: placed.append(args))
    qtbot.mouseClick(tab.canvas.viewport(), Qt.MouseButton.LeftButton,
                     pos=tab.canvas.mapFromScene(220.0, 130.0))
    handle = tab.canvas._handles[("S3", "lower")]
    start = tab.canvas.mapFromScene(handle.pos())
    end = tab.canvas.mapFromScene(handle.pos() + QPointF(5.0, 3.0))
    qtbot.mousePress(tab.canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(tab.canvas.viewport(), end)
    qtbot.mouseRelease(tab.canvas.viewport(), Qt.MouseButton.LeftButton, pos=end)
    QApplication.processEvents()
    assert not placed
    after = tab.canvas.annotation_edges()
    assert not np.allclose(after["S3"][0], before["S3"][0])
    for sensor, pair in before.items():
        np.testing.assert_array_equal(after[sensor][1], pair[1])
        if sensor != "S3":
            np.testing.assert_array_equal(after[sensor][0], pair[0])
    edited = tab.save_session(tmp_path / "edited.json")
    tab.load_session(edited)
    for sensor, pair in after.items():
        np.testing.assert_array_equal(tab.canvas.annotation_edges()[sensor], pair)
    assert saved.read_bytes() == original_bytes
    source.shutdown()
    tab.shutdown()


def test_mapping_missing_holder_never_advances_into_existing_edges(qtbot):
    canvas = VideoAnnotationCanvas()
    qtbot.addWidget(canvas)
    for sensor in SENSOR_IDS:
        if sensor != "S3":
            canvas.set_edge(sensor, (100.0, 120.0), (100.0, 90.0), emit=False)
    canvas.set_mapping_target("S3", "lower")
    canvas._place_endpoint(np.array([110.0, 120.0]))
    canvas._place_endpoint(np.array([110.0, 90.0]))
    assert canvas.active_sensor is None
    assert canvas.completed_sensor_ids() == SENSOR_IDS


def test_scientific_video_requires_documented_dimensions_and_eight_observed_edges(
    qtbot, tmp_path: Path
) -> None:
    video = tmp_path / "synthetic.mp4"
    edges = _synthetic_video(video)
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    assert tab.open_video(video)
    assert tab._reader.metadata.backend == "PyAV"
    assert len(tab._timestamps) == 18

    _map_edges(tab, edges)
    assert len(tab.canvas.completed_sensor_ids()) == 8
    assert not tab.track_button.isEnabled()
    tab.edge_height_mm.setValue(20.0)
    assert not tab.track_button.isEnabled()
    tab.geometry_verified.setChecked(True)
    assert tab.track_button.isEnabled()

    holder_edges = tab.holder_edges()
    assert tuple(edge.sensor_id for edge in holder_edges) == SENSOR_IDS
    assert tab.holder_profile().edge_height_mm == 20.0
    centers = tab._current_metric_centers()
    np.testing.assert_array_equal(centers["S8"], (0.0, 0.0))
    assert centers["S1"][1] > centers["S8"][1]
    tab.shutdown()


def test_blinded_mov_validation_reviews_never_become_tracking_keyframes(
    qtbot, tmp_path: Path
) -> None:
    video = tmp_path / "measurments" / "video" / "E1.MOV"
    video.parent.mkdir(parents=True)
    edges = _synthetic_video(video)
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    assert tab.open_video(video)

    tab.use_current_reference_frame()
    tab.canvas.set_edge("S8", *edges["S8"], emit=False)
    original_reference = tab.annotation_frame_index
    tab.validation_mode_checkbox.setChecked(True)
    assert tab._validation_annotation_mode
    assert not tab.source_combo.isEnabled()
    assert not tab.track_button.isEnabled()

    for sensor_id in ("S1", "S2"):
        lower, upper = edges[sensor_id]
        tab.canvas.set_edge(sensor_id, lower, upper)
    tab.validation_reviewer_edit.setText("reviewer-A")
    tab.validation_session_edit.setText("blind-repeat-0")
    tab.validation_repeat_spin.setValue(0)
    tab.validation_stratum_combo.setCurrentIndex(
        tab.validation_stratum_combo.findData("clean_visible")
    )
    tab._save_validation_frame()

    assert len(tab._validation_reviews) == 8
    assert sum(review.visibility.value == "visible" for review in tab._validation_reviews) == 2
    assert sum(review.visibility.value == "ambiguous" for review in tab._validation_reviews) == 6
    assert all(review.blinded_to_method_output for review in tab._validation_reviews)
    assert tab._corrections == {}
    assert tab.annotation_frame_index == original_reference
    evidence = tab.session_payload()["stage_e_manual_evidence"]
    assert len(evidence["reviews"]) == 8
    assert evidence["isolated_from_tracker_keyframes"] is True
    assert evidence["imu_used_for_selection"] is False

    tab.validation_mode_checkbox.setChecked(False)
    assert not tab._validation_annotation_mode
    assert "S8" in tab.canvas.annotation_edges()
    session_path = tmp_path / "blinded-stage-e-session.json"
    tab.save_session(session_path)

    restored = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(restored)
    restored.load_session(session_path)
    assert len(restored._validation_reviews) == 8
    assert restored._validation_reviews[0].frame_key.source_video_sha256 == tab._video_sha256
    assert restored._validation_review_metadata[0]["stratum"] == "clean_visible"
    restored.shutdown()
    tab.shutdown()


def test_offline_roi_temporal_neutral_and_paired_preprocessing_ab_are_integrated(
    qtbot, tmp_path: Path
) -> None:
    tab, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path, direction="E-to-F")
    baseline_result = tab.tracking_result
    assert baseline_result is not None
    assert tab.preprocessing_profile_combo.findData("classical_gray") >= 0
    assert tab.preprocessing_profile_combo.findData("classical_edge_distance") >= 0

    tab.canvas.set_roi((70.0, 12.0, 125.0, 230.0), locked=True)
    tab.roi_lock_checkbox.setChecked(True)
    tab.stationary_margin_spin.setValue(1)
    markers = {
        "analysis_start": 0,
        "neutral_start": 0,
        "neutral_reference": 1,
        "neutral_end": 2,
        "movement_onset": 3,
        "movement_end": 10,
        "analysis_stop": 12,
    }
    for name, value in markers.items():
        tab.marker_spins[name].setValue(value)

    profile_index = tab.preprocessing_profile_combo.findData("classical_clahe")
    tab.preprocessing_profile_combo.setCurrentIndex(profile_index)
    tab.preprocessing_scale_combo.setCurrentIndex(
        tab.preprocessing_scale_combo.findData(2.0)
    )
    config = tab._preprocessing_config()
    assert config.profile.value == "classical_gray_clahe"
    assert config.mode.value == "offline_full_sequence"
    assert config.roi_upright_xywh is not None
    assert config.output_size_wh == (
        config.roi_upright_xywh[2] * 2,
        config.roi_upright_xywh[3] * 2,
    )
    selection = tab._temporal_selection()
    assert selection is not None
    assert selection.neutral_reference.frame_index == 1
    assert selection.analysis_stop.frame_index == 12

    tab._propose_neutral_and_cycles()
    assert tab._neutral_analysis is not None
    assert tuple(tab._neutral_analysis.neutral.sample_frame_indices) == (0, 1, 2)
    assert tab._neutral_analysis.position_delta_xy.shape == (13, 8, 2)

    tab.ab_profile_a_combo.setCurrentIndex(tab.ab_profile_a_combo.findData("off"))
    tab.ab_profile_b_combo.setCurrentIndex(
        tab.ab_profile_b_combo.findData("classical_clahe")
    )
    assert tab.start_ab_comparison()
    qtbot.waitUntil(
        lambda: tab._active_worker is None and bool(tab._ab_results),
        timeout=20000,
    )
    assert tab.tracking_result is baseline_result
    paired = next(iter(tab._ab_results.values()))
    assert paired.metrics["same_source_sha256"] is True
    assert paired.metrics["source_frames_and_pts_identical"] is True
    assert paired.metrics["uses_imu_for_selection"] is False
    assert tab.ab_review_checkbox.isChecked()
    assert tab.video_view_stack.currentWidget() is tab.paired_review
    assert tab._selected_ab_result() is paired
    tab.show_frame(4)
    displayed = tab._reader.frame(4)
    assert tab.paired_review.synchronized_position() == (
        4,
        int(displayed.pts),
        pytest.approx(float(displayed.timestamp_s)),
    )
    assert tab.paired_review.branch_has_frame("A")
    assert tab.paired_review.branch_has_frame("B")
    snapshot_a = tab.paired_review.branch_observation_snapshot("A")
    snapshot_b = tab.paired_review.branch_observation_snapshot("B")
    assert snapshot_a["visibility"]
    assert snapshot_b["visibility"]
    assert set(snapshot_a["visibility"]) == set(paired.review.sensor_ids)
    assert set(snapshot_b["visibility"]) == set(paired.review.sensor_ids)
    payload = tab.session_payload()
    assert payload["video_selection"]["transformations_are_separate"] is True
    assert payload["video_selection"]["source_video_trimmed_or_reencoded"] is False
    assert payload["preprocessing"]["configuration_sha256"] == config.configuration_sha256
    assert payload["neutral_reference_analysis"]["cycles_forced_through_neutral"] is False

    session_path = tmp_path / "paired-review-session.json"
    tab.save_session(session_path)
    saved = json.loads(session_path.read_text(encoding="utf-8"))["ui_state"]
    saved_pair = saved["paired_ab"][paired.run_id]
    artifact = saved_pair["artifact"]
    assert artifact["run_id"] == paired.run_id
    assert len(artifact["metadata_sha256"]) == 64
    assert len(artifact["arrays_sha256"]) == 64
    assert (session_path.parent / artifact["metadata_path"]).is_file()
    assert (session_path.parent / artifact["arrays_path"]).is_file()

    restored = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(restored)
    restored.load_session(session_path)
    restored_pair = restored._selected_ab_result()
    assert restored_pair is not None
    assert restored_pair.run_id == paired.run_id
    assert restored_pair.result_a is None and restored_pair.result_b is None
    assert restored_pair.review is not None
    assert restored.ab_review_checkbox.isChecked()
    restored.show_frame(4)
    assert restored.paired_review.branch_has_frame("A")
    assert restored.paired_review.branch_has_frame("B")
    np.testing.assert_allclose(
        restored_pair.review.series["centers_px"].values_a,
        paired.review.series["centers_px"].values_a,
        equal_nan=True,
    )
    restored.shutdown()

    arrays_path = session_path.parent / artifact["arrays_path"]
    arrays_path.write_bytes(arrays_path.read_bytes() + b"tampered")
    rejected = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(rejected)
    with pytest.raises(ValueError, match="arrays checksum mismatch"):
        rejected.load_session(session_path)
    rejected.shutdown()
    tab.shutdown()


def test_dual_ab_review_clears_branch_missingness_and_all_state_on_source_switch(
    qtbot, tmp_path: Path
) -> None:
    tab, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path, direction="E-to-F")
    tab.ab_profile_a_combo.setCurrentIndex(tab.ab_profile_a_combo.findData("off"))
    tab.ab_profile_b_combo.setCurrentIndex(
        tab.ab_profile_b_combo.findData("classical_clahe")
    )
    assert tab.start_ab_comparison()
    qtbot.waitUntil(
        lambda: tab._active_worker is None and bool(tab._ab_results),
        timeout=20000,
    )
    paired = tab._selected_ab_result()
    assert paired is not None and paired.review is not None

    selected: tuple[int, int, int] | None = None
    for column in range(len(paired.review.sensor_ids)):
        rows = np.flatnonzero(np.asarray(paired.review.pair_valid)[:, column])
        if rows.size >= 2:
            selected = (int(rows[0]), int(rows[1]), column)
            break
    assert selected is not None, "synthetic fixture needs two common-valid observations"
    previous_row, missing_row, column = selected
    sensor_id = paired.review.sensor_ids[column]

    tab.show_frame(int(paired.review.frame_indices[previous_row]))
    before_a = tab.paired_review.branch_observation_snapshot("A")
    before_b = tab.paired_review.branch_observation_snapshot("B")
    assert sensor_id in before_a["edges"]
    assert sensor_id in before_b["edges"]

    result_b = paired.result_b
    assert result_b is not None
    valid_b = np.asarray(result_b.valid, dtype=bool).copy()
    valid_b[missing_row, column] = False
    endpoint_observed = (
        None
        if result_b.endpoint_observed is None
        else np.asarray(result_b.endpoint_observed, dtype=bool).copy()
    )
    if endpoint_observed is not None:
        endpoint_observed[missing_row, column] = False
    observation_source = (
        None
        if result_b.observation_source is None
        else np.asarray(result_b.observation_source, dtype=np.str_).copy()
    )
    if observation_source is not None:
        observation_source[missing_row, column] = "missing"
    smoothed_endpoints = (
        None
        if result_b.smoothed_endpoints_xy is None
        else np.asarray(result_b.smoothed_endpoints_xy, dtype=float).copy()
    )
    smoothed_centers = (
        None
        if result_b.smoothed_centers_xy is None
        else np.asarray(result_b.smoothed_centers_xy, dtype=float).copy()
    )
    smoothed_orientation = (
        None
        if result_b.smoothed_orientation_rad is None
        else np.asarray(result_b.smoothed_orientation_rad, dtype=float).copy()
    )
    for smoothed in (smoothed_endpoints, smoothed_centers, smoothed_orientation):
        if smoothed is not None:
            smoothed[missing_row, column] = np.nan
    missing_b = replace(
        result_b,
        valid=valid_b,
        endpoint_observed=endpoint_observed,
        observation_source=observation_source,
        smoothed_endpoints_xy=smoothed_endpoints,
        smoothed_centers_xy=smoothed_centers,
        smoothed_orientation_rad=smoothed_orientation,
    )
    from cervical_imu_lab.video.ab_review import build_paired_ab_review

    missing_review = build_paired_ab_review(
        paired.result_a,
        missing_b,
        source_sha256_a=str(tab._video_sha256),
        source_sha256_b=str(tab._video_sha256),
        label_a=f"A · {paired.profile_a}",
        label_b=f"B · {paired.profile_b}",
        x_anterior_sign=int(tab.camera_anterior_sign.currentData()),
    )
    paired_with_gap = replace(paired, result_b=missing_b, review=missing_review)
    tab._ab_results[paired.run_id] = paired_with_gap

    missing_frame = int(missing_review.frame_indices[missing_row])
    tab.show_frame(missing_frame)
    after_a = tab.paired_review.branch_observation_snapshot("A")
    after_b = tab.paired_review.branch_observation_snapshot("B")
    assert after_a["visibility"][sensor_id] is True
    assert sensor_id in after_a["edges"]
    assert after_b["visibility"][sensor_id] is False
    assert sensor_id not in after_b["edges"]
    assert tab.paired_review.synchronized_position()[0] == missing_frame

    replacement_video = tmp_path / "replacement-source.mp4"
    _synthetic_video(replacement_video, frames=9)
    assert tab.open_video(replacement_video)
    assert tab._ab_results == {}
    assert not tab.ab_review_checkbox.isChecked()
    assert not tab.ab_review_checkbox.isEnabled()
    assert tab.ab_result_combo.count() == 1
    assert tab.ab_result_combo.currentData() is None
    assert tab.video_view_stack.currentWidget() is tab.single_video_page
    assert not tab.paired_review.branch_has_frame("A")
    assert not tab.paired_review.branch_has_frame("B")
    assert "no paired a/b result" in tab.ab_plot_label.text().lower()
    tab.shutdown()


def test_step_model_review_is_reachable_after_normal_video_without_ab_run(
    qtbot, tmp_path: Path
) -> None:
    model_folder = tmp_path / "measurments" / "3D models"
    model_folder.mkdir(parents=True)
    (model_folder / "Holder.STEP").write_text(
        "ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="ascii"
    )
    video = tmp_path / "source.mp4"
    _synthetic_video(video, frames=6)
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    assert tab.open_video(video)
    assert tab._ab_results == {}
    assert tab.prepare_model3d_button.isEnabled()

    tab.prepare_model3d_viewer()
    assert tab.model3d_review_checkbox.isChecked()
    assert not tab.ab_review_checkbox.isChecked()
    assert tab.video_view_stack.currentWidget() is tab.paired_review
    assert tab.paired_review.b_view_mode() == "model3d"
    assert "no model-pose sidecar" in tab.paired_review.model_viewer.frame_status.text().lower()

    class Provider:
        def frame_for(self, *, frame_index, pts, timestamp_s):
            return Model3DFrame(
                frame_index=frame_index,
                pts=pts,
                timestamp_s=timestamp_s,
                holders={"S8": HolderModelPose("S8", np.eye(4), "observed")},
            )

    tab.set_model3d_context(
        Provider(),
        source_sha256=str(tab._video_sha256),
        show=True,
    )
    tab.show_frame(2)
    assert tab._ab_results == {}
    assert tab.paired_review.model_viewer.current_frame is not None
    assert tab.paired_review.model_viewer.current_frame.frame_index == 2
    assert tab.paired_review.branch_has_frame("A")
    assert "diagnostic STEP model" in tab.frame_time_label.text()

    primary_result = SimpleNamespace(backend_id="test_tracking")
    tab._tracking_result = primary_result
    with qtbot.waitSignal(tab.model3dSidecarBuildRequested, timeout=1000) as requested:
        tab.request_model3d_sidecar_build()
    assert requested.args is not None
    assert requested.args[0]["tracking_result"] is primary_result
    assert requested.args[0]["offline_processing_required"] is True
    assert requested.args[0]["write_back_to_tracking_or_imu"] is False
    tab.shutdown()


def test_model3d_build_explains_missing_tracking_after_cad_review(qtbot, tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    _synthetic_video(video, frames=6)
    step_path = tmp_path / "Holder.step"
    step_path.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="ascii")
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    assert tab.open_video(video)
    viewer = tab.paired_review.model_viewer
    viewer.set_cad_source(step_path, units="mm")
    viewer.cad_point_spins["rear_edge_upper_xyz"][1].setValue(24.0)
    viewer.cad_facing_combo.setCurrentIndex(
        viewer.cad_facing_combo.findData("front_to_camera")
    )
    viewer.cad_anterior_axis_combo.setCurrentIndex(
        viewer.cad_anterior_axis_combo.findData("+X")
    )
    viewer.cad_cranial_axis_combo.setCurrentIndex(
        viewer.cad_cranial_axis_combo.findData("+Y")
    )

    viewer._review_cad_registration()

    assert viewer.cad_registration_payload()["review_state"] == "reviewed"
    assert not tab.build_model3d_sidecar_button.isEnabled()
    assert "complete holder-edge tracking" in viewer.frame_status.text().lower()
    assert "complete holder-edge tracking" in tab.build_model3d_sidecar_button.toolTip().lower()

    tab._tracking_result = SimpleNamespace(backend_id="test_tracking")
    tab._update_action_state()
    assert tab.build_model3d_sidecar_button.isEnabled()
    assert tab.build_model3d_sidecar_button.toolTip().startswith("Ready:")
    tab.shutdown()


@pytest.mark.skipif(
    not Path(r"C:\Program Files\FreeCAD 1.1\bin\FreeCADCmd.exe").is_file(),
    reason="FreeCADCmd is unavailable",
)
def test_real_step_model_sidecar_builds_attaches_and_survives_session_round_trip(
    qtbot, tmp_path: Path
) -> None:
    repository = Path(__file__).resolve().parents[2]
    source_step = repository / "measurments" / "3D models" / "Holder.STEP"
    assert source_step.is_file()
    model_folder = tmp_path / "measurments" / "3D models"
    model_folder.mkdir(parents=True)
    shutil.copy2(source_step, model_folder / "Holder.STEP")

    tab, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    tab.prepare_model3d_viewer()
    qtbot.waitUntil(
        lambda: tab._active_model3d_worker is None and tab._model3d_preview_mesh is not None,
        timeout=30000,
    )
    viewer = tab.paired_review.model_viewer
    tab._handle_cad_pick_requested("auto_bbox_preset")
    viewer.cad_facing_combo.setCurrentIndex(
        viewer.cad_facing_combo.findData("front_to_camera")
    )
    viewer.cad_anterior_axis_combo.setCurrentIndex(
        viewer.cad_anterior_axis_combo.findData("+X")
    )
    viewer.cad_cranial_axis_combo.setCurrentIndex(
        viewer.cad_cranial_axis_combo.findData("+Y")
    )
    viewer._review_cad_registration()
    assert viewer.cad_registration_payload()["review_state"] == "reviewed", viewer.frame_status.text()
    assert tab.build_model3d_sidecar_button.isEnabled()

    tab.request_model3d_sidecar_build()
    qtbot.waitUntil(
        lambda: tab._active_model3d_worker is None and tab._model3d_bundle is not None,
        timeout=30000,
    )
    bundle = tab._model3d_bundle
    assert bundle.mesh.mesh_source == "freecad_step"
    assert bundle.poses.tracking_result_sha256
    assert bundle.source_video_sha256 == tab._video_sha256
    assert tab.paired_review.b_view_mode() == "model3d"
    tab.show_frame(int(bundle.poses.frame_indices[1]))
    assert tab.paired_review.model_viewer.current_frame is not None
    assert tab.paired_review.model_viewer.current_frame.frame_index == int(
        bundle.poses.frame_indices[1]
    )
    viewer.azimuth_spin.setValue(27.0)

    session = tab.save_session(tmp_path / "holder_model_session.json")
    session_payload = json.loads(session.read_text(encoding="utf-8"))["ui_state"]
    artifact = session_payload["model3d_diagnostic"]["artifact"]
    assert Path(session.parent / artifact["path"]).is_file()
    assert bundle.bundle_sha256[:16] in str(artifact["path"])
    expected_bundle_sha = bundle.bundle_sha256

    tab.clear_model3d_context()
    viewer.azimuth_spin.setValue(0.0)
    assert tab._model3d_bundle is None
    tab.load_session(session)
    assert tab._model3d_bundle is not None
    assert tab._model3d_bundle.bundle_sha256 == expected_bundle_sha
    assert tab._model3d_bundle.mesh.mesh_source == "freecad_step"
    assert viewer.azimuth_spin.value() == pytest.approx(27.0)
    original_tracking = tab._tracking_result
    assert original_tracking is not None
    changed_confidence = np.asarray(original_tracking.confidence).copy()
    changed_confidence[0, 0] = max(0.0, changed_confidence[0, 0] - 0.01)
    tab._tracking_result = replace(original_tracking, confidence=changed_confidence)
    with pytest.raises(ValueError, match="another holder-tracking result"):
        tab.load_model3d_sidecar(session.parent / artifact["path"], show=False)
    tab._tracking_result = original_tracking
    tab.clear_annotations()
    assert tab._model3d_bundle is None
    assert not tab.model3d_review_checkbox.isEnabled()
    tab.shutdown()


def test_mapping_has_no_posture_requirement_and_camera_sign_is_independent(
    qtbot, tmp_path: Path
) -> None:
    video = tmp_path / "extension-reference.mp4"
    edges = _synthetic_video(video)
    adapter = _GeometryRecordingAdapter()
    tab = VideoTrackingWorkbench(tmp_path, adapter)
    qtbot.addWidget(tab)
    assert tab.open_video(video)
    _configure_profile(tab)
    _map_edges(tab, edges)

    assert tab.reference_posture.currentData() == "unknown"
    assert tab.reference_posture.isHidden()
    assert tab.apply_geometry_button.isEnabled()
    tab.reference_posture.setCurrentIndex(tab.reference_posture.findData("flexion"))
    assert tab.apply_geometry_button.isEnabled()
    assert tab.video_geometry_provider().describe()["reference_posture"] == "unknown"
    tab.reference_posture.setCurrentIndex(tab.reference_posture.findData("extension"))
    assert tab.apply_geometry_button.isEnabled()
    tab.show_frame(1)
    tab.use_current_reference_frame()
    assert tab.reference_posture.currentData() == "unknown"
    assert tab.apply_geometry_button.isEnabled()
    tab.show_frame(0)
    tab.use_current_reference_frame()
    assert tab.reference_posture.currentData() == "unknown"
    tab.reference_posture.setCurrentIndex(tab.reference_posture.findData("extension"))
    assert tab.apply_geometry_button.isEnabled()

    right = tab._current_metric_centers()
    facing_before = tab.facing_combo.currentData()
    tab.camera_anterior_sign.setCurrentIndex(tab.camera_anterior_sign.findData(-1))
    left = tab._current_metric_centers()
    for sensor_id in SENSOR_IDS:
        np.testing.assert_allclose(left[sensor_id][0], -right[sensor_id][0], atol=1.0e-9)
        np.testing.assert_allclose(left[sensor_id][1], right[sensor_id][1], atol=1.0e-9)
    assert tab.facing_combo.currentData() == facing_before

    assert tab.apply_video_geometry()
    assert adapter.metadata is not None
    assert adapter.metadata["reference_posture"] == "unknown"
    assert adapter.metadata["camera_anterior_x_sign"] == -1
    assert adapter.metadata["source_video_sha256"] == tab._video_sha256
    assert len(str(adapter.metadata["annotation_sha256"])) == 64
    assert len(str(adapter.metadata["holder_profile_sha256"])) == 64
    assert adapter.centers is not None
    np.testing.assert_array_equal(adapter.centers["S8"], (0.0, 0.0))
    tab.shutdown()


def test_background_klt_tracking_keeps_real_timestamps_and_missingness(qtbot, tmp_path: Path) -> None:
    video = tmp_path / "motion.mp4"
    edges = _synthetic_video(video)
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    assert tab.open_video(video)
    _configure_profile(tab)
    _map_edges(tab, edges)
    tab.stop_frame_spin.setValue(12)
    assert tab.track_button.isEnabled()

    with qtbot.waitSignal(tab.trackingCompleted, timeout=12000) as completed:
        assert tab.start_tracking()

    result = completed.args[0]
    assert result.backend_id == "klt"
    assert result.frame_count == 13
    np.testing.assert_allclose(result.timestamps_s, tab._timestamps[:13])
    np.testing.assert_array_equal(result.frame_indices, np.arange(13))
    assert result.valid.shape == (13, 8)
    assert "decoded frame presentation timestamp" in result.metadata["timestamp_evidence"]
    assert not result.metadata["independent_ground_truth"]
    assert tab.tracking_result is result
    assert tab._analysis_tracking_result() is result
    tab.use_temporal_smoothing_checkbox.setChecked(True)
    derived = tab._analysis_tracking_result()
    assert derived is not result
    assert derived.backend_id == "klt"
    assert derived.metadata["selected_representation"] == "temporally_smoothed_derived"
    np.testing.assert_array_equal(derived.valid, result.valid)
    np.testing.assert_array_equal(
        np.isnan(derived.endpoints_xy),
        np.isnan(result.endpoints_xy),
    )
    tab.use_temporal_smoothing_checkbox.setChecked(False)
    qtbot.waitUntil(lambda: tab._active_worker is None, timeout=3000)
    assert "availability" in tab.tracking_status.text()
    tab.shutdown()


def test_extension_direction_uses_end_anchor_matched_identities_and_equal_angle_estimands(
    qtbot, tmp_path: Path
) -> None:
    tab, _edges, trial = _matched_tracking_tab(qtbot, tmp_path, direction="F-to-E")
    tracking = tab.tracking_result
    assert tracking is not None
    assert np.all(tracking.valid[-1])
    tab.set_result(_matching_imu_result(tab, trial))

    assert tab._video_reference_sample() == (len(tracking.frame_indices) - 1, "end")
    assert tab._latest_angle_agreement is not None
    assert tab._latest_angle_agreement.summary.rmse < 1.0e-8
    assert tab._latest_spatial_agreement is not None
    for sensor_id in SENSOR_IDS:
        assert tab._latest_spatial_agreement.per_sensor[sensor_id].rmse < 1.0e-7
    assert tab._latest_orientation_agreement is not None
    for sensor_id in SENSOR_IDS:
        assert tab._latest_orientation_agreement.per_sensor[sensor_id].rmse < 1.0e-7
    assert not tab._latest_orientation_agreement.metadata["estimands_are_identical"]

    geometric = tab._imu_angle_series()
    model = tab._imu_model_angle_series()
    assert geometric is not None and model is not None
    np.testing.assert_allclose(model[1] - geometric[1], 2.5)
    assert "distinct estimands" in tab.orientation_metrics_label.text()
    assert "paired endpoint-chain" in tab.angle_metrics_label.text().lower()

    wrong = replace(
        _matching_imu_result(tab, trial),
        diagnostics={"active_trial": "E1_other", "sensor_ids": list(reversed(SENSOR_IDS))},
    )
    tab.set_result(wrong)
    assert tab._latest_angle_agreement is None
    assert tab._latest_spatial_agreement is None
    assert tab._latest_orientation_agreement is None
    assert "does not match active imu" in tab.angle_metrics_label.text().lower()
    tab.shutdown()


def test_hidden_holder_requires_fresh_endpoints_and_correction_splice_preserves_missingness(
    qtbot, tmp_path: Path
) -> None:
    tab, edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    result = tab.tracking_result
    assert result is not None
    hidden_column = result.sensor_ids.index("S3")
    valid = np.asarray(result.valid).copy()
    endpoints = np.asarray(result.endpoints_xy).copy()
    centers = np.asarray(result.centers_xy).copy()
    angles = np.asarray(result.orientation_rad).copy()
    confidence = np.asarray(result.confidence).copy()
    observed = np.asarray(result.endpoint_observed).copy()
    observation_source = np.asarray(result.observation_source).copy()
    smoothed_endpoints = np.asarray(result.smoothed_endpoints_xy).copy()
    smoothed_centers = np.asarray(result.smoothed_centers_xy).copy()
    smoothed_angles = np.asarray(result.smoothed_orientation_rad).copy()
    for sample in (3, 6):
        valid[sample, hidden_column] = False
        endpoints[sample, hidden_column] = np.nan
        centers[sample, hidden_column] = np.nan
        angles[sample, hidden_column] = np.nan
        confidence[sample, hidden_column] = 0.0
        observed[sample, hidden_column] = False
        observation_source[sample, hidden_column] = "missing"
        smoothed_endpoints[sample, hidden_column] = np.nan
        smoothed_centers[sample, hidden_column] = np.nan
        smoothed_angles[sample, hidden_column] = np.nan
    tab._tracking_result = replace(
        result,
        valid=valid,
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=angles,
        confidence=confidence,
        endpoint_observed=observed,
        observation_source=observation_source,
        smoothed_endpoints_xy=smoothed_endpoints,
        smoothed_centers_xy=smoothed_centers,
        smoothed_orientation_rad=smoothed_angles,
    )
    tab.show_frame(6)
    assert not tab.canvas.is_holder_visible("S3")
    assert "S3" not in tab.canvas.completed_sensor_ids()
    tab.holder_table.selectRow(hidden_column)
    assert tab.canvas.active_sensor == "S3"
    assert tab.canvas.active_endpoint == "lower"
    assert "S3" not in tab.canvas.annotation_edges()
    # Enhanced KLT keeps the original experiment boundary. A later manual edit
    # is a keyframe draft rather than a new trajectory start.
    assert tab.start_frame_spin.value() == 0

    lower, upper = edges["S3"]
    tab.canvas.set_edge("S3", lower + (6.0, 0.0), upper + (6.0, 0.0))
    tab.stop_frame_spin.setValue(12)
    assert tab.canvas.is_holder_visible("S3")
    assert not tab.track_button.isEnabled()
    tab._store_reviewed_keyframe()
    assert tab.track_button.isEnabled()
    assert not tab.reference_lock_checkbox.isEnabled()
    assert "keyframe-bounded" in tab.reference_lock_checkbox.toolTip()
    with qtbot.waitSignal(tab.trackingCompleted, timeout=15000) as completed:
        assert tab.start_tracking()
    merged = completed.args[0]
    np.testing.assert_array_equal(merged.frame_indices, np.arange(13))
    assert merged.valid[6, hidden_column]
    np.testing.assert_allclose(
        merged.endpoints_xy[6, hidden_column],
        np.asarray((lower + (6.0, 0.0), upper + (6.0, 0.0))),
    )
    assert merged.metadata["reviewed_keyframes"]["6"] == ("S3",)
    assert merged.metadata["bidirectional_fusion"]["directional_disagreement_is_missing"] is True
    qtbot.waitUntil(lambda: tab._active_worker is None, timeout=5000)
    tab.shutdown()


def test_partial_holder_edge_is_visibly_identified_as_model_inferred(qtbot, tmp_path: Path) -> None:
    tab, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    tracking = tab.tracking_result
    assert tracking is not None
    column = tracking.sensor_ids.index("S4")
    observed = np.asarray(tracking.endpoint_observed).copy()
    observed[4, column] = (True, False)
    tab._tracking_result = replace(tracking, endpoint_observed=observed)
    tab.show_frame(4)
    tab._refresh_quality_plot()

    assert tab.holder_table.item(column, 1).text() == "Partial edge / inferred"
    assert "MODEL-INFERRED" in tab.canvas._handles[("S4", "upper")].toolTip()
    labels = [
        item.text()
        for item in tab.canvas._overlay_items
        if hasattr(item, "text")
    ]
    assert "S4 · partial/inferred" in labels
    assert "S4: 13/13 visible (1 one-endpoint; 0 patch-only)" in tab.quality_summary_label.text()
    tab.shutdown()


def test_scientific_worker_rejects_frame_rate_only_reader_even_if_ui_gate_is_bypassed(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    video = tmp_path / "fps-only.mp4"
    edges = _synthetic_video(video, frames=8)
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    assert tab.open_video(video)
    _configure_profile(tab)
    _map_edges(tab, edges)

    class ApproximateReader:
        def __init__(self, _path: Path) -> None:
            self.metadata = SimpleNamespace(backend="opencv_approximate_timestamps")

        def close(self) -> None:
            pass

    monkeypatch.setattr("cervical_imu_lab.video.io.VideoReader", ApproximateReader)
    worker = _TrackingWorker(
        path=video,
        edges=tab.holder_edges(),
        profile=tab.holder_profile(),
        backend_id="klt",
        start_frame=0,
        stop_frame=5,
        cancel_event=Event(),
    )
    failures: list[str] = []
    results: list[object] = []
    worker.signals.failed.connect(lambda message, _trace: failures.append(message))
    worker.signals.result.connect(results.append)
    worker.run()
    assert len(failures) == 1
    assert "presentation timestamps" in failures[0]
    assert not results
    tab.shutdown()


def test_annotation_sessions_roundtrip_all_edges_profile_and_evidence(qtbot, tmp_path: Path) -> None:
    video = tmp_path / "session.mp4"
    edges = _synthetic_video(video, frames=9)
    session = tmp_path / "holder-session.json"
    first = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(first)
    assert first.open_video(video)
    _configure_profile(first)
    first.holder_pitch_mm.setValue(24.0)
    first.facing_combo.setCurrentIndex(1)
    first.camera_anterior_sign.setCurrentIndex(1)
    first.endpoint_sigma_px.setValue(1.75)
    first.edge_height_sigma_mm.setValue(0.125)
    first.offset_parallel_sigma_mm.setValue(0.2)
    first.offset_normal_sigma_mm.setValue(0.3)
    first.holder_symmetry_combo.setCurrentIndex(
        first.holder_symmetry_combo.findData("edge_180_ambiguous")
    )
    first.multipass_representation_combo.setCurrentIndex(
        first.multipass_representation_combo.findData("reverse")
    )
    _map_edges(first, edges)
    first.reference_posture.setCurrentIndex(first.reference_posture.findData("extension"))
    first.sync_offset_s.setValue(3.25)
    advanced_index = next(
        index
        for index in range(first.backend_combo.count())
        if (first.backend_combo.itemData(index) or {}).get("id") == "advanced_klt"
    )
    first.backend_combo.setCurrentIndex(advanced_index)
    first.use_temporal_smoothing_checkbox.setChecked(False)
    first._corrections[4] = {
        "S1": {
            "visible": True,
            "lower_xy": (101.0, 42.0),
            "upper_xy": (101.0, 29.0),
            "source": "investigator_reviewed_keyframe",
            "reviewed_keyframe": True,
        }
    }
    assert first.save_session(session) == session.resolve()

    second = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(second)
    payload = second.load_session(session)
    assert payload["evidence"]["ground_truth"] is False
    assert second.video_path == video.resolve()
    assert second.edge_height_mm.value() == pytest.approx(20.0)
    assert second.offset_parallel_mm.value() == pytest.approx(1.5)
    assert second.offset_normal_mm.value() == pytest.approx(4.0)
    assert second.holder_pitch_mm.value() == pytest.approx(24.0)
    assert second.facing_combo.currentData() == -1
    assert second.camera_anterior_sign.currentData() == -1
    assert second.reference_posture.currentData() == "extension"
    assert second.endpoint_sigma_px.value() == pytest.approx(1.75)
    assert second.edge_height_sigma_mm.value() == pytest.approx(0.125)
    assert second.offset_parallel_sigma_mm.value() == pytest.approx(0.2)
    assert second.offset_normal_sigma_mm.value() == pytest.approx(0.3)
    assert second.holder_symmetry_combo.currentData() == "edge_180_ambiguous"
    assert not hasattr(second, "rigid_geometry_assistance_checkbox")
    assert second._preprocessing_payload()["rigid_geometry_assistance"] is False
    assert second.multipass_representation_combo.currentData() == "reverse"
    assert second.geometry_verified.isChecked()
    assert second.sync_offset_s.value() == pytest.approx(3.25)
    assert (second.backend_combo.currentData() or {})["id"] == "advanced_klt"
    assert not second.use_temporal_smoothing_checkbox.isChecked()
    reviewed = second._advanced_reviewed_keyframes()
    assert tuple(reviewed) == (4,)
    assert tuple(edge.sensor_id for edge in reviewed[4]) == ("S1",)
    assert reviewed[4][0].frame_index == 4
    assert second._current_synchronization_model().method == "investigator_manual_offset_unverified"
    assert payload["source_video_sha256"] == first._video_sha256 == second._video_sha256
    assert second.canvas.completed_sensor_ids() == SENSOR_IDS
    for sensor_id in SENSOR_IDS:
        actual = second.canvas.annotation_edges()[sensor_id]
        expected = edges[sensor_id]
        np.testing.assert_allclose(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1])
    first.shutdown()
    second.shutdown()


def test_session_saves_reviewed_reference_edges_not_later_playback_overlay(
    qtbot, tmp_path: Path
) -> None:
    tab, edges, trial = _matched_tracking_tab(qtbot, tmp_path, direction="E-to-F")
    tracking = tab.tracking_result
    assert tracking is not None
    assert tab.annotation_frame_index == 0
    tab.show_frame(7)
    displayed = tab.canvas.annotation_edges()["S1"][0]
    assert not np.allclose(displayed, edges["S1"][0])

    session = tmp_path / "reference-not-playback.json"
    tab.save_session(session)
    saved = json.loads(session.read_text(encoding="utf-8"))
    ui_state = saved["ui_state"]
    assert ui_state["reference_frame_index"] == 0
    assert ui_state["display_frame_index"] == 7
    np.testing.assert_allclose(ui_state["holder_edges"]["S1"]["lower_xy"], edges["S1"][0])
    np.testing.assert_allclose(ui_state["holder_edges"]["S1"]["upper_xy"], edges["S1"][1])

    restored = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter(), (trial,))
    qtbot.addWidget(restored)
    restored.load_session(session)
    assert restored.annotation_frame_index == 0
    for sensor_id, expected in edges.items():
        actual = restored.canvas.annotation_edges()[sensor_id]
        np.testing.assert_allclose(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1])
    tab.shutdown()
    restored.shutdown()


def test_annotation_session_rejects_wrong_video_hash_or_reference_before_applying_points(
    qtbot, tmp_path: Path
) -> None:
    source_video = tmp_path / "source.mp4"
    current_video = tmp_path / "current.mp4"
    source_edges = _synthetic_video(source_video, frames=11)
    current_edges = _synthetic_video(current_video, frames=12)
    session = tmp_path / "identity.json"
    source = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(source)
    assert source.open_video(source_video)
    _configure_profile(source)
    _map_edges(source, source_edges)
    source.save_session(session)
    original = json.loads(session.read_text(encoding="utf-8"))

    current = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(current)
    assert current.open_video(current_video)
    _configure_profile(current)
    _map_edges(current, current_edges)
    previous = current.canvas.annotation_edges()["S1"][0].copy()

    mutations = (
        ("source_video", str(tmp_path / "missing-video.mp4"), "missing"),
        ("source_video_sha256", "", "no valid.*sha-256"),
        ("source_video_sha256", "0" * 64, "sha-256 mismatch"),
        ("reference_frame_index", 9999, "outside"),
        ("reference_timestamp_s", 901.25, "timestamp"),
    )
    for key, value, expected_error in mutations:
        tampered = json.loads(json.dumps(original))
        tampered["ui_state"][key] = value
        session.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match=f"(?i){expected_error}"):
            current.load_session(session)
        if key in {"source_video", "source_video_sha256"}:
            assert current.video_path == current_video.resolve()
            np.testing.assert_allclose(current.canvas.annotation_edges()["S1"][0], previous)
    source.shutdown()
    current.shutdown()


def test_shared_alignment_survives_session_and_cannot_be_refitted_or_edited_by_video(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    tab, _edges, trial = _matched_tracking_tab(qtbot, tmp_path, direction="E-to-F")
    result = _matching_imu_result(tab, trial)
    tab.set_result(result)
    expected = tab._current_synchronization_model()
    monkeypatch.setattr(
        "cervical_imu_lab.video.synchronization.estimate_affine_alignment",
        lambda *_args, **_kwargs: pytest.fail("A shared RUN clock must never be fitted"),
    )
    tab.estimate_synchronization()
    fitted = tab._current_synchronization_model()
    assert fitted.scale == expected.scale and fitted.offset_s == expected.offset_s
    assert fitted.confidence == expected.confidence and fitted.method == expected.method
    assert fitted.diagnostics["alignment"]["trial_id"] == trial.trial_id
    assert tab._latest_angle_agreement.metadata["synchronization_method"] == expected.method
    assert "automatic clock fitting is disabled" in tab.sync_status.text()

    session = tmp_path / "signal-alignment.json"
    tab.save_session(session)
    saved = json.loads(session.read_text(encoding="utf-8"))
    assert saved["synchronization"]["method"] == expected.method
    assert saved["ui_state"]["synchronization"]["confidence"] == 0
    assert saved["ui_state"]["synchronization"]["diagnostics"]["alignment"] == fitted.diagnostics["alignment"]

    restored = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter(), (trial,))
    qtbot.addWidget(restored)
    restored.load_session(session)
    restored.set_result(result)
    loaded = restored._current_synchronization_model()
    assert loaded.method == expected.method
    assert loaded.confidence == 0
    assert loaded.diagnostics["alignment"] == fitted.diagnostics["alignment"]

    restored.sync_offset_s.setValue(0.2)
    manual = restored._current_synchronization_model()
    assert manual.method == "shared_trial_segment_start"
    assert manual.offset_s == 0
    assert manual.diagnostics["alignment"] == fitted.diagnostics["alignment"]
    assert manual.confidence == 0.0
    assert not manual.diagnostics["independent_timing_validation"]
    tab.shutdown()
    restored.shutdown()


def test_ui_export_keeps_direction_anchor_camera_sign_identity_and_all_three_agreements(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    tab, _edges, trial = _matched_tracking_tab(qtbot, tmp_path, direction="F-to-E")
    tab.camera_anterior_sign.setCurrentIndex(tab.camera_anterior_sign.findData(-1))
    tab.set_result(_matching_imu_result(tab, trial))
    destination = tmp_path / "scientific-video-export"
    destination.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args, **_kwargs: str(destination))
    tab._choose_export()

    expected_files = (
        "holder_tracking_arrays.npz",
        "holder_tracking_observations.csv",
        "holder_tracking_provenance.json",
        "imu_video_external_angle_disagreement.csv",
        "imu_video_per_sensor_disagreement.csv",
        "imu_video_holder_rotation_proxy_disagreement.csv",
    )
    for filename in expected_files:
        assert (destination / filename).is_file(), filename
    provenance = json.loads((destination / "holder_tracking_provenance.json").read_text("utf-8"))
    tracking = tab.tracking_result
    assert tracking is not None
    assert provenance["source_video_sha256"] == tab._video_sha256
    assert provenance["physiological_frame"]["body_reference_index"] == len(tracking.frame_indices) - 1
    assert provenance["physiological_frame"]["x_anterior_sign"] == -1
    assert not provenance["orientation_comparison_summary"]["scope"]["estimands_are_identical"]
    with np.load(destination / "holder_tracking_arrays.npz") as arrays:
        np.testing.assert_allclose(
            arrays["s8_relative_positions_mm"],
            holder_relative_positions(
                tracking,
                tracking.profile,
                reference_index=len(tracking.frame_indices) - 1,
                x_anterior_sign=-1,
            ),
            atol=1.0e-8,
        )
    tab.shutdown()
