"""Live workbench wiring: one record, four views, frozen timing and safe restoration."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_shared_video_measurement_invariants import native_positions, retained_run, tracked_evidence
from test_video_workbench import _configure_profile, _map_edges, _synthetic_video

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.session_bindings import capture_workspace, restore_workspace
from cervical_imu_lab.ui.workbench import WorkbenchWindow
from cervical_imu_lab.video.trial_alignment import capture_alignment, timeline_identity


@pytest.fixture
def shared_window(qtbot, tmp_path):
    # Windows offscreen Qt does not enumerate system fonts automatically.
    # Register one explicitly for optional, readable synthetic screenshots.
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    if font_path.is_file():
        from PySide6.QtGui import QFontDatabase

        QFontDatabase.addApplicationFont(str(font_path))
    folder = tmp_path / "measurments" / "video"
    folder.mkdir(parents=True)
    edges = _synthetic_video(folder / "E1.mp4")
    created = []

    def build():
        window = WorkbenchWindow(
            DemoWorkbenchAdapter(),
            tmp_path,
            session_root=tmp_path / f"library_{len(created)}",
            restore_session=False,
        )
        qtbot.addWidget(window)
        window._session_restoring = True
        window.sessions.timer.stop()
        window.sessions.recovery_timer.stop()
        window.sessions.can_close = lambda: True
        created.append(window)
        return window

    window = build()
    tab = window.video_tracking_tab
    _configure_profile(tab)
    _map_edges(tab, edges)
    indices = np.arange(5) * 3
    tracking = tracked_evidence()
    geometry = {
        "frame_index": 0,
        "timestamp_s": float(tab._timestamps[0]),
        "source_video_sha256": tab._video_sha256,
        "sensor_ids": list(tracking.sensor_ids),
        "endpoints_xy": tracking.endpoints_xy[0].tolist(),
        "camera_anterior_x_sign": 1,
        "kind": "single_frame_initial_geometry",
    }
    tracking = replace(
        tracking,
        frame_indices=indices,
        timestamps_s=tab._timestamps[indices],
        metadata={"source_video_sha256": tab._video_sha256, "shared_initial_geometry": geometry},
    )
    tab._tracking_result = tracking
    relative_times = tracking.timestamps_s[1:4] - tracking.timestamps_s[1]
    video = {
        "path": str(tab.video_path),
        "sha256": tab._video_sha256,
        "timeline": timeline_identity(tab._timestamps),
    }
    alignments = {
        "E1_1": capture_alignment("E1_1", relative_times, "a" * 64, float(tracking.timestamps_s[1]), video)
    }
    run = replace(
        retained_run(),
        time_s=relative_times,
        context={"trial_video_alignments": alignments},
        arrays={
            "trial_native_time::E1_1": relative_times,
            "trial_native_positions_mm::E1_1": native_positions(),
        },
    )
    window.ledger.commit(run)
    window.current_result = run
    tab.set_imu_run(run)
    tab.trial_combo.setCurrentIndex(tab.trial_combo.findData("E1_1"))
    tab._refresh_comparison()
    yield window, run, build
    for item in created:
        item.close()


def test_analysis_uses_shared_registry_without_duplicate_video_panel(shared_window, qtbot):
    window, run, _ = shared_window
    video = window.video_tracking_tab
    assert video._shared_comparison_records
    before = deepcopy(video._shared_comparison_records)
    analysis = window.analysis_workspace
    analysis.register_result(run, select=True)
    window.tabs.setCurrentWidget(analysis)
    window.show()
    assert not hasattr(analysis, "video_measurements")
    assert not hasattr(analysis, "video_measurements_card")
    assert not hasattr(analysis, "shape_diagnostics_button")
    assert analysis._paired_video_registry is window.shared_video_registry
    video.show_frame(9)
    assert video.shared_plots.records == before


def test_shared_mode_removes_timing_controls_but_keeps_preparation(shared_window):
    window, _run, _ = shared_window
    tab = window.video_tracking_tab
    assert tab.shared_plots.tabs.count() == 4
    assert tab.analysis_tabs.isHidden()
    for widget in (
        tab.stationary_margin_spin,
        tab.propose_neutral_button,
        tab.crop_start_input,
        tab.crop_end_input,
    ):
        assert widget.isHidden()
    assert all(spin.parentWidget().isHidden() for spin in tab.marker_spins.values())
    for widget in (tab.track_button, tab.reference_frame_button, tab.draw_roi_button):
        assert not widget.isHidden()
    assert not tab.start_frame_spin.isHidden() and not tab.stop_frame_spin.isHidden()


def test_tracking_seed_before_segment_is_retained_not_moved_to_aligned_start(shared_window):
    from cervical_imu_lab.ui.shared_video_controller import tracking_seed

    window, run, _ = shared_window
    tab = window.video_tracking_tab
    selector = tab.tracking_trial_selector
    from PySide6.QtCore import Qt

    for i in range(selector.count()):
        selector.model().item(i).setCheckState(
            Qt.CheckState.Checked if selector.itemData(i) == "E1_1" else Qt.CheckState.Unchecked)
    tab._tracking_scope_changed()
    tab._alignment_for_display()
    seed, stop, reason = tracking_seed(tab)
    assert not reason and len(seed) == 8
    assert all(edge.frame_index == 0 for edge in seed)
    assert tab._annotation_frame_index == 0
    expected_stop = int(
        np.searchsorted(
            tab._timestamps, run.context["trial_video_alignments"]["E1_1"]["segment_end_s"], side="left"
        )
    )
    assert stop == expected_stop
    bounds = tab._analysis_bounds()
    aligned_start = (
        int(
            np.searchsorted(
                tab._timestamps,
                run.context["trial_video_alignments"]["E1_1"]["segment_start_s"],
                side="right",
            )
        )
        - 1
    )
    assert aligned_start > seed[0].frame_index
    assert bounds[0] <= seed[0].frame_index  # Preparation retains full source navigation.
    assert tab.track_button.isEnabled()


def test_snapshot_restores_shared_registry_without_recalculating_history(
    shared_window, tmp_path, monkeypatch
):
    window, run, build = shared_window
    snapshot = tmp_path / "shared_snapshot"
    expected = window.shared_video_registry.to_dict()
    payload = capture_workspace(window, snapshot)
    reopened = build()
    from cervical_imu_lab.video import shared_comparison

    monkeypatch.setattr(
        shared_comparison,
        "compare_native_positions",
        lambda *_a, **_kw: pytest.fail("Historical comparison was recalculated"),
    )
    restore_workspace(reopened, payload, snapshot)
    assert reopened.shared_video_registry.to_dict() == expected
    assert reopened.current_result.run_id == run.run_id


def test_switch_to_unbound_trial_is_explicit_and_never_reuses_previous_comparison(shared_window):
    window, run, _ = shared_window
    tab = window.video_tracking_tab
    before = deepcopy(tab._shared_comparison_records)
    identity = window.shared_video_registry.resolve(run.run_id, "E1_1")["binding_sha256"]
    target = tab.trial_combo.findData("E1_2")
    assert target >= 0
    tab.trial_combo.setCurrentIndex(target)
    assert tab._shared_comparison_records == []
    assert "unavailable" in tab.shared_plots.message.text().lower()
    assert not tab._play_timer.isActive()
    assert window.shared_video_registry.resolve(run.run_id, "E1_1")["binding_sha256"] == identity
    tab.trial_combo.setCurrentIndex(tab.trial_combo.findData("E1_1"))
    assert tab._shared_comparison_records == before


def test_draft_timing_and_hidden_markers_do_not_mutate_frozen_comparisons(shared_window):
    window, run, _ = shared_window
    tab = window.video_tracking_tab
    before = deepcopy(tab._shared_comparison_records)
    frozen = run.context["trial_video_alignments"]["E1_1"]
    changed = capture_alignment("E1_1", [0.0, 0.1, 0.2], "a" * 64, 0.2, frozen["video_source"])
    tab.shared_alignment_provider = lambda *_: changed
    for spin in tab.marker_spins.values():
        spin.setValue(5)
    tab.start_frame_spin.setValue(4)
    tab.stop_frame_spin.setValue(6)
    tab._refresh_comparison()
    assert tab._shared_comparison_records == before
    assert tab._shared_comparison_records[0]["binding"]["alignment_sha256"] == frozen["alignment_sha256"]


def test_editable_camera_mapping_is_not_promoted_into_completed_tracking(shared_window):
    window, _run, _ = shared_window
    tab = window.video_tracking_tab
    before = deepcopy(tab.shared_plots.dataset)
    before_comparison = deepcopy(tab._shared_comparison_records)
    tab.camera_anterior_sign.setCurrentIndex(tab.camera_anterior_sign.findData(-1))
    tab._refresh_comparison()
    assert tab.shared_plots.dataset == before
    assert tab._shared_comparison_records == before_comparison


def test_saved_shared_video_records_reopen_without_recalculation_and_keep_frozen_figure(
    shared_window, tmp_path, monkeypatch
):
    window, run, build = shared_window
    video = window.video_tracking_tab
    video.shared_plots.tabs.setCurrentIndex(1)
    specification = deepcopy(video.shared_plots.specification())
    records = deepcopy(video.shared_plots.records)
    dataset = deepcopy(video.shared_plots.dataset)
    assert not hasattr(window, "_open_analysis_publication")
    assert not hasattr(window, "stage14_tab")
    assert not hasattr(video, "stageKTrackingReady")

    snapshot = tmp_path / "shared_figure_snapshot"
    payload = capture_workspace(window, snapshot)
    reopened = build()
    from cervical_imu_lab.video import shared_comparison

    monkeypatch.setattr(
        shared_comparison,
        "compare_native_positions",
        lambda *_a, **_kw: pytest.fail("Historical shared figure recalculated"),
    )
    restore_workspace(reopened, payload, snapshot)
    registry = reopened.shared_video_registry
    assert registry.resolve(run.run_id, "E1_1")["dataset"] == dataset
    assert all(record in registry.comparisons.values() for record in records)

    # Exact frozen figures remain renderable from the retained shared evidence,
    # without restoring an executable Publication workspace.
    from cervical_imu_lab.ui.shared_video_views import SharedVideoPlots

    restored = SharedVideoPlots()
    restored.restore_specification(specification)
    assert restored.records == records
    assert restored.specification() == specification
    figure = restored.render_figure()
    try:
        figure.savefig(tmp_path / "shared_video_diagnostic.png")
    finally:
        figure.clear()
        restored.deleteLater()
    assert (tmp_path / "shared_video_diagnostic.png").is_file()
    assert specification["export_tier"] == "diagnostic_video_measurement_not_ground_truth"


def test_later_mapping_frame_cannot_be_replaced_by_an_earlier_correction_seed(shared_window):
    from cervical_imu_lab.ui.shared_video_controller import tracking_seed

    window, _run, _ = shared_window
    tab = window.video_tracking_tab
    tab._annotation_frame_index = 9
    tab._alignment_for_display()
    tab._update_action_state()
    seed, _stop, reason = tracking_seed(tab)
    assert seed and not reason
    assert all(edge.frame_index == 9 for edge in seed)
    tab.show_frame(3)
    tracking = tab._tracking_result
    tab._corrections[3] = {
        sensor: {
            "lower_xy": tracking.endpoints_xy[1, column, 0].tolist(),
            "upper_xy": tracking.endpoints_xy[1, column, 1].tolist(),
            "source": "investigator_manual_keyframe_draft",
            "visible": True,
            "reviewed_keyframe": False,
        }
        for column, sensor in enumerate(tracking.sensor_ids)
    }
    tab._update_action_state()
    assert tab.add_keyframe_button.isEnabled()
    assert all(edge.frame_index == 9 for edge in tracking_seed(tab)[0])
    tab.add_keyframe_button.click()
    seed, _stop, reason = tracking_seed(tab)
    assert seed and not reason
    assert all(edge.frame_index == 9 for edge in seed)
    assert tab._annotation_frame_index == 9
