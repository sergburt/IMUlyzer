"""RUN selection and reference-frame geometry must not depend on the playhead."""

from dataclasses import replace

import numpy as np
import pytest
from test_processing_geometry import GeometryAdapter, mapping_provider
from test_shared_video_workbench_integration import shared_window as _shared_window
from test_video_workbench import (
    _configure_profile,
    _GeometryRecordingAdapter,
    _map_edges,
    _synthetic_video,
)

from cervical_imu_lab.services.models import RunMode, TrialRecord
from cervical_imu_lab.services.processing_geometry import capture_geometry
from cervical_imu_lab.ui.processing_geometry import ProcessingGeometryControls
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench
from cervical_imu_lab.video.trial_alignment import capture_alignment, timeline_identity

shared_window = _shared_window


def test_processing_trial_follows_on_video_tab_entry_but_not_session_restore(shared_window):
    window, _run, _ = shared_window
    video = window.video_tracking_tab
    window.tabs.setCurrentWidget(window.algorithm_tab)
    window.algorithm_tab.set_active_trial("E1_2")
    assert video.trial_combo.currentData() != "E1_2"
    included = window._selected_trials
    window._session_restoring = False
    window.tabs.setCurrentWidget(video)
    assert video.trial_combo.currentData() == "E1_2"
    assert window.algorithm_tab.active_trial_id() == "E1_2"
    assert window._selected_trials == included
    video.trial_combo.setCurrentIndex(video.trial_combo.findData("E1_1"))
    window.tabs.setCurrentWidget(window.algorithm_tab)
    assert window.algorithm_tab.active_trial_id() == "E1_1"
    window._session_restoring = True
    window.algorithm_tab.set_active_trial("E1_2")
    window.tabs.setCurrentWidget(video)
    assert video.trial_combo.currentData() == "E1_1"


def test_committed_processing_run_selects_shared_source_but_preview_does_not(shared_window, monkeypatch):
    window, run, _ = shared_window
    old = replace(run, run_id="old-no-alignment", context={})
    window.analysis_workspace.register_result(old, select=True)
    assert window.video_tracking_tab._shared_comparison_records == []
    # The fixture builds under restoration guards; completion is a live event.
    window._session_restoring = False
    monkeypatch.setattr(window.sessions, "_save_completed", lambda: None)
    window._job_result(1, run)
    assert window.analysis_workspace.result is run
    assert window.video_tracking_tab._imu_run is run
    assert window.video_tracking_tab._shared_comparison_records
    assert window.video_tracking_tab.alignment_badge.text() == "Aligned"
    preview = replace(run, run_id="local-preview", mode=RunMode.PREVIEW)
    window._job_result(2, preview)
    assert window.current_result is preview
    assert window.analysis_workspace.result is run
    assert window.video_tracking_tab._imu_run is run


def test_explicit_global_selection_updates_processing_without_applying_draft_settings(shared_window):
    window, run, _ = shared_window
    window.analysis_workspace.register_result(run, select=True)
    other = replace(run, run_id="another-saved-run")
    window.ledger.commit(other)
    window.analysis_workspace.register_result(other)
    before = window.algorithm_tab.parameter_values()
    window.calibration_tab.end_s.setValue(2.)
    window.calibration_tab.start_s.setValue(1.)
    calibration = (window.calibration_tab.start_s.value(), window.calibration_tab.end_s.value())
    window.tabs.setCurrentWidget(window._workspace_widgets["video"])
    window.chrome.selector.refresh()
    row = next(i for i in range(window.chrome.selector.count())
               if (window.chrome.selector.itemData(i) or {}).get("id") == other.run_id)
    window.chrome.selector._activate(row)
    assert window.current_result is other
    assert window.algorithm_tab.result is other
    assert window.analysis_workspace.result is other
    assert window.video_tracking_tab._imu_run is other
    assert window.algorithm_tab.parameter_values() == before
    assert (window.calibration_tab.start_s.value(), window.calibration_tab.end_s.value()) == calibration


@pytest.fixture
def mapped_tab(qtbot, tmp_path):
    path = tmp_path / "E1.mp4"
    edges = _synthetic_video(path)
    trials = (TrialRecord(trial_id="E1_1", series="E1", direction="E-to-F",
                          duration_s=.2, sampling_hz=30.),)
    tab = VideoTrackingWorkbench(tmp_path, _GeometryRecordingAdapter(), trials)
    qtbot.addWidget(tab)
    assert tab.open_video(path)
    _configure_profile(tab)
    _map_edges(tab, edges)
    tab.reference_posture.setCurrentIndex(tab.reference_posture.findData("extension"))
    yield tab
    tab.shutdown()


def test_geometry_snapshot_is_identical_after_scrubbing_and_after_apply(mapped_tab):
    tab = mapped_tab
    before = capture_geometry(tab.video_geometry_provider())
    tab.show_frame(9)
    assert tab.apply_geometry_button.isEnabled()
    assert capture_geometry(tab.video_geometry_provider()) == before
    assert tab.apply_video_geometry()
    assert tab.adapter.metadata["reference_frame"] == 0
    assert tab._frame_index == 9
    tab.show_frame(12)
    assert capture_geometry(tab.video_geometry_provider()) == before
    assert not tab._play_timer.isActive()


def test_geometry_provider_uses_reference_edges_not_live_centres(mapped_tab, monkeypatch):
    tab = mapped_tab
    expected = capture_geometry(tab.video_geometry_provider())
    tab.show_frame(9)
    monkeypatch.setattr(tab, "_current_metric_centers", lambda: pytest.fail("Used playhead geometry"))
    assert capture_geometry(tab.video_geometry_provider()) == expected


def test_tracking_overlay_cannot_replace_reviewed_initial_geometry(mapped_tab):
    tab = mapped_tab
    expected = capture_geometry(tab.video_geometry_provider())
    shifted = {sensor: (lower + [7., 0.], upper + [7., 0.])
               for sensor, (lower, upper) in tab.canvas.annotation_edges().items()}
    shifted["S1"] = tuple(point + [4., 0.] for point in shifted["S1"])
    tab.canvas.set_tracking_overlay(shifted)
    assert capture_geometry(tab.video_geometry_provider()) == expected


def test_reference_mapping_survives_save_reopen_and_scrubbing(mapped_tab, qtbot, tmp_path):
    tab = mapped_tab
    expected = capture_geometry(tab.video_geometry_provider())
    tab.show_frame(9)
    saved = tab.save_session(tmp_path / "mapped-frame.json")
    reopened = VideoTrackingWorkbench(tmp_path, _GeometryRecordingAdapter(), tab._trials)
    qtbot.addWidget(reopened)
    try:
        reopened.load_session(saved)
        reopened.show_frame(12)
        assert capture_geometry(reopened.video_geometry_provider()) == expected
        assert not reopened._play_timer.isActive()
    finally:
        reopened.shutdown()


def test_opening_another_video_never_reuses_previous_reference(mapped_tab, tmp_path):
    tab = mapped_tab
    tab.show_frame(9)
    other = tmp_path / "different-video.mp4"
    _synthetic_video(other, frames=15)
    assert tab.open_video(other)
    assert tab._mapped_reference_edges == {}
    assert tab._reference_holder_edges() == {}
    with pytest.raises(ValueError):
        tab.video_geometry_provider()


def test_mapping_frame_before_trial_is_allowed_without_changing_alignment(mapped_tab):
    tab = mapped_tab
    trial = tab.trial_combo.currentData()
    record = capture_alignment(trial, np.array([0., .1, .2]), "a" * 64, .1,
        {"path": str(tab.video_path), "sha256": tab._video_sha256,
         "timeline": timeline_identity(tab._timestamps)})
    tab.shared_alignment_provider = lambda *_a, **_kw: record
    tab.show_frame(9)
    assert tab.video_geometry_provider().describe()["reference_role"] == "tracking_initialization_mapping"
    assert record["segment_start_s"] == .1
    assert tab._annotation_frame_index == 0
    assert tab._frame_index == 9


def test_valid_shared_geometry_is_available_in_processing_away_from_reference(mapped_tab, qtbot):
    tab = mapped_tab
    trial = tab.trial_combo.currentData()
    record = capture_alignment(trial, np.array([0., .1, .2]), "a" * 64, 0.,
        {"path": str(tab.video_path), "sha256": tab._video_sha256,
         "timeline": timeline_identity(tab._timestamps)})
    tab.shared_alignment_provider = lambda *_a, **_kw: record
    controls = ProcessingGeometryControls()
    qtbot.addWidget(controls)
    controls.bind(GeometryAdapter(), tab)
    controls.refresh(offer_draft=True)
    expected = controls.capture_available()
    tab.show_frame(9)
    controls.refresh(offer_draft=True)
    assert controls.source.model().item(1).isEnabled()
    assert controls.capture_available() == expected
    controls.source.setCurrentIndex(1)
    assert controls.request_snapshot() == expected
    assert record["segment_start_s"] == 0.


def test_processing_shows_specific_reason_and_drops_invalid_draft_candidate(qtbot):
    from types import SimpleNamespace

    controls = ProcessingGeometryControls()
    qtbot.addWidget(controls)
    video = SimpleNamespace(video_geometry_provider=mapping_provider)
    controls.bind(GeometryAdapter(), video)
    controls.refresh(offer_draft=True)
    assert controls.source.model().item(1).isEnabled()

    def invalid():
        raise ValueError("Reference frame 212 precedes the aligned IMU trial")

    video.video_geometry_provider = invalid
    controls.refresh(offer_draft=True)
    assert not controls.source.model().item(1).isEnabled()
    assert "frame 212 precedes" in controls.note.text()
    assert controls.capture_available() is None
