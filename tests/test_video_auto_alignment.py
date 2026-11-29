"""Segment navigation follows shared clocks without playing or changing geometry."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_video_workbench import _synthetic_video

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench
from cervical_imu_lab.video.trial_alignment import capture_alignment, timeline_identity


@pytest.fixture
def aligned_tab(qtbot, tmp_path):
    folder = tmp_path / "measurments" / "video"
    folder.mkdir(parents=True)
    _synthetic_video(folder / "E1.mp4")
    trials = tuple(TrialRecord(trial_id=f"E1_{i}", series="E1", direction="E-to-F",
                               duration_s=.2, sampling_hz=30.) for i in (1, 2))
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter(), trials)
    qtbot.addWidget(tab)
    video = {"path": str(tab.video_path), "sha256": tab._video_sha256,
             "timeline": timeline_identity(tab._timestamps)}
    records = {trial.trial_id: capture_alignment(trial.trial_id, [2., 2.1, 2.2], "a" * 64,
                                                start, video)
               for trial, start in zip(trials, [.05, .25], strict=True)}
    tab.shared_alignment_provider = lambda trial, _video: records.get(trial)
    return tab, records


def expected_frame(tab, record):
    return int(np.searchsorted(tab._timestamps, record["segment_start_s"], side="right")) - 1


def test_processing_selection_seeks_without_feedback_or_playback(aligned_tab):
    tab, records = aligned_tab
    selected = []
    tab.trialSelectionRequested.connect(selected.append)
    tab.start_playback()
    assert tab.select_processing_trial("E1_2")
    assert tab.trial_combo.currentData() == "E1_2"
    assert tab._frame_index == expected_frame(tab, records["E1_2"])
    assert not tab._play_timer.isActive()
    assert selected == []
    # Existing Video -> Processing notifications still work for user selection.
    tab.trial_combo.setCurrentIndex(tab.trial_combo.findData("E1_1"))
    assert selected == ["E1_1"]


def test_processing_selection_missing_trial_and_busy_job_do_not_change_video(aligned_tab):
    tab, _records = aligned_tab
    before = tab.trial_combo.currentData()
    assert not tab.select_processing_trial("missing")
    tab._active_worker = object()
    try:
        assert not tab.select_processing_trial("E1_2")
        assert tab.trial_combo.currentData() == before
    finally:
        tab._active_worker = None


def test_processing_selection_changes_series_without_intermediate_trial_feedback(aligned_tab, tmp_path):
    tab, _records = aligned_tab
    tab._trials = (*tab._trials, *(TrialRecord(
        trial_id=f"E2_{i}", series="E2", direction="E-to-F", duration_s=.2, sampling_hz=30.,
    ) for i in (1, 2)))
    before = tab.trial_combo.currentData()
    assert not tab.select_processing_trial("E2_2")  # No compatible source yet.
    assert tab.trial_combo.currentData() == before
    path = tmp_path / "measurments" / "video" / "E2.mp4"
    _synthetic_video(path)
    tab.source_combo.addItem("E2", str(path))
    selected = []
    tab.trialSelectionRequested.connect(selected.append)
    assert tab.select_processing_trial("E2_2")
    assert tab.source_combo.currentText() == "E2"
    assert tab.trial_combo.currentData() == "E2_2"
    assert tab.video_path == path
    assert not tab._play_timer.isActive()
    assert selected == []


def test_switch_seeks_and_pauses_without_changing_geometry_or_crop(aligned_tab):
    tab, records = aligned_tab
    tab._annotation_frame_index = 3
    tab._alignment_for_display()
    bounds = (tab.start_frame_spin.value(), tab.stop_frame_spin.value())
    tab.start_playback()
    assert tab._play_timer.isActive()
    tab.trial_combo.setCurrentIndex(tab.trial_combo.findData("E1_2"))
    assert tab._frame_index == expected_frame(tab, records["E1_2"])
    assert not tab._play_timer.isActive()
    assert tab.play_button.text() == "Play"
    assert tab._annotation_frame_index == 3
    assert (tab.start_frame_spin.value(), tab.stop_frame_spin.value()) == bounds
    assert tab.alignment_badge.text() == "Aligned"
    tab.trial_combo.setCurrentIndex(tab.trial_combo.findData("E1_1"))
    assert tab._frame_index == expected_frame(tab, records["E1_1"])


def test_align_button_works_without_coarse_candidates_and_preserves_exact_start(aligned_tab):
    tab, records = aligned_tab
    tab._candidate_windows.clear()
    tab._update_action_state()
    assert tab.seek_trial_button.text() == "Align"
    assert tab.seek_trial_button.isEnabled()
    layout = tab.seek_trial_button.parentWidget().layout().itemAt(0).layout()
    assert layout.itemAt(layout.indexOf(tab.seek_trial_button) + 1).widget() is tab.alignment_badge
    tab.show_frame(12)
    tab.start_playback()
    tab.seek_trial_button.click()
    assert tab._frame_index == expected_frame(tab, records["E1_1"])
    assert not tab._play_timer.isActive()
    assert records["E1_1"]["segment_start_s"] == .05
    tab.show_frame(10)
    assert tab.alignment_badge.text() == "Aligned"  # Mapping, not playhead position.


@pytest.mark.parametrize("failure", ["missing", "wrong_video", "coverage", "legacy_run"])
def test_invalid_mapping_never_uses_coarse_candidate(aligned_tab, failure):
    tab, records = aligned_tab
    tab._candidate_windows["E1_2"] = (.3, .4)
    if failure == "missing":
        del records["E1_2"]
    elif failure in {"wrong_video", "coverage"}:
        records["E1_2"] = capture_alignment("E1_2", [2., 2.2], "a" * 64,
                                            .5 if failure == "coverage" else .25,
                                            {"path": str(tab.video_path),
                                             "sha256": "b" * 64 if failure == "wrong_video"
                                             else tab._video_sha256,
                                             "timeline": timeline_identity(tab._timestamps)})
    else:
        tab._imu_run = SimpleNamespace(context={}, source_hashes={})
        tab.shared_alignment_provider = None
    tab.show_frame(2)
    tab.start_playback()
    tab.trial_combo.setCurrentIndex(tab.trial_combo.findData("E1_2"))
    assert tab.alignment_badge.text() == "Not Aligned"
    assert tab._frame_index == 2
    assert not tab._play_timer.isActive()


def test_invalid_current_processing_mapping_does_not_silently_seek_to_frozen_run(aligned_tab):
    tab, records = aligned_tab
    frozen = records["E1_1"]
    tab._imu_run = SimpleNamespace(context={"trial_video_alignments": {"E1_1": frozen}},
                                   source_hashes={"E1_1": "a" * 64})
    records["E1_1"] = records["E1_2"]
    tab.seek_candidate_event()
    assert tab._frame_index == 0
    assert tab.alignment_badge.text() == "Not Aligned"
    assert tab._shared_trial_alignment() == frozen


def test_navigation_follows_edited_processing_start_without_rewriting_frozen_run(aligned_tab):
    tab, records = aligned_tab
    frozen = records["E1_1"]
    tab._imu_run = SimpleNamespace(context={"trial_video_alignments": {"E1_1": frozen}},
                                   source_hashes={"E1_1": "a" * 64})
    records["E1_1"] = capture_alignment("E1_1", [2., 2.1, 2.2], "a" * 64, .25,
                                         frozen["video_source"])
    tab.seek_candidate_event()
    assert tab._frame_index == expected_frame(tab, records["E1_1"])
    assert tab._shared_trial_alignment() == frozen
    assert not tab._play_timer.isActive()


def test_open_video_seeks_to_current_segment(aligned_tab):
    tab, records = aligned_tab
    assert tab.open_video(tab.video_path)
    assert tab._frame_index == expected_frame(tab, records["E1_1"])
    assert not tab._play_timer.isActive()
