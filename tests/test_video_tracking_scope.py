"""Visible ranges, experiment selection, manual overrides and forward-only seed execution."""

from copy import deepcopy

import numpy as np
from test_video_auto_alignment import aligned_tab as _aligned_tab
from test_video_workbench import _configure_profile, _map_edges

from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.ui.video_tracking_scope import capture_scope, refresh_scope, restore_scope

aligned_tab = _aligned_tab


def prepare(tab):
    tab.set_shared_video_registry(SharedVideoRegistry())
    _configure_profile(tab)
    tab.show_frame(0)
    edges = {f"S{i+1}": (np.array([94 + i % 3 * 19., 42 + i * 26.]),
                          np.array([94 + i % 3 * 19., 29 + i * 26.])) for i in range(8)}
    _map_edges(tab, edges)
    refresh_scope(tab, reset=True)
    tab._update_action_state()


def test_default_experiment_scope_and_manual_range_red_without_changing_alignment(aligned_tab):
    tab, records = aligned_tab
    prepare(tab)
    before = deepcopy(records)
    assert tab.reference_posture.isHidden()
    assert not tab.start_frame_spin.isHidden() and not tab.stop_frame_spin.isHidden()
    assert tab.tracking_trial_selector.checked_data() == ("E1_1", "E1_2")
    expected = tab._tracking_expected_bounds
    assert (tab.start_frame_spin.value(), tab.stop_frame_spin.value()) == expected
    tab.stop_frame_spin.setValue(expected[1] - 1)
    assert tab.stop_frame_spin.property("processingRangeMismatch")
    assert "#c62828" in tab.stop_frame_spin.styleSheet()
    tab._update_action_state()
    tab.trial_combo.setCurrentIndex(tab.trial_combo.findData("E1_2"))
    assert tab.stop_frame_spin.value() == expected[1] - 1
    assert records == before
    tab.stop_frame_spin.setValue(expected[1])
    assert not tab.stop_frame_spin.property("processingRangeMismatch")
    # Actual checkbox callback changes only tracking scope, not Processing trial membership/timing.
    tab.tracking_trial_selector._toggle_item(tab.tracking_trial_selector.model().index(0, 0))
    assert tab.tracking_trial_selector.checked_data() == ("E1_2",)
    assert tab.start_frame_spin.value() > expected[0]
    assert records == before


def test_tracking_worker_starts_at_mapping_and_covers_all_selected_trials(aligned_tab, monkeypatch):
    tab, records = aligned_tab
    prepare(tab)
    workers = []
    monkeypatch.setattr(tab._pool, "start", workers.append)
    assert tab.start_frame_spin.value() > tab._annotation_frame_index
    assert tab.track_button.isEnabled(), tab.track_button.toolTip()
    assert tab.start_tracking()
    worker = workers[0]
    assert worker.start_frame == 0  # Warm-up before first requested trial is retained.
    assert worker.stop_frame == tab._tracking_expected_bounds[1]
    assert tab._timestamps[worker.stop_frame] >= records["E1_2"]["segment_end_s"]
    assert worker.shared_initial_geometry["kind"] == "tracking_initialization_mapping"
    assert worker.shared_initial_geometry["profile"]["dimensions_verified"]
    tab._active_worker = None


def test_mapping_after_selected_start_allows_forward_tracking_with_explicit_missing_prefix(
    aligned_tab, monkeypatch,
):
    tab, records = aligned_tab
    prepare(tab)
    before = deepcopy(records)
    tab._annotation_frame_index = 9
    tab._update_action_state()
    assert tab.track_button.isEnabled(), tab.track_button.toolTip()
    assert "remain uncovered" in tab.tracking_scope_note.text()
    assert "remain uncovered" in tab.track_button.toolTip()
    workers = []
    monkeypatch.setattr(tab._pool, "start", workers.append)
    assert tab.start_tracking()
    assert workers[0].start_frame == 9
    assert workers[0].stop_frame == tab._tracking_expected_bounds[1]
    scope = workers[0].shared_tracking_scope
    assert scope["uncovered_prefix_frames"] == [tab.start_frame_spin.value(), 8]
    assert records == before
    tab._active_worker = None


def test_mapping_at_selected_end_is_explicitly_blocked(aligned_tab):
    tab, _records = aligned_tab
    prepare(tab)
    tab._annotation_frame_index = tab.stop_frame_spin.value()
    tab._update_action_state()
    assert not tab.track_button.isEnabled()
    assert "Selected end must follow" in tab.track_button.toolTip()


def test_scope_save_restore_and_changed_clock_drops_manual_override(aligned_tab):
    tab, _records = aligned_tab
    prepare(tab)
    expected = tab._tracking_expected_bounds
    tab.stop_frame_spin.setValue(expected[1] - 1)
    payload = capture_scope(tab)
    refresh_scope(tab, reset=True)
    restore_scope(tab, payload)
    assert tab.stop_frame_spin.value() == expected[1] - 1
    payload["alignment_identities"]["E1_1"] = "different"
    restore_scope(tab, payload)
    assert tab.stop_frame_spin.value() == expected[1]
    assert not tab.stop_frame_spin.property("processingRangeMismatch")


def test_empty_scope_disables_tracking(aligned_tab):
    tab, _records = aligned_tab
    prepare(tab)
    tab.tracking_trial_selector.set_all_checked(False)
    assert not tab.track_button.isEnabled()
    assert "Select at least one" in tab.tracking_scope_note.text()
