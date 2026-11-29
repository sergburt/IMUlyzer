"""Mode-local evidence, transactional completion and exact downstream binding."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from test_video_tapnext_workflow import tapnext_tab as _tapnext_tab, _select_backend
from test_shared_video_workbench_integration import shared_window as _shared_window

from cervical_imu_lab.ui import video_tracking_history as history
from cervical_imu_lab.ui.session_video import capture_video, restore_video

tapnext_tab = _tapnext_tab
shared_window = _shared_window


def install(tab, source, mode):
    tab.correction_mode_combo.setCurrentIndex(tab.correction_mode_combo.findData(mode))
    result = history.stamp(replace(source, backend_id="tapnext"), history.inputs(tab))
    history.append(tab, result)
    history.activate(tab)
    return result


def test_neither_one_both_and_latest_compatible(tapnext_tab, monkeypatch):
    tab, _ = tapnext_tab
    source = tab.tracking_result
    tab._tracking_result = None
    tab._tracking_results_by_backend.clear()
    tab._tapnext_result_revisions.clear()
    launches = []
    monkeypatch.setattr(tab._pool, "start", launches.append)
    for mode in history.MODES:
        tab.correction_mode_combo.setCurrentIndex(tab.correction_mode_combo.findData(mode))
        history.activate(tab)
        assert tab.tracking_result is None
        assert tab.tracking_revision_combo.currentText() == "Not processed."
    fb = install(tab, source, "forward_backward")
    tab.correction_mode_combo.setCurrentIndex(1)
    assert tab.tracking_result is None
    fo = install(tab, source, "forward_only")
    assert history.is_current(tab)
    tab.correction_mode_combo.setCurrentIndex(0)
    assert tab.tracking_result is fb
    tab.correction_mode_combo.setCurrentIndex(1)
    assert tab.tracking_result is fo
    assert not launches
    # A newer revision for different inputs must not hide an older compatible one.
    snapshot = history.inputs(tab)
    changed = deepcopy(snapshot)
    changed["stop_frame"] += 1
    stale = history.stamp(replace(source, backend_id="tapnext"), changed)
    history.append(tab, stale)
    history.activate(tab, latest=True)
    assert tab.tracking_result is fo
    tab.tracking_revision_combo.setCurrentIndex(tab.tracking_revision_combo.count() - 1)
    assert tab.tracking_result is stale
    assert "Outdated" in tab.tracking_revision_combo.currentText()


def test_inputs_shared_and_revisions_never_mutate(tapnext_tab):
    tab, edges = tapnext_tab
    source = tab.tracking_result
    fb = install(tab, source, "forward_backward")
    fo = install(tab, source, "forward_only")
    frozen = deepcopy(history.json_safe(fo.metadata[history.FIELD]))
    tab.show_frame(6)
    lower, upper = edges["S2"]
    tab.canvas.set_edge("S2", lower + (3, 0), upper + (3, 0))
    tab.add_keyframe_button.click()
    assert not history.is_current(tab)
    assert "Outdated" in tab.tracking_revision_combo.currentText()
    tab.correction_mode_combo.setCurrentIndex(0)
    assert tab.tracking_result is fb
    assert not history.is_current(tab)
    assert 6 in tab._reviewed_tracking_keyframes()
    assert history.json_safe(fo.metadata[history.FIELD]) == frozen


def test_display_settings_do_not_make_result_outdated(tapnext_tab):
    tab, _ = tapnext_tab
    result = install(tab, tab.tracking_result, "forward_only")
    tab.show_frame(9)
    tab.show_labels.setChecked(not tab.show_labels.isChecked())
    tab.pass_cache_checkbox.setChecked(False)
    tab.preview_scope_combo.setCurrentIndex(1)
    assert history.is_current(tab, result)


@pytest.mark.parametrize("outcome", ["success", "cancel", "failure", "finalization_failure"])
def test_completion_transaction(tapnext_tab, monkeypatch, outcome):
    tab, _ = tapnext_tab
    source = tab.tracking_result
    other = install(tab, source, "forward_backward")
    previous = install(tab, source, "forward_only")
    sent = []
    monkeypatch.setattr(tab._pool, "start", sent.append)
    monkeypatch.setattr(tab, "_stage_k_tracking_candidate", lambda _result: None)
    assert tab.start_tracking(), tab.tracking_status.text()
    result = replace(source, backend_id="tapnext", profile=sent[0].profile)
    if outcome == "failure":
        tab._tracking_failed("test failure", "worker failed")
    else:
        if outcome == "cancel":
            tab.cancel_tracking()
        if outcome == "finalization_failure":
            def fail(_result):
                raise ValueError("renderer failed")
            monkeypatch.setattr(tab, "_stage_k_tracking_candidate", fail)
        tab._tracking_completed(result)
    tab._tracking_finished()
    assert tab._tapnext_mode_history["forward_backward"][-1] is other
    if outcome == "success":
        assert len(tab._tapnext_mode_history["forward_only"]) == 2
        assert tab.tracking_result is not previous
        assert history.is_current(tab), tab.tracking_revision_combo.currentText()
    else:
        assert tab._tapnext_mode_history["forward_only"] == [previous]
        assert tab.tracking_result is previous


def test_save_reopen_both_selected_revisions_and_active_mode(tapnext_tab, tmp_path):
    tab, _ = tapnext_tab
    source = tab.tracking_result
    fb = install(tab, source, "forward_backward")
    fo1 = install(tab, source, "forward_only")
    install(tab, source, "forward_only")
    tab.tracking_revision_combo.setCurrentIndex(0)
    assert tab.tracking_result is fo1
    selected = dict(tab._tapnext_selected_revisions)
    payload = capture_video(tab, tmp_path)
    tab.correction_mode_combo.setCurrentIndex(0)
    assert not restore_video(tab, payload, tmp_path)
    assert tab.correction_mode_combo.currentData() == "forward_only"
    assert tab._tapnext_selected_revisions == selected
    assert tab.tracking_result.metadata[history.FIELD]["id"] == fo1.metadata[history.FIELD]["id"]
    np.testing.assert_array_equal(tab.tracking_result.centers_xy, fo1.centers_xy)
    assert history.is_current(tab)
    tab.correction_mode_combo.setCurrentIndex(0)
    assert tab.tracking_result.metadata[history.FIELD]["id"] == fb.metadata[history.FIELD]["id"]


def test_legacy_result_is_preserved_but_unverified(tapnext_tab):
    tab, _ = tapnext_tab
    original = tab.tracking_result
    tab.correction_mode_combo.setCurrentIndex(1)
    assert tab.tracking_result is None
    tab.correction_mode_combo.setCurrentIndex(0)
    assert "Outdated" in tab.tracking_revision_combo.currentText()
    np.testing.assert_array_equal(tab.tracking_result.endpoints_xy, original.endpoints_xy)
    history.migrate(tab)
    history.migrate(tab)
    assert len(tab._tapnext_mode_history["forward_backward"]) == 1


@pytest.mark.parametrize("processed", [False, True])
def test_save_reopen_unprocessed_mode_does_not_borrow_other_history(tapnext_tab, tmp_path, processed):
    tab, _ = tapnext_tab
    source = tab.tracking_result
    tab._tracking_result = None
    tab._tracking_results_by_backend.clear()
    if processed:
        install(tab, source, "forward_backward")
    tab.correction_mode_combo.setCurrentIndex(1)
    payload = capture_video(tab, tmp_path)
    assert not restore_video(tab, payload, tmp_path)
    assert tab.correction_mode_combo.currentData() == "forward_only"
    assert tab.tracking_result is None
    assert tab.tracking_revision_combo.currentText() == "Not processed."
    assert bool(tab._tapnext_mode_history.get("forward_backward")) == processed


def test_changed_settings_and_clear_mapping_preserve_outdated_history(tapnext_tab):
    tab, _ = tapnext_tab
    source = tab.tracking_result
    result = install(tab, source, "forward_only")
    old_stop = tab.stop_frame_spin.value()
    tab.stop_frame_spin.setValue(old_stop - 1)
    assert not history.is_current(tab)
    tab.stop_frame_spin.setValue(old_stop)
    assert history.is_current(tab)
    tab.clear_annotations()
    assert result in tab._tapnext_mode_history["forward_only"]
    history.activate(tab)
    assert tab.tracking_result is result
    assert "Outdated" in tab.tracking_revision_combo.currentText()


def test_invalid_history_identity_is_rejected(tapnext_tab):
    tab, _ = tapnext_tab
    result = install(tab, tab.tracking_result, "forward_only")
    history.validate({"forward_only": [result]}, {"forward_only": result.metadata[history.FIELD]["id"]})
    with pytest.raises(ValueError, match="identity"):
        history.validate({"forward_backward": [result]}, {})
    with pytest.raises(ValueError, match="does not exist"):
        history.validate({"forward_only": [result]}, {"forward_only": "missing"})
    with pytest.raises(ValueError, match="duplicate"):
        history.validate({"forward_only": [result, result]}, {})


def test_mode_switch_and_retracking_never_rebind_existing_run(shared_window, monkeypatch):
    window, run, _ = shared_window
    tab = window.video_tracking_tab
    registry = tab.shared_video_registry
    before = deepcopy(registry.runs)
    records = deepcopy(registry.comparisons)
    source = tab.tracking_result
    _select_backend(tab, "tapnext")
    fb = install(tab, source, "forward_backward")
    fo = install(tab, source, "forward_only")
    # Normal subsequent refresh may publish preparation, never retarget the RUN.
    tab._refresh_comparison()
    assert registry.runs == before
    assert registry.comparisons == records
    original_id = registry.resolve(run.run_id, "E1_1")["dataset"]["dataset_sha256"]
    assert original_id != registry.current_datasets[tab._video_sha256]
    frozen = registry.datasets[registry.current_datasets[tab._video_sha256]]
    assert frozen["tracking"]["metadata"][history.FIELD]["id"] == fo.metadata[history.FIELD]["id"]
    # Switching back to a known revision should reuse its dataset, not serialize
    # large arrays again on the GUI thread.
    monkeypatch.setattr("cervical_imu_lab.ui.shared_video_controller.dataset_from_tracking",
                        lambda *_a, **_kw: pytest.fail("Known revision was serialized again"))
    tab.correction_mode_combo.setCurrentIndex(0)
    assert tab.tracking_result is fb
    assert registry.runs == before


def test_new_processing_never_borrows_other_mode_or_outdated_result(shared_window, qtbot):
    from cervical_imu_lab.ui.processing_geometry import ProcessingGeometryControls

    window, run, _ = shared_window
    tab = window.video_tracking_tab
    source = tab.tracking_result
    _select_backend(tab, "tapnext")
    install(tab, source, "forward_backward")
    tab._refresh_comparison()
    registry = tab.shared_video_registry
    binding = registry.resolve(run.run_id, "E1_1")["binding_sha256"]
    controls = ProcessingGeometryControls()
    qtbot.addWidget(controls)
    controls.video = tab
    tab.correction_mode_combo.setCurrentIndex(1)
    assert not controls.request_datasets()
    tab.correction_mode_combo.setCurrentIndex(0)
    tab.stop_frame_spin.setValue(tab.stop_frame_spin.value() - 1)
    assert not history.is_current(tab)
    assert not controls.request_datasets()
    assert registry.resolve(run.run_id, "E1_1")["binding_sha256"] == binding


def test_reopen_displays_selected_revision_not_the_old_run_reference(shared_window, tmp_path):
    window, _run, _ = shared_window
    tab = window.video_tracking_tab
    source = tab.tracking_result
    _select_backend(tab, "tapnext")
    install(tab, source, "forward_backward")
    fo = install(tab, source, "forward_only")
    tab._refresh_comparison()
    expected_registry = tab.shared_video_registry.to_dict()
    payload = capture_video(tab, tmp_path)
    tab.correction_mode_combo.setCurrentIndex(0)
    assert not restore_video(tab, payload, tmp_path)
    assert tab.shared_video_registry.to_dict() == expected_registry
    assert tab.shared_plots.dataset["tracking"]["metadata"][history.FIELD]["id"] == fo.metadata[history.FIELD]["id"]
    assert tab._shared_comparison_records == []
    assert "RUN-bound" in tab.shared_plots.message.text()
