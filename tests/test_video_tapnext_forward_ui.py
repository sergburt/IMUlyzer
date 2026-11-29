"""Correction mode stays separate from backend and survives both save workflows."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_video_tapnext_workflow import _select_backend, tapnext_tab as _tapnext_tab
from test_video_tracking_input_ui import add_review

from cervical_imu_lab.ui.session_video import capture_video, restore_video
from cervical_imu_lab.ui.video_setup import save_video_setup, load_video_setup

tapnext_tab = _tapnext_tab


def test_mode_visibility_and_backend_independence(tapnext_tab):
    tab, _ = tapnext_tab
    assert not tab.correction_mode_combo.isHidden()
    assert tab.correction_mode_combo.currentData() == "forward_backward"
    assert tab.correction_mode_combo.currentText() == "Forward/backward corrections"
    tab.correction_mode_combo.setCurrentIndex(1)
    assert tab.backend_combo.currentData()["id"] == "tapnext"
    assert "no reverse" in tab.processing_mode_status.text()
    _select_backend(tab, "klt")
    assert tab.correction_mode_combo.isHidden()
    assert tab._automatic_execution_plan()["tapnext_correction_mode"] is None
    _select_backend(tab, "tapnext")
    assert tab.correction_mode_combo.currentData() == "forward_only"


@pytest.mark.parametrize("kind", ["video-setup", "full-session-video"])
def test_mode_save_reopen_and_legacy_default(tapnext_tab, tmp_path, kind):
    tab, edges = tapnext_tab
    add_review(tab, edges)
    tab.correction_mode_combo.setCurrentIndex(1)
    if kind == "video-setup":
        saved = save_video_setup(tab, tmp_path / "forward.videosetup.json")
    else:
        saved = capture_video(tab, tmp_path)
    tab.correction_mode_combo.setCurrentIndex(0)
    if kind == "video-setup":
        load_video_setup(tab, saved)
    else:
        assert not restore_video(tab, saved, tmp_path)
    assert tab.correction_mode_combo.currentData() == "forward_only"
    old = tab.session_payload()
    del old["preprocessing"]["tapnext_correction_mode"]
    tab.load_session(tmp_path / "legacy.json", setup_payload=old)
    assert tab.correction_mode_combo.currentData() == "forward_backward"


@pytest.mark.parametrize("paired", [False, True])
def test_mode_dispatched_for_ordinary_and_both_ab_workers(tapnext_tab, monkeypatch, paired):
    tab, edges = tapnext_tab
    add_review(tab, edges)
    tab.correction_mode_combo.setCurrentIndex(1)
    sent, original_pool = [], tab._pool
    monkeypatch.setattr(tab, "_pool", SimpleNamespace(start=sent.append))
    try:
        if paired:
            tab.allow_learned_deviation_checkbox.setChecked(True)
            tab.ab_profile_b_combo.setCurrentIndex(tab.ab_profile_b_combo.findData("classical_gray"))
            assert tab._start_ab_worker()
            workers = (sent[0].worker_a, sent[0].worker_b)
        else:
            assert tab.start_tracking()
            workers = sent
        assert workers
        for worker in workers:
            assert worker.tapnext_correction_mode == "forward_only"
            assert worker.backend_id == "tapnext"
    finally:
        tab._active_worker = None
        tab._pool = original_pool


def test_future_reviews_do_not_expand_forward_preprocessing_crop(tapnext_tab):
    tab, edges = tapnext_tab
    add_review(tab, edges)
    tab.correction_mode_combo.setCurrentIndex(1)
    original = tab._reviewed_roi_points().copy()
    before = deepcopy(tab._corrections)
    tab._corrections[6]["S3"]["lower_xy"] = [900., 900.]
    np.testing.assert_array_equal(tab._reviewed_roi_points(), original)
    tab._corrections = before
    tab.correction_mode_combo.setCurrentIndex(0)
    assert len(tab._reviewed_roi_points()) > len(original)
