"""Input permissions, automatic dispatch policy, layout and saved-setup migration."""

from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QGroupBox, QLabel
from test_video_prepared_tracking import _Reader, _result
from test_video_processing_handoff import mapped_tab as _mapped_tab
from test_video_tapnext_workflow import _select_backend
from test_video_tapnext_workflow import tapnext_tab as _tapnext_tab

from cervical_imu_lab.ui.video_workbench import _TrackingWorker
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile
from cervical_imu_lab.video.tracking_execution import execution_plan

mapped_tab = _mapped_tab
tapnext_tab = _tapnext_tab


def group_for(widget):
    parent = widget.parentWidget()
    while not isinstance(parent, QGroupBox):
        parent = parent.parentWidget()
    return parent


def test_tracking_input_layout(mapped_tab):
    tab = mapped_tab
    assert group_for(tab.preview_scope_combo).title() == "Video preparation"
    assert group_for(tab.preview_representation_combo).title() == "Tracking input"
    assert group_for(tab.ab_profile_a_combo).title() == "A/B Comparison"
    assert group_for(tab.ab_profile_b_combo).title() == "A/B Comparison"
    parent = group_for(tab.preprocessing_profile_combo).parentWidget()
    titles = [parent.layout().itemAt(i).widget().title()
              for i in range(parent.layout().count())
              if isinstance(parent.layout().itemAt(i).widget(), QGroupBox)]
    assert titles.index("Tracking input") + 1 == titles.index("Tracking backend")
    assert titles.index("A/B Comparison") + 1 == titles.index("Session")
    assert "Exploratory blinded annotations / candidate screening" not in titles
    assert isinstance(tab.processing_mode_status, QLabel)
    assert not hasattr(tab, "processing_mode_combo")
    assert not hasattr(tab, "rigid_geometry_assistance_checkbox")
    assert not hasattr(tab, "ab_geometry_a_combo")
    assert not hasattr(tab, "ab_geometry_b_combo")


def test_retired_stage_g_settings_cannot_be_reenabled_by_old_setup(mapped_tab, tmp_path):
    tab = mapped_tab
    payload = tab.session_payload()
    payload["preprocessing"]["rigid_geometry_assistance"] = True
    payload["preprocessing"]["ab_geometry_a"] = "measured_2d"
    payload["preprocessing"]["ab_geometry_b"] = "measured_2d"
    tab.load_session(tmp_path / "legacy.videosetup.json", setup_payload=payload)
    restored = tab._preprocessing_payload()
    assert restored["rigid_geometry_assistance"] is False
    assert restored["ab_geometry_a"] == restored["ab_geometry_b"] == "unassisted"
    assert tab.geometry_assistance_checkbox.isChecked()  # Measured centre offsets remain.
    assert payload["preprocessing"]["rigid_geometry_assistance"] is True


@pytest.mark.parametrize("backend", ["tapnext", "tapir", "tapir_online", "klt", "advanced_klt"])
def test_profile_permissions_apply_to_current_and_both_branches(mapped_tab, backend):
    tab = mapped_tab
    _select_backend(tab, backend)
    classical = backend in {"klt", "advanced_klt"}
    assert tab.allow_learned_deviation_checkbox.isHidden() == classical
    assert (tab.allow_learned_deviation_checkbox.text()
            == "Allow experimental preprocessing for neural trackers")
    combos = (tab.preprocessing_profile_combo, tab.ab_profile_a_combo, tab.ab_profile_b_combo)
    for combo in combos:
        assert combo.findData("learned_native_rgb") == -1
        enabled = [combo.itemData(i) for i in range(combo.count()) if combo.model().item(i).isEnabled()]
        assert (len(enabled) > 1) if classical else enabled == ["off"]
    tab.allow_learned_deviation_checkbox.setChecked(True)
    for combo in combos:
        index = combo.findData("classical_clahe")
        assert combo.model().item(index).isEnabled()
        combo.setCurrentIndex(index)
    tab.allow_learned_deviation_checkbox.setChecked(False)
    for combo in combos:
        assert combo.currentData() == ("classical_clahe" if classical else "off")
    if not classical:
        assert "Reset Current profile, A configuration, B configuration" in tab.input_permission_note.text()
        assert tab.input_permission_note.text() == tab.ab_input_permission_note.text()


def add_review(tab, edges):
    lower, upper = edges["S3"]
    tab.canvas.set_edge("S3", lower + (7, 1), upper + (7, 1))
    tab.add_keyframe_button.click()
    assert 6 in tab._reviewed_tracking_keyframes()


@pytest.mark.parametrize("backend", ["tapnext", "klt", "tapir", "tapir_online"])
def test_reviewed_frames_are_used_or_blocked_including_ab(tapnext_tab, monkeypatch, backend):
    tab, edges = tapnext_tab
    add_review(tab, edges)
    _select_backend(tab, backend)
    plan = tab._automatic_execution_plan()
    supported = backend in {"tapnext", "klt"}
    assert bool(plan["blocked_reason"]) != supported
    assert tab.track_button.isEnabled() == supported
    if not supported:
        assert "cannot use later reviewed frames" in tab.processing_mode_status.text()
        assert not tab.run_ab_button.isEnabled()
        assert not tab._start_ab_worker()
        assert "cannot use later reviewed frames" in tab.ab_status.text()
        return
    dispatched = []
    original_pool = tab._pool
    monkeypatch.setattr(tab, "_pool", SimpleNamespace(start=dispatched.append))
    tab.allow_learned_deviation_checkbox.setChecked(True)
    tab.ab_profile_b_combo.setCurrentIndex(tab.ab_profile_b_combo.findData("classical_gray"))
    try:
        assert tab._start_ab_worker()
        pair = dispatched[0]
        for worker in (pair.worker_a, pair.worker_b):
            assert tuple(worker.reviewed_keyframes) == (6,)
            assert worker.processing_mode == "offline_full_sequence"
    finally:
        tab._active_worker = None
        tab._pool = original_pool


@pytest.mark.parametrize("allowed", [False, True])
def test_save_reopen_permissions_and_legacy_native_alias(mapped_tab, tmp_path, allowed):
    tab = mapped_tab
    _select_backend(tab, "tapnext")
    tab.allow_learned_deviation_checkbox.setChecked(True)
    tab.preprocessing_profile_combo.setCurrentIndex(tab.preprocessing_profile_combo.findData("classical_gray"))
    tab.ab_profile_b_combo.setCurrentIndex(tab.ab_profile_b_combo.findData("classical_clahe"))
    payload = tab.session_payload()
    payload["preprocessing"]["processing_mode"] = "native"
    payload["preprocessing"]["ab_profile_a"] = "learned_native_rgb"
    payload["preprocessing"]["advanced_parameters"]["learned_contract_deviation_explicit"] = allowed
    tab.allow_learned_deviation_checkbox.setChecked(False)
    tab.load_session(tmp_path / "setup.videosetup.json", setup_payload=payload)
    assert tab.allow_learned_deviation_checkbox.isChecked() == allowed
    assert tab.preprocessing_profile_combo.currentData() == ("classical_gray" if allowed else "off")
    assert tab.ab_profile_a_combo.currentData() == "off"
    assert tab.ab_profile_b_combo.currentData() == ("classical_clahe" if allowed else "off")
    assert tab._preprocessing_config().mode.value == "offline_full_sequence"
    if not allowed:
        assert "Reset" in tab.input_permission_note.text()
    path = tmp_path / "actual.videosetup.json"
    tab.save_session(path)
    tab.load_session(path)
    assert tab.allow_learned_deviation_checkbox.isChecked() == allowed
    assert tab._preprocessing_payload()["execution_plan"]["policy"] == "backend_and_reviewed_frames_v1"


@pytest.mark.parametrize("backend, mode, behavior", [
    ("tapir", "offline_full_sequence", "native_sequence_model"),
    ("tapir_online", "causal_diagnostic", "native_causal_model"),
    ("tapnext", "offline_full_sequence", "native_sequence_model"),
    ("tapnext_base", "causal_diagnostic", "native_causal_model"),
    ("cotracker3", "offline_full_sequence", "native_windowed_online_model"),
])
def test_mode_is_derived_from_selected_model(backend, mode, behavior):
    plan = execution_plan(backend)
    assert plan["processing_mode"] == mode
    assert plan["execution_behavior"] == behavior


def test_unusable_reviewed_annotations_are_not_silently_dropped(tapnext_tab):
    tab, edges = tapnext_tab
    add_review(tab, edges)
    tab._corrections[6]["S3"]["visible"] = False
    tab._update_action_state()
    assert not tab.track_button.isEnabled()
    assert not tab.run_ab_button.isEnabled()
    assert "frame 6/S3" in tab.processing_mode_status.text()
    assert "Occluded, incomplete" in tab.processing_mode_status.text()
    assert tab._corrections[6]["S3"]["reviewed_keyframe"]


def test_neural_experimental_scale_and_ab_only_advanced_settings(mapped_tab):
    tab = mapped_tab
    _select_backend(tab, "tapnext")
    scale = tab.preprocessing_scale_combo
    assert not scale.model().item(scale.findData(2.0)).isEnabled()
    tab.allow_learned_deviation_checkbox.setChecked(True)
    scale.setCurrentIndex(scale.findData(2.0))
    tab.ab_profile_b_combo.setCurrentIndex(tab.ab_profile_b_combo.findData("classical_denoise_clahe"))
    assert tab.preprocessing_profile_combo.currentData() == "off"
    assert tab.custom_preprocessing_checkbox.isEnabled()
    tab.custom_preprocessing_checkbox.setChecked(True)
    assert not tab.denoise_sigma_spin.isHidden()
    tab.allow_learned_deviation_checkbox.setChecked(False)
    assert scale.currentData() == 1.0
    assert "tracker-input scale" in tab.input_permission_note.text()
    assert tab.denoise_sigma_spin.isHidden()


def test_permission_reset_preserves_existing_baseline(tapnext_tab):
    tab, _edges = tapnext_tab
    baseline = tab.tracking_result
    endpoints = baseline.endpoints_xy.copy()
    metadata = baseline.metadata
    tab.allow_learned_deviation_checkbox.setChecked(True)
    tab.preprocessing_profile_combo.setCurrentIndex(tab.preprocessing_profile_combo.findData("classical_gray"))
    tab.allow_learned_deviation_checkbox.setChecked(False)
    assert tab.tracking_result is baseline
    np.testing.assert_array_equal(baseline.endpoints_xy, endpoints)
    assert baseline.metadata is metadata


def test_klt_worker_does_not_drop_reviews_for_old_native_setting(qtbot, monkeypatch, tmp_path):
    source = _Reader()
    source.close = lambda: None
    source.assert_source_unchanged = lambda **_kwargs: None
    monkeypatch.setattr("cervical_imu_lab.video.io.VideoReader", lambda _path: source)
    calls = []

    class Tracker:
        def track_video(self, reader, edges, profile, **kwargs):
            calls.append(kwargs)
            endpoints = np.repeat(np.asarray(edges[0].endpoints_xy)[None, None], 2, axis=0)
            return replace(_result(profile, endpoints), backend_id="klt")

    monkeypatch.setattr("cervical_imu_lab.video.backends.klt.KLTTracker", lambda **_kwargs: Tracker())
    edge = HolderEdge("S1", (4., 3.), (4., 7.))
    worker = _TrackingWorker(
        path=tmp_path / "video.MOV", edges=(edge,), profile=HolderGeometryProfile("holder", 10.),
        backend_id="klt", start_frame=0, stop_frame=1, cancel_event=Event(),
        reviewed_keyframes={1: (replace(edge, frame_index=1),)}, processing_mode="native",
        use_prepared_cache=False)
    results, failures = [], []
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda message, trace: failures.append((message, trace)))
    worker.run()
    assert not failures, failures
    assert tuple(calls[0]["reviewed_keyframes"]) == (1,)
    provenance = results[0].metadata["offline_workbench_run"]
    assert provenance["execution_plan"]["reviewed_frames_used"] == (1,)
    assert provenance["legacy_requested_processing_mode"] == "native"
    assert provenance["measured_2d_geometry_assistance"] is False
    assert provenance["stage_k_execution_configuration"]["settings"]["rigid_geometry_assistance"] is False
    assert worker.geometry_assisted_tracking is None
