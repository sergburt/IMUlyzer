"""Offscreen interaction checks without opening or changing a user's session."""

from copy import deepcopy

import numpy as np
import pytest
from PySide6.QtCore import Qt
from test_shared_video_workbench_integration import shared_window as _shared_window
from test_video_draft_predictions import dataset, prediction
from test_video_tapnext_workflow import tapnext_tab as _tapnext_tab
from test_video_tracking_histories import install

from cervical_imu_lab.ui import video_tracking_history as history
from cervical_imu_lab.ui.session_video import capture_video, restore_video
from cervical_imu_lab.ui.video_prediction_review import frame_review
from cervical_imu_lab.video.measurement_dataset import with_draft_predictions

tapnext_tab = _tapnext_tab
shared_window = _shared_window


def test_markers_hover_missing_and_direction_connector(tapnext_tab):
    tab, _ = tapnext_tab
    result = prediction(invisible=True)
    for row, expected in [(0, "#2563eb"), (2, "#eab308"), (4, "#16a34a")]:
        review = frame_review(tab, result, row)
        tab.canvas.set_tracking_overlay(
            {}, visibility={"S1": bool(result.valid[row, 0])}, review_status=review
        )
        handle = tab.canvas._handles["S1", "lower"]
        assert handle.pen().color().name() == expected
        assert "S1" in handle.toolTip() and f"frame {row}" in handle.toolTip()
        assert "Confidence" in handle.toolTip()
        if row == 2:
            assert handle.brush().style() == Qt.BrushStyle.NoBrush
            assert "endpoint-wise forward/backward mean" in handle.toolTip()
            assert "threshold" in handle.toolTip()
    review = frame_review(tab, prediction(bad=lambda f, b: (f.fill(np.nan), b.fill(np.nan))), 2)
    tab.canvas.set_tracking_overlay({}, review_status=review)
    assert not tab.canvas._handles["S1", "lower"].isVisible()
    assert "lower" not in tab.canvas._edges.get("S1", {})
    assert any("no image position assigned" in item.toolTip() for item in tab.canvas._scene.items())


def test_review_navigation_pauses_does_not_promote(tapnext_tab, monkeypatch):
    tab, _ = tapnext_tab
    result = prediction()
    monkeypatch.setattr(tab, "_analysis_tracking_result", lambda: result)
    selected, paused = [], []
    monkeypatch.setattr(tab, "show_frame", selected.append)
    monkeypatch.setattr(tab, "pause_playback", lambda: paused.append(True))
    before = deepcopy(tab._corrections)
    tab._frame_index = 0
    tab.next_review_button.click()
    assert selected == [1]
    tab._frame_index = 4
    tab.previous_review_button.click()
    assert selected == [1, 3] and len(paused) == 2
    assert tab._corrections == before


def test_checkbox_setup_and_full_session_roundtrip_and_modes(tapnext_tab, tmp_path):
    tab, _ = tapnext_tab
    assert not tab.allow_yellow_predictions.isChecked()
    source = tab.tracking_result
    first = install(tab, source, "forward_backward")
    second = install(tab, source, "forward_only")
    original_inputs = history.json_safe(first.metadata[history.FIELD]["inputs"])
    fingerprint = history.inputs(tab)
    tab.allow_yellow_predictions.setChecked(True)
    assert history.inputs(tab) == fingerprint and history.is_current(tab)
    assert tab.yellow_prediction_warning.text() == "Draft calculations include unreviewed predictions."
    saved = tab.save_session(tmp_path / "draft.videosetup.json")
    tab.allow_yellow_predictions.setChecked(False)
    tab.load_session(saved)
    assert tab.allow_yellow_predictions.isChecked()
    # Setup loading preserves settings; full session loading also preserves revisions.
    install(tab, source, "forward_backward")
    install(tab, source, "forward_only")
    payload = capture_video(tab, tmp_path)
    tab.allow_yellow_predictions.setChecked(False)
    assert not restore_video(tab, payload, tmp_path)
    assert tab.allow_yellow_predictions.isChecked()
    tab.correction_mode_combo.setCurrentIndex(0)
    assert tab.allow_yellow_predictions.isChecked()
    assert history.json_safe(first.metadata[history.FIELD]["inputs"]) == original_inputs
    assert second.metadata.get("draft_calculations") is None


def test_policy_change_preserves_historical_run_and_binding(shared_window):
    window, run, _ = shared_window
    tab = window.video_tracking_tab
    registry = tab.shared_video_registry
    before_runs, before_comparisons = deepcopy(registry.runs), deepcopy(registry.comparisons)
    before_context = deepcopy(run.context)
    window._session_restoring = False
    tab.allow_yellow_predictions.setChecked(True)
    assert registry.runs == before_runs
    assert registry.comparisons == before_comparisons
    assert run.context == before_context
    assert tab.shared_plots.dataset["draft_calculations"]["enabled"]
    assert "Draft" in tab.shared_plots.message.text()
    tab.allow_yellow_predictions.setChecked(False)
    assert registry.runs == before_runs


def test_quick_view_playhead_does_not_decode_draft_again(qtbot, monkeypatch):
    from cervical_imu_lab.ui.shared_video_views import SharedVideoPlots
    from cervical_imu_lab.video import measurement_dataset

    plot = SharedVideoPlots()
    qtbot.addWidget(plot)
    draft = with_draft_predictions(dataset(), enabled=True)
    plot.set_measurements(draft, [])
    monkeypatch.setattr(
        measurement_dataset,
        "tracking_from_dataset",
        lambda *a, **k: pytest.fail("playhead redecoded tracking"),
    )
    for time in [0.0, 0.1, 0.2, 0.3]:
        plot.set_playhead(time)


def test_legacy_setup_missing_checkbox_defaults_off(tapnext_tab, tmp_path):
    tab, _ = tapnext_tab
    tab.allow_yellow_predictions.setChecked(True)
    payload = tab.session_payload()
    payload["preprocessing"].pop("allow_yellow_predictions")
    tab.load_session(tmp_path / "legacy.json", setup_payload=payload)
    assert not tab.allow_yellow_predictions.isChecked()
    assert not tab.yellow_prediction_warning.text()


def test_new_run_policy_normalizes_all_experiments_without_rewriting_registry(qtbot):
    from types import SimpleNamespace

    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
    from cervical_imu_lab.ui.processing_geometry import ProcessingGeometryControls

    registry = SharedVideoRegistry()
    strict = dataset()
    draft = with_draft_predictions(strict, enabled=True)
    registry.publish_dataset(draft)
    before = deepcopy(registry.datasets)
    selected = [False]
    video = SimpleNamespace(
        shared_video_registry=registry,
        _tracking_result=None,
        _video_sha256="another-experiment",
        backend_combo=SimpleNamespace(currentData=lambda: {"id": "klt"}),
        allow_yellow_predictions=SimpleNamespace(isChecked=lambda: selected[0]),
    )
    controls = ProcessingGeometryControls()
    qtbot.addWidget(controls)
    controls.video = video
    result = controls.request_datasets()
    assert list(result) == [strict["dataset_sha256"]]
    selected[0] = True
    assert list(controls.request_datasets()) == [draft["dataset_sha256"]]
    assert registry.datasets == before
