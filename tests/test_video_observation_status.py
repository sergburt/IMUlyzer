"""Prediction provenance must not masquerade as occlusion or low confidence."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGraphicsLineItem
from test_video_tapnext_workflow import tapnext_tab  # noqa: F401

from cervical_imu_lab.ui.style import COLORS, PLOT_COLORS
from cervical_imu_lab.ui.video_canvas import VideoAnnotationCanvas
from cervical_imu_lab.ui.video_observation_status import MODEL_PREDICTION_SOURCES, REVIEWED_SOURCES


def _labels(canvas):
    return [item.text() for item in canvas._overlay_items if hasattr(item, "text")]


@pytest.mark.parametrize("source", sorted(MODEL_PREDICTION_SOURCES))
@pytest.mark.parametrize("confidence", [1.0, 0.2])
def test_model_prediction_is_neutral_unless_confidence_is_low(qtbot, source, confidence):
    canvas = VideoAnnotationCanvas()
    qtbot.addWidget(canvas)
    canvas.set_tracking_overlay(
        {"S1": ((10, 20), (10, 10))}, visibility={"S1": True},
        confidence={"S1": confidence}, endpoint_observed={"S1": (False, False)},
        observation_source={"S1": source},
    )
    expected_color = COLORS["orange"] if confidence < 0.45 else PLOT_COLORS[0]
    label = "S1 · model prediction" + (" · low confidence" if confidence < 0.45 else "")
    assert label in _labels(canvas)
    for endpoint in ("lower", "upper"):
        handle = canvas._handles[("S1", endpoint)]
        assert handle.brush().style() == Qt.BrushStyle.NoBrush
        assert handle.pen().color().name().lower() == expected_color.lower()
        assert "Model prediction" in handle.toolTip()
        assert "partial" not in handle.toolTip().lower()
    edge = next(item for item in canvas._overlay_items if isinstance(item, QGraphicsLineItem))
    assert edge.pen().style() == Qt.PenStyle.SolidLine
    assert edge.pen().color().name().lower() == expected_color.lower()
    assert "model-visibility" in edge.toolTip()

    canvas.set_tracking_overlay({}, visibility={"S1": False})
    assert not canvas._handles[("S1", "lower")].isVisible()
    assert not any("S1 ·" in text for text in _labels(canvas))


@pytest.mark.parametrize("source", sorted(REVIEWED_SOURCES))
def test_reviewed_keyframe_has_distinct_manual_label(qtbot, source):
    canvas = VideoAnnotationCanvas()
    qtbot.addWidget(canvas)
    canvas.set_tracking_overlay(
        {"S1": ((10, 20), (10, 10))}, endpoint_observed={"S1": (True, True)},
        observation_source={"S1": source},
    )
    assert "S1 · manual reviewed" in _labels(canvas)
    assert "Manually reviewed" in canvas._handles[("S1", "lower")].toolTip()


def _neural_result(tab, source="tapnext_model_visible_prediction"):
    tracking = tab.tracking_result
    sources = np.full(tracking.valid.shape, source, dtype="<U64")
    sources[0] = "investigator_reviewed_initial_keyframe"
    observed = np.zeros_like(tracking.endpoint_observed)
    observed[0] = True
    return replace(tracking, observation_source=sources, endpoint_observed=observed,
                   confidence=np.ones_like(tracking.confidence), smoothed_endpoints_xy=None,
                   smoothed_centers_xy=None, smoothed_orientation_rad=None)


@pytest.mark.parametrize("source", [
    "tapnext_model_visible_prediction", "tapnext_corrected_bidirectional_agreement",
    "tapnext_corrected_forward_prediction", "tapir_model_visible_prediction",
    "cotracker3_model_visible_prediction",
])
def test_table_and_quality_separate_predictions_review_and_low_confidence(tapnext_tab, source):
    tab, _edges = tapnext_tab
    tracking = _neural_result(tab, source)
    confidence = tracking.confidence.copy()
    confidence[6, 1] = 0.2
    tab._tracking_result = replace(tracking, confidence=confidence)
    original_observed = tab.tracking_result.endpoint_observed.copy()
    tab.show_frame(6)
    tab._refresh_quality_plot()
    assert tab.holder_table.item(0, 1).text() == "Model prediction · model-visible"
    assert tab.holder_table.item(1, 1).text() == "Model prediction · model-visible · low confidence"
    assert tab.holder_table.item(0, 1).foreground().color().name() == COLORS["teal"].lower()
    assert tab.holder_table.item(1, 1).foreground().color().name() == COLORS["orange"].lower()
    summary = tab.quality_summary_label.text()
    assert "S1: 13/13 accepted (12 model predictions; 1 manual reviewed; 0 low confidence; 0 missing/rejected)" in summary
    assert "patch-only" not in summary
    tab.show_frame(0)
    assert tab.holder_table.item(0, 1).text() == "Manual reviewed · visible"
    np.testing.assert_array_equal(tab.tracking_result.endpoint_observed, original_observed)


def test_rejected_prediction_is_missing_not_claimed_physically_hidden(tapnext_tab):
    tab, _edges = tapnext_tab
    tracking = _neural_result(tab)
    valid = tracking.valid.copy()
    valid[6, 0] = False
    sources = tracking.observation_source.copy()
    sources[6, 0] = "missing"
    endpoints = tracking.endpoints_xy.copy()
    centers = tracking.centers_xy.copy()
    angles = tracking.orientation_rad.copy()
    endpoints[6, 0] = centers[6, 0] = angles[6, 0] = np.nan
    tab._tracking_result = replace(tracking, valid=valid, observation_source=sources,
                                   endpoints_xy=endpoints, centers_xy=centers, orientation_rad=angles)
    tab.show_frame(6)
    tab._refresh_quality_plot()
    assert tab.holder_table.item(0, 1).text() == "Missing / rejected"
    assert "does not establish physical occlusion" in tab.holder_table.item(0, 1).toolTip()
    assert not tab.canvas._handles[("S1", "upper")].isVisible()
    assert "S1: 12/13 accepted (11 model predictions; 1 manual reviewed; 0 low confidence; 1 missing/rejected)" in tab.quality_summary_label.text()


def test_manual_draft_and_review_labels_refresh_without_seeking(tapnext_tab):
    tab, _edges = tapnext_tab
    tracking = _neural_result(tab)
    tab._tracking_result = tracking
    tab.show_frame(6)
    lower, upper = tab.canvas.annotation_edges()["S1"]
    tab.canvas.set_edge("S1", lower + (1, 0), upper + (1, 0))
    assert "S1 · manual draft" in _labels(tab.canvas)
    assert tab.holder_table.item(0, 1).text() == "Manual draft · visible"
    tab._store_reviewed_keyframe()
    assert "S1 · manual reviewed" in _labels(tab.canvas)
    assert tab.holder_table.item(0, 1).text() == "Manual reviewed · visible"
    tab.show_frame(5)
    tab.show_frame(6)
    assert "S1 · manual reviewed" in _labels(tab.canvas)
    assert tab.tracking_result is tracking
    assert not tracking.endpoint_observed[6, 0].any()
    tab._remove_reviewed_keyframe()
    assert "S1 · model prediction" in _labels(tab.canvas)


def test_baseline_selector_refreshes_quality_provenance(tapnext_tab):
    from cervical_imu_lab.video.backends.tapnext_corrections import BASELINE_FIELDS

    tab, _edges = tapnext_tab
    baseline = _neural_result(tab)
    sources = baseline.observation_source.copy()
    sources[6, 0] = "investigator_reviewed_correction_keyframe"
    observed = baseline.endpoint_observed.copy()
    observed[6, 0] = True
    tab._tracking_result = replace(
        baseline, observation_source=sources, endpoint_observed=observed,
        metadata=dict(baseline.metadata,
                      tapnext_baseline_result={name: getattr(baseline, name) for name in BASELINE_FIELDS},
                      tapnext_representation="corrected"),
    )
    tab._update_action_state()
    tab.show_frame(6)
    tab._refresh_quality_plot()
    assert "11 model predictions; 2 manual reviewed" in tab.quality_summary_label.text()
    tab.tapnext_representation_combo.setCurrentIndex(tab.tapnext_representation_combo.findData("baseline"))
    assert "11 model predictions; 2 manual reviewed" not in tab.quality_summary_label.text()
    assert "12 model predictions; 1 manual reviewed" in tab.quality_summary_label.text()
    assert tab.holder_table.item(0, 1).text() == "Model prediction · model-visible"
    tab.tapnext_representation_combo.setCurrentIndex(tab.tapnext_representation_combo.findData("corrected"))
    assert "11 model predictions; 2 manual reviewed" in tab.quality_summary_label.text()


def test_installed_neural_result_status_does_not_claim_patch_consensus(tapnext_tab, monkeypatch):
    tab, _edges = tapnext_tab
    tracking = _neural_result(tab)
    tab._active_worker = SimpleNamespace(
        path=tab.video_path, start_frame=tab.annotation_frame_index,
        profile=tracking.profile, backend_id="tapnext",
        geometry_assisted_tracking=None, offline_multipass_result=None,
    )
    monkeypatch.setattr(tab, "_stage_k_tracking_candidate", lambda _result: None)
    try:
        tab._install_tracking_result(tracking)
    finally:
        tab._active_worker = None
    status = tab.tracking_status.text()
    assert "96 model predictions" in status
    assert "8 manually reviewed holder-frames" in status
    assert "patch-consensus" not in status
