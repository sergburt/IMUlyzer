"""Presentation cleanup must not alter the displayed RUN or processing controls."""

from dataclasses import replace
from threading import Event

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from cervical_imu_lab.services import DemoWorkbenchAdapter, PlaybackClock, RunMode, RunRequest
from cervical_imu_lab.services.models import EvidenceTier
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.ui.session_widget_state import capture_controls, restore_controls
from cervical_imu_lab.ui.tabs import AlgorithmLabTab

REMOVED_WARNING = (
    "No independent synchronized metric ground truth exists; differences are "
    "within-session repeatability."
)


@pytest.fixture
def processing(qtbot, tmp_path):
    adapter = DemoWorkbenchAdapter()
    tab = AlgorithmLabTab(adapter.parameter_specs(), adapter.trial_records(), PlaybackClock(), tmp_path)
    qtbot.addWidget(tab)
    tab.resize(1535, 900)
    tab.show()
    return tab, adapter


def test_header_order_actions_and_setup_ownership(processing, qtbot):
    tab, _ = processing
    row = tab.layout().itemAt(0).layout()
    assert row.itemAt(0).widget().text() == "Active trial"
    assert row.itemAt(1).widget() is tab.active_trial
    assert row.itemAt(2).widget() is tab.auto_preview
    assert row.itemAt(3).widget() is tab.estimator_controls
    assert row.itemAt(4).spacerItem() is not None
    assert row.itemAt(5).widget() is tab.mode_badge
    assert tab.mode_badge.text() == "NOT AVAILABLE"
    assert not tab.mode_badge.isHidden()
    for index, label, signal in (
        (6, "Preview", tab.previewRequested),
        (7, "Commit full run", tab.commitRequested),
        (8, "Cancel", tab.cancelRequested),
    ):
        button = row.itemAt(index).widget()
        assert button.text() == label
        with qtbot.waitSignal(signal):
            qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    assert tab.auto_preview.isChecked()
    assert tab.parameter_panel.isAncestorOf(tab.trajectories)
    assert tab.parameter_panel.isAncestorOf(tab.warning_text)
    assert tab.parameter_panel.isAncestorOf(tab.axis_quality)
    notes = tab.parameter_panel.presentation_notes
    assert notes.indexOf(tab.processing_errors) > notes.indexOf(tab.axis_quality)
    assert not hasattr(tab, "show_estimator_overlays")
    assert not hasattr(tab, "run_a") and not hasattr(tab, "run_b")
    assert not hasattr(tab, "phase_label")
    assert not hasattr(tab, "diagnostics_section")
    assert tab.chain_section.title_label.text() == "Sagittal reconstruction"
    assert tab.video.title_label.text() == "Video"
    assert tab.chain_plot._title == tab.signal_plot._title == ""
    assert tab.signal_section.title_label.text() == "Synchronized signal and residual traces"
    labels = [label.text() for label in tab.findChildren(QLabel) if label.isVisibleTo(tab)]
    assert "Setup" in labels
    for removed in (
        "Algorithm laboratory", "Algorithm parameters", "Measured inputs, calibration estimates",
        "External model coordinates; not vertebral anatomy", "NOT HARDWARE SYNCHRONIZED",
        "Video-derived 2D proxy / context only", "Diagnostics and A/B comparison",
        "Peak external angle", "Repeatability RMS", "Constraint RMS", "Solver",
    ):
        assert not any(removed in label for label in labels)


@pytest.mark.parametrize("mode", [RunMode.PREVIEW, RunMode.COMMITTED])
@pytest.mark.parametrize("tier", [EvidenceTier.EXPLORATORY, EvidenceTier.CORPUS_REGRESSION_VERIFIED])
def test_display_filter_preserves_numerical_result_and_all_other_warnings(processing, mode, tier):
    tab, adapter = processing
    parameters = tab.parameter_values()
    request = RunRequest(1, mode, parameters, ("E1_1",), "E1_1")
    result = adapter.compute(request, Event(), lambda *_: None)
    result = replace(result, evidence_tier=tier, warnings=(REMOVED_WARNING, "Keep this warning."))
    original_hash = run_result_semantic_sha256(result)
    tab.set_result(result)
    assert tab.result is result
    assert run_result_semantic_sha256(result) == original_hash
    assert result.warnings == (REMOVED_WARNING, "Keep this warning.")
    assert result.evidence_tier is tier
    assert tab.parameter_values() == parameters
    assert tab.mode_badge.text() == ("PREVIEW" if mode is RunMode.PREVIEW else "COMMITTED RUN")
    assert not tab.mode_badge.isHidden()
    assert tab.warning_text.text() == "• Keep this warning."
    assert "anatomical alignment" not in tab.axis_quality.text()
    assert not hasattr(tab, "evidence_badge")
    assert not hasattr(tab, "frame_badge")
    for card in (tab.metric_peak, tab.metric_repeatability, tab.metric_constraint, tab.metric_status):
        assert card.isHidden()
    robust = tab.trajectories.model().item(tab.trajectories.findData("branch:causal_vqf:robust"))
    robust.setCheckState(Qt.CheckState.Unchecked)
    tab.auto_preview.setChecked(False)
    state = capture_controls(tab)
    robust.setCheckState(Qt.CheckState.Checked)
    restore_controls(tab, state)
    assert "branch:causal_vqf:robust" not in tab.trajectories.checked_data()
    assert not tab.auto_preview.isChecked()
    assert run_result_semantic_sha256(result) == original_hash
