"""Nonvisual Methods calculation bindings and inline Processing error display."""

from dataclasses import replace
from threading import Event
from types import SimpleNamespace

from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QLabel, QProgressBar, QPushButton
from test_imu_comparison_dropdowns import _Adapter
from test_processing_ui_cleanup import processing  # noqa: F401

from cervical_imu_lab.services import RunMode, RunRequest, TrialRecord
from cervical_imu_lab.services.estimator_branches import pack_estimator_branches
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.workbench import WorkbenchWindow


def test_methods_hidden_comparison_preserves_state_and_trial_toggle_labels(qtbot):
    tab = ImuComparisonWorkspace(adapter=_Adapter(), trials=(TrialRecord("E1_1", "E1", "E-to-F", 2., 100.),))
    qtbot.addWidget(tab)
    tab.show()
    assert tab.comparison_card.isHidden()
    assert tab.family_combo.currentText() == "Parameter sensitivity"
    assert tab.reference_label.isHidden()
    assert tab.trial_summary.text() == "1 trial selected"
    labels = [label.text() for label in tab.findChildren(QLabel)
              if label.isVisibleTo(tab) and label.property("sectionTitle")]
    assert not any(label[:1].isdigit() and " · " in label for label in labels)
    assert "Trials" in labels and "Variants" in labels
    assert "Required evidence" not in labels
    assert not hasattr(tab, "evidence_card")
    assert not any("External evidence" in button.text() or "JSON" in button.text()
                   for button in tab.findChildren(QPushButton))
    before = tab._selected_trial_ids()
    tab.show_trials_button.click()
    assert tab.show_trials_button.text() == "Hide trial selection"
    assert not tab.trial_details.isHidden()
    tab.show_trials_button.click()
    assert tab.show_trials_button.text() == "Show trial selection"
    with QSignalBlocker(tab.show_trials_button):
        tab.show_trials_button.setChecked(True)
    tab._update_actions()  # Restore suppresses widget signals.
    assert tab.show_trials_button.text() == "Hide trial selection"
    assert not tab.trial_details.isHidden()
    assert tab._selected_trial_ids() == before
    tab.shutdown()


def test_processing_errors_follow_information_without_mutating_saved_result(processing):  # noqa: F811
    tab, adapter = processing
    result = adapter.compute(RunRequest(1, RunMode.PREVIEW, tab.parameter_values(), ("E1_1",), "E1_1"),
                             Event(), lambda *_: None)
    result = replace(result, warnings=("Keep the original information.",))
    result = pack_estimator_branches("causal_vqf", {"causal_vqf": result}, {"gyro_only": "missing samples"})
    digest = run_result_semantic_sha256(result)
    tab.set_result(result)
    assert tab.warning_text.text() == "• Keep the original information."
    assert "missing samples" in tab.processing_errors.text()
    previous = tab.warning_text.text(), tab.axis_quality.text()
    progress, status = QProgressBar(), QLabel()
    owner = SimpleNamespace(algorithm_tab=tab, progress=progress, status_generation=status,
                            statusBar=lambda: SimpleNamespace(showMessage=lambda _: None))
    WorkbenchWindow._job_failed(owner, 2, "Bad calibration", "Original traceback")
    assert tab.processing_errors.text() == "Processing failed: Bad calibration"
    assert tab.processing_errors.toolTip() == "Original traceback"
    assert (tab.warning_text.text(), tab.axis_quality.text()) == previous
    assert run_result_semantic_sha256(result) == digest
    WorkbenchWindow._job_started(owner, 3, "preview")
    assert tab.processing_errors.isHidden()
