"""End-to-end consolidated Session restore using only isolated synthetic fixtures."""

from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox
from session_hydration_helpers import hydrate_saved_views
from test_imu_comparison_figures import _configuration, _matched_dataset

from cervical_imu_lab.estimation.comparison_runner import comparison_result_identity_sha256
from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator
from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode, RunRequest
from cervical_imu_lab.services.calibration_review import edit_review, reject_review
from cervical_imu_lab.services.jobs import GenerationJobManager
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.ui.workbench import WorkbenchWindow


def test_consolidated_session_restores_independent_sources_views_reviews_and_methods(
    qtbot, tmp_path, monkeypatch,
):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    adapter = DemoWorkbenchAdapter()
    trials = tuple(row.trial_id for row in adapter.trial_records())
    parameters = {spec.key: spec.default for spec in adapter.parameter_specs()}
    first = adapter.compute(RunRequest(1, RunMode.COMMITTED, parameters, trials, trials[0]),
                            Event(), lambda *_: None)
    first = replace(first, arrays={**first.arrays,
        "sweep_spatial_smoothness": np.array([0.1, 0.2]),
        "sweep_repeatability_rms_deg": np.array([1., 2.]),
        "sweep_baseline_difference_deg": np.array([2., 3.]),
    })
    second = replace(first, run_id="independent-analysis-run", generation_id=2,
                     positions=first.positions + 0.25)
    comparison = _matched_dataset(_configuration(OrientationEstimator.OFFLINE_VQF_6D)).result
    comparison_digest = comparison_result_identity_sha256(comparison)
    expected_results = {run.run_id: run_result_semantic_sha256(run) for run in (first, second)}
    windows = []

    def create(restore):
        window = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path,
                                 session_root=tmp_path / "isolated-library", restore_session=restore)
        qtbot.addWidget(window)
        windows.append(window)
        return window

    try:
        window = create(False)
        assert window.sessions.new("Consolidated synthetic roundtrip", "imu")
        window.algorithm_tab.auto_preview.setChecked(False)
        for run in (first, second):
            window.ledger.commit(run)
        window.current_result = first
        window._session_all_runs = {run.run_id: run for run in (first, second)}
        window.runs_tab.set_runs(window.ledger.values())
        window.runs_tab.run_a.setCurrentIndex(window.runs_tab.run_a.findData(first.run_id))
        window.runs_tab.run_b.setCurrentIndex(window.runs_tab.run_b.findData(second.run_id))
        window.runs_tab.sensitivity_source.setCurrentIndex(
            window.runs_tab.sensitivity_source.findData(first.run_id))
        window.analysis_workspace.register_result(first)
        window.analysis_workspace.register_result(second, select=True)
        window.analysis_workspace.set_selection(trials[:3], trials[:1])
        window.overlay_tab.show_median.setChecked(False)
        window.analysis_workspace.selection_card.set_collapsed(False)
        window.analysis_workspace.open_view("explore")
        assert window.analysis_workspace.refresh_scientific_preview()
        window.sessions.mark_complete("analysis")
        analysis_completion = deepcopy(window.sessions.workflow["steps"]["analysis"])

        # Retained Methods results now belong to Methods, not Publication.
        from cervical_imu_lab.services.comparison_registry import register_execution

        window._session_comparison_results = {}
        register_execution(window._session_comparison_results, comparison)
        window.imu_comparison_tab._manifest = comparison.manifest
        window.imu_comparison_tab._result = comparison

        # Store distinct draft/rejection against two exact trial scopes; neither
        # manual state claims numerical acceptance. No raw/model execution needed.
        window.algorithm_tab.set_active_trial(trials[0])
        window._sync_calibration_scope()
        calibration = window.calibration_tab
        first_scope = calibration.current_review.scope
        calibration._reviews.set(edit_review(calibration.current_review,
                                             window_s=(0.04, 1.2), request="reviewed_window"))
        window.algorithm_tab.set_active_trial(trials[1])
        window._sync_calibration_scope()
        second_scope = calibration.current_review.scope
        calibration._reviews.set(reject_review(calibration.current_review))
        calibration._restore_current_controls()
        window._selected_trials = trials[:2]
        window.project_tab.trial_model._included = set(trials[:2])
        window.data_qc_workspace.views.setCurrentIndex(1)
        window.methods_workspace.views.setCurrentIndex(1)
        window.sessions_tab.views.setCurrentIndex(1)
        window.clock.set_range(0, 10)
        window.clock.seek(3.25)
        window.clock.set_speed(2)
        expected_analysis = deepcopy(window.analysis_workspace.capture_state())
        expected_reviews = deepcopy(calibration.capture_reviews())
        assert window.sessions.save()
        session_id = window.sessions.record["session_id"]
        window.sessions.dirty = False
        window.sessions._baseline = window.sessions.signature()
        window.close()

        def forbidden(*args, **kwargs):
            raise AssertionError("Session restore launched a model or worker")

        monkeypatch.setattr(DemoWorkbenchAdapter, "compute", forbidden)
        monkeypatch.setattr(GenerationJobManager, "submit", forbidden)
        restored = create(True)
        assert restored.sessions.record is not None, restored.sessions.warnings
        assert restored.sessions.record["session_id"] == session_id
        assert restored.current_result is None and restored.analysis_workspace.result is None
        hydrate_saved_views(restored, qtbot, "processing", "analysis", "methods")
        assert restored.current_result.run_id == first.run_id
        assert restored.analysis_workspace.result.run_id == second.run_id
        assert restored.analysis_workspace.capture_state() == expected_analysis
        assert restored.sessions.workflow["steps"]["analysis"] == analysis_completion
        assert not hasattr(restored, "stage14_tab")
        assert restored.calibration_tab.capture_reviews() == expected_reviews
        assert restored.calibration_tab.current_review.scope == second_scope
        assert restored.calibration_tab.current_review.request == "rejected"
        assert restored.calibration_tab._reviews.get(first_scope).window_s == (0.04, 1.2)
        assert restored.calibration_tab._reviews.get(first_scope).request == "reviewed_window"
        assert restored._selected_trials == trials[:2]
        assert restored.data_qc_workspace.views.currentIndex() == 1
        assert restored.methods_workspace.views.currentIndex() == 1
        assert restored.methods_workspace.comparison_table.rowCount() > 3
        assert restored.runs_tab.run_a.currentData() == first.run_id
        assert restored.runs_tab.run_b.currentData() == second.run_id
        assert restored.runs_tab.sensitivity_source.currentData() == first.run_id
        assert first.run_id in restored.runs_tab.sensitivity_plot._title
        assert restored.sessions_tab.views.currentIndex() == 1
        assert not restored.clock.is_playing and not restored.jobs.is_busy
        assert not restored._preview_timer.isActive()
        assert restored.clock.time == 3.25 and restored.clock.speed == 2
        for run_id, digest in expected_results.items():
            assert run_result_semantic_sha256(restored._session_all_runs[run_id]) == digest
        np.testing.assert_array_equal(restored._session_all_runs[first.run_id].positions, first.positions)
        np.testing.assert_array_equal(restored._session_all_runs[second.run_id].positions, second.positions)
        from cervical_imu_lab.services.comparison_registry import (
            comparison_execution_sha256,
            resolve_comparison_source,
        )

        retained_comparison = resolve_comparison_source(
            restored._session_comparison_results,
            comparison.manifest.run_id,
            comparison_digest,
            execution_sha256=comparison_execution_sha256(comparison),
        )
        assert retained_comparison is not None
        assert comparison_result_identity_sha256(retained_comparison) == comparison_digest
        assert restored.analysis_workspace.result.run_id == second.run_id
        assert restored.current_result.run_id == first.run_id
    finally:
        for window in windows:
            window.sessions.can_close = lambda: True
            window.close()


@pytest.mark.parametrize("retained_mode", [RunMode.COMMITTED, RunMode.PREVIEW])
def test_core_accepted_calibration_cold_window_restore_keeps_exact_evidence_and_diagnostics(
    qtbot, tmp_path, monkeypatch, retained_mode,
):
    """Synthetic accepted provenance fixture, not a numerical calibration claim."""
    from hashlib import sha256

    class RawAdapter(DemoWorkbenchAdapter):
        def __init__(self):
            super().__init__()
            self._entries = {
                row.trial_id: {"source_csv": {"sha256": sha256(row.trial_id.encode()).hexdigest()}}
                for row in self.trial_records()
            }

        def inspect_calibration_input(self, trial_id):
            return {
                "trial_id": trial_id,
                "source_sha256": self._entries[trial_id]["source_csv"]["sha256"],
                "native_time_s": np.linspace(0.2295, 2.2295, 101),
                "sensor_ids": ("S2", "S1"),
                "acceleration_g": np.tile([0.0, 0.0, 1.0], (101, 2, 1)),
                "angular_velocity_deg_s": np.zeros((101, 2, 3)),
                "valid_mask": np.ones((101, 2), dtype=bool),
                "diagnostics": {},
            }

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Discard)
    adapter = RawAdapter()
    trials = tuple(row.trial_id for row in adapter.trial_records())
    parameters = {spec.key: spec.default for spec in adapter.parameter_specs()}
    generated = adapter.compute(RunRequest(1, RunMode.COMMITTED, parameters, trials, trials[0]),
                                Event(), lambda *_: None)
    windows = []

    def create(restore):
        window = WorkbenchWindow(RawAdapter(), tmp_path,
                                 session_root=tmp_path / "accepted-library", restore_session=restore)
        qtbot.addWidget(window)
        windows.append(window)
        return window

    def table_values(panel):
        return [[panel.sensor_table.item(row, column).text()
                 for column in range(panel.sensor_table.columnCount())]
                for row in range(panel.sensor_table.rowCount())]

    try:
        window = create(False)
        assert window.sessions.new("Synthetic accepted-core calibration", "imu")
        window.algorithm_tab.auto_preview.setChecked(False)
        window._sync_calibration_scope()
        panel = window.calibration_tab
        panel.start_s.setValue(0.04)
        panel.end_s.setValue(1.2)
        panel._emit_window("reviewed_window")
        request = panel.run_context()
        assert request["window_s"] == pytest.approx([0.2695, 1.4295])
        assert panel.current_review.window_s == (0.04, 1.2)
        scope = panel.current_review.scope
        result = replace(
            generated, run_id="synthetic-accepted-core-reference", mode=retained_mode,
            context={"calibration": request},
            source_hashes={trials[0]: scope.source_sha256},
            diagnostics={
                **generated.diagnostics,
                "active_trial": trials[0], "calibration_status": "accepted_reviewed_explicit",
                "calibration": {"sensor_ids": ["S2", "S1"], "corrected_gyro_rms_deg_s": [0.1, 0.2]},
                "sensor_assignment": [{"geometry_sensor_id": "S2", "placement": "C1"},
                                      {"geometry_sensor_id": "S1", "placement": "C0"}],
            },
        )
        if retained_mode is RunMode.COMMITTED:
            window.ledger.commit(result)
        window.current_result = result
        window._session_all_runs = {result.run_id: result}
        panel.set_result(result)
        accepted = panel.current_review
        assert accepted.acceptance.result_sha256 == run_result_semantic_sha256(result)
        assert accepted.acceptance.request_sha256 == accepted.request_sha256()
        expected_table = table_values(panel)
        assert expected_table[0][0] == "S2" and expected_table[0][3] == "0.1"
        assert expected_table[1][0] == "S1" and expected_table[1][3] == "0.2"

        window.algorithm_tab.set_active_trial(trials[1])
        window._sync_calibration_scope()
        panel.start_s.setValue(0.2)
        panel.end_s.setValue(0.8)
        panel._reject_window()
        other_review = panel.current_review
        assert panel._reviews.get(scope) == accepted
        window.algorithm_tab.set_active_trial(trials[0])
        window._sync_calibration_scope()
        assert panel.current_review == accepted
        assert table_values(panel) == expected_table  # Exact cached evidence returns with its own trial.
        if retained_mode is RunMode.PREVIEW:
            # Only the calibration evidence cache retains this old accepted
            # preview. Another committed result is now the primary display.
            unrelated = replace(generated, run_id="unrelated-current-committed")
            window.current_result = unrelated
            window.ledger.commit(unrelated)
            window._session_all_runs = {unrelated.run_id: unrelated}
        window.sessions.mark_complete("calibration")
        reviewed_workflow = deepcopy(window.sessions.workflow["steps"]["calibration"])
        assert window.sessions.save()
        session_id = window.sessions.record["session_id"]
        window.sessions.dirty = False
        window.sessions._baseline = window.sessions.signature()
        window.close()

        def forbidden(*args, **kwargs):
            raise AssertionError("Restoring accepted calibration must not rerun a model or job")

        monkeypatch.setattr(DemoWorkbenchAdapter, "compute", forbidden)
        monkeypatch.setattr(GenerationJobManager, "submit", forbidden)
        restored = create(True)
        assert restored.current_result is None
        hydrate_saved_views(restored, qtbot, "processing")
        panel = restored.calibration_tab
        assert restored.sessions.record["session_id"] == session_id
        assert panel.current_review == accepted
        assert panel._reviews.get(other_review.scope) == other_review
        assert panel.run_context()["window_s"] == pytest.approx([0.2695, 1.4295])
        assert panel.start_s.value() == 0.04 and panel.end_s.value() == 1.2
        assert table_values(panel) == expected_table
        assert result.run_id in panel.diagnostic_origin.text()
        assert accepted.acceptance.result_sha256 in panel.diagnostic_origin.text()
        assert "Residual RMS" in panel.diagnostic_origin.text()
        assert restored.sessions.workflow["steps"]["calibration"] == reviewed_workflow
        assert restored.sessions.facts(verify_files=True)["calibration"]["ready"]
        assert run_result_semantic_sha256(panel._evidence_results[result.run_id]) == (
            accepted.acceptance.result_sha256
        )
        assert panel._evidence_results[result.run_id].mode is retained_mode
        if retained_mode is RunMode.PREVIEW:
            assert result.run_id not in {item.run_id for item in restored.ledger.values()}
            assert restored.current_result.run_id == "unrelated-current-committed"
        assert not restored.jobs.is_busy and not restored._preview_timer.isActive()
    finally:
        for window in windows:
            window.sessions.can_close = lambda: True
            window.close()
