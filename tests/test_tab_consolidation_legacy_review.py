"""Cross-version review fixtures freeze the pre-consolidation fact contract."""

from dataclasses import replace
from hashlib import sha256
import shutil

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox
from test_stage14_publication import _demo_result
from session_hydration_helpers import hydrate_saved_views

from cervical_imu_lab.persistence.session_history import load_session_graph
from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.calibration_review import CalibrationReview, configuration_sha256
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.services.session_workflow import create_workflow, evaluate_workflow
from cervical_imu_lab.ui.session_bindings import capture_workspace
from cervical_imu_lab.ui.session_facts import _hash, _primary_inputs, _project_inputs
from cervical_imu_lab.ui.workbench import WorkbenchWindow






@pytest.mark.parametrize("case", [
    "unchanged", "changed_source", "missing_source", "changed_window", "changed_config",
    "ambiguous_trial", "not_reviewed",
])
def test_legacy_calibration_review_requires_exact_proof_and_persists(
    qtbot, tmp_path, monkeypatch, case,
):
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Discard)
    adapter = DemoWorkbenchAdapter()
    source = tmp_path / "exact-raw-source.csv"
    source.write_text("synthetic source identity only; raw arrays supplied by fixture", encoding="utf-8")
    digest = sha256(source.read_bytes()).hexdigest()
    trial = replace(adapter.trial_records()[0], source_path=source)
    adapter._trials = (trial,)
    adapter._entries = {trial.trial_id: {"source_csv": {"sha256": digest}}}

    def raw_input(trial_id):
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError("fixture source bytes changed")
        time = np.linspace(0.2295, 2.2295, 201)
        return {
            "trial_id": trial_id, "source_sha256": digest, "native_time_s": time,
            "sensor_ids": ("S1",), "acceleration_g": np.ones((len(time), 1, 3)),
            "angular_velocity_deg_s": np.zeros((len(time), 1, 3)),
            "valid_mask": np.ones((len(time), 1), dtype=bool), "diagnostics": {},
        }

    monkeypatch.setattr(adapter, "inspect_calibration_input", raw_input, raising=False)
    window = WorkbenchWindow(adapter, tmp_path, session_root=tmp_path / "library", restore_session=False)
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    try:
        assert window.sessions.new("Legacy calibration", "custom")
        window.sessions.timer.stop()
        window.sessions.recovery_timer.stop()
        window.algorithm_tab.auto_preview.setChecked(False)
        panel = window.calibration_tab
        native = [0.3295, 1.4295]
        parameters = window.algorithm_tab.parameter_values()
        review = CalibrationReview(
            panel.current_review.scope, tuple(native), "reviewed_window",
            "synchronized_native", configuration_sha256(parameters),
        )
        panel._reviews.set(review)
        panel._restore_current_controls()
        context = {"calibration": {"request": "reviewed_window", "window_s": native}}
        result = replace(
            _demo_result(), run_id="legacy-accepted-calibration", parameters=parameters,
            source_hashes={trial.trial_id: digest}, context=context,
            diagnostics={"active_trial": trial.trial_id,
                         "selected_trials": [trial.trial_id],
                         "calibration_status": "accepted_reviewed_explicit",
                         "calibration": {"corrected_gyro_rms_deg_s": [0.1]}},
        )
        window.current_result = result
        window.ledger.commit(result)
        original_sha = run_result_semantic_sha256(result)
        old_fingerprint = _hash({
            "request": context["calibration"], "source_scope": _project_inputs(window)["sources"],
            "status": result.diagnostics["calibration_status"],
            "diagnostics": result.diagnostics["calibration"],
        })
        workflow = create_workflow("custom", required=["calibration", "algorithm"])
        workflow["steps"].pop("analysis")
        workflow["steps"]["calibration"].update(
            status="complete" if case != "not_reviewed" else "not_started",
            completion_fingerprint=old_fingerprint if case != "not_reviewed" else None,
            observed_fingerprint=old_fingerprint, completed_at="2026-09-11T12:00:00+00:00",
        )
        algorithm_fingerprint = _hash({
            "inputs": _primary_inputs(window), "source_scope": _project_inputs(window)["sources"],
            "result": original_sha,
        })
        workflow["steps"]["algorithm"].update(
            status="complete", completion_fingerprint=algorithm_fingerprint,
            observed_fingerprint=algorithm_fingerprint, completed_at="2026-09-11T12:01:00+00:00",
            reviewed_dependencies={"calibration": old_fingerprint},
        )
        root = tmp_path / "legacy-snapshot"
        payload = capture_workspace(window, root)
        for key in ("consolidation_schema", "calibration_reviews", "consolidated_views"):
            payload["domain"].pop(key, None)
        payload["settings"].pop("_consolidated_controls", None)
        # Old controls stored native timestamps, not the new relative display.
        settings = payload["settings"]["calibration"]
        for key in settings:
            if key == "start_s":
                settings[key]["value"] = native[0] + (0.05 if case == "changed_window" else 0.0)
            elif key == "end_s":
                settings[key]["value"] = native[1]
        if case == "changed_config":
            config_controls = payload["settings"]["algorithm"]
            target = next(key for key in config_controls if "spatial_smoothness" in key
                          and config_controls[key].get("kind") == "value")
            config_controls[target]["value"] = 0.8
        if case == "ambiguous_trial":
            # Raw accessor cannot independently bind the selected trial identity.
            original_raw = raw_input
            monkeypatch.setattr(adapter, "inspect_calibration_input",
                                lambda value: {**original_raw(value), "trial_id": "another-trial"})
        payload.update(schema_version=1, workflow=workflow, exports=[], generation_counter=1)
        if case == "changed_source":
            source.write_text("changed raw source bytes", encoding="utf-8")
        if case == "missing_source":
            source.unlink()
        # A real legacy bundle exercises owned snapshot leases and migration,
        # instead of bypassing current store/manifest contracts with a mock.
        indexed = load_session_graph(root / payload["result_graph"])
        graph = {**indexed, "runs": {key: indexed["runs"].resolve(key) for key in indexed["runs"]}}
        graph.pop("_history_catalogue", None)
        payload["schema"] = "cervical_imu_lab.workspace_session.v1"
        payload["result_graph"] = "workspace/results.zip"
        save_tracking_bundle(graph, root / payload["result_graph"])
        record = window.sessions.record
        def write_snapshot(target):
            shutil.copytree(root, target, dirs_exist_ok=True)
        window.sessions.store.save_snapshot(
            record["session_id"], payload, write_snapshot, expected_revision=record["revision"])
        assert window.sessions.open(record["session_id"])
        state = window.sessions.workflow["steps"]["calibration"]
        if case != "unchanged":
            assert state["status"] != "complete"
            assert window.calibration_tab.current_review.acceptance is None
            return
        assert state["status"] == "complete", (
            state, window.sessions.warnings, window.calibration_tab.current_review,
            window.sessions.workflow.get("identity_migrations"),
        )
        acceptance = window.calibration_tab.current_review.acceptance
        assert acceptance.binding_origin == "legacy_exact_source_request_v1"
        assert acceptance.legacy_completion_fingerprint == old_fingerprint
        algorithm = window.sessions.workflow["steps"]["algorithm"]
        assert algorithm["status"] == "complete"
        assert algorithm["completion_fingerprint"] == algorithm_fingerprint
        assert algorithm["reviewed_dependencies"]["calibration"] == state["completion_fingerprint"]
        assert window.current_result.context["calibration"]["request"] == context["calibration"]["request"]
        assert list(window.current_result.context["calibration"]["window_s"]) == native
        assert run_result_semantic_sha256(window.current_result) == original_sha
        assert "Legacy core origin" in window.calibration_tab.diagnostic_origin.text()
        assert window.sessions.workflow["steps"]["analysis"]["completion_fingerprint"] is None
        assert window.sessions.save()
        assert window.sessions.open(record["session_id"])
        hydrate_saved_views(window, qtbot, "processing")
        assert window.sessions.workflow["steps"]["calibration"]["status"] == "complete"
        assert window.sessions.workflow["steps"]["algorithm"]["status"] == "complete"
        assert window.calibration_tab.current_review.acceptance == acceptance
        assert run_result_semantic_sha256(window.current_result) == original_sha
        assert "Legacy core origin" in window.calibration_tab.diagnostic_origin.text()
        window.calibration_tab.start_s.setValue(0.2)
        assert window.calibration_tab.current_review.acceptance is None
        evaluate_workflow(window.sessions.workflow, window.sessions.facts())
        assert window.sessions.workflow["steps"]["calibration"]["status"] == "needs_update"
        assert not window.jobs.is_busy
    finally:
        window.sessions.can_close = lambda: True
        window.close()
