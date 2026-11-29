"""Independent integration boundary regressions; disposable libraries only."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode
from cervical_imu_lab.ui.session_bindings import capture_workspace, preflight_workspace
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture
def workbench(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Discard)
    def unexpected_warning(*args, **kwargs):
        pytest.fail(f"Unexpected dialog: {args[1:]}")
    monkeypatch.setattr(QMessageBox, "warning", unexpected_warning)
    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.algorithm_tab.auto_preview.setChecked(False)
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    window.sessions.can_close = lambda: True
    yield window
    window.close()


def test_no_trial_run_routes_to_live_shared_data_qc_manifest(workbench):
    workbench.navigate_view("algorithm")
    workbench._selected_trials = ()
    assert workbench.start_run(RunMode.PREVIEW) is None
    assert workbench.tabs.currentWidget() is workbench.data_qc_workspace
    assert workbench.data_qc_workspace.views.currentIndex() == 0
    assert not workbench.jobs.is_busy


@pytest.mark.parametrize(
    "corruption",
    [
        "calibration_schema",
        "analysis_schema",
        "analysis_figure",
        "analysis_view",
        "analysis_mode",
        "analysis_cohort",
    ],
)
def test_preflight_checks_new_typed_state_before_replacing_live_workspace(workbench, tmp_path, corruption):
    root = tmp_path / "snapshot"
    payload = capture_workspace(workbench, root)
    broken = deepcopy(payload)
    domain = broken["domain"]
    if corruption == "calibration_schema":
        domain["calibration_reviews"]["schema_version"] = 999
    else:
        analysis = domain["consolidated_views"]["analysis"]
        if corruption == "analysis_schema":
            analysis["schema"] = 999
        elif corruption == "analysis_figure":
            analysis["figure_choices"]["explore"] = "future-unknown-figure"
        elif corruption == "analysis_view":
            analysis["view"] = "future-unknown-view"
        elif corruption == "analysis_mode":
            analysis["mode"] = "future-unknown-mode"
        else:
            analysis["cohort_trial_ids"] = 42
    old = workbench.algorithm_tab
    with pytest.raises(ValueError):
        preflight_workspace(broken, root)
    assert workbench.algorithm_tab is old


def test_inspecting_excluded_trial_does_not_silently_add_it_to_processing_run(workbench, monkeypatch):
    first, second = tuple(row.trial_id for row in workbench.adapter.trial_records())[:2]
    workbench._selected_trials = (first,)
    workbench.project_tab.trial_model._included = {first}
    workbench.algorithm_tab.set_active_trial(second)
    dispatched = []
    monkeypatch.setattr(workbench.jobs, "submit", lambda factory: dispatched.append(factory(123)))
    assert workbench.start_run(RunMode.COMMITTED) is None
    assert not dispatched
    assert workbench._selected_trials == (first,)
    assert workbench.tabs.currentWidget() is workbench.data_qc_workspace


def test_processing_dispatch_uses_only_active_trials_scoped_native_request(workbench, monkeypatch):
    trials = tuple(item.trial_id for item in workbench.adapter.trial_records())
    first, second = trials[:2]

    def raw_input(trial):
        time = np.linspace(0.2295, 2.2295, 201)
        return {
            "trial_id": trial,
            "source_sha256": sha256(f"adapter:{workbench.adapter.name}:trial:{trial}".encode()).hexdigest(),
            "native_time_s": time,
            "sensor_ids": ("S1",),
            "acceleration_g": np.ones((len(time), 1, 3)),
            "angular_velocity_deg_s": np.zeros((len(time), 1, 3)),
            "valid_mask": np.ones((len(time), 1), dtype=bool),
            "diagnostics": {},
        }

    monkeypatch.setattr(workbench.adapter, "inspect_calibration_input", raw_input, raising=False)
    dispatched = []

    def submit(factory):
        dispatched.append(factory(123))
        return 123

    monkeypatch.setattr(workbench.jobs, "submit", submit)
    workbench.algorithm_tab.set_active_trial(second)
    assert not dispatched and not workbench._preview_timer.isActive()
    workbench.calibration_tab._reject_window()
    workbench.algorithm_tab.set_active_trial(first)
    assert workbench.calibration_tab.current_review.request == "not_requested"
    panel = workbench.calibration_tab
    panel.start_s.setValue(0.04)
    panel.end_s.setValue(1.2)
    panel._emit_window("reviewed_window")
    assert not dispatched
    assert workbench.start_run(RunMode.PREVIEW) == 123
    assert dispatched[-1].active_trial == first
    first_context = dispatched[-1].context["calibration"]
    assert first_context["request"] == "reviewed_window"
    assert first_context["scope"]["trial_id"] == first
    assert first_context["window_s"] == pytest.approx([0.2695, 1.4295])
    workbench.algorithm_tab.set_active_trial(second)
    assert len(dispatched) == 1
    # Rejected calibration is not silently submitted as a valid request.
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    assert workbench.start_run(RunMode.PREVIEW) is None
    assert len(dispatched) == 1
    assert any(second in message and "rejected" in message for message in warnings)
    workbench.algorithm_tab.set_active_trial(first)
    assert panel.current_review.request == "reviewed_window"
    assert panel.start_s.value() == pytest.approx(0.04)
    assert panel.end_s.value() == pytest.approx(1.2)


def test_accepted_calibration_preview_remains_reviewable_after_another_trial_preview(workbench, monkeypatch):
    from test_stage14_publication import _demo_result

    from cervical_imu_lab.ui.session_facts import _scoped_calibration_fact

    base = _demo_result()
    first, second = tuple(row.trial_id for row in workbench.adapter.trial_records())[:2]

    def raw_input(trial):
        time = np.linspace(0.2295, 2.2295, 201)
        return {
            "trial_id": trial,
            "source_sha256": sha256(f"adapter:{workbench.adapter.name}:trial:{trial}".encode()).hexdigest(),
            "native_time_s": time,
            "sensor_ids": ("S1",),
            "acceleration_g": np.ones((len(time), 1, 3)),
            "angular_velocity_deg_s": np.zeros((len(time), 1, 3)),
            "valid_mask": np.ones((len(time), 1), dtype=bool),
            "diagnostics": {},
        }

    monkeypatch.setattr(workbench.adapter, "inspect_calibration_input", raw_input, raising=False)
    workbench.algorithm_tab.set_active_trial(second)
    workbench.algorithm_tab.set_active_trial(first)
    panel = workbench.calibration_tab
    panel._emit_window("reviewed_window")
    review = panel.current_review
    preview = replace(
        base,
        run_id="calibration-preview-A",
        mode=RunMode.PREVIEW,
        parameters=workbench.algorithm_tab.parameter_values(),
        source_hashes={first: review.scope.source_sha256},
        context={"calibration": panel.context_for_run(first, workbench.algorithm_tab.parameter_values())},
        diagnostics={
            **base.diagnostics,
            "active_trial": first,
            "calibration_status": "accepted_reviewed_explicit",
        },
    )
    workbench._job_result(1, preview)
    assert panel.current_review.acceptance is not None
    assert _scoped_calibration_fact(workbench)["ready"]
    workbench.algorithm_tab.set_active_trial(second)
    other = replace(base, run_id="different-preview-B", mode=RunMode.PREVIEW, generation_id=2)
    workbench._job_result(2, other)
    workbench.algorithm_tab.set_active_trial(first)
    assert panel.current_review.acceptance.result_id == preview.run_id
    assert _scoped_calibration_fact(workbench)["ready"]
