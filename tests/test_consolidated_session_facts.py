"""Exact-source workflow facts, isolated from Processing and external jobs."""

import hashlib
from dataclasses import asdict, replace
from threading import Event
from types import SimpleNamespace

import pytest

from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode, RunRequest
from cervical_imu_lab.services.calibration_review import (
    CalibrationReview,
    CalibrationScope,
    bind_core_acceptance,
    configuration_sha256,
    core_context,
    edit_review,
)
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.ui.session_facts import _analysis_fact, _scoped_calibration_fact


def test_analysis_fingerprint_uses_only_exact_selected_numerical_state():
    numerical = {"source": "frozen-a", "cohort": ["A", "B"], "metric": "LOO"}
    tab = SimpleNamespace(
        numerical_review_state=lambda: numerical,
        review_state=lambda: pytest.fail("Display-only state must not change analysis review"),
        ready_for_review=lambda: (True, "Exact selected evidence reviewed"),
    )
    window = SimpleNamespace(analysis_tab=tab, current_result="unrelated-processing-draft")
    first = _analysis_fact(window)
    assert first["ready"]
    window.current_result = "another-current-result"
    tab.visible_traces = ["A"]
    assert _analysis_fact(window)["fingerprint"] == first["fingerprint"]
    numerical["cohort"] = ["A"]
    assert _analysis_fact(window)["fingerprint"] != first["fingerprint"]
    tab.ready_for_review = lambda: (False, "No eligible peer")
    assert not _analysis_fact(window)["ready"]


@pytest.fixture
def calibration_window(tmp_path):
    source = tmp_path / "trial.csv"
    source.write_bytes(b"synthetic source, not a real recording")
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    adapter = DemoWorkbenchAdapter()
    trials = tuple(row.trial_id for row in adapter.trial_records())
    parameters = {p.key: p.default for p in adapter.parameter_specs()}
    scope = CalibrationScope("session-a", trials[0], source_hash)
    review = CalibrationReview(scope, window_s=(0.040, 1.200), request="reviewed_window",
                               config_sha256=configuration_sha256(parameters), native_time_origin_s=0.2295)
    context = core_context(review, active_scope=scope, native_bounds_s=(0.2295, 7.6745))
    generated = adapter.compute(RunRequest(1, RunMode.COMMITTED, parameters, trials, trials[0]),
                                Event(), lambda *_: None)
    result = replace(generated, context={"calibration": context},
                     source_hashes={scope.trial_id: source_hash},
                     diagnostics={**generated.diagnostics, "active_trial": scope.trial_id,
                                  "calibration_status": "accepted_reviewed_explicit"})
    review = bind_core_acceptance(review, result_scope=scope, result_id=result.run_id,
                                  result_sha256=run_result_semantic_sha256(result),
                                  config_sha256=review.config_sha256,
                                  request_sha256=review.request_sha256(),
                                  core_status="accepted_reviewed_explicit")
    window = SimpleNamespace(
        calibration_tab=SimpleNamespace(current_review=review, _scope=scope),
        algorithm_tab=SimpleNamespace(parameter_values=lambda: parameters,
                                      active_trial_id=lambda: scope.trial_id),
        sessions=SimpleNamespace(record={"session_id": scope.session_id}),
        project_tab=SimpleNamespace(trial_model=SimpleNamespace(_trials=[
            SimpleNamespace(trial_id=scope.trial_id, source_path=source)])),
        _session_all_runs={result.run_id: result}, current_result=None,
    )
    return window, parameters, source, result


def test_scoped_calibration_acceptance_matches_native_request_not_relative_display(calibration_window):
    window, _, _, result = calibration_window
    assert result.context["calibration"]["window_s"] != list(window.calibration_tab.current_review.window_s)
    fact = _scoped_calibration_fact(window)
    assert fact["ready"]
    assert _scoped_calibration_fact(window, verify_files=True)["fingerprint"] == fact["fingerprint"]
    # A different displayed result does not replace this exact retained acceptance.
    window.current_result = replace(result, run_id="unrelated-current")
    assert _scoped_calibration_fact(window)["ready"]


@pytest.mark.parametrize("change", ["config", "window", "trial", "session", "result", "source", "scope"])
def test_scoped_calibration_rejects_mismatched_evidence(calibration_window, change):
    window, parameters, source, result = calibration_window
    if change == "config":
        parameters["changed_configuration"] = True
    elif change == "window":
        window.calibration_tab.current_review = edit_review(window.calibration_tab.current_review,
                                                            window_s=(0.1, 1.1))
    elif change == "trial":
        window.algorithm_tab.active_trial_id = lambda: "other-trial"
    elif change == "session":
        window.sessions.record["session_id"] = "another-session"
    elif change == "result":
        window._session_all_runs[result.run_id] = replace(result, positions=result.positions + 1)
    elif change == "source":
        source.write_bytes(b"changed source")
    else:
        values = asdict(window.calibration_tab._scope)
        values["source_sha256"] = "b" * 64
        window.calibration_tab._scope = CalibrationScope(**values)
    assert not _scoped_calibration_fact(window, verify_files=True)["ready"]


def test_acceptance_reference_without_retained_result_is_not_ready(calibration_window):
    window, _, _, _ = calibration_window
    window._session_all_runs.clear()
    assert not _scoped_calibration_fact(window)["ready"]
