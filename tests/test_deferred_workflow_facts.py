"""Metadata-only owners retain history without receiving a fresh approval."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from cervical_imu_lab.services.session_workflow import (
    WORKFLOW_STEPS,
    complete_step,
    create_workflow,
    evaluate_workflow,
)
from cervical_imu_lab.ui import session_facts
from cervical_imu_lab.ui.workflow_groups import grouped_steps


def _pending_window(ready=()):
    deferred = SimpleNamespace(ready=lambda group: group in ready, errors={})
    return SimpleNamespace(_deferred_workspace=deferred,
                           sessions=SimpleNamespace(workflow=create_workflow("full")))


def test_metadata_facts_do_not_inspect_default_owners_or_recording_files(monkeypatch):
    window = _pending_window()
    monkeypatch.setattr(session_facts, "_project_inputs", lambda *_: pytest.fail("unopened input inspection"))
    monkeypatch.setattr(session_facts, "_review_result", lambda *_: pytest.fail("unopened result inspection"))
    facts = session_facts.collect_facts(window, verify_files=True)
    assert set(facts) == set(WORKFLOW_STEPS)
    assert all(row["deferred"] for row in facts.values())
    assert all("ready" not in row and "fingerprint" not in row for row in facts.values())


def test_loaded_analysis_is_independent_of_unopened_processing(monkeypatch):
    window = _pending_window({"analysis"})
    monkeypatch.setattr(session_facts, "_project_inputs",
                        lambda *_: pytest.fail("irrelevant input inspection"))
    monkeypatch.setattr(session_facts, "_analysis_fact", lambda *_: {
        "fingerprint": "exact-analysis-source", "ready": True, "detail": "Verified Analysis inputs."})
    facts = session_facts.collect_facts(window)
    assert facts["analysis"]["ready"] and facts["algorithm"]["deferred"]
    assert "stage14" not in facts
    complete_step(window.sessions.workflow, "analysis", facts)
    assert window.sessions.workflow["steps"]["analysis"]["status"] == "complete"
    with pytest.raises(ValueError, match="not loaded"):
        complete_step(window.sessions.workflow, "algorithm", facts)


def test_polling_deferred_views_preserves_historical_workflow_records(monkeypatch):
    window = _pending_window()
    workflow = window.sessions.workflow
    # Save a fully reviewed history. A later metadata-only open cannot qualify
    # or invalidate it merely by inspecting the empty widgets.
    for key, state in workflow["steps"].items():
        state.update(status="complete", completion_fingerprint=f"saved-{key}",
                     observed_fingerprint=f"saved-{key}", completed_at="2026-09-23T00:00:00Z")
    before = deepcopy(workflow)
    facts = session_facts.collect_facts(window)
    rows = evaluate_workflow(workflow, facts)
    assert workflow == before
    assert all(row["status"] == "deferred" for row in rows if row["required"])
    assert all(row["status"] == "deferred" for row in grouped_steps(rows) if row["required"])
    with pytest.raises(ValueError, match="not loaded"):
        complete_step(workflow, "analysis", facts)
    assert workflow == before


def test_saved_prerequisite_badge_is_not_a_current_verification():
    workflow = create_workflow("combined")
    for key in ("project", "calibration"):
        workflow["steps"][key].update(status="complete", completion_fingerprint=key)
    facts = {
        "project": {"deferred": True, "detail": "Data not loaded"},
        "calibration": {"deferred": True, "detail": "Calibration not loaded"},
        "algorithm": {"ready": True, "fingerprint": "exact-result"},
    }
    with pytest.raises(ValueError, match="Load and verify required prerequisites"):
        complete_step(workflow, "algorithm", facts)


def test_sealed_saved_calibration_and_estimator_lists_match_live_controls():
    from dataclasses import replace

    from test_session_facts import _demo_result

    from cervical_imu_lab.services.immutable_result import seal_result

    calibration = {"request": "reviewed_window", "window_s": [94.0, 95.0]}
    estimators = {"selected": ["causal_vqf"], "primary": "causal_vqf"}
    original = _demo_result()
    result = seal_result(replace(original, context={**original.context,
        "calibration": calibration, "processing_estimators": estimators}))
    inputs = {"parameters": dict(result.parameters), "calibration": calibration,
              "processing_estimators": estimators, "selected_trials": list(result.trial_series),
              "active_trial": result.diagnostics["active_trial"], "geometry": {}}
    assert session_facts._primary_matches(result, inputs)[0]
