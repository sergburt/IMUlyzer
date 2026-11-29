"""Different execution receipts must survive identical study manifests."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    AttemptRecord,
    AttemptStatus,
    ComparisonRunResult,
    RunState,
    build_attempts,
    comparison_result_identity_sha256,
)
from cervical_imu_lab.estimation.comparison_specs import (
    AnalysisScope,
    ComparisonFamily,
    EvidenceDigest,
    ScopeKind,
)
from cervical_imu_lab.services.methods_study import StudyDraft, build_effective_study
from cervical_imu_lab.services.session_workflow import complete_step, create_workflow, refresh_workflow
from cervical_imu_lab.ui.session_controller import SessionController
from cervical_imu_lab.ui.session_facts import _comparison_fact


def _repeated_results(change):
    study = build_effective_study(StudyDraft(ComparisonFamily.MATCHED_ORIENTATION))
    manifest = study.build_manifest(
        AnalysisScope(ScopeKind.EXPLICIT_TRIALS, ("trial-a",)),
        (EvidenceDigest("trial:trial-a", "a" * 64),),
        EvidenceDigest("code", "c" * 64),
    )
    records = tuple(
        AttemptRecord(attempt, AttemptStatus.COMPLETED, 1.0, AttemptOutput({"synthetic": np.asarray([1.0])}))
        for attempt in build_attempts(manifest)
    )
    first = ComparisonRunResult(manifest, RunState.COMPLETE, records, 4.0)
    if change == "cancelled":
        changed = tuple(
            replace(
                record,
                status=AttemptStatus.NOT_ATTEMPTED_CANCELLED,
                output=None,
                runtime_seconds=0.0,
                message="cancelled",
            )
            for record in records
        )
        second = ComparisonRunResult(manifest, RunState.CANCELLED, changed, 0.2)
    else:
        changed = tuple(
            replace(record, status=AttemptStatus.CACHED, runtime_seconds=0.01) for record in records
        )
        second = ComparisonRunResult(manifest, RunState.COMPLETE, changed, 0.05)
    return first, second


@pytest.mark.parametrize("change", ["cancelled", "cached"])
def test_session_retains_every_distinct_execution_receipt(change, monkeypatch):
    from cervical_imu_lab.ui import methods_session

    catalog_counts = []
    monkeypatch.setattr(
        methods_session,
        "refresh_methods_catalogue",
        lambda window: catalog_counts.append(len(window._session_comparison_results)),
    )
    first, second = _repeated_results(change)
    assert first.manifest.run_id == second.manifest.run_id
    if change == "cached":
        assert comparison_result_identity_sha256(first) == comparison_result_identity_sha256(second)
    received = []
    controller = SimpleNamespace(
        window=SimpleNamespace(
            _session_restoring=False,
            _session_comparison_results={},
        ),
        result_available=received.append,
    )
    SessionController.comparison_available(controller, first)
    SessionController.comparison_available(controller, second)
    values = tuple(controller.window._session_comparison_results.values())
    assert len(values) == 2
    assert first in values and second in values
    assert received == [first, second]
    assert catalog_counts == [1, 2]




def test_review_fact_is_selected_executed_result_not_draft_or_unrelated_new_worker():
    result, _ = _repeated_results("cached")
    tab = SimpleNamespace(_manifest=result.manifest, _result=result, _thread=None,
                          result_matches_parent=lambda _result: True, current_parent_run=lambda: None)
    window = SimpleNamespace(imu_comparison_tab=tab)
    before = _comparison_fact(window)
    assert before["ready"]
    tab._manifest = None
    tab.family_combo = SimpleNamespace(currentData=lambda: ComparisonFamily.FUNCTIONAL_AXIS)
    tab._thread = object()  # A new study executes; the old complete result remains explicitly displayed.
    after = _comparison_fact(window)
    assert after["ready"]
    assert after["fingerprint"] == before["fingerprint"]


def test_cancelled_displayed_outcome_invalidates_old_review_even_under_same_manifest():
    first, second = _repeated_results("cancelled")
    window = SimpleNamespace(
        imu_comparison_tab=SimpleNamespace(_manifest=first.manifest, _result=first, _thread=None,
            result_matches_parent=lambda _result: True, current_parent_run=lambda: None)
    )
    before = _comparison_fact(window)
    window.imu_comparison_tab._result = second
    after = _comparison_fact(window)
    assert not after["ready"]
    assert after["fingerprint"] != before["fingerprint"]


def test_live_qc_edits_do_not_revoke_frozen_methods_review_but_new_methods_source_does():
    first, cancelled = _repeated_results("cancelled")
    window = SimpleNamespace(
        imu_comparison_tab=SimpleNamespace(_manifest=first.manifest, _result=first, _thread=None,
            result_matches_parent=lambda _result: True, current_parent_run=lambda: None)
    )
    workflow = create_workflow("custom", required=("project", "calibration", "imu_comparison"))
    facts = {
        key: {"ready": True, "fingerprint": key + "-reviewed"}
        for key in ("project", "calibration")
    }
    facts["imu_comparison"] = _comparison_fact(window)
    for key in ("project", "calibration", "imu_comparison"):
        complete_step(workflow, key, facts)
    facts["project"] = {"ready": False, "fingerprint": "other-cohort"}
    facts["calibration"] = {"ready": False, "fingerprint": "other-current-trial-request"}
    refresh_workflow(workflow, facts)
    assert workflow["steps"]["imu_comparison"]["status"] == "complete"
    window.imu_comparison_tab._result = cancelled
    facts["imu_comparison"] = _comparison_fact(window)
    refresh_workflow(workflow, facts)
    assert workflow["steps"]["imu_comparison"]["status"] == "needs_update"
