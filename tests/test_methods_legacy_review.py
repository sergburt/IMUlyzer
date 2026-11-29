"""Independent proof-bound Methods review migration; no Qt app or estimator."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_methods_redesign_critical_history import _repeated_results

from cervical_imu_lab.estimation.comparison_runner import AttemptOutput, comparison_result_identity_sha256
from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest
from cervical_imu_lab.persistence.comparison_bundle import export_comparison_bundle, load_comparison_bundle
from cervical_imu_lab.services.session_workflow import complete_step, create_workflow, refresh_workflow
from cervical_imu_lab.ui.legacy_review_migration import migrate_legacy_methods_review
from cervical_imu_lab.ui.session_facts import _comparison_fact


def _fixture(*, consolidated=True):
    result, _ = _repeated_results("cached")
    controls = {
        "scope_combo": "explicit_trials",
        "scope_detail_combo": ["trial-a"],
        "family_combo": "matched_orientation_estimators",
        "mode_combo": "scientific_comparable",
        "static_combo": "automatic_quiet_window",
        "axis_combo": "same_trial",
        "reconstruction_combo": "robust_spatial",
    }
    # Independent reproduction of the pre-redesign fingerprint payload. Do not
    # ask the migration code itself to construct its own positive proof.
    old_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "manifest": result.manifest.manifest_sha256,
                "controls": controls,
                "result": comparison_result_identity_sha256(result),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    workflow = create_workflow("custom", required=("imu_comparison", "stage_k"))
    workflow["steps"]["imu_comparison"].update(
        status="complete",
        completion_fingerprint=old_fingerprint,
        observed_fingerprint=old_fingerprint,
        completed_at="2026-09-11T12:00:00Z",
        reviewed_dependencies={"project": "p" * 64, "calibration": "c" * 64},
    )
    workflow["steps"]["stage_k"].update(
        status="complete",
        completion_fingerprint="k" * 64,
        reviewed_dependencies={"imu_comparison": old_fingerprint},
    )
    payload = {
        "domain": {"comparison_manifest": result.manifest.to_dict(), "consolidated_views": {}},
        "settings": {
            "imu_comparison": {key: {"kind": "combo", "data": data} for key, data in controls.items()}
        },
        "workflow": deepcopy(workflow),
    }
    if consolidated:
        payload["domain"]["consolidation_schema"] = 1
    # The active next-study draft deliberately differs and is unchecked. Only
    # saved controls plus the immutable result establish historical review.
    window = SimpleNamespace(
        imu_comparison_tab=SimpleNamespace(
            _result=result,
            _manifest=None,
            _thread=object(),
            family_combo=SimpleNamespace(currentData=lambda: "functional_axis_source"),
        )
    )
    return window, workflow, payload, old_fingerprint


@pytest.mark.parametrize("consolidated", [False, True])
def test_exact_completed_legacy_review_migrates_with_or_without_older_consolidation(consolidated):
    window, workflow, payload, old = _fixture(consolidated=consolidated)
    original_payload = deepcopy(payload)
    assert migrate_legacy_methods_review(window, workflow, payload) == []
    expected = _comparison_fact(window)["fingerprint"]
    assert expected != old
    state = workflow["steps"]["imu_comparison"]
    assert state["status"] == "complete"
    assert state["completion_fingerprint"] == expected
    assert state["completed_at"] == "2026-09-11T12:00:00Z"
    assert state["reviewed_dependencies"] == {"project": "p" * 64, "calibration": "c" * 64}
    assert workflow["identity_migrations"][0]["from_fingerprint"] == old
    assert payload == original_payload


@pytest.mark.parametrize(
    "case",
    [
        "modern_state",
        "no_saved_manifest",
        "no_old_completion",
        "old_not_complete",
        "current_not_complete",
        "different_current_completion",
        "missing_control",
        "wrong_control_kind",
        "control_without_data",
        "changed_saved_settings",
        "changed_manifest",
        "changed_scientific_output",
        "cancelled",
        "missing_result",
    ],
)
def test_incomplete_changed_or_modern_evidence_never_promotes(case):
    window, workflow, payload, _ = _fixture()
    if case == "modern_state":
        payload["domain"]["consolidated_views"]["methods_study"] = {}
    elif case == "no_saved_manifest":
        payload["domain"].pop("comparison_manifest")
    elif case == "no_old_completion":
        payload["workflow"]["steps"]["imu_comparison"]["completion_fingerprint"] = None
    elif case == "old_not_complete":
        payload["workflow"]["steps"]["imu_comparison"]["status"] = "needs_update"
    elif case == "current_not_complete":
        workflow["steps"]["imu_comparison"]["status"] = "needs_update"
    elif case == "different_current_completion":
        workflow["steps"]["imu_comparison"]["completion_fingerprint"] = "d" * 64
    elif case == "missing_control":
        payload["settings"]["imu_comparison"].pop("axis_combo")
    elif case == "wrong_control_kind":
        payload["settings"]["imu_comparison"]["axis_combo"]["kind"] = "text"
    elif case == "control_without_data":
        payload["settings"]["imu_comparison"]["axis_combo"].pop("data")
    elif case == "changed_saved_settings":
        payload["settings"]["imu_comparison"]["axis_combo"]["data"] = "declared_nominal"
    elif case == "changed_manifest":
        result = window.imu_comparison_tab._result
        payload["domain"]["comparison_manifest"] = replace(
            result.manifest, code_identity=EvidenceDigest("code", "e" * 64)
        ).to_dict()
    elif case == "changed_scientific_output":
        result = window.imu_comparison_tab._result
        record = replace(result.records[0], output=AttemptOutput({"synthetic": np.asarray([2.0])}))
        window.imu_comparison_tab._result = replace(result, records=(record, *result.records[1:]))
    elif case == "cancelled":
        _, window.imu_comparison_tab._result = _repeated_results("cancelled")
    else:
        window.imu_comparison_tab._result = None
    before = deepcopy(workflow)
    migrate_legacy_methods_review(window, workflow, payload)
    assert workflow == before


def test_only_exact_completed_downstream_dependencies_are_aliased():
    window, workflow, payload, old = _fixture()
    workflow["steps"]["stage14"].update(status="complete", reviewed_dependencies={"imu_comparison": "x" * 64})
    workflow["steps"]["analysis"].update(status="needs_update", reviewed_dependencies={"imu_comparison": old})
    migrate_legacy_methods_review(window, workflow, payload)
    expected = _comparison_fact(window)["fingerprint"]
    assert workflow["steps"]["stage_k"]["reviewed_dependencies"]["imu_comparison"] == expected
    assert workflow["steps"]["stage14"]["reviewed_dependencies"]["imu_comparison"] == "x" * 64
    assert workflow["steps"]["analysis"]["reviewed_dependencies"]["imu_comparison"] == old
    assert workflow["steps"]["stage_k"]["completion_fingerprint"] == "k" * 64
    assert workflow["identity_migrations"][0]["reviewed_dependency_aliases"] == ["stage_k"]


def test_repeated_legacy_migration_is_idempotent():
    window, workflow, payload, _ = _fixture()
    migrate_legacy_methods_review(window, workflow, payload)
    before = deepcopy(workflow)
    migrate_legacy_methods_review(window, workflow, payload)
    assert workflow == before


def test_timing_only_rerun_preserves_scientific_review_not_a_new_acceptance():
    window, workflow, payload, _ = _fixture()
    _, cached = _repeated_results("cached")
    window.imu_comparison_tab._result = cached
    assert migrate_legacy_methods_review(window, workflow, payload) == []
    assert (
        workflow["steps"]["imu_comparison"]["completion_fingerprint"]
        == _comparison_fact(window)["fingerprint"]
    )


def test_modern_review_survives_cold_bundle_and_workflow_roundtrip_with_unchecked_draft(tmp_path):
    window, _, _, _ = _fixture()
    workflow = create_workflow("custom", required=("imu_comparison",))
    complete_step(workflow, "imu_comparison", {"imu_comparison": _comparison_fact(window)})
    path = tmp_path / "synthetic.imucmp"
    export_comparison_bundle(window.imu_comparison_tab._result, path)
    reopened = SimpleNamespace(
        imu_comparison_tab=SimpleNamespace(_result=load_comparison_bundle(path), _manifest=None, _thread=None)
    )
    restored_workflow = json.loads(json.dumps(workflow))
    refresh_workflow(restored_workflow, {"imu_comparison": _comparison_fact(reopened)})
    assert restored_workflow["steps"]["imu_comparison"]["status"] == "complete"
    assert (
        restored_workflow["steps"]["imu_comparison"]["completion_fingerprint"]
        == workflow["steps"]["imu_comparison"]["completion_fingerprint"]
    )
