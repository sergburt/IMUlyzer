"""Independent deliverables and conservative migration, without Qt or models."""

from copy import deepcopy

import pytest

from cervical_imu_lab.services.session_workflow import (
    WORKFLOW_STEPS,
    WORKFLOW_TEMPLATES,
    complete_step,
    create_workflow,
    refresh_workflow,
    upgrade_workflow,
    workflow_progress,
)


def ready_facts():
    return {key: {"ready": True, "fingerprint": f"exact-source-spec:{key}"} for key in WORKFLOW_STEPS}


@pytest.mark.parametrize("template", ["imu", "combined", "full"])
def test_new_templates_use_independent_analysis_not_legacy_reviews(template):
    workflow = create_workflow(template)
    assert workflow["steps"]["analysis"]["required"]
    assert not workflow["steps"]["overlay"]["required"]
    assert not workflow["steps"]["differences"]["required"]
    assert set(WORKFLOW_TEMPLATES["full"]) == set(WORKFLOW_STEPS) - {"overlay", "differences"}


@pytest.mark.parametrize("legacy_required", [(), ("overlay",), ("differences",), ("overlay", "differences")])
def test_legacy_upgrade_retains_every_existing_state_but_cannot_inherit_analysis_completion(legacy_required):
    legacy = create_workflow("custom", required=legacy_required)
    legacy["steps"].pop("analysis")
    for key in legacy_required:
        legacy["steps"][key].update(
            status="complete", completion_fingerprint=f"legacy-{key}",
            completed_at="2026-09-11T10:00:00Z",
            completion_history=[{"completion_fingerprint": "previous", "invalidation": {"reason": "edit"}}],
            reviewed_dependencies={"algorithm": "legacy-run"},
        )
    before = deepcopy(legacy)
    upgraded = upgrade_workflow(legacy)
    assert legacy == before
    for key, state in before["steps"].items():
        assert upgraded["steps"][key] == state
    analysis = upgraded["steps"]["analysis"]
    assert analysis["required"] is bool(legacy_required)
    assert analysis["status"] == "not_started"
    assert analysis["completion_fingerprint"] is None
    assert analysis["completed_at"] is None and analysis["completion_history"] == []
    assert workflow_progress(upgraded) == (len(legacy_required), len(legacy_required) + bool(legacy_required))
    assert upgrade_workflow(upgraded) == upgraded
    upgraded["steps"]["overlay"]["completion_history"].append({"new": True})
    assert legacy == before  # Deep copy includes nested evidence/history.


def test_upgrade_respects_explicit_new_analysis_scope_and_review():
    workflow = create_workflow("custom", required=["overlay", "analysis"])
    complete_step(workflow, "analysis", ready_facts())
    workflow["steps"]["analysis"]["required"] = False
    assert upgrade_workflow(workflow) == workflow


def test_analysis_can_complete_without_processing_publication_or_formal_qualification():
    workflow = create_workflow("full")
    facts = ready_facts()
    facts["stage_k"] = {"ready": False, "blocked": True, "detail": "K8 unmet"}
    complete_step(workflow, "analysis", facts)
    assert workflow["steps"]["analysis"]["status"] == "complete"
    assert workflow["steps"]["analysis"]["reviewed_dependencies"] == {}
    assert workflow["steps"]["algorithm"]["status"] != "complete"
    assert not {"stage_k", "stage14"} & workflow["steps"].keys()


def test_unrelated_current_inputs_do_not_invalidate_frozen_analysis():
    workflow = create_workflow("full")
    facts = ready_facts()
    complete_step(workflow, "analysis", facts)
    reviewed = {"analysis": deepcopy(workflow["steps"]["analysis"])}
    refresh_workflow(workflow, facts, dirty_steps={"project", "calibration", "algorithm", "video_tracking"})
    for key, state in reviewed.items():
        assert workflow["steps"][key] == state
    facts["analysis"]["fingerprint"] = "revised-cohort-spec"
    refresh_workflow(workflow, facts)
    assert workflow["steps"]["analysis"]["status"] == "needs_update"


def test_unrelated_manifest_inclusion_does_not_invalidate_exact_calibration():
    workflow = create_workflow("imu")
    facts = ready_facts()
    complete_step(workflow, "calibration", facts)
    reviewed = deepcopy(workflow["steps"]["calibration"])
    refresh_workflow(workflow, facts, dirty_steps={"project"})
    assert workflow["steps"]["calibration"] == reviewed
    facts["calibration"]["fingerprint"] = "different-own-source-or-config"
    refresh_workflow(workflow, facts)
    assert workflow["steps"]["calibration"]["status"] == "needs_update"


@pytest.mark.parametrize("bad", [{}, {"steps": []}, {"steps": {"unknown": {}}}, {"steps": {"project": None}}])
def test_malformed_upgrade_fails_closed_without_mutation(bad):
    before = deepcopy(bad)
    with pytest.raises(ValueError):
        upgrade_workflow(bad)
    assert bad == before
