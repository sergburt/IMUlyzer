"""Workflow progress is explicit reviewed evidence, never inferred scientific validity."""

from copy import deepcopy

import pytest

from cervical_imu_lab.services.session_workflow import (
    WORKFLOW_STEPS,
    complete_step,
    create_workflow,
    evaluate_workflow,
    refresh_workflow,
    set_required,
    workflow_progress,
)


def _facts(**overrides):
    facts = {key: {"fingerprint": f"{key}-v1", "ready": True} for key in WORKFLOW_STEPS}
    facts.update(overrides)
    return facts


def test_new_workflow_does_not_inherit_completion_and_optional_steps_not_counted():
    workflow = create_workflow("video")
    assert workflow_progress(workflow) == (0, 4)
    rows = evaluate_workflow(workflow, _facts())
    assert next(row for row in rows if row["key"] == "calibration")["status"] == "not_required"
    assert workflow_progress(workflow) == (0, 4)
    complete_step(workflow, "project", _facts())
    complete_step(workflow, "video_tracking", _facts())
    complete_step(workflow, "runs", _facts())  # Optional algorithm prerequisite does not block video export.
    complete_step(workflow, "model3d", _facts())
    assert workflow_progress(workflow) == (4, 4)


@pytest.mark.parametrize(
    "fact,match",
    [
        ({"ready": False, "fingerprint": "a", "detail": "No result"}, "No result"),
        ({"ready": True, "fingerprint": "a", "blocked": True}, "unavailable"),
        ({"ready": True}, "fingerprint"),
        ({"ready": True, "fingerprint": ""}, "fingerprint"),
    ],
)
def test_completion_rejects_missing_evidence(fact, match):
    workflow = create_workflow("video")
    with pytest.raises(ValueError, match=match):
        complete_step(workflow, "project", {"project": fact})
    assert workflow_progress(workflow) == (0, 4)


def test_completion_rejects_unreviewed_required_prerequisites():
    workflow = create_workflow("combined")
    with pytest.raises(ValueError, match="project"):
        complete_step(workflow, "video_tracking", _facts())
    assert workflow["steps"]["video_tracking"]["status"] == "awaiting_review"
    complete_step(workflow, "project", _facts())
    complete_step(workflow, "video_tracking", _facts())
    assert workflow["steps"]["video_tracking"]["status"] == "complete"


def test_fingerprint_change_invalidates_only_downstream_and_retains_evidence():
    workflow = create_workflow("full")
    facts = _facts()
    for key in WORKFLOW_STEPS:
        if workflow["steps"][key]["required"]:
            complete_step(workflow, key, facts)
    original = deepcopy(workflow)
    facts["video_tracking"]["fingerprint"] = "video-v2"
    refresh_workflow(workflow, facts)
    changed = {key for key, state in workflow["steps"].items() if state["status"] == "needs_update"}
    # Frozen Analysis and 3D reviews do not depend on every live video edit.
    assert changed == {"video_tracking"}
    assert workflow["steps"]["video_tracking"]["completion_fingerprint"] == "video_tracking-v1"
    assert workflow["steps"]["algorithm"] == original["steps"]["algorithm"]
    assert workflow_progress(workflow) == (7, 8)
    facts["video_tracking"]["fingerprint"] = "video_tracking-v1"
    refresh_workflow(workflow, facts)
    assert workflow["steps"]["video_tracking"]["status"] == "needs_update"
    complete_step(workflow, "video_tracking", facts)
    assert workflow["steps"]["video_tracking"]["status"] == "complete"
    assert len(workflow["steps"]["video_tracking"]["completion_history"]) == 1
    assert workflow["steps"]["model3d"]["status"] == "complete"


def test_dirty_source_invalidates_transitively_without_recomputation():
    workflow = create_workflow("full")
    facts = _facts()
    for key in WORKFLOW_STEPS:
        if workflow["steps"][key]["required"]:
            complete_step(workflow, key, facts)
    rows = evaluate_workflow(workflow, facts, dirty_steps={"calibration"})
    statuses = {row["key"]: row["status"] for row in rows}
    assert statuses["project"] == statuses["video_tracking"] == "complete"
    assert statuses["calibration"] == statuses["algorithm"] == "needs_update"
    # Frozen selected Analysis sources change only through their own facts.
    assert statuses["analysis"] == "complete"


def test_optional_scope_retains_stale_review_without_counting_it():
    workflow = create_workflow("custom", required=["project"])
    facts = _facts()
    complete_step(workflow, "project", facts)
    set_required(workflow, [])
    assert workflow_progress(workflow) == (0, 0)
    facts["project"]["fingerprint"] = "new"
    assert evaluate_workflow(workflow, facts)[0]["status"] == "not_required"
    set_required(workflow, ["project"])
    assert evaluate_workflow(workflow, facts)[0]["status"] == "needs_update"
    assert workflow_progress(workflow) == (0, 1)


def test_blocked_missing_artifact_invalidates_completion_and_does_not_auto_restore():
    workflow = create_workflow("video")
    facts = _facts()
    complete_step(workflow, "project", facts)
    complete_step(workflow, "video_tracking", facts)
    facts["video_tracking"].update(blocked=True, detail="Result artifact missing")
    rows = evaluate_workflow(workflow, facts)
    video = next(row for row in rows if row["key"] == "video_tracking")
    assert video["status"] == "needs_update"
    assert "missing" in video["detail"]
    with pytest.raises(ValueError, match="missing"):
        complete_step(workflow, "video_tracking", facts)
    facts["video_tracking"]["blocked"] = False
    evaluate_workflow(workflow, facts)
    assert workflow["steps"]["video_tracking"]["status"] == "needs_update"


def test_retired_steps_cannot_be_required_or_completed():
    for key in ("stage_k", "stage14"):
        with pytest.raises(ValueError, match="Unknown"):
            create_workflow("custom", required=[key])


def test_invalid_ids_and_optional_completion_are_rejected_without_scope_mutation():
    workflow = create_workflow("video")
    original = deepcopy(workflow)
    with pytest.raises(ValueError, match="Unknown"):
        set_required(workflow, ["no_such_step"])
    assert workflow == original
    with pytest.raises(ValueError, match="not required"):
        complete_step(workflow, "calibration", _facts())
    with pytest.raises(ValueError, match="Unknown"):
        create_workflow("unknown")


def test_lost_readiness_invalidates_old_completion_even_without_new_fingerprint():
    workflow = create_workflow("custom", required=["project"])
    facts = _facts()
    complete_step(workflow, "project", facts)
    facts["project"]["ready"] = False
    refresh_workflow(workflow, facts)
    assert workflow["steps"]["project"]["status"] == "needs_update"


def test_unrelated_optional_settings_do_not_invalidate_video_only_run_review():
    workflow = create_workflow("video")
    facts = _facts()
    for key in ("project", "video_tracking", "runs"):
        complete_step(workflow, key, facts)
    facts["algorithm"]["fingerprint"] = "unrelated-change"
    refresh_workflow(workflow, facts)
    assert workflow_progress(workflow) == (3, 4)


def test_adding_unreviewed_required_prerequisite_invalidates_affected_completion():
    workflow = create_workflow("video")
    facts = _facts()
    for key in ("project", "video_tracking", "runs"):
        complete_step(workflow, key, facts)
    set_required(workflow, ["project", "video_tracking", "runs", "algorithm"])
    refresh_workflow(workflow, facts)
    assert workflow["steps"]["runs"]["status"] == "needs_update"


def test_zero_progress_counts_do_not_falsely_start_untouched_steps():
    workflow = create_workflow("full")
    facts = {
        "video_tracking": {"ready": False, "progress": {"frames": 0}},
        "imu_comparison": {"ready": False, "progress": {"completed": 0, "total": 27}},
    }
    rows = {row["key"]: row for row in evaluate_workflow(workflow, facts)}
    assert rows["video_tracking"]["status"] == "not_started"
    assert rows["imu_comparison"]["status"] == "not_started"
