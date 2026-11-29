"""UI-independent, conservative experiment workflow and investigator review.

Readiness and scientific fingerprints are supplied by the owning analysis
controllers.  This module cannot certify scientific validity or override their
formal validation gates. Completion is an explicit, fingerprint-bound review.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

RETIRED_STEPS = frozenset({"stage_k", "stage14"})

WORKFLOW_STEPS = {
    "project": {"title": "Data selection and QC", "tab_id": "project", "dependencies": ()},
    "calibration": {
        "title": "Calibration",
        "tab_id": "calibration",
        # Exact trial/source/configuration gates are supplied by calibration facts;
        # inspecting or including a different trial cannot invalidate this review.
        "dependencies": (),
    },
    "algorithm": {
        "title": "Primary IMU analysis",
        "tab_id": "algorithm",
        "dependencies": ("project", "calibration"),
    },
    "analysis": {
        "title": "Analysis reviewed",
        "tab_id": "analysis",
        # Analysis owns a frozen selected source/specification. Changes to an
        # unrelated current Processing draft are not dependencies of that source.
        "dependencies": (),
    },
    "overlay": {
        "title": "All-experiments overlay review",
        "tab_id": "overlay",
        "dependencies": ("algorithm",),
    },
    "differences": {
        "title": "Differences and repeatability",
        "tab_id": "differences",
        "dependencies": ("algorithm",),
    },
    "runs": {
        "title": "Retained runs and export",
        "tab_id": "runs",
        "dependencies": ("algorithm",),
    },
    "imu_comparison": {
        "title": "IMU algorithm comparison",
        "tab_id": "imu_comparison",
        # The selected executed study owns its frozen trial and evidence scope.
        # Current Data QC inclusion/review drafts are not that retained scope.
        "dependencies": (),
    },
    "video_tracking": {
        "title": "Video tracking and IMU comparison",
        "tab_id": "video_tracking",
        "dependencies": ("project",),
    },
    "model3d": {
        "title": "3D model and interferences reviewed",
        "tab_id": "model3d",
        # The exact sidecar owns its revision and registration, not live Video edits.
        "dependencies": (),
    },
}

WORKFLOW_TEMPLATES = {
    "imu": ("project", "calibration", "algorithm", "analysis", "runs"),
    "video": ("project", "video_tracking", "model3d", "runs"),
    "combined": (
        "project",
        "calibration",
        "algorithm",
        "analysis",
        "runs",
        "imu_comparison",
        "video_tracking",
        "model3d",
    ),
    "full": tuple(key for key in WORKFLOW_STEPS if key not in {"overlay", "differences"}),
    "custom": (),
}
# A public lowercase alias makes the available templates discoverable without Qt.
workflow_templates = WORKFLOW_TEMPLATES


def settings_for_active_template(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Copy active draft settings, never revive retired workspace controls."""
    result = deepcopy(dict(settings))
    for key in RETIRED_STEPS:
        result.pop(key, None)
    methods = result.get("imu_comparison", {})
    consolidated = result.get("_consolidated_controls", {}).get("methods", {})
    for key in ("source_combo", "toggle_source_button"):
        methods.pop(key, None)
        consolidated.pop(f"comparison.{key}", None)
    return result


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _validated_ids(ids: Iterable[str]) -> set[str]:
    selected = set(ids)
    unknown = selected.difference(WORKFLOW_STEPS)
    if unknown:
        raise ValueError(f"Unknown workflow steps: {', '.join(sorted(unknown))}")
    return selected


def create_workflow(template: str = "combined", required: Iterable[str] | None = None) -> dict[str, Any]:
    """Create a workflow without inherited result evidence or completion marks."""
    if template not in WORKFLOW_TEMPLATES:
        raise ValueError(f"Unknown workflow template: {template}")
    selected = _validated_ids(WORKFLOW_TEMPLATES[template] if required is None else required)
    return {
        "template": template,
        "steps": {
            key: {
                "required": key in selected,
                "status": "not_started",
                "completion_fingerprint": None,
                "completed_at": None,
                "completion_history": [],
            }
            for key in WORKFLOW_STEPS
        },
    }


def set_required(workflow: dict[str, Any], ids: Iterable[str]) -> None:
    """Change scope explicitly, preserving previous reviews and result evidence.

    Optional steps retain their internal status so disabling/re-enabling a step
    cannot erase invalidation. The public evaluated status is ``not_required``.
    """
    selected = _validated_ids(ids)
    for key, state in workflow["steps"].items():
        state["required"] = key in selected
    workflow["template"] = "custom"


def upgrade_workflow(workflow: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a legacy workflow without reinterpreting any historical review.

    Removed Validation/Publication records move unchanged to retired_steps.
    They are not active requirements, current evidence, or newly approved work.

    Legacy overlay/differences remain required exactly when originally chosen,
    with their completion fingerprints/history untouched. If either was required,
    the new, independently identified Analysis deliverable is added as required
    but *not started*: neither old review proves its exact new specification was
    reviewed. Otherwise Analysis is optional. This intentionally adds one explicit
    review to an old analysis workflow rather than silently manufacturing completion
    or silently removing previously requested work. The requested 3D review is also
    added, unreviewed, to legacy workflows requiring Video. Other template defaults
    apply only to newly created workflows, not to restored sessions.

    Idempotent: an already present Analysis state, including an explicit optional
    choice, is never replaced. Facts/controllers separately assess whether retained
    review evidence still matches currently available sources and specifications.
    """
    if not isinstance(workflow, Mapping) or not isinstance(workflow.get("steps"), Mapping):
        raise ValueError("Invalid saved workflow: steps must be a mapping")
    result = deepcopy(dict(workflow))
    result["steps"] = dict(result["steps"])
    states = result["steps"]
    retired = result.get("retired_steps", {})
    if not isinstance(retired, Mapping) or set(retired) - RETIRED_STEPS:
        raise ValueError("Invalid retired workflow history")
    retired = dict(retired)
    for key in RETIRED_STEPS:
        if key in states:
            if key in retired and retired[key] != states[key]:
                raise ValueError("Conflicting retired workflow history")
            retired[key] = states.pop(key)
    if any(not isinstance(state, Mapping) for state in retired.values()):
        raise ValueError("Invalid retired workflow step")
    if retired:
        result["retired_steps"] = retired
    unknown = set(states).difference(WORKFLOW_STEPS)
    if unknown:
        raise ValueError(f"Unknown saved workflow steps: {', '.join(sorted(unknown))}")
    if any(not isinstance(state, Mapping) for state in states.values()):
        raise ValueError("Invalid saved workflow: each step must be a mapping")
    defaults = create_workflow("custom")["steps"]
    legacy_analysis_required = any(
        states.get(key, {}).get("required", False) for key in ("overlay", "differences")
    )
    for key, state in defaults.items():
        if key not in states:
            if key == "analysis":
                state["required"] = bool(legacy_analysis_required)
            elif key == "model3d":
                # Add the requested review without granting historical completion.
                state["required"] = bool(states.get("video_tracking", {}).get("required"))
            states[key] = state
    return result


def _invalidate(state: dict[str, Any], reason: str) -> None:
    if state.get("completion_fingerprint") is not None and state.get("status") != "needs_update":
        state["status"] = "needs_update"
        state["last_invalidation"] = {"reason": reason, "at": _now()}


def _has_progress(progress: Any) -> bool:
    if isinstance(progress, Mapping):
        return any(
            isinstance(progress.get(key), (int, float)) and progress[key] > 0
            for key in ("completed", "frames", "available_trials", "reviewed")
        )
    return isinstance(progress, (int, float)) and progress > 0


def refresh_workflow(
    workflow: dict[str, Any],
    facts: Mapping[str, Mapping[str, Any]],
    dirty_steps: Iterable[str] = (),
) -> None:
    """Refresh readiness and transitively invalidate affected reviewed work.

    ``facts`` accepts ``fingerprint``, ``ready``, ``detail``, optional ``blocked``,
    ``started``/``has_work`` and ``progress``. Missing facts do not erase existing
    completion; explicit blocked facts make missing artifacts visible. A returned
    original fingerprint never silently restores an invalidated review.
    """
    states = workflow["steps"]
    dirty = _validated_ids(dirty_steps)
    changed: set[str] = set(dirty)
    for key in WORKFLOW_STEPS:
        state = states[key]
        fact = facts.get(key, {})
        if fact.get("deferred"):
            continue
        old_fingerprint = state.get("observed_fingerprint")
        new_fingerprint = fact.get("fingerprint")
        if new_fingerprint is not None:
            if old_fingerprint is not None and new_fingerprint != old_fingerprint:
                changed.add(key)
            state["observed_fingerprint"] = new_fingerprint
        completed_fingerprint = state.get("completion_fingerprint")
        if completed_fingerprint is not None and (
            key in dirty or (new_fingerprint is not None and new_fingerprint != completed_fingerprint)
        ):
            _invalidate(state, "Inputs or analysis configuration changed after review.")
            changed.add(key)
        if completed_fingerprint is not None and (fact.get("blocked") or fact.get("ready") is False):
            _invalidate(
                state,
                str(fact.get("detail") or "Required inputs, results, or analysis gates are unavailable."),
            )
            changed.add(key)
        if state.get("status") == "needs_update":
            changed.add(key)

    # Propagate from required sources or optional sources explicitly included in
    # a recorded review, not unrelated unused optional-tab configuration.
    for key, definition in WORKFLOW_STEPS.items():
        used = states[key].get("reviewed_dependencies", {})
        relevant = {
            dependency
            for dependency in definition["dependencies"]
            if states[dependency].get("required") or dependency in used
        }
        affected = relevant.intersection(changed)
        if affected:
            state = states[key]
            _invalidate(state, "Upstream work changed: " + ", ".join(sorted(affected)))
            changed.add(key)

    for key in WORKFLOW_STEPS:
        state = states[key]
        fact = facts.get(key, {})
        if fact.get("deferred"):
            continue
        if state.get("status") in {"complete", "needs_update"}:
            continue
        if fact.get("blocked"):
            state["status"] = "blocked"
        elif fact.get("ready"):
            state["status"] = "awaiting_review"
        elif fact.get("started") or fact.get("has_work") or _has_progress(fact.get("progress")):
            state["status"] = "in_progress"
        else:
            state["status"] = "not_started"

    for key in WORKFLOW_STEPS:
        state = states[key]
        if state.get("status") == "complete":
            prerequisites = _unreviewed_dependencies(workflow, key)
            if prerequisites:
                _invalidate(state, "Required prerequisite review is incomplete: " + ", ".join(prerequisites))


def _unreviewed_dependencies(workflow: Mapping[str, Any], key: str) -> list[str]:
    states = workflow["steps"]
    return [
        dependency
        for dependency in WORKFLOW_STEPS[key]["dependencies"]
        if states[dependency].get("required") and states[dependency].get("status") != "complete"
    ]


def evaluate_workflow(
    workflow: dict[str, Any],
    facts: Mapping[str, Mapping[str, Any]],
    dirty_steps: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Refresh persisted workflow state and return ordered presentation records."""
    refresh_workflow(workflow, facts, dirty_steps)
    result = []
    for key, definition in WORKFLOW_STEPS.items():
        state = workflow["steps"][key]
        fact = facts.get(key, {})
        required = bool(state.get("required"))
        status = state.get("status", "not_started") if required else "not_required"
        detail = str(fact.get("detail", ""))
        if fact.get("deferred"):
            detail = f"Saved status: {state.get('status', 'not_started').replace('_', ' ')}. {detail}"
            if required:
                status = "deferred"
        if required and state.get("status") == "needs_update":
            reason = state.get("last_invalidation", {}).get(
                "reason", "Saved evidence requires renewed review."
            )
            detail = f"{reason} {detail}".strip()
        prerequisites = _unreviewed_dependencies(workflow, key)
        if required and prerequisites and status not in {"complete", "needs_update", "blocked"}:
            titles = ", ".join(WORKFLOW_STEPS[dependency]["title"] for dependency in prerequisites)
            detail = f"Review prerequisites: {titles}. {detail}".strip()
        result.append(
            {
                "key": key,
                "title": definition["title"],
                "tab_id": definition["tab_id"],
                "required": required,
                "status": status,
                "detail": detail,
                "progress": fact.get("progress"),
                "completed_at": state.get("completed_at"),
            }
        )
    return result


def complete_step(
    workflow: dict[str, Any],
    step: str,
    facts: Mapping[str, Mapping[str, Any]],
) -> None:
    """Record explicit investigator review; refuse absent/blocked/stale evidence."""
    _validated_ids([step])
    refresh_workflow(workflow, facts)
    state = workflow["steps"][step]
    fact = facts.get(step, {})
    if fact.get("deferred"):
        raise ValueError(str(fact.get("detail") or "Load and verify this view before recording review."))
    if not state.get("required"):
        raise ValueError("This step is not required. Add it to the workflow before marking it complete.")
    if fact.get("blocked"):
        raise ValueError(str(fact.get("detail") or "Required input or saved evidence is unavailable."))
    if not fact.get("ready"):
        raise ValueError(str(fact.get("detail") or "The step's required work is not ready for review."))
    fingerprint = fact.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise ValueError("A scientific input/result fingerprint is required to record completion.")
    prerequisites = _unreviewed_dependencies(workflow, step)
    if prerequisites:
        raise ValueError("Complete required prerequisites first: " + ", ".join(prerequisites))
    unloaded_dependencies = [key for key in WORKFLOW_STEPS[step]["dependencies"]
                             if workflow["steps"][key].get("required") and facts.get(key, {}).get("deferred")]
    if unloaded_dependencies:
        raise ValueError("Load and verify required prerequisites first: " + ", ".join(unloaded_dependencies))
    if state.get("completed_at"):
        state.setdefault("completion_history", []).append(
            {
                "completed_at": state["completed_at"],
                "completion_fingerprint": state["completion_fingerprint"],
                "invalidation": state.get("last_invalidation"),
            }
        )
    state.update(
        status="complete",
        completion_fingerprint=fingerprint,
        observed_fingerprint=fingerprint,
        completed_at=_now(),
    )
    state["reviewed_dependencies"] = {
        dependency: workflow["steps"][dependency].get("completion_fingerprint")
        for dependency in WORKFLOW_STEPS[step]["dependencies"]
        if workflow["steps"][dependency].get("required")
        or workflow["steps"][dependency].get("status") == "complete"
    }
    state.pop("last_invalidation", None)


def workflow_progress(workflow: Mapping[str, Any]) -> tuple[int, int]:
    """Return reviewed-required / total-required counts, never runtime progress."""
    required = [state for state in workflow["steps"].values() if state.get("required")]
    return sum(state.get("status") == "complete" for state in required), len(required)
