"""Proof-based review identity upgrades; never create a newly distinguished review."""

from datetime import UTC, datetime
from pathlib import Path

from cervical_imu_lab.services.calibration_review import (
    bind_legacy_acceptance,
    configuration_sha256,
    native_window,
)

from .session_facts import (
    _comparison_fact,
    _file_digest,
    _hash,
    _project_inputs,
    _scoped_calibration_fact,
)


def migrate_legacy_methods_review(window, workflow, payload):
    """Alias only an exactly proven pre-Methods completed execution review."""
    domain = payload.get("domain", {})
    if "methods_study" in domain.get("consolidated_views", {}):
        return []
    prior = payload.get("workflow", {}).get("steps", {}).get("imu_comparison", {})
    current = workflow.get("steps", {}).get("imu_comparison", {})
    if prior.get("status") != "complete" or current.get("status") != "complete":
        return []
    if current.get("completion_fingerprint") != prior.get("completion_fingerprint"):
        return []
    try:
        from cervical_imu_lab.persistence.comparison_bundle import _parse_manifest

        saved_manifest = domain.get("comparison_manifest")
        if saved_manifest is None:
            return []
        manifest = _parse_manifest(saved_manifest)
        result = window.imu_comparison_tab._result
        fact = _comparison_fact(window)
        if not fact["ready"] or result.manifest.manifest_sha256 != manifest.manifest_sha256:
            return []
        controls = {}
        saved_controls = payload["settings"]["imu_comparison"]
        for key in (
            "scope_combo",
            "scope_detail_combo",
            "family_combo",
            "mode_combo",
            "static_combo",
            "axis_combo",
            "reconstruction_combo",
        ):
            control = saved_controls[key]
            if control.get("kind") != "combo" or "data" not in control:
                return []
            controls[key] = control["data"]
        from cervical_imu_lab.estimation.comparison_runner import comparison_result_identity_sha256

        expected = _hash(
            {
                "manifest": manifest.manifest_sha256,
                "controls": controls,
                "result": comparison_result_identity_sha256(result),
            }
        )
        if expected != prior.get("completion_fingerprint"):
            return []
        _record_migration(
            workflow,
            "imu_comparison",
            expected,
            fact["fingerprint"],
            "Exact old completed review fingerprint, saved locked manifest and retained complete "
            "scientific result; editable next-study controls excluded from the new review identity",
        )
    except (AttributeError, TypeError, ValueError, KeyError) as exc:
        return [f"Legacy Methods review could not be reverified: {exc}"]
    return []


def _record_migration(workflow, step, expected, migrated, proof):
    updated_dependents = []
    for key, state in workflow["steps"].items():
        used = state.get("reviewed_dependencies", {})
        if state.get("status") == "complete" and used.get(step) == expected:
            used[step] = migrated
            updated_dependents.append(key)
    workflow.setdefault("identity_migrations", []).append(
        {
            "step": step,
            "from_fingerprint": expected,
            "to_fingerprint": migrated,
            "proof": proof,
            "at": datetime.now(UTC).isoformat(),
            "reviewed_dependency_aliases": updated_dependents,
        }
    )
    workflow["steps"][step]["completion_fingerprint"] = migrated
    workflow["steps"][step]["observed_fingerprint"] = migrated


def _migrate_calibration(window, workflow, payload):
    """Do not infer a completed review from a legacy accepted-looking status."""
    prior = payload.get("workflow", {}).get("steps", {}).get("calibration", {})
    current = workflow.get("steps", {}).get("calibration", {})
    if prior.get("status") != "complete" or current.get("status") != "complete":
        return
    expected = prior.get("completion_fingerprint")
    panel = window.calibration_tab
    review, result, raw = panel.current_review, window.current_result, panel._raw
    if review is None or result is None or raw is None or review.acceptance is not None:
        return
    if review.time_basis != "synchronized_native" or review.request in {"invalid", "rejected"}:
        return
    if (
        window.algorithm_tab.active_trial_id() != review.scope.trial_id
        or window.sessions.record["session_id"] != review.scope.session_id
        or raw.get("trial_id") != review.scope.trial_id
        or raw.get("source_sha256") != review.scope.source_sha256
        or configuration_sha256(window.algorithm_tab.parameter_values()) != review.config_sha256
    ):
        return
    # Verify native bounds, never reinterpret old window values as relative time.
    if review.request == "reviewed_window":
        native_window(review, native_bounds_s=(raw["native_time_s"][0], raw["native_time_s"][-1]))
    project = _project_inputs(window)
    if not project["selected"] or len(project["sources"]) != len(project["selected"]):
        return
    if review.scope.trial_id not in project["selected"]:
        return
    for item in project["sources"]:
        stamp = item["source"]
        if not stamp or not stamp["exists"]:
            return
        digest = _file_digest(
            window,
            f"legacy_calibration:{item['trial_id']}",
            Path(stamp["path"]),
            force=True,
        )
        if digest != result.source_hashes.get(item["trial_id"]):
            return
    # This is the exact pre-consolidation calibration fact payload. Its original
    # completed fingerprint proves review, while the checks above prove evidence.
    legacy_fingerprint = _hash(
        {
            "request": {"request": review.request, "window_s": list(review.window_s)},
            "source_scope": project["sources"],
            "status": result.diagnostics.get("calibration_status", ""),
            "diagnostics": result.diagnostics.get("calibration", {}),
        }
    )
    if expected != legacy_fingerprint:
        return
    bound = bind_legacy_acceptance(
        review,
        result,
        completed_fingerprint=expected,
        verified_fingerprint=legacy_fingerprint,
    )
    panel.register_evidence_results({str(result.run_id): result})
    panel._reviews.set(bound)
    fact = _scoped_calibration_fact(window, verify_files=True)
    if not fact["ready"]:
        panel._reviews.set(review)
        return
    _record_migration(
        workflow,
        "calibration",
        expected,
        fact["fingerprint"],
        "Exact old completed review, immutable accepted legacy core result, current source bytes, "
        "active trial, native window and full current configuration; original core context unchanged",
    )
    panel._restore_current_controls()


def migrate_legacy_reviews(window, workflow, payload):
    """Preserve an equivalent legacy review only after re-verifying its evidence.

    New Analysis has no equivalent predecessor fingerprint and is never promoted.
    A changed specification, declaration, export mode, missing/corrupted file, or
    already-stale review cannot pass this mapping. Historical fingerprints remain
    explicitly recorded instead of being lost through a schema-only invalidation.
    """
    if "consolidation_schema" in payload.get("domain", {}):
        return []
    warnings = []
    try:
        _migrate_calibration(window, workflow, payload)
    except (OSError, AttributeError, TypeError, ValueError, KeyError) as exc:
        warnings.append(f"Legacy calibration review could not be reverified: {exc}")
    return warnings
