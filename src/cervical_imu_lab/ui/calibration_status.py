"""Read-only per-trial presentation of current, retained calibration acceptance."""

from hashlib import sha256
from pathlib import Path

from cervical_imu_lab.services.calibration_review import (
    CalibrationScope,
    acceptance_matches_result,
    configuration_sha256,
)

from .session_facts import _file_digest, _result_identity


def trial_source_hash(adapter, record):
    value = getattr(record, "source_sha256", "")
    if not value:
        value = (
            getattr(adapter, "_entries", {}).get(record.trial_id, {}).get("source_csv", {}).get("sha256", "")
        )
    return value or sha256(f"adapter:{adapter.name}:trial:{record.trial_id}".encode()).hexdigest()


def trial_calibration_status(window):
    active = getattr(getattr(window, "sessions", None), "record", None)
    session_id = active["session_id"] if active else "unsaved-experiment"
    panel = window.calibration_tab
    config = configuration_sha256(window.algorithm_tab.parameter_values())
    results = dict(panel._evidence_results)
    results.update(window._session_all_runs)
    results.update({result.run_id: result for result in window.ledger.values()})
    if window.current_result is not None:
        results[window.current_result.run_id] = window.current_result
    statuses = {}
    for record in window.project_tab.trial_model._trials:
        scope = CalibrationScope(session_id, record.trial_id, trial_source_hash(window.adapter, record))
        review = panel._reviews.get(scope)
        valid = False
        state = "automatic"
        detail = "Automatic calibration selected; no current calibration acceptance has been verified."
        if review is not None and review.request != "not_requested":
            state = "pending"
            detail = "Manual calibration is pending validation or needs review."
            if review.request == "rejected":
                state = "rejected"
                detail = "Calibration explicitly rejected by the user."
            elif review.request == "invalid":
                detail = "Invalid calibration window; review it in Data."
        if review is not None and review.acceptance is not None:
            detail = "Calibration evidence is stale, missing, or does not match current settings."
            result = results.get(review.acceptance.result_id)
            if review.config_sha256 == config and result is not None:
                valid = acceptance_matches_result(
                    review,
                    result,
                    result_sha256=_result_identity(window, result, f"calibration:{record.trial_id}"),
                )
            if valid and record.source_path:
                try:
                    valid = _file_digest(
                        window, f"calibration_source:{record.trial_id}", Path(record.source_path)
                    ) == (scope.source_sha256)
                except OSError:
                    valid = False
            if panel._scope == scope and panel._raw is None:
                valid = False
            if valid:
                detail = "Calibration done: " + review.acceptance.core_status.replace("_", " ") + "."
                if review.request == "reviewed_window":
                    state = "confirmed"
        # The icon represents the selected mode/user decision, not a boolean
        # inversion of acceptance. In particular, missing evidence is not rejection.
        statuses[record.trial_id] = (valid, detail, state)
    return statuses
