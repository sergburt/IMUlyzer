"""Reference-invariant diagnostics for traces already ordered extension to flexion.

These are angular diagnostics, not a classifier of the participant's intended
movement. Never relabel trials, remove observations, or modify saved results.
"""
import numpy as np

POLICY_KEY = "endpoint_direction_policy"
POLICY = "phase-end-minus-start-v1"
LEGACY = "saved-endpoint-v0"


def phase_change(values):
    """Use exact endpoints only; do not substitute interior valid samples."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values[[0, -1]]).all():
        return float("nan")
    return float(values[-1] - values[0])


def sign_consistent(change):
    # Zero motion gives no direction evidence, rather than a failed direction.
    if not np.isfinite(change) or abs(change) <= 1e-8:
        return None
    return bool(change < 0)


def corrected_diagnostic(result, trial):
    summary = result.diagnostics.get("per_trial_summary", {}).get(trial, {})
    if (result.angle_unit != "deg"
            or str(summary.get("derived_summary_status", "")).startswith("unavailable")):
        return float("nan"), None
    change = phase_change(result.trial_series.get(trial, ()))
    flag = sign_consistent(change) if summary.get("direction_sign_applicable", True) else None
    return change, flag
