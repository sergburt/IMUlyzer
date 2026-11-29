"""Display-only spatial downsampling of frozen IMU positions (never a rerun).

All scores use the same six original interior locations, including retained
zeros. Missing native samples invalidate whole-movement scores rather than
being filled, dropped from the denominator, or integrated across a gap.
"""

from __future__ import annotations

import warnings

import numpy as np

from .analysis_catalogue import GEOMETRY_FIGURES, FULL_RANGE_GEOMETRY
from .estimator_branches import BRANCH_LABELS, iter_estimator_branches, primary_branch_id
from .preview_snapshot import checkpoint, memoized_data

ORDER = tuple(f"S{i}" for i in range(8, 0, -1))
CONFIGS = {8: (0, 1, 2, 3, 4, 5, 6, 7), 4: (0, 3, 5, 7), 3: (0, 4, 7), 2: (0, 7)}
# Preserve established layouts; additional counts use rounded uniform index spacing.
# These are fixed illustrative layouts, neither optimized on the data nor nested.
FULL_RANGE_CONFIGS = {
    2: CONFIGS[2], 3: CONFIGS[3], 4: CONFIGS[4],
    5: (0, 2, 4, 5, 7), 6: (0, 1, 3, 4, 6, 7),
    7: (0, 1, 2, 4, 5, 6, 7), 8: CONFIGS[8],
}
PHASE = np.linspace(0.0, 1.0, 201)
DIRECTIONS = {
    "extension_to_flexion": "flexion",
    "E-to-F": "flexion",
    "flexion": "flexion",
    "flexion_to_extension": "extension",
    "F-to-E": "extension",
    "extension": "extension",
}


def serial(value):
    a = np.asarray(value, dtype=float)
    return np.where(np.isfinite(a), a, None).tolist()


def quantiles(values, shape):
    if not len(values):
        return serial(np.full((3, *shape), np.nan))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return serial(np.nanpercentile(np.asarray(values, float), [25, 50, 75], axis=0))


def connector_distances(positions, retained):
    """T×6 distances to the bracketing finite segment, not the nearest chain link."""
    p = np.asarray(positions, float)
    out = np.full((len(p), 6), np.nan)
    valid = np.isfinite(p).all(axis=(1, 2))
    for j in range(1, 7):
        if j in retained:
            out[valid, j - 1] = 0.0
            continue
        lo = max(i for i in retained if i < j)
        hi = min(i for i in retained if i > j)
        a, b = p[:, lo], p[:, hi]
        v = b - a
        denom = np.sum(v * v, axis=1)
        usable = valid & (denom > 1e-18)
        t = np.zeros(len(p))
        np.divide(np.sum((p[:, j] - a) * v, axis=1), denom, out=t, where=usable)
        closest = a + np.clip(t, 0.0, 1.0)[:, None] * v
        out[usable, j - 1] = np.linalg.norm(p[usable, j] - closest[usable], axis=1)
    return out


def phase_display(phase, values):
    """Resample time only, within contiguous valid native runs. Never fill gaps."""
    values = np.asarray(values, float)
    out = np.full((len(PHASE), *values.shape[1:]), np.nan)
    valid = np.isfinite(values).reshape(len(values), -1).all(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in zip(edges[::2], edges[1::2], strict=True):
        if stop - start < 2:
            match = np.flatnonzero(np.isclose(PHASE, phase[start], atol=1e-12, rtol=0))
            out[match] = values[start]
            continue
        take = (PHASE >= phase[start]) & (PHASE <= phase[stop - 1])
        for j in range(values.shape[1]):
            out[take, j] = np.interp(PHASE[take], phase[start:stop], values[start:stop, j])
    return out


def trial_data(source, name, configurations=None):
    configurations = CONFIGS if configurations is None else configurations
    summary = source.diagnostics.get("per_trial_summary", {}).get(name, {})
    direction = DIRECTIONS.get(summary.get("direction"))
    if direction is None:
        raise ValueError("saved movement direction is missing or unknown")
    if source.position_unit != "mm":
        raise ValueError("saved position unit must be mm")
    ids = tuple(summary.get("sensor_ids_base_to_tip") or source.diagnostics.get("sensor_ids", ()))
    if len(ids) != 8 or set(ids) != set(ORDER):
        raise ValueError("saved sensor identities S1–S8 are unavailable")
    try:
        time = np.asarray(source.arrays[f"trial_native_time::{name}"], float)
        raw = np.asarray(source.arrays[f"trial_native_positions_mm::{name}"], float)
    except KeyError as exc:
        raise ValueError(f"missing saved native input: {exc.args[0]}") from None
    if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
        raise ValueError("native times must be finite and strictly increasing")
    if raw.ndim != 3 or raw.shape[:2] != (len(time), 8) or raw.shape[2] not in (2, 3):
        raise ValueError("saved native positions must be time × 8 sensors × 2/3 coordinates")
    p = np.array(raw[:, [ids.index(s) for s in ORDER], :2], copy=True)
    validity = source.arrays.get(f"trial_native_orientation_valid::{name}")
    if validity is not None:
        validity = np.asarray(validity)
        if validity.shape != raw.shape[:2] or not np.isin(validity, [0, 1]).all():
            raise ValueError("saved orientation-validity mask is malformed")
        p[~validity.astype(bool).all(axis=1)] = np.nan
    p -= p[:, :1]  # S8 translation only; preserve saved orientation/scale.
    phase = (time - time[0]) / (time[-1] - time[0])
    distances = {str(n): connector_distances(p, kept) for n, kept in configurations.items()}
    # Common support for every count; degenerate connectors are unavailable.
    valid = np.logical_and.reduce([np.isfinite(d).all(axis=1) for d in distances.values()])
    p[~valid] = np.nan
    configs = {}
    for n, d in distances.items():
        d[~valid] = np.nan
        shown = phase_display(phase, d)
        complete = bool(valid.all())
        local = np.sqrt(np.trapezoid(d * d, phase, axis=0)) if complete else np.full(6, np.nan)
        configs[n] = {
            "phase_distances": serial(shown),
            "end_distances": serial(d[-1]),
            "rms_profile": serial(np.sqrt(np.mean(shown * shown, axis=1))),
            "local_scores": serial(local),
            "score": serial(np.sqrt(np.mean(local * local))),
        }
    return {
        "trial_id": name,
        "direction": direction,
        "series": str(summary.get("series", "")),
        "endpoints": serial(p[[0, -1]]),
        "paired_endpoints": bool(valid[0] and valid[-1]),
        "complete": bool(valid.all()),
        "valid_native_samples": int(valid.sum()),
        "native_samples": len(time),
        "validity_mask_recorded": validity is not None,
        "configs": configs,
    }


def _prepare(result, cohort, branch_ids, configurations=None):
    configurations = CONFIGS if configurations is None else configurations
    branches = iter_estimator_branches(result)
    output = {}
    for branch_id in branch_ids:
        source = branches[branch_id]
        rows, excluded = [], []
        for name in cohort:
            checkpoint()
            try:
                rows.append(trial_data(source, name, configurations))
            except (ValueError, TypeError) as exc:
                excluded.append({"trial_id": name, "reason": str(exc)})
        groups = {}
        for direction in ("flexion", "extension"):
            trials = [r for r in rows if r["direction"] == direction]
            pairs = [r for r in trials if r["paired_endpoints"]]
            groups[direction] = {
                "trials": trials,
                "n": len(trials),
                "posture_n": len(pairs),
                "complete_n": sum(r["complete"] for r in trials),
                "endpoints": quantiles([r["endpoints"] for r in pairs], (2, 8, 2))[1],
                "configs": {},
            }
            for n in configurations:
                key = str(n)
                profiles = [r["configs"][key]["rms_profile"] for r in trials]
                heat = [r["configs"][key]["phase_distances"] for r in trials]
                ends = [r["configs"][key]["end_distances"] for r in trials]
                groups[direction]["configs"][key] = {
                    "profile": quantiles(profiles, (len(PHASE),)),
                    "heat": quantiles(heat, (len(PHASE), 6))[1],
                    "end": quantiles(ends, (6,))[1],
                    "phase_n": (
                        np.isfinite(np.asarray(profiles, float)).sum(axis=0).tolist()
                        if profiles
                        else [0] * len(PHASE)
                    ),
                    "end_n": int(sum(np.isfinite(np.asarray(v, float)).all() for v in ends)),
                }
        output[branch_id] = {
            "label": BRANCH_LABELS.get(branch_id, branch_id),
            "frame": source.frame,
            "groups": groups,
            "excluded": excluded,
        }
    if not any(g["n"] for b in output.values() for g in b["groups"].values()):
        reasons = "; ".join(f"{x['trial_id']}: {x['reason']}" for b in output.values() for x in b["excluded"])
        raise ValueError("Geometry unavailable — " + (reasons or "no selected native IMU trials"))
    return output


def build_geometry_data(result, figure_id, analysis=None):
    if figure_id not in GEOMETRY_FIGURES:
        raise ValueError("Unknown Geometry figure")
    cohort = tuple(analysis.cohort_trial_ids) if analysis else tuple(result.trial_series)
    branches = tuple(analysis.estimator_branch_ids) if analysis else ()
    branches = branches or (primary_branch_id(result),)
    full_range = figure_id in FULL_RANGE_GEOMETRY
    configurations = FULL_RANGE_CONFIGS if full_range else CONFIGS
    key = ("geometry-v1", id(result), cohort, branches, tuple(configurations.items()))
    prepared = memoized_data(key, lambda: _prepare(result, cohort, branches, configurations), owner=result)
    return {
        "geometry_schema": 1,
        "figure_id": figure_id,
        "run_id": result.run_id,
        "cohort_trial_ids": list(cohort),
        "phase_percent": (100 * PHASE).tolist(),
        "visible_trial_ids": list(analysis.visible_trial_ids) if analysis else list(cohort),
        "configurations": {str(n): [ORDER[i] for i in indices] for n, indices in configurations.items()},
        **({"configuration_policy": "Fixed layouts; existing 2/3/4/8 preserved, 5/6/7 rounded uniform index spacing. Not optimized or nested."} if full_range else {}),
        "metric": "bracketing point-to-segment distance; fixed S7–S2; retained zeros included",
        "support_policy": (
            "common native support across counts; whole-movement scores require complete native support"
        ),
        "branches": prepared,
    }
