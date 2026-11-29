"""Lossless estimator children inside one backwards-compatible RunResult.

The ordinary result remains the primary branch. Child arrays live in the existing
pickle-free array store; metadata participates in the existing semantic digest.
Branch views keep the parent RUN id and carry a separate explicit branch id.
"""

import json
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256

import numpy as np

from cervical_imu_lab.persistence.hashing import canonicalize

from .models import EvidenceTier, RunResult

BRANCH_LABELS = {
    "causal_vqf": "Causal VQF",
    "offline_vqf": "OfflineVQF",
    "complementary": "Complementary-filter estimator",
    "gyro_only": "Gyro-only — negative control",
}
BRANCH_METHODS = {
    "causal_vqf": "vqf", "offline_vqf": "offline_vqf",
    "complementary": "fallback", "gyro_only": "gyro_only",
}
_KEY = "estimator_branches"
_PREFIX = "estimator_branch/"


def primary_branch_id(result: RunResult) -> str:
    manifest = result.diagnostics.get(_KEY, {})
    if manifest:
        return str(manifest["primary"])
    method = str(result.parameters.get("orientation_method", "auto"))
    if method == "auto":
        # Old automatic results may be the explicit complementary fallback.
        # Recover the executed estimator, never infer it from the requested one.
        orientation = result.diagnostics.get("orientation", {})
        actual = str(orientation.get("orientation_estimator", ""))
        summaries = result.diagnostics.get("per_trial_summary", {})
        fallback = bool(orientation.get("fallback_used")) or any(
            bool(item.get("orientation_fallback_used")) for item in summaries.values()
        )
        if fallback or actual == "complementary_filter_6d" or "six_axis" in result.algorithm_name:
            return "complementary"
    return {"fallback": "complementary", "offline_vqf": "offline_vqf",
            "gyro_only": "gyro_only"}.get(method, "causal_vqf")


def pack_estimator_branches(primary: str, branches: dict[str, RunResult],
                            failures: dict[str, str] | None = None) -> RunResult:
    if primary not in branches:
        raise ValueError("The primary estimator must succeed; no substitute is permitted")
    failures = dict(failures or {})
    if set(failures) & set(branches):
        raise ValueError("An estimator branch cannot be both successful and failed")
    if set(failures) - set(BRANCH_LABELS):
        raise ValueError("Unknown failed estimator branch")
    root = branches[primary]
    shared = root.context.get("trial_processing_evidence")
    shared_identity = _evidence_identity(shared) if shared is not None else None
    arrays = dict(root.arrays)
    records = {}
    for branch_id, result in branches.items():
        if branch_id not in BRANCH_LABELS:
            raise ValueError(f"Unknown estimator branch: {branch_id}")
        if result.source_hashes != root.source_hashes or set(result.trial_series) != set(root.trial_series):
            raise ValueError("Estimator branches must share exact source and trial scope")
        if (result.frame, result.position_unit, result.angle_unit) != (
            root.frame, root.position_unit, root.angle_unit
        ):
            raise ValueError("Estimator branches must share physical frame and unit conventions")
        if (result.generation_id, result.mode) != (root.generation_id, root.mode):
            raise ValueError("Estimator branches must belong to the same execution generation and mode")
        evidence = result.context.get("trial_processing_evidence")
        evidence_identity = _evidence_identity(evidence) if evidence is not None else None
        if evidence_identity != shared_identity:
            raise ValueError("Estimator branches must share exact calibration and functional axes")
        if canonicalize(result.context.get("trial_video_alignments")) != canonicalize(
            root.context.get("trial_video_alignments")
        ):
            raise ValueError("Estimator branches must share exact frozen trial/video alignments")
        if (canonicalize(result.context.get("processing_geometry_by_trial")) !=
                canonicalize(root.context.get("processing_geometry_by_trial"))):
            raise ValueError("Estimator branches must share exact frozen trial-start video geometry")
        groups = {"core": {"time_s": result.time_s, "positions": result.positions,
                           "orientations_deg": result.orientations_deg},
                  "signal_series": result.signal_series, "trial_series": result.trial_series,
                  "arrays": result.arrays}
        names = {}
        for group, values in groups.items():
            names[group] = list(values)
            for name, value in values.items():
                arrays[f"{_PREFIX}{branch_id}/{group}/{name}"] = value
        records[branch_id] = {
            "label": BRANCH_LABELS[branch_id], "status": "complete", "groups": names,
            "algorithm_name": result.algorithm_name, "algorithm_version": result.algorithm_version,
            "parameters": dict(result.parameters),
            "diagnostics": dict(result.diagnostics), "metrics": dict(result.metrics),
            "warnings": list(result.warnings), "context": dict(result.context),
            "evidence_tier": result.evidence_tier.value,
        }
    warnings = tuple(root.warnings) + tuple(f"{BRANCH_LABELS.get(key, key)} failed: {value}"
                                           for key, value in failures.items())
    return replace(root, arrays=arrays, warnings=warnings, diagnostics={
        **root.diagnostics, _KEY: {"schema": "estimator-branches-v1", "primary": primary,
                                   "branches": records, "failures": failures,
                                   "axes_policy": ("automatic_per_trial_shared" if shared_identity
                                                   else "not_recorded_legacy"),
                                   "shared_processing_sha256": shared_identity},
    })


def branch_result(result: RunResult, branch_id: str) -> RunResult:
    from .immutable_result import is_sealed_result, seal_result

    def finish(child):
        return seal_result(child, trusted_source=result) if is_sealed_result(result) else child

    manifest = result.diagnostics.get(_KEY)
    if not manifest:
        if branch_id != primary_branch_id(result):
            raise ValueError("Estimator branch is unavailable in this saved RUN")
        return finish(replace(result, context={**result.context, "estimator_branch_id": branch_id}))
    try:
        record = manifest["branches"][branch_id]
    except KeyError:
        raise ValueError("Estimator branch is unavailable in this RUN") from None
    groups = {group: {name: result.arrays[f"{_PREFIX}{branch_id}/{group}/{name}"]
                      for name in names} for group, names in record["groups"].items()}
    return finish(replace(result, **groups.pop("core"), **groups,
                   algorithm_name=record["algorithm_name"], parameters=record["parameters"],
                   algorithm_version=record.get("algorithm_version", result.algorithm_version),
                   diagnostics=record["diagnostics"], metrics=record["metrics"],
                   warnings=tuple(record["warnings"]), evidence_tier=EvidenceTier(record["evidence_tier"]),
                   context={**record["context"], "estimator_branch_id": branch_id,
                            "parent_run_id": result.run_id}))


def iter_estimator_branches(result: RunResult) -> dict[str, RunResult]:
    from .immutable_result import sealed_derived
    from .preview_snapshot import memoized

    def build():
        manifest = result.diagnostics.get(_KEY)
        ids = manifest["branches"] if manifest else (primary_branch_id(result),)
        return {key: branch_result(result, key) for key in ids}

    return sealed_derived(result, "estimator_branches", lambda: memoized("branches", result, build))


def _evidence_identity(evidence) -> str:
    def plain(value):
        if isinstance(value, Mapping):
            return dict(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported processing evidence: {type(value).__name__}")

    return sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":"),
                             default=plain).encode("utf-8")).hexdigest()
