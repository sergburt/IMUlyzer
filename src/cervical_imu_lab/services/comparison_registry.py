"""Separate scientific comparison identity from the identity of an execution receipt.

Manifest/attempt/cache identities are unchanged. Sessions retain every distinct
receipt; Publication resolves the existing (run_id, scientific SHA-256) reference.
"""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping

from cervical_imu_lab.estimation.comparison_runner import (
    ComparisonRunResult,
    comparison_result_identity_sha256,
)
from cervical_imu_lab.estimation.comparison_specs import canonical_sha256


def comparison_execution_sha256(result: ComparisonRunResult) -> str:
    """Hash all execution facts, including timings and completed-versus-cache status."""
    if result._execution_digest is not None:
        return result._execution_digest
    digest = canonical_sha256(
        {
            "schema": "cervical_imu_lab.comparison_execution_receipt.v1",
            "manifest_sha256": result.manifest.manifest_sha256,
            "scientific_sha256": comparison_result_identity_sha256(result),
            "state": result.state.value,
            "runtime_seconds": result.runtime_seconds,
            "records": [
                {
                    "attempt_sha256": record.attempt.attempt_sha256,
                    "status": record.status.value,
                    "runtime_seconds": record.runtime_seconds,
                    "message": record.message,
                    "exception_type": record.exception_type,
                    "output_sha256": record.output.output_sha256 if record.output is not None else None,
                }
                for record in result.records
            ],
        }
    )
    object.__setattr__(result, "_execution_digest", digest)
    return digest


def comparison_execution_key(result: ComparisonRunResult) -> str:
    return f"{result.manifest.run_id}@{comparison_execution_sha256(result)}"


def normalize_execution_registry(
    registry: Mapping[str, ComparisonRunResult],
) -> dict[str, ComparisonRunResult]:
    """Retain legacy registry values under exact receipt keys, in insertion order."""
    normalized: dict[str, ComparisonRunResult] = {}
    for result in registry.values():
        normalized.setdefault(comparison_execution_key(result), result)
    return normalized


def register_execution(
    registry: MutableMapping[str, ComparisonRunResult],
    result: ComparisonRunResult,
) -> str:
    """Register without replacing an earlier execution of the same manifest."""
    normalized = normalize_execution_registry(registry)
    key = comparison_execution_key(result)
    normalized.setdefault(key, result)
    registry.clear()
    registry.update(normalized)
    return key


def comparison_scientific_key(
    result_or_run_id: ComparisonRunResult | str,
    result_sha256: str | None = None,
) -> str:
    """Internal registry key; do not substitute it for a typed Publication run ID."""
    if isinstance(result_or_run_id, str):
        if result_sha256 is None:
            raise ValueError("A scientific comparison reference requires its SHA-256")
        run_id = result_or_run_id
        digest = result_sha256
    else:
        if result_sha256 is not None:
            raise ValueError("Supply a result or a run ID and SHA-256, not both")
        run_id = result_or_run_id.manifest.run_id
        digest = comparison_result_identity_sha256(result_or_run_id)
    return f"{run_id}@{digest}"


def resolve_comparison_source(
    registry: Mapping[str, ComparisonRunResult],
    run_id: str,
    sha256: str,
    *,
    execution_sha256: str | None = None,
) -> ComparisonRunResult | None:
    """Resolve a scientific pair and, when declared, its exact execution receipt.

    An unavailable modern receipt never falls back to a scientifically equivalent
    execution. Legacy references without a receipt preserve their original route.
    """
    if execution_sha256 is not None:
        if (not isinstance(execution_sha256, str) or len(execution_sha256) != 64
                or any(item not in "0123456789abcdef" for item in execution_sha256)):
            raise ValueError("Comparison execution reference must be an exact SHA-256")
        execution_key = f"{run_id}@{execution_sha256}"
        direct = registry.get(execution_key)
        candidates = (direct,) if direct is not None else registry.values()
        return next((result for result in candidates
                     if result.manifest.run_id == run_id
                     and comparison_result_identity_sha256(result) == sha256
                     and comparison_execution_sha256(result) == execution_sha256), None)
    key = comparison_scientific_key(run_id, sha256)
    direct = registry.get(key)
    if direct is not None and comparison_scientific_key(direct) == key:
        return direct
    for result in registry.values():
        if comparison_scientific_key(result) == key:
            return result
    return None
