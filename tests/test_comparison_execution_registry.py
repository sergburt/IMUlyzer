"""Synthetic execution receipt retention and exact Publication source resolution."""

from dataclasses import replace

import numpy as np
import pytest

from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    AttemptRecord,
    AttemptStatus,
    ComparisonRunResult,
    RunState,
    build_attempts,
    comparison_result_identity_sha256,
)
from cervical_imu_lab.estimation.comparison_specs import (
    AnalysisScope,
    ComparisonFamily,
    EvidenceDigest,
    ScopeKind,
)
from cervical_imu_lab.services.comparison_registry import (
    comparison_execution_key,
    comparison_execution_sha256,
    comparison_scientific_key,
    normalize_execution_registry,
    register_execution,
    resolve_comparison_source,
)
from cervical_imu_lab.services.methods_study import StudyDraft, build_effective_study


@pytest.fixture
def executions():
    study = build_effective_study(StudyDraft(ComparisonFamily.MATCHED_ORIENTATION))
    manifest = study.build_manifest(
        AnalysisScope(ScopeKind.EXPLICIT_TRIALS, ("trial",)),
        (EvidenceDigest("trial:trial", "a" * 64),),
        EvidenceDigest("code", "b" * 64),
    )
    records = tuple(
        AttemptRecord(attempt, AttemptStatus.COMPLETED, 1.0, AttemptOutput({"synthetic": np.array([1.0])}))
        for attempt in build_attempts(manifest)
    )
    full = ComparisonRunResult(manifest, RunState.COMPLETE, records, 5.0)
    cached = replace(
        full,
        runtime_seconds=0.1,
        records=tuple(
            replace(record, status=AttemptStatus.CACHED, runtime_seconds=0.01, message="Cache hit")
            for record in records
        ),
    )
    cancelled = ComparisonRunResult(
        manifest,
        RunState.CANCELLED,
        tuple(
            replace(
                record,
                status=AttemptStatus.NOT_ATTEMPTED_CANCELLED,
                output=None,
                runtime_seconds=0.0,
                message="Cancelled",
            )
            for record in records
        ),
        0.2,
    )
    return full, cached, cancelled


def test_execution_identity_distinguishes_cache_and_cancellation_without_scientific_changes(executions):
    full, cached, cancelled = executions
    assert len({item.manifest.manifest_sha256 for item in executions}) == 1
    assert comparison_result_identity_sha256(full) == comparison_result_identity_sha256(cached)
    assert comparison_result_identity_sha256(full) != comparison_result_identity_sha256(cancelled)
    assert len({comparison_execution_sha256(item) for item in executions}) == 3
    for index in range(len(full.records)):
        assert len({item.records[index].attempt.attempt_sha256 for item in executions}) == 1
    assert comparison_execution_sha256(replace(full)) == comparison_execution_sha256(full)


@pytest.mark.parametrize(
    "field,value",
    [
        ("runtime_seconds", 2.0),
        ("message", "execution note"),
        ("exception_type", "receipt detail"),
    ],
)
def test_each_execution_only_record_fact_is_bound(executions, field, value):
    original = executions[0]
    modified = replace(
        original, records=(replace(original.records[0], **{field: value}), *original.records[1:])
    )
    assert comparison_execution_sha256(modified) != comparison_execution_sha256(original)
    assert comparison_result_identity_sha256(modified) == comparison_result_identity_sha256(original)


def test_run_runtime_and_output_are_bound(executions):
    original = executions[0]
    assert comparison_execution_sha256(replace(original, runtime_seconds=6.0)) != comparison_execution_sha256(
        original
    )
    changed = replace(
        original,
        records=(
            replace(original.records[0], output=AttemptOutput({"synthetic": np.array([2.0])})),
            *original.records[1:],
        ),
    )
    assert comparison_execution_sha256(changed) != comparison_execution_sha256(original)


def test_registration_migrates_legacy_keys_preserves_every_receipt_and_deduplicates_exact_reimport(
    executions,
):
    full, cached, cancelled = executions
    registry = {full.manifest.run_id: full}
    for result in (cached, cancelled, full):
        assert register_execution(registry, result) == comparison_execution_key(result)
    assert len(registry) == 3
    assert tuple(registry.values()) == executions
    assert tuple(normalize_execution_registry(registry).values()) == executions


def test_exact_scientific_resolution_supports_legacy_execution_and_scientific_maps(executions):
    full, cached, cancelled = executions
    for registry in (
        {full.manifest.run_id: full},
        {comparison_execution_key(item): item for item in executions},
        {comparison_scientific_key(full): full, comparison_scientific_key(cancelled): cancelled},
    ):
        assert (
            resolve_comparison_source(registry, full.manifest.run_id, comparison_result_identity_sha256(full))
            is full
        )
        assert (
            resolve_comparison_source(registry, "another-run", comparison_result_identity_sha256(full))
            is None
        )
        assert resolve_comparison_source(registry, full.manifest.run_id, "0" * 64) is None
    assert comparison_scientific_key(full) == comparison_scientific_key(cached)
    assert comparison_scientific_key(full.manifest.run_id, comparison_result_identity_sha256(full)) == (
        comparison_scientific_key(full)
    )
