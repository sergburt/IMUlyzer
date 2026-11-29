from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    AttemptRecord,
    AttemptStatus,
    BoundedAttemptCache,
    ComparisonCancelled,
    ComparisonMissingData,
    ComparisonRunResult,
    OfflineComparisonRunner,
    RunState,
    comparison_result_identity_sha256,
)
from cervical_imu_lab.estimation.comparison_specs import (
    AlgorithmConfiguration,
    AnalysisScope,
    ComparisonFamily,
    ComparisonManifest,
    ComparisonMode,
    EvidenceDigest,
    EvidenceInventory,
    FunctionalAxisSource,
    FunctionalAxisSpec,
    GyroscopeBiasPolicy,
    OrientationEstimator,
    ReconstructionMode,
    ReconstructionSpec,
    ScopeKind,
    StaticCalibrationSource,
    StaticCalibrationSpec,
)
from cervical_imu_lab.persistence.comparison_bundle import (
    export_comparison_bundle,
    inspect_comparison_bundle,
    load_comparison_bundle,
)


def _configuration(orientation: OrientationEstimator) -> AlgorithmConfiguration:
    return AlgorithmConfiguration(
        orientation=orientation,
        bias_policy=GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS,
        static_calibration=StaticCalibrationSpec(StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW),
        functional_axis=FunctionalAxisSpec(FunctionalAxisSource.SAME_TRIAL),
        reconstruction=ReconstructionSpec(ReconstructionMode.ROBUST_SPATIAL, 0.2, 3.0),
    )


def _manifest(*, trials: tuple[str, ...] = ("E1_1", "E1_2")) -> ComparisonManifest:
    return ComparisonManifest(
        family=ComparisonFamily.MATCHED_ORIENTATION,
        mode=ComparisonMode.SCIENTIFIC_COMPARABLE,
        scope=AnalysisScope(ScopeKind.EXPLICIT_TRIALS, trials),
        reference=_configuration(OrientationEstimator.CAUSAL_VQF_6D),
        comparators=(_configuration(OrientationEstimator.COMPLEMENTARY),),
        sources=tuple(
            EvidenceDigest(f"trial:{trial_id}", f"{index + 1:x}" * 64)
            for index, trial_id in enumerate(trials)
        ),
        code_identity=EvidenceDigest("source_tree", "f" * 64),
    )


class _Adapter:
    def __init__(self, behavior: dict[tuple[str, str], str] | None = None) -> None:
        self.behavior = behavior or {}
        self.calls: list[str] = []

    @property
    def common_pipeline_sha256(self) -> str:
        return _manifest().common_pipeline.common_pipeline_sha256

    @staticmethod
    def validate_manifest(_manifest_value: ComparisonManifest) -> None:
        return

    def execute(self, attempt, cancel_event, progress):
        self.calls.append(attempt.attempt_id)
        progress(0.5, "halfway")
        behavior = self.behavior.get((attempt.trial_id, attempt.role), "complete")
        if behavior == "missing":
            raise ComparisonMissingData("input gap")
        if behavior == "failed":
            raise RuntimeError("synthetic adapter failure")
        if behavior == "cancel":
            cancel_event.set()
            raise ComparisonCancelled("operator cancelled")
        value = float(attempt.ordinal)
        return AttemptOutput(
            arrays={"external_angle_deg": np.asarray([value, value + 1.0])},
            metadata={"trial_id": attempt.trial_id},
            valid_observation_count=2,
        )


class _LateCancellationAdapter(_Adapter):
    def execute(self, attempt, cancel_event, progress):
        output = super().execute(attempt, cancel_event, progress)
        cancel_event.set()
        return output


class _MismatchedCommonAdapter(_Adapter):
    @property
    def common_pipeline_sha256(self) -> str:
        return "0" * 64


def _inventory(manifest: ComparisonManifest) -> EvidenceInventory:
    return EvidenceInventory(
        available_source_names=tuple(item.name for item in manifest.sources),
    )


def test_runner_uses_stable_attempt_order_and_bounded_cache() -> None:
    manifest = _manifest()
    adapter = _Adapter()
    cache = BoundedAttemptCache(max_entries=8, max_bytes=4096)
    updates: list[tuple[float, str]] = []
    runner = OfflineComparisonRunner(adapter, cache=cache)

    first = runner.run(
        manifest,
        _inventory(manifest),
        progress=lambda value, text: updates.append((value, text)),
    )
    second = runner.run(manifest, _inventory(manifest))

    assert first.state is RunState.COMPLETE
    assert [item.attempt.trial_id for item in first.records] == ["E1_1", "E1_1", "E1_2", "E1_2"]
    assert [item.attempt.role for item in first.records] == [
        "reference",
        "comparator",
        "reference",
        "comparator",
    ]
    assert all(item.status is AttemptStatus.COMPLETED for item in first.records)
    assert all(item.status is AttemptStatus.CACHED for item in second.records)
    assert len(adapter.calls) == 4
    assert cache.size == 4
    assert updates[-1] == (1.0, "Comparison run complete")


def test_scientific_result_identity_ignores_runtime_and_cache_reuse() -> None:
    manifest = _manifest()
    cache = BoundedAttemptCache(max_entries=8, max_bytes=4096)
    runner = OfflineComparisonRunner(_Adapter(), cache=cache)
    computed = runner.run(manifest, _inventory(manifest))
    cached = runner.run(manifest, _inventory(manifest))
    altered_runtime = ComparisonRunResult(
        manifest,
        computed.state,
        tuple(
            AttemptRecord(
                record.attempt,
                record.status,
                record.runtime_seconds + 17.0,
                record.output,
                record.message,
                record.exception_type,
            )
            for record in computed.records
        ),
        computed.runtime_seconds + 99.0,
    )

    expected = comparison_result_identity_sha256(computed)
    assert comparison_result_identity_sha256(cached) == expected
    assert comparison_result_identity_sha256(altered_runtime) == expected


def test_runner_preserves_missing_failure_and_every_planned_attempt() -> None:
    adapter = _Adapter({("E1_1", "comparator"): "missing", ("E1_2", "reference"): "failed"})
    manifest = _manifest()
    result = OfflineComparisonRunner(adapter).run(manifest, _inventory(manifest))

    assert result.state is RunState.COMPLETE_WITH_FAILURES
    assert len(result.records) == 4
    assert result.missing_count == 1
    assert result.failed_count == 1
    assert result.records[1].status is AttemptStatus.MISSING
    assert result.records[2].status is AttemptStatus.FAILED
    assert result.records[2].exception_type == "RuntimeError"


def test_runner_cancellation_marks_current_and_all_unattempted_cells() -> None:
    adapter = _Adapter({("E1_1", "reference"): "cancel"})
    result = OfflineComparisonRunner(adapter).run(
        (manifest := _manifest()),
        _inventory(manifest),
        cancel_event=Event(),
    )

    assert result.state is RunState.CANCELLED
    assert result.records[0].status is AttemptStatus.CANCELLED
    assert all(
        item.status is AttemptStatus.NOT_ATTEMPTED_CANCELLED for item in result.records[1:]
    )
    assert len(adapter.calls) == 1


def test_runner_rejects_common_pipeline_mismatch_before_execution() -> None:
    manifest = _manifest()
    adapter = _MismatchedCommonAdapter()

    with np.testing.assert_raises_regex(ValueError, "common pipeline differs"):
        OfflineComparisonRunner(adapter).run(manifest, _inventory(manifest))
    assert adapter.calls == []


def test_late_cancellation_never_publishes_or_caches_returned_output() -> None:
    manifest = _manifest()
    adapter = _LateCancellationAdapter()
    cache = BoundedAttemptCache(max_entries=8, max_bytes=4096)

    result = OfflineComparisonRunner(adapter, cache=cache).run(
        manifest,
        _inventory(manifest),
        cancel_event=Event(),
    )

    assert result.state is RunState.CANCELLED
    assert result.records[0].status is AttemptStatus.CANCELLED
    assert result.records[0].output is None
    assert all(
        record.status is AttemptStatus.NOT_ATTEMPTED_CANCELLED
        for record in result.records[1:]
    )
    assert cache.size == 0


def test_bounded_cache_evicts_least_recently_used_output() -> None:
    cache = BoundedAttemptCache(max_entries=2, max_bytes=80)
    first = AttemptOutput({"x": np.zeros(4, dtype=np.float64)})
    second = AttemptOutput({"x": np.ones(4, dtype=np.float64)})
    third = AttemptOutput({"x": np.full(4, 2.0, dtype=np.float64)})
    cache.put("a", first)
    cache.put("b", second)
    assert cache.get("a") is first
    cache.put("c", third)

    assert cache.get("b") is None
    assert cache.get("a") is first
    assert cache.get("c") is third
    assert cache.nbytes <= 80


def test_bundle_round_trips_complete_and_cancelled_results(tmp_path: Path) -> None:
    runner = OfflineComparisonRunner(_Adapter())
    manifest = _manifest()
    complete = runner.run(manifest, _inventory(manifest))
    complete_path = export_comparison_bundle(complete, tmp_path / "complete.imucmp")
    restored = load_comparison_bundle(complete_path)

    assert restored.manifest.manifest_sha256 == complete.manifest.manifest_sha256
    assert restored.state is RunState.COMPLETE
    assert len(restored.records) == 4
    assert np.array_equal(
        restored.records[0].output.arrays["external_angle_deg"],
        complete.records[0].output.arrays["external_angle_deg"],
    )
    inspection = inspect_comparison_bundle(complete_path)
    assert inspection.valid
    assert inspection.attempt_count == 4
    assert inspection.scientific_result_sha256 == comparison_result_identity_sha256(complete)
    with ZipFile(complete_path, "r") as archive:
        report = archive.read("comparison_report.txt").decode("utf-8")
    assert complete.manifest.run_id in report
    assert "not accuracy evidence" in report
    assert "Missing and failed attempts remain explicit" in report

    cancelled = OfflineComparisonRunner(_Adapter({("E1_1", "reference"): "cancel"})).run(
        manifest, _inventory(manifest)
    )
    cancelled_path = export_comparison_bundle(cancelled, tmp_path / "cancelled.imucmp")
    assert load_comparison_bundle(cancelled_path).state is RunState.CANCELLED


def test_bundle_rejects_changed_array_and_unregistered_members(tmp_path: Path) -> None:
    manifest = _manifest(trials=("E1_1",))
    result = OfflineComparisonRunner(_Adapter()).run(manifest, _inventory(manifest))
    original = export_comparison_bundle(result, tmp_path / "original.imucmp")
    changed = tmp_path / "changed.imucmp"
    with ZipFile(original, "r") as source, ZipFile(changed, "w", compression=ZIP_DEFLATED) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename.startswith("arrays/"):
                payload = payload[:-1] + bytes([payload[-1] ^ 1])
            target.writestr(info.filename, payload)
    inspection = inspect_comparison_bundle(changed)
    assert not inspection.valid
    assert "SHA-256" in inspection.message

    extra = tmp_path / "extra.imucmp"
    with ZipFile(original, "r") as source, ZipFile(extra, "w", compression=ZIP_DEFLATED) as target:
        for info in source.infolist():
            target.writestr(info.filename, source.read(info.filename))
        target.writestr("extra.txt", b"undeclared")
    assert not inspect_comparison_bundle(extra).valid

    changed_report = tmp_path / "changed-report.imucmp"
    with ZipFile(original, "r") as source, ZipFile(
        changed_report, "w", compression=ZIP_DEFLATED
    ) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "comparison_report.txt":
                payload += b"forged"
            target.writestr(info.filename, payload)
    inspection = inspect_comparison_bundle(changed_report)
    assert not inspection.valid
    assert "report" in inspection.message


def test_attempt_identity_changes_when_locked_source_identity_changes() -> None:
    first = _manifest(trials=("E1_1",))
    second = replace(first, sources=(EvidenceDigest("trial:E1_1", "9" * 64),))

    assert first.manifest_sha256 != second.manifest_sha256
    first_result = OfflineComparisonRunner(_Adapter()).run(first, _inventory(first))
    second_result = OfflineComparisonRunner(_Adapter()).run(second, _inventory(second))
    assert first_result.records[0].attempt.attempt_sha256 != second_result.records[0].attempt.attempt_sha256
