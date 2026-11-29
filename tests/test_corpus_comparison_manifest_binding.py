from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.estimation import corpus_comparison
from cervical_imu_lab.estimation.comparison_runner import OfflineComparisonRunner, RunState
from cervical_imu_lab.estimation.comparison_specs import (
    AlgorithmConfiguration,
    AnalysisScope,
    CommonPipelineSpec,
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
from cervical_imu_lab.estimation.corpus_comparison import ComparisonCommonConfig


def _manifest(adapter: CorpusWorkbenchAdapter) -> ComparisonManifest:
    common = CommonPipelineSpec()
    reference = AlgorithmConfiguration(
        orientation=OrientationEstimator.CAUSAL_VQF_6D,
        bias_policy=GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS,
        static_calibration=StaticCalibrationSpec(
            StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW
        ),
        functional_axis=FunctionalAxisSpec(FunctionalAxisSource.SAME_TRIAL),
        reconstruction=ReconstructionSpec(ReconstructionMode.ROBUST_SPATIAL, 0.2, 3.0),
    )
    comparator = replace(reference, orientation=OrientationEstimator.COMPLEMENTARY_6D)
    source_values = adapter.comparison_source_digests(("E1_1",))
    source_values["common_pipeline"] = common.common_pipeline_sha256
    return ComparisonManifest(
        family=ComparisonFamily.MATCHED_ORIENTATION,
        mode=ComparisonMode.SCIENTIFIC_COMPARABLE,
        scope=AnalysisScope(ScopeKind.CURRENT_TRIAL, ("E1_1",)),
        reference=reference,
        comparators=(comparator,),
        sources=tuple(
            EvidenceDigest(name, digest) for name, digest in sorted(source_values.items())
        ),
        code_identity=EvidenceDigest("comparison_code", adapter.comparison_code_identity()),
        common_pipeline=common,
    )


@pytest.fixture(scope="module")
def bound_adapter() -> tuple[CorpusWorkbenchAdapter, object, ComparisonManifest]:
    app_root = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(app_root.parent, app_root=app_root)
    manifest = _manifest(adapter)
    execution = adapter.comparison_execution_adapter(
        common=ComparisonCommonConfig.from_spec(manifest.common_pipeline)
    )
    return adapter, execution, manifest


@pytest.mark.parametrize(
    ("source_name", "message"),
    (
        ("trial:E1_1", "source CSV evidence differs"),
        ("common_pipeline", "common-pipeline source receipt differs"),
        ("manifest:trials.json", "corpus catalogue evidence differs"),
    ),
)
def test_real_execution_adapter_rejects_changed_locked_source_receipts(
    bound_adapter,
    source_name: str,
    message: str,
) -> None:
    _adapter, execution, manifest = bound_adapter
    changed_sources = tuple(
        EvidenceDigest(item.name, "0" * 64) if item.name == source_name else item
        for item in manifest.sources
    )
    changed = replace(manifest, sources=changed_sources)

    with pytest.raises(ValueError, match=message):
        execution.validate_manifest(changed)


def test_real_execution_adapter_accepts_the_exact_locked_receipts(bound_adapter) -> None:
    _adapter, execution, manifest = bound_adapter
    execution.validate_manifest(manifest)


def test_identical_orientation_stage_is_reused_across_reconstruction_ablation(
    bound_adapter,
    monkeypatch,
) -> None:
    adapter, _execution, matched = bound_adapter
    reference = matched.reference
    discrete = replace(
        reference,
        reconstruction=ReconstructionSpec(ReconstructionMode.DISCRETE_FIXED_LINK, 0.2, 3.0),
    )
    manifest = ComparisonManifest(
        family=ComparisonFamily.RECONSTRUCTION,
        mode=ComparisonMode.SCIENTIFIC_COMPARABLE,
        scope=matched.scope,
        reference=reference,
        comparators=(discrete,),
        sources=matched.sources,
        code_identity=matched.code_identity,
        common_pipeline=matched.common_pipeline,
    )
    execution = adapter.comparison_execution_adapter(
        common=ComparisonCommonConfig.from_spec(manifest.common_pipeline)
    )
    original = corpus_comparison.estimate_orientation_branch
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(corpus_comparison, "estimate_orientation_branch", counted)
    result = OfflineComparisonRunner(execution).run(
        manifest,
        EvidenceInventory(
            available_source_names=tuple(item.name for item in manifest.sources)
        ),
    )

    assert result.state is RunState.COMPLETE
    assert result.completed_count == 2
    assert calls == 1
