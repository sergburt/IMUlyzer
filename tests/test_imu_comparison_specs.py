from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import pytest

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
    assess_compatibility,
    generate_fixed_27_cell_configurations,
    preflight_manifest,
)


def _configuration(
    *,
    orientation: OrientationEstimator = OrientationEstimator.CAUSAL_VQF_6D,
    bias: GyroscopeBiasPolicy = GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS,
    static: StaticCalibrationSource = StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW,
    axis: FunctionalAxisSource = FunctionalAxisSource.SAME_TRIAL,
    reconstruction: ReconstructionMode = ReconstructionMode.ROBUST_SPATIAL,
    diagnostic_only: bool = False,
    static_evidence_sha256: str | None = None,
) -> AlgorithmConfiguration:
    axis_spec = FunctionalAxisSpec(axis)
    return AlgorithmConfiguration(
        orientation=orientation,
        bias_policy=bias,
        static_calibration=StaticCalibrationSpec(static, static_evidence_sha256),
        functional_axis=axis_spec,
        reconstruction=ReconstructionSpec(reconstruction, 0.2, 3.0),
        diagnostic_only=diagnostic_only,
    )


def _manifest(
    reference: AlgorithmConfiguration,
    comparators: tuple[AlgorithmConfiguration, ...],
    *,
    family: ComparisonFamily = ComparisonFamily.MATCHED_ORIENTATION,
) -> ComparisonManifest:
    return ComparisonManifest(
        family=family,
        mode=ComparisonMode.SCIENTIFIC_COMPARABLE,
        scope=AnalysisScope(ScopeKind.EXPLICIT_TRIALS, ("E1_2", "E1_1")),
        reference=reference,
        comparators=comparators,
        sources=(
            EvidenceDigest("trial:E1_2", "b" * 64),
            EvidenceDigest("trial:E1_1", "a" * 64),
        ),
        code_identity=EvidenceDigest("source_tree", "c" * 64),
    )


def test_configuration_is_immutable_and_has_deterministic_identity() -> None:
    first = _configuration()
    second = _configuration()

    assert first.configuration_sha256 == second.configuration_sha256
    assert first.configuration_id.startswith("IMUCFG-")
    with pytest.raises(FrozenInstanceError):
        first.tau_acc_s = 6.0  # type: ignore[misc]


def test_bias_and_negative_control_scientific_constraints_fail_closed() -> None:
    with pytest.raises(ValueError, match="only for OfflineVQF"):
        _configuration(bias=GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO)
    with pytest.raises(ValueError, match="diagnostic-only"):
        _configuration(orientation=OrientationEstimator.GYRO_ONLY)

    gyro = _configuration(
        orientation=OrientationEstimator.GYRO_ONLY,
        diagnostic_only=True,
    )
    assert gyro.diagnostic_only


def test_component_isolation_accepts_matched_orientation_and_rejects_compound_change() -> None:
    reference = _configuration()
    complementary = _configuration(orientation=OrientationEstimator.COMPLEMENTARY)
    accepted = assess_compatibility(
        reference,
        complementary,
        family=ComparisonFamily.MATCHED_ORIENTATION,
    )
    assert accepted.compatible
    assert accepted.changed_components == ("orientation",)

    compound = replace(
        complementary,
        static_calibration=StaticCalibrationSpec(
            StaticCalibrationSource.INVESTIGATOR_REVIEWED
        ),
    )
    rejected = assess_compatibility(
        reference,
        compound,
        family=ComparisonFamily.MATCHED_ORIENTATION,
    )
    assert not rejected.compatible
    assert "static_calibration" in rejected.changed_components

    exploratory = assess_compatibility(
        reference,
        compound,
        family=ComparisonFamily.COMPOUND_EXPLORATORY,
        mode=ComparisonMode.COMPOUND_EXPLORATORY,
    )
    assert exploratory.compatible
    assert "causal attribution is not supported" in exploratory.messages[0]


def test_offline_bias_policy_family_requires_offline_vqf_on_both_sides() -> None:
    external = _configuration(orientation=OrientationEstimator.OFFLINE_VQF)
    native = _configuration(
        orientation=OrientationEstimator.OFFLINE_VQF,
        bias=GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO,
    )
    assert assess_compatibility(
        external,
        native,
        family=ComparisonFamily.OFFLINE_VQF_BIAS_POLICY,
    ).compatible

    causal = _configuration()
    decision = assess_compatibility(
        causal,
        native,
        family=ComparisonFamily.OFFLINE_VQF_BIAS_POLICY,
    )
    assert not decision.compatible


def test_fixed_grid_is_exact_stable_and_labels_lambda_zero_equivalence() -> None:
    configurations = generate_fixed_27_cell_configurations(_configuration())

    assert len(configurations) == 27
    assert len({item.configuration_sha256 for item in configurations}) == 27
    assert configurations[0].grid_cell is not None
    assert configurations[0].grid_cell.cell_id == "tau-1.5__lambda-0__huber-1.5"
    assert configurations[-1].grid_cell is not None
    assert configurations[-1].grid_cell.cell_id == "tau-6__lambda-0.5__huber-6"
    inactive = [item.grid_cell for item in configurations if item.grid_cell.spatial_lambda == 0.0]
    assert len(inactive) == 9
    assert all(item.huber_is_structurally_inactive for item in inactive)
    assert len({item.structural_equivalence_key for item in inactive}) == 3


def test_fixed_grid_manifest_requires_exact_27_cells_and_identity_is_order_normalized() -> None:
    reference = _configuration()
    configurations = generate_fixed_27_cell_configurations(reference)
    manifest = _manifest(
        reference,
        configurations,
        family=ComparisonFamily.FIXED_PARAMETER_GRID,
    )

    assert manifest.run_id.startswith("IMUCMP-")
    assert manifest.scope.trial_ids == ("E1_1", "E1_2")
    assert tuple(item.name for item in manifest.sources) == ("trial:E1_1", "trial:E1_2")
    with pytest.raises(ValueError, match="complete rectangular grid"):
        _manifest(
            reference,
            configurations[:-1],
            family=ComparisonFamily.FIXED_PARAMETER_GRID,
        )


def test_preflight_requires_reviewed_static_receipts_and_rejects_axis_leakage() -> None:
    evidence_sha256 = "d" * 64
    reference = _configuration(
        static=StaticCalibrationSource.INVESTIGATOR_REVIEWED,
        static_evidence_sha256=evidence_sha256,
    )
    comparator = _configuration(
        orientation=OrientationEstimator.COMPLEMENTARY,
        static=StaticCalibrationSource.INVESTIGATOR_REVIEWED,
        static_evidence_sha256=evidence_sha256,
    )
    manifest = _manifest(reference, (comparator,))
    manifest = replace(
        manifest,
        sources=(*manifest.sources, EvidenceDigest("reviewed_static:campaign", evidence_sha256)),
    )
    not_ready = preflight_manifest(manifest, EvidenceInventory())
    assert not not_ready.ready
    assert [item.code for item in not_ready.issues].count("MISSING_REVIEWED_STATIC") == 2

    ready = preflight_manifest(
        manifest,
        EvidenceInventory(
            reviewed_static_receipts=(
                EvidenceDigest("E1_1", evidence_sha256),
                EvidenceDigest("E1_2", evidence_sha256),
            ),
            available_source_names=tuple(item.name for item in manifest.sources),
        ),
    )
    assert ready.ready
    assert ready.planned_attempt_count == 4

    shared_axis = FunctionalAxisSpec(
        FunctionalAxisSource.HELD_OUT_SESSION_SHARED,
        evidence_sha256="f" * 64,
        contributing_trial_ids=("E1_1",),
    )
    leaky_reference = replace(reference, functional_axis=shared_axis)
    leaky_comparator = replace(comparator, functional_axis=shared_axis)
    leaky = preflight_manifest(
        replace(
            _manifest(leaky_reference, (leaky_comparator,)),
            sources=(
                *_manifest(leaky_reference, (leaky_comparator,)).sources,
                EvidenceDigest("reviewed_static:campaign", evidence_sha256),
                EvidenceDigest("functional_axis:protected", "f" * 64),
            ),
        ),
        EvidenceInventory(
            reviewed_static_receipts=(
                EvidenceDigest("E1_1", evidence_sha256),
                EvidenceDigest("E1_2", evidence_sha256),
            ),
            available_source_names=(
                "trial:E1_1",
                "trial:E1_2",
                "reviewed_static:campaign",
                "functional_axis:protected",
            ),
        ),
    )
    assert not leaky.ready
    assert "FUNCTIONAL_AXIS_TARGET_LEAKAGE" in {item.code for item in leaky.issues}
