from dataclasses import replace
from itertools import product

import pytest

from cervical_imu_lab.estimation.comparison_specs import (
    AlgorithmConfiguration,
    AnalysisScope,
    AxisTrialEvidence,
    ComparisonFamily,
    ComparisonMode,
    EvidenceDigest,
    EvidenceInventory,
    EvidenceSnapshot,
    FunctionalAxisSource,
    FunctionalAxisSpec,
    GyroscopeBiasPolicy,
    OrientationEstimator,
    ReconstructionMode,
    ReconstructionSpec,
    ScopeKind,
    StaticCalibrationSource,
    StaticCalibrationSpec,
    canonical_sha256,
    generate_fixed_27_cell_configurations,
    preflight_manifest,
)
from cervical_imu_lab.services.methods_study import (
    SettingRole,
    StudyDraft,
    StudyEvidence,
    build_effective_study,
)

STATIC = StaticCalibrationSpec(StaticCalibrationSource.INVESTIGATOR_REVIEWED, "a" * 64)
SHARED = FunctionalAxisSpec(FunctionalAxisSource.HELD_OUT_SESSION_SHARED, "b" * 64, ("training",))
NOMINAL = FunctionalAxisSpec(
    FunctionalAxisSource.DECLARED_NOMINAL,
    canonical_sha256(
        {"kind": "declared_nominal_functional_axis", "axis": "Y", "reviewed": True},
    ),
)
EVIDENCE = StudyEvidence(STATIC, SHARED, NOMINAL)


def _legacy_configurations(draft):
    """Independent frozen transcription of the pre-redesign family builder."""
    base = AlgorithmConfiguration(
        OrientationEstimator.CAUSAL_VQF_6D,
        GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS,
        STATIC
        if draft.static_source is StaticCalibrationSource.INVESTIGATOR_REVIEWED
        else StaticCalibrationSpec(StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW),
        {
            FunctionalAxisSource.HELD_OUT_SESSION_SHARED: SHARED,
            FunctionalAxisSource.SAME_TRIAL: FunctionalAxisSpec(FunctionalAxisSource.SAME_TRIAL),
            FunctionalAxisSource.DECLARED_NOMINAL: NOMINAL,
        }[draft.axis_source],
        ReconstructionSpec(draft.reconstruction_mode, 0.2, 3.0),
        tau_acc_s=3.0,
    )
    family = draft.family
    if family is ComparisonFamily.MATCHED_ORIENTATION:
        return base, (
            replace(base, orientation=OrientationEstimator.OFFLINE_VQF),
            replace(base, orientation=OrientationEstimator.COMPLEMENTARY),
            replace(base, orientation=OrientationEstimator.GYRO_ONLY, diagnostic_only=True),
        )
    if family is ComparisonFamily.OFFLINE_VQF_BIAS_POLICY:
        ref = replace(base, orientation=OrientationEstimator.OFFLINE_VQF)
        return ref, (replace(ref, bias_policy=GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO),)
    if family is ComparisonFamily.STATIC_CALIBRATION:
        ref = replace(base, static_calibration=STATIC)
        return ref, (
            replace(
                ref, static_calibration=StaticCalibrationSpec(StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW)
            ),
        )
    if family is ComparisonFamily.FUNCTIONAL_AXIS:
        ref = replace(base, functional_axis=SHARED)
        return ref, (
            replace(ref, functional_axis=FunctionalAxisSpec(FunctionalAxisSource.SAME_TRIAL)),
            replace(ref, functional_axis=NOMINAL),
        )
    if family is ComparisonFamily.RECONSTRUCTION:
        ref = replace(base, reconstruction=ReconstructionSpec(ReconstructionMode.ROBUST_SPATIAL, 0.2, 3.0))
        return ref, (
            replace(ref, reconstruction=ReconstructionSpec(ReconstructionMode.DISCRETE_FIXED_LINK, 0.2, 3.0)),
        )
    if family is ComparisonFamily.FIXED_PARAMETER_GRID:
        ref = replace(base, reconstruction=ReconstructionSpec(ReconstructionMode.ROBUST_SPATIAL, 0.2, 3.0))
        return ref, generate_fixed_27_cell_configurations(ref)
    return base, (
        replace(
            base,
            orientation=OrientationEstimator.OFFLINE_VQF,
            bias_policy=GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO,
            functional_axis=NOMINAL,
            reconstruction=ReconstructionSpec(ReconstructionMode.DISCRETE_FIXED_LINK, 0.2, 3.0),
        ),
    )


@pytest.mark.parametrize(
    "family,static,axis,reconstruction",
    product(
        list(ComparisonFamily),
        list(StaticCalibrationSource),
        list(FunctionalAxisSource),
        list(ReconstructionMode),
    ),
)
def test_all_seven_families_exact_legacy_configuration_equivalence(family, static, axis, reconstruction):
    draft = StudyDraft(family, static, axis, reconstruction)
    study = build_effective_study(draft, EVIDENCE)
    reference, variants = _legacy_configurations(draft)
    assert study.baseline.configuration == reference
    assert tuple(row.configuration for row in study.variants) == variants
    assert study.baseline.configuration.configuration_sha256 == reference.configuration_sha256
    assert study.mode is (
        ComparisonMode.COMPOUND_EXPLORATORY
        if family is ComparisonFamily.COMPOUND_EXPLORATORY
        else ComparisonMode.SCIENTIFIC_COMPARABLE
    )


@pytest.mark.parametrize(
    "family,key",
    [
        (ComparisonFamily.STATIC_CALIBRATION, "static_calibration"),
        (ComparisonFamily.FUNCTIONAL_AXIS, "functional_axis"),
        (ComparisonFamily.RECONSTRUCTION, "reconstruction"),
        (ComparisonFamily.FIXED_PARAMETER_GRID, "reconstruction"),
    ],
)
def test_family_overrides_are_not_ignored_editable_controls(family, key):
    study = build_effective_study(StudyDraft(family), EVIDENCE)
    setting = next(row for row in study.settings if row.key == key)
    assert not setting.editable
    assert setting.role in {SettingRole.VARYING, SettingRole.FIXED}


@pytest.mark.parametrize(
    "family,count",
    [
        (family, count)
        for family, count in zip(
            ComparisonFamily,
            (3, 1, 1, 2, 1, 27, 1),
            strict=True,
        )
    ],
)
def test_missing_evidence_never_removes_intended_variants(family, count):
    study = build_effective_study(
        StudyDraft(
            family,
            StaticCalibrationSource.INVESTIGATOR_REVIEWED,
            FunctionalAxisSource.HELD_OUT_SESSION_SHARED,
        )
    )
    assert len(study.variants) == count
    assert not study.baseline.available
    assert study.baseline.configuration is None
    assert study.baseline.unavailable_reasons
    assert all(row.configuration is None for row in study.variants if row.unavailable_reasons)


def _manifest(study):
    return study.build_manifest(
        AnalysisScope(ScopeKind.EXPLICIT_TRIALS, ("trial1",)),
        (EvidenceDigest("trial:trial1", "c" * 64),),
        EvidenceDigest("code", "d" * 64),
    )


def test_grid_includes_separate_baseline_and_exact_27_order():
    study = build_effective_study(StudyDraft(ComparisonFamily.FIXED_PARAMETER_GRID))
    manifest = _manifest(study)
    readiness = preflight_manifest(manifest, EvidenceInventory(available_source_names=("trial:trial1",)))
    assert readiness.planned_attempt_count == study.planned_attempt_count(1) == 28
    assert study.planned_attempt_count(3) == 84
    assert len({row.variant_id for row in study.variants}) == 27
    centre = next(
        row.configuration for row in study.variants if row.variant_id == "tau-3__lambda-0.2__huber-3"
    )
    assert centre != study.baseline.configuration
    assert replace(centre, grid_cell=None) == study.baseline.configuration
    subset = build_effective_study(replace(study.draft, selected_variant_ids=(study.variants[0].variant_id,)))
    with pytest.raises(ValueError, match="all 27 declared cells"):
        _manifest(subset)


def test_stable_variant_selection_survives_effective_common_change():
    draft = StudyDraft(ComparisonFamily.MATCHED_ORIENTATION, selected_variant_ids=("offline_vqf",))
    before = build_effective_study(draft)
    after = build_effective_study(replace(draft, reconstruction_mode=ReconstructionMode.DISCRETE_FIXED_LINK))
    assert [row.variant_id for row in before.selected_variants] == [
        row.variant_id for row in after.selected_variants
    ]
    assert before.selected_variants[0].configuration != after.selected_variants[0].configuration
    assert len(_manifest(after).comparators) == 1


def test_unknown_and_empty_choices_are_not_silently_reselected():
    for ids, match in (((), "at least one"), (("unknown",), "Incompatible")):
        study = build_effective_study(
            StudyDraft(ComparisonFamily.MATCHED_ORIENTATION, selected_variant_ids=ids)
        )
        assert not study.selected_variants
        with pytest.raises(ValueError, match=match):
            _manifest(study)


def test_unavailable_baseline_blocks_even_if_automatic_variant_is_available():
    study = build_effective_study(StudyDraft(ComparisonFamily.STATIC_CALIBRATION))
    assert not study.baseline.available
    assert study.variants[0].available
    with pytest.raises(ValueError, match="calibration reviews"):
        _manifest(study)


def test_no_estimator_or_io_dependencies_and_common_details_are_complete():
    # The pure constructor works with no application, adapter, file path or QApplication.
    study = build_effective_study(StudyDraft(ComparisonFamily.MATCHED_ORIENTATION))
    settings = {row.key: row for row in study.settings}
    assert set(study.common_pipeline.to_dict()) <= set(settings)
    assert settings["missingness_policy"].value == "whole_chain_validity_no_gap_interpolation"
    assert settings["phase_normalization"].value == "chronological_linear_101_point_grid_gap_preserving"
    assert study.variants[-1].configuration.diagnostic_only


def test_typed_evidence_objects_are_preserved_not_flattened():
    study = build_effective_study(
        StudyDraft(
            ComparisonFamily.MATCHED_ORIENTATION,
            StaticCalibrationSource.INVESTIGATOR_REVIEWED,
            FunctionalAxisSource.HELD_OUT_SESSION_SHARED,
        ),
        EVIDENCE,
    )
    for row in (study.baseline, *study.variants):
        assert row.configuration.static_calibration is STATIC
        assert row.configuration.functional_axis is SHARED


def test_duplicate_selections_and_wrong_evidence_roles_are_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        StudyDraft(ComparisonFamily.MATCHED_ORIENTATION, selected_variant_ids=("offline_vqf", "offline_vqf"))
    with pytest.raises(ValueError, match="role"):
        StudyEvidence(shared_axis=NOMINAL)


def test_versioned_per_trial_axis_mapping_and_snapshot_are_preserved():
    import json

    snapshot = EvidenceSnapshot("axis_mapping", json.dumps({"schema": "fixture.axis_mapping.v1"}))
    assignment = AxisTrialEvidence("trial1", SHARED.evidence_sha256, SHARED.contributing_trial_ids)
    mapped_axis = replace(SHARED, evidence_sha256=snapshot.sha256, trial_evidence=(assignment,))
    study = build_effective_study(
        StudyDraft(ComparisonFamily.FUNCTIONAL_AXIS), StudyEvidence(shared_axis=mapped_axis)
    )
    manifest = study.build_manifest(
        AnalysisScope(ScopeKind.EXPLICIT_TRIALS, ("trial1",)),
        (EvidenceDigest("trial:trial1", "c" * 64), EvidenceDigest("axis_mapping", snapshot.sha256)),
        EvidenceDigest("code", "d" * 64),
        evidence_snapshots=(snapshot,),
    )
    assert manifest.reference.functional_axis is mapped_axis
    assert manifest.reference.functional_axis.trial_evidence == (assignment,)
    assert manifest.evidence_snapshots == (snapshot,)


def test_optional_extensions_do_not_change_legacy_payload_or_hash():
    study = build_effective_study(StudyDraft(ComparisonFamily.MATCHED_ORIENTATION))
    manifest = _manifest(study)
    assert "evidence_snapshots" not in manifest.to_dict()
    config = manifest.reference.to_dict()
    assert "trial_evidence" not in config["functional_axis"]
    legacy_axis = {
        "source": "same_trial",
        "evidence_sha256": None,
        "contributing_trial_ids": [],
    }
    assert config["functional_axis"] == legacy_axis
    legacy_payload = manifest.to_dict(include_identity=False)
    assert canonical_sha256(legacy_payload) == manifest.manifest_sha256
    assert replace(manifest, evidence_snapshots=()).manifest_sha256 == manifest.manifest_sha256
