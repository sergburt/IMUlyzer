"""Pure Methods study design: one source for variants, summaries and manifests.

Unavailable evidence is represented by unavailable descriptors, never fabricated
configuration hashes. This module performs no I/O or numerical estimation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum

from cervical_imu_lab.estimation.comparison_specs import (
    GRID_HUBER_DEG,
    GRID_SPATIAL_LAMBDA,
    GRID_TAU_ACC_S,
    AlgorithmConfiguration,
    AnalysisScope,
    CommonPipelineSpec,
    ComparisonFamily,
    ComparisonManifest,
    ComparisonMode,
    EvidenceDigest,
    EvidenceSnapshot,
    FunctionalAxisSource,
    FunctionalAxisSpec,
    GyroscopeBiasPolicy,
    OrientationEstimator,
    ParameterGridCell,
    ReconstructionMode,
    ReconstructionSpec,
    StaticCalibrationSource,
    StaticCalibrationSpec,
    canonical_sha256,
    changed_components,
)


class SettingRole(StrEnum):
    SHARED = "Shared"
    VARYING = "Varies in this comparison"
    FIXED = "Fixed by this design"
    NOT_APPLICABLE = "Not applicable"


@dataclass(frozen=True, slots=True)
class StudyDraft:
    family: ComparisonFamily
    static_source: StaticCalibrationSource = StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW
    axis_source: FunctionalAxisSource = FunctionalAxisSource.SAME_TRIAL
    reconstruction_mode: ReconstructionMode = ReconstructionMode.ROBUST_SPATIAL
    selected_variant_ids: tuple[str, ...] | None = None
    grid_tau_acc_s: tuple[float, ...] = GRID_TAU_ACC_S
    grid_spatial_lambda: tuple[float, ...] = GRID_SPATIAL_LAMBDA
    grid_huber_deg: tuple[float, ...] = GRID_HUBER_DEG
    orientation_estimator: OrientationEstimator = OrientationEstimator.CAUSAL_VQF_6D
    nominal_tau_acc_s: float = 3.0
    nominal_spatial_lambda: float = 0.2
    nominal_huber_deg: float = 3.0

    def __post_init__(self) -> None:
        for name, enum in (
            ("family", ComparisonFamily),
            ("static_source", StaticCalibrationSource),
            ("axis_source", FunctionalAxisSource),
            ("reconstruction_mode", ReconstructionMode),
            ("orientation_estimator", OrientationEstimator),
        ):
            object.__setattr__(self, name, enum(getattr(self, name)))
        for name in ("grid_tau_acc_s", "grid_spatial_lambda", "grid_huber_deg"):
            values = tuple(sorted(set(getattr(self, name))))
            if not values:
                raise ValueError("Each parameter grid dimension requires at least one value")
            for value in values:
                ParameterGridCell(
                    value if name == "grid_tau_acc_s" else 3.0,
                    value if name == "grid_spatial_lambda" else 0.2,
                    value if name == "grid_huber_deg" else 3.0,
                )
            object.__setattr__(self, name, values)
        if len(self.grid_tau_acc_s) * len(self.grid_spatial_lambda) * len(self.grid_huber_deg) > 1000:
            raise ValueError("Parameter grid is limited to 1000 cells per study")
        ParameterGridCell(self.nominal_tau_acc_s, self.nominal_spatial_lambda, self.nominal_huber_deg)
        if (
            self.orientation_estimator
            not in {OrientationEstimator.CAUSAL_VQF_6D, OrientationEstimator.OFFLINE_VQF}
            and len(self.grid_tau_acc_s) != 1
        ):
            raise ValueError("tauAcc is not used by this estimator; keep one fixed placeholder value")
        if self.selected_variant_ids is not None:
            ids = tuple(str(item) for item in self.selected_variant_ids)
            if len(set(ids)) != len(ids):
                raise ValueError("Variant selections must not contain duplicate IDs")
            object.__setattr__(self, "selected_variant_ids", ids)


@dataclass(frozen=True, slots=True)
class StudyEvidence:
    reviewed_static: StaticCalibrationSpec | None = None
    shared_axis: FunctionalAxisSpec | None = None
    nominal_axis: FunctionalAxisSpec | None = None

    def __post_init__(self) -> None:
        for value, expected in (
            (self.reviewed_static, StaticCalibrationSource.INVESTIGATOR_REVIEWED),
            (self.shared_axis, FunctionalAxisSource.HELD_OUT_SESSION_SHARED),
            (self.nominal_axis, FunctionalAxisSource.DECLARED_NOMINAL),
        ):
            if value is not None and value.source is not expected:
                raise ValueError("Study evidence source does not match its declared role")


@dataclass(frozen=True, slots=True)
class SettingDescriptor:
    key: str
    label: str
    role: SettingRole
    value: str
    editable: bool = False


@dataclass(frozen=True, slots=True)
class VariantDescriptor:
    variant_id: str
    label: str
    role: str
    difference_components: tuple[str, ...]
    configuration: AlgorithmConfiguration | None
    unavailable_reasons: tuple[str, ...] = ()

    @property
    def available(self) -> bool:
        return self.configuration is not None and not self.unavailable_reasons


@dataclass(frozen=True, slots=True)
class EffectiveStudy:
    draft: StudyDraft
    mode: ComparisonMode
    baseline: VariantDescriptor
    variants: tuple[VariantDescriptor, ...]
    settings: tuple[SettingDescriptor, ...]
    common_pipeline: CommonPipelineSpec = field(default_factory=CommonPipelineSpec)

    @property
    def family(self) -> ComparisonFamily:
        return self.draft.family

    @property
    def selected_variants(self) -> tuple[VariantDescriptor, ...]:
        selection = self.draft.selected_variant_ids
        return tuple(row for row in self.variants if selection is None or row.variant_id in selection)

    @property
    def removed_variant_ids(self) -> tuple[str, ...]:
        available = {row.variant_id for row in self.variants}
        return tuple(item for item in (self.draft.selected_variant_ids or ()) if item not in available)

    def planned_attempt_count(self, trial_count: int) -> int:
        if isinstance(trial_count, bool) or not isinstance(trial_count, int) or trial_count < 0:
            raise ValueError("Trial count must be a non-negative integer")
        return trial_count * (1 + len(self.selected_variants))

    def build_manifest(
        self,
        scope: AnalysisScope,
        sources: tuple[EvidenceDigest, ...],
        code_identity: EvidenceDigest,
        *,
        evidence_snapshots: tuple[EvidenceSnapshot, ...] = (),
    ) -> ComparisonManifest:
        if self.removed_variant_ids:
            raise ValueError("Incompatible saved variant choices: " + ", ".join(self.removed_variant_ids))
        if not self.selected_variants:
            raise ValueError("Select at least one variant")
        if self.family is ComparisonFamily.FIXED_PARAMETER_GRID and len(self.selected_variants) != len(
            self.variants
        ):
            raise ValueError(
                f"Parameter study requires all {len(self.variants)} declared cells, not a subset"
            )
        unavailable = [row for row in (self.baseline, *self.selected_variants) if not row.available]
        if unavailable:
            raise ValueError(
                "; ".join(row.label + ": " + "; ".join(row.unavailable_reasons) for row in unavailable)
            )
        assert self.baseline.configuration is not None
        return ComparisonManifest(
            family=self.family,
            mode=self.mode,
            scope=scope,
            reference=self.baseline.configuration,
            comparators=tuple(
                row.configuration for row in self.selected_variants if row.configuration is not None
            ),
            sources=sources,
            code_identity=code_identity,
            common_pipeline=self.common_pipeline,
            **({"evidence_snapshots": evidence_snapshots} if evidence_snapshots else {}),
        )


def build_effective_study(
    draft: StudyDraft,
    evidence: StudyEvidence | None = None,
    common_pipeline: CommonPipelineSpec | None = None,
) -> EffectiveStudy:
    """Resolve the existing seven designs without executing or concealing prerequisites."""
    evidence = evidence or StudyEvidence()
    common_pipeline = common_pipeline or CommonPipelineSpec()
    family = draft.family
    static = draft.static_source
    axis = draft.axis_source
    reconstruction = draft.reconstruction_mode
    orientation = draft.orientation_estimator
    bias = GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS
    if family is ComparisonFamily.STATIC_CALIBRATION:
        static = StaticCalibrationSource.INVESTIGATOR_REVIEWED
    if family is ComparisonFamily.FUNCTIONAL_AXIS:
        axis = FunctionalAxisSource.HELD_OUT_SESSION_SHARED
    if family in {ComparisonFamily.RECONSTRUCTION, ComparisonFamily.FIXED_PARAMETER_GRID}:
        reconstruction = ReconstructionMode.ROBUST_SPATIAL
    if family is ComparisonFamily.OFFLINE_VQF_BIAS_POLICY:
        orientation = OrientationEstimator.OFFLINE_VQF

    def resolve(
        variant_id: str,
        label: str,
        differences: tuple[str, ...] = (),
        *,
        selected_static: StaticCalibrationSource = static,
        selected_axis: FunctionalAxisSource = axis,
        selected_reconstruction: ReconstructionMode = reconstruction,
        selected_orientation: OrientationEstimator = orientation,
        selected_bias: GyroscopeBiasPolicy = bias,
        grid_cell: ParameterGridCell | None = None,
    ) -> VariantDescriptor:
        reasons: list[str] = []
        static_spec = StaticCalibrationSpec(StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW)
        if selected_static is StaticCalibrationSource.INVESTIGATOR_REVIEWED:
            static_spec = evidence.reviewed_static
            if static_spec is None or static_spec.evidence_sha256 is None:
                reasons.append("Use session calibration reviews or import reviewed-static evidence")
        axis_spec: FunctionalAxisSpec | None
        if selected_axis is FunctionalAxisSource.HELD_OUT_SESSION_SHARED:
            axis_spec = evidence.shared_axis
            if axis_spec is None:
                reasons.append("Select a saved protected/shared-axis calibration or import evidence")
        elif selected_axis is FunctionalAxisSource.DECLARED_NOMINAL:
            axis_spec = evidence.nominal_axis or FunctionalAxisSpec(
                FunctionalAxisSource.DECLARED_NOMINAL,
                canonical_sha256(
                    {
                        "kind": "declared_nominal_functional_axis",
                        "axis": common_pipeline.nominal_sagittal_axis,
                        "reviewed": True,
                    }
                ),
            )
        else:
            axis_spec = FunctionalAxisSpec(FunctionalAxisSource.SAME_TRIAL)
        config = None
        if not reasons:
            assert static_spec is not None and axis_spec is not None
            config = AlgorithmConfiguration(
                orientation=selected_orientation,
                bias_policy=selected_bias,
                static_calibration=static_spec,
                functional_axis=axis_spec,
                reconstruction=ReconstructionSpec(
                    selected_reconstruction,
                    grid_cell.spatial_lambda if grid_cell else draft.nominal_spatial_lambda,
                    grid_cell.huber_threshold_deg if grid_cell else draft.nominal_huber_deg,
                ),
                tau_acc_s=grid_cell.tau_acc_s if grid_cell else draft.nominal_tau_acc_s,
                diagnostic_only=selected_orientation is OrientationEstimator.GYRO_ONLY,
                grid_cell=grid_cell,
            )
        return VariantDescriptor(
            variant_id,
            label,
            "Comparison baseline - not ground truth"
            if variant_id == "baseline"
            else (
                "Diagnostic negative control"
                if selected_orientation is OrientationEstimator.GYRO_ONLY
                else "Variant"
            ),
            differences,
            config,
            tuple(reasons),
        )

    baseline = resolve(
        "baseline",
        {
            OrientationEstimator.CAUSAL_VQF_6D: "Causal VQF",
            OrientationEstimator.OFFLINE_VQF: "OfflineVQF",
            OrientationEstimator.COMPLEMENTARY: "Complementary-filter estimator",
            OrientationEstimator.GYRO_ONLY: "Gyro-only — negative control",
        }[orientation],
    )
    if family is ComparisonFamily.MATCHED_ORIENTATION:
        variants = (
            resolve(
                "offline_vqf",
                "OfflineVQF",
                ("orientation",),
                selected_orientation=OrientationEstimator.OFFLINE_VQF,
            ),
            resolve(
                "complementary",
                "Complementary filter",
                ("orientation",),
                selected_orientation=OrientationEstimator.COMPLEMENTARY,
            ),
            resolve(
                "gyro_only",
                "Gyro-only - diagnostic negative control",
                ("orientation",),
                selected_orientation=OrientationEstimator.GYRO_ONLY,
            ),
        )
    elif family is ComparisonFamily.OFFLINE_VQF_BIAS_POLICY:
        variants = (
            resolve(
                "native_bias",
                "Native OfflineVQF bias handling",
                ("bias_policy",),
                selected_bias=GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO,
            ),
        )
    elif family is ComparisonFamily.STATIC_CALIBRATION:
        variants = (
            resolve(
                "automatic_window",
                "Automatic quiet window",
                ("static_calibration",),
                selected_static=StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW,
            ),
        )
    elif family is ComparisonFamily.FUNCTIONAL_AXIS:
        variants = (
            resolve(
                "same_trial_axis",
                "Same-trial functional axis",
                ("functional_axis",),
                selected_axis=FunctionalAxisSource.SAME_TRIAL,
            ),
            resolve(
                "nominal_axis",
                "Declared nominal axis",
                ("functional_axis",),
                selected_axis=FunctionalAxisSource.DECLARED_NOMINAL,
            ),
        )
    elif family is ComparisonFamily.RECONSTRUCTION:
        variants = (
            resolve(
                "discrete_reconstruction",
                "Discrete fixed-link",
                ("reconstruction",),
                selected_reconstruction=ReconstructionMode.DISCRETE_FIXED_LINK,
            ),
        )
    elif family is ComparisonFamily.FIXED_PARAMETER_GRID:
        variants = tuple(
            resolve(cell.cell_id, cell.cell_id, ("tau_acc_s", "reconstruction", "grid_cell"), grid_cell=cell)
            for tau in draft.grid_tau_acc_s
            for spatial in draft.grid_spatial_lambda
            for huber in draft.grid_huber_deg
            for cell in (ParameterGridCell(tau, spatial, huber),)
        )
    else:
        variants = (
            resolve(
                "compound",
                "Combined changes - no single-factor attribution",
                ("orientation", "bias_policy", "functional_axis", "reconstruction"),
                selected_orientation=OrientationEstimator.OFFLINE_VQF,
                selected_bias=GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO,
                selected_axis=FunctionalAxisSource.DECLARED_NOMINAL,
                selected_reconstruction=ReconstructionMode.DISCRETE_FIXED_LINK,
            ),
        )
    # When configurations are available use the actual component difference map,
    # including lambda-zero / centre-grid semantics and already-nominal compound drafts.
    if baseline.configuration is not None:
        variants = tuple(
            replace(row, difference_components=changed_components(baseline.configuration, row.configuration))
            if row.configuration is not None
            else row
            for row in variants
        )
    return EffectiveStudy(
        draft,
        ComparisonMode.COMPOUND_EXPLORATORY
        if family is ComparisonFamily.COMPOUND_EXPLORATORY
        else ComparisonMode.SCIENTIFIC_COMPARABLE,
        baseline,
        variants,
        _settings(draft, common_pipeline),
        common_pipeline,
    )


def _settings(draft: StudyDraft, common: CommonPipelineSpec) -> tuple[SettingDescriptor, ...]:
    family = draft.family
    static_role = SettingRole.VARYING if family is ComparisonFamily.STATIC_CALIBRATION else SettingRole.SHARED
    axis_role = (
        SettingRole.VARYING
        if family
        in {
            ComparisonFamily.FUNCTIONAL_AXIS,
            ComparisonFamily.COMPOUND_EXPLORATORY,
        }
        else SettingRole.SHARED
    )
    reconstruction_role = (
        SettingRole.FIXED
        if family is ComparisonFamily.FIXED_PARAMETER_GRID
        else SettingRole.VARYING
        if family in {ComparisonFamily.RECONSTRUCTION, ComparisonFamily.COMPOUND_EXPLORATORY}
        else SettingRole.SHARED
    )
    rows = [
        SettingDescriptor(
            "orientation",
            "Orientation method",
            SettingRole.VARYING
            if family
            in {
                ComparisonFamily.MATCHED_ORIENTATION,
                ComparisonFamily.COMPOUND_EXPLORATORY,
            }
            else SettingRole.FIXED,
            "Causal VQF vs OfflineVQF, complementary and diagnostic gyro-only"
            if family is ComparisonFamily.MATCHED_ORIENTATION
            else "Causal VQF vs OfflineVQF"
            if family is ComparisonFamily.COMPOUND_EXPLORATORY
            else "OfflineVQF"
            if family is ComparisonFamily.OFFLINE_VQF_BIAS_POLICY
            else {
                OrientationEstimator.CAUSAL_VQF_6D: "Causal VQF",
                OrientationEstimator.OFFLINE_VQF: "OfflineVQF",
                OrientationEstimator.COMPLEMENTARY: "Complementary-filter estimator",
                OrientationEstimator.GYRO_ONLY: "Gyro-only — negative control",
            }[draft.orientation_estimator]
            if family is ComparisonFamily.FIXED_PARAMETER_GRID
            else "Causal VQF",
        ),
        SettingDescriptor(
            "bias_policy",
            "Gyroscope bias handling",
            SettingRole.VARYING
            if family
            in {
                ComparisonFamily.OFFLINE_VQF_BIAS_POLICY,
                ComparisonFamily.COMPOUND_EXPLORATORY,
            }
            else SettingRole.FIXED,
            "External static prebias vs native OfflineVQF raw gyro"
            if family
            in {
                ComparisonFamily.OFFLINE_VQF_BIAS_POLICY,
                ComparisonFamily.COMPOUND_EXPLORATORY,
            }
            else "External static prebias",
        ),
        SettingDescriptor(
            "static_calibration",
            "Calibration window",
            static_role,
            "Reviewed vs automatic quiet window"
            if static_role is SettingRole.VARYING
            else draft.static_source.value,
            static_role is SettingRole.SHARED,
        ),
        SettingDescriptor(
            "functional_axis",
            "Functional axis",
            axis_role,
            "Protected/shared vs same-trial vs declared nominal"
            if family is ComparisonFamily.FUNCTIONAL_AXIS
            else f"Baseline: {draft.axis_source.value}; variant: declared_nominal"
            if family is ComparisonFamily.COMPOUND_EXPLORATORY
            else draft.axis_source.value,
            axis_role is SettingRole.SHARED,
        ),
        SettingDescriptor(
            "reconstruction",
            "Reconstruction",
            reconstruction_role,
            "Robust spatial"
            if family is ComparisonFamily.FIXED_PARAMETER_GRID
            else "Robust spatial vs discrete fixed-link"
            if family is ComparisonFamily.RECONSTRUCTION
            else f"Baseline: {draft.reconstruction_mode.value}; variant: discrete_fixed_link"
            if family is ComparisonFamily.COMPOUND_EXPLORATORY
            else draft.reconstruction_mode.value,
            reconstruction_role is SettingRole.SHARED,
        ),
        SettingDescriptor(
            "tau_acc_s",
            "VQF tauAcc",
            SettingRole.NOT_APPLICABLE
            if draft.orientation_estimator
            not in {OrientationEstimator.CAUSAL_VQF_6D, OrientationEstimator.OFFLINE_VQF}
            else SettingRole.VARYING
            if family is ComparisonFamily.FIXED_PARAMETER_GRID
            else SettingRole.FIXED,
            "Not used by selected estimator"
            if draft.orientation_estimator
            not in {OrientationEstimator.CAUSAL_VQF_6D, OrientationEstimator.OFFLINE_VQF}
            else f"{draft.grid_tau_acc_s} s"
            if family is ComparisonFamily.FIXED_PARAMETER_GRID
            else "3 s (VQF branches only; not applicable to complementary/gyro-only)",
        ),
    ]
    if family is ComparisonFamily.FIXED_PARAMETER_GRID:
        rows.extend((
            SettingDescriptor("spatial_lambda", "Spatial tangent smoothing (λ)", SettingRole.VARYING,
                              str(draft.grid_spatial_lambda)),
            SettingDescriptor("huber_deg", "Huber transition", SettingRole.VARYING,
                              f"{draft.grid_huber_deg} deg"),
        ))
    rows.extend(
        SettingDescriptor(key, key.replace("_", " ").capitalize(), SettingRole.SHARED, str(value))
        for key, value in common.to_dict().items()
    )
    return tuple(rows)
