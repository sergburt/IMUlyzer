from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    AttemptRecord,
    AttemptStatus,
    ComparisonRunResult,
    RunState,
    build_attempts,
)
from cervical_imu_lab.estimation.comparison_specs import (
    AlgorithmConfiguration,
    AnalysisScope,
    ComparisonFamily,
    ComparisonManifest,
    ComparisonMode,
    EvidenceDigest,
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
from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace


def _configuration(
    orientation: OrientationEstimator,
    *,
    bias_policy: GyroscopeBiasPolicy = GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS,
    diagnostic_only: bool = False,
) -> AlgorithmConfiguration:
    return AlgorithmConfiguration(
        orientation=orientation,
        bias_policy=bias_policy,
        static_calibration=StaticCalibrationSpec(
            StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW
        ),
        functional_axis=FunctionalAxisSpec(FunctionalAxisSource.SAME_TRIAL),
        reconstruction=ReconstructionSpec(ReconstructionMode.ROBUST_SPATIAL, 0.2, 3.0),
        diagnostic_only=diagnostic_only,
    )


def _result(
    family: ComparisonFamily,
    reference: AlgorithmConfiguration,
    comparators: tuple[AlgorithmConfiguration, ...],
) -> ComparisonRunResult:
    manifest = ComparisonManifest(
        family=family,
        mode=ComparisonMode.SCIENTIFIC_COMPARABLE,
        scope=AnalysisScope(ScopeKind.CURRENT_TRIAL, ("E1_1",)),
        reference=reference,
        comparators=comparators,
        sources=(EvidenceDigest("trial:E1_1", "a" * 64),),
        code_identity=EvidenceDigest("source_tree", "b" * 64),
    )
    records = tuple(
        AttemptRecord(
            attempt,
            AttemptStatus.COMPLETED,
            0.01,
            AttemptOutput(
                {"placeholder": np.asarray([float(attempt.ordinal)])},
                {"trial_id": attempt.trial_id},
                valid_observation_count=1,
            ),
        )
        for attempt in build_attempts(manifest)
    )
    return ComparisonRunResult(manifest, RunState.COMPLETE, records, 0.1)


def _select_figure(workspace: ImuComparisonWorkspace, figure_id: str) -> None:
    index = workspace.figure_combo.findData(figure_id)
    assert index >= 0
    workspace.figure_combo.setCurrentIndex(index)


def test_figure_multiselect_exposes_only_scientifically_eligible_branches(qtbot) -> None:
    trial = TrialRecord("E1_1", "E1", "E-to-F", 1.0, 100.0)
    workspace = ImuComparisonWorkspace(adapter=object(), trials=(trial,))
    qtbot.addWidget(workspace)
    workspace.show()
    causal = _configuration(OrientationEstimator.CAUSAL_VQF_6D)
    offline = _configuration(OrientationEstimator.OFFLINE_VQF_6D)
    complementary = _configuration(OrientationEstimator.COMPLEMENTARY_6D)
    gyro = _configuration(OrientationEstimator.GYRO_ONLY, diagnostic_only=True)
    workspace._result = _result(  # noqa: SLF001 - direct immutable UI fixture
        ComparisonFamily.MATCHED_ORIENTATION,
        causal,
        (offline, complementary, gyro),
    )
    workspace._populate_figure_comparators()  # noqa: SLF001

    _select_figure(workspace, "IMU-C1")
    assert workspace.figure_comparator_combo.model().rowCount() == 3
    assert len(workspace._selected_figure_comparators()) == 3  # noqa: SLF001

    _select_figure(workspace, "IMU-C2")
    assert workspace.figure_comparator_combo.model().rowCount() == 1
    assert workspace._selected_figure_comparators() == (  # noqa: SLF001
        offline.configuration_sha256,
    )

    _select_figure(workspace, "IMU-C6")
    assert workspace.figure_comparator_combo.model().rowCount() == 1
    assert workspace._selected_figure_comparators() == (gyro.configuration_sha256,)  # noqa: SLF001

    _select_figure(workspace, "IMU-C7")
    assert workspace.figure_comparator_combo.model().rowCount() == 0
    assert not workspace.render_button.isEnabled()

    workspace.toggle_setup_button.click()
    assert workspace.toggle_setup_button.text() == "Show setup"
    assert workspace.comparison_splitter.sizes()[0] == 0
    workspace.toggle_setup_button.click()
    assert workspace.toggle_setup_button.text() == "Hide setup"
    assert workspace.comparison_splitter.sizes()[0] > 0


def test_offline_bias_figure_accepts_only_the_within_family_policy_branch(qtbot) -> None:
    trial = TrialRecord("E1_1", "E1", "E-to-F", 1.0, 100.0)
    workspace = ImuComparisonWorkspace(adapter=object(), trials=(trial,))
    qtbot.addWidget(workspace)
    external = _configuration(OrientationEstimator.OFFLINE_VQF_6D)
    native = _configuration(
        OrientationEstimator.OFFLINE_VQF_6D,
        bias_policy=GyroscopeBiasPolicy.NATIVE_RAW_GYRO,
    )
    workspace._result = _result(  # noqa: SLF001
        ComparisonFamily.OFFLINE_VQF_BIAS_POLICY,
        external,
        (native,),
    )
    workspace._populate_figure_comparators()  # noqa: SLF001

    _select_figure(workspace, "IMU-C7")
    assert workspace._selected_figure_comparators() == (native.configuration_sha256,)  # noqa: SLF001
    assert workspace.render_button.isEnabled()

    _select_figure(workspace, "IMU-C2")
    assert workspace.figure_comparator_combo.model().rowCount() == 0
    assert not workspace.render_button.isEnabled()
