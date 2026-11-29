"""Real recorded trial integration, with isolated in-memory and temporary state."""

from pathlib import Path
from threading import Event

import numpy as np
import pytest

from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.services import RunMode, RunRequest
from cervical_imu_lab.services.estimator_branches import iter_estimator_branches
from cervical_imu_lab.services.run_result_bundle import export_run_result_bundle, load_run_result_bundle


@pytest.fixture(scope="module")
def multibranch():
    app = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(app.parent, app_root=app)
    values = {spec.key: spec.default for spec in adapter.parameter_specs()}
    values.update(compute_uncertainty=False, preview_phase_samples=101)
    request = RunRequest(
        7001,
        RunMode.COMMITTED,
        values,
        ("E1_1",),
        "E1_1",
        context={
            "processing_estimators": {
                "selected": ["causal_vqf", "offline_vqf", "complementary", "gyro_only"],
                "primary": "causal_vqf",
            },
        },
    )
    result = adapter.compute(request, Event(), lambda *_: None)
    return adapter, result


def test_real_estimators_share_axes_and_keep_both_reconstructions(multibranch):
    adapter, result = multibranch
    branches = iter_estimator_branches(result)
    assert set(branches) == {"causal_vqf", "offline_vqf", "complementary", "gyro_only"}
    assert result.diagnostics["estimator_branches"]["failures"] == {}
    analyses = list(adapter._cache.values())
    assert len(analyses) == 4
    assert all(item.sagittal_calibration is analyses[0].sagittal_calibration for item in analyses)
    assert all(item.calibration is analyses[0].calibration for item in analyses)
    for branch in branches.values():
        assert branch.run_id == result.run_id
        assert branch.positions.shape == branch.arrays["baseline_positions_mm"].shape == (101, 8, 3)
        assert np.isfinite(branch.positions).all()
        assert not branch.diagnostics["orientation"].get("fallback_used", False)
        np.testing.assert_array_equal(
            branch.arrays["trial_functional_axes::E1_1"],
            branches["causal_vqf"].arrays["trial_functional_axes::E1_1"],
        )


def test_real_multibranch_bundle_roundtrip(multibranch, tmp_path):
    _, result = multibranch
    loaded = load_run_result_bundle(export_run_result_bundle(result, tmp_path / "run.zip"))
    original = iter_estimator_branches(result)
    for key, branch in iter_estimator_branches(loaded).items():
        np.testing.assert_array_equal(branch.positions, original[key].positions)
        np.testing.assert_array_equal(
            branch.arrays["baseline_positions_mm"], original[key].arrays["baseline_positions_mm"]
        )
        assert (
            branch.context["trial_processing_evidence"] == original[key].context["trial_processing_evidence"]
        )


def test_processing_keeps_discrete_and_robust_selectors(qapp, multibranch, tmp_path):
    from PySide6.QtGui import QFont, QFontDatabase

    from cervical_imu_lab.services import PlaybackClock
    from cervical_imu_lab.ui.style import workbench_stylesheet
    from cervical_imu_lab.ui.tabs import AlgorithmLabTab

    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    if font_path.exists():
        QFontDatabase.addApplicationFont(str(font_path))
        qapp.setFont(QFont("Segoe UI", 9))
    adapter, result = multibranch
    tab = AlgorithmLabTab(
        tuple(adapter.parameter_specs()), tuple(adapter.trial_records()), PlaybackClock(), adapter.repo_root
    )
    tab.set_result(result)
    tab.setStyleSheet(workbench_stylesheet())
    for branch in ("causal_vqf", "offline_vqf"):
        for reconstruction in ("discrete", "robust"):
            row = tab.trajectories.findData(f"branch:{branch}:{reconstruction}")
            assert row >= 0
            assert tab.trajectories.model().item(row).isEnabled()
    assert {"branch:causal_vqf:robust", "branch:causal_vqf:discrete"}.issubset(
        tab.trajectories.checked_data())
    video = tab.trajectories.model().item(tab.trajectories.findData("video:shared:tracked"))
    assert not video.isEnabled()  # No shared video registry is bound to this detached tab.
    assert "Automatic" in tab.axis_quality.text()
    tab.resize(1480, 900)
    tab.show()
    qapp.processEvents()
    image = tmp_path / "processing.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    assert tab.grab().save(str(image))
    print(f"Processing visual check: {image}")
    tab.close()


def test_methods_frozen_preparation_matches_real_parent_exactly(multibranch):
    import json
    from types import SimpleNamespace

    from cervical_imu_lab.estimation.comparison_specs import ComparisonFamily, EvidenceSnapshot
    from cervical_imu_lab.estimation.corpus_comparison import (
        ComparisonEvidenceResolver,
        CorpusComparisonExecutionAdapter,
    )
    from cervical_imu_lab.services.methods_study import StudyDraft, build_effective_study

    adapter, result = multibranch
    evidence = result.context["trial_processing_evidence"]
    snapshot = EvidenceSnapshot(
        "methods:parent_processing",
        json.dumps(
            {
                "schema": "methods_parent_processing.v1",
                "trials": evidence,
            }
        ),
    )
    executor = CorpusComparisonExecutionAdapter(
        repo_root=adapter.repo_root,
        entries=adapter._entries,
        geometry_provider=adapter.get_geometry_provider(),
        evidence=ComparisonEvidenceResolver(evidence_snapshots=(snapshot,)),
    )
    prepared = executor._prepare("E1_1")
    study = build_effective_study(StudyDraft(ComparisonFamily.FIXED_PARAMETER_GRID))
    parent = next(iter(adapter._cache.values()))
    for config in (study.baseline.configuration, study.variants[0].configuration):
        attempt = SimpleNamespace(trial_id="E1_1", configuration=config)
        calibration = executor._calibration(attempt, prepared)
        axes = executor._sagittal_calibration(attempt, prepared, calibration)
        assert calibration.static_start_index == parent.calibration.static_start_index
        assert calibration.static_stop_index == parent.calibration.static_stop_index
        np.testing.assert_array_equal(calibration.gyro_bias_rad_s, parent.calibration.gyro_bias_rad_s)
        np.testing.assert_array_equal(
            calibration.initial_quaternion_wxyz, parent.calibration.initial_quaternion_wxyz
        )
        np.testing.assert_array_equal(axes.axes_sensor_frame, parent.sagittal_calibration.axes_sensor_frame)


def test_real_processing_methods_reconstructed_tangents_and_quaternions_match(multibranch):
    import json
    from types import SimpleNamespace

    from cervical_imu_lab.estimation.comparison_specs import ComparisonFamily, EvidenceSnapshot
    from cervical_imu_lab.estimation.corpus_comparison import (
        ComparisonCommonConfig,
        ComparisonEvidenceResolver,
        CorpusComparisonExecutionAdapter,
    )
    from cervical_imu_lab.estimation.scientific_array_contract import validate_scientific_array_contract
    from cervical_imu_lab.services.methods_study import StudyDraft, build_effective_study

    adapter, result = multibranch
    snapshot = EvidenceSnapshot("methods:parent_processing", json.dumps({
        "schema": "methods_parent_processing.v1", "trials": result.context["trial_processing_evidence"],
    }))
    common = ComparisonCommonConfig(compute_uncertainty=False,
        reference_frame_mode={"C7 body-relative": "base_body_relative",
                              "C7 translated / gravity-aligned": "base_translated_gravity_aligned"}[
                                  result.parameters["reference_frame"]])
    executor = CorpusComparisonExecutionAdapter(
        repo_root=adapter.repo_root, entries=adapter._entries,
        geometry_provider=adapter.get_geometry_provider(),
        common=common, evidence=ComparisonEvidenceResolver(evidence_snapshots=(snapshot,)),
    )
    study = build_effective_study(StudyDraft(ComparisonFamily.RECONSTRUCTION,
        nominal_tau_acc_s=float(result.parameters["tau_acc_s"]),
        nominal_spatial_lambda=float(result.parameters["spatial_smoothness"]),
        nominal_huber_deg=float(result.parameters["robust_huber_deg"])), common_pipeline=common.to_spec())
    output = executor.execute(SimpleNamespace(trial_id="E1_1", configuration=study.baseline.configuration),
                              Event(), lambda *_: None)
    validate_scientific_array_contract(output.metadata, output.arrays)
    np.testing.assert_allclose(result.arrays["trial_phase_tangent_change_deg::E1_1"],
                               output.arrays["reconstructed_tangent_change_deg"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.positions, output.arrays["sensing_centre_position_mm"],
                               atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.arrays["orientation_quaternion_wxyz"],
                               output.arrays["orientation_quaternion_wxyz"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        np.linalg.norm(result.arrays["orientation_quaternion_wxyz"], axis=-1), 1, atol=1e-14)
    # This is a deliberately distinct diagnostic, not a second name for the
    # reconstructed quantity consumed by common local-tangent statistics.
    assert np.max(np.abs(output.arrays["functional_orientation_deg"] -
                         output.arrays["reconstructed_tangent_change_deg"])) > 0.1
