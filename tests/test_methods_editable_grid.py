"""Editable Methods grid and exact parent preparation, using synthetic evidence only."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_analysis_workspace import source
from test_imu_comparison_dropdowns import _Adapter

from cervical_imu_lab.estimation import corpus_comparison
from cervical_imu_lab.estimation.comparison_specs import (
    AnalysisScope,
    ComparisonFamily,
    EvidenceDigest,
    EvidenceSnapshot,
    OrientationEstimator,
    ParameterGridCell,
    ScopeKind,
)
from cervical_imu_lab.estimation.corpus_comparison import (
    ComparisonEvidenceResolver,
    CorpusComparisonExecutionAdapter,
)
from cervical_imu_lab.persistence.comparison_bundle import _parse_manifest
from cervical_imu_lab.services import TrialRecord
from cervical_imu_lab.services.estimator_branches import pack_estimator_branches
from cervical_imu_lab.services.methods_study import StudyDraft, build_effective_study
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.methods_session import validate_methods_state
from cervical_imu_lab.ui.sensitivity_controls import SensitivityControls


def _study(**kwargs):
    return build_effective_study(
        StudyDraft(
            ComparisonFamily.FIXED_PARAMETER_GRID,
            grid_tau_acc_s=(2.0, 4.0),
            grid_spatial_lambda=(0.0, 0.35),
            grid_huber_deg=(2.0, 5.0),
            **kwargs,
        )
    )


def _manifest(study):
    return study.build_manifest(
        AnalysisScope(ScopeKind.CURRENT_TRIAL, ("E1_1",)),
        (EvidenceDigest("trial:E1_1", "a" * 64),),
        EvidenceDigest("code", "b" * 64),
    )


def test_custom_grid_cartesian_complete_stable_and_roundtrips():
    study = _study()
    assert len(study.variants) == 8
    assert study.planned_attempt_count(3) == 27  # Eight cells plus nominal, three trials.
    manifest = _manifest(study)
    assert _parse_manifest(manifest.to_dict()).manifest_sha256 == manifest.manifest_sha256
    assert manifest.comparators[0].grid_cell == ParameterGridCell(2.0, 0.0, 2.0)
    with pytest.raises(ValueError, match="complete rectangular"):
        replace(manifest, comparators=manifest.comparators[:-1])
    with pytest.raises(ValueError, match="all 8 declared"):
        _manifest(
            build_effective_study(replace(study.draft, selected_variant_ids=(study.variants[0].variant_id,)))
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"grid_tau_acc_s": ()},
        {"grid_tau_acc_s": (0.0,)},
        {"grid_spatial_lambda": (-0.2,)},
        {"grid_huber_deg": (float("nan"),)},
        {"grid_huber_deg": (float("inf"),)},
        {"grid_tau_acc_s": (True,)},
    ],
)
def test_invalid_grid_domain_rejected(kwargs):
    with pytest.raises(ValueError):
        StudyDraft(ComparisonFamily.FIXED_PARAMETER_GRID, **kwargs)


def test_duplicates_normalized_and_offline_grid_supported():
    draft = StudyDraft(ComparisonFamily.FIXED_PARAMETER_GRID, grid_spatial_lambda=(0.35, 0, 0.35))
    assert draft.grid_spatial_lambda == (0, 0.35)
    manifest = _manifest(_study(orientation_estimator=OrientationEstimator.OFFLINE_VQF))
    assert all(item.orientation is OrientationEstimator.OFFLINE_VQF for item in manifest.comparators)
    with pytest.raises(ValueError, match="tauAcc is not used"):
        _study(orientation_estimator=OrientationEstimator.GYRO_ONLY)


def test_custom_grid_joint_and_slice_render_same_evidence_without_vqf_tau_claim():
    from test_imu_comparison_figures import _result

    from cervical_imu_lab.estimation.comparison_figure_data import (
        adapt_comparison_run_result,
        build_comparison_figure_data,
    )
    from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure
    from cervical_imu_lab.services.sensitivity_views import apply_sensitivity_slice

    study = build_effective_study(
        StudyDraft(
            ComparisonFamily.FIXED_PARAMETER_GRID,
            orientation_estimator=OrientationEstimator.COMPLEMENTARY,
            grid_tau_acc_s=(3.0,),
            grid_spatial_lambda=(0.0, 0.35),
            grid_huber_deg=(2.0, 5.0),
        )
    )
    data = build_comparison_figure_data(adapt_comparison_run_result(_result(_manifest(study))), "IMU-C3")
    joint = render_comparison_figure(data)
    assert joint.rendered
    assert any("tauAcc not applicable" in axis.get_title() for axis in joint.figure.axes)
    sliced = apply_sensitivity_slice(data, {"vary": "spatial_lambda", "tau_acc_s": 3.0, "fixed_value": 5.0})
    assert sliced.table("interaction_cells") == data.table("interaction_cells")
    rendered = render_comparison_figure(sliced)
    assert rendered.rendered
    assert "τAcc not applicable" in rendered.figure._suptitle.get_text()
    assert len(sliced.table("sensitivity_slice").rows) == 2


def _evidence():
    return {
        "sensor_ids": ["S1", "S2"],
        "axes_sensor_frame": [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        "explained_variance": [0.94, 0.96],
        "axis_diagnostics": {"source": "automatic"},
        "nominal_axis": "Y",
        "calibration_window_s": [0.1, 0.4],
        "calibration_time_basis": "trial_relative",
        "calibration_thresholds": {
            "minimum_acc_norm_g": 0.8,
            "maximum_acc_norm_g": 1.2,
            "maximum_corrected_gyro_rms_deg_s": 4.0,
        },
        "source_sha256": "a" * 64,
    }


def test_parent_axes_reused_and_native_calibration_origin_preserved(monkeypatch):
    snapshot = EvidenceSnapshot(
        "methods:parent_processing",
        json.dumps(
            {
                "schema": "methods_parent_processing.v1",
                "trials": {"E1_1": _evidence()},
            }
        ),
    )
    executor = object.__new__(CorpusComparisonExecutionAdapter)
    executor.evidence = ComparisonEvidenceResolver(evidence_snapshots=(snapshot,))
    executor.common = corpus_comparison.ComparisonCommonConfig()
    prepared = SimpleNamespace(
        source_sha256="a" * 64,
        aligned=SimpleNamespace(
            sensor_ids=("S1", "S2"),
            time_s=np.linspace(7.25, 8.25, 101),
        ),
    )
    seen = []
    monkeypatch.setattr(
        corpus_comparison, "calibrate_static_window", lambda _aligned, config: seen.append(config)
    )
    monkeypatch.setattr(
        corpus_comparison,
        "estimate_functional_sagittal_axes",
        lambda *_args: pytest.fail("Frozen axes must never be refitted"),
    )
    for variant in _study().variants:
        attempt = SimpleNamespace(trial_id="E1_1", configuration=variant.configuration)
        executor._calibration(attempt, prepared)
        axes = executor._sagittal_calibration(attempt, prepared, None)
        np.testing.assert_array_equal(axes.axes_sensor_frame, _evidence()["axes_sensor_frame"])
    assert all(
        config.start_s == pytest.approx(7.35) and config.end_s == pytest.approx(7.65) for config in seen
    )
    assert all(config.maximum_corrected_gyro_rms_deg_s == 4.0 for config in seen)


def test_ui_only_sensitivity_custom_grid_state_and_dynamic_slices(qtbot):
    tab = ImuComparisonWorkspace(
        adapter=_Adapter(), trials=(TrialRecord("E1_1", "E1", "E-to-F", 1.0, 100.0),)
    )
    qtbot.addWidget(tab)
    assert tab.family_combo.count() == 1
    assert tab.family_combo.currentData() == ComparisonFamily.FIXED_PARAMETER_GRID
    for name, value in {
        "grid_tau_acc_s": "2,4",
        "grid_spatial_lambda": "0,.35",
        "grid_huber_deg": "2,5",
    }.items():
        tab.grid_inputs[name].setText(value)
    tab._refresh_family_choices()
    assert "8 cells" in tab.grid_summary.text()
    tab._lock_manifest()
    assert len(tab._manifest.comparators) == 8
    state = tab.capture_methods_state()
    validate_methods_state(state)
    tab.grid_inputs["grid_huber_deg"].setText("3")
    tab.restore_methods_state(state)
    assert tab.grid_inputs["grid_huber_deg"].text() == "2,5"
    controls = SensitivityControls()
    qtbot.addWidget(controls)
    controls.set_grid(_manifest(_study()).comparators)
    controls.set_selection({"vary": "spatial_lambda", "tau_acc_s": 4.0, "fixed_value": 5.0})
    assert controls.selection() == {"vary": "spatial_lambda", "tau_acc_s": 4.0, "fixed_value": 5.0}
    assert controls.tau.count() == 2
    tab.shutdown()


def test_branch_binding_uses_parent_nominal_and_shared_cohort(qtbot):
    base = source.__wrapped__()
    evidence = {trial: _evidence() for trial in base.trial_series}
    base = replace(
        base,
        source_hashes={trial: "a" * 64 for trial in base.trial_series},
        context={"trial_processing_evidence": evidence},
        parameters={"tau_acc_s": 2.0, "spatial_smoothness": 0.35, "robust_huber_deg": 5.0},
    )
    run = pack_estimator_branches("causal_vqf", {"causal_vqf": base, "offline_vqf": base})
    tab = ImuComparisonWorkspace(
        adapter=_Adapter(),
        trials=tuple(TrialRecord(t, "E1", "E-to-F", 1.0, 100.0) for t in base.trial_series),
    )
    qtbot.addWidget(tab)
    tab._session_context_provider = lambda: {"analysis_cohort_trial_ids": ("E1_2", "E1_3")}
    tab._parent_source_provider = lambda: run
    tab.bind_parent_run(lambda: EvidenceDigest(run.run_id, "c" * 64))
    first = tab.current_parent_run()
    assert tab._selected_trial_ids() == ("E1_2", "E1_3")
    tab.target_branch_combo.setCurrentIndex(tab.target_branch_combo.findData("offline_vqf"))
    assert tab.current_parent_run() != first
    assert tab.current_parent_run().name.endswith("::offline_vqf")
    study = tab._effective_study()
    assert study.baseline.configuration.orientation is OrientationEstimator.OFFLINE_VQF
    assert study.baseline.configuration.tau_acc_s == 2.0
    assert study.baseline.configuration.reconstruction.spatial_lambda == 0.35
    tab._lock_manifest()
    assert tab._manifest is not None, tab.preflight_label.text()
    snapshot = next(
        item for item in tab._manifest.evidence_snapshots if item.name == "methods:parent_processing"
    )
    assert set(json.loads(snapshot.canonical_json)["trials"]) == {"E1_2", "E1_3"}
    tab.shutdown()


def test_nondefault_parent_frame_and_non_vqf_tau_are_explicit(qtbot):
    base = source.__wrapped__()
    evidence = {trial: _evidence() for trial in base.trial_series}
    base = replace(
        base,
        source_hashes={trial: "a" * 64 for trial in base.trial_series},
        context={"trial_processing_evidence": evidence},
        parameters={
            "reference_frame": "C7 translated / gravity-aligned",
            "geometry_reference": "trial end",
            "reverse_sensor_assignment": True,
        },
    )
    run = pack_estimator_branches("complementary", {"complementary": base})
    tab = ImuComparisonWorkspace(
        adapter=_Adapter(),
        trials=tuple(TrialRecord(t, "E1", "E-to-F", 1.0, 100.0) for t in base.trial_series),
    )
    qtbot.addWidget(tab)
    tab._parent_source_provider = lambda: run
    tab.bind_parent_run(lambda: EvidenceDigest(run.run_id, "c" * 64))
    study = tab._effective_study()
    assert study.common_pipeline.reference_frame_mode == "base_translated_gravity_aligned"
    assert study.common_pipeline.reference_sample_policy == "trial_end"
    assert study.common_pipeline.reverse_sensor_assignment
    assert study.baseline.label == "Complementary-filter estimator"
    assert not tab.grid_inputs["grid_tau_acc_s"].isEnabled()
    assert "not applicable" in tab.grid_labels["grid_tau_acc_s"].text()
    assert len({item.configuration.tau_acc_s for item in study.variants}) == 1
    assert len(study.variants) == 9
    assert (
        next(item for item in study.settings if item.key == "tau_acc_s").value
        == "Not used by selected estimator"
    )
    tab.shutdown()


def test_real_trial_parent_window_and_axes_reproduce_exact_processing_preparation(qtbot):
    """Read-only E1_1 numerical regression; never opens or writes a Session library."""
    from pathlib import Path
    from threading import Event

    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
    from cervical_imu_lab.services import RunMode, RunRequest

    app = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(app.parent, app_root=app)
    values = {item.key: item.default for item in adapter.parameter_specs()}
    values.update(compute_uncertainty=False, run_smoothing_sweep=False)
    request = RunRequest(1, RunMode.COMMITTED, values, ("E1_1",), "E1_1")
    parent = adapter.compute(request, Event(), lambda *_: None)
    config = adapter._analysis_config("E1_1", request, values)
    original = adapter._analysis("E1_1", config, geometry_provider=adapter.get_geometry_provider())
    assert original.aligned_imu.time_s[0] != 0
    tab = ImuComparisonWorkspace(adapter=adapter, trials=adapter.trial_records())
    qtbot.addWidget(tab)
    tab._parent_source_provider = lambda: parent
    tab.bind_parent_run(lambda: EvidenceDigest(parent.run_id, "c" * 64))
    for key, value in {"grid_tau_acc_s": "3", "grid_spatial_lambda": ".2", "grid_huber_deg": "3"}.items():
        tab.grid_inputs[key].setText(value)
    tab._lock_manifest()
    assert tab._manifest is not None, tab.preflight_label.text()
    manifest = tab._manifest
    execution = adapter.comparison_execution_adapter(
        evidence=ComparisonEvidenceResolver(evidence_snapshots=manifest.evidence_snapshots),
        common=corpus_comparison.ComparisonCommonConfig.from_spec(manifest.common_pipeline),
    )
    execution.validate_manifest(manifest)
    prepared = execution._prepare("E1_1")
    attempt = SimpleNamespace(trial_id="E1_1", configuration=manifest.reference)
    calibration = execution._calibration(attempt, prepared)
    assert (calibration.static_start_index, calibration.static_stop_index) == (
        original.calibration.static_start_index,
        original.calibration.static_stop_index,
    )
    np.testing.assert_array_equal(calibration.gyro_bias_rad_s, original.calibration.gyro_bias_rad_s)
    axes = execution._sagittal_calibration(attempt, prepared, calibration)
    np.testing.assert_array_equal(axes.axes_sensor_frame, original.sagittal_calibration.axes_sensor_frame)
    orientation = corpus_comparison.estimate_orientation_branch(
        prepared.aligned, calibration, execution._orientation_config(attempt)
    )
    np.testing.assert_allclose(
        orientation.quaternion_wxyz, original.orientation.quaternion_wxyz, atol=1e-12, rtol=0
    )
    tab.shutdown()


def test_legacy_smoothing_tab_index_restores_without_removed_widget(qtbot, tmp_path):
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.session_bindings import capture_workspace, restore_workspace
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "isolated-library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    window.sessions.can_close = lambda: True
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    state = capture_workspace(window, snapshot)
    state["domain"]["consolidated_views"]["methods_view"] = 2
    restore_workspace(window, state, snapshot)
    assert window.methods_workspace.views.currentIndex() == 1
    assert not hasattr(window.methods_workspace, "legacy_sweeps")
    window.close()
