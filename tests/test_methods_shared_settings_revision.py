"""Shared RUN preparation and presentation agree without touching saved sessions."""

import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from test_analysis_workspace import source
from test_imu_comparison_dropdowns import _Adapter
from test_methods_editable_grid import _evidence
from test_processing_geometry import mapping_provider

from cervical_imu_lab.calibration import StaticCalibrationConfig, calibrate_static_window
from cervical_imu_lab.calibration_thresholds import CalibrationThresholds
from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.estimation import corpus_comparison
from cervical_imu_lab.estimation.comparison_specs import ComparisonFamily, EvidenceDigest, EvidenceSnapshot
from cervical_imu_lab.estimation.corpus_comparison import (
    ComparisonCommonConfig,
    ComparisonEvidenceResolver,
    CorpusComparisonExecutionAdapter,
)
from cervical_imu_lab.services import TrialRecord
from cervical_imu_lab.services.estimator_branches import pack_estimator_branches
from cervical_imu_lab.services.methods_study import StudyDraft, build_effective_study
from cervical_imu_lab.services.processing_geometry import capture_geometry
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace


def test_mixed_manual_and_data_default_windows_reuse_exact_samples_and_thresholds(tmp_path):
    prepared, originals, evidence = {}, {}, {}
    for trial, origin, manual, threshold in (("E1_1", 7.23, True, 2.0), ("E1_2", 12.53, False, 3.0)):
        times = origin + np.arange(101) / 100
        aligned = SimpleNamespace(
            time_s=times,
            sensor_ids=("S1", "S2"),
            sampling_hz=100.0,
            acceleration_m_s2=np.tile([0.0, 0.0, 9.80665], (101, 2, 1)),
            angular_velocity_rad_s=np.tile([0.001, 0.002, 0.003], (101, 2, 1)),
            valid_mask=np.ones((101, 2), dtype=bool),
        )
        limits = CalibrationThresholds(0.8, 1.2, threshold)
        config = StaticCalibrationConfig(
            window_s=0.5,
            start_s=times[20] if manual else None,
            end_s=times[65] if manual else None,
            **limits.to_dict(),
        )
        calibration = calibrate_static_window(aligned, config)
        axes = SimpleNamespace(
            sensor_ids=aligned.sensor_ids,
            axes_sensor_frame=np.tile([0.0, 1.0, 0.0], (2, 1)),
            explained_variance=np.ones(2),
            nominal_axis="Y",
            diagnostics={},
        )
        analysis = SimpleNamespace(
            calibration=calibration,
            aligned_imu=aligned,
            sagittal_calibration=axes,
            recording=SimpleNamespace(source_sha256="a" * 64),
        )
        evidence[trial] = CorpusWorkbenchAdapter._processing_evidence(
            analysis, SimpleNamespace(calibration_thresholds=limits)
        )
        originals[trial] = calibration
        prepared[trial] = SimpleNamespace(aligned=aligned, source_sha256="a" * 64)
    resolver = ComparisonEvidenceResolver(
        evidence_snapshots=(
            EvidenceSnapshot(
                "methods:parent_processing",
                json.dumps({"schema": "methods_parent_processing.v1", "trials": evidence}),
            ),
        )
    )
    executor = CorpusComparisonExecutionAdapter(
        repo_root=tmp_path, entries={}, geometry_provider=object(), evidence=resolver,
        common=ComparisonCommonConfig(automatic_static_window_s=0.9),
    )
    study = build_effective_study(
        StudyDraft(
            ComparisonFamily.FIXED_PARAMETER_GRID,
            grid_tau_acc_s=(2.0, 3.0),
            grid_spatial_lambda=(0.0, 0.2),
            grid_huber_deg=(2.0, 3.0),
        )
    )
    for trial in prepared:
        for variant in (study.baseline, *study.variants):
            actual = executor._calibration(
                SimpleNamespace(trial_id=trial, configuration=variant.configuration), prepared[trial]
            )
            expected = originals[trial]
            assert (actual.static_start_index, actual.static_stop_index) == (
                expected.static_start_index,
                expected.static_stop_index,
            )
            np.testing.assert_array_equal(actual.gyro_bias_rad_s, expected.gyro_bias_rad_s)
            np.testing.assert_array_equal(actual.initial_quaternion_wxyz, expected.initial_quaternion_wxyz)
            assert actual.diagnostics["acceptance_thresholds"] == evidence[trial]["calibration_thresholds"]
    assert originals["E1_1"].diagnostics["selection_mode"] == "reviewed_explicit"
    assert originals["E1_2"].diagnostics["selection_mode"] == "automatic_quietest"


def test_shared_settings_follow_actual_branch_grid_and_per_trial_run_evidence(qtbot):
    base = source.__wrapped__()
    evidence = {
        trial: {**_evidence(), "calibration_diagnostics": {"selection_mode": "automatic_quietest"}}
        for trial in base.trial_series
    }
    evidence["E1_1"]["calibration_diagnostics"]["selection_mode"] = "reviewed_explicit"
    base = replace(
        base,
        source_hashes={t: "a" * 64 for t in base.trial_series},
        context={"trial_processing_evidence": evidence},
        parameters={
            "reference_frame": "C7 translated / gravity-aligned",
            "geometry_reference": "trial end",
            "compute_uncertainty": True,
            "uncertainty_stride": 4,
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
    text = tab.shared_settings_summary.text()
    assert "Orientation method: Complementary-filter estimator" in text
    assert "Trial E1_1: Data manual review" in text
    assert "Trial E1_2: Data default (automatic)" in text
    assert "automatic_quiet_window" not in text
    assert "Reference frame: C7 gravity-aligned" in text
    assert "Uncertainty diagnostic: Calculated" in text
    assert "Uncertainty stride: 4" in text
    assert all(line[0].isupper() for line in text.splitlines())
    assert "including baseline" not in tab.grid_summary.text()
    study = tab._effective_study()
    assert study.common_pipeline.compute_uncertainty and study.common_pipeline.uncertainty_stride == 4
    for key in ("spatial_lambda", "huber_deg"):
        assert next(row for row in study.settings if row.key == key).role.value.startswith("Varies")
    tab._selected_trial_snapshot = ("E1_2",)
    tab._populate_trial_table()
    assert "Trial E1_1:" not in tab.shared_settings_summary.text()
    tab.shutdown()


def test_ui_video_shared_anchor_snapshot_roundtrip_and_timing_drift(qtbot):
    provider = mapping_provider(reference_timestamp_s=0.455, reference_frame=11)
    snapshot = json.loads(json.dumps(capture_geometry(provider)))
    base = source.__wrapped__()
    base = replace(
        base,
        source_hashes={t: "a" * 64 for t in base.trial_series},
        context={
            "trial_processing_evidence": {t: _evidence() for t in base.trial_series},
            "processing_geometry": snapshot,
        },
    )
    adapter = _Adapter()
    adapter.get_geometry_provider = lambda: provider
    tab = ImuComparisonWorkspace(
        adapter=adapter, trials=tuple(TrialRecord(t, "E1", "E-to-F", 1.0, 100.0) for t in base.trial_series)
    )
    qtbot.addWidget(tab)
    tab._parent_source_provider = lambda: base
    tab.bind_parent_run(lambda: EvidenceDigest(base.run_id, "c" * 64))
    tab._selected_trial_snapshot = ("E1_1",)
    tab._trial_source_snapshot = {"E1_1": "a" * 64}
    tab._refresh_family_choices()
    assert tab._effective_study().common_pipeline.reference_sample_policy == "mapped_time"
    assert "Initial geometry anchor: Exact mapped video frame/time" in tab.shared_settings_summary.text()
    assert "Mapped reference: Frame 11 · Video time 0.455 s" in tab.shared_settings_summary.text()
    assert json.loads(tab.parent_processing_snapshot().canonical_json)["processing_geometry"] == snapshot
    tab.validate_parent_sources()
    adapter.get_geometry_provider = lambda: mapping_provider(reference_timestamp_s=0.9)
    tab.validate_parent_sources()  # Execution restores the frozen RUN, not the edited draft.
    assert json.loads(tab.parent_processing_snapshot().canonical_json)["processing_geometry"] == snapshot
    from cervical_imu_lab.services.processing_geometry import restore_geometry

    original_sources = adapter.comparison_source_digests
    adapter.comparison_source_digests = lambda trials: {
        **original_sources(trials), "geometry:edited_draft": "d" * 64}
    receipts, _ = tab._sources_and_inventory(("E1_1",))
    geometry_receipts = {item.name.removeprefix("geometry:"): item.sha256
                         for item in receipts if item.name.startswith("geometry:")}
    assert geometry_receipts == restore_geometry(snapshot).source_hashes()
    tab.shutdown()


def test_legacy_imports_cannot_supply_or_change_run_bound_evidence(qtbot):
    from cervical_imu_lab.estimation.comparison_specs import StaticCalibrationSource
    from cervical_imu_lab.estimation.corpus_comparison import ReviewedStaticInterval

    base = source.__wrapped__()
    base = replace(base, source_hashes={t: "a" * 64 for t in base.trial_series},
                   context={"trial_processing_evidence": {t: _evidence() for t in base.trial_series}})
    selected = [base]
    tab = ImuComparisonWorkspace(adapter=_Adapter(), trials=tuple(
        TrialRecord(t, "E1", "E-to-F", 1., 100.) for t in base.trial_series))
    qtbot.addWidget(tab)
    tab._parent_source_provider = lambda: selected[0]
    tab.bind_parent_run(lambda: EvidenceDigest(base.run_id, "c" * 64))
    before, _ = tab._sources_and_inventory(tab._selected_trial_ids())
    tab._resolver = ComparisonEvidenceResolver(reviewed_static={
        "E1_1": ReviewedStaticInterval("E1_1", .8, .9, "f" * 64)})
    tab.static_combo.setCurrentIndex(tab.static_combo.findData(StaticCalibrationSource.INVESTIGATOR_REVIEWED))
    after, inventory = tab._sources_and_inventory(tab._selected_trial_ids())
    assert before == after
    assert not inventory.reviewed_static_receipts
    assert not any("reviewed_static:" in item.name for item in after)
    assert {item.name for item in tab._selected_evidence_snapshots()} == {"methods:parent_processing"}
    # Even a retained manual import cannot rescue an incomplete selected RUN.
    selected[0] = replace(base, context={"trial_processing_evidence": {t: {} for t in base.trial_series}})
    tab._lock_manifest()
    assert tab._manifest is None
    assert "generate a new Processing RUN" in tab.preflight_label.text()
    assert "JSON" not in tab.preflight_label.text()
    tab.shutdown()


def test_methods_video_anchor_is_frozen_and_uses_exact_time(tmp_path, monkeypatch):
    from cervical_imu_lab.domain import OrientationEstimate, SagittalCalibration
    from cervical_imu_lab.estimation.rotations import rotvec_to_quaternion

    provider = mapping_provider(reference_timestamp_s=0.455, reference_frame=11)
    frozen = capture_geometry(provider)
    executor = CorpusComparisonExecutionAdapter(
        repo_root=tmp_path,
        entries={"E1_1": {"series_id": "E1", "movement": {"direction_label": "extension_to_flexion"}}},
        geometry_provider=mapping_provider(reference_timestamp_s=0.9),
        common=ComparisonCommonConfig(reference_sample_policy="mapped_time", compute_uncertainty=True),
        evidence=ComparisonEvidenceResolver(
            evidence_snapshots=(
                EvidenceSnapshot(
                    "methods:parent_processing",
                    json.dumps({"schema": "methods_parent_processing.v1", "processing_geometry": frozen}),
                ),
            )
        ),
    )
    assert executor.geometry_provider.describe()["reference_timestamp_s"] == 0.455
    assert executor._reference_sample("E1_1") == "mapped_time"
    assert executor._reference_time("E1_1") == 0.455
    with pytest.raises(ValueError, match="no exact mapped"):
        executor._reference_time("E1_2")
    ids = tuple(f"S{i}" for i in range(1, 9))
    times = np.arange(101) / 100
    angles = times[:, None] * np.linspace(0.5, 0.1, 8)[None, :]
    rotation = np.zeros((101, 8, 3))
    rotation[:, :, 1] = angles
    orientation = OrientationEstimate(
        time_s=times,
        sensor_ids=ids,
        quaternion_wxyz=rotvec_to_quaternion(rotation),
        orientation_std_rad=np.ones((101, 8, 3)) * 0.001,
        method="synthetic",
    )
    axes = SagittalCalibration(
        sensor_ids=ids,
        axes_sensor_frame=np.tile([0.0, 1.0, 0.0], (8, 1)),
        explained_variance=np.ones(8),
        nominal_axis="Y",
    )
    prepared = SimpleNamespace(geometry=provider.get_geometry(), aligned=None, source_sha256="a" * 64)
    calibration = SimpleNamespace(gyro_bias_rad_s=np.zeros((8, 3)), diagnostics={})
    monkeypatch.setattr(executor, "_prepare", lambda _: prepared)
    monkeypatch.setattr(executor, "_calibration", lambda *_: calibration)
    monkeypatch.setattr(executor, "_sagittal_calibration", lambda *_: axes)
    monkeypatch.setattr(
        executor,
        "_parent_trial_evidence",
        lambda *_: {"calibration_diagnostics": {"selection_mode": "automatic_quietest"}},
    )
    monkeypatch.setattr(corpus_comparison, "estimate_orientation_branch", lambda *_: orientation)
    study = build_effective_study(StudyDraft(ComparisonFamily.FIXED_PARAMETER_GRID))
    output = executor.execute(
        SimpleNamespace(trial_id="E1_1", configuration=study.baseline.configuration), Event(), lambda *_: None
    )
    assert output.metadata["curve"]["curve_reference_interpolated"]
    assert output.metadata["curve"]["curve_reference_trial_time_s"] == 0.455
    assert output.metadata["curve"]["uncertainty_computed"]
    assert "not a validated confidence interval" in output.metadata["curve"]["uncertainty_limitations"]
    # Exactly zero at the mapped time between native samples, not the rounded .46 s frame.
    assert np.interp(0.455, output.arrays["time_s"], output.arrays["external_angle_deg"]) == pytest.approx(
        0.0, abs=1e-9
    )
    assert output.metadata["calibration"]["selection_mode"] == "automatic_quietest"
    assert output.metadata["calibration"]["application_mode"] == "exact_saved_run_interval"
