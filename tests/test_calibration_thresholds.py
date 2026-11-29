"""Editable limits are persisted requests and executable gates, not decoration."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_calibration_review import accepted, make_review
from test_data_qc_workspace import CONFIG, ReadOnlyAdapter, scope
from test_imu_comparison_figures import _configuration
from test_methods_redesign_acceptance_evidence import SOURCES, _build, _raw, _review, _store

from cervical_imu_lab.calibration.static import StaticCalibrationConfig, calibrate_static_window
from cervical_imu_lab.calibration_thresholds import CalibrationThresholds
from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.domain import AlignedImuData
from cervical_imu_lab.estimation import corpus_comparison
from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator
from cervical_imu_lab.services.calibration_review import CalibrationReview, core_context
from cervical_imu_lab.ui.data_qc_workspace import CalibrationReviewPanel


@pytest.mark.parametrize(
    "values",
    [(0, 1, 5), (1, 1, 5), (2, 1, 5), (0.75, 1.25, 0), (0.75, 1.25, float("nan")), (0.75, float("inf"), 5)],
)
def test_limits_reject_invalid_numbers(values):
    with pytest.raises(ValueError):
        CalibrationThresholds(*values)


def test_review_hash_legacy_compatibility_and_threshold_invalidation():
    old = accepted()
    assert "thresholds" not in old.to_dict()
    assert CalibrationReview.from_dict(old.to_dict()).request_sha256() == old.request_sha256()
    changed = replace(old, acceptance=None, thresholds=CalibrationThresholds(0.85, 1.15, 2))
    assert changed.request_sha256() != old.request_sha256()
    restored = CalibrationReview.from_dict(json.loads(json.dumps(changed.to_dict())))
    assert restored == changed
    assert (
        core_context(restored, active_scope=restored.scope, native_bounds_s=(0.2295, 2.2295))["thresholds"]
        == changed.thresholds.to_dict()
    )
    with pytest.raises(ValueError, match="acceptance does not match"):
        replace(old, thresholds=changed.thresholds)


def test_editing_limits_is_trial_scoped_saved_and_requires_explicit_revalidation(qtbot):
    panel = CalibrationReviewPanel(ReadOnlyAdapter())
    qtbot.addWidget(panel)
    scope(panel)
    panel._emit_window("reviewed_window")
    review = accepted(panel.current_review, config_sha256=CONFIG)
    panel._reviews.set(review)
    requests = []
    panel.previewRequested.connect(lambda: requests.append(True))
    panel.gyro_gate.setValue(2)
    panel.accel_min.setValue(0.85)
    assert panel.current_review.acceptance is None
    assert not requests
    assert panel.current_review.request == "not_requested"
    assert panel.current_review.thresholds == CalibrationThresholds(0.85, 1.25, 2)
    scope(panel, trial="E1_2")
    assert panel.gyro_gate.value() == 5
    scope(panel)
    assert panel.gyro_gate.value() == 2
    restored = CalibrationReviewPanel(ReadOnlyAdapter())
    qtbot.addWidget(restored)
    restored.restore_reviews(json.loads(json.dumps(panel.capture_reviews())))
    scope(restored)
    assert restored.accel_min.value() == 0.85
    assert restored.gyro_gate.value() == 2
    restored._validate_preview()
    assert restored.context_for_run("E1_1", CONFIG)["thresholds"]["maximum_corrected_gyro_rms_deg_s"] == 2


def test_core_applies_both_gate_inputs_after_bias_removal():
    time = np.linspace(0, 2, 201)
    acceleration = np.zeros((201, 1, 3))
    acceleration[:, :, 2] = 1.1 * 9.80665
    gyro = np.zeros_like(acceleration)
    gyro[:, 0, 0] = 0.4 + 0.04 * np.sin(2 * np.pi * time)
    data = AlignedImuData(time, ("S1",), acceleration, gyro, np.ones((201, 1), dtype=bool))
    with pytest.raises(ValueError, match="near-1g"):
        calibrate_static_window(data, StaticCalibrationConfig(start_s=0, end_s=1, maximum_acc_norm_g=1.05))
    with pytest.raises(ValueError, match="residual"):
        calibrate_static_window(
            data, StaticCalibrationConfig(start_s=0, end_s=1, maximum_corrected_gyro_rms_deg_s=1)
        )
    result = calibrate_static_window(
        data, StaticCalibrationConfig(start_s=0, end_s=1, maximum_corrected_gyro_rms_deg_s=2)
    )
    assert result.diagnostics["acceptance_thresholds"]["maximum_corrected_gyro_rms_deg_s"] == 2
    assert np.rad2deg(np.median(gyro[:, 0, 0])) > 20  # Raw rate is not the residual gate.


def test_processing_adapter_limits_apply_only_to_exact_active_trial():
    adapter = CorpusWorkbenchAdapter.__new__(CorpusWorkbenchAdapter)
    adapter.get_geometry_provider = lambda: SimpleNamespace(source_kind="workbook")
    limits = CalibrationThresholds(0.8, 1.2, 2)
    review = make_review(thresholds=limits)
    request = SimpleNamespace(
        active_trial="E1_1",
        context={
            "calibration": core_context(review, active_scope=review.scope, native_bounds_s=(0.2295, 2.2295))
        },
    )
    values = dict(
        geometry_reference="trial start",
        reference_frame="C7 body-relative",
        orientation_method="auto",
        tau_acc_s=3.0,
        static_window_s=0.5,
        reverse_sensor_assignment=False,
        spatial_smoothness=0.2,
        robust_huber_deg=3,
        compute_uncertainty=False,
        uncertainty_stride=1,
    )
    assert adapter._analysis_config("E1_1", request, values).calibration_thresholds == limits
    assert adapter._analysis_config("E1_2", request, values).calibration_thresholds == CalibrationThresholds()


def test_methods_uses_frozen_review_limits_not_defaults(tmp_path, monkeypatch):
    store = _store()
    limits = CalibrationThresholds(0.9, 1.1, 1.5)
    store.set(replace(_review("E1_1"), thresholds=limits))
    snapshot = _build(store)
    execution = corpus_comparison.CorpusComparisonExecutionAdapter(
        repo_root=tmp_path, entries={}, geometry_provider=object(), evidence=snapshot.to_resolver()
    )
    seen = []
    monkeypatch.setattr(
        corpus_comparison, "calibrate_static_window", lambda data, config: seen.append(config)
    )
    for trial in SOURCES:
        aligned = SimpleNamespace(time_s=_raw(trial)["native_time_s"], sensor_ids=("S1", "S2"))
        config = replace(
            _configuration(OrientationEstimator.CAUSAL_VQF_6D), static_calibration=snapshot.static_spec
        )
        execution._calibration(
            SimpleNamespace(trial_id=trial, configuration=config),
            SimpleNamespace(aligned=aligned, source_sha256=SOURCES[trial]),
        )
    assert seen[0].maximum_corrected_gyro_rms_deg_s == 1.5
    assert seen[1].maximum_corrected_gyro_rms_deg_s == 5
