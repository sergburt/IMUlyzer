from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.calibration import StaticCalibrationConfig, calibrate_static_window
from cervical_imu_lab.domain import AlignedImuData, CalibrationResult, OrientationEstimate
from cervical_imu_lab.estimation.orientation import (
    GyroBiasPolicy,
    OrientationBranchConfig,
    OrientationConfig,
    OrientationEstimator,
    estimate_orientation,
    estimate_orientation_branch,
)
from cervical_imu_lab.estimation.rotations import (
    normalize_quaternion,
    quaternion_conjugate,
    quaternion_multiply,
    quaternion_to_matrix,
    relative_quaternion,
    rotvec_to_quaternion,
)


def _motion_fixture() -> tuple[AlignedImuData, CalibrationResult, np.ndarray]:
    time = np.linspace(0.0, 2.0, 201)
    rate = 0.35
    bias = np.array([[0.03, -0.02, 0.015]])
    angle = rate * (time - 1.0)
    quaternion = rotvec_to_quaternion(
        np.stack((np.zeros_like(angle), angle, np.zeros_like(angle)), axis=1)
    )
    rotation = quaternion_to_matrix(quaternion)
    acceleration = np.einsum("tji,j->ti", rotation, np.array([0.0, 0.0, 9.80665]))
    gyro = np.tile(np.array([0.0, rate, 0.0]) + bias[0], (len(time), 1))
    data = AlignedImuData(
        time_s=time,
        sensor_ids=("S1",),
        acceleration_m_s2=acceleration[:, None, :],
        angular_velocity_rad_s=gyro[:, None, :],
        valid_mask=np.ones((len(time), 1), dtype=bool),
    )
    calibration = CalibrationResult(
        sensor_ids=("S1",),
        static_start_index=95,
        static_stop_index=106,
        gyro_bias_rad_s=bias,
        gyro_noise_std_rad_s=np.full((1, 3), 0.002),
        initial_quaternion_wxyz=quaternion[100, None, :],
        tilt_noise_std_rad=np.array([0.001]),
    )
    return data, calibration, angle


def test_fallback_integrates_both_directions_from_real_calibration_anchor() -> None:
    data, calibration, expected_angle = _motion_fixture()
    estimate = estimate_orientation(
        data,
        calibration,
        OrientationConfig(method="fallback", accelerometer_gain=0.0),
    )
    relative = relative_quaternion(estimate.quaternion_wxyz[0, 0], estimate.quaternion_wxyz[:, 0])
    estimated_change = np.unwrap(2 * np.arctan2(relative[:, 2], relative[:, 0]))
    np.testing.assert_allclose(
        estimated_change, expected_angle - expected_angle[0], atol=2e-3
    )
    assert estimate.diagnostics["calibration_anchor_index"] == 100
    assert estimate.diagnostics["heading_observable"] is False


def test_vqf_adapter_uses_contiguous_arrays_and_reports_method(monkeypatch) -> None:
    data, calibration, _ = _motion_fixture()

    class FakeVQF:
        def __init__(self, *, gyrTs: float, accTs: float) -> None:
            assert gyrTs == accTs

        def updateBatch(self, gyro: np.ndarray, acceleration: np.ndarray):
            assert gyro.flags.c_contiguous
            assert acceleration.flags.c_contiguous
            quaternions = np.zeros((len(gyro), 4))
            quaternions[:, 0] = 1.0
            return {"quat6D": quaternions}

    monkeypatch.setitem(sys.modules, "vqf", SimpleNamespace(VQF=FakeVQF))
    estimate = estimate_orientation(data, calibration, OrientationConfig(method="vqf"))
    assert estimate.method == "causal_vqf_6d_external_static_prebias"
    assert estimate.diagnostics["orientation_scientific_label"].startswith("Causal VQF 6-D")
    assert estimate.diagnostics["causal_sequential_processing"] is True
    assert estimate.diagnostics["requested_method"] == "vqf"
    assert estimate.diagnostics["fallback_used"] is False


def test_auto_fallback_is_explicit_when_vqf_is_unavailable(monkeypatch) -> None:
    data, calibration, _ = _motion_fixture()
    monkeypatch.setitem(sys.modules, "vqf", None)
    estimate = estimate_orientation(data, calibration, OrientationConfig(method="auto"))
    assert estimate.method.startswith("six_axis")
    assert estimate.diagnostics["requested_method"] == "auto"
    assert estimate.diagnostics["fallback_used"] is True
    assert estimate.diagnostics["fallback_reason_type"] == "ModuleNotFoundError"


def test_reviewed_static_window_is_used_exactly_and_invalid_window_is_rejected() -> None:
    time = np.arange(11, dtype=float) / 10.0
    acceleration = np.zeros((len(time), 1, 3))
    acceleration[:, :, 2] = 9.80665
    gyro = np.zeros_like(acceleration)
    gyro[:, 0, 1] = 0.12
    data = AlignedImuData(
        time_s=time,
        sensor_ids=("S1",),
        acceleration_m_s2=acceleration,
        angular_velocity_rad_s=gyro,
        valid_mask=np.ones((len(time), 1), dtype=bool),
    )
    calibration = calibrate_static_window(
        data, StaticCalibrationConfig(start_s=0.2, end_s=0.5)
    )
    assert (calibration.static_start_index, calibration.static_stop_index) == (2, 6)
    assert calibration.diagnostics["selection_mode"] == "reviewed_explicit"
    np.testing.assert_allclose(calibration.gyro_bias_rad_s[0], [0.0, 0.12, 0.0])

    invalid = data.valid_mask.copy()
    invalid[3, 0] = False
    invalid_data = AlignedImuData(
        time_s=time,
        sensor_ids=data.sensor_ids,
        acceleration_m_s2=acceleration,
        angular_velocity_rad_s=gyro,
        valid_mask=invalid,
    )
    with pytest.raises(ValueError, match="contains invalid"):
        calibrate_static_window(
            invalid_data, StaticCalibrationConfig(start_s=0.2, end_s=0.5)
        )


def test_branch_config_is_immutable_hash_stable_and_rejects_mixed_bias_policy() -> None:
    left = OrientationBranchConfig(estimator=OrientationEstimator.OFFLINE_VQF_6D)
    right = OrientationBranchConfig(estimator="offline_vqf_6d")
    assert left == right
    assert left.configuration_sha256 == right.configuration_sha256
    assert len(left.configuration_sha256) == 64
    native = OrientationBranchConfig(
        estimator=OrientationEstimator.OFFLINE_VQF_6D,
        bias_policy=GyroBiasPolicy.NATIVE_RAW_GYRO,
    )
    assert native.configuration_sha256 != left.configuration_sha256
    with pytest.raises(ValueError, match="exclusive to OfflineVQF"):
        OrientationBranchConfig(
            estimator=OrientationEstimator.GYRO_ONLY,
            bias_policy=GyroBiasPolicy.NATIVE_RAW_GYRO,
        )
    with pytest.raises(AttributeError):
        left.tau_acc_s = 6.0  # type: ignore[misc]


def test_orientation_valid_mask_defaults_to_read_only_all_true() -> None:
    estimate = OrientationEstimate(
        time_s=np.array([0.0, 0.1]),
        sensor_ids=("S1",),
        quaternion_wxyz=np.array([[[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]]),
        orientation_std_rad=np.zeros((2, 1, 3)),
        method="test",
    )
    assert estimate.valid_mask.tolist() == [[True], [True]]
    assert estimate.valid_mask.flags.writeable is False
    with pytest.raises(ValueError, match="validity mask"):
        OrientationEstimate(
            time_s=np.array([0.0, 0.1]),
            sensor_ids=("S1",),
            quaternion_wxyz=np.array(
                [[[1.0, 0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0, 0.0]]]
            ),
            orientation_std_rad=np.zeros((2, 1, 3)),
            method="test",
            valid_mask=np.ones((2, 2), dtype=bool),
        )


def test_gyro_only_negative_control_integrates_rotation_and_never_bridges_gap() -> None:
    data, calibration, expected_angle = _motion_fixture()
    validity = data.valid_mask.copy()
    validity[150, 0] = False
    gapped = AlignedImuData(
        time_s=data.time_s,
        sensor_ids=data.sensor_ids,
        acceleration_m_s2=data.acceleration_m_s2,
        angular_velocity_rad_s=data.angular_velocity_rad_s,
        valid_mask=validity,
    )
    estimate = estimate_orientation_branch(
        gapped,
        calibration,
        OrientationBranchConfig(estimator=OrientationEstimator.GYRO_ONLY),
    )
    relative = relative_quaternion(estimate.quaternion_wxyz[0, 0], estimate.quaternion_wxyz[:, 0])
    estimated_change = np.unwrap(2 * np.arctan2(relative[:, 2], relative[:, 0]))
    np.testing.assert_allclose(
        estimated_change[:150],
        (expected_angle - expected_angle[0])[:150],
        atol=2e-3,
    )
    assert estimate.valid_mask[:150, 0].all()
    assert not estimate.valid_mask[150:, 0].any()
    assert estimate.diagnostics["negative_control"] is True
    assert estimate.diagnostics["accelerometer_correction_used"] is False


def test_gyro_only_reverse_uses_same_zoh_intervals_and_stops_at_surrounding_gaps() -> None:
    time_s = np.array([0.0, 0.1, 0.25, 0.45, 0.7, 1.0, 1.4, 1.9])
    rate_y_rad_s = np.array([0.05, 0.15, 0.35, 0.65, 1.05, 1.55, 2.15, 2.85])
    angular_velocity = np.zeros((len(time_s), 1, 3), dtype=float)
    angular_velocity[:, 0, 1] = rate_y_rad_s
    acceleration = np.zeros_like(angular_velocity)
    acceleration[:, :, 2] = 9.80665
    valid = np.ones((len(time_s), 1), dtype=bool)
    valid[[1, 6], 0] = False
    anchor_quaternion = rotvec_to_quaternion(np.array([0.2, -0.1, 0.05]))
    data = AlignedImuData(
        time_s=time_s,
        sensor_ids=("S1",),
        acceleration_m_s2=acceleration,
        angular_velocity_rad_s=angular_velocity,
        valid_mask=valid,
    )
    calibration = CalibrationResult(
        sensor_ids=("S1",),
        static_start_index=4,
        static_stop_index=6,
        gyro_bias_rad_s=np.zeros((1, 3)),
        gyro_noise_std_rad_s=np.full((1, 3), 0.002),
        initial_quaternion_wxyz=anchor_quaternion[None, :],
        tilt_noise_std_rad=np.array([0.001]),
    )

    estimate = estimate_orientation_branch(
        data,
        calibration,
        OrientationBranchConfig(estimator=OrientationEstimator.GYRO_ONLY),
    )

    anchor = 4
    expected_change = np.zeros(len(time_s))
    for lower in range(anchor - 1, 1, -1):
        expected_change[lower] = expected_change[lower + 1] - rate_y_rad_s[lower] * (
            time_s[lower + 1] - time_s[lower]
        )
    expected_change[5] = rate_y_rad_s[4] * (time_s[5] - time_s[4])
    relative = relative_quaternion(
        estimate.quaternion_wxyz[anchor, 0], estimate.quaternion_wxyz[:, 0]
    )
    estimated_change = np.unwrap(2 * np.arctan2(relative[:, 2], relative[:, 0]))

    np.testing.assert_allclose(estimate.quaternion_wxyz[anchor, 0], anchor_quaternion, atol=1e-15)
    np.testing.assert_allclose(estimated_change[2:6], expected_change[2:6], atol=1e-15)
    assert estimate.valid_mask[:, 0].tolist() == [False, False, True, True, True, True, False, False]
    assert estimate.diagnostics["adapter"][0]["start_index"] == 2
    assert estimate.diagnostics["adapter"][0]["stop_index_exclusive"] == 6
    assert estimate.diagnostics["adapter"][0]["aligned_at"] == anchor
    assert estimate.diagnostics["gyro_integration_rule"] == "left_endpoint_zero_order_hold"


def test_offline_vqf_bias_policies_are_distinct_and_retain_native_diagnostics(
    monkeypatch,
) -> None:
    data, calibration, _ = _motion_fixture()
    observed_gyro: list[np.ndarray] = []

    def fake_offline_vqf(
        gyro: np.ndarray,
        acceleration: np.ndarray,
        magnetometer,
        sample_time: float,
        params,
    ):
        assert gyro.flags.c_contiguous
        assert acceleration.flags.c_contiguous
        assert magnetometer is None
        assert sample_time == pytest.approx(0.01)
        assert params == {"tauAcc": 6.0}
        observed_gyro.append(gyro.copy())
        count = len(gyro)
        quaternion = np.zeros((count, 4), dtype=float)
        quaternion[:, 0] = 1.0
        return {
            "quat6D": quaternion,
            "bias": np.full((count, 3), 0.004),
            "biasSigma": np.linspace(0.01, 0.02, count),
            "restDetected": np.arange(count) % 2 == 0,
        }

    monkeypatch.setitem(sys.modules, "vqf", SimpleNamespace(offlineVQF=fake_offline_vqf))
    external = estimate_orientation_branch(
        data,
        calibration,
        OrientationBranchConfig(
            estimator=OrientationEstimator.OFFLINE_VQF_6D,
            bias_policy=GyroBiasPolicy.EXTERNAL_STATIC_PREBIAS,
            tau_acc_s=6.0,
        ),
    )
    native = estimate_orientation_branch(
        data,
        calibration,
        OrientationBranchConfig(
            estimator=OrientationEstimator.OFFLINE_VQF_6D,
            bias_policy=GyroBiasPolicy.NATIVE_RAW_GYRO,
            tau_acc_s=6.0,
        ),
    )
    np.testing.assert_allclose(
        observed_gyro[1] - observed_gyro[0],
        np.broadcast_to(calibration.gyro_bias_rad_s[0], observed_gyro[0].shape),
    )
    assert external.method == "offline_vqf_6d_external_static_prebias"
    assert native.method == "offline_vqf_6d_native_raw_gyro_bias"
    assert external.diagnostics["gyro_bias_subtracted_before_vqf"] is True
    assert native.diagnostics["gyro_bias_subtracted_before_vqf"] is False
    np.testing.assert_allclose(
        external.diagnostics["vqf_total_bias_rad_s"][:, 0],
        np.broadcast_to(
            0.004 + calibration.gyro_bias_rad_s[0],
            external.diagnostics["vqf_total_bias_rad_s"][:, 0].shape,
        ),
    )
    np.testing.assert_allclose(
        native.diagnostics["vqf_total_bias_rad_s"][:, 0],
        np.full((201, 3), 0.004),
    )
    assert external.diagnostics["vqf_bias_sigma_rad_s"].shape == (201, 1)
    assert external.diagnostics["vqf_rest_detected"].shape == (201, 1)
    assert external.diagnostics["vqf_bias_rad_s"].flags.writeable is False
    assert external.valid_mask.all()


def test_offline_vqf_marks_disconnected_samples_missing(monkeypatch) -> None:
    data, calibration, _ = _motion_fixture()
    validity = data.valid_mask.copy()
    validity[40, 0] = False
    validity[160, 0] = False
    gapped = AlignedImuData(
        time_s=data.time_s,
        sensor_ids=data.sensor_ids,
        acceleration_m_s2=data.acceleration_m_s2,
        angular_velocity_rad_s=data.angular_velocity_rad_s,
        valid_mask=validity,
    )

    def fake_offline_vqf(gyro, acceleration, magnetometer, sample_time, params):
        count = len(gyro)
        quaternion = np.zeros((count, 4), dtype=float)
        quaternion[:, 0] = 1.0
        return {
            "quat6D": quaternion,
            "bias": np.zeros((count, 3)),
            "biasSigma": np.ones(count),
            "restDetected": np.zeros(count, dtype=bool),
        }

    monkeypatch.setitem(sys.modules, "vqf", SimpleNamespace(offlineVQF=fake_offline_vqf))
    estimate = estimate_orientation_branch(
        gapped,
        calibration,
        OrientationBranchConfig(estimator=OrientationEstimator.OFFLINE_VQF_6D),
    )
    assert not estimate.valid_mask[:41, 0].any()
    assert estimate.valid_mask[41:160, 0].all()
    assert not estimate.valid_mask[160:, 0].any()
    assert np.isnan(estimate.diagnostics["vqf_bias_rad_s"][:41, 0]).all()
    assert np.isnan(estimate.diagnostics["vqf_bias_sigma_rad_s"][160:, 0]).all()
    assert estimate.diagnostics["acausal_full_sequence_processing"] is False


def test_causal_vqf_branch_preserves_the_previous_update_batch_numerics() -> None:
    vqf = pytest.importorskip("vqf")
    data, calibration, _ = _motion_fixture()
    estimate = estimate_orientation_branch(
        data,
        calibration,
        OrientationBranchConfig(estimator=OrientationEstimator.CAUSAL_VQF_6D),
    )

    dt = float(np.median(np.diff(data.time_s)))
    corrected = data.angular_velocity_rad_s - calibration.gyro_bias_rad_s[None, :, :]
    old_estimator = vqf.VQF(gyrTs=dt, accTs=dt)
    raw = normalize_quaternion(
        np.asarray(
            old_estimator.updateBatch(
                np.ascontiguousarray(corrected[:, 0]),
                np.ascontiguousarray(data.acceleration_m_s2[:, 0]),
            )["quat6D"]
        )
    )
    anchor = 100
    alignment = quaternion_multiply(
        calibration.initial_quaternion_wxyz[0],
        quaternion_conjugate(raw[anchor]),
    )
    expected = normalize_quaternion(quaternion_multiply(alignment[None, :], raw))
    np.testing.assert_allclose(estimate.quaternion_wxyz[:, 0], expected, atol=0.0, rtol=0.0)


def test_true_offline_vqf_uses_future_samples() -> None:
    pytest.importorskip("vqf")
    sample_count = 400
    time_s = np.arange(sample_count, dtype=float) * 0.01
    gyro = np.zeros((sample_count, 1, 3), dtype=float)
    baseline_acc = np.zeros_like(gyro)
    baseline_acc[:, :, 2] = 9.80665
    changed_future_acc = baseline_acc.copy()
    changed_future_acc[200:, :, 1] = 9.80665
    changed_future_acc[200:, :, 2] = 0.0
    calibration = CalibrationResult(
        sensor_ids=("S1",),
        static_start_index=95,
        static_stop_index=106,
        gyro_bias_rad_s=np.zeros((1, 3)),
        gyro_noise_std_rad_s=np.full((1, 3), 0.002),
        initial_quaternion_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]]),
        tilt_noise_std_rad=np.array([0.001]),
    )

    def run(acceleration: np.ndarray) -> OrientationEstimate:
        data = AlignedImuData(
            time_s=time_s,
            sensor_ids=("S1",),
            acceleration_m_s2=acceleration,
            angular_velocity_rad_s=gyro,
            valid_mask=np.ones((sample_count, 1), dtype=bool),
        )
        return estimate_orientation_branch(
            data,
            calibration,
            OrientationBranchConfig(estimator=OrientationEstimator.OFFLINE_VQF_6D),
        )

    baseline = run(baseline_acc)
    changed = run(changed_future_acc)
    difference_before_changed_samples = np.linalg.norm(
        baseline.quaternion_wxyz[:90, 0] - changed.quaternion_wxyz[:90, 0],
        axis=1,
    )
    assert difference_before_changed_samples.max() > 1e-3
    assert changed.diagnostics["acausal_full_sequence_processing"] is True
