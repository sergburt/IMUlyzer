"""Bias-aware six-axis orientation estimation.

The built-in estimator is intentionally dependency-free.  It propagates the
full three-axis gyroscope and uses the accelerometer only as an adaptively
weighted inclination observation.  Heading remains unobservable without a
magnetometer or an external reference; downstream curve reconstruction uses
relative rotations so an arbitrary constant heading cancels.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np

from cervical_imu_lab.domain import AlignedImuData, CalibrationResult, OrientationEstimate
from cervical_imu_lab.estimation.rotations import (
    normalize_quaternion,
    quaternion_conjugate,
    quaternion_multiply,
    quaternion_to_matrix,
    rotvec_to_quaternion,
)
from cervical_imu_lab.io.alignment import STANDARD_GRAVITY_M_S2


@dataclass(frozen=True, slots=True)
class OrientationConfig:
    """Backward-compatible primary-pipeline orientation selection.

    New comparison code should use :class:`OrientationBranchConfig` so the
    estimator and gyroscope-bias policy cannot be conflated.
    """

    method: str = "auto"
    accelerometer_gain: float = 1.8
    acceleration_tolerance_g: float = 0.18
    offline_vqf_bias_policy: str = "external_static_prebias"
    tau_acc_s: float | None = None

    def __post_init__(self) -> None:
        if self.method not in {"auto", "fallback", "vqf", "gyro_only", "offline_vqf"}:
            raise ValueError(
                "orientation method must be auto, fallback, vqf, gyro_only, or offline_vqf"
            )
        if self.accelerometer_gain < 0 or self.acceleration_tolerance_g <= 0:
            raise ValueError("invalid orientation filter tuning")
        if self.offline_vqf_bias_policy not in {
            "external_static_prebias",
            "native_raw_gyro",
        }:
            raise ValueError("unsupported OfflineVQF bias policy")
        if self.tau_acc_s is not None and self.tau_acc_s <= 0:
            raise ValueError("tau_acc_s must be positive when supplied")


class OrientationEstimator(StrEnum):
    """Stable identities for component-isolated orientation branches."""

    CAUSAL_VQF_6D = "causal_vqf_6d"
    COMPLEMENTARY_6D = "complementary_filter_6d"
    GYRO_ONLY = "gyro_only_negative_control"
    OFFLINE_VQF_6D = "offline_vqf_6d"


class GyroBiasPolicy(StrEnum):
    """Explicit bias input policy; native VQF bias is never silently doubled."""

    EXTERNAL_STATIC_PREBIAS = "external_static_prebias"
    NATIVE_RAW_GYRO = "native_raw_gyro"


@dataclass(frozen=True, slots=True)
class OrientationBranchConfig:
    """Immutable execution identity for one orientation-only comparison branch."""

    estimator: OrientationEstimator = OrientationEstimator.CAUSAL_VQF_6D
    bias_policy: GyroBiasPolicy = GyroBiasPolicy.EXTERNAL_STATIC_PREBIAS
    accelerometer_gain: float = 1.8
    acceleration_tolerance_g: float = 0.18
    tau_acc_s: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "estimator", OrientationEstimator(self.estimator))
        object.__setattr__(self, "bias_policy", GyroBiasPolicy(self.bias_policy))
        if self.accelerometer_gain < 0 or self.acceleration_tolerance_g <= 0:
            raise ValueError("invalid complementary-filter tuning")
        if self.estimator is not OrientationEstimator.COMPLEMENTARY_6D and (
            self.accelerometer_gain != 1.8 or self.acceleration_tolerance_g != 0.18
        ):
            raise ValueError(
                "complementary-filter tuning cannot identify a branch that does not use it"
            )
        if self.tau_acc_s is not None and self.tau_acc_s <= 0:
            raise ValueError("tau_acc_s must be positive when supplied")
        if (
            self.bias_policy is GyroBiasPolicy.NATIVE_RAW_GYRO
            and self.estimator is not OrientationEstimator.OFFLINE_VQF_6D
        ):
            raise ValueError("native/raw-gyro bias handling is exclusive to OfflineVQF")
        if self.tau_acc_s is not None and self.estimator not in {
            OrientationEstimator.CAUSAL_VQF_6D,
            OrientationEstimator.OFFLINE_VQF_6D,
        }:
            raise ValueError("tau_acc_s applies only to causal VQF or OfflineVQF")

    @property
    def scientific_label(self) -> str:
        labels = {
            OrientationEstimator.CAUSAL_VQF_6D: "Causal VQF 6-D · external static prebias",
            OrientationEstimator.COMPLEMENTARY_6D: (
                "Deterministic complementary filter 6-D · external static prebias"
            ),
            OrientationEstimator.GYRO_ONLY: (
                "Gyro-only quaternion propagation · negative control · external static prebias"
            ),
            OrientationEstimator.OFFLINE_VQF_6D: (
                "True acausal OfflineVQF 6-D · "
                + (
                    "external static prebias"
                    if self.bias_policy is GyroBiasPolicy.EXTERNAL_STATIC_PREBIAS
                    else "native/raw-gyro bias"
                )
            ),
        }
        return labels[self.estimator]

    @property
    def configuration_sha256(self) -> str:
        payload = json.dumps(self.canonical_payload(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "schema": "orientation-branch-config-v1",
            "estimator": self.estimator.value,
            "bias_policy": self.bias_policy.value,
            "accelerometer_gain": self.accelerometer_gain,
            "acceleration_tolerance_g": self.acceleration_tolerance_g,
            "tau_acc_s": self.tau_acc_s,
        }


def estimate_orientation(
    data: AlignedImuData,
    calibration: CalibrationResult,
    config: OrientationConfig | None = None,
) -> OrientationEstimate:
    """Estimate sensor-to-world quaternions for every synchronized sensor."""

    config = config or OrientationConfig()
    if data.sensor_ids != calibration.sensor_ids:
        raise ValueError("calibration sensor order does not match aligned data")
    fallback: BaseException | None = None
    if config.method in {"auto", "vqf"}:
        try:
            result = estimate_orientation_branch(
                data,
                calibration,
                OrientationBranchConfig(
                    estimator=OrientationEstimator.CAUSAL_VQF_6D,
                    tau_acc_s=config.tau_acc_s,
                ),
                requested_method=config.method,
            )
        except (ImportError, ModuleNotFoundError) as exc:
            if config.method == "vqf":
                raise RuntimeError(
                    "orientation_method='vqf' requires the optional 'vqf' package"
                ) from None
            fallback = exc
        else:
            return result
    if config.method == "gyro_only":
        return estimate_orientation_branch(
            data,
            calibration,
            OrientationBranchConfig(estimator=OrientationEstimator.GYRO_ONLY),
            requested_method=config.method,
        )
    if config.method == "offline_vqf":
        try:
            return estimate_orientation_branch(
                data,
                calibration,
                OrientationBranchConfig(
                    estimator=OrientationEstimator.OFFLINE_VQF_6D,
                    bias_policy=GyroBiasPolicy(config.offline_vqf_bias_policy),
                    tau_acc_s=config.tau_acc_s,
                ),
                requested_method=config.method,
            )
        except (ImportError, ModuleNotFoundError):
            raise RuntimeError(
                "orientation_method='offline_vqf' requires the optional 'vqf' package"
            ) from None
    return _estimate_complementary(
        data,
        calibration,
        OrientationBranchConfig(
            estimator=OrientationEstimator.COMPLEMENTARY_6D,
            accelerometer_gain=config.accelerometer_gain,
            acceleration_tolerance_g=config.acceleration_tolerance_g,
        ),
        requested_method=config.method,
        fallback=fallback,
    )


def estimate_orientation_branch(
    data: AlignedImuData,
    calibration: CalibrationResult,
    config: OrientationBranchConfig,
    *,
    requested_method: str | None = None,
) -> OrientationEstimate:
    """Execute one exact branch without changing any downstream reconstruction.

    This entry point has no automatic fallback. A missing dependency or failed
    estimator is a failed branch, not permission to substitute another result.
    """

    if data.sensor_ids != calibration.sensor_ids:
        raise ValueError("calibration sensor order does not match aligned data")
    requested = requested_method or config.estimator.value
    if config.estimator is OrientationEstimator.CAUSAL_VQF_6D:
        return _estimate_causal_vqf(data, calibration, config, requested_method=requested)
    if config.estimator is OrientationEstimator.COMPLEMENTARY_6D:
        return _estimate_complementary(
            data,
            calibration,
            config,
            requested_method=requested,
        )
    if config.estimator is OrientationEstimator.GYRO_ONLY:
        return _estimate_gyro_only(data, calibration, config, requested_method=requested)
    if config.estimator is OrientationEstimator.OFFLINE_VQF_6D:
        return _estimate_offline_vqf(data, calibration, config, requested_method=requested)
    raise AssertionError(f"unhandled orientation estimator {config.estimator}")


def _estimate_complementary(
    data: AlignedImuData,
    calibration: CalibrationResult,
    config: OrientationBranchConfig,
    *,
    requested_method: str,
    fallback: BaseException | None = None,
) -> OrientationEstimate:
    sample_count = len(data.time_s)
    sensor_count = len(data.sensor_ids)
    quaternions = np.empty((sample_count, sensor_count, 4), dtype=np.float64)
    anchor = (calibration.static_start_index + calibration.static_stop_index - 1) // 2
    quaternions[anchor] = calibration.initial_quaternion_wxyz
    corrected_gyro = data.angular_velocity_rad_s - calibration.gyro_bias_rad_s[None, :, :]

    # Propagate from the physical calibration time in both directions.  A
    # negative dt makes the same body-rate kinematics valid in reverse.
    for current, following in zip(
        range(anchor, sample_count - 1), range(anchor + 1, sample_count), strict=True
    ):
        quaternions[following] = _step_all_sensors(
            quaternions[current],
            corrected_gyro[current],
            data.acceleration_m_s2[current],
            data.valid_mask[current],
            float(data.time_s[following] - data.time_s[current]),
            config,
        )
    for current, following in zip(
        range(anchor, 0, -1), range(anchor - 1, -1, -1), strict=True
    ):
        quaternions[following] = _step_all_sensors(
            quaternions[current],
            corrected_gyro[current],
            data.acceleration_m_s2[current],
            data.valid_mask[current],
            float(data.time_s[following] - data.time_s[current]),
            config,
        )

    orientation_std = _relative_change_uncertainty(data, calibration)
    return OrientationEstimate(
        time_s=data.time_s,
        sensor_ids=data.sensor_ids,
        quaternion_wxyz=quaternions,
        orientation_std_rad=orientation_std,
        method="six_axis_bidirectional_complementary",
        valid_mask=data.valid_mask,
        diagnostics={
            **_branch_diagnostics(config),
            "sensor_to_world_convention": True,
            "calibration_anchor_index": anchor,
            "calibration_anchor_s": float(data.time_s[anchor]),
            "gyro_bias_subtracted": True,
            "accelerometer_gain": config.accelerometer_gain,
            "acceleration_tolerance_g": config.acceleration_tolerance_g,
            "heading_observable": False,
            "requested_method": requested_method,
            "fallback_used": fallback is not None,
            "fallback_reason_type": type(fallback).__name__ if fallback else "",
            "fallback_reason": str(fallback) if fallback else "",
            "orientation_std_semantics": (
                "heuristic one-sigma gyro random-walk uncertainty of orientation change "
                "relative to the first synchronized sample; not a calibrated confidence interval"
            ),
        },
    )


def _step_all_sensors(
    quaternions: np.ndarray,
    angular_velocity: np.ndarray,
    acceleration: np.ndarray,
    valid: np.ndarray,
    dt: float,
    config: OrientationBranchConfig,
) -> np.ndarray:
    output = np.empty_like(quaternions)
    world_up = np.array([0.0, 0.0, 1.0])
    for sensor_index, q in enumerate(quaternions):
        if not valid[sensor_index]:
            output[sensor_index] = q
            continue
        acc = acceleration[sensor_index]
        acc_norm = float(np.linalg.norm(acc))
        measured_up = acc / max(acc_norm, 1e-12)
        predicted_up_sensor = quaternion_to_matrix(q).T @ world_up
        inclination_error = np.cross(measured_up, predicted_up_sensor)
        deviation_g = abs(acc_norm / STANDARD_GRAVITY_M_S2 - 1.0)
        weight = max(0.0, 1.0 - deviation_g / config.acceleration_tolerance_g)
        corrected_rate = angular_velocity[sensor_index] + (
            config.accelerometer_gain * weight * inclination_error
        )
        increment = rotvec_to_quaternion(corrected_rate * dt)
        output[sensor_index] = normalize_quaternion(quaternion_multiply(q, increment))
    return output


def _relative_change_uncertainty(
    data: AlignedImuData, calibration: CalibrationResult
) -> np.ndarray:
    dt = float(np.median(np.diff(data.time_s)))
    elapsed = np.maximum(data.time_s - data.time_s[0], 0.0)
    # Discrete integration of per-sample rate noise: sigma_theta =
    # sigma_rate * dt * sqrt(N) = sigma_rate * sqrt(dt * elapsed).
    scale = np.sqrt(dt * elapsed)[:, None, None]
    return scale * calibration.gyro_noise_std_rad_s[None, :, :]


def _estimate_causal_vqf(
    data: AlignedImuData,
    calibration: CalibrationResult,
    config: OrientationBranchConfig,
    *,
    requested_method: str,
) -> OrientationEstimate:
    from vqf import VQF  # type: ignore[import-not-found]

    dt = float(np.median(np.diff(data.time_s)))
    corrected = data.angular_velocity_rad_s - calibration.gyro_bias_rad_s[None, :, :]
    quaternions = np.empty((len(data.time_s), len(data.sensor_ids), 4), dtype=np.float64)
    anchor = (calibration.static_start_index + calibration.static_stop_index - 1) // 2
    implementation_details: list[dict[str, Any]] = []
    for sensor_index, sensor_id in enumerate(data.sensor_ids):
        estimator_kwargs: dict[str, Any] = {"gyrTs": dt, "accTs": dt}
        if config.tau_acc_s is not None:
            estimator_kwargs["tauAcc"] = config.tau_acc_s
        estimator = VQF(**estimator_kwargs)
        gyro_input = np.ascontiguousarray(corrected[:, sensor_index], dtype=np.float64)
        acceleration_input = np.ascontiguousarray(
            data.acceleration_m_s2[:, sensor_index], dtype=np.float64
        )
        batch = estimator.updateBatch(gyro_input, acceleration_input)
        raw = np.asarray(batch["quat6D"], dtype=np.float64)
        if raw.shape != (len(data.time_s), 4):
            raise RuntimeError(f"VQF returned an unexpected quaternion shape for {sensor_id}")
        raw = normalize_quaternion(raw)
        # Align VQF's arbitrary world heading/tilt realization to the measured
        # static attitude at the real calibration instant.  Relative rotations
        # are unchanged by this constant left multiplication.
        alignment = quaternion_multiply(
            calibration.initial_quaternion_wxyz[sensor_index],
            quaternion_conjugate(raw[anchor]),
        )
        quaternions[:, sensor_index] = normalize_quaternion(
            quaternion_multiply(alignment[None, :], raw)
        )
        implementation_details.append({"sensor_id": sensor_id, "aligned_at": anchor})
    return OrientationEstimate(
        time_s=data.time_s,
        sensor_ids=data.sensor_ids,
        quaternion_wxyz=quaternions,
        orientation_std_rad=_relative_change_uncertainty(data, calibration),
        method="causal_vqf_6d_external_static_prebias",
        valid_mask=data.valid_mask,
        diagnostics={
            **_branch_diagnostics(config),
            "sensor_to_world_convention": True,
            "calibration_anchor_index": anchor,
            "gyro_bias_subtracted": True,
            "gyro_bias_policy": config.bias_policy.value,
            "heading_observable": False,
            "requested_method": requested_method,
            "fallback_used": False,
            "adapter": implementation_details,
            "legacy_method_label": "vqf_6d_with_static_bias",
            "causal_sequential_processing": True,
            "batch_api_does_not_make_estimator_acausal": True,
            "orientation_std_semantics": (
                "heuristic one-sigma gyro random-walk uncertainty; VQF covariance is not exposed"
            ),
        },
    )


def _estimate_gyro_only(
    data: AlignedImuData,
    calibration: CalibrationResult,
    config: OrientationBranchConfig,
    *,
    requested_method: str,
) -> OrientationEstimate:
    sample_count = len(data.time_s)
    sensor_count = len(data.sensor_ids)
    anchor = (calibration.static_start_index + calibration.static_stop_index - 1) // 2
    corrected = data.angular_velocity_rad_s - calibration.gyro_bias_rad_s[None, :, :]
    quaternions = np.broadcast_to(
        calibration.initial_quaternion_wxyz[None, :, :],
        (sample_count, sensor_count, 4),
    ).copy()
    available = np.zeros((sample_count, sensor_count), dtype=np.bool_)
    adapter: list[dict[str, Any]] = []
    for sensor_index, sensor_id in enumerate(data.sensor_ids):
        start, stop = _anchor_connected_interval(data.valid_mask[:, sensor_index], anchor)
        if stop <= start:
            adapter.append(
                {"sensor_id": sensor_id, "start_index": None, "stop_index_exclusive": None}
            )
            continue
        available[start:stop, sensor_index] = True
        # Treat gyro sample i as a left-endpoint zero-order hold over
        # [time_s[i], time_s[i + 1]).  Reverse propagation must invert that
        # same interval using sample i, rather than the sample at its upper end.
        for current in range(anchor, stop - 1):
            dt = float(data.time_s[current + 1] - data.time_s[current])
            increment = rotvec_to_quaternion(corrected[current, sensor_index] * dt)
            quaternions[current + 1, sensor_index] = normalize_quaternion(
                quaternion_multiply(quaternions[current, sensor_index], increment)
            )
        for current in range(anchor, start, -1):
            lower = current - 1
            dt = float(data.time_s[lower] - data.time_s[current])
            increment = rotvec_to_quaternion(corrected[lower, sensor_index] * dt)
            quaternions[lower, sensor_index] = normalize_quaternion(
                quaternion_multiply(quaternions[current, sensor_index], increment)
            )
        adapter.append(
            {
                "sensor_id": sensor_id,
                "start_index": start,
                "stop_index_exclusive": stop,
                "aligned_at": anchor,
            }
        )
    return OrientationEstimate(
        time_s=data.time_s,
        sensor_ids=data.sensor_ids,
        quaternion_wxyz=quaternions,
        orientation_std_rad=_relative_change_uncertainty(data, calibration),
        method="gyro_only_external_static_prebias_negative_control",
        valid_mask=available,
        diagnostics={
            **_branch_diagnostics(config),
            "sensor_to_world_convention": True,
            "calibration_anchor_index": anchor,
            "gyro_bias_subtracted": True,
            "gyro_bias_policy": config.bias_policy.value,
            "accelerometer_correction_used": False,
            "gyro_integration_rule": "left_endpoint_zero_order_hold",
            "heading_observable": False,
            "requested_method": requested_method,
            "fallback_used": False,
            "adapter": adapter,
            "validity_semantics": (
                "only the valid interval connected to the calibration anchor is reported; "
                "a missing span is never bridged"
            ),
            "orientation_std_semantics": (
                "heuristic one-sigma gyro random-walk uncertainty; negative-control drift "
                "is an expected result, not estimator accuracy"
            ),
        },
    )


def _estimate_offline_vqf(
    data: AlignedImuData,
    calibration: CalibrationResult,
    config: OrientationBranchConfig,
    *,
    requested_method: str,
) -> OrientationEstimate:
    from vqf import offlineVQF  # type: ignore[import-not-found]

    sample_count = len(data.time_s)
    sensor_count = len(data.sensor_ids)
    dt = float(np.median(np.diff(data.time_s)))
    anchor = (calibration.static_start_index + calibration.static_stop_index - 1) // 2
    external_prebias = config.bias_policy is GyroBiasPolicy.EXTERNAL_STATIC_PREBIAS
    external_bias = calibration.gyro_bias_rad_s if external_prebias else np.zeros_like(
        calibration.gyro_bias_rad_s
    )
    gyro = data.angular_velocity_rad_s - external_bias[None, :, :]
    quaternions = np.broadcast_to(
        calibration.initial_quaternion_wxyz[None, :, :],
        (sample_count, sensor_count, 4),
    ).copy()
    available = np.zeros((sample_count, sensor_count), dtype=np.bool_)
    native_bias = np.full((sample_count, sensor_count, 3), np.nan, dtype=np.float64)
    total_bias = np.full_like(native_bias, np.nan)
    bias_sigma = np.full((sample_count, sensor_count), np.nan, dtype=np.float64)
    rest_detected = np.zeros((sample_count, sensor_count), dtype=np.bool_)
    adapter: list[dict[str, Any]] = []
    params = None if config.tau_acc_s is None else {"tauAcc": config.tau_acc_s}

    for sensor_index, sensor_id in enumerate(data.sensor_ids):
        start, stop = _anchor_connected_interval(data.valid_mask[:, sensor_index], anchor)
        if stop - start < 2:
            adapter.append(
                {"sensor_id": sensor_id, "start_index": None, "stop_index_exclusive": None}
            )
            continue
        gyro_input = np.ascontiguousarray(gyro[start:stop, sensor_index], dtype=np.float64)
        acceleration_input = np.ascontiguousarray(
            data.acceleration_m_s2[start:stop, sensor_index], dtype=np.float64
        )
        batch = offlineVQF(gyro_input, acceleration_input, None, dt, params)
        expected = stop - start
        raw = np.asarray(batch["quat6D"], dtype=np.float64)
        bias = np.asarray(batch["bias"], dtype=np.float64)
        sigma = np.asarray(batch["biasSigma"], dtype=np.float64)
        rest = np.asarray(batch["restDetected"], dtype=np.bool_)
        if raw.shape != (expected, 4):
            raise RuntimeError(
                f"OfflineVQF returned an unexpected quaternion shape for {sensor_id}"
            )
        if bias.shape != (expected, 3) or sigma.shape != (expected,) or rest.shape != (expected,):
            raise RuntimeError(f"OfflineVQF returned unexpected diagnostics for {sensor_id}")
        if not np.isfinite(raw).all() or not np.isfinite(bias).all() or not np.isfinite(sigma).all():
            raise RuntimeError(f"OfflineVQF returned non-finite results for {sensor_id}")
        raw = normalize_quaternion(raw)
        local_anchor = anchor - start
        alignment = quaternion_multiply(
            calibration.initial_quaternion_wxyz[sensor_index],
            quaternion_conjugate(raw[local_anchor]),
        )
        quaternions[start:stop, sensor_index] = normalize_quaternion(
            quaternion_multiply(alignment[None, :], raw)
        )
        available[start:stop, sensor_index] = True
        native_bias[start:stop, sensor_index] = bias
        total_bias[start:stop, sensor_index] = bias + external_bias[sensor_index]
        bias_sigma[start:stop, sensor_index] = sigma
        rest_detected[start:stop, sensor_index] = rest
        adapter.append(
            {
                "sensor_id": sensor_id,
                "start_index": start,
                "stop_index_exclusive": stop,
                "aligned_at": anchor,
            }
        )

    method = (
        "offline_vqf_6d_external_static_prebias"
        if external_prebias
        else "offline_vqf_6d_native_raw_gyro_bias"
    )
    return OrientationEstimate(
        time_s=data.time_s,
        sensor_ids=data.sensor_ids,
        quaternion_wxyz=quaternions,
        orientation_std_rad=_relative_change_uncertainty(data, calibration),
        method=method,
        valid_mask=available,
        diagnostics={
            **_branch_diagnostics(config),
            "sensor_to_world_convention": True,
            "calibration_anchor_index": anchor,
            "gyro_bias_subtracted_before_vqf": external_prebias,
            "gyro_bias_policy": config.bias_policy.value,
            "external_static_bias_rad_s": external_bias,
            "vqf_bias_rad_s": native_bias,
            "vqf_total_bias_rad_s": total_bias,
            "vqf_bias_sigma_rad_s": bias_sigma,
            "vqf_rest_detected": rest_detected,
            "heading_observable": False,
            "requested_method": requested_method,
            "fallback_used": False,
            "adapter": adapter,
            "acausal_full_sequence_processing": bool(available.all()),
            "acausal_valid_interval_processing": True,
            "magnetometer_input": None,
            "validity_semantics": (
                "OfflineVQF runs only on the valid interval connected to the calibration "
                "anchor; missing spans and disconnected samples remain unavailable"
            ),
            "orientation_std_semantics": (
                "heuristic external gyro random-walk diagnostic; OfflineVQF biasSigma is "
                "retained separately and is not an orientation confidence interval"
            ),
        },
    )


def _anchor_connected_interval(valid: np.ndarray, anchor: int) -> tuple[int, int]:
    """Return [start, stop) of the valid component containing the anchor."""

    mask = np.asarray(valid, dtype=np.bool_)
    if anchor < 0 or anchor >= len(mask) or not mask[anchor]:
        return anchor, anchor
    start = anchor
    while start > 0 and mask[start - 1]:
        start -= 1
    stop = anchor + 1
    while stop < len(mask) and mask[stop]:
        stop += 1
    return start, stop


def _branch_diagnostics(config: OrientationBranchConfig) -> dict[str, Any]:
    return {
        "orientation_branch_schema": "orientation-branch-config-v1",
        "orientation_estimator": config.estimator.value,
        "orientation_bias_policy": config.bias_policy.value,
        "orientation_scientific_label": config.scientific_label,
        "orientation_configuration_sha256": config.configuration_sha256,
        "tau_acc_s": config.tau_acc_s,
        "algorithm_is_acausal": config.estimator is OrientationEstimator.OFFLINE_VQF_6D,
        "negative_control": config.estimator is OrientationEstimator.GYRO_ONLY,
        "vqf_package_version": _vqf_package_version(),
    }


def _vqf_package_version() -> str:
    try:
        return version("vqf")
    except PackageNotFoundError:
        return "unavailable"
