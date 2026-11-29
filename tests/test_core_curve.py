from __future__ import annotations

import numpy as np
import pytest

from cervical_imu_lab.domain import (
    OrientationEstimate,
    SagittalCalibration,
    SensorCoordinate,
    SensorGeometry,
)
from cervical_imu_lab.estimation.curve import (
    BODY_RELATIVE,
    GRAVITY_ALIGNED,
    CurveConfig,
    estimate_external_curves,
)
from cervical_imu_lab.estimation.rotations import rotvec_to_quaternion


def _geometry() -> SensorGeometry:
    return SensorGeometry(
        coordinates=(
            SensorCoordinate(1, "S1", "C0", 5.0, 72.0),
            SensorCoordinate(2, "S2", "C2", 9.0, 48.0),
            SensorCoordinate(3, "S3", "C5", 3.0, 24.0),
            SensorCoordinate(4, "S4", "C7", 0.0, 0.0),
        ),
        base_sensor_id="S4",
    )


def _orientation(sensor_angles: np.ndarray) -> tuple[OrientationEstimate, SagittalCalibration]:
    time = np.linspace(0.0, 1.0, sensor_angles.shape[0])
    quaternions = rotvec_to_quaternion(
        np.stack(
            (
                np.zeros_like(sensor_angles),
                sensor_angles,
                np.zeros_like(sensor_angles),
            ),
            axis=2,
        )
    )
    sensor_ids = ("S1", "S2", "S3", "S4")
    orientation = OrientationEstimate(
        time_s=time,
        sensor_ids=sensor_ids,
        quaternion_wxyz=quaternions,
        orientation_std_rad=np.zeros((len(time), 4, 3)),
        method="synthetic",
    )
    sagittal = SagittalCalibration(
        sensor_ids=sensor_ids,
        axes_sensor_frame=np.tile([0.0, 1.0, 0.0], (4, 1)),
        explained_variance=np.ones(4),
        nominal_axis="Y",
    )
    return orientation, sagittal


@pytest.mark.parametrize("reference_sample,anchor", [("start", 0), ("end", -1)])
def test_chosen_curve_reference_exactly_matches_workbook_at_default_smoothing(
    reference_sample: str, anchor: int
) -> None:
    angles = np.linspace(0.0, 0.7, 11)[:, None] * np.array([[1.0, 0.75, 0.3, 0.1]])
    orientation, sagittal = _orientation(angles)
    discrete, spline = estimate_external_curves(
        _geometry(),
        orientation,
        sagittal,
        CurveConfig(spline_smoothing=0.2, reference_sample=reference_sample),
    )
    ordered = _geometry().base_to_tip()
    expected = np.asarray([(item.x_mm, item.y_mm) for item in ordered])
    expected -= expected[0]
    np.testing.assert_allclose(discrete.points_mm[anchor], expected, atol=1e-10)
    np.testing.assert_allclose(spline.points_mm[anchor], expected, atol=1e-10)
    assert spline.diagnostics["curve_reference_sample"] == reference_sample


def test_body_relative_removes_common_base_rotation_but_diagnostic_mode_retains_it() -> None:
    common = np.linspace(0.0, 0.6, 15)[:, None] * np.ones((1, 4))
    orientation, sagittal = _orientation(common)
    body_discrete, body_spline = estimate_external_curves(
        _geometry(), orientation, sagittal, CurveConfig(reference_frame_mode=BODY_RELATIVE)
    )
    gravity_discrete, _ = estimate_external_curves(
        _geometry(), orientation, sagittal, CurveConfig(reference_frame_mode=GRAVITY_ALIGNED)
    )
    np.testing.assert_allclose(
        body_discrete.points_mm,
        np.repeat(body_discrete.points_mm[:1], len(common), axis=0),
        atol=1e-9,
    )
    np.testing.assert_allclose(
        body_spline.points_mm,
        np.repeat(body_spline.points_mm[:1], len(common), axis=0),
        atol=1e-9,
    )
    assert not np.allclose(gravity_discrete.points_mm[-1], gravity_discrete.points_mm[0])
    assert body_spline.diagnostics["base_rotation_subtracted"] is True
    assert gravity_discrete.diagnostics["base_rotation_subtracted"] is False


def test_large_direction_reversal_is_not_capped_or_endpoint_closed() -> None:
    phase = np.linspace(0.0, 1.0, 81)
    angles = np.zeros((len(phase), 4))
    angles[:, 0] = np.deg2rad(220.0) * phase
    orientation, sagittal = _orientation(angles)
    discrete, _ = estimate_external_curves(_geometry(), orientation, sagittal)
    assert np.rad2deg(np.max(np.abs(discrete.tangent_rad - discrete.tangent_rad[0]))) > 200
    assert discrete.diagnostics["angle_caps_applied"] is False
    assert discrete.diagnostics["endpoint_closure_applied"] is False
