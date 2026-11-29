import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from cervical_imu_lab.estimation.experimental_inertial import (
    common_frame_force, integrate_relative, relative_acceleration,
)


def test_constant_acceleration_exact_and_no_double_count():
    t = np.linspace(0, 2, 201)
    a = np.zeros((201, 2, 2))
    a[:, 1, 0] = 0.1
    ref = np.array([[0., 0.], [0., 20.]])
    window = np.arange(98, 103)
    p, v, _ = integrate_relative(t, a, ref, window)
    expected = 1000 * 0.1 * (t**2 / 2 - t * t[window].mean())
    np.testing.assert_allclose(p[:, 1, 0], expected, atol=1e-10)
    np.testing.assert_array_equal(p[:, 0], 0)
    np.testing.assert_allclose(v[window].mean(0), 0, atol=1e-14)


def test_independent_sensor_yaws_and_positive_pitch_sign():
    # World +Y rotation takes anterior +X toward -Z (clockwise in X/up plot).
    r = Rotation.from_euler('y', 30, degrees=True).as_matrix()
    yaw = Rotation.from_euler('z', 47, degrees=True).as_matrix()
    matrices = np.stack([r, yaw @ r])
    q = Rotation.from_matrix(matrices).as_quat()[:, [3, 0, 1, 2]]
    desired = np.array([0.2, 0., 9.80665])
    # Sensor force is the same in both sensor-local realizations.
    acc = np.broadcast_to(r.T @ desired, (5, 2, 3)).copy()
    f, _, _ = common_frame_force(acc, np.broadcast_to(q, (5, 2, 4)),
                                 np.array([[0, 1, 0], [0, 1, 0]]), np.arange(5))
    np.testing.assert_allclose(f[..., 0], 0.2, atol=1e-12)
    np.testing.assert_allclose(f[..., 1], 0, atol=1e-12)
    assert (r @ [1, 0, 0])[2] < 0


def test_common_motion_and_offsets_cancel():
    t = np.linspace(0, 1, 101)
    force = np.broadcast_to(np.sin(t)[:, None, None], (101, 3, 2)).copy()
    force += np.arange(3)[None, :, None] * 0.1
    relative, _ = relative_acceleration(force, np.arange(10), remove_quiet_offset=True)
    np.testing.assert_allclose(relative, 0, atol=1e-14)


def test_two_velocity_windows_remove_constant_bias():
    t = np.linspace(0, 2, 201)
    a = np.zeros((201, 2, 2))
    a[:, 1] = [0.02, -0.01]
    ref = np.array([[0., 0.], [3., 20.]])
    p, v, bias = integrate_relative(t, a, ref, np.arange(20), second_window=np.arange(181, 201))
    np.testing.assert_allclose(p, np.broadcast_to(ref, p.shape), atol=1e-11)
    np.testing.assert_allclose(v, 0, atol=1e-12)
    np.testing.assert_allclose(bias, a[0], atol=1e-12)


def test_missing_or_bad_time_rejected():
    t = np.arange(5.)
    a = np.zeros((5, 2, 2)); a[3, 1, 0] = np.nan
    with pytest.raises(ValueError, match='missing'):
        integrate_relative(t, a, np.zeros((2, 2)), np.arange(3))
    with pytest.raises(ValueError, match='increasing'):
        integrate_relative(t[::-1], np.zeros_like(a), np.zeros((2, 2)), np.arange(3))


def test_motion_recovered_with_late_stationary_anchor():
    t = np.linspace(0, 2, 2001)
    # Smooth translation finishes at t=1; rest at end does not imply return to start.
    u = np.minimum(t, 1)
    x = 0.02 * (10*u**3-15*u**4+6*u**5)
    a = np.zeros((len(t), 2, 2))
    a[:, 1, 0] = np.where(t < 1, 0.02*(60*u-180*u**2+120*u**3), 0)
    ref = np.array([[0., 0.], [0., 20.]])
    p, _, _ = integrate_relative(t, a, ref, np.flatnonzero(t > 1.5))
    np.testing.assert_allclose(p[:, 1, 0], x*1000, atol=0.0002)
    assert p[-1, 1, 0] > 19.99


def test_rotation_about_accelerometer_produces_no_translation():
    rotations = Rotation.from_euler('y', np.linspace(0, 80, 101)[:, None], degrees=True)
    q = rotations.as_quat()[:, [3, 0, 1, 2]][:, None, :]
    acc = rotations.inv().apply(np.broadcast_to([0, 0, 9.80665], (101, 3)).copy())[:, None, :]
    f, _, _ = common_frame_force(acc, q, [[0, 1, 0]], np.arange(10))
    np.testing.assert_allclose(f, 0, atol=1e-13)
