import numpy as np
import pytest

from cervical_imu_lab.estimation.experimental_constrained_inertial import prepare_system, solve_system


def inputs():
    time = np.linspace(0, 4, 401)
    baseline = np.broadcast_to([[0.0, 0.0], [0.0, 15.0], [0.0, 30.0]], (401, 3, 2)).copy()
    direction = np.broadcast_to([1.0, 0.0], (401, 2, 2)).copy()
    acceleration = np.zeros_like(baseline)
    return time, baseline, direction, acceleration


def test_no_motion_retains_baseline():
    data = inputs()
    p, s, _, _ = solve_system(prepare_system(*data))
    np.testing.assert_allclose(p, data[1], atol=1e-10)
    np.testing.assert_allclose(s, 0, atol=1e-10)


def test_constant_acceleration_residual_cannot_manufacture_sliding():
    time, p, e, a = inputs()
    a[:, 1:] = [0.1, -0.05]
    points, slide, _, d = solve_system(prepare_system(time, p, e, a))
    np.testing.assert_allclose(points, p, atol=1e-10)
    np.testing.assert_allclose(slide, 0, atol=1e-10)
    np.testing.assert_allclose(d["constant_acceleration_residual_mm_s2"], [[100, -50]] * 2)


def test_acceleration_recovered_but_velocity_and_bias_leave_position_ambiguous():
    t, p, e, a = inputs()
    # True slide 2*(1-cos(pi*t/2)) mm, shared by both links.
    true = 2 * (1 - np.cos(np.pi * t / 2))
    acc = 2 * (np.pi / 2) ** 2 * np.cos(np.pi * t / 2) / 1000
    a[:, 1, 0], a[:, 2, 0] = acc, 2 * acc
    system = prepare_system(t, p, e, a, acceleration_scale=0.1, slide_scale=100, velocity_scale=100)
    points, slide, _, diagnostics = solve_system(system, bound_mm=5)
    # Acceleration alone does not identify initial velocity or constant bias.
    # The allowed discrepancy is linear/quadratic in time, not arbitrary motion.
    null_basis = np.column_stack((t, t**2))
    discrepancy = slide[:, 0] - true
    nuisance = null_basis @ np.linalg.lstsq(null_basis, discrepancy, rcond=None)[0]
    assert np.sqrt(np.mean((discrepancy - nuisance) ** 2)) < 0.05
    # Within the declared 0.1 mm/s^2 numerical model tolerance: cubic spline
    # and SG derivative approximations need not represent a sinusoid exactly.
    assert diagnostics["acceleration_rms_after_mm_s2"] < system.acceleration_scale
    np.testing.assert_allclose(points[0], p[0], atol=1e-12)
    np.testing.assert_allclose(points[:, 0], 0, atol=1e-12)
    assert np.max(np.abs(slide)) <= 5 + 1e-9


def test_rotating_direction_design_matches_direct_differentiation():
    from scipy.signal import savgol_filter

    t, p, e, a = inputs()
    e[..., 0] = np.cos(t[:, None])
    e[..., 1] = np.sin(t[:, None])
    system = prepare_system(t, p, e, a)
    c = np.random.default_rng(3).normal(size=(2, system.basis.shape[1]))
    s = system.basis @ c.T
    correction = np.cumsum(e * s[..., None], axis=1)
    dd = savgol_filter(correction, 51, 3, deriv=2, delta=0.01, axis=0)[system.sample_indices]
    from_design = np.einsum("tncj,j->tnc", system.acceleration_design, c.ravel())
    np.testing.assert_allclose(from_design, dd - dd.mean(0), atol=1e-9)


def test_bounds_initial_position_and_missingness():
    t, p, e, a = inputs()
    a[:, 1:, 0] = np.sin(t[:, None]) * 5
    points, slide, _, _ = solve_system(prepare_system(t, p, e, a), bound_mm=0.5)
    assert np.max(np.abs(slide)) <= 0.5 + 1e-9
    np.testing.assert_allclose(points[0], p[0])
    a[100, 1, 0] = np.nan
    with pytest.raises(ValueError, match="Missing"):
        prepare_system(t, p, e, a)
    with pytest.raises(ValueError, match="timestamps"):
        prepare_system(t[::-1], p, e, np.zeros_like(a))
