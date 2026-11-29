import numpy as np
import pytest

from cervical_imu_lab.estimation.curve import integrate_holder_changes
from cervical_imu_lab.estimation.experimental_linkage import (
    CalibrationTrial,
    LinkageFit,
    fit_linkage,
    reconstruct_linkage,
    reconstruct_mean,
)
from scripts.shape_diagnostics import shape_quantities


def fixture():
    p = np.array([[0.0, 0.0], [2.0, 10.0], [5.0, 21.0], [9.0, 30.0]])
    coef = np.array([[0.6, 0.2], [0.2, -0.3], [-0.4, 0.1]])
    fit = LinkageFit(coef, (), np.ones(3), np.zeros(3, bool), 0.0, 2.0)
    phi = np.linspace(0, 0.8, 21)[:, None] * np.array([[1.0, 0.4, -0.2, -0.7]])
    return p, fit, phi


def test_reference_rigid_rotation_and_body_frame():
    p, fit, phi = fixture()
    actual = reconstruct_linkage(p, phi, fit)
    np.testing.assert_allclose(actual[0], p, atol=1e-12)
    common = np.repeat(phi[:, :1], len(p), axis=1)
    np.testing.assert_allclose(reconstruct_linkage(p, common, fit), reconstruct_mean(p, common), atol=1e-12)
    body = reconstruct_linkage(p, phi - phi[:, :1], fit)
    np.testing.assert_allclose(
        shape_quantities(body)["local_turn_deg"], shape_quantities(actual)["local_turn_deg"], atol=1e-12
    )


def test_prediction_equals_independent_two_rotating_levers():
    p, fit, phi = fixture()
    actual = reconstruct_linkage(p, phi, fit)
    expected = np.zeros_like(actual)
    for t in range(len(phi)):
        for i, d in enumerate(np.diff(p, axis=0)):
            u = d / np.linalg.norm(d)
            c = np.linalg.norm(d) * (
                fit.coefficients[i, 0] * u + fit.coefficients[i, 1] * np.array([-u[1], u[0]])
            )

            def rot(a):
                return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

            expected[t, i + 1] = (
                expected[t, i] + rot(phi[t, i]) @ (d / 2 + c) - rot(phi[t, i + 1]) @ (-d / 2 + c)
            )
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_recovery_heldout_and_training_weight():
    p, fit, phi = fixture()
    obs = reconstruct_linkage(p, phi, fit)
    a = CalibrationTrial("a", p, phi, obs)
    b = CalibrationTrial("b", p, phi * 0.7, reconstruct_linkage(p, phi * 0.7, fit))
    learned = fit_linkage([a, b], held_out_trial_id="test", ridge=0)
    np.testing.assert_allclose(learned.coefficients, fit.coefficients, atol=1e-12)
    np.testing.assert_allclose(
        reconstruct_linkage(p, phi * 1.1, learned), reconstruct_linkage(p, phi * 1.1, fit), atol=1e-12
    )
    repeated = CalibrationTrial("a", p, np.repeat(phi, 3, axis=0), np.repeat(obs, 3, axis=0))
    np.testing.assert_allclose(
        fit_linkage([repeated, b], held_out_trial_id="test").coefficients,
        fit_linkage([a, b], held_out_trial_id="test").coefficients,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="excluded"):
        fit_linkage([a, b], held_out_trial_id="a")


def test_controls_missingness_bounds_and_degenerate_input():
    p, fit, phi = fixture()
    np.testing.assert_allclose(reconstruct_mean(p, phi), integrate_holder_changes(p, phi)[0], atol=1e-12)
    fixed = reconstruct_linkage(p, phi, fit, fixed_lengths=True)
    np.testing.assert_allclose(
        np.linalg.norm(np.diff(fixed, axis=1), axis=-1),
        np.broadcast_to(np.linalg.norm(np.diff(p, axis=0), axis=-1), (len(phi), 3)),
        atol=1e-12,
    )
    phi[3, 1] = np.nan
    assert np.isnan(reconstruct_linkage(p, phi, fit)[3]).all()
    assert np.isnan(reconstruct_mean(p, phi)[3]).all()
    obs = reconstruct_linkage(p, phi, fit)
    trials = [CalibrationTrial(k, p, phi, obs) for k in ("a", "b")]
    bounded = fit_linkage(trials, held_out_trial_id="test", maximum_lever_ratio=0.1)
    assert bounded.bound_active.all()
    assert np.max(np.linalg.norm(bounded.coefficients, axis=1)) <= 0.1 + 1e-14
    p[1] = p[0]
    with pytest.raises(ValueError, match="Zero"):
        reconstruct_linkage(p, phi, fit)


def test_unexcited_or_empty_training_fails_without_fallback():
    p, fit, phi = fixture()
    phi[:] = 0
    obs = reconstruct_linkage(p, phi, fit)
    with pytest.raises(ValueError, match="Unidentifiable"):
        fit_linkage([CalibrationTrial(k, p, phi, obs) for k in ("a", "b")], held_out_trial_id="test")
    phi[:] = np.nan
    with pytest.raises(ValueError, match="No observed"):
        fit_linkage([CalibrationTrial(k, p, phi, obs) for k in ("a", "b")], held_out_trial_id="test")
