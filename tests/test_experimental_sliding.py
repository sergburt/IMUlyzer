import numpy as np
import pytest

from cervical_imu_lab.estimation.experimental_linkage import reconstruct_mean
from cervical_imu_lab.estimation.experimental_sliding import (
    SlidingFit,
    SlidingTrial,
    fit_sliding,
    predict_sliding,
)


def fixture():
    p = np.array([[0.0, 0.0], [3.0, 15.0], [7.0, 27.0], [15.0, 38.0]])
    phi = np.random.default_rng(9).normal(0, 0.3, (50, 4))
    phi[0] = 0
    axis = np.array([0.0, 0.1, 0.2, 0.3])
    coef = np.array([[3.0, 2.0, -1.0], [-2.0, 1.0, 3.0], [4.0, 3.0, -1.0]])
    fit = SlidingFit(coef, (), np.ones((3, 3)), np.ones((3, 3)), 0.0)
    return p, phi, axis, fit


def test_recovery_and_test_identity_rejection():
    p, phi, axis, fit = fixture()
    target, _ = predict_sliding(p, phi, axis, fit)
    trials = [SlidingTrial(k, p, phi, axis, target) for k in ("a", "b")]
    learned = fit_sliding(trials, held_out_id="test", ridge=0)
    np.testing.assert_allclose(learned.coefficients_mm_per_rad, fit.coefficients_mm_per_rad, atol=1e-10)
    with pytest.raises(ValueError, match="excluding"):
        fit_sliding(trials, held_out_id="a")


def test_signed_slide_reference_and_missingness():
    p, phi, axis, fit = fixture()
    points, slide = predict_sliding(p, phi, axis, fit)
    np.testing.assert_allclose(points[0], p, atol=1e-12)
    np.testing.assert_allclose(slide[0], 0)
    assert slide.min() < 0 < slide.max()
    phi[3, 1] = np.nan
    points, slide = predict_sliding(p, phi, axis, fit)
    assert np.isnan(points[3]).all() and np.isnan(slide[3]).all()


def test_independent_link_formula_and_coordinate_rotation():
    p, phi, axis, fit = fixture()
    points, slide = predict_sliding(p, phi, axis, fit)
    base = reconstruct_mean(p, phi)
    for t in range(len(phi)):
        for i in range(3):
            m = (phi[t, i] + phi[t, i + 1]) / 2
            s = fit.coefficients_mm_per_rad[i] @ [m, phi[t, i + 1] - phi[t, i], phi[t, -1] - phi[t, 0]]
            np.testing.assert_allclose(s, slide[t, i], atol=1e-12)
            direction = [np.cos(axis[i] + phi[t, i]), np.sin(axis[i] + phi[t, i])]
            np.testing.assert_allclose(
                points[t, i + 1] - points[t, i],
                base[t, i + 1] - base[t, i] + s * np.array(direction),
                atol=1e-12,
            )
    angle = 0.4
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated, _ = predict_sliding(p @ rotation.T, phi, axis + angle, fit)
    np.testing.assert_allclose(rotated, points @ rotation.T, atol=1e-12)


def test_no_excitation_and_trial_weight():
    p, phi, axis, fit = fixture()
    target, _ = predict_sliding(p, phi, axis, fit)
    b = SlidingTrial("b", p, phi * 0.8, axis, predict_sliding(p, phi * 0.8, axis, fit)[0])
    a = SlidingTrial("a", p, phi, axis, target)
    repeated = SlidingTrial("a", p, np.repeat(phi, 2, axis=0), axis, np.repeat(target, 2, axis=0))
    np.testing.assert_allclose(
        fit_sliding([a, b], held_out_id="test").coefficients_mm_per_rad,
        fit_sliding([repeated, b], held_out_id="test").coefficients_mm_per_rad,
        atol=1e-12,
    )
    zero = SlidingTrial("a", p, phi * 0, axis, np.repeat(p[None], len(phi), axis=0))
    with pytest.raises(ValueError, match="excitation"):
        fit_sliding([zero, SlidingTrial("b", p, phi * 0, axis, zero.centres_mm)], held_out_id="test")
