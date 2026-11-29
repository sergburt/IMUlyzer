"""Offline bounded inertial smoother; no video-motion inputs or contact claims."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import block_diag
from scipy.optimize import lsq_linear
from scipy.signal import savgol_filter


@dataclass
class InertialSlideSystem:
    time: np.ndarray
    baseline: np.ndarray
    directions: np.ndarray
    basis: np.ndarray
    velocity_basis: np.ndarray
    sample_indices: np.ndarray
    acceleration_design: np.ndarray
    acceleration_rhs: np.ndarray
    acceleration_design_mean: np.ndarray
    acceleration_rhs_mean: np.ndarray
    matrix: np.ndarray
    target: np.ndarray
    acceleration_scale: float


def prepare_system(
    time,
    baseline_mm,
    directions,
    relative_acceleration_m_s2,
    *,
    knot_s=0.5,
    window_s=0.5,
    acceleration_scale=50.0,
    slide_scale=5.0,
    velocity_scale=20.0,
):
    t = np.asarray(time, float)
    p = np.asarray(baseline_mm, float)
    e = np.asarray(directions, float)
    a = np.asarray(relative_acceleration_m_s2, float)
    if t.ndim != 1 or len(t) < 15 or not np.isfinite(t).all():
        raise ValueError("Finite native timestamps required")
    dt = float(np.median(np.diff(t)))
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-10):
        raise ValueError("Uniform increasing raw timestamps required")
    if p.ndim != 3 or p.shape[0] != len(t) or p.shape[-1] != 2 or p.shape[1] < 3:
        raise ValueError("Invalid chain")
    if a.shape != p.shape or e.shape != (len(t), p.shape[1] - 1, 2):
        raise ValueError("Input shapes differ")
    if not all(np.isfinite(v).all() for v in (p, a, e)):
        raise ValueError("Missing raw observations are not bridged")
    if not np.allclose(np.linalg.norm(e, axis=-1), 1, atol=1e-8):
        raise ValueError("Unit slide directions required")
    if not np.allclose(p[:, 0], 0, atol=1e-9) or not np.allclose(a[:, 0], 0, atol=1e-9):
        raise ValueError("Base-relative inputs required")
    if not np.isfinite([knot_s, window_s, acceleration_scale, slide_scale, velocity_scale]).all():
        raise ValueError("Finite scales required")
    if min(knot_s, window_s, acceleration_scale, slide_scale, velocity_scale) <= 0:
        raise ValueError("Positive scales required")
    elapsed = t - t[0]
    knots = np.r_[np.zeros(4), np.arange(knot_s, elapsed[-1], knot_s), np.full(4, elapsed[-1])]
    count = len(knots) - 4
    spline = BSpline(knots, np.eye(count), 3, extrapolate=False)
    # First coefficient is identically zero: no fitted initial displacement.
    basis = spline(elapsed)[:, 1:]
    derivative = spline.derivative()(elapsed)[:, 1:]
    window = max(5, int(round(window_s / dt)) | 1)
    if window >= len(t):
        raise ValueError("Trial shorter than smoothing window")
    half = window // 2
    ix = np.arange(half, len(t) - half, max(1, int(round(0.05 / dt))))
    if len(ix) < 4:
        raise ValueError("Insufficient interior support")
    links, coefficients = e.shape[1], basis.shape[1]
    matrix = np.zeros((len(ix), links, 2, links * coefficients))
    for link in range(links):
        # Differentiate product e(t)s(t), retaining rotating-axis effects.
        product = e[:, link, :, None] * basis[:, None, :]
        dd = savgol_filter(product, window, 3, deriv=2, delta=dt, axis=0)[ix]
        matrix[:, link:, :, link * coefficients : (link + 1) * coefficients] = dd[:, None]
    baseline_dd = savgol_filter(p, window, 3, deriv=2, delta=dt, axis=0)[ix, 1:]
    measured = savgol_filter(a * 1000, window, 3, axis=0)[ix, 1:]
    rhs = measured - baseline_dd
    matrix_mean, rhs_mean = matrix.mean(0), rhs.mean(0)
    centered = matrix - matrix_mean
    rhs_centered = rhs - rhs_mean
    data_matrix = centered.reshape(-1, links * coefficients) / (acceleration_scale * np.sqrt(len(ix)))
    data_rhs = rhs_centered.ravel() / (acceleration_scale * np.sqrt(len(ix)))
    # Priors cover the entire trial, including endpoints not in derivative support.
    prior_ix = np.unique(np.r_[0, ix, len(t) - 1])
    amplitude = block_diag(*([basis[prior_ix] / (slide_scale * np.sqrt(len(prior_ix)))] * links))
    speed = block_diag(*([derivative[prior_ix] / (velocity_scale * np.sqrt(len(prior_ix)))] * links))
    full = np.vstack((data_matrix, amplitude, speed))
    target = np.r_[data_rhs, np.zeros(len(amplitude) + len(speed))]
    return InertialSlideSystem(
        t,
        p,
        e,
        basis,
        derivative,
        ix,
        centered,
        rhs_centered,
        matrix_mean,
        rhs_mean,
        full,
        target,
        acceleration_scale,
    )


def solve_system(system, *, bound_mm=10.0):
    if not np.isfinite(bound_mm) or bound_mm <= 0:
        raise ValueError("Positive finite slide bound required")
    result = lsq_linear(
        system.matrix, system.target, bounds=(-bound_mm, bound_mm), method="bvls", tol=1e-10, max_iter=200
    )
    if not result.success:
        raise ValueError(f"Bounded solver did not converge: {result.message}")
    links = system.directions.shape[1]
    coef = result.x.reshape(links, -1)
    slides = system.basis @ coef.T
    corrections = np.zeros_like(system.baseline)
    corrections[:, 1:] = np.cumsum(system.directions * slides[..., None], axis=1)
    points = system.baseline + corrections
    predicted = np.einsum("tncj,j->tnc", system.acceleration_design, result.x)
    bias = system.acceleration_rhs_mean - np.einsum("ncj,j->nc", system.acceleration_design_mean, result.x)
    diagnostics = {
        "success": True,
        "iterations": result.nit,
        "cost": result.cost,
        "optimality": result.optimality,
        "bound_mm": bound_mm,
        "coefficient_bound_fraction": float(np.mean(np.abs(coef) >= bound_mm - 1e-6)),
        "max_absolute_slide_mm": float(np.max(np.abs(slides))),
        "max_node_correction_mm": float(np.max(np.linalg.norm(corrections, axis=-1))),
        "acceleration_rms_before_mm_s2": float(np.sqrt(np.mean(system.acceleration_rhs**2))),
        "acceleration_rms_after_mm_s2": float(np.sqrt(np.mean((system.acceleration_rhs - predicted) ** 2))),
        "constant_acceleration_residual_mm_s2": bias,
    }
    return points, slides, coef, diagnostics
