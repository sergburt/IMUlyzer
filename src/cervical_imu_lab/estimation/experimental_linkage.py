"""Opt-in, video-calibrated effective linkage experiment; NOT a production estimator.

For each link, reference vector d=L*u and effective midpoint lever c=L*(a*u+b*Ju),
the trial-relative model is R(phi_left)*(d/2+c)-R(phi_right)*(-d/2+c).
It reproduces reference geometry and common rigid rotations exactly. Coefficients
are shared in the reference-chord basis across training trials: this is an
empirical transfer assumption, not identified physical CAD pivot geometry.
"""

from dataclasses import dataclass

import numpy as np

from cervical_imu_lab.estimation.curve import _integrate_segments


@dataclass(frozen=True)
class CalibrationTrial:
    trial_id: str
    reference_mm: np.ndarray
    holder_change_rad: np.ndarray
    centres_mm: np.ndarray


@dataclass(frozen=True)
class LinkageFit:
    coefficients: np.ndarray
    training_trial_ids: tuple[str, ...]
    differential_excitation: np.ndarray
    bound_active: np.ndarray
    ridge: float
    maximum_lever_ratio: float


def _inputs(reference, changes):
    p = np.asarray(reference, float)
    phi = np.asarray(changes, float)
    if (
        p.ndim != 2
        or p.shape[1] != 2
        or len(p) < 3
        or not np.isfinite(p).all()
        or phi.ndim != 2
        or phi.shape[1] != len(p)
    ):
        raise ValueError("Finite reference geometry and matching angle columns required")
    d = np.diff(p, axis=0)
    length = np.linalg.norm(d, axis=1)
    if np.any(length <= 1e-9):
        raise ValueError("Zero reference link")
    unit = d / length[:, None]
    normal = np.stack((-unit[:, 1], unit[:, 0]), axis=1)
    mean = 0.5 * (phi[:, :-1] + phi[:, 1:])
    half_diff = 0.5 * (phi[:, :-1] - phi[:, 1:])
    return p, phi, d, length, unit, normal, mean, half_diff


def fit_linkage(trials, *, held_out_trial_id, ridge=1e-3, maximum_lever_ratio=2.0):
    """Equal-trial weighted, bounded ridge fit using TRAINING video only.

    The held-out identity must be supplied so accidental inclusion fails closed.
    The ridge and radius are predeclared regularization, not anatomical bounds.
    Missing frames never become zero. A completely unexcited link is unavailable.
    """
    trials = tuple(trials)
    ids = tuple(t.trial_id for t in trials)
    if not held_out_trial_id or held_out_trial_id in ids or len(set(ids)) != len(ids):
        raise ValueError("Held-out trial must be excluded and training IDs unique")
    if len(trials) < 2:
        raise ValueError("At least two training trials required")
    if not np.isfinite([ridge, maximum_lever_ratio]).all() or ridge < 0 or maximum_lever_ratio <= 0:
        raise ValueError("Invalid linkage regularization")
    numerator, excitation = None, None
    for trial in trials:
        p, phi, d, length, unit, normal, mean, half = _inputs(trial.reference_mm, trial.holder_change_rad)
        obs = np.asarray(trial.centres_mm, float)
        if obs.shape != (len(phi), len(p), 2):
            raise ValueError("Training centres do not match angles")
        delta = np.diff(obs, axis=1)
        valid = np.isfinite(phi).all(axis=1) & np.isfinite(obs).all(axis=(1, 2))
        valid &= (np.linalg.norm(delta, axis=-1) > 1e-9).all(axis=1)
        if not valid.any():
            raise ValueError(f"No observed full-chain training frames: {trial.trial_id}")
        delta, mean, half = delta[valid], mean[valid], half[valid]
        # Rotate observed vector back by common holder motion, then express in
        # the initial link frame. In this frame J*c/L = [-b, a].
        c, s = np.cos(mean), np.sin(mean)
        local = np.stack(
            (c * delta[..., 0] + s * delta[..., 1], -s * delta[..., 0] + c * delta[..., 1]), axis=-1
        )
        residual = (local - np.cos(half)[..., None] * d) / length[None, :, None]
        target = np.stack(((residual * normal).sum(-1), -(residual * unit).sum(-1)), axis=-1)
        weight = 2 * np.sin(half)
        num = (weight[..., None] * target).mean(axis=0)
        exc = (weight**2).mean(axis=0)
        if numerator is None:
            numerator, excitation = np.zeros_like(num), np.zeros_like(exc)
        if numerator.shape != num.shape:
            raise ValueError("Training sensor counts differ")
        numerator += num / len(trials)
        excitation += exc / len(trials)
    if np.any(excitation <= 1e-12):
        raise ValueError("Unidentifiable link: no differential holder rotation")
    coef = numerator / (excitation[:, None] + ridge)
    norm = np.linalg.norm(coef, axis=1)
    active = norm > maximum_lever_ratio
    coef *= np.minimum(1.0, maximum_lever_ratio / np.maximum(norm, 1e-30))[:, None]
    for array in (coef, excitation, active):
        array.setflags(write=False)
    return LinkageFit(coef, ids, np.sqrt(excitation), active, ridge, maximum_lever_ratio)


def reconstruct_linkage(reference, changes, fit, *, fixed_lengths=False):
    """Prediction needs only frozen calibration, initial geometry and angles.

    No test video positions, timestamp fitting, endpoint constraints, per-frame
    gains, or output-angle clipping. Missing/degenerate chains stay NaN.
    """
    p, phi, d, length, unit, normal, mean, half = _inputs(reference, changes)
    coef = np.asarray(fit.coefficients, float)
    if coef.shape != (len(d), 2) or not np.isfinite(coef).all():
        raise ValueError("Invalid linkage coefficients")
    lever = length[:, None] * (coef[:, :1] * unit + coef[:, 1:] * normal)
    jlever = np.stack((-lever[:, 1], lever[:, 0]), axis=1)
    local = np.cos(half)[..., None] * d + 2 * np.sin(half)[..., None] * jlever
    c, s = np.cos(mean), np.sin(mean)
    increments = np.stack(
        (c * local[..., 0] - s * local[..., 1], s * local[..., 0] + c * local[..., 1]), axis=-1
    )
    norms = np.linalg.norm(increments, axis=-1)
    valid = np.isfinite(phi).all(axis=1) & (norms > 1e-9).all(axis=1)
    if fixed_lengths:
        increments = (
            increments
            * np.divide(length[None, :], norms, out=np.full_like(norms, np.nan), where=norms > 1e-9)[
                ..., None
            ]
        )
    out = np.zeros((len(phi), len(p), 2))
    out[:, 1:] = np.cumsum(increments, axis=1)
    out[~valid] = np.nan
    return out


def reconstruct_mean(reference, changes):
    """Existing discrete rule with the same supplied angles, for a fair control."""
    p, phi, d, length, _, _, mean, _ = _inputs(reference, changes)
    segment = np.arctan2(d[:, 1], d[:, 0])
    out = _integrate_segments(length, segment + mean)
    out[~np.isfinite(phi).all(axis=1)] = np.nan
    return out
