"""Opt-in bidirectional, posture-calibrated sliding; not a contact simulator.

Slide axis is supplied from projected CAD geometry. No test centre coordinates
are accepted by predict(). Gravity-retaining angles are required: this empirical
posture prior is not invariant to subtracting time-varying base rotation.
"""

from dataclasses import dataclass

import numpy as np

from .experimental_linkage import reconstruct_mean


@dataclass(frozen=True)
class SlidingTrial:
    trial_id: str
    reference_mm: np.ndarray
    changes_rad: np.ndarray
    initial_axis_rad: np.ndarray
    centres_mm: np.ndarray


@dataclass(frozen=True)
class SlidingFit:
    coefficients_mm_per_rad: np.ndarray
    training_ids: tuple[str, ...]
    feature_rms_rad: np.ndarray
    singular_values: np.ndarray
    ridge: float


def design(changes, initial_axis):
    phi = np.asarray(changes, float)
    axis = np.asarray(initial_axis, float)
    if phi.ndim != 2 or phi.shape[1] < 3 or axis.shape != (phi.shape[1],):
        raise ValueError("One frozen CAD-axis angle per ordered holder required")
    if not np.isfinite(axis).all():
        raise ValueError("Initial CAD axes must be finite")
    mean = 0.5 * (phi[:, :-1] + phi[:, 1:])
    adjacent = phi[:, 1:] - phi[:, :-1]
    differential = np.broadcast_to((phi[:, -1] - phi[:, 0])[:, None], mean.shape)
    features = np.stack((mean, adjacent, differential), axis=-1)
    # Each outgoing link slides along the lower holder's rotated front/back axis.
    angle = axis[:-1] + phi[:, :-1]
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    return features, direction


def fit_sliding(trials, *, held_out_id, ridge=0.01):
    trials = tuple(trials)
    ids = tuple(t.trial_id for t in trials)
    if not held_out_id or held_out_id in ids or len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError("Need distinct training trials excluding the held-out trial")
    if not np.isfinite(ridge) or ridge < 0:
        raise ValueError("Invalid ridge")
    gram, rhs = None, None
    for trial in trials:
        baseline = reconstruct_mean(trial.reference_mm, trial.changes_rad)
        features, direction = design(trial.changes_rad, trial.initial_axis_rad)
        target = np.asarray(trial.centres_mm, float)
        if target.shape != baseline.shape:
            raise ValueError("Target and prediction geometry differ")
        valid = np.isfinite(baseline).all(axis=(1, 2)) & np.isfinite(target).all(axis=(1, 2))
        valid &= (np.linalg.norm(np.diff(target, axis=1), axis=-1) > 1e-9).all(axis=1)
        if not valid.any():
            raise ValueError("No complete observed training frames")
        residual = np.diff(target[valid] - baseline[valid], axis=1)
        y = (residual * direction[valid]).sum(-1)
        x = features[valid]
        g = np.einsum("tli,tlj->lij", x, x) / len(x)
        b = np.einsum("tli,tl->li", x, y) / len(x)
        if gram is None:
            gram, rhs = np.zeros_like(g), np.zeros_like(b)
        if gram.shape != g.shape:
            raise ValueError("Training sensor count mismatch")
        gram += g / len(trials)
        rhs += b / len(trials)
    if np.any(np.trace(gram, axis1=1, axis2=2) <= 1e-12):
        raise ValueError("No posture excitation; sliding not identifiable")
    coef = np.linalg.solve(gram + ridge * np.eye(3), rhs[..., None])[..., 0]
    excitation = np.sqrt(np.diagonal(gram, axis1=1, axis2=2))
    singular = np.sqrt(np.maximum(np.linalg.eigvalsh(gram), 0))
    for array in (coef, excitation, singular):
        array.setflags(write=False)
    return SlidingFit(coef, ids, excitation, singular, ridge)


def predict_sliding(reference, changes, initial_axis, fit):
    baseline = reconstruct_mean(reference, changes)
    features, direction = design(changes, initial_axis)
    coef = np.asarray(fit.coefficients_mm_per_rad, float)
    if coef.shape != features.shape[1:] or not np.isfinite(coef).all():
        raise ValueError("Invalid sliding coefficients")
    slide = np.einsum("tli,li->tl", features, coef)
    increments = np.diff(baseline, axis=1) + slide[..., None] * direction
    valid = np.isfinite(increments).all(axis=(1, 2))
    valid &= (np.linalg.norm(increments, axis=-1) > 1e-9).all(axis=1)
    positions = np.zeros_like(baseline)
    positions[:, 1:] = np.cumsum(increments, axis=1)
    positions[~valid], slide[~valid] = np.nan, np.nan
    return positions, slide
