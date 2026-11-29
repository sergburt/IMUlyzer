"""Offline raw-IMU displacement diagnostic; no video-motion inputs or production use."""

import numpy as np
from scipy.integrate import cumulative_trapezoid

from .rotations import quaternion_to_matrix


def common_frame_force(acceleration, quaternions, axes, quiet, *, normalize_g=False):
    """Resolve yaw by a shared signed horizontal functional-axis hypothesis."""
    acc = np.asarray(acceleration, float)
    q = np.asarray(quaternions, float)
    axes = np.asarray(axes, float)
    if acc.ndim != 3 or acc.shape[-1] != 3 or q.shape != acc.shape[:-1] + (4,):
        raise ValueError("Expected aligned (time,sensor,3) acceleration and wxyz quaternions")
    if axes.shape != acc.shape[1:] or not np.isfinite(acc).all() or not np.isfinite(q).all():
        raise ValueError("Missing inputs are not bridged")
    if not np.isfinite(axes).all() or len(quiet) < 3:
        raise ValueError("Finite axes and at least three quiet samples required")
    gains = np.ones(acc.shape[1])
    if normalize_g:
        gains = 9.80665 / np.median(np.linalg.norm(acc[quiet], axis=-1), axis=0)
    rotations = quaternion_to_matrix(q)
    world_axes = np.einsum("tnij,nj->tni", rotations, axes)
    horizontal = np.mean(world_axes[quiet, :, :2], axis=0)
    if np.any(np.linalg.norm(horizontal, axis=-1) < 0.5):
        raise ValueError("Functional-axis horizontal direction is insufficiently defined")
    yaw = np.pi / 2 - np.arctan2(horizontal[:, 1], horizontal[:, 0])
    force = np.einsum("tnij,tnj->tni", rotations, acc * gains[None, :, None])
    x = np.cos(yaw)[None, :] * force[..., 0] - np.sin(yaw)[None, :] * force[..., 1]
    z = force[..., 2] - 9.80665
    return np.stack((x, z), axis=-1), yaw, gains


def relative_acceleration(force, quiet, *, remove_quiet_offset):
    f = np.asarray(force, float)
    offset = np.mean(f[quiet], axis=0) if remove_quiet_offset else np.zeros(f.shape[1:])
    corrected = f - offset
    return corrected - corrected[:, :1], offset


def integrate_relative(time, acceleration, reference_mm, velocity_window, *, second_window=None):
    """Zero mean velocity in declared windows; no endpoint position constraint."""
    t = np.asarray(time, float)
    a = np.asarray(acceleration, float)
    ref = np.asarray(reference_mm, float)
    if t.ndim != 1 or len(t) < 3 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Finite, increasing native timestamps required")
    if a.shape != (len(t), *ref.shape) or ref.ndim != 2 or ref.shape[-1] != 2:
        raise ValueError("Shape mismatch")
    if not np.isfinite(a).all() or not np.isfinite(ref).all():
        raise ValueError("Cannot integrate missing observations")
    first = np.asarray(velocity_window, int)
    if len(first) < 3 or first.min() < 0 or first.max() >= len(t):
        raise ValueError("Invalid zero-velocity interval")
    velocity = cumulative_trapezoid(a, t, axis=0, initial=0)
    bias = np.zeros_like(ref)
    if second_window is not None:
        last = np.asarray(second_window, int)
        if len(last) < 3 or last.min() <= first.max() or last.max() >= len(t):
            raise ValueError("Ordered, disjoint zero-velocity intervals required")
        separation = t[last].mean() - t[first].mean()
        bias = (velocity[last].mean(axis=0) - velocity[first].mean(axis=0)) / separation
        velocity -= (t - t[0])[:, None, None] * bias
    velocity -= velocity[first].mean(axis=0)
    displacement = cumulative_trapezoid(velocity, t, axis=0, initial=0)
    points = ref[None, :, :] + 1000 * displacement
    return points, velocity, bias


def quiet_window_check(acceleration, corrected_gyro, indices):
    acc, gyro = np.asarray(acceleration)[indices], np.asarray(corrected_gyro)[indices]
    rms = np.rad2deg(np.sqrt(np.mean(np.sum(gyro**2, axis=-1), axis=0)))
    std = np.linalg.norm(np.std(acc, axis=0), axis=-1)
    norm = np.median(np.linalg.norm(acc, axis=-1), axis=0) / 9.80665
    return {
        "accepted": bool(np.all(rms <= 5) and np.all(std <= 0.05)
                         and np.all((norm >= 0.75) & (norm <= 1.25))),
        "gyro_rms_deg_s": rms.tolist(), "acc_vector_std_m_s2": std.tolist(),
        "median_norm_g": norm.tolist(),
    }
