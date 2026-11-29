"""Small scalar-first quaternion toolkit with explicit sensor-to-world convention."""

from __future__ import annotations

import numpy as np


def normalize_quaternion(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm <= 1e-15):
        raise ValueError("cannot normalize a zero quaternion")
    result = q / norm
    # Resolve the q/-q representation deterministically.
    result = np.where(result[..., :1] < 0, -result, result)
    return result


def quaternion_multiply(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    lw, lx, ly, lz = np.moveaxis(left, -1, 0)
    rw, rx, ry, rz = np.moveaxis(right, -1, 0)
    return np.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        axis=-1,
    )


def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
    result = np.asarray(q, dtype=np.float64).copy()
    result[..., 1:] *= -1.0
    return result


def rotvec_to_quaternion(rotvec: np.ndarray) -> np.ndarray:
    rotvec = np.asarray(rotvec, dtype=np.float64)
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.empty_like(angle)
    small = angle < 1e-8
    scale[small] = 0.5 - (angle[small] ** 2) / 48.0
    scale[~small] = np.sin(half[~small]) / angle[~small]
    return normalize_quaternion(np.concatenate((np.cos(half), rotvec * scale), axis=-1))


def quaternion_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = normalize_quaternion(q)
    vector = q[..., 1:]
    vector_norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(vector_norm, np.clip(q[..., :1], -1.0, 1.0))
    scale = np.empty_like(vector_norm)
    small = vector_norm < 1e-10
    scale[small] = 2.0
    scale[~small] = angle[~small] / vector_norm[~small]
    return vector * scale


def quaternion_to_matrix(q: np.ndarray) -> np.ndarray:
    q = normalize_quaternion(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def rotate_vector(q: np.ndarray, vector: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", quaternion_to_matrix(q), np.asarray(vector))


def quaternion_from_two_vectors(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if dot > 1.0 - 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if dot < -1.0 + 1e-12:
        basis = np.array([1.0, 0.0, 0.0])
        if abs(source[0]) > 0.8:
            basis = np.array([0.0, 1.0, 0.0])
        axis = np.cross(source, basis)
        axis /= np.linalg.norm(axis)
        return np.concatenate(([0.0], axis))
    cross = np.cross(source, target)
    return normalize_quaternion(np.concatenate(([1.0 + dot], cross)))


def relative_quaternion(initial: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return the rotation from the initial sensor frame to the current frame."""

    return normalize_quaternion(quaternion_multiply(quaternion_conjugate(initial), current))

