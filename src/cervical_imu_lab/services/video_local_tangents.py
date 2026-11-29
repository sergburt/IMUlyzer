"""Endpoint local chain angles from strictly observed, anatomical XY centres.

This is a geometric chord proxy, not holder orientation or a fitted IMU tangent.
Inputs must be chronological and already transformed to anterior +X/cranial +Y.
"""

import numpy as np

from cervical_imu_lab.video.comparison import chain_tangent_angles_deg, wrap_angle_difference_deg

METHOD = "observed_centre_chain_central_chord_endpoint_change_v1"


def endpoint_tangent_change(points):
    """Return one signed principal endpoint rotation per node; no missing fills.

    Interior node i uses i-1 to i+1; end nodes use one-sided chords. Require the
    node itself and its neighbours at both endpoints, plus noncollapsed adjacent
    segments. Principal changes lie in (-180, 180); ambiguous half-turns are missing.
    Intermediate gaps cannot create endpoint observations or be unwrapped across.
    """
    p = np.asarray(points, float)
    if p.ndim != 3 or p.shape[0] < 2 or p.shape[1:] != (8, 2):
        return np.full(8, np.nan)
    ends = p[[0, -1]]
    angles = chain_tangent_angles_deg(ends)
    valid = np.zeros((2, 8), bool)
    for i in range(8):
        lo, hi = max(0, i - 1), min(7, i + 1)
        local = ends[:, lo : hi + 1]
        valid[:, i] = (
            np.isfinite(local).all(axis=(1, 2))
            & (np.linalg.norm(np.diff(local, axis=1), axis=-1) > 1e-12).all(axis=1)
            & (np.linalg.norm(ends[:, hi] - ends[:, lo], axis=-1) > 1e-12)
        )
    change = wrap_angle_difference_deg(angles[1] - angles[0])
    change[~valid.all(axis=0) | np.isclose(np.abs(change), 180, rtol=0, atol=1e-9)] = np.nan
    return change
