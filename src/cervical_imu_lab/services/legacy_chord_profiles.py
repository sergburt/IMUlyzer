"""Legacy chord fields retained only to preserve standard saved-payload identities.

These optional fields were included in shared standard-figure payloads. Keep
their exact values and names for cache compatibility; no X figures are exposed.
"""

import numpy as np

from .analysis_comparison_data import serial

METHOD = "matched_endpoint_chord_start_change_v1"


def freeze_chord_profile(time, points, count):
    from .paired_video_boxplots import _phase_trace

    t, p = np.asarray(time, float), np.asarray(points, float)
    blank = dict(
        method=METHOD,
        change_deg=[None] * count,
        initial_posture_deg=None,
        native_complete=False,
        unavailable_reason="Native endpoint centres unavailable",
    )
    if (
        t.ndim != 1
        or len(t) < 2
        or count < 2
        or p.shape != (len(t), 8, 2)
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
    ):
        return blank
    a, b = p[:, 1] - p[:, 0], p[:, 7] - p[:, 6]
    valid = (
        np.isfinite(a).all(axis=1)
        & np.isfinite(b).all(axis=1)
        & (np.linalg.norm(a, axis=1) > 1e-9)
        & (np.linalg.norm(b, axis=1) > 1e-9)
    )
    if not valid[0]:
        return {**blank, "unavailable_reason": "Recorded-start endpoint chords missing or collapsed"}
    angle = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1))
    # Shortest signed change from the same recorded instant. A jump across the
    # +/-180 branch is not interpolated or silently unwrapped across missing data.
    delta = np.rad2deg(np.arctan2(np.sin(angle - angle[0]), np.cos(angle - angle[0])))
    delta[~valid] = np.nan
    jumps = np.flatnonzero(np.abs(np.diff(delta)) > 180)
    if len(jumps):
        return {
            **blank,
            "initial_posture_deg": float(np.rad2deg(angle[0])),
            "unavailable_reason": "Angle-change branch crossing; continuous rotation is ambiguous",
        }
    sampled = _phase_trace(t, delta, count, False)
    return dict(
        method=METHOD,
        change_deg=serial(sampled),
        initial_posture_deg=float(np.rad2deg(angle[0])),
        native_complete=bool(valid.all()),
        unavailable_reason="" if valid.all() else "Missing native endpoint chords; gaps retained",
    )


def attach_chord_profile(profile, modality, time, points):
    profile[f"{modality}_experimental_chord"] = freeze_chord_profile(time, points, len(profile["imu_angle"]))
