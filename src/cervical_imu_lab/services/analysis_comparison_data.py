"""Compact, frozen comparison profiles. No estimation, fitting or gap filling."""

import warnings

import numpy as np

from .native_comparison.sources import DIRECTIONS, ORDER


def serial(values):
    a = np.asarray(values, float)
    return np.where(np.isfinite(a), a, None).tolist()


def seed_profiles(source):
    profiles = {}
    for name, angle in source.trial_series.items():
        summary = source.diagnostics.get("per_trial_summary", {}).get(name, {})
        profiles[name] = {
            "direction": DIRECTIONS.get(summary.get("direction"), "unknown"),
            "series": str(summary.get("series", name.split("_", 1)[0])),
            "imu_angle": serial(angle),
            "video_angle": serial(np.full(len(angle), np.nan)),
            "sensor_ids": list(ORDER),
            "imu_ends": serial(np.full((2, 8, 2), np.nan)),
            "video_ends": serial(np.full((2, 8, 2), np.nan)),
            "imu_displacement": serial(np.full((len(angle), 8), np.nan)),
            "video_displacement": serial(np.full((len(angle), 8), np.nan)),
        }
        # Retain IMU-only native data even when a Video clock/binding is absent.
        try:
            native = np.asarray(source.arrays[f"trial_native_time::{name}"], float)
            ids = tuple(summary.get("sensor_ids_base_to_tip") or source.diagnostics.get("sensor_ids", ()))
            p = np.array(source.arrays[f"trial_native_positions_mm::{name}"], float)[..., :2]
            if p.shape != (len(native), 8, 2) or set(ids) != set(ORDER):
                continue
            valid = source.arrays.get(f"trial_native_orientation_valid::{name}")
            if valid is not None:
                valid = np.asarray(valid, bool)
                if valid.shape != p.shape[:2]:
                    continue
                p[~valid.all(axis=1)] = np.nan
            p = p[:, [ids.index(s) for s in ORDER]]
            p -= p[:, :1]
            add_positions(profiles[name], "imu", native, p)
        except (KeyError, ValueError, TypeError):
            pass  # The unavailable array remains null, never a measured zero.
    return profiles


def add_positions(profile, modality, native, positions):
    from .paired_video_boxplots import _phase_trace

    time = np.asarray(native, float)
    p = np.asarray(positions, float)
    if len(time) < 2 or not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
        return
    profile[f"{modality}_ends"] = serial(p[[0, -1]])
    displacement = np.linalg.norm(p - p[:1], axis=2)
    values = np.column_stack(
        [_phase_trace(time, displacement[:, i], len(profile["imu_angle"]), False) for i in range(8)]
    )
    profile[f"{modality}_displacement"] = serial(values)
    # Separate common geometric angle for A28-A30; do not change the older
    # model-tangent/video-reference angle fields or their phase convention.
    from .analysis_repeatability_gap import chord_angle_profile

    profile[f"{modality}_chord_angle_chronological"] = serial(
        chord_angle_profile(time, p, len(profile["imu_angle"]))
    )
    from .legacy_chord_profiles import attach_chord_profile

    attach_chord_profile(profile, modality, time, p)


def validate_profiles(payload, analysis):
    if payload.get("profiles_schema") != 1:
        raise ValueError("This figure requires frozen comparison profiles; prepare it in Analysis")
    for branch in payload["branches"].values():
        profiles = branch.get("profiles", {})
        if set(profiles) != set(analysis.cohort_trial_ids):
            raise ValueError("Comparison profiles do not match the declared cohort")
        for row in profiles.values():
            n = len(row.get("imu_angle", []))
            if n < 2 or row.get("sensor_ids") != list(ORDER):
                raise ValueError("Invalid comparison phase or sensor identities")
            for field, shape in (
                ("imu_angle", (n,)),
                ("video_angle", (n,)),
                ("imu_ends", (2, 8, 2)),
                ("video_ends", (2, 8, 2)),
                ("imu_displacement", (n, 8)),
                ("video_displacement", (n, 8)),
            ):
                value = np.asarray(row.get(field), float)
                if value.shape != shape or np.isinf(value).any():
                    raise ValueError(f"Invalid frozen comparison array: {field}")
                if field.endswith("displacement") and (value < 0).any():
                    raise ValueError("Displacement magnitudes cannot be negative")
            if row.get("direction") not in {"flexion", "extension", "unknown"}:
                raise ValueError("Invalid movement direction")
            if "video_local_tangent_change_deg" in row:
                from .video_local_tangents import METHOD

                tangent = np.asarray(row["video_local_tangent_change_deg"], float)
                if (tangent.shape != (8,) or np.isinf(tangent).any()
                        or (np.abs(tangent) >= 180).any()
                        or row.get("video_local_tangent_method") != METHOD):
                    raise ValueError("Invalid frozen Video local-tangent changes or method")
    return payload


def summarize(values):
    """Pointwise median and quartiles; unavailable support remains NaN."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(np.asarray(values, float), [25, 50, 75], axis=0)


def paired_difference(row, field):
    # Difference before aggregation. NaN propagates from either modality.
    return np.asarray(row[f"imu_{field}"], float) - np.asarray(row[f"video_{field}"], float)
