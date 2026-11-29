"""A28-A31: matched-peer differences in repeatability, not cross-modal error."""

import numpy as np

from .analysis_comparison_data import serial
from .native_comparison.sources import ORDER


def chord_angle_profile(time, points, count):
    """Initial-relative endpoint chord angle on chronological elapsed phase.

    Complete native support required: even a gap between display samples
    disqualifies the angle, rather than disappearing during resampling.
    """
    t, p = np.asarray(time, float), np.asarray(points, float)
    unavailable = np.full(count, np.nan)
    if (
        p.shape != (len(t), 8, 2)
        or len(t) < 2
        or not np.isfinite(t).all()
        or not np.all(np.diff(t) > 0)
        or not np.isfinite(p).all()
    ):
        return unavailable
    links = np.diff(p, axis=1)
    if not (np.linalg.norm(links, axis=-1) > 1e-9).all():
        return unavailable
    a, b = links[:, 0], links[:, -1]
    net = np.unwrap(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1)))
    return np.interp(np.linspace(t[0], t[-1], count), t, np.rad2deg(net - net[0]))


def matched_gaps(profiles, *, vector=False):
    """Identical complete paired cohort and peers within each series/direction."""
    eligible, excluded, records = {}, [], []
    for name, row in profiles.items():
        reason = ""
        values = {}
        if row.get("sensor_ids") != list(ORDER):
            raise ValueError("Repeatability gap requires identified S8-to-S1 coordinates")
        if row.get("direction") not in {"flexion", "extension"}:
            reason = "Unknown movement direction"
        for modality in ("imu", "video"):
            field = f"{modality}_ends" if vector else f"{modality}_chord_angle_chronological"
            v = np.asarray(row.get(field, []), float)
            shape = (2, 8, 2) if vector else (len(row["imu_angle"]),)
            if v.shape != shape or not np.isfinite(v).all():
                quantity = "metric endpoints" if vector else "native chord angles"
                reason = reason or f"Missing/incomplete {modality} {quantity}"
                continue
            if vector:
                # Frame translations cannot contribute to anchored displacement.
                v = v - v[:, :1]
                v = v[1] - v[0]
            values[modality] = v
        if reason:
            excluded.append({"trial_id": name, "reason": reason})
        else:
            eligible[name] = values
    for name, values in eligible.items():
        row = profiles[name]
        peers = [
            p
            for p in eligible
            if p != name
            and (profiles[p]["series"], profiles[p]["direction"]) == (row["series"], row["direction"])
        ]
        if not peers:
            excluded.append(
                {"trial_id": name, "reason": "No other complete paired trial in this series/direction"}
            )
            continue
        residual = {
            m: values[m] - np.median(np.stack([eligible[p][m] for p in peers]), axis=0)
            for m in ("imu", "video")
        }
        record = {
            "trial_id": name,
            "series": row["series"],
            "direction": row["direction"],
            "peer_trial_ids": peers,
        }
        if vector:
            norms = {m: np.linalg.norm(v, axis=1) for m, v in residual.items()}
            record.update(
                imu_vector_residual_xy_mm=serial(residual["imu"]),
                video_vector_residual_xy_mm=serial(residual["video"]),
                imu_vector_deviation_mm=serial(norms["imu"]),
                video_vector_deviation_mm=serial(norms["video"]),
                sensor_gap_mm=serial(norms["imu"] - norms["video"]),
            )
        else:
            rms = {m: float(np.sqrt(np.mean(v**2))) for m, v in residual.items()}
            record.update(
                imu_loto_deg=serial(residual["imu"]),
                video_loto_deg=serial(residual["video"]),
                signed_gap_deg=serial(residual["imu"] - residual["video"]),
                magnitude_gap_deg=serial(np.abs(residual["imu"]) - np.abs(residual["video"])),
                imu_loto_rmse_deg=rms["imu"],
                video_loto_rmse_deg=rms["video"],
                rmse_difference_deg=rms["imu"] - rms["video"],
            )
        records.append(record)
    return records, excluded


def build_repeatability_gap(result, figure_id, analysis, payload):
    if payload.get("repeatability_gap_schema") != 1:
        raise ValueError("Common chord profiles unavailable in this older snapshot; prepare in Analysis")
    branches = {}
    for name, branch in payload["branches"].items():
        records, excluded = matched_gaps(branch["profiles"], vector=figure_id == "repeatability_vector_gap")
        branches[name] = {
            "records": records,
            "excluded": excluded,
            "missing": branch.get("missing", {}),
            "provenance": branch.get("provenance", {}),
        }
    return {
        "schema": "cervical_imu_lab.repeatability_gap.v1",
        "repeatability_gap": True,
        "figure_id": figure_id,
        "run_id": result.run_id,
        "source_sha256": analysis.source_sha256,
        "video_sources_sha256": analysis.video_sources_sha256,
        "analysis_specification": analysis.canonical_payload(),
        "visible_trial_ids": list(analysis.visible_trial_ids),
        "cohort_trial_ids": list(analysis.cohort_trial_ids),
        "branches": branches,
        "sensor_ids": list(ORDER),
        "phase_policy": "chronological",
        "definitions": {
            "angle": "Unwrapped tip chord minus base chord, initial-relative, same in both modalities",
            "peers": "Identical complete paired trial IDs within series/direction; own modality peer median",
            "signed": "r_IMU - r_Video",
            "magnitude": "abs(r_IMU) - abs(r_Video)",
            "rmse": "sqrt(mean(r_IMU**2)) - sqrt(mean(r_Video**2))",
            "vector": "Difference of norms of start-to-end displacement minus componentwise peer median",
            "limits": "Within-session repeatability, not accuracy; IQR is not a confidence interval",
            "visibility": "Hidden trials remain in peer and summary statistics",
        },
    }
