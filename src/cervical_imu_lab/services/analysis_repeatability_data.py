"""Frozen A21/A22/A26/A27 inputs; no estimation, filling, or source mutation."""

import warnings
from dataclasses import asdict

import numpy as np

from .analysis_comparison_data import serial
from .icc_statistics import icc_absolute_agreement_single, spatial_profile_icc_observations
from .native_comparison.sources import ORDER


def angle_loto(profiles):
    """Modality-specific peers within series/direction; complete traces only."""
    records, excluded = [], []
    for modality in ("imu", "video"):
        eligible = {}
        for name, row in profiles.items():
            a = np.asarray(row[f"{modality}_angle"], float)
            if np.isfinite(a).all():
                eligible[name] = a
            else:
                excluded.append(
                    {
                        "trial_id": name,
                        "modality": modality,
                        "reason": "Missing or incomplete angle phase observations",
                    }
                )
        for name, a in eligible.items():
            row = profiles[name]
            peers = [
                p
                for p in eligible
                if p != name
                and (profiles[p]["series"], profiles[p]["direction"]) == (row["series"], row["direction"])
            ]
            if not peers:
                excluded.append(
                    {
                        "trial_id": name,
                        "modality": modality,
                        "reason": "No other complete trial in this series/direction",
                    }
                )
                continue
            records.append(
                {
                    "trial_id": name,
                    "series": row["series"],
                    "direction": row["direction"],
                    "modality": modality,
                    "peer_trial_ids": peers,
                    "signed_difference_deg": serial(
                        a - np.median(np.stack([eligible[p] for p in peers]), axis=0)
                    ),
                }
            )
    return records, excluded


def displacement_heatmap(profiles):
    panels = {}
    for direction in ("flexion", "extension"):
        pairs = []
        for name, row in profiles.items():
            if row["direction"] != direction:
                continue
            a = np.asarray(row["imu_displacement"], float)
            b = np.asarray(row["video_displacement"], float)
            difference = np.abs(a - b)
            if np.isfinite(difference).any():
                pairs.append({"trial_id": name, "absolute_difference_mm": serial(difference)})
        if pairs:
            stack = np.asarray([p["absolute_difference_mm"] for p in pairs], float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                median = np.nanmedian(stack, axis=0)
            support = np.isfinite(stack).sum(axis=0)
        else:
            n = len(next(iter(profiles.values()))["imu_angle"]) if profiles else 2
            median, support = np.full((n, 8), np.nan), np.zeros((n, 8), int)
        panels[direction] = {
            "pairs": pairs,
            "median_absolute_difference_mm": serial(median),
            "paired_support": support.tolist(),
        }
    return panels


def video_icc(profiles, imu_rows):
    """Separate Video ICCs with the same sensor targets; no global-angle fallback."""
    from .video_local_tangents import METHOD

    rows = []
    for imu in imu_rows:
        names, columns, excluded = [], [], []
        angle = imu["metric"] == "endpoint_local_tangent_change_profile"
        for name in imu["trial_ids"]:
            row = profiles.get(name)
            if row is None:
                excluded.append({"trial_id": name, "reason": "Video profile unavailable"})
                continue
            indexes = [row["sensor_ids"].index(s) for s in imu["target_sensor_ids"]]
            if angle:
                changes = np.asarray(row.get("video_local_tangent_change_deg"), float)
                available = (
                    row.get("video_local_tangent_method") == METHOD
                    and changes.shape == (8,)
                    and np.isfinite(changes[indexes]).all()
                )
                values = changes[indexes] if available else None
                missing = "Comparable per-sensor Video tangent endpoints unavailable or incomplete"
            else:
                p = np.asarray(row["video_ends"], float)
                available = p.shape == (2, 8, 2) and np.isfinite(p[:, indexes]).all()
                values = np.linalg.norm(p[1, indexes] - p[0, indexes], axis=1) if available else None
                missing = "Video displacement endpoints unavailable or incomplete"
            if available:
                names.append(name)
                columns.append(values)
            else:
                excluded.append({"trial_id": name, "reason": missing})
        reason = (
            ("Comparable per-sensor Video tangent field unavailable" if angle else "Video unavailable")
            if not names
            else ""
        )
        values = np.stack(columns, axis=1) if columns else None
        computation = None
        if not reason:
            try:
                computation = asdict(icc_absolute_agreement_single(values))
            except ValueError as exc:
                reason = str(exc)
        if reason:
            reason = (
                f"{imu['series']} · {imu['movement']} · {imu['metric']} · Video · "
                f"trials {', '.join(names or imu['trial_ids'])}: {reason}"
            )
        rows.append(
            {
                "series": imu["series"],
                "movement": imu["movement"],
                "metric": imu["metric"],
                "unit": imu["unit"],
                "modality": "video",
                "trial_ids": names,
                "excluded_trials": excluded,
                "estimand": METHOD if angle else "endpoint_displacement_magnitude",
                "target_sensor_ids": imu["target_sensor_ids"],
                "values": serial(values) if values is not None else None,
                "computation": computation,
                "unavailable_reason": reason,
            }
        )
    return rows


def build_repeatability_comparison(result, figure_id, analysis, payload):
    from .analysis_selection import _project_validated_result
    from .estimator_branches import iter_estimator_branches

    branches = {}
    sources = iter_estimator_branches(result) if analysis.estimator_branch_ids else {"primary": result}
    for branch_id, data in payload["branches"].items():
        profiles = data["profiles"]
        out = {"missing": data.get("missing", {}), "profiles": profiles}
        if figure_id in {"within_stratum_differences", "phase_angle_repeatability"}:
            out["angle_loto"], out["excluded"] = angle_loto(profiles)
        elif figure_id == "comparison_sensor_phase_heatmap":
            out["heatmap"] = displacement_heatmap(profiles)
        else:
            source = _project_validated_result(sources[branch_id], analysis)
            rows = []
            for observation in spatial_profile_icc_observations(source):
                row = asdict(observation)
                row["values"] = serial(row["values"])
                rows.append({**row, "modality": "imu"})
            out["icc"] = rows + video_icc(profiles, rows)
        branches[branch_id] = out
    return {
        "schema": "cervical_imu_lab.analysis_repeatability_comparison.v1",
        "repeatability_comparison": True,
        "figure_id": figure_id,
        "run_id": result.run_id,
        "source_sha256": analysis.source_sha256,
        "video_sources_sha256": analysis.video_sources_sha256,
        "analysis_specification": analysis.canonical_payload(),
        "visible_trial_ids": list(analysis.visible_trial_ids),
        "cohort_trial_ids": list(analysis.cohort_trial_ids),
        "branches": branches,
        "sensor_ids": list(ORDER),
        "phase_policy": "E-to-F" if figure_id == "phase_angle_repeatability" else "chronological",
        "definitions": {
            "angle_loto": "trial minus median of own modality/series/direction peers; complete traces only",
            "heatmap": "median of per-trial absolute IMU-minus-Video displacement-magnitude differences, mm",
            "icc_angle": "chronological local tangent end minus start; S8 excluded",
            "icc_video_angle": (
                "Observed-centre geometric tangents: central chords internally, one-sided at tips; "
                "signed principal chronological endpoint rotation (-180,180) deg. "
                "Not the smoothed IMU model tangent; no holder/global-angle substitution."
            ),
            "icc_displacement": "chronological endpoint displacement magnitude; S8 excluded",
            "limitations": (
                "Within-session descriptive results, not independent accuracy. "
                "IMU and Video angle spatial support differs."
            ),
        },
        "paired_video": payload,
    }
