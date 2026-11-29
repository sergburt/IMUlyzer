"""Descriptive timing perturbations of frozen IMU/video evidence, not alignment fitting."""

from concurrent.futures import CancelledError
from datetime import UTC, datetime
from threading import Event

import numpy as np

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services.estimator_branches import branch_result, primary_branch_id
from cervical_imu_lab.services.preview_snapshot import verified_preview_snapshot
from cervical_imu_lab.video.measurement_dataset import json_safe, tracking_from_dataset
from cervical_imu_lab.video.shared_comparison import _video_positions, endpoint_link_angles
from cervical_imu_lab.video.trial_alignment import tracked_pose_at_times

from .native_comparison.sources import ORDER, _reference_time, frame_mode, prepare_bundle
from .paired_video_boxplots import _copy_bindings

SCHEMA = "cervical_imu_lab.timing_sensitivity.v1"
METRICS = ("angle_rmse_deg", "position_rmse_mm")
LIMITATIONS = (
    "Positive offset samples video later: video time = saved mapped time + offset. "
    "Saved IMU reconstruction, geometry, scale and calibration stay fixed. "
    "Common observed support across ALL offsets; no extrapolation or gap filling. "
    "Absolute endpoint-link angle RMSE and S7–S1 Euclidean position RMSE; native samples equally weighted. "
    "Trial median and IQR describe trial spread, not confidence or independent accuracy. "
    "The sweep is not measured synchronization uncertainty or a recommended alignment correction."
)


def checkpoint(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def offsets_ms(radius=100, step=25):
    if not np.isfinite([radius, step]).all() or radius <= 0 or step <= 0 or step > radius:
        raise ValueError("Use a positive step no larger than the sweep radius")
    n = radius / step
    if not np.isclose(n, round(n)) or n > 50 or radius > 2000:
        raise ValueError("Radius must be an exact multiple of step, at most 2,000 ms and 101 offsets")
    return np.arange(-round(n), round(n) + 1, dtype=float) * step


def score_sweep(imu, videos, sensor_ids=ORDER):
    """Identical native samples / point pairs at every offset, separate masks per metric."""
    imu, videos = np.asarray(imu, float), np.asarray(videos, float)
    if imu.ndim != 3 or videos.ndim != 4 or videos.shape[1:] != imu.shape:
        raise ValueError("Timing sweep position shapes differ")
    angular = np.stack([endpoint_link_angles(imu, sensor_ids) - endpoint_link_angles(v, sensor_ids)
                        for v in videos])
    angular = (angular + 180) % 360 - 180
    spatial = np.linalg.norm(videos - imu[None], axis=-1)
    spatial[:, :, list(sensor_ids).index("S8")] = np.nan
    amask = np.isfinite(angular).all(axis=0)
    pmask = np.isfinite(spatial).all(axis=0)
    metrics = {
        "angle_rmse_deg": [float(np.sqrt(np.mean(row[amask] ** 2))) if amask.any() else None
                           for row in angular],
        "position_rmse_mm": [float(np.sqrt(np.mean(row[pmask] ** 2))) if pmask.any() else None
                             for row in spatial],
    }
    return metrics, {"angle_common_samples": int(amask.sum()), "position_common_pairs": int(pmask.sum()),
                     "native_samples": len(imu), "possible_position_pairs": len(imu) * (len(sensor_ids) - 1),
                     "angle_available_samples": np.isfinite(angular).sum(axis=1).tolist(),
                     "position_available_pairs": np.isfinite(spatial).sum(axis=(1, 2)).tolist()}


def generate(run, bindings, trial_ids=(), branch_id=None, offsets=None, cancel=None, progress=lambda *a: None):
    cancel = cancel or Event()
    offsets = np.asarray(offsets if offsets is not None else offsets_ms(), float)
    if (offsets.ndim != 1 or not 3 <= len(offsets) <= 101 or not np.isfinite(offsets).all()
            or np.any(np.diff(offsets) <= 0) or np.count_nonzero(offsets == 0) != 1
            or np.max(np.abs(offsets)) > 2000):
        raise ValueError("Offsets must increase, include zero, and stay within ±2,000 ms")
    progress(0, 1, "Freeze exact saved sources")
    with verified_preview_snapshot(run, cancel) as snapshot:
        branch_id = branch_id or primary_branch_id(snapshot)
        branch = branch_result(snapshot, branch_id)
        # Saved RUNs may be sealed with mapping proxies. Detach in the worker,
        # preserving shared dataset identity without mutating the frozen RUN.
        sources = _copy_bindings(bindings)
        requested = tuple(trial_ids or branch.diagnostics.get("per_trial_summary", {}))
        for trial_id in requested:
            sources.setdefault(trial_id, {"unavailable_reason": "No exact RUN-bound video revision"})
        datasets = {v["dataset"]["dataset_sha256"]: v["dataset"] for v in sources.values() if "dataset" in v}
        bundle = prepare_bundle(branch, tuple(datasets.values()), {"selected_trial_ids": requested},
                                cancel, {"registry_bindings": sources})
        trials = {t.trial_id: t for t in bundle.trials}
        rows, cache = {}, {}
        for index, trial_id in enumerate(requested):
            checkpoint(cancel)
            progress(index, len(requested), trial_id)
            try:
                trial = trials.get(trial_id)
                if trial is None:
                    reason = next((v["reason"] for v in bundle.extras["unavailable_trials"]
                                   if v["trial_id"] == trial_id), "Native trial unavailable")
                    raise ValueError(reason)
                dataset = trial.extras.get("dataset")
                if dataset is None:
                    raise ValueError(trial.extras.get("missing_reason") or "Exact video unavailable")
                identity = dataset["dataset_sha256"]
                if identity not in cache:
                    cache[identity] = tracking_from_dataset(dataset, strict=True)
                tracking = cache[identity]
                alignment = trial.extras["alignment"]
                native = trial.extras["native_time_relative_s"]
                mode = frame_mode(branch)
                anchor = None
                spatial_reason = ""
                if mode == "base_body_relative":
                    reference = _reference_time(branch, trial.extras["summary"], alignment)
                    if reference is None:
                        spatial_reason = "Saved body-frame reference time unavailable"
                    else:
                        ref = tracked_pose_at_times(tracking, [alignment["segment_start_s"] + reference])
                        base = tracking.sensor_ids.index("S8")
                        sign = dataset["coordinate_conventions"]["camera_anterior_x_sign"]
                        anchor = float(np.arctan2(-np.sin(ref.orientation_rad[0, base]),
                                                sign * np.cos(ref.orientation_rad[0, base])))
                        if not ref.valid[0, base]:
                            spatial_reason = "Observed body-frame anchor unavailable"
                spatial, angular = [], []
                order = [tracking.sensor_ids.index(s) for s in ORDER]
                for offset in offsets:
                    checkpoint(cancel)
                    view = tracked_pose_at_times(tracking, alignment["segment_start_s"] + native + offset / 1000)
                    points = np.array(view.centers_xy, copy=True)
                    points[~view.valid] = np.nan
                    points[..., 0] *= dataset["coordinate_conventions"]["camera_anterior_x_sign"]
                    points[..., 1] *= -1
                    angular.append(points[:, order])  # Angles do not require verified metric scale.
                    if trial.extras["scale_verified"] and not spatial_reason:
                        positions = _video_positions(dataset, view, mode, base_reference_angle=anchor)
                        spatial.append(positions[:, order])
                    else:
                        spatial.append(np.full_like(trial.imu, np.nan))
                angle_metrics, angle_coverage = score_sweep(trial.imu, angular)
                metrics, coverage = score_sweep(trial.imu, spatial)
                metrics["angle_rmse_deg"] = angle_metrics["angle_rmse_deg"]
                coverage.update({k: v for k, v in angle_coverage.items() if k.startswith("angle_")})
                reasons = [spatial_reason] if spatial_reason else []
                if not trial.extras["scale_verified"]:
                    reasons.append("Metric scale unverified")
                if not coverage["angle_common_samples"]:
                    reasons.append("No common angular support across all offsets")
                if not coverage["position_common_pairs"]:
                    reasons.append("No common metric position support across all offsets")
                rows[trial_id] = {"status": "Completed" if all(v[0] is not None for v in metrics.values()) else "Partial",
                    "direction": trial.direction, "bout": trial.bout, "metrics": metrics, "coverage": coverage,
                    "reason": "; ".join(reasons),
                    "dataset_sha256": identity, "alignment_sha256": alignment["alignment_sha256"],
                    "segment_start_s": alignment["segment_start_s"], "frame_mode": mode}
            except (ValueError, KeyError, TypeError) as exc:
                rows[trial_id] = {"status": "Unavailable", "reason": str(exc)}
        result = {"schema": SCHEMA, "generated_at": datetime.now(UTC).isoformat(), "run_id": run.run_id,
                  "branch_id": branch_id, "source": json_safe(bundle.provenance), "offsets_ms": offsets.tolist(),
                  "trials": rows, "limitations": LIMITATIONS}
        result["result_sha256"] = hash_object(result)
        progress(len(requested), len(requested), "Completed")
        return result


def validate_result(result):
    if (not isinstance(result, dict) or result.get("schema") != SCHEMA
            or hash_object({k: v for k, v in result.items() if k != "result_sha256"}) != result.get("result_sha256")):
        raise ValueError("Timing sensitivity result identity mismatch")
    return result


def validate_state(state):
    if not isinstance(state, dict) or state.get("schema") != 1 or not isinstance(state.get("results"), list):
        raise ValueError("Invalid timing sensitivity state")
    results = state["results"]
    if len(results) > 10 or type(state.get("selected")) is not int or not -1 <= state["selected"] < max(1, len(results)):
        raise ValueError("Invalid timing sensitivity history selection")
    for result in results:
        validate_result(result)
    return state


def figure(result):
    from matplotlib.figure import Figure
    from .analysis_artwork_style import analysis_legend, style_analysis

    validate_result(result)
    fig = Figure(figsize=(11, 7.4))
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    x = np.asarray(result["offsets_ms"])
    colors = {"E1": "#2463eb", "E2": "#e18300", "E3": "#843deb"}
    for col, direction in enumerate(("flexion", "extension")):
        for row, metric in enumerate(METRICS):
            ax = axes[row, col]
            cohort = [(name, t) for name, t in result["trials"].items()
                      if t.get("direction") == direction and "metrics" in t
                      and all(v is not None for v in t["metrics"][metric])]
            for name, trial in cohort:
                ax.plot(x, trial["metrics"][metric], color=colors.get(trial["bout"], "#64748b"),
                        alpha=.5, lw=.8, label=name)
            if cohort:
                y = np.array([t["metrics"][metric] for _, t in cohort])
                q1, median, q3 = np.percentile(y, [25, 50, 75], axis=0)
                ax.fill_between(x, q1, q3, color="#0c8281", alpha=.14, gid="iqr-band")
                ax.plot(x, median, color="#0c8281", lw=2.2)
            else:
                ax.text(.5, .5, "No common observed support", ha="center", transform=ax.transAxes)
            ax.axvline(0, color="#475569", ls="--", lw=1)
            ax.set_title(f"{direction.title()} · fixed cohort n={len(cohort)}")
            ax.set_ylim(bottom=0)
            ax.grid(True, alpha=.16)
            ax.set_ylabel("Absolute external-angle RMSE (deg)" if row == 0 else "S7–S1 position RMSE (mm)")
            if row == 1:
                ax.set_xlabel("Video timing offset from saved mapping (ms)")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    analysis_legend(fig, handles=[*(Line2D([], [], color=c, label=e) for e, c in colors.items()),
        Line2D([], [], color="#0c8281", lw=2.2, label="Trial median"),
        Patch(color="#0c8281", alpha=.14, label="Trial IQR (25–75%)"),
        Line2D([], [], color="#475569", ls="--", label="Saved mapping")], loc="upper center",
        bbox_to_anchor=(.5, .94), ncol=6)
    fig.suptitle("Video–IMU timing sensitivity · fixed saved reconstruction", y=.99)
    fig.subplots_adjust(left=.09, right=.98, top=.83, bottom=.12, hspace=.32, wspace=.24)
    style_analysis(fig)
    return fig
