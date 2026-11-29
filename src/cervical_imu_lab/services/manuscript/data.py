"""Manuscript measurements derived from the selected committed run and video revisions."""

from itertools import combinations

import numpy as np
from scipy.stats import t as student_t

from ...video.measurement_dataset import tracking_from_dataset
from ...video.shared_comparison import _video_positions
from ...video.trial_alignment import tracked_pose_at_times
from ..analysis_geometry import FULL_RANGE_CONFIGS, ORDER, connector_distances
from ..native_comparison.sources import frame_mode, prepare_bundle
from ..paired_video_boxplots import _copy_bindings, binding_identity, capture_bindings

DIRECTIONS = ("flexion", "extension")


def paired_bundle(run, trial_ids, cancel, *, bindings=None):
    if bindings is None:
        bindings = capture_bindings(None, run.run_id, trial_ids, run=run)
    bindings = _copy_bindings({key: bindings[key] for key in trial_ids})
    datasets = {b["dataset"]["dataset_sha256"]: b["dataset"] for b in bindings.values() if "dataset" in b}
    bundle = prepare_bundle(
        run,
        tuple(datasets.values()),
        {"selected_trial_ids": trial_ids},
        cancel,
        {"registry_bindings": bindings, "binding_identity": binding_identity(bindings)},
    )
    if bundle.extras["unavailable_trials"]:
        raise ValueError(f"Incomplete paired video sources: {bundle.extras['unavailable_trials']}")
    for trial in bundle.trials:
        if (
            tuple(trial.sensor_ids) != ORDER
            or not np.isfinite(trial.imu).all()
            or not np.isfinite(trial.video).all()
        ):
            raise ValueError(f"{trial.trial_id}: complete paired native positions at S8–S1 required")
    if {t.direction for t in bundle.trials} != set(DIRECTIONS):
        raise ValueError("The two-column manuscript comparison requires both directions")
    return bundle


def metadata(bundle):
    return [dict(trial_id=t.trial_id, series=t.bout, direction=t.direction) for t in bundle.trials]


def heatmaps(bundle, phase):
    matrices = []
    for direction in DIRECTIONS:
        rows = []
        for t in bundle.trials:
            if t.direction != direction:
                continue
            time = t.extras["native_time_relative_s"]
            tau = (time - time[0]) / (time[-1] - time[0])
            distance = np.linalg.norm((t.imu - t.imu[0]) - (t.video - t.video[0]), axis=-1)
            rows.append([np.interp(phase, tau, x) for x in distance.T[::-1]])
        matrices.append(np.median(rows, axis=0))
    return matrices


def endpoint_rows(bundle):
    rows = []
    for t in bundle.trials:
        imu = t.imu[-1] - t.imu[0]
        video = t.video[-1] - t.video[0]
        delta = imu - video
        mag = abs(np.linalg.norm(imu, axis=1) - np.linalg.norm(video, axis=1))
        vector = np.linalg.norm(delta, axis=1)
        for i, node in enumerate(ORDER):
            rows.append(
                dict(
                    trial_id=t.trial_id,
                    series=t.bout,
                    direction=t.direction,
                    sensor_id=node,
                    absolute_magnitude_difference_mm=mag[i],
                    vector_disagreement_mm=vector[i],
                    x=delta[i, 0],
                    y=delta[i, 1],
                )
            )
    return rows


def endpoint_intervals(points):
    # Keep the observation paint order stable in vector output when semitransparent
    # symbols overlap. The saved trial order is also the source of the jitter.
    samples = [
        {**r, "component": component, "difference_mm": r[component]}
        for r in points if r["sensor_id"] != ORDER[0] for component in ("x", "y")
    ]
    estimates = []
    for direction in DIRECTIONS:
        for node in ORDER[1:]:
            rows = [r for r in points if r["direction"] == direction and r["sensor_id"] == node]
            for component in ("x", "y"):
                series = sorted({r["series"] for r in rows})
                groups = [np.array([r[component] for r in rows if r["series"] == s]) for s in series]
                ns = np.array([len(g) for g in groups])
                if np.any(ns < 2):
                    raise ValueError("A within-series confidence interval requires two movements per series")
                weights = ns / ns.sum()
                mean = weights @ np.array([g.mean() for g in groups])
                parts = weights**2 * np.array([g.var(ddof=1) for g in groups]) / ns
                variance = parts.sum()
                half = 0.0
                if variance > 0:
                    df = variance**2 / sum(parts**2 / (ns - 1))
                    half = student_t.ppf(0.975, df) * np.sqrt(variance)
                estimates.append(
                    dict(
                        direction=direction,
                        sensor_id=node,
                        component=component,
                        mean_mm=mean,
                        ci95_low_mm=mean - half,
                        ci95_high_mm=mean + half,
                    )
                )
    return samples, estimates


def omission_scores(bundle, cancel):
    """Integrate squared finite-segment omission over native chronological phase."""
    from concurrent.futures import CancelledError

    result = {}
    for direction in DIRECTIONS:
        trials = [t for t in bundle.trials if t.direction == direction]
        result[direction] = {}
        for count in range(2, 9):
            if cancel.is_set():
                raise CancelledError()
            layouts = [(0, *c, 7) for c in combinations(range(1, 7), count - 2)]
            scores = np.empty((len(trials), len(layouts)))
            local = []
            for i, t in enumerate(trials):
                time = t.extras["native_time_relative_s"]
                tau = (time - time[0]) / (time[-1] - time[0])
                for j, layout in enumerate(layouts):
                    distance = connector_distances(t.imu, layout)
                    rms = np.sqrt(np.trapezoid(distance**2, tau, axis=0))
                    if not np.isfinite(rms).all():
                        raise ValueError(f"{t.trial_id}: invalid bracketing segment in omission analysis")
                    scores[i, j] = np.sqrt(np.mean(rms**2))
                    if layout == FULL_RANGE_CONFIGS[count]:
                        local.append([*rms[::-1], 0.0])
            result[direction][count] = (np.median(scores, axis=1), np.median(scores, axis=0), np.array(local))
    return result


def timing_panels(bundle, run, cancel):
    """Use identical valid native time–sensor pairs at every offset within a movement."""
    from concurrent.futures import CancelledError

    offsets = np.arange(-1000.0, 1001.0, 100.0)
    tracking_cache = {}
    movements = []
    for t in sorted(bundle.trials, key=lambda trial: trial.trial_id):
        if cancel.is_set():
            raise CancelledError()
        ds = t.extras["dataset"]
        key = ds["dataset_sha256"]
        if key not in tracking_cache:
            tracking_cache[key] = tracking_from_dataset(ds, strict=True)
        tracking = tracking_cache[key]
        order = [tracking.sensor_ids.index(node) for node in ORDER]
        seconds = t.extras["alignment"]["segment_start_s"] + t.extras["native_time_relative_s"]
        videos = np.array(
            [
                _video_positions(ds, tracked_pose_at_times(tracking, seconds + ms / 1000), frame_mode(run))[
                    :, order
                ]
                for ms in offsets
            ]
        )
        error = (t.imu - t.imu[0])[None] - (videos - videos[:, 0:1])
        squared = np.sum(error**2, axis=-1)[:, :, 1:]
        common = np.isfinite(squared).all(axis=0)
        if np.isfinite(videos[:, 0, 1:]).all() and common.any(axis=0).all():
            movements.append((t, [np.sqrt(np.mean(score[common])) for score in squared]))
    panels = []
    for direction in DIRECTIONS:
        rows = [(t, y) for t, y in movements if t.direction == direction]
        if not rows:
            raise ValueError(f"No common native timing support for {direction}")
        y = np.array([v for _, v in rows])
        panels.append(
            dict(
                radius=1000,
                direction=direction,
                ids=[t.trial_id for t, _ in rows],
                series=[t.bout for t, _ in rows],
                x=offsets,
                y=y,
                q=np.quantile(y, [0.25, 0.5, 0.75], axis=0),
            )
        )
    return panels
