"""Frozen, exact-revision Video observations for Analysis/Publication box plots.

Uses the shared native comparison adapter. Never runs estimators, substitutes a
tracking revision, bridges missing observations, or changes the saved IMU RUN.
"""

import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256

import numpy as np

from .direction_sign import POLICY, POLICY_KEY, phase_change
from .endpoint_statistics import endpoint_observations, sensor_displacement_observations
from .repeatability_statistics import (
    TrialEndpointTrajectory,
    angle_leave_one_out_observations,
    sensor_vector_leave_one_out_observations,
)

FILTER_KEY = "paired_video_boxplots_v1"
BOX_IDS = frozenset(
    {"trial_angle_rmse", "sensor_vector_repeatability"}
    | {
        f"{prefix}_{direction}"
        for prefix in ("endpoint_angle", "sensor_displacement")
        for direction in ("flexion", "extension", "combined")
    }
)


def capture_bindings(registry, run_id, trials, *, run=None, selections=None):
    from .processing_video_evidence import (
        available_datasets,
        comparison_binding,
        frozen_video_binding,
        has_frozen_video,
        trial_series,
    )

    frozen = run is not None and has_frozen_video(run)
    if run is not None and run.run_id != run_id:
        raise ValueError("Video evidence requested for a different Processing RUN")
    bindings = {}
    datasets = available_datasets(run, registry) if selections else {}
    for trial in trials:
        selected = (selections or {}).get(trial_series(run, trial)) if run is not None else None
        try:
            if selected is not None:
                if selected not in datasets:
                    raise ValueError("The explicitly selected Analysis tracking revision is unavailable")
                bindings[trial] = comparison_binding(run, trial, datasets[selected])
            else:
                bindings[trial] = (frozen_video_binding(run, trial) if frozen
                                   else registry.reference_input(run_id, trial))
        except (AttributeError, KeyError, StopIteration, ValueError) as exc:
            # A missing frozen trial must never borrow a newer editor revision.
            bindings[trial] = {"unavailable_reason": (
                f"Selected Analysis video unavailable: {exc}" if selected is not None else
                f"Frozen Processing video unavailable: {exc}" if frozen
                else "No exact RUN/trial Video binding")}
    return bindings


def binding_identity(bindings):
    values = {
        t: {
            "binding": b.get("binding_sha256"),
            "dataset": b.get("dataset", {}).get("dataset_sha256"),
            "alignment": b.get("alignment"),
            "missing": b.get("unavailable_reason"),
        }
        for t, b in bindings.items()
    }
    return sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def _phase_trace(time, values, count, reverse):
    target = np.linspace(time[0], time[-1], count)
    out = np.full(count, np.nan)
    edges = np.diff(np.r_[False, np.isfinite(values), False].astype(int))
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
        if b - a < 2:
            continue
        good = (target >= time[a]) & (target <= time[b - 1])
        out[good] = np.interp(target[good], time[a:b], values[a:b])
    return out[::-1] if reverse else out


def _copy_bindings(value, memo=None):
    """Detach JSON-like evidence, including sealed RUN mapping proxies.

    deepcopy cannot serialize mappingproxy. Copy containers explicitly, keeping
    a memo so trials sharing one large video dataset only copy it once. Do not
    normalize numbers, missing values or hashes, or unseal the source RUN.
    """
    memo = {} if memo is None else memo
    if id(value) in memo:
        return memo[id(value)]
    if isinstance(value, Mapping):
        copied = {}
        memo[id(value)] = copied
        copied.update((key, _copy_bindings(item, memo)) for key, item in value.items())
        return copied
    if isinstance(value, (list, tuple)):
        copied = []
        memo[id(value)] = copied
        copied.extend(_copy_bindings(item, memo) for item in value)
        return copied
    return deepcopy(value, memo)


def build_video_payload(run, analysis, bindings, cancel, *, include_profiles=False):
    from cervical_imu_lab.video.comparison import external_angle_from_chain
    from cervical_imu_lab.video.measurement_dataset import tracking_from_dataset
    from cervical_imu_lab.video.trial_alignment import tracked_pose_at_times

    from .analysis_comparison_data import add_positions, seed_profiles, serial
    from .analysis_selection import _project_validated_result
    from .estimator_branches import iter_estimator_branches
    from .native_comparison.sources import _reference_time, prepare_bundle

    bindings = _copy_bindings(bindings)
    if ((analysis.video_sources_sha256 or bindings)
            and binding_identity(bindings) != analysis.video_sources_sha256):
        raise ValueError("Video bindings changed while preparing Analysis")
    datasets = {b["dataset"]["dataset_sha256"]: b["dataset"] for b in bindings.values() if "dataset" in b}
    branches = iter_estimator_branches(run)
    chosen = analysis.estimator_branch_ids or (None,)
    output = {}
    for branch_id in chosen:
        source = branches[branch_id] if branch_id else run
        source = _project_validated_result(source, analysis)
        profiles = seed_profiles(source) if include_profiles else None
        count = len(next(iter(source.trial_series.values())))
        summaries, arrays, traces, missing = {}, {}, {}, {}
        trajectories = []
        provenance = {}
        try:
            bundle = prepare_bundle(
                source,
                tuple(datasets.values()),
                {"selected_trial_ids": analysis.cohort_trial_ids},
                cancel,
                {"registry_bindings": bindings},
            )
            trials = bundle.trials
            provenance = bundle.provenance
            missing.update({r["trial_id"]: r["reason"] for r in bundle.extras["unavailable_trials"]})
        except ValueError as exc:
            trials = ()
            missing.update({t: str(exc) for t in analysis.cohort_trial_ids})
        tracking = {}
        for trial in trials:
            name = trial.trial_id
            summary = dict(trial.extras["summary"])
            ids = tuple(trial.sensor_ids)
            native = trial.extras["native_time_relative_s"]
            summary["sensor_ids_base_to_tip"] = ids
            summary["endpoint_displacement_mm_by_sensor"] = {}
            summary["recorded_endpoint_delta_xy_mm_by_sensor"] = {}
            p = trial.video
            ends = p[[0, -1]]
            valid = np.isfinite(ends).all(axis=(0, 2))
            for i, sensor in enumerate(ids):
                if valid[i]:
                    summary["endpoint_displacement_mm_by_sensor"][sensor] = float(
                        np.linalg.norm(ends[1, i] - ends[0, i])
                    )
                    summary["recorded_endpoint_delta_xy_mm_by_sensor"][sensor] = (
                        ends[1, i] - ends[0, i]
                    ).tolist()
            if valid.all():
                arrays[f"trial_endpoint_positions_mm::{name}"] = ends
                placements = summary.get("sensor_placement_by_id", {})
                trajectories.append(
                    TrialEndpointTrajectory(
                        trial_id=name,
                        series=str(summary.get("series", name.split("_", 1)[0])),
                        movement=trial.direction,
                        recorded_direction=summary["direction"],
                        sensor_ids=ids,
                        placements=tuple(str(placements.get(s, "")) for s in ids),
                        start_positions_mm=ends[0],
                        end_positions_mm=ends[1],
                        reference_sample=str(summary.get("curve_reference_sample", "unknown")),
                    )
                )
            # Angle uses centre-chord endpoint tangents, NOT holder orientation.
            angular = trial.extras.get("angular_video_positions")
            angle = np.full(len(native), np.nan)
            try:
                if angular is None:
                    raise ValueError("Observed Video centres unavailable")
                dataset = trial.extras["dataset"]
                key = dataset["dataset_sha256"]
                if key not in tracking:
                    tracking[key] = tracking_from_dataset(dataset, strict=True)
                ref = _reference_time(source, summary, trial.extras["alignment"])
                if ref is None:
                    raise ValueError("Frozen geometry reference time unavailable")
                view = tracked_pose_at_times(
                    tracking[key], [trial.extras["alignment"]["segment_start_s"] + ref]
                )
                indexes = [view.sensor_ids.index(s) for s in ids]
                points = np.array(view.centers_xy[:, indexes], float)
                points[~np.asarray(view.valid)[:, indexes]] = np.nan
                points[..., 0] *= dataset["coordinate_conventions"]["camera_anterior_x_sign"]
                points[..., 1] *= -1
                chain = np.concatenate([points, angular])
                # A collapsed endpoint chord has no defined orientation.
                lengths = np.linalg.norm(np.diff(chain, axis=1), axis=-1)
                chain[(lengths[:, 0] <= 1e-12) | (lengths[:, -1] <= 1e-12)] = np.nan
                angle = external_angle_from_chain(chain, base_sensor_index=0)[1:]
            except (KeyError, ValueError, TypeError) as exc:
                missing.setdefault(name, str(exc))
            reverse = trial.direction == "extension"
            traces[name] = _phase_trace(native, angle, count, reverse)
            if profiles is not None and name in profiles:
                from .video_local_tangents import METHOD, endpoint_tangent_change

                # Observed, anatomical XY centres; independent of the global
                # angle's reference-frame availability and metric scale.
                profiles[name]["video_local_tangent_change_deg"] = serial(
                    endpoint_tangent_change(angular)
                )
                profiles[name]["video_local_tangent_method"] = METHOD
                profiles[name]["video_angle"] = serial(traces[name])
                add_positions(profiles[name], "imu", native, trial.imu)
                add_positions(profiles[name], "video", native, trial.video)
                # Angle needs observed anatomical centres, not metric scale or
                # a valid common origin. No model-only centres are substituted.
                from .legacy_chord_profiles import attach_chord_profile
                attach_chord_profile(profiles[name], "video", native, angular)
            summary["extension_to_flexion_phase_endpoint_deg"] = phase_change(traces[name])
            summary["gross_direction_sign_consistent"] = None
            summary["direction_sign_applicable"] = False
            summaries[name] = summary
        # Structural metadata only: existing statistics functions consume these
        # Video-derived fields without estimator execution or changes to IMU data.
        video = replace(
            source,
            trial_series=traces,
            arrays=arrays,
            diagnostics={**source.diagnostics, "per_trial_summary": summaries},
        )
        endpoint = endpoint_observations(video, corrected=True)
        displacement = sensor_displacement_observations(video)
        # Repeatability requires complete phase traces; missing traces are NOT
        # silently included in peer medians. Publish their exclusion explicitly.
        complete = {k: v for k, v in traces.items() if np.isfinite(v).all()}
        for name in traces.keys() - complete.keys():
            missing.setdefault(name, "Video angle repeatability: incomplete phase observations")
        angle_result = replace(video, trial_series=complete)

        def scalar_rows(values):
            return [asdict(v) for v in values]

        output[branch_id or "primary"] = {
            "endpoint": scalar_rows(endpoint),
            "displacement": scalar_rows(displacement),
            "angle_rmse": [
                {k: v for k, v in asdict(o).items() if k != "signed_difference_deg"}
                for o in angle_leave_one_out_observations(angle_result)
            ],
            "vector_repeatability": scalar_rows(sensor_vector_leave_one_out_observations(trajectories)),
            "missing": missing,
            "provenance": provenance,
            **({"profiles": profiles,
                "imu_endpoint": scalar_rows(endpoint_observations(source, corrected=True)),
                "imu_displacement": scalar_rows(sensor_displacement_observations(source))}
               if profiles is not None else {}),
        }
    return {
        "schema": 1,
        POLICY_KEY: POLICY,
        **({"profiles_schema": 1, "repeatability_gap_schema": 1} if include_profiles else {}),
        "run_id": run.run_id,
        "source_sha256": analysis.source_sha256,
        "video_sources_sha256": analysis.video_sources_sha256,
        "branches": output,
        "cohort_trial_ids": list(analysis.cohort_trial_ids),
        "limitations": (
            "Video centre-chord versus IMU model tangents; strict observed data; "
            "each modality uses its own available peers; not accuracy."
        ),
    }


def payload_from_filters(filters, analysis):
    payload = json.loads(filters[FILTER_KEY])
    if not isinstance(payload, dict) or analysis is None:
        raise ValueError("Paired Video observations require a bound Analysis selection")
    if (
        payload.get("schema") != 1
        or payload.get("run_id") != analysis.source_run_id
        or payload.get("source_sha256") != analysis.source_sha256
        or payload.get("video_sources_sha256") != analysis.video_sources_sha256
        or payload.get("cohort_trial_ids") != list(analysis.cohort_trial_ids)
        or set(payload.get("branches", {})) != set(analysis.estimator_branch_ids or ("primary",))
    ):
        raise ValueError("Paired Video box plots belong to a different source")
    metrics = {
        "endpoint": "endpoint_deg",
        "displacement": "displacement_mm",
        "angle_rmse": "rmse_deg",
        "vector_repeatability": "disagreement_mm",
    }
    if payload.get("profiles_schema") == 1:
        metrics.update(imu_endpoint="endpoint_deg", imu_displacement="displacement_mm")
    for branch in payload["branches"].values():
        for metric, field in metrics.items():
            rows = branch.get(metric)
            if not isinstance(rows, list):
                raise ValueError("Invalid paired Video observation inventory")
            seen = set()
            for row in rows:
                identity = (row.get("trial_id"), row.get("sensor_id"))
                value = row.get(field)
                if (
                    identity in seen
                    or identity[0] not in analysis.cohort_trial_ids
                    or row.get("movement") not in {"flexion", "extension"}
                    or not isinstance(value, (int, float))
                    or not np.isfinite(value)
                    or (metric not in {"endpoint", "imu_endpoint"} and value < 0)
                ):
                    raise ValueError("Invalid or duplicate paired Video observation")
                seen.add(identity)
    return payload
