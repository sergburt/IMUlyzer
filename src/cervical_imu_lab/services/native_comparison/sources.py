"""Frozen native-time scientific inputs for Analysis and shape diagnostics.

No phase-normalized display arrays, latest-revision lookup, predicted video
observations or automatically re-estimated metric scale enter this adapter.
"""

from copy import deepcopy

import numpy as np

from cervical_imu_lab.loading_diagnostics import loading_stage
from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
from cervical_imu_lab.services.models import RunMode
from cervical_imu_lab.video.measurement_dataset import json_safe, tracking_from_dataset
from cervical_imu_lab.video.shared_comparison import (
    PreparedComparison,
    compare_native_positions,
    endpoint_link_angles,
)
from cervical_imu_lab.video.trial_alignment import trial_tracking_view, validate_alignment

from .contract import Bundle, Trial, Unavailable, checkpoint

ORDER = tuple(f"S{i}" for i in range(8, 0, -1))
DIRECTIONS = {
    "extension_to_flexion": "flexion",
    "flexion_to_extension": "extension",
    "flexion": "flexion",
    "extension": "extension",
    "E-to-F": "flexion",
    "F-to-E": "extension",
}


def frame_mode(run):
    return run.parameters.get("reference_frame_mode") or (
        "base_body_relative"
        if run.parameters.get("reference_frame") == "C7 body-relative"
        else "base_translated_gravity_aligned"
    )


def _selected_dataset(trial_id, alignment, datasets, bindings):
    binding = bindings.get(trial_id)
    if binding:
        if binding.get("unavailable_reason"):
            raise Unavailable("Exact RUN video binding is unavailable: " + binding["unavailable_reason"])
        if json_safe(binding.get("alignment")) != json_safe(alignment):
            raise Unavailable("Registered timing differs from this saved RUN; no replacement used")
        bound = binding["dataset"]["dataset_sha256"]
        matches = [item for item in datasets if item.get("dataset_sha256") == bound]
        if not matches:
            raise Unavailable(f"Exact RUN-bound tracking dataset {bound} is not selected")
    else:
        video_hash = alignment["video_source"]["sha256"]
        matches = [item for item in datasets if item["video_identity"]["sha256"] == video_hash]
    unique = {item["dataset_sha256"]: item for item in matches}
    if len(unique) != 1:
        raise Unavailable(
            "Select exactly one matching tracking revision for this recording"
            if unique
            else "No selected tracking dataset matches the RUN video identity"
        )
    return next(iter(unique.values()))


def _reference_time(run, summary, alignment):
    reference = summary.get("curve_reference_trial_time_s")
    if reference is not None:
        return float(reference)
    policy = summary.get("curve_reference_sample", run.parameters.get("curve_reference_sample"))
    if policy == "start":
        return 0.0
    if policy == "end":
        return float(alignment["imu_timeline"]["duration_s"])
    if policy == "mapped_time":
        physical = summary.get("curve_reference_time_s")
        if physical is not None:
            # Core summary stores the original IMU clock; the comparison engine
            # expects elapsed trial time, then applies its frozen video offset.
            elapsed = float(physical) - float(alignment["imu_timeline"]["first_s"])
            if not -1e-9 <= elapsed <= float(alignment["imu_timeline"]["duration_s"]) + 1e-9:
                raise Unavailable("Saved mapped geometry reference is outside this native trial")
            return max(0.0, min(elapsed, float(alignment["imu_timeline"]["duration_s"])))
        return run.parameters.get("curve_reference_time_s")
    return None


def metric_scale_verified(dataset):
    """A digest proves identity, not that physical dimensions were reviewed."""
    geometry = dataset.get("initial_geometry") or {}
    metadata = geometry.get("metadata", geometry)
    scale = dataset.get("scale", {})
    value = scale.get("mm_per_px")
    return bool(
        metadata.get("profile", {}).get("dimensions_verified") is True
        and value is not None
        and np.isfinite(float(value))
        and float(value) > 0
    )


def _angular_video_positions(tracking, alignment, native, dataset):
    """Scale-invariant angles remain available without claiming metric accuracy."""
    view = trial_tracking_view(tracking, alignment, native - native[0])
    ids = tuple(view.sensor_ids)
    if set(ids) != set(ORDER):
        raise Unavailable("Selected tracking dataset does not contain all eight holder identities")
    indices = [ids.index(s) for s in ORDER]
    points = np.array(view.centers_xy[:, indices], float, copy=True)
    points[~np.asarray(view.valid)[:, indices]] = np.nan
    points[..., 0] *= dataset["coordinate_conventions"]["camera_anterior_x_sign"]
    points[..., 1] *= -1
    # Pixel coordinates are internal-only for angle construction, never mm data.
    return points, np.asarray(view.timestamps_s, float)


def prepare_bundle(run, datasets, settings, cancel, extras=None):
    """Validate selected sources once; retain unmatched recordings as missing video."""
    checkpoint(cancel)
    if run is None or run.mode != RunMode.COMMITTED:
        raise Unavailable("Select one saved committed final RUN")
    if run.position_unit != "mm":
        raise Unavailable("The saved RUN must contain native metric positions in mm")
    extras = dict(extras or {})
    datasets = tuple(deepcopy(item) for item in datasets)
    with loading_stage("Hash invariant RUN and configuration identities", nested_only=True):
        run_hash = result_semantic_sha256(run)
        configuration_hash = hash_object(json_safe(run.parameters))
    summaries = run.diagnostics.get("per_trial_summary", {})
    trial_ids = tuple(settings.get("selected_trial_ids") or summaries)
    if not trial_ids:
        trial_ids = tuple(
            key.split("::", 1)[1] for key in run.arrays if key.startswith("trial_native_time::")
        )
    trials, unavailable, prepared = [], [], {}
    for trial_id in trial_ids:
        checkpoint(cancel)
        summary = dict(summaries.get(trial_id, {}))
        direction = DIRECTIONS.get(summary.get("direction"))
        if not direction:
            unavailable.append({"trial_id": trial_id, "reason": "Saved movement direction is unclassified"})
            continue
        try:
            native = np.asarray(run.arrays[f"trial_native_time::{trial_id}"], float)
            original_ids = tuple(
                summary.get("sensor_ids_base_to_tip") or run.diagnostics.get("sensor_ids", ())
            )
            if set(original_ids) != set(ORDER) or len(original_ids) != 8:
                raise Unavailable("Eight identified physical centres S8 through S1 are required")
            indices = [original_ids.index(item) for item in ORDER]
            imu = np.array(run.arrays[f"trial_native_positions_mm::{trial_id}"], float, copy=True)[..., :2]
            if imu.shape != (len(native), 8, 2) or len(native) < 2 or not np.all(np.diff(native) > 0):
                raise Unavailable("Native position/time arrays do not match")
            orientation_valid = run.arrays.get(f"trial_native_orientation_valid::{trial_id}")
            if orientation_valid is not None:
                orientation_valid = np.asarray(orientation_valid, bool)
                if orientation_valid.shape != imu.shape[:2]:
                    raise Unavailable("Saved native scientific validity mask shape differs")
                # Full-chain reconstruction depends on all dynamic orientation samples.
                imu[~orientation_valid.all(axis=1)] = np.nan
            imu = imu[:, indices]
            imu -= imu[:, :1]
        except (KeyError, ValueError, TypeError) as exc:
            unavailable.append({"trial_id": trial_id, "reason": str(exc)})
            continue
        # Shared registration serializes its input. Detach the small metadata
        # contract once; the immutable RUN arrays remain untouched.
        alignment = json_safe(run.context.get("trial_video_alignments", {}).get(trial_id))
        evidence = run.context.get("trial_processing_evidence", {}).get(trial_id, {})
        time = native - native[0]
        if alignment:
            time = time + float(alignment["imu_timeline"]["first_s"])
        elif evidence.get("calibration_window_native_s") and evidence.get("calibration_window_s"):
            time = time + (
                float(evidence["calibration_window_native_s"][0]) - float(evidence["calibration_window_s"][0])
            )
        else:
            unavailable.append(
                {"trial_id": trial_id, "reason": "Physical native clock origin is not retained in the RUN"}
            )
            continue
        video = np.full_like(imu, np.nan)
        video_angle = np.full(len(time), np.nan)
        video_times = np.full(len(time), np.nan)
        detail = {
            "summary": summary,
            "alignment": alignment,
            "native_time_relative_s": native - native[0],
            "orientation_valid": orientation_valid,
            "processing_evidence": evidence,
            "scale_verified": False,
        }
        try:
            source = run.source_hashes.get(trial_id) or run.source_hashes.get(f"trial:{trial_id}")
            validate_alignment(alignment, trial_id=trial_id, source_sha256=source)
            dataset = _selected_dataset(trial_id, alignment, datasets, extras.get("registry_bindings", {}))
            scale = dataset.get("scale", {})
            identity = dataset["dataset_sha256"]
            if identity not in prepared:
                tracking = tracking_from_dataset(dataset, strict=True)
                prepared[identity] = PreparedComparison(dataset, tracking, tracking, None)
            angular_points, video_times = _angular_video_positions(
                prepared[identity].tracking, alignment, native, dataset
            )
            video_angle = endpoint_link_angles(angular_points, ORDER)
            verified = metric_scale_verified(dataset)
            detail.update(
                dataset=dataset,
                scale=scale,
                scale_verified=verified,
                angular_video_positions=angular_points,
                strict_observed_only=True,
            )
            if not verified:
                raise Unavailable(
                    "Reviewed physical holder dimensions and fixed mm scale are missing; "
                    "angles retained, metric video positions unavailable"
                )
            compared = compare_native_positions(
                native,
                imu,
                ORDER,
                dataset,
                alignment,
                run_id=run.run_id,
                run_sha256=run_hash,
                trial_id=trial_id,
                configuration_sha256=configuration_hash,
                frame_mode=frame_mode(run),
                reference_time_s=_reference_time(run, summary, alignment),
                _prepared=prepared[identity],
                _serialize=False,
            )
            spatial = compared["spatial"]
            if not spatial:
                raise Unavailable(compared.get("reason") or "No native paired video positions")
            ids = tuple(spatial["sensor_ids"])
            if set(ids) != set(ORDER):
                raise Unavailable("Selected tracking dataset does not contain all eight holder identities")
            video = np.asarray(spatial["video_positions_mm"], float)[:, [ids.index(s) for s in ORDER]]
            video_times = np.asarray(compared["angle"]["video_time_s"], float)
            detail.update(
                dataset=dataset,
                scale=scale,
                comparison=compared,
                missing_reason=compared.get("reason", ""),
                strict_observed_only=True,
            )
        except (KeyError, ValueError, TypeError) as exc:
            detail["missing_reason"] = str(exc)
            unavailable.append({"trial_id": trial_id, "reason": str(exc)})
        trials.append(
            Trial(
                trial_id,
                str(summary.get("series", "Unknown")),
                direction,
                ORDER,
                time,
                video_times,
                imu,
                video,
                endpoint_link_angles(imu, ORDER),
                video_angle,
                detail,
            )
        )
    if not trials:
        raise Unavailable("No eligible native recordings: " + "; ".join(row["reason"] for row in unavailable))
    provenance = {
        "run_id": run.run_id,
        "run_sha256": run_hash,
        "configuration": json_safe(run.parameters),
        "configuration_sha256": configuration_hash,
        "coordinate_frame": frame_mode(run),
        "axes": "X anterior, Y cranial; S8 base translated to zero",
        "angle_definition": "absolute principal signed endpoint-link angle S1-S2 minus S7-S8 (deg)",
        "dataset_sha256": [item["dataset_sha256"] for item in datasets],
        "effective_trial_sources": {
            trial.trial_id: {
                "dataset_sha256": trial.extras.get("dataset", {}).get("dataset_sha256"),
                "alignment_sha256": hash_object(json_safe(trial.extras.get("alignment"))),
                "scale_verified": bool(trial.extras.get("scale_verified")),
                "missing_reason": trial.extras.get("missing_reason", ""),
            }
            for trial in trials
        },
        "video_policy": "strict observed only; contiguous interpolation; no predicted or missing fills",
        "limitations": "Shared video initialization is not independent motion ground truth",
    }
    extras.update(unavailable_trials=unavailable)
    return Bundle(run, tuple(trials), datasets, provenance, extras)
