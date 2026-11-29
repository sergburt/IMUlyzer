"""Legacy offline research helpers, not part of the application or its Methods UI.

Retained for historical study scripts and evidence verification only.
Never tune, rerun or replace an IMU RUN.
"""

from concurrent.futures import CancelledError
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from cervical_imu_lab.estimation.curve import integrate_holder_changes
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle, save_tracking_bundle
from cervical_imu_lab.services.estimator_branches import branch_result, primary_branch_id
from cervical_imu_lab.services.preview_snapshot import verified_preview_snapshot
from cervical_imu_lab.services.processing_geometry import restore_geometry
from cervical_imu_lab.video.measurement_dataset import json_safe, tracking_from_dataset
from cervical_imu_lab.video.trial_alignment import tracked_pose_at_times, trial_tracking_view

from cervical_imu_lab.services.native_comparison.sources import ORDER, _reference_time, frame_mode, prepare_bundle

SCHEMA = "cervical_imu_lab.shape_diagnostics.v1"
LABELS = {
    "A_robust": "A · Saved IMU robust",
    "A_discrete": "A · Saved IMU discrete",
    "B_robust": "B · Video holder rotations / robust model",
    "B_discrete": "B · Video holder rotations / discrete model",
    "C": "C · Video segment directions / fixed lengths",
    "D": "D · Observed video centres",
}
LIMITATIONS = (
    "Diagnostic ablations, not independent accuracy or physical interference evidence. "
    "B/C use video observations. D is an uncertain projected reference. "
    "C shares D's segment directions; D's zero self-error is not an accuracy result. "
    "Initial geometry, native timing, scale and source revisions are frozen. "
    "No angle gain, time warping, registration fitting or model-only filling is applied. "
    "Net signed bend can hide opposing local turns; inspect local turning too."
)


def checkpoint(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def wrap(values):
    return (values + np.pi) % (2 * np.pi) - np.pi


def shape_quantities(points):
    """Adjacent-chord turning, not sensor attitude or vertebral curvature."""
    p = np.asarray(points, float)
    if p.ndim != 3 or p.shape[1] < 3 or p.shape[2] != 2:
        raise ValueError("Shape diagnostics require (time, ordered node, 2) positions")
    links = np.diff(p, axis=1)
    lengths = np.linalg.norm(links, axis=-1)
    valid = np.isfinite(links).all(axis=-1) & (lengths > 1e-9)
    angles = np.where(valid, np.arctan2(links[..., 1], links[..., 0]), np.nan)
    turning = wrap(np.diff(angles, axis=1))
    chord = p[:, -1] - p[:, 0]
    global_angle = np.where(
        np.linalg.norm(chord, axis=-1) > 1e-9, np.arctan2(chord[:, 1], chord[:, 0]), np.nan
    )
    return {
        "segment_angle_deg": np.rad2deg(angles),
        "local_turn_deg": np.rad2deg(turning),
        "net_bend_deg": np.rad2deg(np.sum(turning, axis=1)),
        "total_absolute_turn_deg": np.rad2deg(np.sum(np.abs(turning), axis=1)),
        "local_curvature_rad_per_mm": turning / (0.5 * (lengths[:, :-1] + lengths[:, 1:])),
        "link_length_mm": np.where(valid, lengths, np.nan),
        "chain_length_mm": np.sum(np.where(valid, lengths, np.nan), axis=1),
        "global_chord_angle_deg": np.rad2deg(global_angle),
    }


def compare_shapes(paths):
    """Fixed common full-chain support across A/B/C/D; no favorable per-path mask."""
    reference = paths["D"]
    quantities = {key: shape_quantities(p) for key, p in paths.items()}
    support = np.logical_and.reduce(
        [
            np.isfinite(p).all(axis=(1, 2)) & np.isfinite(quantities[key]["local_turn_deg"]).all(axis=1)
            for key, p in paths.items()
        ]
    )
    metrics = {}
    for key, points in paths.items():
        paired = support & np.isfinite(quantities[key]["local_turn_deg"]).all(axis=1)
        paired &= np.isfinite(quantities["D"]["local_turn_deg"]).all(axis=1)
        if not paired.any():
            metrics[key] = {
                "paired_frames": 0,
                "position_rmse_mm": None,
                "local_turn_rmse_deg": None,
                "net_bend_rmse_deg": None,
            }
            continue
        delta = points[paired, 1:] - reference[paired, 1:]
        turn = np.rad2deg(
            wrap(
                np.deg2rad(
                    quantities[key]["local_turn_deg"][paired] - quantities["D"]["local_turn_deg"][paired]
                )
            )
        )
        net = quantities[key]["net_bend_deg"][paired] - quantities["D"]["net_bend_deg"][paired]
        metrics[key] = {
            "paired_frames": int(paired.sum()),
            "position_rmse_mm": float(np.sqrt(np.mean(np.sum(delta**2, axis=-1)))),
            "local_turn_rmse_deg": float(np.sqrt(np.mean(turn**2))),
            "net_bend_rmse_deg": float(np.sqrt(np.mean(net**2))),
        }
    return quantities, metrics, support


def controlled_paths(
    reference, imu_robust, imu_discrete, video, holder_change, *, smoothing, huber_deg, cancel=None
):
    """A stays byte-for-byte numerical evidence; B uses the Processing kernel."""
    discrete, robust, _ = integrate_holder_changes(
        reference,
        holder_change,
        smoothing=smoothing,
        huber_deg=huber_deg,
        checkpoint=lambda: checkpoint(cancel),
    )
    lengths = np.linalg.norm(np.diff(reference, axis=0), axis=-1)
    vectors = np.diff(video, axis=1)
    observed_lengths = np.linalg.norm(vectors, axis=-1)
    unit = np.divide(
        vectors,
        observed_lengths[..., None],
        out=np.full_like(vectors, np.nan),
        where=observed_lengths[..., None] > 1e-9,
    )
    fixed = np.concatenate(
        (np.zeros_like(video[:, :1]), np.cumsum(unit * lengths[None, :, None], axis=1)), axis=1
    )
    fixed[~np.isfinite(video).all(axis=(1, 2))] = np.nan
    return {
        "A_robust": np.array(imu_robust, copy=True),
        "A_discrete": np.array(imu_discrete, copy=True),
        "B_robust": robust,
        "B_discrete": discrete,
        "C": fixed,
        "D": np.array(video, copy=True),
    }


def _geometry(run, trial, reference_s):
    frozen = run.context.get("processing_geometry_by_trial", {}).get(trial.trial_id)
    frozen = frozen or run.context.get("processing_geometry")
    if frozen:
        geometry = restore_geometry(frozen).get_geometry(base_sensor_id="S8")
        nodes = {p.sensor_id: [p.x_mm, -p.y_mm] for p in geometry.coordinates}
        points = np.array([nodes[s] for s in ORDER], float)
        return points - points[:1], frozen.get("snapshot_sha256")
    # Old results are usable only when an exact native reference was retained.
    native = trial.extras["native_time_relative_s"]
    found = np.flatnonzero(np.isclose(native, reference_s, rtol=0, atol=1e-9))
    if len(found) != 1 or not np.isfinite(trial.imu[found[0]]).all():
        raise ValueError("Exact frozen reference geometry unavailable; no interpolated replacement")
    return np.array(trial.imu[found[0]], copy=True), "saved_native_reference_sample"


def _holder_angles(view, sign):
    indices = [view.sensor_ids.index(s) for s in ORDER]
    edge = np.asarray(view.orientation_rad)[:, indices]
    values = np.arctan2(-np.sin(edge), sign * np.cos(edge))
    return np.where(np.asarray(view.valid)[:, indices], values, np.nan)


def _continuous_change(angle, reference, native, reference_s):
    """Unwrap only the contiguous observed component containing the reference.

    Beyond a gap, turn count is not observed. Such B samples remain unavailable.
    """
    result = np.full_like(angle, np.nan)
    for col in range(angle.shape[1]):
        valid = np.isfinite(angle[:, col])
        edges = np.diff(np.r_[False, valid, False].astype(int))
        for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
            if native[start] - 1e-9 <= reference_s <= native[stop - 1] + 1e-9:
                values = np.unwrap(angle[start:stop, col])
                nearby = values[int(np.argmin(np.abs(native[start:stop] - reference_s)))]
                anchor = reference[col] + 2 * np.pi * np.round((nearby - reference[col]) / (2 * np.pi))
                result[start:stop, col] = values - anchor
    return result


def generate_shape_diagnostics(run, bindings, trial_ids, branch_id, cancel, progress=lambda *args: None):
    """Worker entry point. Inputs are owned snapshots; no registry mutation."""
    progress(0, 1, "Freeze RUN and exact video bindings")
    with verified_preview_snapshot(run, cancel) as snapshot:
        checkpoint(cancel)
        branch_id = branch_id or primary_branch_id(snapshot)
        branch = branch_result(snapshot, branch_id)
        sources = deepcopy(bindings)
        requested = tuple(trial_ids or branch.diagnostics.get("per_trial_summary", {}))
        datasets = {v["dataset"]["dataset_sha256"]: v["dataset"] for v in sources.values() if "dataset" in v}
        # Suppress the source adapter's identity-only fallback: every trial needs an exact binding.
        for trial in requested:
            sources.setdefault(trial, {"unavailable_reason": "No exact RUN/trial video binding"})
        bundle = prepare_bundle(
            branch,
            tuple(datasets.values()),
            {"selected_trial_ids": requested},
            cancel,
            {"registry_bindings": sources},
        )
        rows, tracking_cache = {}, {}
        for index, trial_id in enumerate(requested):
            checkpoint(cancel)
            progress(index, len(requested), f"Shape decomposition · {trial_id}")
            trial = next((t for t in bundle.trials if t.trial_id == trial_id), None)
            try:
                if trial is None:
                    reason = next(
                        (
                            v["reason"]
                            for v in bundle.extras["unavailable_trials"]
                            if v["trial_id"] == trial_id
                        ),
                        "Native trial unavailable",
                    )
                    raise ValueError(reason)
                if not np.isfinite(trial.video).any():
                    raise ValueError(
                        trial.extras.get("missing_reason") or "Observed metric video unavailable"
                    )
                alignment = trial.extras["alignment"]
                reference_s = _reference_time(branch, trial.extras["summary"], alignment)
                if reference_s is None:
                    raise ValueError("Saved reconstruction reference time is unavailable")
                reference, geometry_id = _geometry(branch, trial, reference_s)
                dataset = trial.extras["dataset"]
                identity = dataset["dataset_sha256"]
                if identity not in tracking_cache:
                    tracking_cache[identity] = tracking_from_dataset(dataset, strict=True)
                tracking = tracking_cache[identity]
                native = trial.extras["native_time_relative_s"]
                view = trial_tracking_view(tracking, alignment, native)
                ref_view = tracked_pose_at_times(tracking, [alignment["segment_start_s"] + reference_s])
                sign = dataset["coordinate_conventions"]["camera_anterior_x_sign"]
                reference_angle = _holder_angles(ref_view, sign)[0]
                if not np.isfinite(reference_angle).all():
                    raise ValueError("Observed holder edges missing at saved reference time")
                holder = _continuous_change(_holder_angles(view, sign), reference_angle, native, reference_s)
                if frame_mode(branch) == "base_body_relative":
                    holder = holder - holder[:, :1]
                ids = tuple(
                    trial.extras["summary"].get("sensor_ids_base_to_tip")
                    or branch.diagnostics.get("sensor_ids", ())
                )
                order = [ids.index(s) for s in ORDER]
                discrete = np.array(
                    branch.arrays[f"trial_native_baseline_positions_mm::{trial_id}"], float, copy=True
                )[:, order, :2]
                discrete -= discrete[:, :1]
                valid = trial.extras.get("orientation_valid")
                if valid is not None:
                    discrete[~np.asarray(valid).all(axis=1)] = np.nan
                paths = controlled_paths(
                    reference,
                    trial.imu,
                    discrete,
                    trial.video,
                    holder,
                    smoothing=float(branch.parameters["spatial_smoothness"]),
                    huber_deg=float(branch.parameters["robust_huber_deg"]),
                    cancel=cancel,
                )
                quantities, metrics, common = compare_shapes(paths)
                # Same frozen-reference angle changes for holder/centre comparison, never a fitted gain.
                segment = np.deg2rad(quantities["D"]["segment_angle_deg"])
                ref_vector = np.diff(
                    ref_view.centers_xy[0, [ref_view.sensor_ids.index(s) for s in ORDER]], axis=0
                )
                ref_segment = np.arctan2(-ref_vector[:, 1], sign * ref_vector[:, 0])
                segment_change = _continuous_change(segment, ref_segment, native, reference_s)
                imu_tangent = np.array(
                    branch.arrays.get(
                        f"trial_native_tangent_change_deg::{trial_id}",
                        np.full((len(native), len(ORDER)), np.nan),
                    ),
                    dtype=float,
                    copy=True,
                )[:, order]
                if valid is not None:
                    imu_tangent[~np.asarray(valid).all(axis=1)] = np.nan
                rows[trial_id] = {
                    "status": "Completed" if common.all() else "Partial",
                    "reason": "" if common.all() else "Common support incomplete; missing data are not zero",
                    "time_s": np.array(native),
                    "video_time_s": np.array(view.timestamps_s),
                    "sensor_ids": ORDER,
                    "paths": paths,
                    "quantities": quantities,
                    "metrics": metrics,
                    "common_valid": common,
                    "holder_change_deg": np.rad2deg(holder),
                    "imu_tangent_change_deg": imu_tangent,
                    "video_segment_change_deg": np.rad2deg(segment_change),
                    "holder_to_segment_residual_deg": np.rad2deg(
                        wrap(segment_change - 0.5 * (holder[:, :-1] + holder[:, 1:]))
                    ),
                    "provenance": {
                        "dataset_sha256": identity,
                        "alignment": json_safe(alignment),
                        "reference_time_s": reference_s,
                        "reference_points_mm": reference,
                        "geometry_identity": geometry_id,
                        "scale": json_safe(dataset["scale"]),
                        "reference_frame": frame_mode(branch),
                    },
                }
            except (KeyError, ValueError, TypeError) as exc:
                rows[trial_id] = {"status": "Unavailable", "reason": str(exc)}
        checkpoint(cancel)
        progress(len(requested), len(requested), "Completed")
        return {
            "schema": SCHEMA,
            "generated_at": datetime.now(UTC).isoformat(),
            "run_id": run.run_id,
            "branch_id": branch_id,
            "provenance": bundle.provenance,
            "labels": LABELS,
            "limitations": LIMITATIONS,
            "trials": rows,
        }


def validate_diagnostics(result):
    if (
        not isinstance(result, dict)
        or result.get("schema") != SCHEMA
        or not isinstance(result.get("trials"), dict)
    ):
        raise ValueError("Unsupported shape diagnostics artifact")
    for row in result["trials"].values():
        if row.get("status") == "Unavailable":
            if not row.get("reason"):
                raise ValueError("Unavailable diagnostics must name the missing input")
            continue
        if row.get("status") not in {"Completed", "Partial"}:
            raise ValueError("Invalid shape diagnostic status")
        time = np.asarray(row["time_s"], float)
        if time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or not (np.diff(time) > 0).all():
            raise ValueError("Invalid shape-diagnostic native clock")
        if set(row["paths"]) != set(LABELS):
            raise ValueError("Incomplete shape-diagnostic paths")
        for points in row["paths"].values():
            if np.asarray(points).shape != (len(time), len(ORDER), 2):
                raise ValueError("Shape-diagnostic path dimensions differ")
        if tuple(row["sensor_ids"]) != ORDER:
            raise ValueError("Shape diagnostic sensor order differs")
        for name, shape in {
            "video_time_s": (len(time),),
            "common_valid": (len(time),),
            "holder_change_deg": (len(time), 8),
            "imu_tangent_change_deg": (len(time), 8),
            "video_segment_change_deg": (len(time), 7),
            "holder_to_segment_residual_deg": (len(time), 7),
        }.items():
            if np.asarray(row[name]).shape != shape:
                raise ValueError(f"Invalid shape diagnostic dimensions: {name}")
        if np.asarray(row["common_valid"]).dtype.kind != "b":
            raise ValueError("Shape diagnostic support must be boolean")
        for key in LABELS:
            expected = shape_quantities(row["paths"][key])
            for name, values in expected.items():
                saved = np.asarray(row["quantities"][key][name])
                if saved.shape != values.shape or not np.allclose(saved, values, equal_nan=True):
                    raise ValueError(f"Inconsistent shape diagnostic quantity: {key}/{name}")
            if row["metrics"][key]["paired_frames"] != int(np.sum(row["common_valid"])):
                raise ValueError("Shape diagnostic metrics use different support")
    return result


def save_diagnostics(result, path):
    return save_tracking_bundle(validate_diagnostics(result), Path(path))


def load_diagnostics(path):
    return validate_diagnostics(load_tracking_bundle(path))


def validate_history(state):
    if not isinstance(state, dict) or state.get("schema") != 1 or not isinstance(state.get("results"), list):
        raise ValueError("Unsupported shape diagnostic history")
    for result in state["results"]:
        validate_diagnostics(result)
    selected = state.get("selected", -1)
    if not isinstance(selected, int) or not -1 <= selected < len(state["results"]):
        raise ValueError("Invalid selected shape diagnostic history")
    return state
