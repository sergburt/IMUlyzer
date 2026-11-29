"""One native-time, endpoint-link comparison definition for every workspace.

Display selection is deliberately not an input. Each configuration uses the
same dataset and fixed pairwise validity rule; no estimator pooling, neutral
markers, alternate clocks, or changing camera scale is permitted.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services.analysis_selection import result_semantic_sha256

from .comparison import wrap_angle_difference_deg
from .measurement_dataset import json_safe, tracking_from_dataset
from .synchronization import interpolate_visible
from .trial_alignment import timeline_identity, trial_tracking_view, validate_alignment

SCHEMA = "cervical_imu_lab.shared_video_comparison.v1"
METRIC_DEFINITION = "endpoint_link_external_angle_change_v1"
METRIC = {
    "id": METRIC_DEFINITION,
    "quantity": "S1-S2 tangent minus S7-S8 tangent",
    "coordinates": "X_anterior_Y_cranial",
    "baseline": "first aligned IMU sample",
    "angular_difference": "principal_signed_degrees_[-180,180)",
    "endpoint_rule": "exact_aligned_start_and_end_no_extrapolation",
    "validity": "fixed_pairwise_observed_end_links_contiguous_video_support",
    "independent_accuracy": False,
}


def _finish(record):
    record = json_safe(record)
    record["comparison_sha256"] = hash_object(record)
    return record


def validate_comparison(record):
    """Read historical records without invoking any scientific calculation."""
    if not isinstance(record, Mapping) or record.get("schema") != SCHEMA:
        raise ValueError("Unsupported shared comparison record")
    if hash_object({key: value for key, value in record.items() if key != "comparison_sha256"}) != record.get(
        "comparison_sha256"
    ):
        raise ValueError("Shared comparison digest mismatch")
    return record


def endpoint_link_angles(positions, sensor_ids):
    """Absolute endpoint-link difference, with explicit holder identities."""
    ids = tuple(sensor_ids)
    if not all(sensor in ids for sensor in ("S1", "S2", "S7", "S8")):
        raise ValueError("Endpoint-angle measurements require observed S1, S2, S7 and S8")
    points = np.asarray(positions, dtype=float)
    if points.ndim != 3 or points.shape[1] != len(ids) or points.shape[2] < 2:
        raise ValueError("Position arrays must match declared sensor identities")
    top = points[:, ids.index("S1"), :2] - points[:, ids.index("S2"), :2]
    base = points[:, ids.index("S7"), :2] - points[:, ids.index("S8"), :2]
    values = wrap_angle_difference_deg(
        np.rad2deg(np.arctan2(top[:, 1], top[:, 0]) - np.arctan2(base[:, 1], base[:, 0]))
    )
    valid = (
        np.isfinite(top).all(axis=1)
        & np.isfinite(base).all(axis=1)
        & (np.linalg.norm(top, axis=1) > 1e-9)
        & (np.linalg.norm(base, axis=1) > 1e-9)
    )
    return np.where(valid, values, np.nan)


def _relative_times(time_s, alignment):
    times = np.asarray(time_s, dtype=float)
    identity = timeline_identity(times)
    expected = alignment["imu_timeline"]
    if (
        identity["sample_count"] != expected["sample_count"]
        or identity["elapsed_timestamps_sha256"] != expected["elapsed_timestamps_sha256"]
    ):
        raise ValueError("Comparison requires exact frozen native IMU samples, not a display/phase grid")
    if not (
        np.isclose(times[0], 0, rtol=0, atol=1e-9)
        or np.isclose(times[0], expected["first_s"], rtol=0, atol=1e-9)
    ):
        raise ValueError("IMU clock origin does not match the frozen alignment")
    return times - times[0]


def _video_positions(dataset, view, frame_mode, *, base_reference_angle=None):
    """Use the dataset's captured scale, never estimate from aligned endpoints."""
    scale = dataset["scale"].get("mm_per_px")
    if scale is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Fixed video scale unavailable; review the exact mapping reference frame")
    ids = tuple(view.sensor_ids)
    if "S8" not in ids:
        raise ValueError("Mapped S8 base is unavailable")
    sign = dataset["coordinate_conventions"]["camera_anterior_x_sign"]
    base = ids.index("S8")
    positions = np.array(view.centers_xy, dtype=float, copy=True)
    positions -= positions[:, base : base + 1]
    positions[..., 0] *= scale * sign
    positions[..., 1] *= -scale
    if frame_mode == "base_body_relative":
        base_angle = np.arctan2(
            -np.sin(view.orientation_rad[:, base]), sign * np.cos(view.orientation_rad[:, base])
        )
        if base_reference_angle is None:
            raise ValueError("Saved reconstruction base-rotation reference unavailable in video")
        change = base_angle - base_reference_angle
        cosine, sine = np.cos(change)[:, None], np.sin(change)[:, None]
        x, y = positions[..., 0].copy(), positions[..., 1].copy()
        positions[..., 0], positions[..., 1] = cosine * x + sine * y, -sine * x + cosine * y
    elif frame_mode not in {"base_gravity_aligned", "base_translated_gravity_aligned"}:
        raise ValueError("Unsupported saved RUN reference frame for video comparison")
    valid = view.valid & view.valid[:, base, None]
    positions[~valid] = np.nan
    return positions


def video_endpoint_reference(dataset, alignment):
    """Native video endpoint-link outcome, independent of IMU configuration."""
    return _video_endpoint_reference(dataset, alignment)


def _video_endpoint_reference(dataset, alignment, validated_tracking=None, prepared_views=None):
    """Reuse validated source observations within a single comparison call."""
    result = {
        "available": False,
        "reason": "",
        "video_change_deg": None,
        "coverage": 0.0,
        "metric_definition": METRIC_DEFINITION,
        "dataset_sha256": dataset.get("dataset_sha256"),
        "alignment_sha256": alignment.get("alignment_sha256") if alignment else None,
    }
    try:
        if validated_tracking is None:
            tracking = tracking_from_dataset(dataset)
            validate_alignment(alignment, video_sha256=dataset["video_identity"]["sha256"])
        else:
            tracking = validated_tracking
        targets = np.array([alignment["segment_start_s"], alignment["segment_end_s"]])
        max_gap = (
            1.5 * float(np.median(np.diff(tracking.timestamps_s))) if len(tracking.timestamps_s) > 1 else None
        )
        # Derive centres from interpolated rigid edges, exactly as the full view.
        from types import SimpleNamespace

        edges = np.stack(
            [
                interpolate_visible(
                    tracking.timestamps_s,
                    tracking.endpoints_xy[:, i],
                    targets,
                    visible=tracking.valid[:, i],
                    max_gap_s=max_gap,
                )
                for i in range(len(tracking.sensor_ids))
            ],
            axis=1,
        )
        vector = edges[..., 1, :] - edges[..., 0, :]
        length = np.linalg.norm(vector, axis=-1)
        tangent = np.divide(
            vector, length[..., None], out=np.full_like(vector, np.nan), where=length[..., None] > 1e-9
        )
        normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
        profile = tracking.profile
        scale_length = profile.centre_scale_length(length)[..., None]
        centres = edges.mean(axis=-2) + scale_length / profile.edge_height_mm * (
            profile.center_offset_parallel_mm * tangent
            + profile.facing_sign * profile.center_offset_normal_mm * normal
        )
        view = SimpleNamespace(
            sensor_ids=tracking.sensor_ids,
            centers_xy=centres,
            valid=np.isfinite(edges).all(axis=(-1, -2)) & (length > 1e-9),
            orientation_rad=np.arctan2(vector[..., 1], vector[..., 0]),
        )
        positions = _video_positions(dataset, view, "base_gravity_aligned")
        angles = endpoint_link_angles(positions, tracking.sensor_ids)
        valid = np.isfinite(angles)
        result.update(
            endpoint_video_times_s=targets.tolist(),
            endpoint_angles_deg=json_safe(angles),
            endpoint_valid=valid.tolist(),
            coverage=float(valid.mean()),
            available=bool(valid.all()),
        )
        if valid.all():
            result["video_change_deg"] = float(wrap_angle_difference_deg(angles[-1] - angles[0]))
        else:
            result["reason"] = "Endpoint-angle observations incomplete; no replacement reference used"
    except (ValueError, KeyError, TypeError) as exc:
        result["reason"] = str(exc)
    if dataset.get("draft_calculations"):
        from .draft_predictions import support_summary

        endpoint_times = (
            [alignment["segment_start_s"], alignment["segment_end_s"]]
            if alignment and "segment_start_s" in alignment and "segment_end_s" in alignment else None)
        result["draft_calculations"] = support_summary(
            dataset, endpoint_times, calculation_times=endpoint_times, _views=prepared_views)
    return result


def compare_endpoint_outcome(imu_change_deg, reference):
    available = bool(
        reference.get("available") and imu_change_deg is not None and np.isfinite(imu_change_deg)
    )
    signed = (
        float(wrap_angle_difference_deg(imu_change_deg - reference["video_change_deg"]))
        if available
        else None
    )
    return {
        **json_safe(reference),
        "available": available,
        "imu_change_deg": json_safe(imu_change_deg),
        "signed_difference_deg": signed,
        "absolute_difference_deg": abs(signed) if signed is not None else None,
        "reason": reference.get("reason", "")
        if available
        else reference.get("reason") or "IMU endpoint-angle unavailable",
    }


@dataclass(frozen=True)
class PreparedComparison:
    """Validated worker-local dataset view, reused without changing observations."""

    dataset: object
    tracking: object
    strict_tracking: object
    draft_inclusion: object
    native_cache: dict | None = None

    @property
    def draft_views(self):
        return self.strict_tracking, self.tracking, self.draft_inclusion


def prepare_comparison(dataset, *, cache_native=False):
    from .draft_predictions import calculation_view

    strict = tracking_from_dataset(dataset, strict=True)
    policy = dataset.get("draft_calculations")
    mask = np.asarray(policy["inclusion_mask"], bool) if policy else None
    return PreparedComparison(dataset, calculation_view(strict, policy), strict, mask,
                              {} if cache_native else None)


def compare_native_positions(
    time_s,
    positions,
    sensor_ids,
    dataset,
    alignment,
    *,
    run_id,
    run_sha256,
    trial_id,
    configuration_sha256,
    branch_id=None,
    frame_mode="base_translated_gravity_aligned",
    reference_time_s=None,
    _prepared=None,
    _serialize=True,
):
    """Common entry point for retained RUNs and native Methods attempt outputs."""
    if _prepared is not None and _prepared.dataset is not dataset:
        raise ValueError("Prepared comparison belongs to a different dataset")
    binding = {
        "run_id": run_id,
        "run_sha256": run_sha256,
        "trial_id": trial_id,
        "configuration_sha256": configuration_sha256,
        "branch_id": branch_id,
        "dataset_sha256": dataset.get("dataset_sha256"),
        "alignment_sha256": alignment.get("alignment_sha256") if alignment else None,
        "metric_definition": METRIC,
        "reference_frame_mode": frame_mode,
        "spatial_reference_time_s": reference_time_s,
    }
    output = {
        "schema": SCHEMA,
        "binding": binding,
        "available": False,
        "reason": "",
        "angle": {},
        "spatial": {},
        "endpoint": {},
        "metric_definition": METRIC,
    }
    cache = _prepared.native_cache if _prepared is not None else None
    try:
        tracking = _prepared.tracking if _prepared is not None else tracking_from_dataset(dataset)
        validate_alignment(alignment, trial_id=trial_id, video_sha256=dataset["video_identity"]["sha256"])
        time = _relative_times(time_s, alignment)
        if cache is not None:
            key = (hash_object(alignment), time.shape, time.tobytes(), frame_mode, reference_time_s)
            if cache.get("key") != key:
                # One native clock/frame per dataset, not one full copy per grid
                # cell. No IMU values or configuration-dependent masks are cached.
                cache.clear()
                cache["key"] = key
        if cache is not None and "view" in cache:
            view = cache["view"]
        else:
            view = trial_tracking_view(tracking, alignment, time)
            if cache is not None:
                cache["view"] = view
        ids = tuple(sensor_ids)
        if len(ids) != len(set(ids)) or not set(view.sensor_ids).issubset(ids):
            raise ValueError("IMU and video sensor/holder correspondence is incomplete")
        imu_positions = np.asarray(positions, dtype=float)[..., :2]
        if imu_positions.shape != (len(time), len(ids), 2):
            raise ValueError("Native position samples do not match the declared trial/sensors")
        imu_positions = imu_positions[:, [ids.index(sensor) for sensor in view.sensor_ids]]
        imu_positions = (
            imu_positions - imu_positions[:, view.sensor_ids.index("S8") : view.sensor_ids.index("S8") + 1]
        )
        # Endpoint-link difference is rigid-rotation invariant. An unavailable
        # body-rotation anchor must not discard otherwise observed angle data.
        if cache is not None and "gravity_positions" in cache:
            gravity_positions = cache["gravity_positions"]
        else:
            gravity_positions = _video_positions(dataset, view, "base_translated_gravity_aligned")
            if cache is not None:
                cache["gravity_positions"] = gravity_positions
        spatial_reason = ""
        try:
            base_reference_angle = None
            if frame_mode == "base_body_relative":
                if reference_time_s is None:
                    raise ValueError(
                        "Saved RUN reconstruction reference time is required for body-relative comparison"
                    )
                base_index = tracking.sensor_ids.index("S8")
                target_reference = alignment["segment_start_s"] + float(reference_time_s)
                max_gap = (
                    1.5 * float(np.median(np.diff(tracking.timestamps_s)))
                    if len(tracking.timestamps_s) > 1
                    else None
                )
                reference_edges = interpolate_visible(
                    tracking.timestamps_s,
                    tracking.endpoints_xy[:, base_index],
                    [target_reference],
                    visible=tracking.valid[:, base_index],
                    max_gap_s=max_gap,
                )[0]
                vector = reference_edges[1] - reference_edges[0]
                if not np.isfinite(vector).all() or np.linalg.norm(vector) <= 1e-9:
                    raise ValueError(
                        "Video observations do not cover the saved reconstruction reference time"
                    )
                sign = dataset["coordinate_conventions"]["camera_anterior_x_sign"]
                base_reference_angle = float(np.arctan2(-vector[1], sign * vector[0]))
            if cache is not None and "video_positions" in cache:
                video_positions = cache["video_positions"]
            else:
                video_positions = _video_positions(
                    dataset, view, frame_mode, base_reference_angle=base_reference_angle
                )
                if cache is not None:
                    cache["video_positions"] = video_positions
        except ValueError as exc:
            spatial_reason = str(exc)
            video_positions = np.full_like(gravity_positions, np.nan)
        imu_absolute = endpoint_link_angles(imu_positions, view.sensor_ids)
        video_absolute = endpoint_link_angles(gravity_positions, view.sensor_ids)
        imu_angle = wrap_angle_difference_deg(imu_absolute - imu_absolute[0])
        video_angle = wrap_angle_difference_deg(video_absolute - video_absolute[0])
        valid = np.isfinite(imu_angle) & np.isfinite(video_angle)
        difference = np.where(valid, wrap_angle_difference_deg(imu_angle - video_angle), np.nan)
        output["angle"] = {
            "imu_time_s": time,
            "video_time_s": view.timestamps_s,
            "imu_angle_deg": imu_angle,
            "video_angle_deg": video_angle,
            "signed_difference_deg": difference,
            "valid": valid,
            "sample_count": int(valid.sum()),
            "coverage": float(valid.mean()),
            "mae_deg": float(np.mean(np.abs(difference[valid]))) if valid.any() else None,
        }
        spatial_valid = np.isfinite(imu_positions).all(axis=-1) & np.isfinite(video_positions).all(axis=-1)
        vector = np.where(spatial_valid[..., None], imu_positions - video_positions, np.nan)
        output["spatial"] = {
            "available": bool(spatial_valid.any()),
            "reason": spatial_reason,
            "sensor_ids": list(view.sensor_ids),
            "imu_time_s": time,
            "imu_positions_mm": imu_positions,
            "video_positions_mm": video_positions,
            "vector_difference_mm": vector,
            "euclidean_difference_mm": np.linalg.norm(vector, axis=-1),
            "imu_displacement_mm": np.linalg.norm(imu_positions - imu_positions[0], axis=-1),
            "video_displacement_mm": np.linalg.norm(video_positions - video_positions[0], axis=-1),
            "valid": spatial_valid,
            "scale": dataset["scale"],
        }
        views = _prepared.draft_views if _prepared is not None else None
        if cache is not None and "reference" in cache:
            reference = cache["reference"]
        else:
            reference = _video_endpoint_reference(dataset, alignment, tracking, views)
            if cache is not None:
                cache["reference"] = reference
        imu_change = (
            float(wrap_angle_difference_deg(imu_absolute[-1] - imu_absolute[0]))
            if np.isfinite(imu_absolute[[0, -1]]).all()
            else None
        )
        output["endpoint"] = compare_endpoint_outcome(imu_change, reference)
        output["available"] = bool(valid.any())
        output["reason"] = spatial_reason or (
            "" if valid.all() else "Incomplete paired observations; missing samples retained"
        )
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        output["reason"] = str(exc)
        output["endpoint"] = {
            "available": False,
            "reason": str(exc),
            "coverage": 0.0,
            "signed_difference_deg": None,
            "absolute_difference_deg": None,
        }
    if dataset.get("draft_calculations"):
        from .draft_predictions import support_summary

        times = ([alignment["segment_start_s"], alignment["segment_end_s"]]
                 if alignment and "segment_start_s" in alignment and "segment_end_s" in alignment else None)
        output["draft_calculations"] = support_summary(
            dataset, times, calculation_times=output["angle"].get("video_time_s"),
            _views=_prepared.draft_views if _prepared is not None else None)
    return _finish(output) if _serialize else output


def compare_trial(run, trial_id, dataset, alignment=None, *, branch_id=None, run_sha256=None):
    frozen = run.context.get("trial_video_alignments", {}).get(trial_id)
    identity = run_sha256 or result_semantic_sha256(run)
    parameters = json_safe(run.parameters)
    kwargs = dict(
        run_id=run.run_id,
        run_sha256=identity,
        trial_id=trial_id,
        configuration_sha256=hash_object(parameters),
        branch_id=branch_id,
        frame_mode=run.parameters.get("reference_frame_mode", "base_translated_gravity_aligned"),
    )
    try:
        if run.position_unit != "mm":
            raise ValueError("Shared video comparison requires saved IMU positions in millimetres")
        validate_alignment(frozen, trial_id=trial_id)
        if alignment is not None and json_safe(alignment) != json_safe(frozen):
            raise ValueError("Requested alignment differs from the selected RUN; reprocess before comparing")
        alignment = frozen
        if branch_id is not None:
            from cervical_imu_lab.services.estimator_branches import branch_result

            run = branch_result(run, branch_id)
            branch_alignment = run.context.get("trial_video_alignments", {}).get(trial_id)
            if json_safe(branch_alignment) != json_safe(frozen):
                raise ValueError("Estimator branch alignment differs from the frozen RUN")
            kwargs["configuration_sha256"] = hash_object(json_safe(run.parameters))
            kwargs["frame_mode"] = run.parameters.get(
                "reference_frame_mode", "base_translated_gravity_aligned"
            )
        source = run.source_hashes.get(trial_id) or run.source_hashes.get(f"trial:{trial_id}")
        if source:
            validate_alignment(alignment, source_sha256=source)
        time = run.arrays.get(f"trial_native_time::{trial_id}")
        positions = run.arrays.get(f"trial_native_positions_mm::{trial_id}")
        if time is None or positions is None:
            raise ValueError("Selected RUN has no retained native trial positions; reprocess this trial")
        summary = run.diagnostics.get("per_trial_summary", {}).get(trial_id, {})
        ids = summary.get("sensor_ids_base_to_tip") or run.diagnostics.get("sensor_ids", ())
        reference = summary.get("curve_reference_trial_time_s")
        if reference is None:
            policy = summary.get("curve_reference_sample", run.parameters.get("curve_reference_sample"))
            if policy == "start":
                reference = 0.0
            elif policy == "end":
                reference = alignment["imu_timeline"]["duration_s"]
            elif policy == "mapped_time":
                reference = run.parameters.get("curve_reference_time_s")
        kwargs["reference_time_s"] = reference
        return compare_native_positions(time, positions, ids, dataset, alignment, **kwargs)
    except (ValueError, KeyError, TypeError) as exc:
        return _finish(
            {
                "schema": SCHEMA,
                "binding": {
                    **kwargs,
                    "dataset_sha256": dataset.get("dataset_sha256"),
                    "alignment_sha256": frozen.get("alignment_sha256") if frozen else None,
                },
                "available": False,
                "reason": str(exc),
                "angle": {},
                "spatial": {},
                "endpoint": {"available": False, "reason": str(exc), "coverage": 0.0},
                "metric_definition": METRIC,
            }
        )


def aggregate_endpoint_disagreement(records):
    endpoints = [record.get("endpoint", record) for record in records]
    valid = [
        row for row in endpoints if row.get("available") and row.get("absolute_difference_deg") is not None
    ]
    return {
        "metric": "median_absolute_start_to_end_angular_disagreement_deg",
        "value": float(np.median([row["absolute_difference_deg"] for row in valid])) if valid else None,
        "included_trials": len(valid),
        "total_trials": len(endpoints),
        "coverage": len(valid) / len(endpoints) if endpoints else 0.0,
        "signed_differences_deg": [row["signed_difference_deg"] for row in valid],
        "independent_accuracy": False,
    }
