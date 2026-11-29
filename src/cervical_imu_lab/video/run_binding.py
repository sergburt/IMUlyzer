"""Run-bound IMU views and provenance independent of reusable video tracking."""

import json
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np

from cervical_imu_lab.services.analysis_selection import result_semantic_sha256


def match_comparison_masks(entries):
    """Use identical retained samples for each branch's displayed agreement summary."""
    from .comparison import summarize_signed_difference, summarize_vector_magnitude

    for kind in ("angle", "spatial", "orientation"):
        values = [entry[kind] for entry in entries.values()]
        if not values:
            continue
        if any(value is None for value in values):
            # No cross-branch summary on a silently reduced estimator set.
            for entry in entries.values():
                entry[kind] = None
            continue
        if not all(np.array_equal(value.imu_time_s, values[0].imu_time_s) for value in values):
            raise ValueError(
                "Estimator branches have different native times; shared-mask comparison unavailable"
            )
        if kind != "angle" and not all(value.sensor_ids == values[0].sensor_ids for value in values):
            raise ValueError("Estimator comparisons must share exact sensor ordering")
        common = np.logical_and.reduce([value.valid for value in values])
        for entry in entries.values():
            value = entry[kind]
            metadata = {**value.metadata, "mask_policy": "selected_branch_intersection"}
            if kind == "angle":
                if "start_to_end" in metadata and not (common[0] and common[-1]):
                    metadata["start_to_end"] = {**metadata["start_to_end"], "available": False,
                                                "imu_change_deg": None, "video_change_deg": None}
                difference = np.where(common, value.signed_difference_deg, np.nan)
                entry[kind] = replace(
                    value,
                    valid=common.copy(),
                    signed_difference_deg=difference,
                    summary=summarize_signed_difference(difference, units="deg"),
                    metadata=metadata,
                )
            elif kind == "orientation":
                difference = np.where(common, value.signed_difference_deg, np.nan)
                summary = {
                    sensor: summarize_signed_difference(difference[:, index], units="deg")
                    for index, sensor in enumerate(value.sensor_ids)
                }
                entry[kind] = replace(
                    value,
                    valid=common.copy(),
                    signed_difference_deg=difference,
                    per_sensor=summary,
                    metadata=metadata,
                )
            else:
                difference = np.where(common, value.euclidean_difference_mm, np.nan)
                vector = np.where(common[..., None], value.vector_difference_mm, np.nan)
                summary = {
                    sensor: summarize_vector_magnitude(difference[:, index], units="mm")
                    for index, sensor in enumerate(value.sensor_ids)
                }
                components = {
                    sensor: {
                        axis: summarize_signed_difference(vector[:, index, column], units="mm")
                        for column, axis in enumerate(("x_anterior", "y_cranial"))
                    }
                    for index, sensor in enumerate(value.sensor_ids)
                }
                entry[kind] = replace(
                    value,
                    valid=common.copy(),
                    euclidean_difference_mm=difference,
                    vector_difference_mm=vector,
                    per_sensor=summary,
                    per_sensor_components=components,
                    metadata=metadata,
                )
    return entries


def trial_reference(result, trial_id):
    """Expose retained native samples; never substitute normalized phase as time."""
    time = result.arrays.get(f"trial_native_time::{trial_id}")
    positions = result.arrays.get(f"trial_native_positions_mm::{trial_id}")
    tangent = result.arrays.get(f"trial_native_tangent_change_deg::{trial_id}")
    if time is None or positions is None or tangent is None:
        if result.diagnostics.get("active_trial") == trial_id:
            return replace(
                result,
                diagnostics={
                    **result.diagnostics,
                    "video_comparison_sampling": "legacy_active_display_samples_native_unavailable",
                },
            )
        return None
    xyz = np.asarray(positions)
    if xyz.shape[-1] == 2:
        xyz = np.pad(xyz, ((0, 0), (0, 0), (0, 1)))
    return replace(
        result,
        time_s=np.asarray(time),
        positions=xyz,
        orientations_deg=np.asarray(tangent),
        signal_series={},
        trial_series={},
        diagnostics={
            **result.diagnostics,
            "active_trial": trial_id,
            "video_comparison_sampling": "retained_native_trial_samples",
        },
    )


def comparison_binding(
    root_result,
    branches,
    tracking,
    video_sha256,
    trial_id,
    synchronization,
    representation,
    reference_sample,
    camera_sign,
    *,
    run_sha256=None,
    branch_sha256=None,
):
    from cervical_imu_lab.video.model3d.poses import tracking_result_sha256

    return {
        "schema": "cervical_imu_lab.video_run_comparison.v1",
        "run_id": root_result.run_id,
        "run_sha256": run_sha256 or result_semantic_sha256(root_result),
        "branch_sha256": (
            {key: branch_sha256[key] for key in branches}
            if branch_sha256 is not None
            else {key: result_semantic_sha256(value) for key, value in branches.items()}
        ),
        "source_video_sha256": video_sha256,
        "tracking_result_sha256": tracking_result_sha256(tracking) if tracking is not None else None,
        "trial_id": trial_id,
        "trial_video_alignment": synchronization.diagnostics.get("alignment"),
        "paired_sampling_policy": (
            "native IMU timestamps; interpolate visible video edges only within contiguous support; "
            "maximum video gap 1.5 times median tracking timestamp interval; missing endpoints unavailable"
            if synchronization.diagnostics.get("alignment") else "legacy synchronization"
        ),
        "video_representation": representation,
        "reference_sample": reference_sample,
        "camera_anterior_sign": camera_sign,
        "synchronization": {
            "scale": synchronization.scale,
            "offset_s": synchronization.offset_s,
            "method": synchronization.method,
            "diagnostics": synchronization.diagnostics,
        },
        "evaluation_policy": "shared valid samples across selected estimator branches",
        "independent_accuracy": False,
        "tracking_recomputed_for_imu_run": False,
    }


def export_branch_comparisons(directory, binding, entries):
    """Export exact paired arrays/masks beside the reusable tracking dataset."""
    from cervical_imu_lab.services.estimator_branches import BRANCH_LABELS

    target = Path(directory) / "imu_run_comparisons"
    target.mkdir(parents=True, exist_ok=True)
    manifest = {"binding": binding, "branches": {}}
    for branch_id, comparisons in entries.items():
        if branch_id not in BRANCH_LABELS:
            raise ValueError("Unknown estimator branch export identity")
        arrays, summaries = {}, {}
        for kind, comparison in comparisons.items():
            if comparison is None:
                summaries[kind] = {"available": False}
                continue
            summary = {}
            for field in fields(comparison):
                value = getattr(comparison, field.name)
                if isinstance(value, np.ndarray):
                    arrays[f"{kind}/{field.name}"] = value
                else:
                    summary[field.name] = asdict(comparison)[field.name]
            summaries[kind] = summary
        np.savez_compressed(target / f"{branch_id}.npz", **arrays)
        manifest["branches"][branch_id] = {"arrays": f"{branch_id}.npz", "comparisons": summaries}
    (target / "comparison_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target
