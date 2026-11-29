"""Frozen-revision adapter for Video's shared mapped-centre uncertainty model."""

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from cervical_imu_lab.persistence.hashing import hash_file, hash_object

from . import shared_holder_uncertainty
from .measurement_dataset import json_safe
from .models import HolderEdge, HolderGeometryProfile
from .geometry_policy import revision_uses_offsets
from .uncertainty import HolderUncertaintyBudget

LABEL = "Propagated measurement uncertainty—not tracking accuracy."
LIMITATIONS = (
    "Partial first-order image-centre localization budget; not a confidence interval. "
    "Millimetres use nominal scale, not full S8-relative coordinate uncertainty. "
    "Common reference, height and offset errors are shared across holders; no division by √N. "
    "Tracking error, perspective, depth and timing are excluded."
)


def revision_uncertainty(dataset):
    """Calculate from saved manual mapping only; never from editor or predicted edges."""
    tracking = dataset["tracking"]
    metadata = tracking.get("metadata", {})
    revision = metadata.get("tracking_revision", {})
    inputs = revision.get("inputs") or {}
    mapped = dataset.get("initial_geometry") or {}
    mapped = mapped.get("metadata", mapped)
    profile = inputs.get("profile", mapped.get("profile", {})) or {}
    raw_edges = inputs.get("initial_edges", mapped.get("endpoints_xy"))
    frame = inputs.get("reference_frame", mapped.get("frame_index", mapped.get("reference_frame")))
    policy_error = ""
    try:
        use_offsets = revision_uses_offsets(metadata, mapped, default=None)
    except ValueError as exc:
        use_offsets, policy_error = None, str(exc)
    mapping_time = mapped.get("timestamp_s", mapped.get("reference_timestamp_s"))
    times = dataset["video_identity"].get("timestamps_s", [])
    if isinstance(frame, int) and 0 <= frame < len(times):
        mapping_time = times[frame]
    elif frame in tracking["frame_indices"]:
        mapping_time = tracking["timestamps_s"][tracking["frame_indices"].index(frame)]
    frozen = json_safe(
        {
            "profile": profile,
            "mapped_edges": raw_edges,
            "mapping_frame": frame,
            "mapping_timestamp_s": mapping_time,
            "use_offsets": use_offsets,
            "video_identity": dataset["video_identity"],
            "tracking_revision": revision,
        }
    )
    output = {
        "dataset": dataset["dataset_sha256"],
        "revision_id": revision.get("id"),
        "available": False,
        "partial": False,
        "inputs": frozen,
        "inputs_sha256": hash_object(frozen),
        "missing_inputs": [],
        "rows": [],
        "result": None,
        "calculation_source_sha256": hash_file(Path(shared_holder_uncertainty.__file__)),
        "meaning": LABEL,
        "limitations": LIMITATIONS,
    }
    missing = output["missing_inputs"]
    if policy_error:
        missing.append(policy_error)
    required = ("edge_height_mm", "center_offset_parallel_mm", "center_offset_normal_mm", "facing_sign")
    for key in required:
        if profile.get(key) is None:
            missing.append(key)
    if not isinstance(use_offsets, bool):
        missing.append("sensor_center_offset_applied (Use measured sensor-centre offset)")
    if frame is None:
        missing.append("mapping reference frame")
    reference = profile.get("common_reference_edge")
    if not isinstance(reference, Mapping):
        missing.append("common_reference_edge (separately mapped reference endpoints and frame)")
    endpoint_sigma = profile.get("endpoint_sigma_px_assumed")
    if endpoint_sigma is None:
        missing.append("endpoint_sigma_px_assumed (Endpoint uncertainty σ)")
    if not raw_edges:
        missing.append("mapped holder edges")
    if missing:
        output["reason"] = "Missing saved inputs: " + "; ".join(missing)
        return output
    try:
        points = np.asarray(reference.get("endpoints_xy"), float)
        if points.shape != (2, 2) or not np.isfinite(points).all():
            raise ValueError("common_reference_edge endpoints must be finite 2-D points")
        length = float(np.linalg.norm(points[1] - points[0]))
        if length <= 1e-9:
            raise ValueError("common_reference_edge length must be positive")
        if (
            not isinstance(frame, int)
            or mapping_time is None
            or reference.get("frame_index") != frame
            or reference.get("video_sha256") != dataset["video_identity"]["sha256"]
            or reference.get("timestamp_s") is None
            or not np.isclose(reference["timestamp_s"], mapping_time, rtol=0, atol=1e-9)
        ):
            raise ValueError("common_reference_edge video/frame/timestamp differs from the saved mapping")
        if profile.get("reference_edge_length_px") is not None and not np.isclose(
            profile["reference_edge_length_px"], length, rtol=0, atol=1e-9
        ):
            raise ValueError("reference_edge_length_px differs from common_reference_edge endpoints")
        model = HolderGeometryProfile(
            name=profile.get("name") or "Saved mapped holder",
            sensor_ids=tuple(tracking["sensor_ids"]),
            reference_edge_length_px=length,
            **{key: profile[key] for key in required},
        )
        sigmas = {}
        for key in (
            "edge_height_sigma_mm",
            "center_offset_parallel_sigma_mm",
            "center_offset_normal_sigma_mm",
        ):
            value = profile.get(key)
            active = key == "edge_height_sigma_mm" or use_offsets
            if active and (value is None or value == 0):
                missing.append(key + " (unknown σ; excluded)")
            sigmas[key] = value if active and value is not None else 0.0
        budget = HolderUncertaintyBudget(endpoint_sigma_px=endpoint_sigma, **sigmas)
        if isinstance(raw_edges, list):
            if raw_edges and isinstance(raw_edges[0], Mapping):
                ids = [row["sensor_id"] for row in raw_edges]
                if len(set(ids)) != len(ids):
                    raise ValueError("mapped holder edges contain duplicate sensor identities")
                pairs = {row["sensor_id"]: row for row in raw_edges}
            else:
                pairs = dict(zip(mapped.get("sensor_ids", tracking["sensor_ids"]), raw_edges, strict=True))
        else:
            pairs = raw_edges
        if set(pairs) - set(tracking["sensor_ids"]):
            raise ValueError("mapped holder edges contain unknown sensor identities")
        edges, rows = [], []
        for sensor in tracking["sensor_ids"]:
            pair = pairs.get(sensor)
            reason = ""
            try:
                if pair is None or isinstance(pair, Mapping) and not pair.get("visible", True):
                    raise ValueError("visible mapped edge unavailable")
                if isinstance(pair, Mapping):
                    pair = [pair["lower_xy"], pair["upper_xy"]]
                edges.append(HolderEdge(sensor, pair[0], pair[1], frame_index=frame))
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                reason = f"mapped edge {sensor}: {exc}"
                missing.append(reason)
            rows.append({"sensor": sensor, "reason": reason})
        if not edges:
            raise ValueError("No usable saved mapped holder edges")
        result = shared_holder_uncertainty.mapped_center_uncertainty(
            edges, model, budget, use_offsets=use_offsets
        )
        quantities = (
            "scale_sigma_mm_per_px",
            "orientation_sigma_deg",
            "center_rms_px",
            "center_rms_nominal_mm",
            "local_rms_nominal_mm",
            "shared_rms_nominal_mm",
        )
        indices = {sensor: i for i, sensor in enumerate(result["sensor_ids"])}
        for row in rows:
            index = indices.get(row["sensor"])
            row.update({key: None if index is None else float(result[key][index]) for key in quantities})
        output.update(
            available=True,
            partial=bool(missing),
            rows=rows,
            result=json_safe(result),
            medians={key: float(np.median(result[key])) for key in quantities},
        )
        if result["linearization_warning"]:
            missing.append("Large-error first-order approximation may be unreliable")
    except (TypeError, ValueError, KeyError, IndexError) as exc:
        missing.append(str(exc))
    output["reason"] = "; ".join(missing)
    return output
