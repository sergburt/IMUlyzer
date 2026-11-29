"""Explicit reviewed-anchor protocol and conservative offline TAPNext fusion.

No predicted position is used as a reviewed query. Raw baseline and every
directional model pass are retained separately from the displayed result.
"""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

CORRECTION_VERSION = "tapnext_reviewed_bidirectional_v1"
FORWARD_VERSION = "tapnext_reviewed_forward_only_v1"
DEFAULT_MODE = "forward_backward"
FORWARD_MODE = "forward_only"
RESET_POLICY = "independent_holder_manual_endpoints_fresh_state_v1"


def correction_mode(payload):
    mode = payload.get("correction_mode", DEFAULT_MODE)
    expected = {DEFAULT_MODE: CORRECTION_VERSION, FORWARD_MODE: FORWARD_VERSION}
    if mode not in expected or payload.get("version") != expected[mode]:
        raise ValueError("Unsupported TAPNext correction mode/version")
    return mode


BASELINE_FIELDS = (
    "endpoints_xy",
    "centers_xy",
    "orientation_rad",
    "confidence",
    "valid",
    "endpoint_observed",
    "observation_source",
    "edge_length_ratio",
)


def build_correction_payload(edges, reviewed, indices, shape, threshold, *, mode=DEFAULT_MODE):
    if mode not in (DEFAULT_MODE, FORWARD_MODE):
        raise ValueError("Unsupported TAPNext correction mode")
    anchors = []
    by_id = {edge.sensor_id: (i, edge) for i, edge in enumerate(edges)}
    corrected = set(range(len(edges))) if mode == FORWARD_MODE else set()
    for frame, frame_edges in reviewed.items():
        if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
            raise ValueError("reviewed keyframe indices must be integers")
        if frame not in indices:
            raise ValueError("reviewed keyframe is absent from the tracked frame sequence")
        seen = set()
        for edge in frame_edges:
            if edge.sensor_id not in by_id or edge.sensor_id in seen:
                raise ValueError("reviewed keyframe has unknown or duplicate holder identity")
            seen.add(edge.sensor_id)
            holder, initial = by_id[edge.sensor_id]
            if edge.frame_index != frame or not edge.visible:
                raise ValueError("reviewed holder must be visible on its declared keyframe")
            if frame == indices[0]:
                if (
                    not np.array_equal(edge.endpoints_xy, initial.endpoints_xy)
                    or edge.confidence != initial.confidence
                ):
                    raise ValueError("reviewed initial keyframe conflicts with initial mapping")
            else:
                corrected.add(holder)
            anchors.append(
                dict(
                    frame_index=int(frame),
                    holder_index=holder,
                    sensor_id=edge.sensor_id,
                    endpoints_xy=edge.endpoints_xy.tolist(),
                    confidence=float(edge.confidence),
                )
            )
    # Validate even an initial-only supplied mapping; do not silently ignore it.
    for holder in corrected:
        edge = edges[holder]
        if not any(a["holder_index"] == holder and a["frame_index"] == indices[0] for a in anchors):
            anchors.append(
                dict(
                    frame_index=int(indices[0]),
                    holder_index=holder,
                    sensor_id=edge.sensor_id,
                    endpoints_xy=edge.endpoints_xy.tolist(),
                    confidence=float(edge.confidence),
                )
            )
    payload = dict(
        version=FORWARD_VERSION if mode == FORWARD_MODE else CORRECTION_VERSION,
        agreement_threshold_px=float(threshold),
        anchors=sorted(anchors, key=lambda a: (a["holder_index"], a["frame_index"])),
    )
    if mode == FORWARD_MODE:
        payload.update(correction_mode=mode, state_reset_policy=RESET_POLICY)
    validate_correction_payload(payload, "tapnext", indices, shape)
    payload["anchors"] = [a for a in payload["anchors"] if a["holder_index"] in corrected]
    return payload if corrected else None


def validate_correction_payload(payload, backend, indices, shape):
    if backend != "tapnext":
        raise ValueError("reviewed correction protocol is supported only by TAPNext++")
    mode = correction_mode(payload)
    if mode == FORWARD_MODE and payload.get("state_reset_policy") != RESET_POLICY:
        raise ValueError("Unsupported forward-only state reset policy")
    threshold = float(payload["agreement_threshold_px"])
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("correction agreement threshold must be positive finite pixels")
    height, width = shape
    seen = set()
    identity = {}
    for anchor in payload["anchors"]:
        frame, holder = anchor["frame_index"], anchor["holder_index"]
        if (
            isinstance(frame, bool)
            or not isinstance(frame, (int, np.integer))
            or isinstance(holder, bool)
            or not isinstance(holder, (int, np.integer))
        ):
            raise ValueError("anchor frame and holder indices must be integers")
        if frame not in indices or not 0 <= holder < 8 or (frame, holder) in seen:
            raise ValueError("correction anchor has absent frame or invalid/duplicate holder")
        seen.add((frame, holder))
        sensor_id = str(anchor["sensor_id"])
        if not sensor_id or (holder in identity and identity[holder] != sensor_id):
            raise ValueError("correction anchor holder identity is inconsistent")
        identity[holder] = sensor_id
        xy = np.asarray(anchor["endpoints_xy"], dtype=float)
        if (
            xy.shape != (2, 2)
            or not np.isfinite(xy).all()
            or np.any(xy < 0)
            or np.any(xy[:, 0] > width - 1)
            or np.any(xy[:, 1] > height - 1)
            or np.linalg.norm(xy[1] - xy[0]) <= 1e-9
        ):
            raise ValueError(
                "reviewed endpoints must be finite, distinct and in bounds; order is lower, upper"
            )
        confidence = float(anchor.get("confidence", 1.0))
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("reviewed confidence must lie in [0, 1]")
    if len(set(identity.values())) != len(identity):
        raise ValueError("correction sensor identity is mapped to multiple holders")
    if mode == FORWARD_MODE and (
            set(identity) != set(range(8)) or
            any((int(indices[0]), holder) not in seen for holder in range(8))):
        raise ValueError("Forward-only mode requires all eight explicit initial holder anchors")


def correction_schedule(payload, indices):
    """Inclusive source-sequence slices, retaining original endpoint identities."""
    if correction_mode(payload) == FORWARD_MODE:
        return forward_schedule(payload, indices)
    positions = {int(frame): i for i, frame in enumerate(indices)}
    schedule = []
    for holder in sorted({a["holder_index"] for a in payload["anchors"]}):
        anchors = sorted(
            (a for a in payload["anchors"] if a["holder_index"] == holder), key=lambda a: a["frame_index"]
        )
        if not anchors or anchors[0]["frame_index"] != int(indices[0]):
            raise ValueError("corrected holders require an explicit reviewed initial anchor")
        for left, right in zip(anchors, anchors[1:], strict=False):
            for anchor, other, direction in ((left, right, "forward"), (right, left, "reverse")):
                start, stop = positions[anchor["frame_index"]], positions[other["frame_index"]]
                seq = list(range(start, stop + (1 if start <= stop else -1), 1 if start <= stop else -1))
                schedule.append(
                    dict(
                        holder_index=holder,
                        point_indices=[holder * 2, holder * 2 + 1],
                        anchor_frame_index=anchor["frame_index"],
                        direction=direction,
                        sequence_indices=seq,
                        frame_indices=[int(indices[i]) for i in seq],
                        endpoints_xy=anchor["endpoints_xy"],
                        roi_anchor_points_xy=left["endpoints_xy"] + right["endpoints_xy"],
                    )
                )
        last = anchors[-1]
        start = positions[last["frame_index"]]
        if start < len(indices) - 1:
            seq = list(range(start, len(indices)))
            schedule.append(
                dict(
                    holder_index=holder,
                    point_indices=[holder * 2, holder * 2 + 1],
                    anchor_frame_index=last["frame_index"],
                    direction="forward",
                    sequence_indices=seq,
                    frame_indices=[int(indices[i]) for i in seq],
                    endpoints_xy=last["endpoints_xy"],
                    roi_anchor_points_xy=last["endpoints_xy"],
                )
            )
    return schedule


def forward_schedule(payload, indices):
    """Half-open per-holder intervals: the next reference owns its own frame.

    No future reference coordinates enter queries, ROI selection or cache keys.
    The final interval includes the selected end, even for a one-frame tail.
    """
    positions = {int(frame): i for i, frame in enumerate(indices)}
    schedule = []
    for holder in sorted({a["holder_index"] for a in payload["anchors"]}):
        anchors = sorted((a for a in payload["anchors"] if a["holder_index"] == holder),
                         key=lambda a: a["frame_index"])
        if not anchors or anchors[0]["frame_index"] != int(indices[0]):
            raise ValueError("Forward-only holders require an explicit reviewed initial anchor")
        for i, anchor in enumerate(anchors):
            stop = positions[anchors[i + 1]["frame_index"]] if i + 1 < len(anchors) else len(indices)
            seq = list(range(positions[anchor["frame_index"]], stop))
            schedule.append(dict(
                holder_index=holder, point_indices=[holder * 2, holder * 2 + 1],
                anchor_frame_index=anchor["frame_index"], direction="forward",
                sequence_indices=seq, frame_indices=[int(indices[j]) for j in seq],
                endpoints_xy=anchor["endpoints_xy"], roi_anchor_points_xy=anchor["endpoints_xy"],
                next_reference_frame_index=anchors[i + 1]["frame_index"] if i + 1 < len(anchors) else None,
                correction_mode=FORWARD_MODE, state_reset_policy=RESET_POLICY,
            ))
    return schedule


def load_correction_passes(output: Path, metadata, payload):
    if metadata.get("tapnext_corrections", {}).get("version") != payload["version"]:
        raise RuntimeError(
            "worker did not acknowledge TAPNext reviewed corrections; refusing baseline-only output"
        )
    descriptors = metadata.get("tapnext_correction_passes", [])
    path = output / "tapnext_correction_passes.npz"
    if not path.is_file() or not descriptors:
        raise RuntimeError("worker omitted required raw TAPNext correction passes")
    passes = []
    with np.load(path, allow_pickle=False) as archive:
        for i, descriptor in enumerate(descriptors):
            item = dict(descriptor)
            for key in ("raw_model_tracks_xy", "model_point_visibility", "model_point_confidence"):
                item[key] = archive[f"pass_{i}_{key}"].copy()
            passes.append(item)
    return tuple(passes)


def apply_corrections(baseline, prediction, payload, shape, pose_function, *, request_id=""):
    mode = correction_mode(payload)
    if prediction.metadata.get("tapnext_corrections", {}).get("version") != payload["version"]:
        raise RuntimeError("prediction runner did not acknowledge TAPNext reviewed corrections")
    acknowledged = prediction.metadata["tapnext_corrections"]
    if correction_mode(acknowledged) != mode or (
            mode == FORWARD_MODE and acknowledged.get("state_reset_policy") != RESET_POLICY):
        raise RuntimeError("prediction runner acknowledged a different correction/reset mode")
    if any(acknowledged.get(key) != payload[key] for key in ("anchors", "agreement_threshold_px")):
        raise RuntimeError("prediction runner acknowledged different reviewed anchors or agreement policy")
    passes = prediction.metadata.get("tapnext_correction_passes", ())
    schedule = correction_schedule(payload, baseline.frame_indices)
    if len(passes) != len(schedule):
        raise RuntimeError("prediction runner omitted TAPNext correction passes")
    endpoints = baseline.endpoints_xy.copy()
    valid = baseline.valid.copy()
    confidence = baseline.confidence.copy()
    observed = baseline.endpoint_observed.copy()
    source = baseline.observation_source.copy()
    positions = {int(frame): i for i, frame in enumerate(baseline.frame_indices)}
    candidates: dict[tuple[int, int], list[tuple[np.ndarray, bool, float]]] = {}
    audit = []
    height, width = shape
    for actual, expected in zip(passes, schedule, strict=True):
        identity_fields = ("holder_index", "point_indices", "anchor_frame_index", "direction", "frame_indices")
        if mode == FORWARD_MODE:
            identity_fields += ("correction_mode", "state_reset_policy", "next_reference_frame_index")
        for key in identity_fields:
            if actual.get(key) != expected[key]:
                raise RuntimeError(f"correction pass lost frame/endpoint identity: {key}")
        from cervical_imu_lab.video.backends.neural_protocol import PointTrackingPrediction

        raw = PointTrackingPrediction(
            actual["raw_model_tracks_xy"], actual["model_point_visibility"], actual["model_point_confidence"]
        )
        if raw.tracks_xy.shape != (len(expected["frame_indices"]), 2, 2):
            raise RuntimeError("correction pass has incompatible endpoint shape")
        audit.append(
            dict(
                actual,
                raw_model_tracks_xy=raw.tracks_xy,
                model_point_visibility=raw.visible,
                model_point_confidence=raw.confidence,
            )
        )
        for j, frame in enumerate(expected["frame_indices"]):
            xy = raw.tracks_xy[j]
            okay = (
                raw.visible[j].all()
                and np.isfinite(xy).all()
                and np.all(xy >= 0)
                and np.all(xy[:, 0] <= width - 1)
                and np.all(xy[:, 1] <= height - 1)
                and np.linalg.norm(xy[1] - xy[0]) > 1e-9
            )
            candidates.setdefault((positions[frame], expected["holder_index"]), []).append(
                (xy, bool(okay), float(raw.confidence[j].min()))
            )
    threshold = payload["agreement_threshold_px"]
    for (row, holder), values in candidates.items():
        valid[row, holder] = False
        endpoints[row, holder] = np.nan
        confidence[row, holder] = 0
        observed[row, holder] = False
        source[row, holder] = "missing"
        agreement = (
            len(values) == 1
            or max(np.linalg.norm(a[0] - b[0], axis=1).max() for a in values for b in values) <= threshold
        )
        if all(value[1] for value in values) and agreement:
            xy = np.mean([value[0] for value in values], axis=0)
            if np.linalg.norm(xy[1] - xy[0]) > 1e-9:
                endpoints[row, holder] = xy
                valid[row, holder] = True
                confidence[row, holder] = min(value[2] for value in values)
                source[row, holder] = (
                    "tapnext_corrected_bidirectional_agreement"
                    if len(values) > 1
                    else "tapnext_corrected_forward_prediction"
                )
    for anchor in payload["anchors"]:
        row, holder = positions[anchor["frame_index"]], anchor["holder_index"]
        endpoints[row, holder] = anchor["endpoints_xy"]
        valid[row, holder] = True
        confidence[row, holder] = anchor["confidence"]
        observed[row, holder] = True
        source[row, holder] = (
            "investigator_reviewed_initial_keyframe"
            if row == 0
            else "investigator_reviewed_correction_keyframe"
        )
    centers, angles = pose_function(endpoints, valid, baseline.profile)
    initial_lengths = np.linalg.norm(baseline.endpoints_xy[0, :, 1] - baseline.endpoints_xy[0, :, 0], axis=-1)
    ratios = np.linalg.norm(endpoints[:, :, 1] - endpoints[:, :, 0], axis=-1) / initial_lengths
    metadata = dict(baseline.metadata)
    digest = sha256()
    for key in BASELINE_FIELDS:
        array = getattr(baseline, key)
        if array is not None:
            array = np.ascontiguousarray(array)
            digest.update(key.encode())
            digest.update(str(array.dtype).encode())
            digest.update(str(array.shape).encode())
            digest.update(array.tobytes())
    # Large arrays belong in audit metadata, not a duplicate JSON worker metadata tree.
    metadata["worker_metadata"] = {
        k: v for k, v in dict(prediction.metadata).items() if k != "tapnext_correction_passes"
    }
    metadata.update(
        tapnext_baseline_result={key: getattr(baseline, key) for key in BASELINE_FIELDS},
        tapnext_corrections=dict(
            payload,
            result_revision_id=request_id,
            baseline_sha256=digest.hexdigest(),
            anchors_sha256=sha256(
                json.dumps(payload["anchors"], sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            correction_mode=mode,
            state_reset_policy=RESET_POLICY,
            agreement_policy=(
                "forward-only visible finite endpoints; no reverse consistency check; otherwise missing"
                if mode == FORWARD_MODE else
                "both directions visible and each endpoint within threshold; otherwise missing; "
                "final tail forward only"
            ),
            threshold_validation=("not applied: forward-only has no reverse agreement threshold"
                                  if mode == FORWARD_MODE else
                                  "engineering threshold, not independently scientifically validated"),
        ),
        tapnext_correction_passes=tuple(audit),
        tapnext_representation="corrected",
        raw_model_coordinate_space="tracker input image pixels",
        endpoint_observation_policy=(
            "only explicitly investigator-reviewed initial/correction holders are "
            "direct observations; all propagated coordinates are predictions"
        ),
    )
    return replace(
        baseline,
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=angles,
        confidence=confidence,
        valid=valid,
        endpoint_observed=observed,
        observation_source=source,
        edge_length_ratio=ratios,
        metadata=metadata,
    )


def tapnext_baseline_view(result):
    """Recover exactly the baseline representation without correction markers."""
    baseline = result.metadata.get("tapnext_baseline_result")
    if baseline is None:
        return result
    check = result.metadata.get("plausibility_check")
    metadata = {
        k: v
        for k, v in result.metadata.items()
        if not k.startswith("tapnext_correction") and k not in {"tapnext_baseline_result", "plausibility_check"}
    }
    metadata["tapnext_representation"] = "baseline"
    metadata["endpoint_observation_policy"] = (
        "only the investigator-mapped first frame is a direct endpoint observation; "
        "later learned coordinates are model predictions"
    )
    metadata["worker_metadata"] = {
        k: v
        for k, v in dict(metadata.get("worker_metadata", {})).items()
        if not k.startswith("tapnext_correction")
    }
    restored = replace(result, **baseline, metadata=metadata)
    if check:
        from cervical_imu_lab.video.plausibility import apply_plausibility

        return apply_plausibility(restored, check["configuration"])
    return restored
