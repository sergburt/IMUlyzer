"""Review evidence and opt-in calculation views, never edits to strict tracking.

All coordinates here are upright source-video pixels. Unknown rejection causes
are reviewable but cannot be admitted by the narrow draft policy.
"""

from dataclasses import replace

import numpy as np

POLICY = "yellow_geometry_forward_or_endpoint_mean_v1"
LABEL = "Draft — includes unreviewed predictions."
WARNING = "Draft calculations include unreviewed predictions."


def _usable(xy, size):
    width, height = size
    return (
        np.isfinite(xy).all(axis=-1)
        & (xy[..., 0] >= 0)
        & (xy[..., 0] <= width - 1)
        & (xy[..., 1] >= 0)
        & (xy[..., 1] <= height - 1)
    )


def _raw(item, metadata, size):
    """Recover old prepared-space records only with an explicit frozen transform."""
    if "raw_model_tracks_upright_xy" in item:
        return np.asarray(item["raw_model_tracks_upright_xy"], float)
    raw = np.asarray(item.get("raw_model_tracks_xy", []), float)
    preprocessing = metadata.get("tracker_input_preprocessing")
    if preprocessing and raw.size:
        config = preprocessing.get("configuration", {})
        roi = config.get("roi_upright_xywh") or (0, 0, *size)
        output = config.get("output_size_wh") or roi[2:]
        from .transforms import ImageTransform

        # Use the same pixel-coordinate transform as tracking preparation.
        transform = ImageTransform(*size, crop_xywh=tuple(roi), resize_wh=tuple(output))
        return transform.prepared_to_upright(raw.reshape(-1, 2)).reshape(raw.shape)
    return raw


def review_evidence(tracking, image_size_wh):
    size = tuple(int(v) for v in image_size_wh)
    if len(size) != 2 or min(size) <= 0:
        raise ValueError("Review requires exact upright source-frame dimensions")
    shape = tracking.endpoints_xy.shape
    directions = np.full((2, *shape), np.nan)
    visible = np.zeros((2, *shape[:-1]), bool)
    confidence = np.full((2, *shape[:-1]), np.nan)
    metadata = tracking.metadata
    baseline = _raw(metadata, metadata, size)
    if baseline.size and baseline.shape == (shape[0], shape[1] * 2, 2):
        directions[0] = baseline.reshape(shape)
        visible[0] = np.asarray(metadata["model_point_visibility"], bool).reshape(shape[:-1])
        confidence[0] = np.asarray(metadata["model_point_confidence"], float).reshape(shape[:-1])
    rows = {int(frame): row for row, frame in enumerate(tracking.frame_indices)}
    covered = np.zeros(shape[:2], bool)
    for item in metadata.get("tapnext_correction_passes", ()):
        holder = int(item["holder_index"])
        indexes = [rows[int(frame)] for frame in item["frame_indices"]]
        for row in indexes:
            if not covered[row, holder]:
                directions[:, row, holder] = np.nan  # Never fall back to the uncorrected baseline.
                visible[:, row, holder] = False
                confidence[:, row, holder] = np.nan
                covered[row, holder] = True
        direction = 0 if item["direction"] == "forward" else 1
        raw = _raw(item, metadata, size)
        if raw.shape != (len(indexes), 2, 2):
            raise ValueError("Correction evidence has incompatible holder/frame dimensions")
        directions[direction, indexes, holder] = raw
        visible[direction, indexes, holder] = item["model_point_visibility"]
        confidence[direction, indexes, holder] = item["model_point_confidence"]
    usable = _usable(directions, size)
    config = metadata.get("tracker_input_preprocessing", {}).get("configuration", {})
    if config:
        from .transforms import ImageTransform

        crop = config.get("roi_upright_xywh") or (0, 0, *size)
        output = config.get("output_size_wh") or crop[2:]
        transform = ImageTransform(*size, crop_xywh=tuple(crop), resize_wh=tuple(output))
        prepared = transform.upright_to_prepared(directions.reshape(-1, 2)).reshape(directions.shape)
        usable &= _usable(prepared, output)
    # A degenerate directional edge cannot donate either endpoint.
    degenerate = np.linalg.norm(directions[..., 1, :] - directions[..., 0, :], axis=-1) <= 1e-9
    usable &= ~degenerate[..., None]
    mode = metadata.get("tapnext_corrections", {}).get("correction_mode", "forward_backward")
    if mode == "forward_only":
        usable[1] = False
    count = usable.sum(axis=0)
    chosen = np.divide(
        np.where(usable[..., None], directions, 0).sum(axis=0),
        count[..., None],
        out=np.full(shape, np.nan),
        where=count[..., None] > 0,
    )
    choice = np.where(
        count == 2,
        "endpoint-wise forward/backward mean",
        np.where(
            usable[0],
            "forward prediction",
            np.where(usable[1], "backward prediction", "no usable prediction"),
        ),
    )
    invisible = (count > 0) & ~np.any(usable & visible, axis=0)
    distance = np.linalg.norm(directions[0] - directions[1], axis=-1)
    threshold = metadata.get("tapnext_corrections", {}).get("agreement_threshold_px")
    # The gate's threshold uses prepared pixels, which may differ from displayed pixels.
    prepared_distance = distance.copy()
    config = metadata.get("tracker_input_preprocessing", {}).get("configuration", {})
    crop = config.get("roi_upright_xywh") or (0, 0, *size)
    output = config.get("output_size_wh") or crop[2:]
    if threshold is not None:
        delta = (directions[0] - directions[1]) * np.asarray(output) / np.asarray(crop[2:])
        prepared_distance = np.linalg.norm(delta, axis=-1)
    disagreement = (
        (prepared_distance > float(threshold)).any(axis=-1)
        if threshold is not None and mode != "forward_only"
        else np.zeros(shape[:2], bool)
    )
    visibility_rejected = np.any(usable & ~visible, axis=(0, 3))
    strict = np.asarray(tracking.valid, bool)
    geometry = (count > 0).all(axis=-1) & (
        np.linalg.norm(chosen[..., 1, :] - chosen[..., 0, :], axis=-1) > 1e-9
    )
    admitted = ~strict & geometry & (visibility_rejected | disagreement)
    sources = np.asarray(
        tracking.observation_source
        if tracking.observation_source is not None
        else np.full(strict.shape, "unreported"),
        str,
    )
    reviewed = np.isin(
        sources,
        (
            "reviewed_keyframe",
            "investigator_reviewed_initial_keyframe",
            "investigator_reviewed_correction_keyframe",
            "investigator_reviewed_keyframe",
            "investigator_reviewed_initial_mapping",
            "investigator_manual_initial_mapping",
        ),
    )
    status = np.full(shape[:-1], "missing", dtype="U20")
    status[count > 0] = "yellow"
    status[invisible] = "invisible"
    status[strict] = "green"
    status[strict & reviewed] = "blue"
    chosen[strict] = tracking.endpoints_xy[strict]
    choice[strict] = "unchanged strict position"
    choice[strict & reviewed] = "manual reference"
    reason = np.full(strict.shape, "No usable position / unreported rejection", dtype="U160")
    reason[geometry & ~strict] = "Prediction needs review; rejection not eligible for draft inclusion"
    reason[visibility_rejected & ~strict] = "Model visibility rejection"
    reason[disagreement & ~strict] = "Forward/backward disagreement"
    reason[~geometry & ~strict] = "Nonfinite, out-of-frame, missing or degenerate endpoint/edge"
    reason[strict] = "Passes automatic checks; not a guarantee of accuracy"
    reason[strict & reviewed] = "Manually reviewed reference"
    plausibility = metadata.get("plausibility_check")
    if plausibility:
        from .plausibility import POLICY as CHECK_POLICY, reasons

        if plausibility.get("policy") != CHECK_POLICY:
            raise ValueError("Unsupported saved plausibility policy")
        rejected = np.asarray(plausibility["rejected"], bool)
        if rejected.shape != strict.shape or np.any(rejected & strict):
            raise ValueError("Plausibility rejection mask conflicts with strict tracking")
        # These are inspectable raw positions, never eligible for the permissive
        # visibility/disagreement draft option. Explicit manual review is needed.
        chosen[rejected] = np.asarray(plausibility["original"]["endpoints_xy"], float)[rejected]
        status[rejected] = "yellow"
        reason[rejected] = reasons(plausibility["reason_codes"])[rejected]
        choice[rejected] = "raw prediction; plausibility rejected"
        admitted[rejected] = False
    return dict(
        selected_endpoints_xy=chosen,
        status=status,
        reason=reason,
        direction_predictions_xy=directions,
        direction_usable=usable,
        model_visibility=visible,
        model_confidence=confidence,
        disagreement_px=distance,
        gate_disagreement_px=prepared_distance,
        disagreement_threshold_px=threshold,
        disagreement=disagreement & ~strict,
        draft_inclusion_mask=admitted,
        selection=choice,
        strict_valid=strict,
        needs_review=np.any((status != "green") & (status != "blue"), axis=(1, 2)),
        policy=POLICY,
        image_size_wh=size,
    )


def draft_payload(tracking, size):
    from .measurement_dataset import json_safe

    review = review_evidence(tracking, size)
    mask = review["draft_inclusion_mask"]
    return json_safe(
        {
            "enabled": True,
            "policy": POLICY,
            "label": LABEL,
            "tracking_revision_id": tracking.metadata.get("tracking_revision", {}).get("id"),
            "image_size_wh": size,
            "inclusion_mask": mask,
            "selected_endpoints_xy": np.where(mask[..., None, None], review["selected_endpoints_xy"], np.nan),
            "selection": review["selection"],
            "rejection_reasons": review["reason"],
            "included_count": int(mask.sum()),
            "total_count": int(mask.size),
            "included_fraction": float(mask.mean()) if mask.size else 0.0,
            "clean_publication_allowed": False,
        }
    )


def calculation_view(strict, payload):
    """A separate derived view; strict arrays/provenance remain in the dataset."""
    if not payload or not payload.get("enabled"):
        return strict
    if payload.get("policy") != POLICY:
        raise ValueError("Unsupported draft calculation policy")
    mask = np.asarray(payload["inclusion_mask"], bool)
    chosen = np.asarray(payload["selected_endpoints_xy"], float)
    if mask.shape != strict.valid.shape or chosen.shape != strict.endpoints_xy.shape:
        raise ValueError("Draft inclusion identity/shape mismatch")
    if np.any(mask & strict.valid) or np.any(mask & ~_usable(chosen, payload["image_size_wh"]).all(-1)):
        raise ValueError("Draft mask overlaps strict validity or includes unusable coordinates")
    if np.any(mask & (np.linalg.norm(chosen[..., 1, :] - chosen[..., 0, :], axis=-1) <= 1e-9)):
        raise ValueError("Draft inclusion contains a degenerate edge")
    expected = review_evidence(strict, payload["image_size_wh"])
    if (
        not np.array_equal(mask, expected["draft_inclusion_mask"])
        or not np.array_equal(chosen[mask], expected["selected_endpoints_xy"][mask])
        or payload.get("tracking_revision_id") != strict.metadata.get("tracking_revision", {}).get("id")
    ):
        raise ValueError("Draft inclusion differs from the frozen predictions/revision policy")
    from .prepared_tracking import _derived_centres_and_angles

    endpoints = np.array(strict.endpoints_xy, copy=True)
    endpoints[mask] = chosen[mask]
    valid = np.asarray(strict.valid) | mask
    centers, angles = _derived_centres_and_angles(endpoints, valid, strict)
    # Preserve every strict numerical value bit-for-bit, including producer-specific centers.
    centers[strict.valid] = strict.centers_xy[strict.valid]
    angles[strict.valid] = strict.orientation_rad[strict.valid]
    sources = np.array(
        strict.observation_source
        if strict.observation_source is not None
        else np.full(valid.shape, "unreported"),
        dtype="U64",
    )
    sources[mask] = "draft_unreviewed_prediction"
    return replace(
        strict,
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=angles,
        valid=valid,
        observation_source=sources,
        metadata={**strict.metadata, "draft_calculations": payload},
    )


def support_summary(dataset, times=None, *, calculation_times=None, _views=None):
    """Report yellow use at exact endpoint times, including both interpolation supports."""
    policy = dataset.get("draft_calculations")
    if not policy:
        return {}
    result = {
        key: policy[key]
        for key in (
            "enabled",
            "policy",
            "label",
            "tracking_revision_id",
            "included_count",
            "total_count",
            "included_fraction",
            "clean_publication_allowed",
        )
    }
    if times is not None:
        source = (
            _views[0].timestamps_s if _views is not None
            else np.asarray(dataset["tracking"]["timestamps_s"], float)
        )
        mask = _views[2] if _views is not None else np.asarray(policy["inclusion_mask"], bool)
        result["yellow_at_requested_times"] = []
        selected_support = set()
        for time in times:
            right = int(np.searchsorted(source, time))
            support = (
                [right]
                if right < len(source) and np.isclose(source[right], time, rtol=0, atol=1e-10)
                else [right - 1, right]
            )
            if time < source[0] - 1e-10 or time > source[-1] + 1e-10:
                support = []  # Unavailable times never borrow a neighbouring yellow observation.
            result["yellow_at_requested_times"].append(
                bool(any(mask[i].any() for i in support if 0 <= i < len(source)))
            )
            selected_support.update(i for i in support if 0 <= i < len(source))
        if len(times) > 1:
            selected_support.update(np.flatnonzero((source >= min(times)) & (source <= max(times))))
        selected = mask[sorted(selected_support)]
        result["trial_source_yellow_count"] = int(selected.sum())
        result["trial_source_observation_count"] = int(selected.size)
        result["trial_source_yellow_fraction"] = float(selected.mean()) if selected.size else 0.0
    if calculation_times is not None:
        from .measurement_dataset import tracking_from_dataset
        from .trial_alignment import tracked_pose_at_times

        if _views is None:
            strict = tracking_from_dataset(dataset, strict=True)
            draft = calculation_view(strict, policy)
        else:
            strict, draft = _views[:2]
        original_valid = tracked_pose_at_times(strict, calculation_times).valid
        draft_valid = tracked_pose_at_times(draft, calculation_times).valid
        used = draft_valid & ~original_valid
        result["calculation_yellow_mask"] = used.tolist()
        result["calculation_yellow_count"] = int(used.sum())
        result["calculation_usable_count"] = int(draft_valid.sum())
        result["calculation_yellow_fraction"] = (
            float(used.sum() / draft_valid.sum()) if draft_valid.any() else 0.0
        )
    return result


def is_draft_run(result):
    return bool(
        result is not None
        and (
            result.context.get("video_draft_predictions", False)
            or any(
                item.get("draft_calculations", {}).get("enabled")
                for item in result.context.get("processing_video_datasets", {}).values()
            )
        )
    )
