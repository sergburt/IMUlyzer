"""Versioned application-side rejection, never correction of neural predictions.

The raw result is retained verbatim. Thresholds are engineering review triggers,
not calibrated accuracy or anatomical limits. All coordinates are source pixels.
"""
from dataclasses import asdict, dataclass, replace

import numpy as np

POLICY = "holder_prediction_plausibility_v1"
FIELD = "plausibility_check"
REVIEWED = (
    "reviewed_keyframe", "investigator_reviewed_initial_keyframe",
    "investigator_reviewed_correction_keyframe", "investigator_reviewed_keyframe",
    "investigator_reviewed_initial_mapping", "investigator_manual_initial_mapping",
)
REASONS = {
    1: "Edge collapsed", 2: "Edge stretched", 4: "Endpoint jump / displacement",
    8: "Abrupt rotation / endpoint reversal",
}
PRESERVED = (
    "valid", "endpoints_xy", "centers_xy", "orientation_rad", "endpoint_observed",
    "observation_source", "smoothed_endpoints_xy", "smoothed_centers_xy",
    "smoothed_orientation_rad",
)


@dataclass(frozen=True)
class PlausibilityConfig:
    minimum_length_ratio: float = 0.5
    maximum_length_ratio: float = 2.0
    maximum_endpoint_step_px: float = 12.0
    maximum_relative_step_px: float = 8.0
    maximum_rotation_deg: float = 45.0

    def __post_init__(self):
        values = np.asarray(list(asdict(self).values()), float)
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Plausibility thresholds must be finite and positive")
        if not (self.minimum_length_ratio < 1 < self.maximum_length_ratio):
            raise ValueError("Edge-length ratios must bracket 1")
        if self.maximum_rotation_deg >= 180:
            raise ValueError("Rotation threshold must be below 180 degrees")

    def payload(self):
        return asdict(self)


def config_from_payload(payload=None):
    return PlausibilityConfig(**dict(payload or {}))


def original_view(result):
    """Recover the exact pre-check arrays; only the derived mask is removed."""
    record = result.metadata.get(FIELD)
    if record is None:
        return result
    if record.get("policy") != POLICY:
        raise ValueError("Unsupported saved plausibility policy")
    raw = dict(record["original"])
    if set(raw) != set(PRESERVED):
        raise ValueError("Incomplete original plausibility evidence")
    return replace(result, **raw, metadata={k: v for k, v in result.metadata.items() if k != FIELD})


def reasons(codes):
    codes = np.asarray(codes, np.uint8)
    text = np.full(codes.shape, "", dtype="U180")
    for code in np.unique(codes):
        if code:
            text[codes == code] = "Needs review: " + "; ".join(v for bit, v in REASONS.items() if code & bit)
    return text


def apply_plausibility(result, config=None):
    """Create a strict checked view, preserving missingness and reviewed anchors.

    Last accepted pose is held as a reference through flagged predictions, so a
    persistent reversed/displaced plateau cannot silently become green again.
    Actual missing observations/frame gaps break temporal comparisons. Coherent
    chain translation/rotation (at least three peers) is subtracted. Reviewed
    anchors explicitly reset the reference. No positions are filled or moved.
    """
    config = config if isinstance(config, PlausibilityConfig) else config_from_payload(config)
    previous = result.metadata.get(FIELD)
    if previous and previous.get("policy") == POLICY and dict(previous["configuration"]) == config.payload():
        return result
    original = original_view(result)
    ep = np.asarray(original.endpoints_xy)
    valid = np.asarray(original.valid)
    source = (np.asarray(original.observation_source) if original.observation_source is not None
              else np.full(valid.shape, "unreported"))
    reviewed = valid & np.isin(source, REVIEWED)
    vec = ep[:, :, 1] - ep[:, :, 0]
    length = np.linalg.norm(vec, axis=-1)
    angles = np.arctan2(vec[..., 1], vec[..., 0])
    mid = ep.mean(axis=2)
    codes = np.zeros(valid.shape, np.uint8)
    ratios = np.full(valid.shape, np.nan)
    residuals = np.full(valid.shape, np.nan)
    rotations = np.full(valid.shape, np.nan)
    # Length reference is the most recent explicit manual anchor, falling back
    # to the first valid sample only when an old result lacks provenance labels.
    for h in range(valid.shape[1]):
        reference = None
        for i in range(valid.shape[0]):
            if not valid[i, h]:
                continue
            if reference is None or reviewed[i, h]:
                reference = length[i, h]
            ratios[i, h] = length[i, h] / reference
            if not reviewed[i, h]:
                if ratios[i, h] < config.minimum_length_ratio:
                    codes[i, h] |= 1
                if ratios[i, h] > config.maximum_length_ratio:
                    codes[i, h] |= 2
    geometry_ok = valid & (codes == 0)
    frames, times = original.frame_indices, original.timestamps_s
    for h in range(valid.shape[1]):
        last = None
        for i in range(valid.shape[0]):
            if not valid[i, h]:
                last = None
                continue
            if i and frames[i] != frames[i - 1] + 1:
                last = None
            if reviewed[i, h]:
                last = i
                continue
            if last is not None:
                peers = geometry_ok[i] & geometry_ok[last]
                peers[h] = False
                common = np.zeros(2)
                common_angle = 0.0
                if peers.sum() >= 3:
                    common = np.median(mid[i, peers] - mid[last, peers], axis=0)
                    turns = angles[i, peers] - angles[last, peers]
                    common_angle = float(np.median(np.arctan2(np.sin(turns), np.cos(turns))))
                delta = ep[i, h] - ep[last, h]
                raw_step = float(np.linalg.norm(delta, axis=-1).max())
                residual = float(np.linalg.norm(delta - common, axis=-1).max())
                turn = angles[i, h] - angles[last, h] - common_angle
                rotation = float(abs(np.arctan2(np.sin(turn), np.cos(turn))) * 180 / np.pi)
                residuals[i, h], rotations[i, h] = residual, rotation
                # 30 fps equivalent per-native-step limits, not elapsed time
                # since rejection (which would gradually forgive a bad plateau).
                factor = max(float(times[i] - times[i - 1]) * 30, 1e-6)
                if (raw_step > config.maximum_endpoint_step_px * factor
                        and residual > config.maximum_relative_step_px * factor):
                    codes[i, h] |= 4
                if rotation > min(config.maximum_rotation_deg * factor, 179.0):
                    codes[i, h] |= 8
            if codes[i, h] == 0:
                last = i
    rejected = valid & (codes != 0)
    checked = valid & ~rejected
    changes = {"valid": checked}
    for name in ("endpoints_xy", "centers_xy", "orientation_rad",
                 "smoothed_endpoints_xy", "smoothed_centers_xy", "smoothed_orientation_rad"):
        value = getattr(original, name)
        if value is not None:
            value = np.array(value, copy=True)
            value[rejected] = np.nan
        changes[name] = value
    if original.endpoint_observed is not None:
        observed = np.array(original.endpoint_observed, copy=True)
        observed[rejected] = False
        changes["endpoint_observed"] = observed
    if original.observation_source is not None:
        sources = np.array(original.observation_source, copy=True)
        sources[rejected] = "missing"
        changes["observation_source"] = sources
    record = {
        "policy": POLICY, "configuration": config.payload(),
        "coordinate_space": "upright_source_video_pixels",
        "temporal_units": "source pixels / directed degrees per 1/30 second; native PTS scaled",
        "reference_policy": "latest manual length; last accepted pose with common chain motion removed",
        "threshold_status": "engineering review triggers; not validated accuracy limits",
        "rejected": rejected, "reason_codes": codes,
        "length_ratio": ratios, "relative_endpoint_step_px": residuals,
        "relative_rotation_deg": rotations,
        "rejected_count": int(rejected.sum()), "manual_anchors_preserved": int(reviewed.sum()),
        "parent_revision_id": original.metadata.get("tracking_revision", {}).get("id"),
        "original": {name: getattr(original, name) for name in PRESERVED},
    }
    return replace(original, **changes, metadata={**original.metadata, FIELD: record})
