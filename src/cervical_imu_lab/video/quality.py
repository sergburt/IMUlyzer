"""Visibility, edge observability, and holder-pose uncertainty diagnostics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult


@dataclass(frozen=True, slots=True)
class TrackingQualityFlag:
    code: str
    severity: str
    message: str
    sensor_id: str
    frame_index: int
    value: float | None = None
    threshold: float | None = None


@dataclass(frozen=True, slots=True)
class HolderTrackingSummary:
    sensor_id: str
    observed_frames: int
    missing_frames: int
    visibility_fraction: float
    median_confidence: float
    median_forward_backward_error_px: float | None
    maximum_edge_length_change_fraction: float | None
    fully_observed_edge_frames: int | None = None
    partially_inferred_edge_frames: int | None = None
    support_only_edge_frames: int | None = None
    fully_observed_edge_fraction: float | None = None
    partially_inferred_edge_fraction: float | None = None
    support_only_edge_fraction: float | None = None
    endpoint_observability_available: bool = False


@dataclass(frozen=True, slots=True)
class TrackingQualityReport:
    backend_id: str
    frame_count: int
    flags: tuple[TrackingQualityFlag, ...]
    holders: tuple[HolderTrackingSummary, ...]
    independent_ground_truth: bool = False
    camera_calibrated: bool = False


@dataclass(frozen=True, slots=True)
class HolderPitchPair:
    """Observed adjacent-holder spacing without a rigid-chain assumption."""

    first_sensor_id: str
    second_sensor_id: str
    horizontal_delta_mm: float
    cranial_delta_mm: float
    absolute_vertical_spacing_mm: float
    euclidean_spacing_mm: float
    nominal_vertical_pitch_mm: float | None
    vertical_pitch_residual_mm: float | None


@dataclass(frozen=True, slots=True)
class HolderPitchConsistencyReport:
    """One-frame initial-placement diagnostic, never a reconstruction constraint."""

    available: bool
    nominal_vertical_pitch_mm: float | None
    sensor_order: tuple[str, ...]
    pairs: tuple[HolderPitchPair, ...]
    rms_vertical_pitch_residual_mm: float | None
    maximum_absolute_vertical_pitch_residual_mm: float | None
    coordinate_frame: str = "S8-anchored physiological sagittal; +X anterior, +Y cranial"
    spacing_enforced: bool = False
    mechanically_connected_chain_assumed: bool = False
    camera_calibrated: bool = False


def pitch_consistency_report(
    centers_by_sensor: Mapping[str, object],
    profile: HolderGeometryProfile,
    *,
    sensor_order: Sequence[str] | None = None,
) -> HolderPitchConsistencyReport:
    """Audit nominal vertical pitch separately from horizontal and total spacing.

    The known initial holder pitch is a *vertical* placement dimension.  If
    neighbors have an actual horizontal translation, their Euclidean spacing is
    ``hypot(delta_x, delta_y)``, not the nominal pitch.  Missing intermediate
    holders are never silently skipped and treated as adjacent.
    """

    order = tuple(profile.sensor_ids if sensor_order is None else sensor_order)
    if len(order) != len(set(order)) or not set(order).issubset(profile.sensor_ids):
        raise ValueError("pitch diagnostics require unique profile-declared holder identities")
    if len(order) < 2:
        raise ValueError("pitch diagnostics require at least two ordered holder identities")
    coordinates: dict[str, np.ndarray] = {}
    for sensor_id, point in centers_by_sensor.items():
        if sensor_id not in profile.sensor_ids:
            raise ValueError(f"holder {sensor_id!r} is absent from its geometry profile")
        value = np.asarray(point, dtype=np.float64)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError("pitch diagnostics need finite two-dimensional physical holder centres")
        coordinates[sensor_id] = value

    nominal = profile.holder_pitch_mm
    pairs: list[HolderPitchPair] = []
    for first, second in zip(order[:-1], order[1:], strict=True):
        if first not in coordinates or second not in coordinates:
            continue
        delta = coordinates[second] - coordinates[first]
        vertical = abs(float(delta[1]))
        pairs.append(
            HolderPitchPair(
                first_sensor_id=first,
                second_sensor_id=second,
                horizontal_delta_mm=float(delta[0]),
                cranial_delta_mm=float(delta[1]),
                absolute_vertical_spacing_mm=vertical,
                euclidean_spacing_mm=float(np.hypot(delta[0], delta[1])),
                nominal_vertical_pitch_mm=nominal,
                vertical_pitch_residual_mm=None if nominal is None else vertical - nominal,
            )
        )
    residuals = np.asarray(
        [pair.vertical_pitch_residual_mm for pair in pairs if pair.vertical_pitch_residual_mm is not None],
        dtype=np.float64,
    )
    return HolderPitchConsistencyReport(
        available=nominal is not None and bool(pairs),
        nominal_vertical_pitch_mm=nominal,
        sensor_order=order,
        pairs=tuple(pairs),
        rms_vertical_pitch_residual_mm=(
            float(np.sqrt(np.mean(np.square(residuals)))) if residuals.size else None
        ),
        maximum_absolute_vertical_pitch_residual_mm=(
            float(np.max(np.abs(residuals))) if residuals.size else None
        ),
    )


def holder_orientation_uncertainty_rad(
    edge_length_px: float,
    lower_endpoint_std_px: float,
    upper_endpoint_std_px: float | None = None,
) -> float:
    """Small-angle endpoint-localization uncertainty for a visible rear edge."""

    upper_std = lower_endpoint_std_px if upper_endpoint_std_px is None else upper_endpoint_std_px
    values = np.asarray((edge_length_px, lower_endpoint_std_px, upper_std), dtype=np.float64)
    if not np.isfinite(values).all() or edge_length_px <= 0 or min(lower_endpoint_std_px, upper_std) < 0:
        raise ValueError("edge height must be positive and endpoint uncertainties non-negative finite")
    return float(np.hypot(lower_endpoint_std_px, upper_std) / edge_length_px)


def sensing_center_rotation_uncertainty_mm(
    normal_offset_mm: float,
    orientation_uncertainty_rad: float,
) -> float:
    if not np.isfinite([normal_offset_mm, orientation_uncertainty_rad]).all():
        raise ValueError("sensing-centre uncertainty inputs must be finite")
    if orientation_uncertainty_rad < 0.0:
        raise ValueError("orientation uncertainty cannot be negative")
    return float(abs(normal_offset_mm) * orientation_uncertainty_rad)


def assess_tracking_quality(
    result: TrackingResult,
    *,
    minimum_confidence: float = 0.40,
    maximum_forward_backward_px: float = 2.0,
    maximum_edge_length_change_fraction: float = 0.25,
    minimum_visible_fraction: float = 0.80,
    minimum_center_separation_px: float = 4.0,
) -> TrackingQualityReport:
    """Expose uncertainty and potential identity ambiguity without filling gaps."""

    if not 0 <= minimum_confidence <= 1 or not 0 <= minimum_visible_fraction <= 1:
        raise ValueError("tracking confidence and visibility thresholds must lie between zero and one")
    flags: list[TrackingQualityFlag] = []
    summaries: list[HolderTrackingSummary] = []
    for holder_index, sensor_id in enumerate(result.sensor_ids):
        observed = result.valid[:, holder_index]
        observed_count = int(np.count_nonzero(observed))
        fraction = observed_count / result.frame_count
        if fraction < minimum_visible_fraction:
            flags.append(
                TrackingQualityFlag(
                    "insufficient_visibility",
                    "warning",
                    "holder is not continuously observed; missing positions were not imputed",
                    sensor_id,
                    int(result.frame_indices[0]),
                    fraction,
                    minimum_visible_fraction,
                )
            )
        for sample_index in np.flatnonzero(~observed):
            flags.append(
                TrackingQualityFlag(
                    "holder_not_observed",
                    "warning",
                    "holder edge is hidden, lost, or failed bidirectional tracking",
                    sensor_id,
                    int(result.frame_indices[sample_index]),
                )
            )

        fully_observed_edges: np.ndarray | None = None
        partially_inferred_edges: np.ndarray | None = None
        support_only_edges: np.ndarray | None = None
        if result.endpoint_observed is not None:
            endpoints = result.endpoint_observed[:, holder_index]
            endpoint_counts = np.sum(endpoints, axis=1)
            fully_observed_edges = observed & (endpoint_counts == 2)
            partially_inferred_edges = observed & (endpoint_counts == 1)
            support_only_edges = observed & (endpoint_counts == 0)
            for sample_index in np.flatnonzero(partially_inferred_edges):
                inferred = [
                    name
                    for endpoint_index, name in enumerate(("lower", "upper"))
                    if not bool(endpoints[sample_index, endpoint_index])
                ]
                flags.append(
                    TrackingQualityFlag(
                        "holder_endpoint_inferred",
                        "warning",
                        f"{', '.join(inferred)} rear-edge endpoint is rigid-model inferred, "
                        "not directly observed",
                        sensor_id,
                        int(result.frame_indices[sample_index]),
                        float(np.count_nonzero(endpoints[sample_index])),
                        2.0,
                    )
                )
            for sample_index in np.flatnonzero(support_only_edges):
                source = (
                    str(result.observation_source[sample_index, holder_index])
                    if result.observation_source is not None
                    else ""
                )
                learned_prediction = "model" in source and "prediction" in source
                flags.append(
                    TrackingQualityFlag(
                        (
                            "holder_edge_model_prediction"
                            if learned_prediction
                            else "holder_edge_support_only"
                        ),
                        "warning",
                        (
                            "both rear-edge coordinates are visible learned-model predictions, "
                            "not directly observed endpoints"
                            if learned_prediction
                            else "both rear-edge endpoints are rigid-model inferred from robust "
                            "patch features, not directly observed"
                        ),
                        sensor_id,
                        int(result.frame_indices[sample_index]),
                        0.0,
                        2.0,
                    )
                )
        low_confidence = observed & (result.confidence[:, holder_index] < minimum_confidence)
        for sample_index in np.flatnonzero(low_confidence):
            flags.append(
                TrackingQualityFlag(
                    "low_tracking_confidence",
                    "warning",
                    "holder tracking confidence is below the declared review threshold",
                    sensor_id,
                    int(result.frame_indices[sample_index]),
                    float(result.confidence[sample_index, holder_index]),
                    minimum_confidence,
                )
            )

        errors = None
        if result.forward_backward_error_px is not None:
            errors = result.forward_backward_error_px[:, holder_index]
            excessive = observed & np.isfinite(errors) & (errors > maximum_forward_backward_px)
            for sample_index in np.flatnonzero(excessive):
                flags.append(
                    TrackingQualityFlag(
                        "forward_backward_inconsistency",
                        "warning",
                        "bidirectional feature positions disagree",
                        sensor_id,
                        int(result.frame_indices[sample_index]),
                        float(errors[sample_index]),
                        maximum_forward_backward_px,
                    )
                )

        changes = None
        if result.edge_length_ratio is not None:
            changes = np.abs(result.edge_length_ratio[:, holder_index] - 1.0)
            excessive = observed & np.isfinite(changes) & (changes > maximum_edge_length_change_fraction)
            for sample_index in np.flatnonzero(excessive):
                flags.append(
                    TrackingQualityFlag(
                        "apparent_holder_length_change",
                        "warning",
                        "projected edge length changed; inspect tilt, perspective, or endpoint identity",
                        sensor_id,
                        int(result.frame_indices[sample_index]),
                        float(changes[sample_index]),
                        maximum_edge_length_change_fraction,
                    )
                )

        summaries.append(
            HolderTrackingSummary(
                sensor_id=sensor_id,
                observed_frames=observed_count,
                missing_frames=result.frame_count - observed_count,
                visibility_fraction=fraction,
                median_confidence=(
                    float(np.median(result.confidence[observed, holder_index])) if observed_count else 0.0
                ),
                median_forward_backward_error_px=(
                    float(np.median(errors[observed & np.isfinite(errors)]))
                    if errors is not None and np.any(observed & np.isfinite(errors))
                    else None
                ),
                maximum_edge_length_change_fraction=(
                    float(np.max(changes[observed & np.isfinite(changes)]))
                    if changes is not None and np.any(observed & np.isfinite(changes))
                    else None
                ),
                fully_observed_edge_frames=(
                    int(np.count_nonzero(fully_observed_edges))
                    if fully_observed_edges is not None
                    else None
                ),
                partially_inferred_edge_frames=(
                    int(np.count_nonzero(partially_inferred_edges))
                    if partially_inferred_edges is not None
                    else None
                ),
                support_only_edge_frames=(
                    int(np.count_nonzero(support_only_edges))
                    if support_only_edges is not None
                    else None
                ),
                fully_observed_edge_fraction=(
                    float(np.count_nonzero(fully_observed_edges) / result.frame_count)
                    if fully_observed_edges is not None
                    else None
                ),
                partially_inferred_edge_fraction=(
                    float(np.count_nonzero(partially_inferred_edges) / result.frame_count)
                    if partially_inferred_edges is not None
                    else None
                ),
                support_only_edge_fraction=(
                    float(np.count_nonzero(support_only_edges) / result.frame_count)
                    if support_only_edges is not None
                    else None
                ),
                endpoint_observability_available=result.endpoint_observed is not None,
            )
        )

    # Overlapping centres indicate possible holder-identity ambiguity; no
    # anatomical ordering, fixed spacing, or automatic swap correction is forced.
    for sample_index in range(result.frame_count):
        holder_indices = np.flatnonzero(result.valid[sample_index])
        for offset, first in enumerate(holder_indices):
            for second in holder_indices[offset + 1 :]:
                separation = float(
                    np.linalg.norm(
                        result.centers_xy[sample_index, first] - result.centers_xy[sample_index, second]
                    )
                )
                if separation < minimum_center_separation_px:
                    flags.append(
                        TrackingQualityFlag(
                            "holder_identity_ambiguous",
                            "warning",
                            f"holder overlaps the independently labelled holder {result.sensor_ids[second]}",
                            result.sensor_ids[first],
                            int(result.frame_indices[sample_index]),
                            separation,
                            minimum_center_separation_px,
                        )
                    )
    return TrackingQualityReport(
        backend_id=result.backend_id,
        frame_count=result.frame_count,
        flags=tuple(flags),
        holders=tuple(summaries),
    )


__all__ = [
    "HolderPitchConsistencyReport",
    "HolderPitchPair",
    "HolderTrackingSummary",
    "TrackingQualityFlag",
    "TrackingQualityReport",
    "assess_tracking_quality",
    "holder_orientation_uncertainty_rad",
    "pitch_consistency_report",
    "sensing_center_rotation_uncertainty_mm",
]
