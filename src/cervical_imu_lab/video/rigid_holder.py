"""Rigid rear-edge pose and physically documented sensing-centre calculations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from cervical_imu_lab.video.models import (
    HolderAnnotation,
    HolderEdge,
    HolderGeometryProfile,
    HolderPose,
    TrackingResult,
)
from cervical_imu_lab.video.scale_estimation import estimate_holder_scale
from cervical_imu_lab.video.transforms import body_relative_positions, physiological_image_positions


def edge_to_pose(edge: HolderEdge, profile: HolderGeometryProfile) -> HolderPose:
    """Recover holder pose and sensing centre from its two annotated endpoints.

    With lower endpoint ``a``, upper endpoint ``b``, tangent ``t``, normal
    ``n=(-t_y,t_x)``, physical edge height ``H``, and documented offsets ``d``:

        c = (a+b)/2 + Lref / H * (d_parallel*t + sign*d_normal*n).

    Lref is the separately mapped common reference length when supplied.
    Legacy profiles retain Lref = ||b-a||. Current endpoints always determine
    midpoint and direction; they do not resize a commonly calibrated holder.
    With image +X right and +Y down, n is clockwise 90 degrees from t.

    This is an image-plane rigid-holder inference.  Its metric interpretation is
    holder-referenced and does not correct an uncalibrated camera's perspective.
    """

    if edge.sensor_id not in profile.sensor_ids:
        raise ValueError(f"holder {edge.sensor_id!r} is absent from its geometry profile")
    lower = np.asarray(edge.lower_xy, dtype=np.float64)
    upper = np.asarray(edge.upper_xy, dtype=np.float64)
    edge_vector = upper - lower
    edge_length = float(np.linalg.norm(edge_vector))
    tangent = edge_vector / edge_length
    left_normal = np.asarray((-tangent[1], tangent[0]), dtype=np.float64)
    midpoint = (lower + upper) * 0.5
    scale_length = float(profile.centre_scale_length(edge_length))
    centre = midpoint + scale_length / profile.edge_height_mm * (
        profile.center_offset_parallel_mm * tangent
        + profile.facing_sign * profile.center_offset_normal_mm * left_normal
    )
    return HolderPose(
        sensor_id=edge.sensor_id,
        frame_index=edge.frame_index,
        lower_xy=edge.lower_xy,
        upper_xy=edge.upper_xy,
        center_xy=(float(centre[0]), float(centre[1])),
        orientation_rad=float(np.arctan2(edge_vector[1], edge_vector[0])),
        edge_length_px=edge_length,
        scale_mm_per_px=float(profile.edge_height_mm / scale_length),
        confidence=edge.confidence,
        visible=edge.visible,
    )


def edges_to_poses(
    annotation_or_edges: HolderAnnotation | Sequence[HolderEdge],
    profile: HolderGeometryProfile,
) -> tuple[HolderPose, ...]:
    edges = (
        annotation_or_edges.edges
        if isinstance(annotation_or_edges, HolderAnnotation)
        else annotation_or_edges
    )
    return tuple(edge_to_pose(edge, profile) for edge in edges)


def sensor_centers_px(
    annotation_or_edges: HolderAnnotation | Sequence[HolderEdge],
    profile: HolderGeometryProfile,
) -> dict[str, np.ndarray]:
    poses = edges_to_poses(annotation_or_edges, profile)
    return {pose.sensor_id: np.asarray(pose.center_xy, dtype=np.float64) for pose in poses if pose.visible}


def sensor_centers_mm(
    annotation_or_edges: HolderAnnotation | Sequence[HolderEdge],
    profile: HolderGeometryProfile,
    *,
    pooled_scale: bool = True,
    base_sensor_id: str = "S8",
    y_up: bool = True,
    x_sign: int = 1,
) -> dict[str, np.ndarray]:
    """Return S8-relative physical centres without inventing holder spacing.

    A common robust scale is required for a coherent Euclidean scene.  Local
    per-holder scales remain available as pose diagnostics; applying different
    scales to each absolute centre would create an inconsistent coordinate map.
    """

    edges = tuple(
        annotation_or_edges.edges
        if isinstance(annotation_or_edges, HolderAnnotation)
        else annotation_or_edges
    )
    poses = tuple(pose for pose in edges_to_poses(edges, profile) if pose.visible)
    if not poses:
        raise ValueError("metric sensing-centre reconstruction needs visible holder edges")
    sensor_ids = tuple(pose.sensor_id for pose in poses)
    if base_sensor_id not in sensor_ids:
        raise ValueError(f"metric reconstruction requires the visible base holder {base_sensor_id!r}")
    base_index = sensor_ids.index(base_sensor_id)
    if pooled_scale:
        scale = estimate_holder_scale(edges, profile).mm_per_px
    else:
        # Still a single coherent scale: using the base edge makes the choice
        # explicit without incorrectly mixing per-holder physical coordinate maps.
        scale = poses[base_index].scale_mm_per_px
    points = np.asarray([pose.center_xy for pose in poses], dtype=np.float64)
    if y_up:
        metric = physiological_image_positions(points, base_index, mm_per_px=scale, x_sign=x_sign)
    else:
        if x_sign not in {-1, 1}:
            raise ValueError("declared anterior image direction must be -1 or +1")
        metric = (points - points[base_index]) * scale
        metric[:, 0] *= x_sign
        metric[base_index] = 0.0
    return {sensor_id: metric[index].copy() for index, sensor_id in enumerate(sensor_ids)}


def adjacent_spacing_mm(centres_by_sensor: dict[str, object], sensor_ids: Sequence[str]) -> np.ndarray:
    """Report observed Euclidean spacing; never substitute nominal vertical pitch."""

    points = np.asarray([centres_by_sensor[sensor_id] for sensor_id in sensor_ids], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("sensing centres must each contain two physical coordinates")
    return np.linalg.norm(np.diff(points, axis=0), axis=1)


def tracking_holder_orientations_rad(
    result: TrackingResult,
    *,
    base_sensor_id: str = "S8",
    x_sign: int = 1,
    body_relative: bool = True,
) -> np.ndarray:
    """Map image holder angles into the declared physiological handedness.

    Baseline holder orientations are preserved.  Only the *change* of the
    measured base angle is subtracted when body-relative output is requested.
    """

    if x_sign not in {-1, 1}:
        raise ValueError("declared anterior image direction must be -1 or +1")
    image_angles = np.asarray(result.orientation_rad, dtype=np.float64)
    transformed = np.arctan2(-np.sin(image_angles), x_sign * np.cos(image_angles))
    transformed[~result.valid] = np.nan
    if not body_relative:
        return transformed
    base_index = result.sensor_index(base_sensor_id)
    base_angles = transformed[:, base_index]
    visible = np.flatnonzero(np.isfinite(base_angles))
    if not len(visible):
        raise ValueError("body-relative holder angles require at least one observed base holder")
    base_reference = float(base_angles[visible[0]])
    output = transformed - (base_angles - base_reference)[:, None]
    # Keep values continuous near +/- pi instead of manufacturing a phase jump.
    return np.arctan2(np.sin(output), np.cos(output))


def tracking_sensor_positions_mm(
    result: TrackingResult,
    *,
    base_sensor_id: str = "S8",
    scale_mm_per_px: float | None = None,
    body_relative: bool = True,
    x_sign: int = 1,
) -> np.ndarray:
    """Convert tracked centres to one fixed holder-referenced physical frame.

    Scale is estimated once from the first base-visible frame; recalculating it
    each frame would hide apparent length changes caused by perspective, holder
    tilt, or tracking errors.  Frames with an unobserved S8 remain missing.
    """

    base_index = result.sensor_index(base_sensor_id)
    base_visible = result.valid[:, base_index]
    if not np.any(base_visible):
        raise ValueError("metric tracking requires at least one observed base holder")
    if scale_mm_per_px is None:
        reference_sample = int(np.flatnonzero(base_visible)[0])
        reference_edges = result.edges_at(reference_sample)
        scale_mm_per_px = estimate_holder_scale(reference_edges, result.profile).mm_per_px
    if not np.isfinite(scale_mm_per_px) or scale_mm_per_px <= 0:
        raise ValueError("metric tracking scale must be positive finite mm/px")

    points = np.asarray(result.centers_xy, dtype=np.float64).copy()
    points[~result.valid] = np.nan
    physiological = physiological_image_positions(
        points,
        base_index,
        mm_per_px=float(scale_mm_per_px),
        x_sign=x_sign,
    )
    if not body_relative:
        return physiological
    base_angle = tracking_holder_orientations_rad(
        result, base_sensor_id=base_sensor_id, x_sign=x_sign, body_relative=False
    )[:, base_index]
    return body_relative_positions(physiological, base_index, base_angle)


__all__ = [
    "adjacent_spacing_mm",
    "edge_to_pose",
    "edges_to_poses",
    "sensor_centers_mm",
    "sensor_centers_px",
    "tracking_holder_orientations_rad",
    "tracking_sensor_positions_mm",
]
