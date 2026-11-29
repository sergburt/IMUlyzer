"""Rear-edge support features, robust line fitting, and optional manual snapping.

The middle of an isolated straight line is deliberately not treated as a fully
observable two-dimensional feature: Lucas--Kanade optical flow suffers from the
aperture problem there.  Endpoint corners and nearby textured support points are
preferred, while detected edge lines provide a separate geometric check.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cervical_imu_lab.video.models import HolderEdge, PointXY


@dataclass(frozen=True, slots=True)
class EdgeLineFit:
    direction_xy: PointXY
    point_xy: PointXY
    median_residual_px: float
    inlier_count: int


@dataclass(frozen=True, slots=True)
class EdgeSnapResult:
    lower_xy: PointXY
    upper_xy: PointXY
    confidence: float
    matched: bool
    median_residual_px: float
    support_count: int


def grayscale_image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        gray = array
    elif array.ndim == 3 and array.shape[2] == 3:
        # VideoReader provides RGB explicitly.  BGR differs only in luminance
        # weighting and does not alter point-coordinate conventions.
        gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)
    elif array.ndim == 3 and array.shape[2] == 4:
        gray = cv2.cvtColor(array, cv2.COLOR_RGBA2GRAY)
    else:
        raise ValueError("video frames must be grayscale, RGB, or RGBA images")
    if gray.dtype == np.uint8:
        return np.ascontiguousarray(gray)
    if not np.isfinite(gray).all():
        raise ValueError("video images must not contain non-finite values")
    return np.ascontiguousarray(np.clip(gray, 0, 255).astype(np.uint8))


def fit_edge_line(points_xy: object) -> EdgeLineFit:
    """Fit a Huber M-estimator line to edge-support observations in image pixels."""

    points = np.asarray(points_xy, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("robust holder-edge fitting needs at least two 2-D points")
    if not np.isfinite(points).all():
        raise ValueError("holder-edge fitting points must be finite")
    # cv2.fitLine's Huber optimization is still vulnerable to high-leverage
    # initial orientations.  A small deterministic consensus pass seeds it from
    # the largest physically collinear support set without random instability.
    sample_indices = np.unique(np.linspace(0, len(points) - 1, min(len(points), 48), dtype=int))
    consensus = np.ones(len(points), dtype=bool)
    strongest_count = 1
    smallest_inlier_residual = float("inf")
    point_values = points.astype(np.float64)
    for offset, first_index in enumerate(sample_indices):
        for second_index in sample_indices[offset + 1 :]:
            candidate_direction = point_values[second_index] - point_values[first_index]
            length = np.linalg.norm(candidate_direction)
            if length <= 1e-9:
                continue
            candidate_direction /= length
            candidate_normal = np.asarray((-candidate_direction[1], candidate_direction[0]))
            candidate_residual = np.abs(
                (point_values - point_values[first_index]) @ candidate_normal
            )
            inliers = candidate_residual <= 1.5
            count = int(np.count_nonzero(inliers))
            median = float(np.median(candidate_residual[inliers]))
            if count > strongest_count or (
                count == strongest_count and median < smallest_inlier_residual
            ):
                consensus = inliers
                strongest_count = count
                smallest_inlier_residual = median
    selected_points = points[consensus] if np.count_nonzero(consensus) >= 2 else points
    fit = cv2.fitLine(selected_points, cv2.DIST_HUBER, 0.0, 0.01, 0.01).reshape(-1)
    direction = np.asarray(fit[:2], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    origin = np.asarray(fit[2:], dtype=np.float64)
    normal = np.asarray((-direction[1], direction[0]))
    residual = np.abs((point_values - origin) @ normal)
    median = float(np.median(residual))
    robust_threshold = max(1.5, 3.0 * max(median, np.finfo(np.float64).eps))
    return EdgeLineFit(
        direction_xy=(float(direction[0]), float(direction[1])),
        point_xy=(float(origin[0]), float(origin[1])),
        median_residual_px=median,
        inlier_count=int(np.count_nonzero(residual <= robust_threshold)),
    )


def support_points_for_edge(
    image: np.ndarray,
    edge: HolderEdge,
    *,
    maximum_points: int = 24,
    search_radius_px: int = 7,
    normal_side: int = 0,
    back_margin_px: int = 2,
    quality_level: float = 0.02,
    minimum_distance_px: float = 1.5,
) -> np.ndarray:
    """Find distinct, spatially distributed features in a holder-oriented patch.

    ``normal_side`` selects the physical holder-body side of the annotated
    lower-to-upper rear edge: ``+1`` is its left-hand image normal and ``-1``
    its right-hand normal.  A value of zero retains a narrow symmetric patch
    for callers without verified holder-facing information.  Broad endpoint
    circles are deliberately avoided because neighbouring holders in the
    retained recordings may be separated by only a few pixels.
    """

    if maximum_points < 0:
        raise ValueError("maximum number of holder support points cannot be negative")
    if maximum_points == 0:
        return np.empty((0, 2), dtype=np.float32)
    if search_radius_px <= 0:
        raise ValueError("support-feature search radius must be positive")
    if normal_side not in {-1, 0, 1}:
        raise ValueError("holder support-feature normal side must be -1, 0, or +1")
    if back_margin_px < 0:
        raise ValueError("holder support-feature back margin cannot be negative")
    if not np.isfinite([quality_level, minimum_distance_px]).all() or not (
        0.0 < quality_level < 1.0 and minimum_distance_px > 0.0
    ):
        raise ValueError("holder support-feature detector thresholds are invalid")
    gray = grayscale_image(image)
    height, width = gray.shape
    lower_float = np.asarray(edge.lower_xy, dtype=np.float64)
    upper_float = np.asarray(edge.upper_xy, dtype=np.float64)
    tangent = upper_float - lower_float
    tangent /= np.linalg.norm(tangent)
    left_normal = np.asarray((-tangent[1], tangent[0]), dtype=np.float64)
    body_normal = left_normal if normal_side == 0 else normal_side * left_normal
    near = -float(search_radius_px) if normal_side == 0 else -float(back_margin_px)
    far = float(search_radius_px)
    along_margin = float(min(max(back_margin_px, 1), max(search_radius_px // 2, 1)))
    polygon = np.asarray(
        (
            lower_float - along_margin * tangent + near * body_normal,
            upper_float + along_margin * tangent + near * body_normal,
            upper_float + along_margin * tangent + far * body_normal,
            lower_float - along_margin * tangent + far * body_normal,
        ),
        dtype=np.float64,
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(polygon).astype(np.int32), 255)
    corners = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=max(maximum_points * 8, maximum_points),
        qualityLevel=quality_level,
        minDistance=minimum_distance_px,
        mask=mask,
        blockSize=3,
    )
    if corners is None:
        return np.empty((0, 2), dtype=np.float32)
    points = corners.reshape(-1, 2)
    endpoints = np.asarray((edge.lower_xy, edge.upper_xy), dtype=np.float64)
    separation = np.min(np.linalg.norm(points[:, None, :] - endpoints[None, :, :], axis=2), axis=1)
    # Endpoints are tracked separately; duplicate corner points would overweight
    # their evidence and make feature-count confidence artificially optimistic.
    points = points[separation >= max(0.75, minimum_distance_px * 0.5)]
    if not len(points):
        return np.empty((0, 2), dtype=np.float32)
    # goodFeaturesToTrack returns strongest corners first.  Keep that first
    # observation, then use deterministic farthest-point sampling so a dense
    # cluster cannot masquerade as many independent pose constraints.
    selected_indices = [0]
    remaining = np.arange(1, len(points), dtype=np.int64)
    scale = max(float(np.linalg.norm(np.ptp(polygon, axis=0))), 1.0)
    while len(selected_indices) < min(maximum_points, len(points)) and remaining.size:
        selected = points[np.asarray(selected_indices)]
        separation_from_selected = np.min(
            np.linalg.norm(points[remaining, None, :] - selected[None, :, :], axis=2), axis=1
        )
        quality_prior = 1.0 - remaining.astype(np.float64) / max(len(points) - 1, 1)
        score = separation_from_selected / scale + 0.10 * quality_prior
        chosen_offset = int(np.argmax(score))
        selected_indices.append(int(remaining[chosen_offset]))
        remaining = np.delete(remaining, chosen_offset)
    return np.ascontiguousarray(points[np.asarray(selected_indices)], dtype=np.float32)


def _segment_score(
    segment: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    maximum_distance_px: float,
) -> float:
    desired = upper - lower
    desired /= np.linalg.norm(desired)
    segment_direction = segment[1] - segment[0]
    segment_length = float(np.linalg.norm(segment_direction))
    if segment_length <= 1e-6:
        return -np.inf
    segment_direction /= segment_length
    alignment = abs(float(desired @ segment_direction))
    if alignment < np.cos(np.deg2rad(25.0)):
        return -np.inf
    midpoint_distance = float(np.linalg.norm(np.mean(segment, axis=0) - (lower + upper) * 0.5))
    if midpoint_distance > maximum_distance_px + 0.6 * np.linalg.norm(upper - lower):
        return -np.inf
    return alignment * min(segment_length / np.linalg.norm(upper - lower), 1.0) - midpoint_distance / (
        maximum_distance_px + np.linalg.norm(upper - lower)
    )


def snap_holder_edge(
    image: np.ndarray,
    lower_xy: HolderEdge | object,
    upper_xy: object | None = None,
    *,
    search_radius_px: int = 12,
    return_result: bool = False,
) -> EdgeSnapResult | HolderEdge | tuple[PointXY, PointXY]:
    """Snap a human proposal to a nearby compatible line; never choose identity.

    Passing a :class:`HolderEdge` returns a new edge.  Passing two endpoint
    coordinates returns a pair, unless ``return_result=True`` requests explicit
    matching diagnostics.
    """

    edge_input = lower_xy if isinstance(lower_xy, HolderEdge) else None
    if edge_input is not None:
        lower = np.asarray(edge_input.lower_xy, dtype=np.float64)
        upper = np.asarray(edge_input.upper_xy, dtype=np.float64)
    else:
        if upper_xy is None:
            raise ValueError("both holder-edge endpoints are required")
        lower = np.asarray(lower_xy, dtype=np.float64)
        upper = np.asarray(upper_xy, dtype=np.float64)
    if lower.shape != (2,) or upper.shape != (2,) or np.linalg.norm(upper - lower) <= 0:
        raise ValueError("holder-edge snap needs two distinct 2-D endpoint coordinates")
    if search_radius_px <= 0:
        raise ValueError("holder-edge snap search radius must be positive")

    gray = grayscale_image(image)
    height, width = gray.shape
    low = np.floor(np.minimum(lower, upper) - search_radius_px).astype(int)
    high = np.ceil(np.maximum(lower, upper) + search_radius_px + 1).astype(int)
    x0, y0 = np.maximum(low, 0)
    x1, y1 = np.minimum(high, (width, height))
    result = EdgeSnapResult(
        lower_xy=(float(lower[0]), float(lower[1])),
        upper_xy=(float(upper[0]), float(upper[1])),
        confidence=0.0,
        matched=False,
        median_residual_px=float("inf"),
        support_count=0,
    )
    if x1 - x0 >= 4 and y1 - y0 >= 4:
        region = gray[y0:y1, x0:x1]
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        detected = detector.detect(region)[0]
        if detected is not None:
            segments = detected.reshape(-1, 2, 2).astype(np.float64)
            segments += np.asarray((x0, y0), dtype=np.float64)
            scores = np.asarray(
                [
                    _segment_score(segment, lower, upper, maximum_distance_px=search_radius_px)
                    for segment in segments
                ]
            )
            if np.isfinite(scores).any():
                candidate = segments[int(np.nanargmax(scores))]
                edges = cv2.Canny(region, 50, 150)
                coordinates = np.column_stack(np.nonzero(edges))[:, ::-1].astype(np.float64)
                coordinates += np.asarray((x0, y0), dtype=np.float64)
                direction = candidate[1] - candidate[0]
                direction /= np.linalg.norm(direction)
                normal = np.asarray((-direction[1], direction[0]))
                candidate_distance = np.abs((coordinates - candidate[0]) @ normal)
                support = coordinates[candidate_distance <= 1.5]
                fit = fit_edge_line(support if len(support) >= 3 else candidate)
                fit_direction = np.asarray(fit.direction_xy)
                if fit_direction @ (upper - lower) < 0.0:
                    fit_direction *= -1.0
                fit_origin = np.asarray(fit.point_xy)
                lower_projected = fit_origin + fit_direction * ((lower - fit_origin) @ fit_direction)
                upper_projected = fit_origin + fit_direction * ((upper - fit_origin) @ fit_direction)
                max_shift = max(
                    float(np.linalg.norm(lower_projected - lower)),
                    float(np.linalg.norm(upper_projected - upper)),
                )
                if max_shift <= search_radius_px:
                    confidence = float(
                        np.clip(
                            np.exp(-fit.median_residual_px / 2.0) * np.exp(-max_shift / search_radius_px),
                            0,
                            1,
                        )
                    )
                    result = EdgeSnapResult(
                        lower_xy=(float(lower_projected[0]), float(lower_projected[1])),
                        upper_xy=(float(upper_projected[0]), float(upper_projected[1])),
                        confidence=confidence,
                        matched=True,
                        median_residual_px=fit.median_residual_px,
                        support_count=fit.inlier_count,
                    )

    if return_result:
        return result
    if edge_input is not None:
        return HolderEdge(
            sensor_id=edge_input.sensor_id,
            lower_xy=result.lower_xy,
            upper_xy=result.upper_xy,
            frame_index=edge_input.frame_index,
            visible=edge_input.visible,
            confidence=max(edge_input.confidence, result.confidence)
            if result.matched
            else edge_input.confidence,
        )
    return result.lower_xy, result.upper_xy


__all__ = [
    "EdgeLineFit",
    "EdgeSnapResult",
    "fit_edge_line",
    "grayscale_image",
    "snap_holder_edge",
    "support_points_for_edge",
]
