"""Single-rater reviewed-edge disagreement for tracker evaluation.

These summaries quantify disagreement with manually reviewed image points.  The
retained monocular video is uncalibrated and the reviewer is not an independent
metrological ground truth, so the output is never labelled accuracy.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from cervical_imu_lab.video.models import HolderEdge, TrackingResult
from cervical_imu_lab.video.rigid_holder import edge_to_pose


@dataclass(frozen=True, slots=True)
class ReviewedEdgeDisagreement:
    frame_index: int
    presentation_time_s: float
    sensor_id: str
    prediction_valid: bool
    lower_endpoint_disagreement_px: float | None
    upper_endpoint_disagreement_px: float | None
    midpoint_disagreement_px: float | None
    signed_edge_angle_disagreement_deg: float | None
    absolute_edge_angle_disagreement_deg: float | None
    edge_length_disagreement_px: float | None
    sensing_center_disagreement_px: float | None
    nearest_reviewed_identity: str | None
    identity_confusion_candidate: bool | None
    review_source: str


@dataclass(frozen=True, slots=True)
class ReviewedEdgeValidationReport:
    rows: tuple[ReviewedEdgeDisagreement, ...]
    summary: Mapping[str, Any]
    evidence: Mapping[str, Any]

    def rows_as_dicts(self) -> tuple[dict[str, Any], ...]:
        return tuple(asdict(row) for row in self.rows)


def _finite_metric(values: list[float]) -> dict[str, float | int | None]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"n": 0, "median": None, "rmse": None, "p95": None, "maximum": None}
    return {
        "n": int(len(array)),
        "median": float(np.median(array)),
        "rmse": float(np.sqrt(np.mean(np.square(array)))),
        "p95": float(np.percentile(array, 95.0)),
        "maximum": float(np.max(array)),
    }


def _reviewed_edge(frame: int, sensor_id: str, value: Any) -> HolderEdge | None:
    if isinstance(value, HolderEdge):
        return value if value.visible else None
    if not isinstance(value, Mapping) or not bool(value.get("visible", True)):
        return None
    try:
        return HolderEdge(
            sensor_id=sensor_id,
            lower_xy=tuple(value["lower_xy"]),
            upper_xy=tuple(value["upper_xy"]),
            frame_index=int(frame),
            visible=True,
            confidence=1.0,
        )
    except (KeyError, TypeError, ValueError):
        return None


def compare_tracking_to_reviewed_edges(
    result: TrackingResult,
    reviewed_edges: Mapping[int | str, Mapping[str, Any]],
    *,
    exclude_initial_frame: bool = True,
    comparison_role: str = "single_rater_reviewed_point_disagreement",
) -> ReviewedEdgeValidationReport:
    """Compare matched predictions with investigator-reviewed holder edges.

    Invalid/occluded predictions remain explicit rows and contribute to
    coverage, but never receive a manufactured coordinate disagreement.
    """

    frame_lookup = {int(frame): index for index, frame in enumerate(result.frame_indices)}
    sensor_lookup = {sensor: index for index, sensor in enumerate(result.sensor_ids)}
    initial_frame = int(result.frame_indices[0])
    prepared: list[tuple[int, int, str, int, HolderEdge, str]] = []
    for frame_value, holders in reviewed_edges.items():
        frame = int(frame_value)
        if exclude_initial_frame and frame == initial_frame:
            continue
        if frame not in frame_lookup or not isinstance(holders, Mapping):
            continue
        for sensor_id, value in holders.items():
            if sensor_id not in sensor_lookup:
                continue
            edge = _reviewed_edge(frame, str(sensor_id), value)
            if edge is None:
                continue
            source = (
                str(value.get("source", "investigator_manual"))
                if isinstance(value, Mapping)
                else "investigator_manual"
            )
            prepared.append(
                (frame, frame_lookup[frame], str(sensor_id), sensor_lookup[str(sensor_id)], edge, source)
            )

    manual_midpoints: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    for frame, _sample, sensor, _column, edge, _source in prepared:
        manual_midpoints[frame][sensor] = np.asarray(edge.midpoint_xy, dtype=np.float64)

    rows: list[ReviewedEdgeDisagreement] = []
    endpoint_errors: list[float] = []
    midpoint_errors: list[float] = []
    angle_errors: list[float] = []
    edge_length_errors: list[float] = []
    center_errors: list[float] = []
    confusion_count = 0
    confusion_evaluable = 0
    for frame, sample, sensor, column, manual_edge, source in prepared:
        prediction_valid = bool(result.valid[sample, column])
        if not prediction_valid:
            rows.append(
                ReviewedEdgeDisagreement(
                    frame, float(result.timestamps_s[sample]), sensor, False,
                    None, None, None, None, None, None, None, None, None, source,
                )
            )
            continue
        predicted = np.asarray(result.endpoints_xy[sample, column], dtype=np.float64)
        manual = manual_edge.endpoints_xy
        endpoint = np.linalg.norm(predicted - manual, axis=1)
        midpoint_error = float(
            np.linalg.norm(np.mean(predicted, axis=0) - np.mean(manual, axis=0))
        )
        predicted_vector = predicted[1] - predicted[0]
        predicted_angle = float(np.arctan2(predicted_vector[1], predicted_vector[0]))
        manual_angle = float(np.arctan2(*(manual[1] - manual[0])[::-1]))
        angle_difference = float(
            np.rad2deg(
                np.arctan2(
                    np.sin(predicted_angle - manual_angle),
                    np.cos(predicted_angle - manual_angle),
                )
            )
        )
        edge_length_difference = float(
            np.linalg.norm(predicted_vector) - manual_edge.length_px
        )
        manual_pose = edge_to_pose(manual_edge, result.profile)
        center_error = float(
            np.linalg.norm(
                np.asarray(result.centers_xy[sample, column], dtype=np.float64)
                - np.asarray(manual_pose.center_xy, dtype=np.float64)
            )
        )
        nearest_identity: str | None = None
        confusion: bool | None = None
        candidates = manual_midpoints[frame]
        if len(candidates) >= 2:
            prediction_midpoint = np.mean(predicted, axis=0)
            nearest_identity = min(
                candidates,
                key=lambda candidate: float(
                    np.linalg.norm(prediction_midpoint - candidates[candidate])
                ),
            )
            confusion = nearest_identity != sensor
            confusion_count += int(confusion)
            confusion_evaluable += 1
        rows.append(
            ReviewedEdgeDisagreement(
                frame_index=frame,
                presentation_time_s=float(result.timestamps_s[sample]),
                sensor_id=sensor,
                prediction_valid=True,
                lower_endpoint_disagreement_px=float(endpoint[0]),
                upper_endpoint_disagreement_px=float(endpoint[1]),
                midpoint_disagreement_px=midpoint_error,
                signed_edge_angle_disagreement_deg=angle_difference,
                absolute_edge_angle_disagreement_deg=abs(angle_difference),
                edge_length_disagreement_px=edge_length_difference,
                sensing_center_disagreement_px=center_error,
                nearest_reviewed_identity=nearest_identity,
                identity_confusion_candidate=confusion,
                review_source=source,
            )
        )
        endpoint_errors.extend((float(endpoint[0]), float(endpoint[1])))
        midpoint_errors.append(midpoint_error)
        angle_errors.append(abs(angle_difference))
        edge_length_errors.append(abs(edge_length_difference))
        center_errors.append(center_error)

    reviewed_count = len(rows)
    comparable_count = sum(row.prediction_valid for row in rows)
    summary = {
        "reviewed_holder_frames": reviewed_count,
        "comparable_visible_holder_frames": comparable_count,
        "prediction_coverage_fraction": (
            float(comparable_count / reviewed_count) if reviewed_count else None
        ),
        "endpoint_disagreement_px": _finite_metric(endpoint_errors),
        "midpoint_disagreement_px": _finite_metric(midpoint_errors),
        "absolute_edge_angle_disagreement_deg": _finite_metric(angle_errors),
        "absolute_edge_length_disagreement_px": _finite_metric(edge_length_errors),
        "sensing_center_disagreement_px": _finite_metric(center_errors),
        "identity_confusion_candidates": confusion_count,
        "identity_confusion_evaluable_holder_frames": confusion_evaluable,
    }
    evidence = {
        "comparison_role": comparison_role,
        "manual_points_are_independent_ground_truth": False,
        "accuracy_claim_permitted": False,
        "initial_structurally_matched_frame_excluded": bool(exclude_initial_frame),
        "units": "upright source-video pixels and image-plane degrees",
        "missing_predictions_contribute_to_coverage_not_coordinate_error": True,
        "identity_confusion_is_nearest_reviewed_midpoint_diagnostic": True,
        "participant_count": 1,
    }
    return ReviewedEdgeValidationReport(tuple(rows), summary, evidence)


__all__ = [
    "ReviewedEdgeDisagreement",
    "ReviewedEdgeValidationReport",
    "compare_tracking_to_reviewed_edges",
]
