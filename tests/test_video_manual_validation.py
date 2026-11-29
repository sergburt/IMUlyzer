from __future__ import annotations

import json

import numpy as np
import pytest

from cervical_imu_lab.video.manual_validation import compare_tracking_to_reviewed_edges
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.rigid_holder import edge_to_pose


def _result() -> TrackingResult:
    profile = HolderGeometryProfile(
        name="test holders",
        edge_height_mm=10.0,
        center_offset_normal_mm=2.0,
        sensor_ids=("S1", "S2"),
    )
    endpoints = np.asarray(
        [
            [[[0.0, 0.0], [0.0, 10.0]], [[20.0, 0.0], [20.0, 10.0]]],
            [[[20.0, 1.0], [20.0, 11.0]], [[np.nan, np.nan], [np.nan, np.nan]]],
        ]
    )
    valid = np.asarray([[True, True], [True, False]])
    centers = np.full((2, 2, 2), np.nan)
    orientation = np.full((2, 2), np.nan)
    for frame in range(2):
        for column, sensor in enumerate(("S1", "S2")):
            if valid[frame, column]:
                edge = HolderEdge(
                    sensor,
                    tuple(endpoints[frame, column, 0]),
                    tuple(endpoints[frame, column, 1]),
                    frame_index=frame,
                )
                pose = edge_to_pose(edge, profile)
                centers[frame, column] = pose.center_xy
                orientation[frame, column] = pose.orientation_rad
    return TrackingResult(
        backend_id="cotracker3",
        sensor_ids=("S1", "S2"),
        frame_indices=np.asarray((10, 11)),
        timestamps_s=np.asarray((1.0, 1.04)),
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=orientation,
        confidence=np.asarray([[1.0, 1.0], [0.8, 0.0]]),
        valid=valid,
        profile=profile,
        endpoint_observed=np.asarray(
            [[[True, True], [True, True]], [[False, False], [False, False]]]
        ),
        observation_source=np.asarray(
            [
                ["investigator_reviewed_initial_keyframe"] * 2,
                ["cotracker3_model_visible_prediction", "missing"],
            ]
        ),
    )


def _reviews() -> dict[int, dict[str, dict[str, object]]]:
    return {
        11: {
            "S1": {
                "lower_xy": [0.0, 1.0],
                "upper_xy": [0.0, 11.0],
                "visible": True,
                "source": "investigator_manual",
            },
            "S2": {
                "lower_xy": [20.0, 1.0],
                "upper_xy": [20.0, 11.0],
                "visible": True,
                "source": "investigator_manual",
            },
        }
    }


def test_reviewed_disagreement_keeps_missingness_and_flags_identity_candidate() -> None:
    report = compare_tracking_to_reviewed_edges(_result(), _reviews())
    assert report.summary["reviewed_holder_frames"] == 2
    assert report.summary["comparable_visible_holder_frames"] == 1
    assert report.summary["prediction_coverage_fraction"] == pytest.approx(0.5)
    assert report.summary["identity_confusion_candidates"] == 1
    assert report.rows[0].nearest_reviewed_identity == "S2"
    assert report.rows[0].identity_confusion_candidate is True
    assert report.rows[1].prediction_valid is False
    assert report.rows[1].midpoint_disagreement_px is None
    assert report.evidence["manual_points_are_independent_ground_truth"] is False
    assert report.evidence["accuracy_claim_permitted"] is False


def test_reviewed_disagreement_is_exported_with_scientific_scope(tmp_path) -> None:
    from cervical_imu_lab.video.persistence import export_tracking_results

    outputs = export_tracking_results(
        tmp_path,
        _result(),
        reviewed_edges=_reviews(),
        reviewed_comparison_role="held_out_single_rater_manual_disagreement",
        include_figures=False,
    )
    assert outputs["reviewed_endpoint_disagreement"].is_file()
    summary_path = outputs["reviewed_endpoint_disagreement_summary"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["evidence"]["comparison_role"] == (
        "held_out_single_rater_manual_disagreement"
    )
    assert summary["evidence"]["accuracy_claim_permitted"] is False
    provenance = json.loads(outputs["provenance"].read_text(encoding="utf-8"))
    assert provenance["reviewed_endpoint_disagreement_summary"][
        "prediction_coverage_fraction"
    ] == pytest.approx(0.5)

