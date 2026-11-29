"""Focused tests for strict, video-only paired A/B review."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cervical_imu_lab.video.ab_review import (
    build_paired_ab_review,
    load_paired_ab_review,
    save_paired_ab_review,
)
from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.selection import TemporalSelection

SOURCE_SHA = "a" * 64
SENSOR_IDS = ("S1", "S2", "S8")


def _centers() -> np.ndarray:
    return np.asarray(
        [
            [[20.0, 0.0], [10.0, 0.0], [0.0, 0.0]],
            [[20.0, -4.0], [10.0, -1.0], [0.0, 0.0]],
            [[20.0, -7.0], [10.0, -2.0], [0.0, 0.0]],
            [[20.0, -3.0], [10.0, -1.0], [0.0, 0.0]],
        ],
        dtype=np.float64,
    )


def _result(
    backend_id: str,
    *,
    source_sha: str | None = SOURCE_SHA,
    b_variant: bool = False,
    validity: np.ndarray | None = None,
) -> TrackingResult:
    centers = _centers()
    if b_variant:
        centers[:, 0, 0] += np.asarray([0.5, 1.0, 1.5, 1.0])
        centers[:, 1, 1] += np.asarray([0.0, 0.2, 0.5, 0.2])
    valid = np.ones((4, 3), dtype=bool) if validity is None else np.asarray(validity, dtype=bool)
    endpoints = np.empty((4, 3, 2, 2), dtype=np.float64)
    endpoints[:, :, 0] = centers + np.asarray([0.0, 1.0])
    endpoints[:, :, 1] = centers + np.asarray([0.0, -1.0])
    orientation = np.full((4, 3), -np.pi / 2.0, dtype=np.float64)
    centers[~valid] = np.nan
    endpoints[~valid] = np.nan
    orientation[~valid] = np.nan
    confidence = np.where(valid, 0.9 if not b_variant else 0.8, 0.0)
    profile = HolderGeometryProfile(
        name="synthetic AB holder",
        edge_height_mm=2.0,
        sensor_ids=SENSOR_IDS,
    )
    metadata = {} if source_sha is None else {
        "tracker_input_preprocessing": {"source_sha256": source_sha}
    }
    return TrackingResult(
        backend_id=backend_id,
        sensor_ids=SENSOR_IDS,
        frame_indices=np.asarray([10, 11, 12, 13], dtype=np.int64),
        timestamps_s=np.asarray([0.0, 0.033, 0.067, 0.101], dtype=np.float64),
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=orientation,
        confidence=confidence,
        valid=valid,
        profile=profile,
        metadata=metadata,
    )


def _temporal() -> TemporalSelection:
    return TemporalSelection.from_timeline(
        [10, 11, 12, 13],
        [0.0, 0.033, 0.067, 0.101],
        analysis_start_frame=10,
        neutral_start_frame=10,
        neutral_reference_frame=10,
        neutral_end_frame=11,
        movement_onset_frame=11,
        movement_end_frame=12,
        analysis_stop_frame=13,
        source_video_sha256=SOURCE_SHA,
    )


def test_strict_ab_review_derives_synchronized_video_series_and_preserves_gaps() -> None:
    valid_a = np.ones((4, 3), dtype=bool)
    valid_b = np.ones((4, 3), dtype=bool)
    valid_a[3, 0] = False
    valid_b[2, 1] = False
    result_a = _result("A_backend", validity=valid_a)
    result_b = _result("B_backend", b_variant=True, validity=valid_b)

    review = build_paired_ab_review(
        result_a,
        result_b,
        label_a="OFF full frame",
        label_b="ROI CLAHE",
        temporal_selection=_temporal(),
        neutral_min_valid_samples=2,
    )
    assert review.source_sha256 == SOURCE_SHA
    assert review.sensor_ids == SENSOR_IDS
    assert review.backend_id_a == "A_backend"
    assert review.backend_id_b == "B_backend"
    assert review.missingness_code[2, 1] == 1  # A only
    assert review.missingness_code[3, 0] == 2  # B only
    assert np.isnan(review.series["centers_px"].delta_b_minus_a[2, 1]).all()
    assert np.isnan(review.series["centers_px"].delta_b_minus_a[3, 0]).all()
    np.testing.assert_allclose(
        review.series["centers_px"].delta_b_minus_a[1, 0], [1.0, 0.0]
    )
    assert review.series["external_angle_deg"].values_a.shape == (4,)
    assert review.series["endpoints_px"].values_a.shape == (4, 3, 2, 2)
    assert review.series["body_relative_position_mm"].values_a.shape == (4, 3, 2)
    assert review.series["neutral_displacement_xy_mm"].values_a.shape == (4, 3, 2)
    assert review.series["neutral_displacement_magnitude_mm"].values_a.shape == (4, 3)
    assert review.series["neutral_holder_orientation_delta_rad"].values_a.shape == (4, 3)
    assert review.series["neutral_external_angle_delta_deg"].values_a.shape == (4,)
    assert review.neutral_estimate_a is not None
    assert review.neutral_estimate_b is not None
    assert review.metadata["offline_primary"] is True
    assert review.metadata["independent_accuracy"] is False


def test_ab_persistence_is_strict_json_and_non_pickled_npz(tmp_path) -> None:
    review = build_paired_ab_review(
        _result("A"),
        _result("B", b_variant=True),
        temporal_selection=_temporal(),
        neutral_min_valid_samples=2,
    )
    payload = review.json_payload()
    encoded = json.dumps(payload, allow_nan=False)
    assert "neither side is ground truth" in encoded
    assert payload["imu_used_for_selection_or_scoring"] is False
    assert payload["manual_label_disagreement_called_accuracy"] is False
    arrays = review.npz_payload()
    assert all(not value.dtype.hasobject for value in arrays.values())

    paths = save_paired_ab_review(review, tmp_path)
    loaded_metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    assert loaded_metadata["delta_definition"] == "B_minus_A"
    assert loaded_metadata["arrays_filename"] == paths["arrays"].name
    assert len(loaded_metadata["arrays_sha256"]) == 64
    with np.load(paths["arrays"], allow_pickle=False) as loaded:
        assert loaded["sensor_ids"].tolist() == list(SENSOR_IDS)
        np.testing.assert_array_equal(loaded["frame_indices"], [10, 11, 12, 13])
        assert "centers_px__delta_b_minus_a" in loaded.files
    restored = load_paired_ab_review(paths["metadata"], paths["arrays"])
    assert restored.source_sha256 == review.source_sha256
    assert restored.label_a == review.label_a
    assert restored.label_b == review.label_b
    assert restored.neutral_estimate_a is not None
    assert restored.neutral_estimate_b is not None
    np.testing.assert_array_equal(restored.frame_indices, review.frame_indices)
    np.testing.assert_allclose(
        restored.neutral_estimate_a.position_xy,
        review.neutral_estimate_a.position_xy,
        equal_nan=True,
    )
    np.testing.assert_allclose(
        restored.series["centers_px"].delta_b_minus_a,
        review.series["centers_px"].delta_b_minus_a,
        equal_nan=True,
    )


def test_ab_loader_rejects_corrupt_arrays_and_unsupported_schema(tmp_path) -> None:
    review = build_paired_ab_review(_result("A"), _result("B", b_variant=True))
    paths = save_paired_ab_review(review, tmp_path)
    original_arrays = paths["arrays"].read_bytes()
    paths["arrays"].write_bytes(original_arrays + b"corruption")
    with pytest.raises(ValueError, match="arrays SHA-256 differs"):
        load_paired_ab_review(paths["metadata"])

    paths["arrays"].write_bytes(original_arrays)
    metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    metadata["schema"] = "unsupported.future.schema"
    paths["metadata"].write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported paired A/B review schema"):
        load_paired_ab_review(paths["metadata"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("source", "different immutable source"),
        ("frames", "identical absolute source frame"),
        ("pts", "identical actual presentation timestamps"),
        ("identities", "identical ordered sensor identities"),
    ],
)
def test_ab_review_rejects_nonidentical_evidence(change: str, message: str) -> None:
    result_a = _result("A")
    result_b = _result("B", b_variant=True)
    if change == "source":
        result_b = _result("B", source_sha="b" * 64, b_variant=True)
    elif change == "frames":
        result_b = replace(result_b, frame_indices=np.asarray([10, 11, 12, 14]))
    elif change == "pts":
        result_b = replace(result_b, timestamps_s=np.asarray([0.0, 0.033, 0.067, 0.102]))
    else:
        order = [2, 1, 0]
        result_b = replace(
            result_b,
            sensor_ids=tuple(result_b.sensor_ids[index] for index in order),
            endpoints_xy=result_b.endpoints_xy[:, order],
            centers_xy=result_b.centers_xy[:, order],
            orientation_rad=result_b.orientation_rad[:, order],
            confidence=result_b.confidence[:, order],
            valid=result_b.valid[:, order],
        )
    with pytest.raises(ValueError, match=message):
        build_paired_ab_review(result_a, result_b)


def test_explicit_source_digest_is_required_when_result_has_no_embedded_source() -> None:
    result_a = _result("A", source_sha=None)
    result_b = _result("B", source_sha=None, b_variant=True)
    with pytest.raises(ValueError, match="has no source SHA-256"):
        build_paired_ab_review(result_a, result_b)
    review = build_paired_ab_review(
        result_a,
        result_b,
        source_sha256_a=SOURCE_SHA,
        source_sha256_b=SOURCE_SHA,
    )
    assert review.source_sha256 == SOURCE_SHA


def test_unavailable_metric_body_series_remain_nan_and_are_not_invented() -> None:
    valid = np.ones((4, 3), dtype=bool)
    valid[:, 2] = False  # S8/C7 base never observed
    review = build_paired_ab_review(
        _result("A", validity=valid),
        _result("B", b_variant=True, validity=valid),
    )
    assert np.isnan(review.series["body_relative_position_mm"].values_a).all()
    assert np.isnan(review.series["body_relative_position_mm"].delta_b_minus_a).all()
    assert review.metadata["physical_availability"]["body_position_a"].startswith("unavailable")
