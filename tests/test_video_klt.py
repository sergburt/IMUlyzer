"""Synthetic observable/hidden-holder tests for bidirectional KLT tracking."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytest

from cervical_imu_lab.video.backends import klt as klt_module
from cervical_imu_lab.video.backends.base import TrackingConfig, UnavailableTrackingBackend
from cervical_imu_lab.video.backends.klt import KLTTracker
from cervical_imu_lab.video.backends.registry import available_backends, get_backend, list_backends
from cervical_imu_lab.video.comparison import (
    compare_angle_series,
    compare_holder_orientation_series,
    compare_sensor_trajectories,
    external_angle_from_positions,
    holder_relative_orientation_changes_deg,
    holder_relative_positions,
    per_sensor_displacement_series,
)
from cervical_imu_lab.video.io import VideoReader
from cervical_imu_lab.video.models import (
    HolderAnnotation,
    HolderEdge,
    HolderGeometryProfile,
    splice_tracking_results,
)
from cervical_imu_lab.video.persistence import (
    export_tracking_results,
    file_sha256,
    load_annotation_session,
    save_annotation_session,
)
from cervical_imu_lab.video.quality import assess_tracking_quality
from cervical_imu_lab.video.rigid_holder import tracking_sensor_positions_mm


@dataclass(frozen=True, slots=True)
class _DecodedFrame:
    index: int
    timestamp_s: float
    image_rgb: np.ndarray


def _synthetic_sequence(
    *,
    frame_count: int = 7,
    sensor_ids: tuple[str, ...] = tuple(f"S{i}" for i in range(1, 9)),
    occluded_sensor: str | None = None,
    occlusion_starts: int = 3,
) -> tuple[list[_DecodedFrame], tuple[HolderEdge, ...], HolderGeometryProfile]:
    profile = HolderGeometryProfile(
        name="known synthetic 20 mm rigid holder",
        edge_height_mm=20.0,
        center_offset_parallel_mm=1.0,
        center_offset_normal_mm=4.0,
        sensor_ids=sensor_ids,
    )
    frames: list[_DecodedFrame] = []
    initial_edges: list[HolderEdge] = []
    for frame in range(frame_count):
        image = np.zeros((300, 240, 3), dtype=np.uint8)
        for sensor_index, sensor_id in enumerate(sensor_ids):
            x = 72 + 5 * (sensor_index % 3) + 2 * frame
            y = 26 + 31 * sensor_index + frame
            if frame == 0:
                initial_edges.append(HolderEdge(sensor_id, (x, y + 20), (x, y), frame_index=100))
            if sensor_id == occluded_sensor and frame >= occlusion_starts:
                continue
            color = (210 + sensor_index % 4 * 10,) * 3
            cv2.rectangle(image, (x, y), (x + 15, y + 20), color, thickness=2)
            cv2.line(image, (x + 3, y + 7), (x + 12, y + 7), (160, 160, 160), 1)
            cv2.circle(image, (x + 11, y + 14), 2, (245, 245, 245), -1)
        # Irregular frame presentation timestamps intentionally include a drop.
        timestamp = frame * 0.0317 + (0.0316 if frame >= 4 else 0.0)
        frames.append(_DecodedFrame(index=100 + frame, timestamp_s=timestamp, image_rgb=image))
    return frames, tuple(initial_edges), profile


def _controlled_rigid_patch_case(
    monkeypatch: pytest.MonkeyPatch,
    *,
    support_points: np.ndarray,
    tracked_points: np.ndarray,
    forward_status: np.ndarray | None = None,
    frame_count: int = 2,
) -> tuple[list[_DecodedFrame], tuple[HolderEdge, ...], HolderGeometryProfile]:
    """Install deterministic bidirectional-LK observations for one mapped holder.

    This deliberately mocks only the image-measurement boundary.  Holder-pose
    consensus, inlier classification, geometry checks, missingness, and result
    construction continue through the production tracker.
    """

    supports = np.ascontiguousarray(support_points, dtype=np.float32)
    original = np.vstack(
        (
            np.asarray(((40.0, 60.0), (40.0, 40.0)), dtype=np.float32),
            supports,
        )
    )
    tracked = np.ascontiguousarray(tracked_points, dtype=np.float32)
    if tracked.shape != original.shape:
        raise AssertionError("controlled LK observations must match endpoint/support count")
    status = (
        np.ones(len(original), dtype=np.uint8)
        if forward_status is None
        else np.asarray(forward_status, dtype=np.uint8)
    )
    if status.shape != (len(original),):
        raise AssertionError("controlled LK status must contain one value per point")

    monkeypatch.setattr(
        klt_module,
        "support_points_for_edge",
        lambda *_args, **_kwargs: supports.copy(),
    )
    calls = 0

    def matching_rows(values: np.ndarray, candidates: np.ndarray) -> np.ndarray:
        distances = np.linalg.norm(values[:, None, :] - candidates[None, :, :], axis=2)
        selected = np.argmin(distances, axis=1)
        if np.any(distances[np.arange(len(values)), selected] > 1e-4):
            raise AssertionError("tracker requested a point outside the controlled observation set")
        return selected

    def controlled_lk(
        _previous: np.ndarray,
        _current: np.ndarray,
        points: np.ndarray,
        _next_points: np.ndarray | None,
        **_options: object,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal calls
        observed = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        if calls % 2 == 0:
            selected = matching_rows(observed, original)
            output = tracked[selected]
            output_status = status[selected]
        else:
            selected = matching_rows(observed, tracked)
            output = original[selected]
            # A rejected forward observation must not become reliable merely
            # because its synthetic backward coordinate is available.
            output_status = np.ones(len(observed), dtype=np.uint8)
        calls += 1
        return (
            output.reshape(-1, 1, 2).copy(),
            output_status.reshape(-1, 1).copy(),
            np.zeros((len(observed), 1), dtype=np.float32),
        )

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", controlled_lk)
    rng = np.random.default_rng(8142)
    reference_image = rng.integers(0, 256, size=(100, 100, 3), dtype=np.uint8)
    frames = [
        _DecodedFrame(index=index, timestamp_s=index / 30.0, image_rgb=reference_image.copy())
        for index in range(frame_count)
    ]
    edge = HolderEdge("S1", (40.0, 60.0), (40.0, 40.0), frame_index=0)
    profile = HolderGeometryProfile("controlled rigid patch", 20.0, sensor_ids=("S1",))
    return frames, (edge,), profile


def _apply_similarity(
    points: np.ndarray,
    *,
    translation_xy: tuple[float, float],
    rotation_deg: float = 0.0,
    scale: float = 1.0,
    origin_xy: tuple[float, float] = (40.0, 50.0),
) -> np.ndarray:
    angle = np.deg2rad(rotation_deg)
    rotation = np.asarray(
        ((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))),
        dtype=np.float64,
    )
    values = np.asarray(points, dtype=np.float64)
    origin = np.asarray(origin_xy, dtype=np.float64)
    translation = np.asarray(translation_xy, dtype=np.float64)
    return (values - origin) @ (scale * rotation).T + origin + translation


def test_all_eight_individually_labelled_holders_track_known_translation() -> None:
    frames, edges, profile = _synthetic_sequence()
    result = KLTTracker().track(frames, edges, profile)
    assert result.backend_id == "klt"
    assert result.frame_count == len(frames)
    assert result.holder_count == 8
    assert result.valid.all()
    assert result.endpoint_observed is not None and result.endpoint_observed.all()
    np.testing.assert_array_equal(result.frame_indices, np.arange(100, 107))
    np.testing.assert_allclose(result.timestamps_s, [item.timestamp_s for item in frames], atol=0)
    expected_translation = np.asarray([(2.0 * frame, float(frame)) for frame in range(7)])
    measured = result.centers_xy - result.centers_xy[:1]
    np.testing.assert_allclose(
        measured,
        np.repeat(expected_translation[:, None, :], len(edges), axis=1),
        atol=0.40,
    )
    assert result.metadata["independent_ground_truth"] is False
    assert result.metadata["implementation_version"] == "rigid_patch_v2"
    assert result.metadata["tracking_config"]["support_points_per_holder"] == 24


def test_rigid_patch_consensus_overrides_drifting_endpoints_and_preserves_geometry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supports = np.asarray(
        (
            (34, 43),
            (40, 43),
            (46, 43),
            (34, 49),
            (46, 49),
            (34, 56),
            (40, 56),
            (46, 56),
        ),
        dtype=np.float64,
    )
    original = np.vstack((((40.0, 60.0), (40.0, 40.0)), supports))
    expected = _apply_similarity(original, translation_xy=(3.5, -2.0), rotation_deg=7.0)
    observed = expected.copy()
    # Both endpoint LK tracks pass forward/backward QC.  One has subpixel drift
    # and the other is a gross spatial outlier; neither may independently
    # overrule the coherent rigid-patch pose.
    observed[0] += (0.15, -0.10)
    observed[1] += (-7.0, 5.0)
    frames, edges, profile = _controlled_rigid_patch_case(
        monkeypatch,
        support_points=supports,
        tracked_points=observed,
    )
    result = KLTTracker(
        TrackingConfig(
            support_points_per_holder=len(supports),
            replenish_support_features=False,
            enable_reference_correction=False,
        )
    ).track(frames, edges, profile)

    assert result.valid[:, 0].all()
    np.testing.assert_allclose(result.endpoints_xy[1, 0], expected[:2], atol=0.15)
    np.testing.assert_allclose(
        np.linalg.norm(result.endpoints_xy[1, 0, 1] - result.endpoints_xy[1, 0, 0]),
        edges[0].length_px,
        atol=0.15,
    )
    assert result.edge_length_ratio is not None
    assert result.edge_length_ratio[1, 0] == pytest.approx(1.0, abs=0.01)
    assert result.endpoint_observed is not None
    np.testing.assert_array_equal(result.endpoint_observed[1, 0], (True, False))


def test_rigid_patch_consensus_tolerates_missing_and_outlying_support_tracks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supports = np.asarray(
        (
            (33, 42),
            (40, 42),
            (47, 42),
            (33, 46),
            (47, 46),
            (33, 50),
            (47, 50),
            (33, 54),
            (47, 54),
            (33, 58),
            (40, 58),
            (47, 58),
        ),
        dtype=np.float64,
    )
    original = np.vstack((((40.0, 60.0), (40.0, 40.0)), supports))
    expected = _apply_similarity(original, translation_xy=(-4.0, 3.0), rotation_deg=-5.0)
    observed = expected.copy()
    # One endpoint remains an inlier.  The other endpoint and one support point
    # are internally consistent forward/backward, but spatial outliers to the
    # rigid-holder majority.
    observed[1] += (-8.0, -6.0)
    observed[4] += (18.0, -12.0)
    status = np.ones(len(original), dtype=np.uint8)
    # Three different support points disappear.  The remaining distributed
    # inliers still make translation and in-plane rotation observable.
    status[[3, 8, 12]] = 0
    frames, edges, profile = _controlled_rigid_patch_case(
        monkeypatch,
        support_points=supports,
        tracked_points=observed,
        forward_status=status,
    )
    result = KLTTracker(
        TrackingConfig(
            support_points_per_holder=len(supports),
            minimum_valid_points=6,
            replenish_support_features=False,
            enable_reference_correction=False,
        )
    ).track(frames, edges, profile)

    assert result.valid[1, 0]
    np.testing.assert_allclose(result.endpoints_xy[1, 0], expected[:2], atol=0.2)
    assert result.support_point_count is not None
    assert result.support_point_count[1, 0] >= 7
    assert result.endpoint_observed is not None
    np.testing.assert_array_equal(result.endpoint_observed[1, 0], (True, False))


def test_insufficient_patch_consensus_is_explicit_loss_not_hallucinated_motion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supports = np.asarray(
        (
            (34, 43),
            (40, 43),
            (46, 43),
            (34, 49),
            (46, 49),
            (34, 56),
            (40, 56),
            (46, 56),
        ),
        dtype=np.float64,
    )
    original = np.vstack((((40.0, 60.0), (40.0, 40.0)), supports))
    observed = _apply_similarity(original, translation_xy=(5.0, 2.0))
    status = np.zeros(len(original), dtype=np.uint8)
    # Two plausible endpoint measurements alone are deliberately insufficient
    # under this rigid-patch configuration; no velocity or neighbour prior may
    # be relabelled as an image observation.
    status[:2] = 1
    frames, edges, profile = _controlled_rigid_patch_case(
        monkeypatch,
        support_points=supports,
        tracked_points=observed,
        forward_status=status,
        frame_count=3,
    )
    frames[1].image_rgb.fill(0)
    frames[2].image_rgb.fill(0)
    result = KLTTracker(
        TrackingConfig(
            support_points_per_holder=len(supports),
            minimum_valid_points=6,
            replenish_support_features=False,
            enable_reference_correction=False,
        )
    ).track(frames, edges, profile)

    np.testing.assert_array_equal(result.valid[:, 0], (True, False, False))
    assert np.isnan(result.endpoints_xy[1:, 0]).all()
    assert np.isnan(result.centers_xy[1:, 0]).all()
    np.testing.assert_allclose(result.confidence[1:, 0], 0.0, atol=0.0)
    losses = result.metadata["holder_losses"]
    assert len(losses) == 1
    assert losses[0]["sensor_id"] == "S1"
    assert losses[0]["frame_index"] == 1


def test_periodic_immutable_reference_bounds_local_drift_and_rejects_large_corrections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    supports = np.asarray(
        (
            (34, 43),
            (40, 43),
            (46, 43),
            (34, 49),
            (46, 49),
            (34, 56),
            (40, 56),
            (46, 56),
        ),
        dtype=np.float32,
    )
    monkeypatch.setattr(
        klt_module,
        "support_points_for_edge",
        lambda *_args, **_kwargs: supports.copy(),
    )
    rng = np.random.default_rng(9961)
    image = rng.integers(0, 256, size=(100, 100, 3), dtype=np.uint8)
    frames = (
        _DecodedFrame(0, 0.0, image.copy()),
        _DecodedFrame(1, 1 / 30.0, image.copy()),
    )
    edges = (HolderEdge("S1", (40.0, 60.0), (40.0, 40.0), frame_index=0),)
    profile = HolderGeometryProfile("reference correction fixture", 20.0, sensor_ids=("S1",))
    local_drift = np.asarray((5.0, 0.0), dtype=np.float32)

    def run_tracker(
        *,
        reference_translation: tuple[float, float] | None,
        maximum_correction_px: float = 4.0,
    ) -> object:
        calls = 0
        reference_delta = (
            np.asarray(reference_translation, dtype=np.float32)
            if reference_translation is not None
            else np.zeros(2, dtype=np.float32)
        )

        def controlled_lk(
            _previous: np.ndarray,
            _current: np.ndarray,
            points: np.ndarray,
            _initial: np.ndarray | None,
            **_options: object,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            nonlocal calls
            values = np.asarray(points, dtype=np.float32).reshape(-1, 2)
            phase = calls % 4
            if phase == 0:
                output = values + local_drift
            elif phase == 1:
                output = values - local_drift
            elif phase == 2:
                output = values + reference_delta
            else:
                output = values - reference_delta
            calls += 1
            count = len(values)
            return (
                output.reshape(-1, 1, 2),
                np.ones((count, 1), dtype=np.uint8),
                np.zeros((count, 1), dtype=np.float32),
            )

        monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", controlled_lk)
        return KLTTracker(
            TrackingConfig(
                support_points_per_holder=len(supports),
                replenish_support_features=False,
                enable_reference_correction=reference_translation is not None,
                reference_correction_interval_frames=1,
                maximum_reference_correction_px=maximum_correction_px,
            )
        ).track(frames, edges, profile)

    local_only = run_tracker(reference_translation=None)
    np.testing.assert_allclose(
        local_only.endpoints_xy[1, 0],
        np.asarray(edges[0].endpoints_xy) + local_drift,
        atol=0.05,
    )

    corrected = run_tracker(reference_translation=(2.0, 0.0))
    np.testing.assert_allclose(
        corrected.endpoints_xy[1, 0],
        np.asarray(edges[0].endpoints_xy) + (2.0, 0.0),
        atol=0.05,
    )
    correction = corrected.metadata["reference_correction"]
    accepted_summary = correction["per_sensor"]["S1"]
    assert accepted_summary["attempts"] == 1
    assert accepted_summary["accepted"] == 1
    assert accepted_summary["rejected"] == 0
    assert accepted_summary["same_frame_rescues"] == 0
    assert correction["automatic_reacquisition_enabled"] is False
    assert correction["automatic_reacquisitions"] == 0

    rejected = run_tracker(reference_translation=(-7.0, 0.0))
    np.testing.assert_allclose(
        rejected.endpoints_xy[1, 0],
        np.asarray(edges[0].endpoints_xy) + local_drift,
        atol=0.05,
    )
    rejected_correction = rejected.metadata["reference_correction"]["per_sensor"]["S1"]
    assert rejected_correction["attempts"] == 1
    assert rejected_correction["accepted"] == 0
    assert rejected_correction["rejected"] == 1
    assert rejected_correction["same_frame_rescues"] == 0


def test_irregular_video_presentation_timestamps_are_preserved_without_fps_assumptions() -> None:
    frames, edges, profile = _synthetic_sequence()
    result = KLTTracker().track(frames, edges, profile)
    intervals = np.diff(result.timestamps_s)
    assert intervals.max() > intervals.min() * 1.9
    assert result.metadata["timestamp_evidence"] == ("decoded frame presentation timestamp",)


def test_s8_anchor_removes_global_camera_translation_without_constraining_holder_shape() -> None:
    frames, edges, profile = _synthetic_sequence()
    result = KLTTracker().track(frames, edges, profile)
    output = tracking_sensor_positions_mm(result, base_sensor_id="S8")
    np.testing.assert_allclose(output[:, result.sensor_index("S8")], 0.0, atol=0.0)
    np.testing.assert_allclose(output, np.repeat(output[:1], len(output), axis=0), atol=0.7)


def test_occluded_holder_remains_missing_without_interpolated_or_predicted_positions() -> None:
    frames, edges, profile = _synthetic_sequence(
        sensor_ids=("S1", "S8"), occluded_sensor="S1", occlusion_starts=3
    )
    result = KLTTracker().track(frames, edges, profile)
    holder = result.sensor_index("S1")
    assert result.valid[:3, holder].all()
    assert not result.valid[3:, holder].any()
    assert np.isnan(result.centers_xy[3:, holder]).all()
    assert np.isnan(result.endpoints_xy[3:, holder]).all()
    assert result.confidence[3:, holder].max() == 0.0
    assert any(loss["sensor_id"] == "S1" for loss in result.metadata["holder_losses"])
    assert any(flag.code == "holder_not_observed" for flag in assess_tracking_quality(result).flags)
    with pytest.raises(TypeError):
        result.metadata["holder_losses"][0]["reason"] = "invented retrospective correction"


def test_missing_base_invalidates_body_frame_instead_of_manufacturing_an_origin() -> None:
    frames, edges, profile = _synthetic_sequence(
        sensor_ids=("S1", "S8"), occluded_sensor="S8", occlusion_starts=3
    )
    result = KLTTracker().track(frames, edges, profile)
    output = tracking_sensor_positions_mm(result)
    assert np.isnan(output[3:]).all()


def test_one_hidden_endpoint_is_explicitly_marked_rigid_model_inferred(tmp_path: Path) -> None:
    frames, edges, profile = _synthetic_sequence(sensor_ids=("S1", "S8"))
    for index, frame in enumerate(frames):
        if index < 3:
            continue
        x = 72 + 2 * index
        y = 26 + index
        # Remove the upper holder corner while retaining lower endpoint and
        # textured support; the rigid holder pose remains conditionally visible.
        cv2.rectangle(frame.image_rgb, (x - 12, y - 10), (x + 18, y + 12), (0, 0, 0), -1)
    result = KLTTracker().track(frames, edges, profile)
    holder = result.sensor_index("S1")
    assert result.valid[:, holder].all()
    assert result.endpoint_observed is not None
    assert result.endpoint_observed[:3, holder].all()
    assert result.endpoint_observed[3:, holder, 0].all()
    assert not result.endpoint_observed[3:, holder, 1].any()
    assert np.isfinite(result.endpoints_xy[3:, holder, 1]).all()
    assert np.all(result.confidence[3:, holder] < result.confidence[2, holder])
    report = assess_tracking_quality(result)
    holder_summary = next(item for item in report.holders if item.sensor_id == "S1")
    base_summary = next(item for item in report.holders if item.sensor_id == "S8")
    assert holder_summary.observed_frames == 7
    assert holder_summary.fully_observed_edge_frames == 3
    assert holder_summary.partially_inferred_edge_frames == 4
    assert holder_summary.fully_observed_edge_fraction == pytest.approx(3 / 7)
    assert holder_summary.partially_inferred_edge_fraction == pytest.approx(4 / 7)
    assert holder_summary.endpoint_observability_available is True
    assert base_summary.partially_inferred_edge_frames == 0
    inferred_flags = [flag for flag in report.flags if flag.code == "holder_endpoint_inferred"]
    assert len(inferred_flags) == 4
    assert all(flag.sensor_id == "S1" and "upper" in flag.message for flag in inferred_flags)
    assert result.metadata["endpoint_observation"]["fully_observed_edge_frames_per_sensor"]["S1"] == 3
    assert result.metadata["endpoint_observation"]["partially_inferred_edge_frames_per_sensor"]["S1"] == 4

    exports = export_tracking_results(tmp_path, result, include_figures=False)
    with np.load(exports["arrays"]) as payload:
        np.testing.assert_array_equal(payload["endpoint_observed"], result.endpoint_observed)
    with exports["observations"].open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    inferred = next(
        row
        for row in rows
        if row["sensor_id"] == "S1" and row["frame_index"] == str(frames[3].index)
    )
    assert inferred["observed"] == "True"
    assert inferred["lower_endpoint_observed"] == "True"
    assert inferred["upper_endpoint_observed"] == "False"
    assert inferred["edge_observation_support"] == "partial_edge_model_inferred"
    directly_observed = next(
        row
        for row in rows
        if row["sensor_id"] == "S1" and row["frame_index"] == str(frames[0].index)
    )
    assert directly_observed["edge_observation_support"] == "fully_observed"
    provenance = json.loads(exports["provenance"].read_text(encoding="utf-8"))
    exported_observability = provenance["tracking_metadata"]["endpoint_observation"]
    assert exported_observability["fully_observed_edge_frames_per_sensor"]["S1"] == 3
    assert exported_observability["partially_inferred_edge_frames_per_sensor"]["S1"] == 4
    report_observability = provenance["holder_endpoint_observation_support"]
    assert report_observability["S1"]["fully_observed_edge_frames"] == 3
    assert report_observability["S1"]["partially_inferred_edge_frames"] == 4
    assert report_observability["S1"]["fully_observed_edge_fraction"] == pytest.approx(3 / 7)
    assert report_observability["S1"]["partially_inferred_edge_fraction"] == pytest.approx(4 / 7)
    assert report_observability["S8"]["partially_inferred_edge_frames"] == 0
    assert provenance["evidence"]["single_observed_endpoint_requires_explicit_rigid_model_inference"]


def test_manual_correction_splices_retracking_without_filling_prior_hidden_gap(tmp_path: Path) -> None:
    frames, initial_edges, profile = _synthetic_sequence(
        frame_count=10,
        sensor_ids=("S1", "S8"),
    )
    for index in (3, 4, 5):
        x = 72 + 2 * index
        y = 26 + index
        cv2.rectangle(frames[index].image_rgb, (x - 12, y - 12), (x + 28, y + 34), (0, 0, 0), -1)
    original = KLTTracker().track(frames, initial_edges, profile)
    missing = original.sensor_index("S1")
    assert not original.valid[3:, missing].any()

    correction_sample = 6
    correction_frame = frames[correction_sample]
    corrected_edges: list[HolderEdge] = []
    for holder_index, sensor_id in enumerate(profile.sensor_ids):
        x = 72 + 5 * (holder_index % 3) + 2 * correction_sample
        y = 26 + 31 * holder_index + correction_sample
        corrected_edges.append(
            HolderEdge(
                sensor_id,
                (x, y + 20),
                (x, y),
                frame_index=correction_frame.index,
            )
        )
    corrected = KLTTracker().track(frames[correction_sample:], corrected_edges, profile)
    assert corrected.valid[:, missing].all()
    merged = splice_tracking_results(
        original,
        corrected,
        correction_frame_index=correction_frame.index,
        correction_metadata={"sensor_id": "S1", "source": "investigator_reviewed"},
    )
    np.testing.assert_array_equal(merged.frame_indices, original.frame_indices)
    np.testing.assert_allclose(merged.timestamps_s, original.timestamps_s, atol=0.0)
    np.testing.assert_array_equal(merged.valid[:3, missing], True)
    np.testing.assert_array_equal(merged.valid[3:6, missing], False)
    assert np.isnan(merged.centers_xy[3:6, missing]).all()
    np.testing.assert_array_equal(merged.valid[6:, missing], True)
    np.testing.assert_array_equal(
        merged.endpoint_observed[6:, missing],
        corrected.endpoint_observed[:, missing],
    )
    segment = merged.metadata["manual_correction_segments"][0]
    assert segment["correction_frame_index"] == correction_frame.index
    assert segment["preserved_prefix_frame_count"] == 6
    assert segment["corrected_segment_frame_count"] == 4
    assert segment["hidden_gap_filling_applied"] is False
    assert segment["investigator_correction"]["sensor_id"] == "S1"
    assert merged.metadata["endpoint_observation"]["fully_observed_edge_frames_per_sensor"]["S1"] == 7
    base = merged.sensor_index("S8")
    fully_observed_base = merged.valid[:, base] & np.all(merged.endpoint_observed[:, base], axis=1)
    assert merged.metadata["endpoint_observation"]["fully_observed_edge_frames_per_sensor"]["S8"] == int(
        np.count_nonzero(fully_observed_base)
    )
    assert merged.metadata["endpoint_observation"]["partially_inferred_edge_frames_per_sensor"]["S1"] == 0
    with pytest.raises(TypeError):
        segment["investigator_correction"]["sensor_id"] = "S8"

    exports = export_tracking_results(tmp_path, merged, include_figures=False)
    with np.load(exports["arrays"]) as payload:
        assert np.isnan(payload["centers_xy_px"][3:6, missing]).all()
        np.testing.assert_array_equal(payload["valid"][6:, missing], True)
    metadata = json.loads(exports["provenance"].read_text(encoding="utf-8"))
    exported_segment = metadata["tracking_metadata"]["manual_correction_segments"][0]
    assert exported_segment["hidden_gap_filling_applied"] is False
    assert metadata["tracking_metadata"]["endpoint_observation"]["fully_observed_edge_frames_per_sensor"][
        "S1"
    ] == metadata["holder_endpoint_observation_support"]["S1"]["fully_observed_edge_frames"]
    with exports["observations"].open(newline="", encoding="utf-8") as stream:
        missing_row = next(
            row
            for row in csv.DictReader(stream)
            if row["sensor_id"] == "S1" and row["frame_index"] == str(frames[4].index)
        )
    assert missing_row["edge_observation_support"] == "unobserved"
    assert missing_row["lower_endpoint_observed"] == "False"
    assert missing_row["upper_endpoint_observed"] == "False"


def test_manual_correction_rejects_mismatched_frame_identity_profile_or_timestamps() -> None:
    frames, edges, profile = _synthetic_sequence(frame_count=4)
    previous = KLTTracker().track(frames, edges, profile)
    with pytest.raises(ValueError, match="reviewed correction frame"):
        splice_tracking_results(previous, previous, correction_frame_index=101)
    incorrect_ids = tuple(reversed(profile.sensor_ids))
    renamed_profile = HolderGeometryProfile("other known geometry", 20.0, sensor_ids=incorrect_ids)
    reversed_edges = tuple(reversed(edges))
    reordered = KLTTracker().track(frames, reversed_edges, renamed_profile)
    with pytest.raises(ValueError, match="holder identities/order"):
        splice_tracking_results(previous, reordered, correction_frame_index=100)
    shifted = KLTTracker().track(
        frames,
        edges,
        profile,
        timestamps_s=[frame.timestamp_s + 0.1 for frame in frames],
    )
    with pytest.raises(ValueError, match="presentation timestamps"):
        splice_tracking_results(previous, shifted, correction_frame_index=100)


def test_independent_holder_movement_is_not_forced_into_fixed_spacing_or_common_motion() -> None:
    profile = HolderGeometryProfile("known synthetic holder", 20.0, sensor_ids=("S1", "S8"))
    frames: list[_DecodedFrame] = []
    for index in range(7):
        image = np.zeros((220, 200, 3), dtype=np.uint8)
        moving_x = 45 + index * 3
        cv2.rectangle(image, (moving_x, 40), (moving_x + 15, 60), (255, 255, 255), 2)
        cv2.circle(image, (moving_x + 8, 51), 2, (190, 190, 190), -1)
        cv2.rectangle(image, (100, 140), (115, 160), (230, 230, 230), 2)
        cv2.circle(image, (108, 151), 2, (190, 190, 190), -1)
        frames.append(_DecodedFrame(index, index * 0.0317, image))
    edges = (
        HolderEdge("S1", (45, 60), (45, 40)),
        HolderEdge("S8", (100, 160), (100, 140)),
    )
    result = KLTTracker().track(frames, edges, profile)
    assert result.valid.all()
    metric = tracking_sensor_positions_mm(result)
    observed_change = metric[:, 0, 0] - metric[0, 0, 0]
    np.testing.assert_allclose(observed_change, np.arange(7) * 3.0, atol=0.5)
    np.testing.assert_allclose(metric[:, 1], 0.0, atol=0.0)


def test_endpoint_only_tracking_still_works_for_observable_holder_corners() -> None:
    frames, edges, profile = _synthetic_sequence(sensor_ids=("S1", "S8"))
    result = KLTTracker(TrackingConfig(support_points_per_holder=0)).track(frames, edges, profile)
    assert result.valid.all()
    assert result.support_point_count is not None
    assert result.support_point_count.max() == 0


def test_cancellation_returns_only_explicitly_observed_completed_frames() -> None:
    frames, edges, profile = _synthetic_sequence()
    callback_calls = 0

    def cancelled() -> bool:
        nonlocal callback_calls
        callback_calls += 1
        return callback_calls >= 3

    result = KLTTracker().track(frames, edges, profile, cancelled=cancelled)
    assert result.frame_count == 3
    assert result.metadata["cancelled"] is True


def test_progress_callbacks_support_two_and_one_argument_qt_styles() -> None:
    frames, edges, profile = _synthetic_sequence(frame_count=3)
    paired: list[tuple[int, int | None]] = []
    KLTTracker().track(frames, edges, profile, progress=lambda done, total: paired.append((done, total)))
    assert paired[-1] == (3, 3)
    single: list[int] = []
    KLTTracker().track(frames, edges, profile, progress=single.append)  # type: ignore[arg-type]
    assert single[-1] == 3


def test_dense_edge_refinement_is_explicitly_opt_in_and_provenance_recorded() -> None:
    frames, edges, profile = _synthetic_sequence(frame_count=3, sensor_ids=("S1", "S8"))
    result = KLTTracker().track(frames, edges, profile)
    refinement = result.metadata["edge_refinement"]
    assert refinement["enabled"] is False
    assert all(item["attempts"] == 0 for item in refinement["per_sensor"].values())


def test_raw_image_arrays_accept_explicit_frame_indices_and_presentation_timestamps() -> None:
    frames, edges, profile = _synthetic_sequence(frame_count=4)
    result = KLTTracker(profile).track(
        [frame.image_rgb for frame in frames],
        edges,
        frame_indices=[frame.index for frame in frames],
        timestamps_s=[frame.timestamp_s for frame in frames],
    )
    np.testing.assert_array_equal(result.frame_indices, (100, 101, 102, 103))
    assert result.metadata["timestamp_evidence"] == ("explicit frame presentation timestamps",)


def test_frame_index_without_pts_is_explicitly_labelled_not_calibrated_seconds() -> None:
    frames, edges, profile = _synthetic_sequence(frame_count=2)
    result = KLTTracker().track([frame.image_rgb for frame in frames], edges, profile)
    assert "must not be interpreted as calibrated seconds" in result.metadata["timestamp_evidence"][0]


def test_nonmonotonic_frame_timestamps_are_rejected() -> None:
    frames, edges, profile = _synthetic_sequence(frame_count=2)
    with pytest.raises(ValueError, match="timestamps cannot run backward"):
        KLTTracker().track(frames, edges, profile, timestamps_s=(1.0, 0.5))


def test_duplicate_frame_presentation_timestamps_are_rejected_before_comparison() -> None:
    frames, edges, profile = _synthetic_sequence(frame_count=2)
    with pytest.raises(ValueError, match="repeat.*strictly increasing"):
        KLTTracker().track(frames, edges, profile, timestamps_s=(1.0, 1.0))


def test_missing_holder_profile_never_manufactures_physical_dimensions() -> None:
    frames, edges, _ = _synthetic_sequence()
    with pytest.raises(ValueError, match="investigator-verified holder geometry"):
        KLTTracker().track(frames, edges)


def test_initial_annotations_must_belong_to_first_tracked_frame() -> None:
    frames, edges, profile = _synthetic_sequence()
    incorrect = tuple(
        HolderEdge(
            edge.sensor_id,
            edge.lower_xy,
            edge.upper_xy,
            frame_index=edge.frame_index - 1,
        )
        for edge in edges
    )
    with pytest.raises(ValueError, match="mapped on the first tracked frame"):
        KLTTracker().track(frames, incorrect, profile)


def test_backend_registry_exposes_three_opencv_and_nine_optional_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "CERVICAL_IMU_NEURAL_RUNTIME_ROOT",
        str(tmp_path / "intentionally-empty-runtime-root"),
    )
    options = list_backends()
    assert tuple(option.id for option in options) == (
        "klt",
        "advanced_klt",
        "offline_multipass_klt_ecc",
        "tapir",
        "bootstapir",
        "tapir_online",
        "bootstapir_online",
        "tapnext_base",
        "bootstapnext",
        "tapnext",
        "cotracker3",
        "spatialtrackerv2",
    )
    assert [option.id for option in available_backends()] == [
        "klt",
        "advanced_klt",
        "offline_multipass_klt_ecc",
    ]
    assert isinstance(get_backend("klt"), KLTTracker)
    assert get_backend("Advanced KLT").backend_id == "advanced_klt"
    assert get_backend("Offline Multipass KLT/ECC").backend_id == (
        "offline_multipass_klt_ecc"
    )
    unavailable = get_backend("TAPNext++")
    assert isinstance(unavailable, UnavailableTrackingBackend)
    with pytest.raises(RuntimeError, match="not operational"):
        frames, edges, profile = _synthetic_sequence()
        unavailable.track(frames, edges, profile)


def test_klt_to_comparison_and_scientific_export_complete_end_to_end(tmp_path: Path) -> None:
    frames, edges, profile = _synthetic_sequence()
    result = KLTTracker().track(frames, edges, profile)
    direct_positions = tracking_sensor_positions_mm(result)
    compared_positions = holder_relative_positions(result, profile)
    np.testing.assert_allclose(compared_positions, direct_positions, atol=0.0)
    video_angles = external_angle_from_positions(compared_positions, result.sensor_ids)
    assert np.isfinite(video_angles).all()
    angle_agreement = compare_angle_series(
        result.timestamps_s,
        video_angles + 3.0,
        result.timestamps_s,
        video_angles,
        video_visible=np.all(result.valid, axis=1),
    )
    assert angle_agreement.summary.rmse == pytest.approx(3.0)
    assert angle_agreement.summary.bias == pytest.approx(3.0)
    assert angle_agreement.summary.independent_accuracy is False
    displacements = per_sensor_displacement_series(result, profile)
    assert set(displacements) == set(result.sensor_ids)
    np.testing.assert_allclose(displacements["S8"], 0.0, atol=0.0)

    imu_positions = compared_positions.copy()
    imu_positions[:, 0, 0] += 2.0
    agreement = compare_sensor_trajectories(
        result.timestamps_s,
        imu_positions,
        result.timestamps_s,
        compared_positions,
        result.sensor_ids,
        video_visible=result.valid,
    )
    assert agreement.per_sensor["S1"].rmse == pytest.approx(2.0)
    assert np.isnan(agreement.per_sensor["S1"].bias)
    assert agreement.per_sensor_components["S1"]["x_anterior"].bias == pytest.approx(2.0)
    assert agreement.metadata["independent_ground_truth"] is False
    assert agreement.metadata["base_zero_is_structural"] is True

    video_holder_orientations = holder_relative_orientation_changes_deg(result)
    imu_tangent_orientations = video_holder_orientations.copy()
    imu_tangent_orientations[:, result.sensor_index("S1")] += 4.0
    orientation_agreement = compare_holder_orientation_series(
        result.timestamps_s,
        imu_tangent_orientations,
        result.timestamps_s,
        video_holder_orientations,
        result.sensor_ids,
        video_visible=result.valid,
    )
    assert orientation_agreement.per_sensor["S1"].bias == pytest.approx(4.0)
    assert orientation_agreement.per_sensor["S1"].independent_accuracy is False
    assert orientation_agreement.metadata["estimands_are_identical"] is False
    assert orientation_agreement.metadata["base_zero_is_structural"] is True

    annotation = HolderAnnotation(frame_index=frames[0].index, edges=edges)
    session_path = save_annotation_session(tmp_path / "holder_session.json", annotation, profile=profile)
    restored = load_annotation_session(session_path)
    assert restored["annotation"]["frame_index"] == frames[0].index
    assert restored["evidence"]["video_is_independent_ground_truth"] is False

    source_footage = tmp_path / "synthetic_source_identity.fixture"
    source_footage.write_bytes(b"independently retained scientific source-byte identity fixture")
    source_digest = file_sha256(source_footage)
    exports = export_tracking_results(
        tmp_path / "exports",
        result,
        comparison=angle_agreement,
        sensor_comparison=agreement,
        orientation_comparison=orientation_agreement,
        video_metadata={"source_path": str(source_footage)},
        source_video_sha256=source_digest,
        geometry_metadata={"source_video_sha256": source_digest},
        include_figures=True,
    )
    assert {
        "arrays",
        "observations",
        "provenance",
        "visibility_figure",
        "trajectory_figure",
        "angle_disagreement",
        "sensor_disagreement",
        "orientation_disagreement",
        "angle_disagreement_figure",
        "sensor_disagreement_figure",
        "orientation_disagreement_figure",
    }.issubset(exports)
    assert all(path.is_file() for path in exports.values())
    provenance = json.loads(exports["provenance"].read_text(encoding="utf-8"))
    assert provenance["source_video_sha256"] == source_digest
    assert provenance["video_metadata"]["source_path"] == str(source_footage)
    assert provenance["geometry_metadata"]["source_video_sha256"] == source_digest
    assert provenance["metric_positions_available"] is True
    assert provenance["evidence"]["video_is_independent_ground_truth"] is False
    assert provenance["evidence"]["s8_origin_zero_is_frame_definition"] is True
    assert provenance["comparison_summary"]["bias"] == pytest.approx(3.0)
    summaries = provenance["sensor_comparison_summary"]
    assert summaries["unsigned_vector_per_sensor"]["S1"]["bias"] is None
    assert summaries["signed_xy_components_per_sensor"]["S1"]["x_anterior"]["bias"] == pytest.approx(
        2.0
    )
    orientation_summaries = provenance["orientation_comparison_summary"]
    assert orientation_summaries["per_sensor"]["S1"]["bias"] == pytest.approx(4.0)
    assert orientation_summaries["scope"]["estimands_are_identical"] is False
    assert orientation_summaries["scope"]["independent_ground_truth"] is False
    assert orientation_summaries["scope"]["base_zero_is_structural"] is True
    assert orientation_summaries["scope"]["imu_estimand"] != orientation_summaries["scope"][
        "video_estimand"
    ]
    for kind, source in exports.items():
        if kind != "provenance":
            assert provenance["files"][source.name] == file_sha256(source)
    with np.load(exports["arrays"]) as payload:
        np.testing.assert_allclose(payload["s8_relative_positions_mm"], direct_positions, atol=0.0)
        np.testing.assert_array_equal(payload["endpoint_observed"], result.endpoint_observed)
        np.testing.assert_array_equal(payload["support_point_count"], result.support_point_count)
        np.testing.assert_allclose(
            payload["forward_backward_error_px"],
            result.forward_backward_error_px,
            equal_nan=True,
        )
        np.testing.assert_allclose(payload["edge_length_ratio"], result.edge_length_ratio)
    with exports["observations"].open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames is not None
        assert {
            "lower_endpoint_observed",
            "upper_endpoint_observed",
            "edge_observation_support",
            "forward_backward_error_px",
            "support_point_count",
            "edge_length_ratio",
        }.issubset(reader.fieldnames)
        first_row = next(reader)
        assert first_row["lower_endpoint_observed"] == "True"
        assert first_row["upper_endpoint_observed"] == "True"
        assert first_row["edge_observation_support"] == "fully_observed"
    with exports["angle_disagreement"].open(newline="", encoding="utf-8") as stream:
        angle_row = next(csv.DictReader(stream))
        assert float(angle_row["signed_imu_minus_video_deg"]) == pytest.approx(3.0)
        assert angle_row["matched_visible"] == "True"
    with exports["sensor_disagreement"].open(newline="", encoding="utf-8") as stream:
        sensor_rows = list(csv.DictReader(stream))
    tip_row = next(row for row in sensor_rows if row["sensor_id"] == "S1")
    base_row = next(row for row in sensor_rows if row["sensor_id"] == "S8")
    assert float(tip_row["signed_x_disagreement_mm"]) == pytest.approx(2.0)
    assert float(tip_row["euclidean_disagreement_mm"]) == pytest.approx(2.0)
    assert tip_row["structural_base_zero"] == "False"
    assert base_row["structural_base_zero"] == "True"
    with exports["orientation_disagreement"].open(newline="", encoding="utf-8") as stream:
        orientation_rows = list(csv.DictReader(stream))
    tip_orientation = next(row for row in orientation_rows if row["sensor_id"] == "S1")
    base_orientation = next(row for row in orientation_rows if row["sensor_id"] == "S8")
    assert float(tip_orientation["signed_rotation_proxy_disagreement_deg"]) == pytest.approx(4.0)
    assert tip_orientation["physical_estimands_are_identical"] == "False"
    assert tip_orientation["structural_base_zero"] == "False"
    assert base_orientation["structural_base_zero"] == "True"


@pytest.mark.parametrize("mismatch", ("reviewed_source", "applied_geometry"))
def test_tracking_export_rejects_changed_source_or_different_geometry_footage(
    tmp_path: Path,
    mismatch: str,
) -> None:
    frames, edges, profile = _synthetic_sequence(sensor_ids=("S1", "S8"))
    result = KLTTracker().track(frames, edges, profile)
    source = tmp_path / "source_identity.fixture"
    source.write_bytes(b"retained reviewed recording source fixture")
    source_digest = file_sha256(source)
    incorrect_digest = "0" * 64
    kwargs = {
        "video_metadata": {"source_path": str(source)},
        "source_video_sha256": (
            incorrect_digest if mismatch == "reviewed_source" else source_digest
        ),
        "geometry_metadata": {
            "source_video_sha256": (
                incorrect_digest if mismatch == "applied_geometry" else source_digest
            )
        },
        "include_figures": False,
    }
    message = "reviewed tracking footage" if mismatch == "reviewed_source" else "different video sources"
    with pytest.raises(ValueError, match=message):
        export_tracking_results(tmp_path / mismatch, result, **kwargs)


def test_tracking_export_never_accepts_unverifiable_source_digest_as_observed_identity(
    tmp_path: Path,
) -> None:
    frames, edges, profile = _synthetic_sequence(sensor_ids=("S1", "S8"))
    result = KLTTracker().track(frames, edges, profile)
    with pytest.raises(ValueError, match="source|video|verif"):
        export_tracking_results(
            tmp_path / "unverifiable_source",
            result,
            source_video_sha256="1" * 64,
            include_figures=False,
        )


def test_actual_e1_video_tracks_generic_features_without_claiming_holder_identity() -> None:
    """Decode retained footage and exercise KLT on explicitly nonanatomical probes."""

    video_path = Path(__file__).resolve().parents[2] / "measurments" / "video" / "E1.MOV"
    if not video_path.is_file():
        pytest.skip("retained local E1 video corpus is not available")
    with VideoReader(video_path) as reader:
        assert reader.metadata.rotation_deg == 180
        frames = list(reader.iter_frames(start=50, stop=66))
        assert len(frames) == 16
        gray = cv2.cvtColor(frames[0].image_rgb, cv2.COLOR_RGB2GRAY)
        features = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=120,
            qualityLevel=0.08,
            minDistance=14,
            blockSize=5,
        )
        assert features is not None
        points = features.reshape(-1, 2)
        candidates = [
            (first, second)
            for first in range(min(45, len(points)))
            for second in range(first + 1, min(45, len(points)))
            if 18 < np.linalg.norm(points[first] - points[second]) < 48
        ]
        assert candidates
        first_pair = candidates[0]
        first_midpoint = np.mean(points[list(first_pair)], axis=0)
        second_pair = next(
            pair
            for pair in candidates
            if set(pair).isdisjoint(first_pair)
            and np.linalg.norm(np.mean(points[list(pair)], axis=0) - first_midpoint) > 40
        )
        edges = tuple(
            HolderEdge(
                sensor_id=f"P{index + 1}",
                lower_xy=tuple(points[pair[0]]),
                upper_xy=tuple(points[pair[1]]),
                frame_index=frames[0].index,
            )
            for index, pair in enumerate((first_pair, second_pair))
        )
        diagnostic_profile = HolderGeometryProfile(
            name="synthetic optical-flow smoke geometry: NOT a real holder dimension",
            edge_height_mm=20.0,
            sensor_ids=("P1", "P2"),
        )
        result = KLTTracker().track(frames, edges, diagnostic_profile)
        assert result.valid.all()
        np.testing.assert_allclose(
            result.timestamps_s,
            np.asarray([frame.timestamp_s for frame in frames]),
            atol=0.0,
        )
        assert result.metadata["independent_ground_truth"] is False


def test_e1_frame_212_to_222_reports_investigator_annotation_disagreement(
    record_property: Callable[[str, object], None],
) -> None:
    """Retained-data diagnostic, explicitly not an independent-accuracy test."""

    app_root = Path(__file__).resolve().parents[1]
    video_path = app_root.parent / "measurments" / "video" / "E1.mp4"
    session_path = app_root / "artifacts" / "E1_holder_annotation_1.json"
    if not video_path.is_file() or not session_path.is_file():
        pytest.skip("retained E1 video and paired 212/222 annotation session are required")
    session = json.loads(session_path.read_text(encoding="utf-8"))
    annotation = session["annotation"]
    if annotation.get("reference_frame_index") != 212:
        pytest.skip("retained annotation no longer declares frame 212 as its reference")
    expected_digest = annotation.get("source_video_sha256")
    if expected_digest and file_sha256(video_path) != expected_digest:
        pytest.skip("retained E1 annotation belongs to different source-video bytes")

    profile_payload = session["holder_profile"]
    profile = HolderGeometryProfile(
        name=profile_payload["name"],
        edge_height_mm=profile_payload["edge_height_mm"],
        center_offset_parallel_mm=profile_payload["center_offset_parallel_mm"],
        center_offset_normal_mm=profile_payload["center_offset_normal_mm"],
        holder_pitch_mm=profile_payload["holder_pitch_mm"],
        facing_sign=profile_payload["facing_sign"],
        sensor_ids=tuple(profile_payload["sensor_ids"]),
    )
    initial_payload = annotation["holder_edges"]
    initial_edges = tuple(
        HolderEdge(
            sensor_id,
            tuple(initial_payload[sensor_id]["lower_xy"]),
            tuple(initial_payload[sensor_id]["upper_xy"]),
            frame_index=212,
            visible=initial_payload[sensor_id]["visible"],
        )
        for sensor_id in profile.sensor_ids
    )
    target_payload = {
        item["sensor_id"]: item
        for item in session["manual_corrections"]
        if item["frame_index"] == 222 and item["visible"]
    }
    if not set(profile.sensor_ids).issubset(target_payload):
        pytest.skip("retained session lacks a complete visible frame-222 review")

    with VideoReader(video_path) as reader:
        frames = list(reader.iter_frames(start=212, stop=223))
    assert frames[0].index == 212 and frames[-1].index == 222
    result = KLTTracker().track(frames, initial_edges, profile)
    assert result.frame_indices[-1] == 222

    midpoint_errors: dict[str, float] = {}
    circular_angle_errors: dict[str, float] = {}
    for sensor_id in profile.sensor_ids:
        holder_index = result.sensor_index(sensor_id)
        if not result.valid[-1, holder_index]:
            assert np.isnan(result.endpoints_xy[-1, holder_index]).all()
            continue
        predicted = result.endpoints_xy[-1, holder_index]
        target = np.asarray(
            (
                target_payload[sensor_id]["lower_xy"],
                target_payload[sensor_id]["upper_xy"],
            ),
            dtype=np.float64,
        )
        midpoint_errors[sensor_id] = float(
            np.linalg.norm(np.mean(predicted, axis=0) - np.mean(target, axis=0))
        )
        predicted_angle = np.arctan2(*(predicted[1] - predicted[0])[::-1])
        target_angle = np.arctan2(*(target[1] - target[0])[::-1])
        circular_angle_errors[sensor_id] = float(
            np.rad2deg(abs(np.angle(np.exp(1j * (predicted_angle - target_angle)))))
        )

    # Availability remains secondary to false-valid avoidance, but at least one
    # reviewed holder must remain measurable for this diagnostic to be useful.
    assert midpoint_errors
    assert np.isfinite(tuple(midpoint_errors.values())).all()
    assert np.isfinite(tuple(circular_angle_errors.values())).all()
    assert all(0.0 <= value <= 180.0 for value in circular_angle_errors.values())
    record_property("e1_212_to_222_valid_sensor_ids", tuple(midpoint_errors))
    record_property("e1_212_to_222_midpoint_error_px", json.dumps(midpoint_errors, sort_keys=True))
    record_property(
        "e1_212_to_222_circular_angle_error_deg",
        json.dumps(circular_angle_errors, sort_keys=True),
    )
    record_property(
        "e1_212_to_222_interpretation",
        "investigator-annotation disagreement in low-resolution 2-D proxy; not accuracy",
    )


@pytest.mark.parametrize(
    "options",
    (
        {"window_size_px": 10},
        {"minimum_observed_endpoints": 0},
        {"minimum_valid_points": 1},
        {"maximum_forward_backward_px": 0.0},
        {"minimum_edge_length_ratio": 2.0, "maximum_edge_length_ratio": 1.0},
    ),
)
def test_tracking_threshold_configuration_rejects_unobservable_settings(options: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TrackingConfig(**options)  # type: ignore[arg-type]
