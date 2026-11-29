"""Scientific invariants for investigator-documented rigid-holder observations."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from cervical_imu_lab.video.edge_detection import (
    fit_edge_line,
    snap_holder_edge,
    support_points_for_edge,
)
from cervical_imu_lab.video.holder_profiles import (
    profile_from_dict,
    profile_sha256,
    profile_to_dict,
)
from cervical_imu_lab.video.models import (
    HolderAnnotation,
    HolderEdge,
    HolderGeometryProfile,
    TrackingResult,
)
from cervical_imu_lab.video.quality import (
    assess_tracking_quality,
    holder_orientation_uncertainty_rad,
    pitch_consistency_report,
    sensing_center_rotation_uncertainty_mm,
)
from cervical_imu_lab.video.rigid_holder import (
    adjacent_spacing_mm,
    edge_to_pose,
    sensor_centers_mm,
    tracking_holder_orientations_rad,
    tracking_sensor_positions_mm,
)
from cervical_imu_lab.video.scale_estimation import estimate_holder_scale
from cervical_imu_lab.video.transforms import (
    ImageTransform,
    body_relative_positions,
    physiological_image_positions,
)
from cervical_imu_lab.video.uncertainty import (
    HolderUncertaintyBudget,
    estimate_holder_pose_uncertainty,
    monte_carlo_holder_center,
)


def _profile(**overrides: object) -> HolderGeometryProfile:
    payload: dict[str, object] = {
        "name": "measured physical research holder",
        "edge_height_mm": 20.0,
        "center_offset_parallel_mm": 2.0,
        "center_offset_normal_mm": 4.0,
    }
    payload.update(overrides)
    return HolderGeometryProfile(**payload)  # type: ignore[arg-type]


def _edge(sensor_id: str, x: float, lower_y: float, length: float = 20.0) -> HolderEdge:
    return HolderEdge(sensor_id, (x, lower_y), (x, lower_y - length))


@pytest.mark.parametrize("invalid", (0.0, -1.0, float("nan"), float("inf")))
def test_holder_height_requires_real_positive_investigator_measurement(invalid: float) -> None:
    with pytest.raises(ValueError, match="rear-edge height"):
        _profile(edge_height_mm=invalid)


def test_holder_profile_round_trip_hash_and_explicit_physical_provenance() -> None:
    original = _profile(holder_pitch_mm=24.0, facing_sign=-1)
    payload = profile_to_dict(original)
    recovered = profile_from_dict(payload)
    assert recovered == original
    assert payload["units"] == "mm"
    assert "investigator" in payload["scale_evidence"]
    assert profile_sha256(recovered) == profile_sha256(original)
    assert profile_sha256(_profile(holder_pitch_mm=24.0)) != profile_sha256(original)


def test_rear_edge_center_uses_documented_parallel_and_normal_offsets() -> None:
    edge = _edge("S1", 30.0, 60.0)
    pose = edge_to_pose(edge, _profile())
    # lower->upper image tangent is (0,-1); left normal is (+1,0).
    np.testing.assert_allclose(pose.center_xy, (34.0, 48.0))
    assert pose.edge_length_px == pytest.approx(20.0)
    assert pose.scale_mm_per_px == pytest.approx(1.0)
    assert pose.orientation_rad == pytest.approx(-np.pi / 2)


def test_holder_facing_sign_changes_only_known_normal_offset() -> None:
    edge = _edge("S1", 30.0, 60.0)
    positive = edge_to_pose(edge, _profile(facing_sign=1))
    negative = edge_to_pose(edge, _profile(facing_sign=-1))
    np.testing.assert_allclose(positive.center_xy, (34.0, 48.0))
    np.testing.assert_allclose(negative.center_xy, (26.0, 48.0))


def test_rear_edge_scale_correctly_converts_physical_center_offsets() -> None:
    edge = _edge("S1", 30.0, 70.0, length=40.0)
    pose = edge_to_pose(edge, _profile())
    np.testing.assert_allclose(pose.center_xy, (38.0, 46.0))
    assert pose.scale_mm_per_px == pytest.approx(0.5)


def test_metric_geometry_anchors_s8_and_sets_positive_y_cranial() -> None:
    edges = (_edge("S1", 25, 80), _edge("S8", 20, 120))
    centres = sensor_centers_mm(edges, _profile())
    np.testing.assert_allclose(centres["S8"], (0.0, 0.0), atol=0.0)
    np.testing.assert_allclose(centres["S1"], (5.0, 40.0))


def test_metric_geometry_accepts_annotation_and_camera_direction() -> None:
    edges = (_edge("S1", 25, 80), _edge("S8", 20, 120))
    annotation = HolderAnnotation(frame_index=0, edges=edges, source_video="E1.mp4")
    positive = sensor_centers_mm(annotation, _profile(), x_sign=1)
    mirrored = sensor_centers_mm(annotation, _profile(), x_sign=-1)
    np.testing.assert_allclose(mirrored["S1"], (-positive["S1"][0], positive["S1"][1]))


def test_known_holder_pitch_is_not_silently_enforced_as_center_distance() -> None:
    profile = _profile(holder_pitch_mm=24.0)
    edges = (_edge("S1", 25, 96), _edge("S8", 20, 120))
    centres = sensor_centers_mm(edges, profile)
    observed = adjacent_spacing_mm(centres, ("S1", "S8"))
    assert observed[0] == pytest.approx(np.hypot(5.0, 24.0))
    assert observed[0] != pytest.approx(profile.holder_pitch_mm)


def test_holder_pitch_audits_vertical_and_horizontal_spacing_without_changing_geometry() -> None:
    profile = _profile(holder_pitch_mm=24.0, sensor_ids=("S1", "S2", "S8"))
    positions = {
        "S1": np.asarray((9.0, 48.0)),
        "S2": np.asarray((4.0, 24.0)),
        "S8": np.asarray((0.0, 0.0)),
    }
    originals = {sensor: value.copy() for sensor, value in positions.items()}
    report = pitch_consistency_report(positions, profile)
    assert report.available is True
    assert report.spacing_enforced is False
    assert report.mechanically_connected_chain_assumed is False
    assert report.sensor_order == ("S1", "S2", "S8")
    assert len(report.pairs) == 2
    assert report.pairs[0].horizontal_delta_mm == pytest.approx(-5.0)
    assert report.pairs[0].cranial_delta_mm == pytest.approx(-24.0)
    assert report.pairs[0].absolute_vertical_spacing_mm == pytest.approx(24.0)
    assert report.pairs[0].euclidean_spacing_mm == pytest.approx(np.hypot(5.0, 24.0))
    assert report.pairs[0].vertical_pitch_residual_mm == pytest.approx(0.0)
    assert report.rms_vertical_pitch_residual_mm == pytest.approx(0.0)
    for sensor in positions:
        np.testing.assert_array_equal(positions[sensor], originals[sensor])


def test_unspecified_holder_pitch_remains_unavailable_without_fabricated_nominal_value() -> None:
    profile = _profile(sensor_ids=("S1", "S8"))
    report = pitch_consistency_report({"S1": (5.0, 24.0), "S8": (0.0, 0.0)}, profile)
    assert report.available is False
    assert report.nominal_vertical_pitch_mm is None
    assert report.rms_vertical_pitch_residual_mm is None
    assert report.pairs[0].nominal_vertical_pitch_mm is None
    assert report.pairs[0].vertical_pitch_residual_mm is None
    assert report.pairs[0].euclidean_spacing_mm == pytest.approx(np.hypot(5.0, 24.0))


def test_missing_intermediate_holder_never_becomes_a_false_adjacent_pitch_pair() -> None:
    profile = _profile(holder_pitch_mm=24.0, sensor_ids=("S1", "S2", "S8"))
    report = pitch_consistency_report({"S1": (5.0, 48.0), "S8": (0.0, 0.0)}, profile)
    assert report.available is False
    assert report.pairs == ()
    assert report.nominal_vertical_pitch_mm == pytest.approx(24.0)


def test_scale_median_rejects_gross_projected_edge_outlier() -> None:
    edges = (
        _edge("S1", 20, 40, 20),
        _edge("S2", 24, 65, 20),
        _edge("S3", 27, 90, 20),
        _edge("S8", 30, 130, 5),
    )
    estimate = estimate_holder_scale(edges, _profile())
    assert estimate.mm_per_px == pytest.approx(1.0)
    assert estimate.outlier_sensor_ids == ("S8",)
    assert estimate.camera_calibrated is False


def test_scale_uses_median_of_individual_physical_scales_not_inverse_median_length() -> None:
    edges = (_edge("S1", 10, 40, 10), _edge("S8", 12, 80, 20))
    estimate = estimate_holder_scale(edges, _profile(), maximum_modified_z=10.0)
    assert estimate.mm_per_px == pytest.approx(1.5)
    assert estimate.mm_per_px != pytest.approx(20 / np.median((10, 20)))


@pytest.mark.parametrize(
    "edges",
    (
        (_edge("S8", 10, 40, 20),),
        (_edge("S1", 10, 40, 20), _edge("S8", 15, 80, 20)),
    ),
)
def test_zero_holder_scale_scatter_is_not_zero_total_measurement_uncertainty(
    edges: tuple[HolderEdge, ...],
) -> None:
    estimate = estimate_holder_scale(edges, _profile())
    assert estimate.standard_uncertainty_mm_per_px == pytest.approx(0.0)
    assert estimate.uncertainty_kind == "between_holder_scatter_only"
    assert estimate.uncertainty_complete is False
    assert "endpoint digitization" in estimate.unmodeled_uncertainty_sources
    assert "physical holder dimension tolerance" in estimate.unmodeled_uncertainty_sources


@pytest.mark.parametrize("rotation", (0, 90, 180, 270))
def test_encoded_image_rotation_matches_numpy_pixel_dot(rotation: int) -> None:
    image = np.zeros((7, 11), dtype=np.uint8)
    image[2, 8] = 255
    upright = np.rot90(image, k=rotation // 90)
    actual_y, actual_x = np.argwhere(upright == 255)[0]
    transform = ImageTransform(raw_width=11, raw_height=7, rotation_degrees=rotation)
    mapped = transform.raw_to_upright((8, 2))
    np.testing.assert_array_equal(mapped, (actual_x, actual_y))
    np.testing.assert_array_equal(transform.upright_to_raw(mapped), (8, 2))
    assert transform.upright_size == (upright.shape[1], upright.shape[0])


def test_image_crop_and_raw_coordinates_round_trip_exactly() -> None:
    transform = ImageTransform(11, 7, rotation_degrees=90, crop_xywh=(1, 2, 5, 7))
    raw = np.asarray(((8.5, 2.25), (6.0, 4.0)))
    np.testing.assert_allclose(transform.crop_to_raw(transform.raw_to_crop(raw)), raw)


def test_physio_anchor_does_not_fabricate_zero_when_base_is_missing() -> None:
    points = np.asarray(
        (
            ((10.0, 30.0), (5.0, 50.0)),
            ((11.0, 31.0), (np.nan, np.nan)),
        )
    )
    output = physiological_image_positions(points, base_index=1)
    np.testing.assert_allclose(output[0, 1], (0.0, 0.0))
    assert np.isnan(output[1]).all()


def _rotating_tracking_result(*, missing_base_frame: int | None = None) -> TrackingResult:
    profile = _profile(center_offset_parallel_mm=0.0, center_offset_normal_mm=0.0)
    angles = np.asarray((0.0, 0.15, -0.2, 0.5))
    sensor_ids = ("S1", "S8")
    initial_offsets = np.asarray(((10.0, -45.0), (0.0, 0.0)))
    base = np.asarray((120.0, 150.0))
    centers = np.empty((len(angles), 2, 2))
    endpoints = np.empty((len(angles), 2, 2, 2))
    holder_angles = np.empty((len(angles), 2))
    for frame, angle in enumerate(angles):
        rotation = np.asarray(((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))))
        center_shift = np.asarray((3.0 * frame, -2.0 * frame))
        centers[frame] = base + center_shift + initial_offsets @ rotation.T
        downward_edge = np.asarray((0.0, 10.0)) @ rotation.T
        endpoints[frame, :, 0] = centers[frame] + downward_edge
        endpoints[frame, :, 1] = centers[frame] - downward_edge
        holder_angles[frame] = -np.pi / 2 + angle
    valid = np.ones((len(angles), 2), dtype=bool)
    if missing_base_frame is not None:
        valid[missing_base_frame, 1] = False
        centers[missing_base_frame, 1] = np.nan
        endpoints[missing_base_frame, 1] = np.nan
        holder_angles[missing_base_frame, 1] = np.nan
    return TrackingResult(
        backend_id="synthetic",
        sensor_ids=sensor_ids,
        frame_indices=np.arange(len(angles)),
        timestamps_s=np.asarray((0.0, 0.0317, 0.0950, 0.1267)),
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=holder_angles,
        confidence=valid.astype(float),
        valid=valid,
        profile=profile,
        forward_backward_error_px=np.zeros_like(holder_angles),
        edge_length_ratio=np.ones_like(holder_angles),
    )


@pytest.mark.parametrize("x_sign", (-1, 1))
def test_s8_body_relative_frame_removes_rigid_motion_for_both_camera_directions(x_sign: int) -> None:
    result = _rotating_tracking_result()
    output = tracking_sensor_positions_mm(result, x_sign=x_sign)
    np.testing.assert_allclose(output, np.repeat(output[:1], len(output), axis=0), atol=1e-10)
    np.testing.assert_allclose(output[:, 1], 0.0, atol=0.0)


@pytest.mark.parametrize("x_sign", (-1, 1))
def test_s8_relative_holder_orientations_remove_only_base_angle_change(x_sign: int) -> None:
    result = _rotating_tracking_result()
    relative = tracking_holder_orientations_rad(result, x_sign=x_sign)
    np.testing.assert_allclose(relative, np.repeat(relative[:1], len(relative), axis=0), atol=1e-12)


def test_missing_s8_makes_entire_body_frame_missing() -> None:
    result = _rotating_tracking_result(missing_base_frame=2)
    output = tracking_sensor_positions_mm(result)
    assert np.isnan(output[2]).all()
    np.testing.assert_allclose(output[[0, 1, 3], 1], 0.0)


def test_body_relative_transform_preserves_all_inter_holder_distances() -> None:
    result = _rotating_tracking_result()
    raw_distance = np.linalg.norm(result.centers_xy[:, 0] - result.centers_xy[:, 1], axis=1)
    output = tracking_sensor_positions_mm(result)
    output_distance = np.linalg.norm(output[:, 0] - output[:, 1], axis=1)
    np.testing.assert_allclose(output_distance, raw_distance, atol=1e-10)


def test_tracking_arrays_are_read_only_and_invalid_values_cannot_be_presented_as_edges() -> None:
    result = _rotating_tracking_result(missing_base_frame=2)
    assert result.centers_xy.flags.writeable is False
    with pytest.raises(ValueError):
        result.centers_xy[0, 0, 0] = 1.0
    assert tuple(edge.sensor_id for edge in result.edges_at(2)) == ("S1",)


def test_tracking_result_rejects_centers_or_angles_not_derived_from_declared_rigid_edge() -> None:
    result = _rotating_tracking_result()
    corrupt_centers = result.centers_xy.copy()
    corrupt_centers[0, 0, 0] += 1.0
    with pytest.raises(ValueError, match="centres must be derived"):
        replace(result, centers_xy=corrupt_centers)
    corrupt_angles = result.orientation_rad.copy()
    corrupt_angles[0, 0] += 0.01
    with pytest.raises(ValueError, match="orientations must match"):
        replace(result, orientation_rad=corrupt_angles)


def test_orientation_and_offset_uncertainty_use_dimensionally_valid_equations() -> None:
    angle_uncertainty = holder_orientation_uncertainty_rad(20.0, 1.0)
    assert angle_uncertainty == pytest.approx(np.sqrt(2) / 20)
    assert np.rad2deg(angle_uncertainty) == pytest.approx(4.0514, abs=0.001)
    assert sensing_center_rotation_uncertainty_mm(6.0, angle_uncertainty) == pytest.approx(
        6 * np.sqrt(2) / 20
    )


def test_holder_dimension_tolerance_propagates_to_nonzero_sensing_center_offset() -> None:
    budget = HolderUncertaintyBudget(endpoint_sigma_px=0.0, edge_height_sigma_mm=2.0)
    analytic = estimate_holder_pose_uncertainty(
        edge_length_px=20.0,
        edge_height_mm=20.0,
        center_offset_normal_mm=10.0,
        budget=budget,
    )
    assert analytic.offset_dimension_sigma_mm == pytest.approx(1.0)
    assert analytic.center_sigma_mm == pytest.approx(1.0)
    assert analytic.scale_sigma_mm_per_px == pytest.approx(0.1)
    simulation = monte_carlo_holder_center(
        (0.0, 20.0),
        (0.0, 0.0),
        edge_height_mm=20.0,
        center_offset_normal_mm=10.0,
        budget=budget,
        samples=12_000,
        seed=71,
    )
    principal_center_sigma_px = float(np.sqrt(np.max(np.linalg.eigvalsh(simulation["covariance_px2"]))))
    assert principal_center_sigma_px == pytest.approx(analytic.center_sigma_mm, abs=0.08)


def test_holder_dimension_tolerance_does_not_move_a_zero_offset_center() -> None:
    estimate = estimate_holder_pose_uncertainty(
        edge_length_px=20.0,
        edge_height_mm=20.0,
        budget=HolderUncertaintyBudget(endpoint_sigma_px=0.0, edge_height_sigma_mm=2.0),
    )
    assert estimate.offset_dimension_sigma_mm == pytest.approx(0.0)
    assert estimate.center_sigma_mm == pytest.approx(0.0)
    assert estimate.scale_sigma_mm_per_px == pytest.approx(0.1)


@pytest.mark.parametrize(
    ("lower", "upper"),
    (((20.0, 0.0), (0.0, 0.0)), ((-20.0, 0.0), (0.0, 0.0))),
)
def test_monte_carlo_orientation_uncertainty_is_invariant_to_angular_branch_cut(
    lower: tuple[float, float],
    upper: tuple[float, float],
) -> None:
    result = monte_carlo_holder_center(
        lower,
        upper,
        edge_height_mm=20.0,
        budget=HolderUncertaintyBudget(endpoint_sigma_px=0.3),
        samples=4_000,
        seed=37,
    )
    assert result["orientation_sigma_deg"] == pytest.approx(
        np.rad2deg(np.sqrt(2.0) * 0.3 / 20.0),
        abs=0.08,
    )
    assert result["orientation_identifiable"] is True
    assert result["orientation_resultant_length"] > 0.99
    assert "circular" in result["orientation_sigma_method"]


def test_monte_carlo_does_not_unwrap_unordered_noisy_orientation_samples() -> None:
    result = monte_carlo_holder_center(
        (20.0, 0.0),
        (0.0, 0.0),
        edge_height_mm=20.0,
        budget=HolderUncertaintyBudget(endpoint_sigma_px=8.0),
        samples=2_000,
        seed=9,
    )
    # Formerly np.unwrap on random-order draws fabricated a 570-degree random
    # walk; a single poorly observed edge instead has finite circular spread.
    assert 20.0 < result["orientation_sigma_deg"] < 90.0
    assert result["orientation_identifiable"] is True


def test_robust_line_fit_downweights_visible_outliers() -> None:
    points = np.asarray(((20, 10), (20, 15), (20, 20), (20, 25), (20, 30), (40, 22)))
    fit = fit_edge_line(points)
    assert abs(fit.direction_xy[1]) > 0.98
    assert fit.median_residual_px < 0.6
    assert fit.inlier_count >= 5


def test_manual_edge_snap_preserves_lower_upper_identity() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.line(image, (40, 25), (40, 75), (255, 255, 255), 2)
    result = snap_holder_edge(image, (43, 74), (43, 26), return_result=True)
    assert result.matched
    assert result.lower_xy[1] > result.upper_xy[1]
    assert result.lower_xy[0] == pytest.approx(40.0, abs=2.5)
    assert result.support_count > 0


def test_support_feature_detection_prefers_observable_corners() -> None:
    image = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(image, (35, 30), (50, 70), 255, 2)
    edge = HolderEdge("S1", (35, 70), (35, 30))
    support = support_points_for_edge(image, edge)
    assert support.ndim == 2 and support.shape[1] == 2
    assert len(support) >= 2


def test_quality_flags_hidden_base_and_does_not_claim_ground_truth() -> None:
    result = _rotating_tracking_result(missing_base_frame=2)
    report = assess_tracking_quality(result)
    assert report.independent_ground_truth is False
    assert report.camera_calibrated is False
    assert any(flag.code == "holder_not_observed" and flag.sensor_id == "S8" for flag in report.flags)


def test_quality_never_assumes_endpoint_observation_for_legacy_unlabelled_results() -> None:
    result = _rotating_tracking_result()
    assert result.endpoint_observed is None
    report = assess_tracking_quality(result)
    summary = next(item for item in report.holders if item.sensor_id == "S1")
    assert summary.observed_frames == result.frame_count
    assert summary.endpoint_observability_available is False
    assert summary.fully_observed_edge_frames is None
    assert summary.partially_inferred_edge_frames is None
    assert not any(flag.code == "holder_endpoint_inferred" for flag in report.flags)


def test_body_frame_rejects_unobservable_all_missing_base() -> None:
    with pytest.raises(ValueError, match="valid base orientation"):
        body_relative_positions(np.zeros((2, 2, 2)), 1, (np.nan, np.nan))
