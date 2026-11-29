from dataclasses import replace

import numpy as np
import pytest
from test_video_model3d_sidecar import _asset, _registration, _timeline_kwargs, _tracking

from cervical_imu_lab.video.model3d import (
    AnalyticalHolderSpec,
    Model3DDiagnosticBundle,
    Planar25DConfiguration,
    build_analytical_holder_mesh,
    build_model_overlap_report,
    build_video_driven_pose_series,
    load_model3d_bundle_zip,
    load_video_driven_pose_series_npz,
    planar_alignment_matrix,
    projected_mesh_contours,
    projected_mesh_edges,
    projection_rotation,
    save_model3d_bundle_zip,
    save_video_driven_pose_series_npz,
)


def _configuration(plane="XY", **overrides):
    # Nondegenerate in all three projections and not equal to measured holder height.
    values = dict(
        projection_plane=plane,
        mapped_model_edge_mm=((0.0, 0.0, 0.0), (1.0, 3.0, 5.0)),
        reference_frame_index=57,
        reference_timestamp_s=5.7,
        reference_video_sha256="a" * 64,
    )
    values.update(overrides)
    return Planar25DConfiguration(**values)


def _series(tmp_path, configuration=None):
    tracking = _tracking()
    tracking = replace(tracking, profile=replace(tracking.profile, reference_edge_length_px=40.0))
    asset = _asset(tmp_path)
    series = build_video_driven_pose_series(
        tracking,
        asset,
        _registration(),
        source_video_sha256="a" * 64,
        configuration=configuration or _configuration(),
        **_timeline_kwargs(),
    )
    return tracking, asset, series


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
def test_center_direction_shared_scale_and_missingness(tmp_path, plane):
    tracking, asset, series = _series(tmp_path, _configuration(plane))
    sensor = np.asarray((*asset.landmark("sensor_center").point_mm, 1.0))
    centers = np.einsum("...ij,j->...i", series.model_matrices, sensor)[..., :2]
    np.testing.assert_allclose(centers[tracking.valid], tracking.centers_xy[tracking.valid], atol=1e-12)
    edge = np.diff(series.projected_edge_endpoints_xy, axis=2)[..., 0, :]
    actual = np.diff(tracking.endpoints_xy, axis=2)[..., 0, :]
    edge /= np.linalg.norm(edge, axis=-1, keepdims=True)
    actual /= np.linalg.norm(actual, axis=-1, keepdims=True)
    np.testing.assert_allclose(edge[tracking.valid], actual[tracking.valid], atol=1e-12)
    np.testing.assert_array_equal(series.pose_available, tracking.valid)
    assert np.isnan(series.model_matrices[~tracking.valid]).all()
    assert (series.apparent_scale_px_per_mm[tracking.valid] == 2.0).all()
    assert series.metadata["mapping_reference_frame_index"] == "57"  # outside tracked range allowed
    assert series.component_provenance["pitch"] == "assumed_zero"
    assert series.metadata["camera_facing_branch"] == "selected_projection_axes_no_additional_facing_rotation"


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
def test_depth_is_projection_normal_and_does_not_change_contour(tmp_path, plane):
    _, asset, series = _series(tmp_path, _configuration(plane))
    mesh = build_analytical_holder_mesh(
        AnalyticalHolderSpec(10.0, 20.0, 4.0), asset_sha256=asset.asset_sha256
    )
    matrix = series.model_matrices[0, 0]
    shifted = matrix.copy()
    shifted[2, 3] += 20.0
    for a, b in zip(
        projected_mesh_contours(mesh, plane, matrix),
        projected_mesh_contours(mesh, plane, shifted),
        strict=True,
    ):
        np.testing.assert_allclose(a, b)
    config = _configuration(plane, forward_back_offset_mm=-5.0)
    result = planar_alignment_matrix((10.0, 20.0), ((10.0, 10.0), (10.0, 30.0)), (0.0, 0.0, 1.0), config, 2.0)
    center = result @ (0.0, 0.0, 1.0, 1.0)
    np.testing.assert_allclose(center, (10.0, 20.0, -10.0, 1.0), atol=1e-12)
    assert np.linalg.det(projection_rotation(plane)) == pytest.approx(1.0)


def test_local_edge_lengths_never_resize_holder(tmp_path):
    _, asset, _ = _series(tmp_path)
    config = _configuration()
    sensor = asset.landmark("sensor_center").point_mm
    short = planar_alignment_matrix((0, 0), ((0, 0), (0, 3)), sensor, config, 2.0)
    long = planar_alignment_matrix((0, 0), ((0, -100), (0, 100)), sensor, config, 2.0)
    np.testing.assert_array_equal(short, long)


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
@pytest.mark.parametrize("degrees", [-90.0, 37.25, 90.0, 180.0])
def test_rotation_about_sensor_center_preserves_scale_depth_and_missingness(tmp_path, plane, degrees):
    tracking, asset, original = _series(tmp_path, _configuration(plane, forward_back_offset_mm=3))
    config = _configuration(plane, forward_back_offset_mm=3, rotation_offset_deg=degrees)
    rotated = build_video_driven_pose_series(
        tracking, asset, _registration(), source_video_sha256="a" * 64,
        configuration=config, **_timeline_kwargs(),
    )
    sensor = np.asarray((*asset.landmark("sensor_center").point_mm, 1.0))
    centers = np.einsum("...ij,j->...i", rotated.model_matrices, sensor)
    np.testing.assert_allclose(centers[tracking.valid, :2], tracking.centers_xy[tracking.valid], atol=1e-12)
    np.testing.assert_allclose(centers[tracking.valid, 2], 6, atol=1e-12)
    angle = np.deg2rad(degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    before = np.diff(original.projected_edge_endpoints_xy, axis=2)[..., 0, :]
    after = np.diff(rotated.projected_edge_endpoints_xy, axis=2)[..., 0, :]
    np.testing.assert_allclose(after[tracking.valid], before[tracking.valid] @ rotation.T, atol=1e-12)
    np.testing.assert_array_equal(rotated.apparent_scale_px_per_mm, original.apparent_scale_px_per_mm)
    np.testing.assert_array_equal(rotated.in_plane_orientation_rad, original.in_plane_orientation_rad)
    np.testing.assert_array_equal(rotated.pose_available, original.pose_available)
    assert np.isnan(rotated.model_matrices[~tracking.valid]).all()
    assert rotated.pose_series_sha256 != original.pose_series_sha256
    assert rotated.metadata["rotation_offset_deg"] == str(degrees)
    for frame, holder in np.argwhere(tracking.valid):
        preview = planar_alignment_matrix(
            tracking.centers_xy[frame, holder], tracking.endpoints_xy[frame, holder],
            sensor[:3], config, 2.0,
        )
        np.testing.assert_array_equal(preview, rotated.model_matrices[frame, holder])


def test_zero_rotation_preserves_previous_configuration_serialization():
    original = _configuration().to_dict()
    assert "rotation_offset_deg" not in original
    restored = Planar25DConfiguration(**original)
    assert restored.rotation_offset_deg == 0
    assert restored.to_dict() == original
    assert "model_snap_point" not in original
    assert restored.model_snap_point == "centers"
    with pytest.raises(ValueError, match="snapping point"):
        _configuration(model_snap_point="unknown")
    with pytest.raises(ValueError, match="finite degrees"):
        _configuration(rotation_offset_deg=float("nan"))
    with pytest.raises(ValueError, match="selected projection"):
        Planar25DConfiguration(rotation_offset_deg=90)


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
@pytest.mark.parametrize("rotation", [0.0, 35.0, 90.0])
def test_edges_snap_midpoints_without_resizing_or_modifying_tracking(tmp_path, plane, rotation):
    tracking, asset, original = _series(tmp_path, _configuration(plane, rotation_offset_deg=rotation))
    original_centres = tracking.centers_xy.copy()
    config = _configuration(plane, model_snap_point="edges", rotation_offset_deg=rotation)
    edges = build_video_driven_pose_series(
        tracking, asset, _registration(), source_video_sha256="a" * 64,
        configuration=config, **_timeline_kwargs(),
    )
    np.testing.assert_allclose(
        edges.projected_edge_endpoints_xy.mean(axis=2)[tracking.valid],
        tracking.endpoints_xy.mean(axis=2)[tracking.valid], atol=1e-12,
    )
    np.testing.assert_array_equal(edges.apparent_scale_px_per_mm, original.apparent_scale_px_per_mm)
    np.testing.assert_array_equal(edges.pose_available, original.pose_available)
    np.testing.assert_array_equal(tracking.centers_xy, original_centres)
    assert np.isnan(edges.model_matrices[~tracking.valid]).all()
    assert edges.pose_series_sha256 != original.pose_series_sha256
    assert "edge_midpoint" in edges.component_provenance["registration_anchor"]
    sensor = asset.landmark("sensor_center").point_mm
    for frame, holder in np.argwhere(tracking.valid):
        matrix = planar_alignment_matrix(
            tracking.centers_xy[frame, holder], tracking.endpoints_xy[frame, holder], sensor, config, 2,
        )
        np.testing.assert_array_equal(matrix, edges.model_matrices[frame, holder])
    # Different local lengths at the same midpoint never stretch the CAD model.
    short = planar_alignment_matrix((8, 5), ((0, -2), (0, 2)), sensor, config, 2)
    long = planar_alignment_matrix((8, 5), ((0, -20), (0, 20)), sensor, config, 2)
    np.testing.assert_array_equal(short, long)


def test_config_and_pose_persistence_preserve_identity(tmp_path):
    _, _, series = _series(tmp_path, _configuration("XZ", forward_back_offset_mm=3.0))
    path = tmp_path / "aligned.npz"
    save_video_driven_pose_series_npz(series, path)
    restored = load_video_driven_pose_series_npz(path)
    assert restored.pose_series_sha256 == series.pose_series_sha256
    assert restored.configuration == series.configuration
    np.testing.assert_array_equal(restored.model_matrices, series.model_matrices)


def test_missing_common_scale_and_cad_center_are_named(tmp_path):
    tracking, asset, _ = _series(tmp_path)
    kwargs = dict(source_video_sha256="a" * 64, configuration=_configuration(), **_timeline_kwargs())
    with pytest.raises(ValueError, match="common reference edge"):
        build_video_driven_pose_series(_tracking(), asset, _registration(), **kwargs)
    with pytest.raises(ValueError, match="sensor-centre landmark"):
        build_video_driven_pose_series(
            tracking, asset, replace(_registration(), sensor_center_landmark=None), **kwargs
        )
    with pytest.raises(ValueError, match="video differs"):
        build_video_driven_pose_series(
            tracking, asset, _registration(), **{**kwargs, "source_video_sha256": "b" * 64}
        )


def test_legacy_dictionary_is_unchanged():
    assert Planar25DConfiguration().to_dict() == {
        "fixed_pitch_rad": 0.0,
        "fixed_yaw_rad": 0.0,
        "default_depth_px": 0.0,
        "image_y_down": True,
        "mode": "planar_2_5d",
    }


def test_feature_edges_and_projection_validation(tmp_path):
    asset = _asset(tmp_path)
    mesh = build_analytical_holder_mesh(
        AnalyticalHolderSpec(10.0, 20.0, 4.0), asset_sha256=asset.asset_sha256
    )
    for plane in ("XY", "XZ", "YZ"):
        edges = projected_mesh_edges(mesh, plane)
        assert edges.ndim == 3 and edges.shape[1:] == (2, 3)
        assert len(edges) > 0
        assert projected_mesh_contours(mesh, plane)
    with pytest.raises(ValueError, match="degenerate"):
        _configuration(mapped_model_edge_mm=((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    with pytest.raises(ValueError, match="zero additional"):
        _configuration(fixed_yaw_rad=0.1)


def test_overlap_uses_selected_projection_without_filling_missing(tmp_path):
    tracking, asset, series = _series(tmp_path, _configuration("YZ"))
    mesh = build_analytical_holder_mesh(
        AnalyticalHolderSpec(10.0, 20.0, 4.0), asset_sha256=asset.asset_sha256
    )
    report = build_model_overlap_report(series, mesh, acquisition_image_size_px=(100, 100))
    assert report is not None
    np.testing.assert_array_equal(series.pose_available, tracking.valid)


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
@pytest.mark.parametrize("rotation", [0.0, -27.5])
@pytest.mark.parametrize("snap_point", ["centers", "edges"])
def test_simplified_bundle_zip_roundtrip_freezes_alignment_revision_and_missingness(
    tmp_path, plane, rotation, snap_point,
):
    tracking = _tracking()
    tracking = replace(
        tracking,
        profile=replace(tracking.profile, reference_edge_length_px=40.0),
        metadata={
            "tracking_revision": {
                "id": "exact-reviewed-revision-17",
                "mode": "forward_only",
                "inputs_sha256": "b" * 64,
            }
        },
    )
    asset = _asset(tmp_path)
    configuration = _configuration(
        plane, forward_back_offset_mm=-2.5, rotation_offset_deg=rotation, model_snap_point=snap_point,
    )
    poses = build_video_driven_pose_series(
        tracking,
        asset,
        _registration(),
        source_video_sha256="a" * 64,
        configuration=configuration,
        **_timeline_kwargs(),
    )
    mesh = build_analytical_holder_mesh(
        AnalyticalHolderSpec(10.0, 20.0, 4.0),
        asset_sha256=asset.asset_sha256,
    )
    overlap = build_model_overlap_report(poses, mesh, acquisition_image_size_px=(100, 100))
    bundle = Model3DDiagnosticBundle(
        request_sha256="c" * 64,
        source_video_sha256="a" * 64,
        acquisition_image_size_px=(100, 100),
        cad_asset=asset,
        mesh=mesh,
        poses=poses,
        overlap=overlap,
    )
    path = save_model3d_bundle_zip(bundle, tmp_path / "planar-sidecar.zip")
    restored = load_model3d_bundle_zip(
        path,
        expected_source_video_sha256="a" * 64,
        require_real_step_mesh=False,
    )
    assert restored.bundle_sha256 == bundle.bundle_sha256
    assert restored.poses.pose_series_sha256 == poses.pose_series_sha256
    assert restored.overlap.report_sha256 == overlap.report_sha256
    assert restored.poses.configuration == configuration
    assert restored.poses.configuration.projection_plane == plane
    assert restored.poses.configuration.mapped_model_edge_mm == configuration.mapped_model_edge_mm
    assert restored.poses.configuration.forward_back_offset_mm == -2.5
    assert restored.poses.configuration.reference_frame_index == 57
    assert restored.poses.configuration.reference_timestamp_s == 5.7
    assert restored.poses.configuration.reference_video_sha256 == "a" * 64
    assert restored.poses.metadata["tracking_revision_id"] == "exact-reviewed-revision-17"
    assert restored.poses.metadata["tracking_revision_mode"] == "forward_only"
    assert restored.poses.metadata["tracking_revision_inputs_sha256"] == "b" * 64
    np.testing.assert_array_equal(restored.poses.pose_available, tracking.valid)
    np.testing.assert_array_equal(restored.poses.measurement_valid, tracking.valid)
    np.testing.assert_array_equal(restored.poses.model_matrices, poses.model_matrices)
    assert np.isnan(restored.poses.model_matrices[~tracking.valid]).all()
    assert not restored.poses.model_only.any()
