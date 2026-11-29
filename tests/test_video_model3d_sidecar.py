from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from cervical_imu_lab.video.model3d import (
    AnalyticalHolderSpec,
    CadImageLandmarkObservation,
    CadLandmark,
    CadModelFrame,
    CadPoseRegistration,
    CalibratedCamera,
    CalibratedPoseEvidenceContext,
    CalibratedPoseGate,
    MetricPoseNotObservable,
    Model3DWorkflowRequest,
    OverlapSensitivityConfiguration,
    OverlapThresholds,
    PoseEvidence,
    VideoDrivenModelPoseSeries,
    build_analytical_holder_mesh,
    build_model_overlap_report,
    build_video_driven_pose_series,
    estimate_calibrated_metric_pose,
    ingest_holder_step,
    load_model3d_bundle_zip,
    load_model_overlap_report_npz,
    load_video_driven_pose_series_npz,
    run_model3d_diagnostic_workflow,
    save_model3d_bundle_zip,
    save_model_overlap_report_npz,
    save_video_driven_pose_series_npz,
    tessellate_holder_asset,
    tracking_result_sha256,
)
from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult


def _step_bytes(name: str = "Holder.STEP") -> bytes:
    return f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION (('STEP AP214'),'1');
FILE_NAME ('{name}','2026-08-29T10:27:36',(''),(''),'test','test','');
FILE_SCHEMA (('AUTOMOTIVE_DESIGN'));
ENDSEC;
DATA;
#1=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
ENDSEC;
END-ISO-10303-21;
""".encode()


def _asset(tmp_path: Path, *, directory_name: str = "model"):
    directory = tmp_path / directory_name
    directory.mkdir()
    step = directory / "Holder.step"
    step.write_bytes(_step_bytes())
    landmarks = (
        CadLandmark("rear_lower", (0.0, -10.0, 0.0), "visible_rear_edge_lower"),
        CadLandmark("rear_upper", (0.0, 10.0, 0.0), "visible_rear_edge_upper"),
        CadLandmark("sensor_center", (0.0, 0.0, 1.0), "imu_sensing_center"),
    )
    return ingest_holder_step(step, model_frame=CadModelFrame(), landmarks=landmarks)


def _tracking() -> TrackingResult:
    sensor_ids = ("S1", "S2")
    endpoints = np.asarray(
        [
            [[[10.0, 10.0], [10.0, 30.0]], [[15.0, 10.0], [15.0, 30.0]]],
            [[[10.0, 10.0], [10.0, 30.0]], [[40.0, 10.0], [40.0, 30.0]]],
            [[[10.0, 10.0], [10.0, 30.0]], [[np.nan, np.nan], [np.nan, np.nan]]],
        ],
        dtype=np.float64,
    )
    valid = np.asarray([[True, True], [True, True], [True, False]])
    centers = np.mean(endpoints, axis=2)
    orientation = np.full((3, 2), np.pi / 2.0)
    orientation[~valid] = np.nan
    profile = HolderGeometryProfile(
        name="synthetic",
        edge_height_mm=20.0,
        sensor_ids=sensor_ids,
    )
    return TrackingResult(
        backend_id="synthetic_test",
        sensor_ids=sensor_ids,
        frame_indices=np.asarray([0, 1, 2]),
        timestamps_s=np.asarray([0.0, 0.1, 0.2]),
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=orientation,
        confidence=np.asarray([[1.0, 0.9], [1.0, 0.9], [1.0, 0.0]]),
        valid=valid,
        profile=profile,
        endpoint_observed=np.asarray(
            [
                [[True, True], [False, False]],
                [[False, False], [False, False]],
                [[False, False], [False, False]],
            ]
        ),
        observation_source=np.asarray(
            [
                ["manual_reviewed", "synthetic_tracker"],
                ["synthetic_tracker", "synthetic_tracker"],
                ["synthetic_tracker", "missing"],
            ]
        ),
    )


def _registration() -> CadPoseRegistration:
    return CadPoseRegistration(
        rear_edge_lower_landmark="rear_lower",
        rear_edge_upper_landmark="rear_upper",
        sensor_center_landmark="sensor_center",
        facing_side="camera_facing",
        reviewed=True,
    )


def _timeline_kwargs() -> dict[str, object]:
    return {
        "presentation_pts": (0, 1, 2),
        "presentation_time_base_s": 0.1,
        "presentation_start_pts": 0,
    }


def test_step_identity_is_hash_bound_and_relocation_safe(tmp_path: Path) -> None:
    first = _asset(tmp_path, directory_name="first")
    second = _asset(tmp_path, directory_name="second")

    assert first.source_sha256 == hashlib.sha256(_step_bytes()).hexdigest()
    assert first.asset_sha256 == second.asset_sha256
    assert first.source_path != second.source_path
    assert first.units == "mm"
    assert first.units_evidence == "STEP SI_UNIT(.MILLI.,.METRE.)"
    assert first.landmark("sensor_center").role == "imu_sensing_center"

    Path(first.source_path).write_bytes(_step_bytes("Changed.STEP"))
    with pytest.raises(RuntimeError, match="changed after ingestion"):
        first.verify_source()


def test_step_identity_is_independent_of_external_filename(tmp_path: Path) -> None:
    first = _asset(tmp_path, directory_name="named")
    renamed_directory = tmp_path / "renamed"
    renamed_directory.mkdir()
    renamed_path = renamed_directory / "InvestigatorCopy.step"
    renamed_path.write_bytes(_step_bytes())
    renamed = ingest_holder_step(
        renamed_path,
        model_frame=first.model_frame,
        landmarks=first.landmarks,
    )

    assert renamed.source_name != first.source_name
    assert renamed.source_sha256 == first.source_sha256
    assert renamed.asset_sha256 == first.asset_sha256


def test_analytical_fallback_is_explicit_deterministic_and_cached(tmp_path: Path) -> None:
    asset = _asset(tmp_path)
    fallback = AnalyticalHolderSpec(width_mm=10.0, height_mm=20.0, depth_mm=2.0)
    first = tessellate_holder_asset(
        asset,
        tmp_path / "cache",
        analytical_fallback=fallback,
        force_analytical_fallback=True,
    )
    second = tessellate_holder_asset(
        asset,
        tmp_path / "cache",
        analytical_fallback=fallback,
        force_analytical_fallback=True,
    )

    assert first.mesh_source == "analytical_fallback_not_step_geometry"
    assert first.mesh_sha256 == second.mesh_sha256
    assert first.cache_key == second.cache_key
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1
    np.testing.assert_array_equal(first.vertices_mm, second.vertices_mm)


def test_planar_pose_maps_cad_edge_preserves_missingness_and_does_not_mutate_input(
    tmp_path: Path,
) -> None:
    asset = _asset(tmp_path)
    tracking = _tracking()
    snapshots = {
        name: getattr(tracking, name).tobytes()
        for name in ("endpoints_xy", "centers_xy", "orientation_rad", "valid")
    }
    source_video_sha256 = "a" * 64

    series = build_video_driven_pose_series(
        tracking,
        asset,
        _registration(),
        source_video_sha256=source_video_sha256,
        **_timeline_kwargs(),
    )

    np.testing.assert_allclose(
        series.projected_edge_endpoints_xy[tracking.valid],
        tracking.endpoints_xy[tracking.valid],
        atol=1e-9,
    )
    assert series.source_video_sha256 == source_video_sha256
    assert series.measurement_valid.tolist() == tracking.valid.tolist()
    assert not series.model_only.any()
    assert series.evidence[0, 0] == PoseEvidence.OBSERVED.value
    assert series.evidence[0, 1] == PoseEvidence.TRACKER_DERIVED.value
    assert series.evidence[2, 1] == PoseEvidence.MISSING.value
    assert np.isnan(series.model_matrices[2, 1]).all()
    assert series.metadata["matrix_direction"].startswith("cad_native_mm_to")
    assert "holder_scaled" in series.metadata["metric_view_policy"]
    for name, content in snapshots.items():
        assert getattr(tracking, name).tobytes() == content


def test_overlap_report_separates_projection_model_consistency_and_missingness(
    tmp_path: Path,
) -> None:
    asset = _asset(tmp_path)
    tracking = _tracking()
    series = build_video_driven_pose_series(
        tracking,
        asset,
        _registration(),
        source_video_sha256="b" * 64,
        **_timeline_kwargs(),
    )
    mesh = build_analytical_holder_mesh(
        AnalyticalHolderSpec(width_mm=10.0, height_mm=20.0, depth_mm=2.0),
        asset_sha256=asset.asset_sha256,
    )

    report = build_model_overlap_report(
        series,
        mesh,
        thresholds=OverlapThresholds(raster_supersampling=2),
        sensitivity_configuration=OverlapSensitivityConfiguration(
            enabled=True,
            endpoint_sigma_px=0.5,
            cad_landmark_tolerance_mm=0.1,
            pitch_envelope_rad=0.01,
            yaw_envelope_rad=0.01,
            sample_count=8,
            seed=7,
        ),
        acquisition_image_size_px=(100, 100),
    )

    assert report.status[0, 0] in {
        "projected_overlap_order_unknown",
        "high_susceptibility_order_unknown",
    }
    assert report.status[1, 0] == "clear"
    assert report.status[2, 0] == "missing"
    assert report.model_consistency_state[0, 0] in {
        "aabb_candidate_not_confirmed",
        "no_broad_phase_intersection",
    }
    assert report.metadata["mesh_intersection_semantics"].startswith("aabb_broad_phase")
    assert np.isfinite(report.sensitivity_covered_edge_low[:2, 0]).all()
    assert report.sensitivity_classification[0, 0] != "not_requested"
    assert report.metadata["sensitivity_semantics"] == "deterministic_envelope_not_probability"
    assert len(report.events) == 1
    assert report.trial_summaries[0].missing_pair_frames == 1

    wide_envelope = build_model_overlap_report(
        series,
        mesh,
        thresholds=OverlapThresholds(raster_supersampling=1),
        sensitivity_configuration=OverlapSensitivityConfiguration(
            enabled=True,
            endpoint_sigma_px=8.0,
            cad_landmark_tolerance_mm=0.0,
            pitch_envelope_rad=0.0,
            yaw_envelope_rad=0.0,
            sample_count=64,
            seed=17,
        ),
        acquisition_image_size_px=(100, 100),
    )
    assert wide_envelope.sensitivity_classification[0, 0] == "model_dependent"


def test_pose_overlap_and_mesh_hashes_bind_scientific_semantics(tmp_path: Path) -> None:
    asset = _asset(tmp_path)
    series = build_video_driven_pose_series(
        _tracking(),
        asset,
        _registration(),
        source_video_sha256="8" * 64,
        **_timeline_kwargs(),
    )
    changed_series = replace(
        series,
        metadata={**dict(series.metadata), "model_correction_policy": "tampered"},
    )
    assert changed_series.pose_series_sha256 != series.pose_series_sha256

    mesh = build_analytical_holder_mesh(
        AnalyticalHolderSpec(width_mm=10.0, height_mm=20.0, depth_mm=2.0),
        asset_sha256=asset.asset_sha256,
    )
    report = build_model_overlap_report(series, mesh, acquisition_image_size_px=(100, 100))
    changed_report = replace(report, events=())
    assert changed_report.report_sha256 != report.report_sha256

    changed_mesh = replace(mesh, mesh_source="freecad_step")
    assert changed_mesh.to_manifest_dict()["evidence_sha256"] != mesh.to_manifest_dict()["evidence_sha256"]


def test_model_only_pose_remains_separate_and_never_counts_as_measured(tmp_path: Path) -> None:
    asset = _asset(tmp_path)
    tracking = _tracking()
    base = build_video_driven_pose_series(
        tracking,
        asset,
        _registration(),
        source_video_sha256="c" * 64,
        **_timeline_kwargs(),
    )
    matrices = base.model_matrices.copy()
    edges = base.projected_edge_endpoints_xy.copy()
    centers = base.translation_xy_px.copy()
    angles = base.in_plane_orientation_rad.copy()
    scales = base.apparent_scale_px_per_mm.copy()
    matrices[2, 1] = matrices[1, 1]
    edges[2, 1] = edges[1, 1]
    centers[2, 1] = centers[1, 1]
    angles[2, 1] = angles[1, 1]
    scales[2, 1] = scales[1, 1]
    available = base.pose_available.copy()
    measured = base.measurement_valid.copy()
    model_only = base.model_only.copy()
    evidence = base.evidence.copy()
    available[2, 1] = True
    model_only[2, 1] = True
    evidence[2, 1] = PoseEvidence.MODEL_ONLY.value
    hypothesis = VideoDrivenModelPoseSeries(
        sensor_ids=base.sensor_ids,
        frame_indices=base.frame_indices,
        presentation_pts=base.presentation_pts,
        timestamps_s=base.timestamps_s,
        presentation_time_base_s=base.presentation_time_base_s,
        presentation_start_pts=base.presentation_start_pts,
        model_matrices=matrices,
        projected_edge_endpoints_xy=edges,
        translation_xy_px=centers,
        in_plane_orientation_rad=angles,
        apparent_scale_px_per_mm=scales,
        pose_available=available,
        measurement_valid=measured,
        model_only=model_only,
        evidence=evidence,
        source_video_sha256=base.source_video_sha256,
        tracking_result_sha256=base.tracking_result_sha256,
        cad_asset_sha256=base.cad_asset_sha256,
        registration=base.registration,
        configuration=base.configuration,
        component_provenance=base.component_provenance,
        metadata=base.metadata,
    )
    mesh = build_analytical_holder_mesh(
        AnalyticalHolderSpec(width_mm=10.0, height_mm=20.0, depth_mm=2.0),
        asset_sha256=asset.asset_sha256,
    )
    report = build_model_overlap_report(hypothesis, mesh, acquisition_image_size_px=(100, 100))

    assert report.model_only_pair[2, 0]
    assert not report.measured_pair[2, 0]
    assert report.evidence_class[2, 0] == PoseEvidence.MODEL_ONLY.value
    assert report.status[2, 0] == "model_only_indeterminate"
    assert report.trial_summaries[0].model_only_pair_frames == 1


def test_pose_and_overlap_npz_round_trip_and_csv_bundle(tmp_path: Path) -> None:
    asset = _asset(tmp_path)
    series = build_video_driven_pose_series(
        _tracking(),
        asset,
        _registration(),
        source_video_sha256="d" * 64,
        **_timeline_kwargs(),
    )
    mesh = build_analytical_holder_mesh(
        AnalyticalHolderSpec(width_mm=10.0, height_mm=20.0, depth_mm=2.0),
        asset_sha256=asset.asset_sha256,
    )
    report = build_model_overlap_report(series, mesh, acquisition_image_size_px=(100, 100))
    pose_path = save_video_driven_pose_series_npz(series, tmp_path / "poses.npz")
    report_path = save_model_overlap_report_npz(report, tmp_path / "overlap.npz")

    restored_series = load_video_driven_pose_series_npz(pose_path)
    assert restored_series.pose_series_sha256 == series.pose_series_sha256
    np.testing.assert_array_equal(restored_series.presentation_pts, series.presentation_pts)
    assert restored_series.presentation_time_base_s == series.presentation_time_base_s
    assert restored_series.presentation_start_pts == series.presentation_start_pts
    assert load_model_overlap_report_npz(report_path).report_sha256 == report.report_sha256


def test_reviewed_cad_axes_and_facing_branch_change_pose_but_preserve_driving_edge(
    tmp_path: Path,
) -> None:
    base = _asset(tmp_path, directory_name="base")
    rotated_folder = tmp_path / "rotated"
    rotated_folder.mkdir()
    rotated_step = rotated_folder / "Holder.step"
    rotated_step.write_bytes(_step_bytes())
    rotated = ingest_holder_step(
        rotated_step,
        model_frame=CadModelFrame(
            x_axis=(0.0, 0.0, -1.0),
            y_axis=(0.0, 1.0, 0.0),
            z_axis=(1.0, 0.0, 0.0),
            label="reviewed_permuted_axes",
        ),
        landmarks=base.landmarks,
    )
    tracking = _tracking()
    facing = build_video_driven_pose_series(
        tracking,
        base,
        _registration(),
        source_video_sha256="d" * 64,
        **_timeline_kwargs(),
    )
    away = build_video_driven_pose_series(
        tracking,
        base,
        replace(_registration(), facing_side="camera_away"),
        source_video_sha256="d" * 64,
        **_timeline_kwargs(),
    )
    permuted = build_video_driven_pose_series(
        tracking,
        rotated,
        _registration(),
        source_video_sha256="d" * 64,
        **_timeline_kwargs(),
    )

    for candidate in (facing, away, permuted):
        np.testing.assert_allclose(
            candidate.projected_edge_endpoints_xy[candidate.measurement_valid],
            tracking.endpoints_xy[candidate.measurement_valid],
            atol=1e-7,
        )
    assert not np.allclose(
        facing.model_matrices[facing.measurement_valid],
        away.model_matrices[away.measurement_valid],
    )
    assert not np.allclose(
        facing.model_matrices[facing.measurement_valid],
        permuted.model_matrices[permuted.measurement_valid],
    )


def test_workflow_is_cancellable_provider_ready_and_atomically_exportable(tmp_path: Path) -> None:
    asset = _asset(tmp_path)
    tracking = _tracking()
    input_sha256 = tracking_result_sha256(tracking)
    input_arrays = {
        name: np.asarray(getattr(tracking, name)).copy()
        for name in (
            "frame_indices",
            "timestamps_s",
            "endpoints_xy",
            "centers_xy",
            "orientation_rad",
            "confidence",
            "valid",
        )
    }
    progress: list[tuple[str, int, int, str]] = []
    request = Model3DWorkflowRequest(
        model_directory=str(Path(asset.source_path).parent),
        cache_directory=str(tmp_path / "cache"),
        source_video_sha256="e" * 64,
        acquisition_image_size_px=(100, 100),
        **_timeline_kwargs(),
        model_frame=asset.model_frame,
        landmarks=asset.landmarks,
        registration=_registration(),
        analytical_fallback=AnalyticalHolderSpec(10.0, 20.0, 2.0),
        force_analytical_fallback=True,
        require_real_step_mesh=False,
    )
    bundle = run_model3d_diagnostic_workflow(
        tracking,
        request,
        progress=lambda *items: progress.append(items),
    )
    archive_path = save_model3d_bundle_zip(bundle, tmp_path / "diagnostic_bundle.zip")

    stages = [item[0] for item in progress]
    assert stages[:4] == ["discover", "ingest", "tessellate", "pose"]
    assert stages.count("overlap_frames") == len(_tracking().frame_indices)
    assert stages[-1] == "overlap"
    assert tracking_result_sha256(tracking) == input_sha256
    for name, before in input_arrays.items():
        np.testing.assert_array_equal(np.asarray(getattr(tracking, name)), before)
    assert bundle.to_provider_dict()["scientific_role"].endswith("no_video_or_imu_write_back")
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
    assert "bundle_manifest.json" in names
    assert "video_driven_poses.npz" in names
    assert "model_overlap_frame_metrics.csv" in names
    restored = load_model3d_bundle_zip(
        archive_path,
        expected_source_video_sha256="e" * 64,
        require_real_step_mesh=False,
    )
    assert restored.bundle_sha256 == bundle.bundle_sha256
    assert restored.poses.pose_series_sha256 == bundle.poses.pose_series_sha256
    assert restored.overlap.report_sha256 == bundle.overlap.report_sha256
    from cervical_imu_lab.ui.model3d_viewer import Model3DSeriesPoseProvider

    provider = Model3DSeriesPoseProvider(restored.poses, restored.overlap, cad_asset=restored.cad_asset)
    first = provider.frame_for(
        frame_index=int(restored.poses.frame_indices[0]),
        pts=int(restored.poses.presentation_pts[0]),
        timestamp_s=float(restored.poses.timestamps_s[0]),
    )
    centre = np.append(restored.cad_asset.landmark("sensor_center").point_mm, 1.0)
    for column, sensor in enumerate(restored.poses.sensor_ids):
        if restored.poses.pose_available[0, column]:
            np.testing.assert_allclose(
                first.holders[sensor].sensor_center_xyz,
                (restored.poses.model_matrices[0, column] @ centre)[:3],
            )
    with pytest.raises(ValueError, match="source video and pose"):
        replace(bundle, source_video_sha256="f" * 64)
    with pytest.raises(ValueError, match="presentation timelines"):
        replace(bundle, overlap=replace(bundle.overlap, timestamps_s=bundle.overlap.timestamps_s + 0.01))

    cancelled_target = tmp_path / "cancelled_bundle.zip"
    with pytest.raises(RuntimeError, match="cancelled"):
        save_model3d_bundle_zip(bundle, cancelled_target, cancelled=lambda: True)
    assert not cancelled_target.exists()
    assert not tuple(tmp_path.glob(f".{cancelled_target.name}.*.tmp"))

    duplicate_path = tmp_path / "duplicate_member.zip"
    duplicate_path.write_bytes(archive_path.read_bytes())
    with pytest.warns(UserWarning):
        with zipfile.ZipFile(duplicate_path, "a") as archive:
            archive.writestr("holder_mesh.npz", b"duplicate")
    with pytest.raises(ValueError, match="duplicate ZIP member"):
        load_model3d_bundle_zip(duplicate_path, require_real_step_mesh=False)

    with pytest.raises(ValueError, match="real STEP-derived mesh"):
        load_model3d_bundle_zip(archive_path)

    tampered_csv_path = tmp_path / "tampered_csv_with_updated_receipt.zip"
    with zipfile.ZipFile(archive_path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    csv_name = "model_overlap_frame_metrics.csv"
    members[csv_name] = members[csv_name].replace(b",clear,", b",suspect,", 1)
    manifest = json.loads(members["bundle_manifest.json"].decode("utf-8"))
    manifest["member_receipts"][csv_name] = {
        "sha256": hashlib.sha256(members[csv_name]).hexdigest(),
        "size_bytes": len(members[csv_name]),
    }
    members["bundle_manifest.json"] = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    with zipfile.ZipFile(tampered_csv_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    with pytest.raises(ValueError, match="CSV does not match"):
        load_model3d_bundle_zip(tampered_csv_path, require_real_step_mesh=False)

    with pytest.raises(RuntimeError, match="cancelled"):
        run_model3d_diagnostic_workflow(_tracking(), request, cancelled=lambda: True)


def test_workflow_rejects_unreviewed_registration(tmp_path: Path) -> None:
    asset = _asset(tmp_path)
    with pytest.raises(ValueError, match="investigator-reviewed"):
        Model3DWorkflowRequest(
            model_directory=str(Path(asset.source_path).parent),
            cache_directory=str(tmp_path / "cache"),
            source_video_sha256="9" * 64,
            acquisition_image_size_px=(100, 100),
            **_timeline_kwargs(),
            model_frame=asset.model_frame,
            landmarks=asset.landmarks,
            registration=CadPoseRegistration(
                rear_edge_lower_landmark="rear_lower",
                rear_edge_upper_landmark="rear_upper",
                sensor_center_landmark="sensor_center",
                facing_side="camera_facing",
                reviewed=False,
            ),
            analytical_fallback=AnalyticalHolderSpec(10.0, 20.0, 2.0),
            force_analytical_fallback=True,
        )


def test_metric_3d_two_edge_points_fail_closed() -> None:
    camera = CalibratedCamera(
        camera_matrix=np.asarray(((800.0, 0.0, 320.0), (0.0, 800.0, 240.0), (0.0, 0.0, 1.0))),
        distortion_coefficients=np.zeros(5),
        image_size_px=(640, 480),
        calibration_source_sha256="f" * 64,
    )
    observations = (
        CadImageLandmarkObservation("rear_lower", (0, -10, 0), (300, 200)),
        CadImageLandmarkObservation("rear_upper", (0, 10, 0), (300, 240)),
    )
    with pytest.raises(MetricPoseNotObservable, match="at least 6"):
        estimate_calibrated_metric_pose(
            camera,
            observations,
            context=CalibratedPoseEvidenceContext("a" * 64, "b" * 64, 7, 107, 0.7),
        )


def test_synthetic_calibrated_metric_3d_recovers_pose_without_feedback() -> None:
    matrix = np.asarray(((900.0, 0.0, 320.0), (0.0, 880.0, 240.0), (0.0, 0.0, 1.0)))
    camera = CalibratedCamera(
        camera_matrix=matrix,
        distortion_coefficients=np.zeros(5),
        image_size_px=(640, 480),
        calibration_source_sha256="1" * 64,
    )
    points = np.asarray(
        [
            (-10, -20, -2),
            (10, -20, -2),
            (10, 20, -2),
            (-10, 20, -2),
            (-10, -20, 2),
            (10, -20, 2),
            (10, 20, 2),
            (-10, 20, 2),
        ],
        dtype=np.float64,
    )
    expected_rvec = np.asarray((0.08, -0.12, 0.04), dtype=np.float64)
    expected_tvec = np.asarray((4.0, -3.0, 500.0), dtype=np.float64)
    projected, _ = cv2.projectPoints(points, expected_rvec, expected_tvec, matrix, np.zeros(5))
    observations = tuple(
        CadImageLandmarkObservation(
            f"P{index}",
            tuple(point),
            tuple(image),
        )
        for index, (point, image) in enumerate(zip(points, projected.reshape(-1, 2), strict=True))
    )
    estimate = estimate_calibrated_metric_pose(
        camera,
        observations,
        context=CalibratedPoseEvidenceContext("a" * 64, "b" * 64, 7, 107, 0.7),
        gate=CalibratedPoseGate(maximum_reprojection_rmse_px=0.1),
    )

    expected_rotation, _ = cv2.Rodrigues(expected_rvec)
    np.testing.assert_allclose(estimate.model_to_camera_matrix_mm[:3, :3], expected_rotation, atol=1e-5)
    np.testing.assert_allclose(estimate.translation_vector_mm, expected_tvec, atol=1e-4)
    assert estimate.reprojection_rmse_px < 1e-5
    assert estimate.all_positive_depth
    assert estimate.evidence_context.presentation_pts == 107
    assert estimate.gate.minimum_observation_confidence == pytest.approx(0.8)
    assert estimate.evidence_role.endswith("no_write_back")

    low_confidence = tuple(
        replace(item, confidence=0.2) if index < 3 else item
        for index, item in enumerate(observations)
    )
    with pytest.raises(MetricPoseNotObservable, match="at least 6"):
        estimate_calibrated_metric_pose(
            camera,
            low_confidence,
            context=CalibratedPoseEvidenceContext("a" * 64, "b" * 64, 7, 107, 0.7),
            gate=CalibratedPoseGate(maximum_reprojection_rmse_px=0.1),
        )


@pytest.mark.skipif(
    not Path(r"C:\Program Files\FreeCAD 1.1\bin\FreeCADCmd.exe").is_file(),
    reason="FreeCADCmd is unavailable",
)
def test_real_holder_step_ingestion_and_tessellation_smoke(tmp_path: Path) -> None:
    repository = Path(__file__).resolve().parents[2]
    holder_step = repository / "measurments" / "3D models" / "Holder.STEP"
    assert holder_step.is_file()
    landmarks = (
        CadLandmark("rear_lower", (0.0, 0.0, 0.0), "visible_rear_edge_lower"),
        CadLandmark("rear_upper", (0.0, 20.0, 0.0), "visible_rear_edge_upper"),
        CadLandmark("sensor_center", (0.0, 10.0, 1.0), "imu_sensing_center"),
    )
    asset = ingest_holder_step(holder_step, landmarks=landmarks)
    mesh = tessellate_holder_asset(
        asset,
        tmp_path / "real_mesh_cache",
        freecad_cmd=r"C:\Program Files\FreeCAD 1.1\bin\FreeCADCmd.exe",
    )

    assert asset.units == "mm"
    assert asset.step_metadata["originating_system"] == ""
    assert mesh.mesh_source == "freecad_step"
    assert len(mesh.vertices_mm) > 100
    assert len(mesh.faces) > 100
    assert np.isfinite(mesh.vertices_mm).all()

    request = Model3DWorkflowRequest(
        model_directory=str(holder_step.parent),
        cache_directory=str(tmp_path / "real_mesh_cache"),
        source_video_sha256="7" * 64,
        acquisition_image_size_px=(100, 100),
        **_timeline_kwargs(),
        model_frame=asset.model_frame,
        landmarks=landmarks,
        registration=_registration(),
        expected_step_sha256=asset.source_sha256,
        freecad_cmd=r"C:\Program Files\FreeCAD 1.1\bin\FreeCADCmd.exe",
    )
    bundle = run_model3d_diagnostic_workflow(_tracking(), request)
    assert bundle.mesh.mesh_source == "freecad_step"
    archive = save_model3d_bundle_zip(bundle, tmp_path / "real_holder_bundle.zip")
    restored = load_model3d_bundle_zip(
        archive,
        expected_source_video_sha256="7" * 64,
    )
    assert restored.bundle_sha256 == bundle.bundle_sha256


def test_relocate_saved_step_uses_shipped_bytes(tmp_path):
    from cervical_imu_lab.video.model3d.assets import resolve_saved_step

    folder = tmp_path / "measurments" / "3D models"
    folder.mkdir(parents=True)
    shipped = folder / "Holder.STEP"
    shipped.write_bytes(b"packaged CAD")
    expected = hashlib.sha256(shipped.read_bytes()).hexdigest()
    missing = tmp_path / "old-build-machine" / "Holder.STEP"
    assert resolve_saved_step(missing, expected, tmp_path) == shipped
    shipped.write_bytes(b"different CAD")
    assert resolve_saved_step(missing, expected, tmp_path) is None
