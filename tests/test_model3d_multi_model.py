from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_model3d_planar_alignment import _configuration
from test_video_model3d_sidecar import _asset, _registration, _step_bytes, _timeline_kwargs, _tracking

from cervical_imu_lab.video.model3d import (
    AnalyticalHolderSpec,
    Model3DWorkflowRequest,
    OverlapSensitivityConfiguration,
    ingest_holder_step,
    load_model3d_bundle_zip,
    run_model3d_diagnostic_workflow,
    save_model3d_bundle_zip,
)
from cervical_imu_lab.video.model3d.multi_model import MultiModelRequest


def inputs(tmp_path):
    first = _asset(tmp_path)
    second_path = Path(first.source_path).with_name("Wide.step")
    second_path.write_bytes(_step_bytes("Wide.step"))
    second = ingest_holder_step(second_path, landmarks=first.landmarks)
    tracking = _tracking()
    tracking = replace(tracking, profile=replace(tracking.profile, reference_edge_length_px=20))
    requests = {}
    for index, asset in enumerate((first, second)):
        requests[asset.source_sha256] = Model3DWorkflowRequest(
            model_directory=str(Path(asset.source_path).parent),
            step_path=asset.source_path,
            cache_directory=str(tmp_path / "cache"),
            source_video_sha256="a" * 64,
            acquisition_image_size_px=(100, 100),
            model_frame=asset.model_frame,
            landmarks=asset.landmarks,
            registration=_registration(),
            expected_step_sha256=asset.source_sha256,
            planar_configuration=_configuration("XY" if index == 0 else "YZ"),
            analytical_fallback=AnalyticalHolderSpec(10 + 10 * index, 20, 4),
            force_analytical_fallback=True,
            require_real_step_mesh=False,
            **_timeline_kwargs(),
        )
    return tracking, MultiModelRequest(requests, {"S1": first.source_sha256, "S2": second.source_sha256})


def test_models_drive_exact_poses_missingness_and_roundtrip(tmp_path):
    from cervical_imu_lab.services.model3d_figures import capture_source, report_from_source
    from cervical_imu_lab.ui.model3d_viewer import Model3DSeriesPoseProvider

    tracking, request = inputs(tmp_path)
    original = tracking.endpoints_xy.copy()
    bundle = run_model3d_diagnostic_workflow(tracking, request)
    for column, sensor in enumerate(tracking.sensor_ids):
        _, _, expected = run_model3d_diagnostic_workflow(
            tracking, request.models[request.assignments[sensor]], _prepare_only=True
        )
        np.testing.assert_allclose(bundle.poses.model_matrices[:, column], expected.model_matrices[:, column])
    assert len(bundle.sensor_meshes) == 2
    assert bundle.sensor_meshes["S1"].mesh_sha256 != bundle.sensor_meshes["S2"].mesh_sha256
    assert np.isnan(bundle.overlap.intersection_area_px2[2, 0])
    assert not bundle.overlap.pair_available[2, 0]
    np.testing.assert_array_equal(tracking.endpoints_xy, original)
    provider = Model3DSeriesPoseProvider(bundle.poses, bundle.overlap, cad_asset=bundle.cad_asset)
    frame = provider.frame_for(frame_index=0, pts=0, timestamp_s=0)
    for column, sensor in enumerate(tracking.sensor_ids):
        np.testing.assert_allclose(
            frame.holders[sensor].sensor_center_xyz[:2], tracking.centers_xy[0, column]
        )
    path = save_model3d_bundle_zip(bundle, tmp_path / "models.zip")
    restored = load_model3d_bundle_zip(path, require_real_step_mesh=False)
    assert restored.bundle_sha256 == bundle.bundle_sha256
    assert restored.assignments == bundle.assignments
    np.testing.assert_array_equal(restored.poses.model_matrices, bundle.poses.model_matrices)
    np.testing.assert_array_equal(
        restored.overlap.intersection_area_px2, bundle.overlap.intersection_area_px2
    )
    assert report_from_source(capture_source(restored)).report_sha256 == bundle.overlap.report_sha256
    with pytest.raises(ValueError, match="STEP"):
        load_model3d_bundle_zip(path)


def test_assignments_change_identity_and_require_every_sensor(tmp_path):
    tracking, request = inputs(tmp_path)
    reversed_assignments = dict(
        zip(request.assignments, reversed(list(request.assignments.values())), strict=True)
    )
    assert (
        MultiModelRequest(dict(request.models), reversed_assignments).request_sha256 != request.request_sha256
    )
    with pytest.raises(ValueError, match="every tracked sensor"):
        run_model3d_diagnostic_workflow(
            tracking, MultiModelRequest(dict(request.models), {"S1": next(iter(request.models))})
        )
    with pytest.raises(ValueError, match="available CAD model"):
        MultiModelRequest(dict(request.models), {"S1": "unknown"})


def test_mixed_models_sensitivity_uses_both_meshes(tmp_path):
    tracking, request = inputs(tmp_path)
    configured = {
        key: replace(value, sensitivity=OverlapSensitivityConfiguration(enabled=True, sample_count=3))
        for key, value in request.models.items()
    }
    bundle = run_model3d_diagnostic_workflow(
        tracking, MultiModelRequest(configured, dict(request.assignments))
    )
    assert np.isfinite(bundle.overlap.sensitivity_covered_edge_high[0, 0])
    assert np.isnan(bundle.overlap.sensitivity_covered_edge_high[2, 0])


def test_uniform_assignment_agrees_with_legacy_engine_and_cancel_preserves_file(tmp_path):
    tracking, request = inputs(tmp_path)
    key = next(iter(request.models))
    original = run_model3d_diagnostic_workflow(tracking, request.models[key])
    assigned = run_model3d_diagnostic_workflow(
        tracking, MultiModelRequest({key: request.models[key]}, dict.fromkeys(tracking.sensor_ids, key))
    )
    for name in (
        "intersection_area_px2",
        "covered_edge_fraction_a",
        "covered_edge_fraction_b",
        "pair_available",
        "status",
        "sensitivity_classification",
    ):
        np.testing.assert_array_equal(getattr(assigned.overlap, name), getattr(original.overlap, name))
    path = save_model3d_bundle_zip(original, tmp_path / "keep.zip")
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="cancelled"):
        save_model3d_bundle_zip(assigned, path, cancelled=lambda: True)
    assert path.read_bytes() == before


def test_incompatible_global_settings_are_not_silently_substituted(tmp_path):
    tracking, request = inputs(tmp_path)
    models = dict(request.models)
    last = list(models)[-1]
    models[last] = replace(models[last], acquisition_image_size_px=(90, 100))
    with pytest.raises(ValueError, match="different acquisition_image_size_px"):
        run_model3d_diagnostic_workflow(tracking, MultiModelRequest(models, dict(request.assignments)))
