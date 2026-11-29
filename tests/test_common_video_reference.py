"""A single calibration line sets size; every observed edge sets midpoint/direction."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from test_shared_video_measurement_invariants import tracked_evidence, video_identity
from test_shared_video_workbench_integration import shared_window as _shared_window
from test_video_prepared_tracking import _Reader
from test_video_processing_handoff import mapped_tab as _mapped_tab

from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle, save_tracking_bundle
from cervical_imu_lab.ui import video_reference_edge
from cervical_imu_lab.ui.processing_video_overlay import VIDEO_TRAJECTORY
from cervical_imu_lab.ui.video_setup import load_video_setup, save_video_setup
from cervical_imu_lab.video.backends.neural import NeuralPointTrackerBackend
from cervical_imu_lab.video.measurement_dataset import dataset_from_tracking, tracking_from_dataset
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.prepared_tracking import (
    PreparedTrackingReader,
    common_reference_pixel_scale,
    map_tracking_result_to_upright,
)
from cervical_imu_lab.video.preprocessing import PreprocessingConfig, PreprocessingProfile
from cervical_imu_lab.video.rigid_holder import edge_to_pose
from cervical_imu_lab.video.scale_estimation import estimate_holder_scale

shared_window = _shared_window
mapped_tab = _mapped_tab


def test_reference_edge_is_thin_and_endpoints_do_not_grow_with_zoom(qtbot):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QGraphicsItem

    from cervical_imu_lab.ui.video_canvas import VideoAnnotationCanvas

    canvas = VideoAnnotationCanvas()
    qtbot.addWidget(canvas)
    canvas.set_edge("S1", (10., 10.), (10., 30.), emit=False)
    canvas._reference_scale_line = [[20., 20.], [20., 40.]]
    canvas._redraw_overlays()
    reference = next(item for item in canvas._overlay_items if item.zValue() == 45)
    sensor = next(item for item in canvas._overlay_items if item.zValue() == 15)
    assert reference.pen().widthF() == sensor.pen().widthF() == 2.4
    assert reference.pen().isCosmetic()
    endpoints = [item for item in canvas._overlay_items if item.zValue() == 46]
    assert len(endpoints) == 2
    for endpoint, position in zip(endpoints, canvas._reference_scale_line, strict=True):
        assert endpoint.brush().style() == Qt.BrushStyle.NoBrush
        assert endpoint.flags() & QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations
        assert (endpoint.pos().x(), endpoint.pos().y()) == tuple(position)
        before = endpoint.deviceTransform(canvas.viewportTransform()).mapRect(endpoint.rect()).size()
        canvas.scale(4., 4.)
        after = endpoint.deviceTransform(canvas.viewportTransform()).mapRect(endpoint.rect()).size()
        assert before == after


@pytest.mark.parametrize("common", [False, True])
def test_restore_preserves_mapping_identity(shared_window, tmp_path, common):
    from cervical_imu_lab.ui.session_bindings import capture_workspace, restore_workspace

    window, _, build = shared_window
    if common:
        video_reference_edge.begin(window.video_tracking_tab)
        video_reference_edge.clicked(window.video_tracking_tab, (20., 20.))
        video_reference_edge.clicked(window.video_tracking_tab, (20., 40.))
    expected = window.shared_video_registry.to_dict()["geometry_mappings"]
    snapshot = tmp_path / "detached"
    payload = capture_workspace(window, snapshot)
    reopened = build()
    restore_workspace(reopened, payload, snapshot)
    actual = reopened.shared_video_registry.to_dict()["geometry_mappings"]

    def differences(a, b, path=""):
        if isinstance(a, dict) and isinstance(b, dict):
            return [item for key in a.keys() | b.keys()
                    for item in differences(a.get(key), b.get(key), path + "/" + key)]
        return [] if a == b else [(path, a, b)]

    assert differences(expected, actual) == []
    assert (reopened.video_tracking_tab._reference_edge_calibration
            == window.video_tracking_tab._reference_edge_calibration)


def common_tracking(*, missing=False):
    old = tracked_evidence(missing=missing)
    profile = replace(old.profile, reference_edge_length_px=20., center_offset_normal_mm=3.)
    centers, angles = NeuralPointTrackerBackend._poses_from_endpoints(
        old.endpoints_xy, old.valid, profile)
    return replace(old, profile=profile, centers_xy=centers, orientation_rad=angles)


@pytest.mark.parametrize("angle", [0., .7, 2.1])
def test_all_holders_share_size_but_keep_local_midpoint_and_direction(angle):
    profile = HolderGeometryProfile("measured", 10., 2., 3., reference_edge_length_px=20.)
    tangent = np.array([np.cos(angle), np.sin(angle)])
    normal = np.array([-tangent[1], tangent[0]])
    edges = []
    for number, length in enumerate([2., 4., 6., 8., 12., 16., 20., 24.], 1):
        midpoint = np.array([number * 10., 100.])
        edge = HolderEdge(f"S{number}", tuple(midpoint - length / 2 * tangent),
                          tuple(midpoint + length / 2 * tangent))
        pose = edge_to_pose(edge, profile)
        np.testing.assert_allclose(pose.center_xy, midpoint + 2 * (2 * tangent + 3 * normal))
        assert pose.scale_mm_per_px == .5
        assert pose.edge_length_px == pytest.approx(length)
        edges.append(edge)
    scale = estimate_holder_scale(edges, profile)
    assert scale.mm_per_px == .5
    assert scale.candidate_mm_per_px == (.5,)  # One measurement, not eight independent ones.
    assert not scale.uncertainty_complete


def test_legacy_profiles_keep_observed_length_semantics():
    edge = HolderEdge("S1", (10., 10.), (10., 20.))
    old = HolderGeometryProfile("legacy", 10., center_offset_normal_mm=3.)
    assert edge_to_pose(edge, old).center_xy == (7., 15.)
    assert edge_to_pose(edge, replace(old, reference_edge_length_px=20.)).center_xy == (4., 15.)


def test_legacy_bundle_without_new_profile_field_is_readable(tmp_path):
    import json
    from zipfile import ZipFile

    profile = HolderGeometryProfile("historical", 10.)
    path = save_tracking_bundle(profile, tmp_path / "new.zip")
    with ZipFile(path) as source:
        manifest = json.loads(source.read("manifest.json"))
    # Generate an actual legacy inline fixture even when today's writer emits
    # a content-addressed object table instead of inline dataclass fields.
    def inline(value):
        if isinstance(value, dict):
            if value.get("kind") == "ref":
                return inline(manifest["objects"][value["id"]])
            return {key: inline(item) for key, item in value.items()}
        if isinstance(value, list):
            return [inline(item) for item in value]
        return value
    from cervical_imu_lab.persistence.tracking_bundle import LEGACY_SCHEMA

    manifest = {"schema": LEGACY_SCHEMA, "arrays": manifest["arrays"],
                "root": inline(manifest["root"])}
    manifest["root"]["fields"].pop("reference_edge_length_px")
    old_path = tmp_path / "historical.zip"
    with ZipFile(old_path, "w") as output:
        output.writestr("manifest.json", json.dumps(manifest))
    assert load_tracking_bundle(old_path) == profile
    from cervical_imu_lab.video.measurement_dataset import json_safe

    assert "reference_edge_length_px" not in json_safe(profile)


def test_common_reference_is_part_of_locked_evidence_identity():
    from cervical_imu_lab.video.holder_profiles import profile_from_dict
    from cervical_imu_lab.video.model3d.poses import tracking_result_sha256
    from cervical_imu_lab.video.validation_evidence import LockedHolderGeometryProfile

    profile = common_tracking().profile
    locked = LockedHolderGeometryProfile(profile)
    assert profile_from_dict(locked.to_dict()) == profile
    assert locked.profile_sha256 != LockedHolderGeometryProfile(
        replace(profile, reference_edge_length_px=None)).profile_sha256
    zero_offset = tracked_evidence()
    changed_scale_only = replace(zero_offset, profile=replace(
        zero_offset.profile, reference_edge_length_px=20.))
    assert tracking_result_sha256(zero_offset) != tracking_result_sha256(changed_scale_only)


def test_model_diagnostic_keeps_common_size_centred_on_short_segments(tmp_path):
    from test_video_model3d_sidecar import _asset, _registration, _timeline_kwargs, _tracking

    from cervical_imu_lab.video.model3d import build_video_driven_pose_series

    original = _tracking()
    endpoints = original.endpoints_xy.copy()
    midpoint = endpoints.mean(axis=2, keepdims=True)
    endpoints = midpoint + (endpoints - midpoint) * np.array([1., .3, .6])[:, None, None, None]
    tracked = replace(original, endpoints_xy=endpoints,
                      profile=replace(original.profile, reference_edge_length_px=20.))
    series = build_video_driven_pose_series(tracked, _asset(tmp_path), _registration(),
                                            source_video_sha256="a" * 64, **_timeline_kwargs())
    rendered = series.projected_edge_endpoints_xy[tracked.valid]
    np.testing.assert_allclose(np.linalg.norm(rendered[:, 1] - rendered[:, 0], axis=1), 20.)
    np.testing.assert_allclose(rendered.mean(axis=1), tracked.centers_xy[tracked.valid])
    assert np.isnan(series.model_matrices[2, 1]).all()


def test_shared_sampler_and_advanced_backend_preserve_common_offset():
    from cervical_imu_lab.video.backends.advanced_klt import AdvancedKLTTracker
    from cervical_imu_lab.video.trial_alignment import tracked_pose_at_times

    tracking = common_tracking()
    sampled = tracked_pose_at_times(tracking, [.15, .25])
    expected, _ = NeuralPointTrackerBackend._poses_from_endpoints(
        sampled.endpoints_xy, sampled.valid, tracking.profile)
    np.testing.assert_allclose(sampled.centers_xy, expected)
    advanced, _ = AdvancedKLTTracker._poses_from_endpoints(
        sampled.endpoints_xy, sampled.valid, tracking.profile)
    np.testing.assert_allclose(advanced, expected)
    # Vertical edges, 20 px reference / 10 mm * 3 mm normal offset = 6 px.
    np.testing.assert_allclose(sampled.centers_xy[..., 0] - sampled.endpoints_xy.mean(axis=2)[..., 0], 6.)


def test_worker_transforms_common_reference_before_backend_and_restores_after(qtbot, monkeypatch, tmp_path):
    from threading import Event

    from cervical_imu_lab.ui.video_workbench import _TrackingWorker

    source = _Reader()
    source.assert_source_unchanged = lambda **kwargs: None
    source.close = lambda: None
    monkeypatch.setattr("cervical_imu_lab.video.io.VideoReader", lambda _: source)
    config = PreprocessingConfig.preset(PreprocessingProfile.LEARNED_RGB_IDENTITY,
        roi_upright_xywh=(2, 1, 10, 8), output_size_wh=(20, 16))
    profile = HolderGeometryProfile("common", 10., 2., 3., sensor_ids=("S1",),
                                    reference_edge_length_px=4.)

    class Tracker:
        def track(self, frames, edges, measured, **kwargs):
            assert measured.reference_edge_length_px == 8.
            endpoints = np.repeat(np.array(edges[0].endpoints_xy)[None, None], 2, axis=0)
            valid = np.ones((2, 1), bool)
            centers, angles = NeuralPointTrackerBackend._poses_from_endpoints(endpoints, valid, measured)
            return TrackingResult("tapnext", ("S1",), np.array([0, 1]), np.array([0., .04]),
                endpoints, centers, angles, np.ones((2, 1)), valid, measured)

    monkeypatch.setattr("cervical_imu_lab.video.backends.registry.get_backend", lambda *a, **k: Tracker())
    worker = _TrackingWorker(path=tmp_path / "immutable.MOV",
        edges=(HolderEdge("S1", (4., 3.), (4., 7.)),), profile=profile,
        backend_id="tapnext", start_frame=0, stop_frame=1, cancel_event=Event(),
        preprocessing_config=config, use_prepared_cache=False)
    results, errors = [], []
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda message, trace: errors.append((message, trace)))
    worker.run()
    assert not errors, errors
    assert results[0].profile == profile
    np.testing.assert_allclose(results[0].centers_xy[0, 0], (2.8, 5.8))


def test_common_scale_roundtrips_dataset_bundle_and_missingness(tmp_path):
    tracking = common_tracking(missing=True)
    dataset = dataset_from_tracking(tracking, video_identity(), initial_geometry={
        "reference_frame": 0, "reference_timestamp_s": 0.})
    assert dataset["scale"]["mm_per_px"] == .5
    assert dataset["scale"]["source"] == "single_common_reference_line"
    restored = tracking_from_dataset(dataset)
    np.testing.assert_allclose(restored.centers_xy, tracking.centers_xy, equal_nan=True)
    assert restored.profile == tracking.profile
    assert np.isnan(restored.centers_xy[2, 0]).all()
    path = save_tracking_bundle(tracking, tmp_path / "tracking.zip")
    reopened = load_tracking_bundle(path)
    assert reopened.profile == tracking.profile
    np.testing.assert_allclose(reopened.centers_xy, tracking.centers_xy, equal_nan=True)


def test_common_calibration_trial_initialization_matches_shared_comparison():
    from test_shared_video_measurement_invariants import compare, frozen_alignment

    from cervical_imu_lab.services.processing_geometry import restore_geometry
    from cervical_imu_lab.services.video_trial_geometry import trial_start_geometry
    from cervical_imu_lab.video.measurement_dataset import json_safe

    tracking = common_tracking()
    dataset = dataset_from_tracking(tracking, video_identity(), initial_geometry={
        "reference_frame": 0, "reference_timestamp_s": 0., "investigator_reviewed": True,
        "profile": {**json_safe(tracking.profile), "dimensions_verified": True}})
    alignment = frozen_alignment(start=.15)
    record = compare(dataset, alignment)
    provider = restore_geometry(trial_start_geometry(dataset, alignment))
    native = np.array([(p.x_mm, -p.y_mm) for p in provider.get_geometry().coordinates])
    np.testing.assert_allclose(native, record["spatial"]["video_positions_mm"][0])
    assert provider.describe()["scale"]["mm_per_px"] == .5


def test_crop_resize_preserves_common_reference_and_centres():
    reader = PreparedTrackingReader(_Reader(), PreprocessingConfig.preset(
        PreprocessingProfile.CLASSICAL_GRAY_CLAHE,
        roi_upright_xywh=(2, 1, 10, 8), output_size_wh=(20, 16)))
    factor = common_reference_pixel_scale(reader)
    assert factor == 2.
    profile = HolderGeometryProfile("calibrated", 10., 2., 3., sensor_ids=("S1",),
                                    reference_edge_length_px=4. * factor)
    native = np.array([[[[4., 3.], [4., 7.]]], [[[5., 4.], [5., 6.]]]])
    prepared = reader.coordinate_transform.upright_to_prepared(native)
    valid = np.ones((2, 1), bool)
    centers, angles = NeuralPointTrackerBackend._poses_from_endpoints(prepared, valid, profile)
    tracking = TrackingResult("klt", ("S1",), np.array([0, 1]), np.array([0., .04]),
                              prepared, centers, angles, np.ones((2, 1)), valid, profile)
    mapped = map_tracking_result_to_upright(tracking, reader)
    assert mapped.profile.reference_edge_length_px == 4.
    expected, _ = NeuralPointTrackerBackend._poses_from_endpoints(native, valid, mapped.profile)
    np.testing.assert_allclose(mapped.centers_xy, expected)
    np.testing.assert_allclose(mapped.endpoints_xy, native)


def test_nonuniform_resize_rejected_for_common_calibration():
    reader = PreparedTrackingReader(_Reader(), PreprocessingConfig.preset(
        PreprocessingProfile.CLASSICAL_GRAY_CLAHE,
        roi_upright_xywh=(2, 1, 10, 8), output_size_wh=(20, 20)))
    with pytest.raises(ValueError, match="aspect-preserving"):
        common_reference_pixel_scale(reader)


def test_reference_line_draw_persistence_and_validation(mapped_tab, tmp_path):
    tab = mapped_tab
    before = deepcopy(tab.canvas.annotation_edges())
    tab.show_frame(6)
    video_reference_edge.begin(tab)
    assert tab._frame_index == tab._annotation_frame_index == 0
    assert not tab.track_button.isEnabled()
    video_reference_edge.clicked(tab, (-1., 10.))
    assert tab._reference_edge_clicks == []
    video_reference_edge.clicked(tab, (20., 20.))
    video_reference_edge.clicked(tab, (20., 40.))
    assert tab.holder_profile().reference_edge_length_px == 20.
    for key in before:
        np.testing.assert_equal(before[key], tab.canvas.annotation_edges()[key])
    calibration = deepcopy(tab._reference_edge_calibration)
    path = save_video_setup(tab, tmp_path / "calibrated")
    tab._reference_edge_calibration = None
    load_video_setup(tab, path)
    assert tab._reference_edge_calibration == calibration
    assert tab.holder_profile().reference_edge_length_px == 20.
    for key, value in (("video_sha256", "x" * 64), ("timestamp_s", 99.), ("frame_index", 1)):
        with pytest.raises(ValueError):
            video_reference_edge.restore(tab, {**calibration, key: value})
        assert tab._reference_edge_calibration == calibration
    tab.show_frame(3)
    assert tab.canvas._reference_scale_line is None


def test_backend_controls_hide_irrelevant_parameters_without_losing_values(mapped_tab):
    from cervical_imu_lab.ui.video_backend_controls import refresh

    tab = mapped_tab
    tab.patch_feature_spin.setValue(17)
    refresh(tab, "tapnext", reviewed=True, klt=False, smoothing=False)
    assert tab.patch_feature_spin.isHidden()
    assert tab.reference_lock_checkbox.isHidden()
    assert tab.use_temporal_smoothing_checkbox.isHidden()
    assert not tab.add_keyframe_button.isHidden()
    refresh(tab, "klt", reviewed=True, klt=True, smoothing=True)
    assert not tab.patch_feature_spin.isHidden()
    assert not tab.reference_lock_checkbox.isHidden()
    assert tab.patch_feature_spin.value() == 17


def test_canvas_reference_clicks_do_not_edit_sensor_edges(mapped_tab, qtbot):
    from PySide6.QtCore import QPointF, Qt

    tab = mapped_tab
    tab.resize(1300, 900)
    tab.show()
    qtbot.waitExposed(tab)
    before = deepcopy(tab.canvas.annotation_edges())
    video_reference_edge.begin(tab)
    for point in (QPointF(20., 20.), QPointF(20., 40.)):
        qtbot.mouseClick(tab.canvas.viewport(), Qt.MouseButton.LeftButton,
                        pos=tab.canvas.mapFromScene(point))
    assert tab.holder_profile().reference_edge_length_px == pytest.approx(20., abs=1.)
    for key in before:
        np.testing.assert_equal(tab.canvas.annotation_edges()[key], before[key])


def test_processing_video_overlay_matches_shared_results_and_is_display_only(shared_window, qtbot):
    window, run, _ = shared_window
    window._session_restoring = False
    tab = window.algorithm_tab
    tab.set_result(run)
    tab.set_active_trial("E1_1")
    overlay = tab.video_overlay
    qtbot.waitUntil(lambda: overlay.record is not None, timeout=10000)
    shared = window.video_tracking_tab._shared_comparison_records[0]
    assert overlay.record == shared
    np.testing.assert_allclose(overlay.curve[1], shared["spatial"]["video_positions_mm"])
    item = tab.trajectories.model().item(tab.trajectories.findData(VIDEO_TRAJECTORY))
    assert item.isEnabled()
    before = deepcopy(window.shared_video_registry.to_dict())
    from PySide6.QtCore import Qt

    item.setCheckState(Qt.CheckState.Checked)
    tab.trajectories.selectionChanged.emit()
    tab._update_frame(.1)
    assert window.shared_video_registry.to_dict() == before
    assert overlay.frame(-1.) is None
    tab.set_active_trial("E1_2")
    assert overlay.curve is None
    assert not item.isEnabled()


def test_processing_overlay_uses_native_nonzero_clock(shared_window, qtbot):
    from cervical_imu_lab.video.trial_alignment import capture_alignment

    window, original, _ = shared_window
    window._session_restoring = False
    tab = window.algorithm_tab
    registry = window.shared_video_registry
    source = registry.resolve(original.run_id, "E1_1")
    times = original.arrays["trial_native_time::E1_1"] + 2.
    alignment = capture_alignment("E1_1", times, "a" * 64,
        source["alignment"]["segment_start_s"], source["alignment"]["video_source"])
    run = replace(original, run_id="native-clock-test", time_s=times,
        arrays={**original.arrays, "trial_native_time::E1_1": times},
        context={**original.context, "trial_video_alignments": {"E1_1": alignment}})
    registry.bind(run.run_id, "E1_1", source["dataset"], alignment)
    tab.set_result(run)
    tab.set_active_trial("E1_1")
    qtbot.waitUntil(lambda: tab.video_overlay.record is not None, timeout=10000)
    assert tab.video_overlay.frame(0.) is None
    np.testing.assert_allclose(tab.video_overlay.frame(2.),
                               tab.video_overlay.record["spatial"]["video_positions_mm"][0])
