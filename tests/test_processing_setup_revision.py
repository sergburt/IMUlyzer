"""Setup presentation, mandatory diagnostics, and source-dependent anchors."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QLabel
from test_core_curve import _geometry, _orientation
from test_processing_calibration_scope import adapter_and_parameters
from test_processing_geometry import GeometryAdapter, mapping_provider

from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.estimation.curve import CurveConfig, estimate_external_curves
from cervical_imu_lab.services import PlaybackClock
from cervical_imu_lab.services.processing_geometry import capture_geometry, mapped_trial_reference
from cervical_imu_lab.ui.session_widget_state import capture_controls, restore_controls
from cervical_imu_lab.ui.tabs import AlgorithmLabTab


def test_setup_groups_labels_mandatory_uncertainty_and_legacy_choice_restore(qtbot, tmp_path):
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication

    QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    QApplication.instance().setFont(QFont("Segoe UI", 9))
    specs = CorpusWorkbenchAdapter._parameter_specs()
    tab = AlgorithmLabTab(specs, (), PlaybackClock(), tmp_path)
    qtbot.addWidget(tab)
    panel = tab.parameter_panel
    assert panel._widgets["reference_frame"].currentText() == "C7 gravity-aligned"
    tab.geometry_controls.bind(GeometryAdapter(), None)
    assert tab.geometry_controls.parentWidget() is panel.groups["Geometry"]
    assert tab.trajectories.parentWidget() is panel.groups["View"]
    assert tab.show_sensor_names.parentWidget() is panel.groups["View"]
    assert tab.calibration_source.isHidden() and tab.geometry_controls.displayed.isHidden()
    labels = {label.text() for label in panel.findChildren(QLabel)}
    assert not labels.intersection({"hyperparameter", "physical input", "solver"})
    assert panel._widgets["compute_uncertainty"].isHidden()
    panel.set_values({"compute_uncertainty": False})
    assert tab.parameter_values()["compute_uncertainty"] is True
    anchor = panel._widgets["geometry_reference"]
    assert [anchor.itemText(i) for i in range(anchor.count())] == [
        "Direction-aware extension", "Trial start", "Trial end"]
    panel.set_values({"geometry_reference": "trial end"})
    assert anchor.currentText() == "Trial end"
    assert panel.values()["geometry_reference"] == "trial end"
    # Legacy generic control states stored only visible text, with no item data.
    key = next(key for key, value in capture_controls(panel).items() if value.get("text") == "Trial end")
    restore_controls(panel, {key: {
        "kind": "combo", "text": "trial start", "data": None, "index": 1}})
    assert anchor.currentText() == "Trial start"
    # Explicit parameter restore also preserves the canonical value after a label-only rename.
    panel.set_values({"reference_frame": "C7 translated / gravity-aligned"})
    assert panel._widgets["reference_frame"].currentText() == "C7 gravity-aligned"
    tab.geometry_controls.video = SimpleNamespace(video_geometry_provider=mapping_provider)
    tab.geometry_controls.refresh(offer_draft=True)
    tab.geometry_controls.source.setCurrentIndex(1)
    assert not anchor.isEnabled()
    tab.geometry_controls.source.setCurrentIndex(0)
    assert anchor.isEnabled()
    from cervical_imu_lab.ui.style import workbench_stylesheet

    tab.setStyleSheet(workbench_stylesheet())
    tab.resize(1535, 900)
    tab.show()
    qtbot.wait(100)
    panel.grab().save(str(tmp_path / "setup-revised.png"))


def test_video_waits_for_play_or_explicit_scrub_and_never_autoplays_on_load(qtbot, tmp_path):
    import cv2
    from PySide6.QtMultimedia import QMediaPlayer

    from cervical_imu_lab.ui.tabs import VideoContextPanel

    path = tmp_path / "E1.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25., (160, 120))
    assert writer.isOpened()
    for frame in range(100):
        writer.write(np.full((120, 160, 3), frame * 2, dtype=np.uint8))
    writer.release()
    clock = PlaybackClock()
    clock.set_range(0, 3)
    panel = VideoContextPanel(clock, tmp_path)
    qtbot.addWidget(panel)
    panel.resize(500, 600)
    panel.show()
    panel.set_trial("E1_1")
    panel.load_video(path)
    sink = panel._video_widget.videoSink()
    qtbot.waitUntil(lambda: panel._player.mediaStatus() == QMediaPlayer.MediaStatus.LoadedMedia,
                    timeout=10000)
    qtbot.wait(150)
    assert not panel._priming_video and not panel._frame_requested
    assert panel._player.playbackState() != QMediaPlayer.PlaybackState.PlayingState
    panel.scrub_to(0.)
    qtbot.waitUntil(lambda: sink.videoFrame().isValid() and not panel._priming_video, timeout=10000)
    assert not clock.is_playing
    assert panel._player.playbackState() == QMediaPlayer.PlaybackState.PausedState
    clock.seek(.08)
    qtbot.waitUntil(lambda: abs(panel._player.position() - 80) <= 2, timeout=3000)
    qtbot.waitUntil(lambda: sink.videoFrame().startTime() >= 40000, timeout=3000)
    panel.set_trial("E1_2")
    panel.segment_start.setValue(1.)
    qtbot.waitUntil(lambda: sink.videoFrame().startTime() >= 1000000, timeout=3000)
    assert not clock.is_playing
    clock.play()
    qtbot.waitUntil(lambda: panel._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState)
    from cervical_imu_lab.ui.tabs import PlaybackControls

    transport = PlaybackControls(clock)
    qtbot.addWidget(transport)
    transport.scrubbed.connect(panel.scrub_to)
    transport._slider_moved(2000)
    assert not clock.is_playing
    qtbot.waitUntil(lambda: panel._player.playbackState() == QMediaPlayer.PlaybackState.PausedState)
    position = panel._player.position()
    measurement = clock.time
    qtbot.wait(300)
    assert panel._player.position() == position
    assert clock.time == measurement
    transport._slider_moved(2100)
    qtbot.wait(150)
    assert not clock.is_playing
    assert panel._player.playbackState() != QMediaPlayer.PlaybackState.PlayingState
    clock.play()
    qtbot.waitUntil(lambda: panel._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState)
    panel.set_trial("E1_1")
    assert not clock.is_playing
    assert panel._player.playbackState() != QMediaPlayer.PlaybackState.PlayingState
    panel._player.stop()


def test_video_anchor_uses_captured_alignment_not_workbook_choice_and_rejects_other_trial():
    adapter, values = adapter_and_parameters()
    provider = mapping_provider(reference_timestamp_s=10.75, reference_frame=258,
                                reference_timing={"trial_id": "E1_1", "scale": 1.5,
                                                  "offset_s": 10., "method": "investigator_manual"})
    request = SimpleNamespace(
        active_trial="E1_1", context={"processing_geometry": capture_geometry(provider)})
    config = adapter._analysis_config("E1_1", request, values)
    assert config.curve_reference_sample == "mapped_time"
    assert config.curve_reference_time_s == .5
    assert config.geometry_source_kind == "video_holder_geometry"
    assert config.compute_uncertainty
    assert adapter._analysis_config("E1_1", request, {**values, "geometry_reference": "trial end"}) == config
    with pytest.raises(ValueError, match="no exact mapped frame/time"):
        adapter._analysis_config("E1_2", request, values)
    with pytest.raises(ValueError, match="timing alignment"):
        mapped_trial_reference(mapping_provider(reference_timing={"trial_id": "E1_1"}), "E1_1")


@pytest.mark.parametrize("target", [.4, .45])
def test_exact_mapped_time_reconstruction_matches_dense_reference_without_endpoint_substitution(target):
    angles = np.linspace(0., .7, 11)[:, None] * np.array([[1., .75, .3, .1]])
    orientation, sagittal = _orientation(angles)
    config = CurveConfig(reference_sample="mapped_time", reference_time_s=target,
                         geometry_source_kind="video_holder_geometry")
    discrete, spline = estimate_external_curves(_geometry(), orientation, sagittal, config)
    # Independent fine native clock includes the requested reference exactly.
    dense_orientation, _ = _orientation(np.linspace(0., .7, 101)[:, None] * np.array([[1., .75, .3, .1]]))
    dense_discrete, dense_spline = estimate_external_curves(_geometry(), dense_orientation, sagittal, config)
    np.testing.assert_allclose(discrete.points_mm, dense_discrete.points_mm[::10], atol=1e-9)
    np.testing.assert_allclose(spline.points_mm, dense_spline.points_mm[::10], atol=1e-9)
    assert spline.diagnostics["curve_reference_time_s"] == target
    assert "not a validated confidence interval" in spline.diagnostics["uncertainty_limitations"]
    assert not any("workbook placement" in item for item in spline.assumptions)
    expected = np.array([(point.x_mm, point.y_mm) for point in _geometry().base_to_tip()])
    np.testing.assert_allclose(dense_spline.points_mm[round(target * 100)], expected, atol=1e-9)
    with pytest.raises(ValueError, match="outside this trial"):
        estimate_external_curves(_geometry(), orientation, sagittal, replace(config, reference_time_s=2.))


def test_recorded_run_all_estimators_share_mapped_time_and_save_uncertainty(tmp_path):
    from pathlib import Path
    from threading import Event

    from cervical_imu_lab.services import RunMode, RunRequest
    from cervical_imu_lab.services.estimator_branches import iter_estimator_branches
    from cervical_imu_lab.services.run_result_bundle import (
        export_run_result_bundle,
        load_run_result_bundle,
        run_result_semantic_sha256,
    )

    app = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(app.parent, app_root=app)
    params = {spec.key: spec.default for spec in adapter.parameter_specs()}
    params.update(compute_uncertainty=False, geometry_reference="trial end", preview_phase_samples=101)
    # Synthetic mapping fixture with real recorded IMU data; not an optical validation claim.
    provider = mapping_provider(reference_frame=1010, reference_timestamp_s=42.405,
                                reference_timing={"trial_id": "E1_1", "scale": 1., "offset_s": 42.,
                                                  "method": "investigator_manual_offset_unverified"})
    selected = ["causal_vqf", "offline_vqf", "complementary", "gyro_only"]
    request = RunRequest(9170, RunMode.COMMITTED, params, ("E1_1",), "E1_1", context={
        "processing_geometry": capture_geometry(provider),
        "processing_estimators": {"selected": selected, "primary": "causal_vqf"},
    })
    result = adapter.compute(request, Event(), lambda *_: None)
    children = iter_estimator_branches(result)
    assert len(children) == 4
    for branch in children.values():
        curve = branch.diagnostics["curve"]
        assert curve["geometry_source_kind"] == "video_holder_geometry"
        assert curve["curve_reference_sample"] == "mapped_time"
        assert curve["curve_reference_trial_time_s"] == pytest.approx(.405)
        assert curve["uncertainty_computed"] and branch.parameters["compute_uncertainty"]
        assert "not a validated confidence interval" in curve["uncertainty_limitations"]
        assert np.nanmax(branch.arrays["position_std_mm"]) > 0
        assert any("exact mapped frame 1010" in warning for warning in branch.warnings)
        assert not any("initial_coordinates.xlsx" in warning for warning in branch.warnings)
    saved = load_run_result_bundle(export_run_result_bundle(result, tmp_path / "mapped-run.zip"))
    assert run_result_semantic_sha256(saved) == run_result_semantic_sha256(result)
