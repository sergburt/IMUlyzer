"""Presentation only: frozen overlap evidence is never mutated or reprojected."""

from __future__ import annotations

import os
from dataclasses import replace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from cervical_imu_lab.ui.model3d_overlap_panel import Model3DOverlapPanel, pair_heatmap_values
from cervical_imu_lab.video.model3d.overlap import (
    ModelOverlapEvent,
    ModelOverlapReport,
    ModelOverlapTrialSummary,
    OverlapThresholds,
)


def displayed_pixels(canvas):
    """Inspect what Qt displays, including its transient playhead overlay."""
    from PySide6.QtGui import QImage

    image = canvas.grab().toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    return np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.width(), 4).copy()


@pytest.fixture
def report():
    available = np.array([[True, True], [True, True], [False, True], [True, True]])
    measured = np.array([[True, False], [True, False], [False, False], [True, False]])
    values = np.array([[0.2, 0.9], [0.4, 0.8], [np.nan, 0.7], [0.3, 0.6]])
    fields = {
        name: values
        for name in (
            "silhouette_area_a_px2",
            "silhouette_area_b_px2",
            "intersection_area_px2",
            "covered_fraction_a",
            "covered_fraction_b",
            "silhouette_iou",
            "boundary_separation_px",
            "covered_edge_fraction_a",
            "covered_edge_fraction_b",
            "sensitivity_covered_edge_low",
            "sensitivity_covered_edge_high",
        )
    }
    event = ModelOverlapEvent("S1", "S2", 10, 11, 1.0, 1.1, 0.1, 2, 0.4, 0.4, "tracker_derived")
    summary = ModelOverlapTrialSummary(
        "S1",
        "S2",
        4,
        3,
        0,
        1,
        0,
        2,
        0.75,
        2 / 3,
        0.15,
        0.1,
        "insufficient_measured_coverage",
        "provisional_unvalidated",
    )
    return ModelOverlapReport(
        sensor_pairs=(("S1", "S2"), ("S2", "S3")),
        frame_indices=np.array([10, 11, 12, 15]),
        timestamps_s=np.array([1.0, 1.1, 1.2, 1.5]),
        pair_available=available,
        measured_pair=measured,
        model_only_pair=available & ~measured,
        evidence_class=np.array([["tracker_derived", "model_only"]] * 4),
        status=np.array(
            [
                ["projected_overlap_order_unknown", "model_only_indeterminate"],
                ["high_susceptibility_order_unknown", "model_only_indeterminate"],
                ["missing", "model_only_indeterminate"],
                ["clear", "model_only_indeterminate"],
            ]
        ),
        sensitivity_classification=np.full((4, 2), "not_requested"),
        model_consistency_state=np.array(
            [
                ["aabb_candidate_not_confirmed", "aabb_candidate_not_confirmed"],
                ["no_broad_phase_intersection", "no_broad_phase_intersection"],
                ["not_evaluated_missing", "no_broad_phase_intersection"],
                ["no_broad_phase_intersection", "no_broad_phase_intersection"],
            ]
        ),
        events=(event,),
        trial_summaries=(summary,),
        pose_series_sha256="a" * 64,
        mesh_sha256="b" * 64,
        thresholds=OverlapThresholds(),
        **fields,
    )


def test_heatmap_uses_saved_duration_and_excludes_model_only(report):
    sensors, matrix = pair_heatmap_values(report, "duration")
    assert sensors == ("S1", "S2", "S3")
    assert matrix[0, 1] == matrix[1, 0] == 0.15
    assert np.isnan(matrix[1, 2])
    assert np.isnan(matrix.diagonal()).all()
    _, fraction = pair_heatmap_values(report, "covered_edge")
    assert fraction[0, 1] == 0.4
    assert np.isnan(fraction[1, 2])
    with pytest.raises(ValueError):
        pair_heatmap_values(report, "invented")


def test_near_overlap_is_green_clear_without_rewriting_saved_report(qtbot, report):
    statuses = report.status.copy()
    statuses[0, 0] = "near_overlap"
    report = replace(report, status=statuses, thresholds=OverlapThresholds(high_covered_edge_fraction=0.4))
    before = report.report_sha256
    panel = Model3DOverlapPanel()
    qtbot.addWidget(panel)
    panel.set_report(report)
    collections = {item.get_label(): item for item in panel.timeline_figure.axes[0].collections}
    # This legacy report has category observations but no millimetre depths.
    assert len(collections["Unavailable / model-only"].get_offsets()) == report.status.size
    assert "rebuild sidecar" in panel.timeline_figure.axes[0].get_title()
    from matplotlib.figure import Figure
    from cervical_imu_lab.services.model3d_figures import draw_timeline

    categorical = draw_timeline(Figure(), report)
    collections = {item.get_label(): item for item in categorical.collections}
    assert "Near overlap" not in collections
    np.testing.assert_allclose(collections["Clear"].get_offsets(), [[1.0, 0], [1.5, 0]])
    assert "Missing" in collections
    assert "Model-only / indeterminate" in collections
    assert "not physical 3D penetration" in panel.timeline_canvas.toolTip()
    assert report.status[0, 0] == "near_overlap"
    assert report.report_sha256 == before


def test_event_click_seeks_exact_start_and_preserves_evidence(qtbot, report):
    panel = Model3DOverlapPanel()
    qtbot.addWidget(panel)
    panel.set_report(report)
    assert panel.event_table.rowCount() == 1
    assert panel.event_table.item(0, 5).text() == "tracker derived"
    assert "unknown" in panel.event_table.item(0, 6).text()
    with qtbot.waitSignal(panel.frameSeekRequested) as signal:
        panel.event_table.cellClicked.emit(0, 4)
    assert signal.args == [10]
    assert "Neither proves physical contact" in panel.interpretation.text()


def test_exact_frame_only_no_stale_playhead_or_claimed_model_contact(qtbot, report):
    panel = Model3DOverlapPanel()
    qtbot.addWidget(panel)
    panel.set_report(report)
    panel.set_frame(10)
    assert panel._playhead.get_visible()
    assert "2 unconfirmed bounding-box candidates" in panel.frame_status.text()
    panel.set_frame(13)
    assert not panel._playhead.get_visible()
    assert "No overlap observations" in panel.frame_status.text()
    panel.set_frame(12)
    assert "1 missing / 1 model-only" in panel.frame_status.text()
    panel.set_report(None)
    assert panel.event_table.rowCount() == 0
    assert "No overlap report" in panel.status_label.text()


def test_display_changes_leave_frozen_report_identical(qtbot, report):
    before = report.report_sha256
    panel = Model3DOverlapPanel()
    qtbot.addWidget(panel)
    panel.set_report(report)
    panel.tabs.setCurrentIndex(1)
    panel.metric_selector.setCurrentIndex(1)
    panel.set_frame(11)
    panel.tabs.setCurrentIndex(2)
    assert panel.report is report
    assert report.report_sha256 == before
    assert not report.covered_edge_fraction_a.flags.writeable
    assert "1 missing pair observations" in panel.status_label.text()
    assert "4 model-only pair observations" in panel.status_label.text()


def test_playback_paints_playhead_without_redrawing_all_observations(qtbot, report, monkeypatch):
    panel = Model3DOverlapPanel()
    qtbot.addWidget(panel)
    panel.resize(1000, 500)
    panel.set_report(report)
    panel.show()
    panel.timeline_canvas.draw()
    assert panel.timeline_canvas.playhead is panel._playhead
    calls = []
    monkeypatch.setattr(panel.timeline_canvas, "draw_idle", lambda: calls.append("full redraw"))
    panel.set_frame(10)
    panel.set_frame(11)
    panel.set_frame(13)
    assert calls == []


def test_hidden_workspace_defers_plots_and_renders_latest_report(qtbot, report, monkeypatch):
    panel = Model3DOverlapPanel(defer_hidden_rendering=True)
    qtbot.addWidget(panel)
    assert not panel.timeline_figure.axes
    panel.set_report(report)
    panel.set_frame(11)
    panel.tabs.setCurrentIndex(1)
    panel.metric_selector.setCurrentIndex(1)
    assert not panel.timeline_figure.axes
    assert not panel.heatmap_figure.axes
    panel.show()
    assert panel.timeline_figure.axes
    assert panel.heatmap_figure.axes
    assert panel._playhead.get_xdata()[0] == report.timestamps_s[1]
    panel.hide()
    panel.set_report(None)
    panel.show()
    assert panel._playhead is None
    assert panel.report is None


def test_video_pts_cursor_between_samples_survives_reopen_and_redraw(qtbot, report):
    from cervical_imu_lab.ui.style import COLORS

    before = report.report_sha256
    panel = Model3DOverlapPanel(defer_hidden_rendering=True)
    qtbot.addWidget(panel)
    panel.set_report(report)
    panel.set_frame(13, timestamp_s=1.347)  # Actual PTS, not frame-rate interpolation.
    panel.show()
    panel.timeline_canvas.draw()
    assert panel._playhead.get_visible()
    assert panel._playhead.get_xdata() == [1.347, 1.347]
    assert panel._playhead.get_color() == COLORS["orange"]
    assert "No overlap observations" in panel.frame_status.text()
    limits = panel._playhead.axes.get_xlim()
    panel.hide()
    panel.set_report(report)
    panel.show()
    panel.timeline_canvas.draw()
    assert panel._playhead.get_visible()
    assert panel._playhead.get_xdata() == [1.347, 1.347]
    assert panel._playhead.axes.get_xlim() == limits
    panel.tabs.setCurrentIndex(1)
    panel.set_frame(14, timestamp_s=1.402)
    panel.tabs.setCurrentIndex(0)
    panel.timeline_canvas.draw()
    assert panel._playhead.get_xdata() == [1.402, 1.402]
    assert report.report_sha256 == before
    panel.set_frame(None)
    assert not panel._playhead.get_visible()


def test_playhead_is_painted_over_timeline_and_moves_without_trails(qtbot, report):
    from matplotlib.colors import to_rgb

    from cervical_imu_lab.ui.style import COLORS

    panel = Model3DOverlapPanel()
    qtbot.addWidget(panel)
    panel.resize(1000, 500)
    panel.set_report(report)
    panel.show()
    panel.timeline_canvas.draw()
    panel.set_frame(13, timestamp_s=1.3)
    pixels = displayed_pixels(panel.timeline_canvas)
    color = np.asarray(to_rgb(COLORS["orange"])) * 255
    # A 1.2-pt line can be antialiased across two pixels with neither fully opaque.
    orange = np.all(np.abs(pixels[:, :, :3].astype(float) - color) < 45, axis=2)
    assert orange.sum() > 100
    panel.set_frame(14, timestamp_s=1.4)
    moved = displayed_pixels(panel.timeline_canvas)
    assert np.count_nonzero(np.any(moved != pixels, axis=2) & orange) > 100
    panel.set_frame(None)
    cleared = displayed_pixels(panel.timeline_canvas)
    assert not np.any(np.all(np.abs(cleared[:, :, :3].astype(float) - color) < 45, axis=2))


@pytest.mark.parametrize("depth", [False, True])
def test_streamed_csv_verification_checks_exact_bytes(tmp_path, report, depth):
    from cervical_imu_lab.video.model3d.persistence import (
        verify_model_overlap_csv_bundle,
        write_model_overlap_csv_bundle,
    )

    if depth:
        report = replace(report, projected_overlap_depth_mm=np.where(report.measured_pair, 2.5, np.nan))
    paths = write_model_overlap_csv_bundle(report, tmp_path)
    verify_model_overlap_csv_bundle(report, tmp_path)
    assert not (tmp_path / "regenerated_csv").exists()
    for path in paths.values():
        original = path.read_bytes()
        for changed in (original[:-1], original + b"unexpected", original.replace(b"\r\n", b"\n")):
            path.write_bytes(changed)
            with pytest.raises(ValueError, match="canonical numerical report"):
                verify_model_overlap_csv_bundle(report, tmp_path)
        path.write_bytes(original)
    verify_model_overlap_csv_bundle(report, tmp_path)


@pytest.mark.parametrize("initial_time", [None, 1.3])
def test_playhead_repaints_latest_frame_after_hidden_panel_is_reopened(qtbot, report, initial_time):
    from matplotlib.colors import to_rgb

    from cervical_imu_lab.ui.style import COLORS

    panel = Model3DOverlapPanel(defer_hidden_rendering=True)
    qtbot.addWidget(panel)
    panel.resize(1000, 500)
    panel.set_report(report)
    digest = report.report_sha256
    panel.set_frame(None if initial_time is None else 13, timestamp_s=initial_time)
    panel.show()
    qtbot.wait(50)
    before = displayed_pixels(panel.timeline_canvas)
    color = np.asarray(to_rgb(COLORS["orange"])) * 255
    old_line = np.all(np.abs(before[:, :, :3].astype(float) - color) < 45, axis=2)
    assert old_line.sum() == 0 if initial_time is None else old_line.sum() > 100

    panel.hide()
    panel.set_frame(14, timestamp_s=1.4)
    panel.show()
    qtbot.wait(50)  # No explicit draw: this is what collapse/reopen actually does.
    after = displayed_pixels(panel.timeline_canvas)
    new_line = np.all(np.abs(after[:, :, :3].astype(float) - color) < 45, axis=2)
    assert new_line.sum() > 100
    if initial_time is not None:
        assert np.count_nonzero(np.any(after != before, axis=2) & old_line) > 100
    assert report.report_sha256 == digest


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("tab", [0, 1, 2])
def test_playhead_survives_source_switch(qtbot, report, hidden, tab):
    from matplotlib.colors import to_rgb

    from cervical_imu_lab.ui.style import COLORS

    panel = Model3DOverlapPanel(defer_hidden_rendering=True)
    qtbot.addWidget(panel)
    panel.resize(1500, 300)
    panel.show()
    panel.set_report(report)
    panel.set_frame(13, timestamp_s=1.3)
    qtbot.wait(30)
    panel.tabs.setCurrentIndex(tab)
    if hidden:
        panel.hide()
    panel.set_report(None)
    panel.set_frame(None)
    next_report = replace(report, frame_indices=report.frame_indices + 1456,
                          timestamps_s=report.timestamps_s + 47.8)
    panel.set_report(next_report)
    panel.set_frame(1469, timestamp_s=48.970)
    panel.show()
    panel.tabs.setCurrentIndex(0)
    qtbot.wait(50)
    assert panel._playhead.get_visible()
    assert panel._playhead.get_xdata() == [48.970, 48.970]
    color = np.asarray(to_rgb(COLORS["orange"])) * 255
    pixels = displayed_pixels(panel.timeline_canvas)
    assert np.count_nonzero(np.all(np.abs(pixels[:, :, :3].astype(float) - color) < 45, axis=2)) > 50


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("pixel_ratio", [1, 2])
def test_new_sidecars_playhead_survives_renderer_refresh_without_blit_callbacks(
    qtbot, report, hidden, pixel_ratio,
):
    from matplotlib.colors import to_rgb

    from cervical_imu_lab.ui.style import COLORS

    panel = Model3DOverlapPanel(defer_hidden_rendering=True)
    qtbot.addWidget(panel)
    panel.resize(1000, 500)
    panel.show()
    canvas = panel.timeline_canvas
    canvas._set_device_pixel_ratio(pixel_ratio)
    color = np.asarray(to_rgb(COLORS["orange"])) * 255
    for revision in range(3):
        if hidden:
            panel.hide()
        panel.set_report(None)  # New mapping revision invalidates the sidecar.
        updated = replace(report, pose_series_sha256=str(revision + 1) * 64)
        digest = updated.report_sha256
        panel.set_frame(13, timestamp_s=1.3)
        panel.set_report(updated)  # Completed replacement sidecar.
        panel.show()
        qtbot.wait(30)
        # A native repaint must not depend on a previous animated/blitted Agg
        # buffer, or on draw_event callbacks having painted its cursor.
        with canvas.callbacks.blocked(signal="draw_event"):
            canvas.draw()
        canvas.update()
        pixels = displayed_pixels(canvas)
        mask = np.all(np.abs(pixels[:, :, :3].astype(float) - color) < 45, axis=2)
        assert mask.sum() > 100
        expected_x = panel._playhead.axes.transData.transform((1.3, 0))[0]
        display_ratio = canvas.grab().devicePixelRatio() / canvas.device_pixel_ratio
        assert abs(np.nonzero(mask)[1].mean() - expected_x * display_ratio) < 3
        # The cursor is UI state, never part of the frozen result/artwork.
        raw = np.asarray(canvas.buffer_rgba())
        assert not np.any(np.all(np.abs(raw[:, :, :3].astype(float) - color) < 45, axis=2))
        assert updated.report_sha256 == digest
        panel.set_frame(None)
        pixels = displayed_pixels(canvas)
        assert not np.any(np.all(np.abs(pixels[:, :, :3].astype(float) - color) < 45, axis=2))


@pytest.mark.parametrize("timestamp", [1.0, 1.3, 1.5])
def test_cursor_has_contrasting_halo_and_timestamp_tag(qtbot, report, timestamp):
    from matplotlib.colors import to_rgb

    from cervical_imu_lab.ui.style import COLORS

    panel = Model3DOverlapPanel()
    qtbot.addWidget(panel)
    panel.resize(1000, 300)
    panel.set_report(report)
    panel.set_frame(13, timestamp_s=timestamp)
    panel.show()
    panel.timeline_canvas.draw()
    image = displayed_pixels(panel.timeline_canvas)
    ax = panel._playhead.axes
    x = round(ax.transData.transform((timestamp, 0))[0])
    top = round(panel.timeline_figure.bbox.height - ax.bbox.y1)
    bottom = round(panel.timeline_figure.bbox.height - ax.bbox.y0)
    # Two contrasting outlines extend throughout the plot, not merely a few
    # orange legend/status pixels that can make a weak visibility test pass.
    strip = image[top + 35:bottom - 3, x - 4:x + 5, :3].astype(float)
    navy = np.array(to_rgb(COLORS["navy"])) * 255
    assert np.count_nonzero(np.any(np.all(np.abs(strip - navy) < 60, axis=2), axis=1)) > 50
    assert np.count_nonzero(np.any(np.all(strip > 240, axis=2), axis=1)) > 50
    # The timestamp tag remains within the axes at both interval ends, and
    # adds substantial dark area above the thin line. No change to saved Agg.
    tag_band = image[top + 3:top + 28, round(ax.bbox.x0):round(ax.bbox.x1), :3].astype(float)
    assert np.count_nonzero(np.all(np.abs(tag_band - navy) < 20, axis=2)) > 400
    frozen = np.asarray(panel.timeline_canvas.buffer_rgba()).copy()
    panel.set_frame(None)
    np.testing.assert_array_equal(panel.timeline_canvas.buffer_rgba(), frozen)


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("tab", [0, 1, 2])
def test_interference_scale_change_preserves_current_cursor_on_return(qtbot, report, hidden, tab):
    panel = Model3DOverlapPanel(defer_hidden_rendering=True)
    qtbot.addWidget(panel)
    panel.resize(1000, 400)
    panel.set_report(report)
    panel.show()
    panel.set_frame(13, timestamp_s=1.347)
    qtbot.wait(30)
    original_hash = report.report_sha256
    panel.tabs.setCurrentIndex(tab)
    if hidden:
        panel.hide()
    panel.set_interference_scale(((0, "#008080"), (3, "#ffff00"), (7, "#ff0000")))
    panel.show()
    panel.tabs.setCurrentIndex(0)
    qtbot.wait(30)
    assert panel._playhead is not None
    assert panel._playhead.get_visible()
    assert panel._playhead.get_xdata() == [1.347, 1.347]
    assert panel.timeline_canvas.playhead is panel._playhead
    pixels = displayed_pixels(panel.timeline_canvas)
    panel.set_frame(None)
    cleared = displayed_pixels(panel.timeline_canvas)
    assert np.count_nonzero(np.any(pixels != cleared, axis=2)) > 500
    assert report.report_sha256 == original_hash


def test_scale_change_is_not_a_report_replacement(qtbot, report, monkeypatch):
    panel = Model3DOverlapPanel(defer_hidden_rendering=True)
    qtbot.addWidget(panel)
    panel.set_report(report)
    panel.show()
    panel.set_frame(13, timestamp_s=1.347)
    qtbot.wait(30)
    line = panel._playhead
    event_item = panel.event_table.item(0, 0)
    panel.hide()
    replaced = []
    original = panel.set_report

    def record_replacement(value):
        replaced.append(value)
        original(value)

    monkeypatch.setattr(panel, "set_report", record_replacement)
    panel.set_interference_scale(((0, "#008080"), (7, "#ff0000")))
    assert replaced == []
    assert panel._playhead is line  # Keep old artwork/cursor coherent until rebuilt.
    assert panel.event_table.item(0, 0) is event_item
    panel.show()
    qtbot.wait(30)
    assert panel._playhead.get_visible()
    assert panel._playhead.get_xdata() == [1.347, 1.347]


def test_timeline_rebuild_restores_cursor_without_caller_reseeking(qtbot, report):
    panel = Model3DOverlapPanel()
    qtbot.addWidget(panel)
    panel.set_report(report)
    panel.set_frame(13, timestamp_s=1.347)
    panel._draw_timeline()
    assert panel._playhead.get_visible()
    assert panel._playhead.get_xdata() == [1.347, 1.347]


@pytest.mark.parametrize("size", [(10, 0), (0, 4)])
def test_cursor_creation_does_not_invert_zero_extent_plot_transform(qtbot, report, size):
    panel = Model3DOverlapPanel()
    qtbot.addWidget(panel)
    panel.set_report(report)
    panel.set_frame(13, timestamp_s=1.347)
    panel.timeline_figure.set_size_inches(*size, forward=False)
    # A collapsed splitter can leave this geometry in place during showEvent.
    # axvline used to raise LinAlgError before assigning the replacement cursor.
    panel._draw_timeline()
    assert panel._playhead.get_visible()
    assert panel._playhead.axes is panel.timeline_figure.axes[0]
    panel.timeline_figure.set_size_inches(10, 4, forward=False)
    panel.resize(1000, 400)
    panel.show()
    qtbot.wait(30)
    pixels = displayed_pixels(panel.timeline_canvas)
    panel.set_frame(None)
    cleared = displayed_pixels(panel.timeline_canvas)
    assert np.count_nonzero(np.any(pixels != cleared, axis=2)) > 500
