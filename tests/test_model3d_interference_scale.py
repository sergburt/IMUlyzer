"""Metric, grading, frozen evidence and live-view agreement."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from test_model3d_multi_model import inputs
from test_model3d_workspace import workspace as workspace_fixture

from cervical_imu_lab.services.model3d_figures import draw_heatmap, draw_timeline
from cervical_imu_lab.services.model3d_figures import capture_source, report_from_source
from cervical_imu_lab.ui.model3d_interference_scale import InterferenceScaleDialog
from cervical_imu_lab.ui.model3d_viewer import Model3DSeriesPoseProvider
from cervical_imu_lab.video.model3d import run_model3d_diagnostic_workflow
from cervical_imu_lab.video.model3d.grading import (
    DEFAULT_SCALE,
    UNKNOWN_COLOR,
    grade_values,
    holder_color,
    normalize_scale,
)
from cervical_imu_lab.video.model3d.overlap import _mask_pair_metrics
from cervical_imu_lab.video.model3d.persistence import (
    load_model_overlap_report_npz,
    save_model_overlap_report_npz,
)

workspace = workspace_fixture


@pytest.mark.parametrize("width", [0, 2, 4, 6])
@pytest.mark.parametrize("supersampling", [1, 2, 4])
def test_projected_parallel_overlap_thickness(width, supersampling):
    s = supersampling
    a = np.zeros((30 * s + 1, 40 * s + 1), np.uint8)
    b = np.zeros_like(a)
    a[5 * s : 25 * s + 1, 5 * s : 20 * s + 1] = 1
    b[5 * s : 25 * s + 1, (20 - width) * s : 35 * s + 1] = 1
    edge = np.array([[5.0, 5.0], [5.0, 25.0]])
    values = _mask_pair_metrics(a, b, edge, edge, np.zeros(2), s)
    assert values["overlap_depth_px"] == pytest.approx(width)
    # Symmetry, unlike a direction-dependent individual mapped-edge measurement.
    reverse = _mask_pair_metrics(b, a, edge, edge, np.zeros(2), s)
    assert reverse["overlap_depth_px"] == values["overlap_depth_px"]


def test_scale_boundaries_validation_and_unknown():
    assert grade_values([0, 3.999, 4, 6.999, 7, 9.999, 10, 100, np.nan, -1]).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, -1, -1]
    assert normalize_scale(list(reversed(DEFAULT_SCALE))) == DEFAULT_SCALE
    for invalid in (
        [],
        [(2, "#123456")],
        [(0, "red")],
        [(0, "#123456"), (0, "#abcdef")],
        [(0, "#123456"), (float("nan"), "#abcdef")],
    ):
        with pytest.raises(ValueError):
            normalize_scale(invalid)


@pytest.fixture
def bundle(tmp_path):
    tracking, request = inputs(tmp_path)
    return run_model3d_diagnostic_workflow(tracking, request)


def test_new_metric_roundtrip_legacy_and_provenance(bundle, tmp_path):
    report = bundle.overlap
    assert np.isfinite(report.projected_overlap_depth_mm[:2]).all()
    assert np.isnan(report.projected_overlap_depth_mm[2]).all()
    assert not report.projected_overlap_depth_mm.flags.writeable
    path = save_model_overlap_report_npz(report, tmp_path / "new.npz")
    restored = load_model_overlap_report_npz(path)
    assert restored.report_sha256 == report.report_sha256
    np.testing.assert_array_equal(restored.projected_overlap_depth_mm, report.projected_overlap_depth_mm)
    altered = replace(report, projected_overlap_depth_mm=report.projected_overlap_depth_mm + 1)
    assert altered.report_sha256 != report.report_sha256
    legacy = replace(report, projected_overlap_depth_mm=None)
    path = save_model_overlap_report_npz(legacy, tmp_path / "old.npz")
    assert load_model_overlap_report_npz(path).report_sha256 == legacy.report_sha256
    assert "projected_overlap_depth_mm" not in legacy.to_dict()
    assert holder_color(legacy, 0, "S1") == UNKNOWN_COLOR
    legacy_bundle = replace(bundle.base, overlap=legacy)
    assert report_from_source(capture_source(legacy_bundle)).report_sha256 == legacy.report_sha256


def test_unmeasured_cannot_be_finite(bundle):
    report = bundle.overlap
    depth = report.projected_overlap_depth_mm.copy()
    depth[2, 0] = 0
    with pytest.raises(ValueError, match="measured"):
        replace(report, projected_overlap_depth_mm=depth)


def test_millimetre_conversion_uses_common_scale(bundle):
    from cervical_imu_lab.video.model3d import build_model_overlap_report

    series = bundle.poses
    models = {sensor: bundle.models[key] for sensor, key in bundle.assignments.items()}
    doubled = replace(series, apparent_scale_px_per_mm=series.apparent_scale_px_per_mm * 2)
    report = build_model_overlap_report(
        doubled, bundle.mesh, holder_models=models, acquisition_image_size_px=(100, 100)
    )
    np.testing.assert_allclose(
        report.projected_overlap_depth_mm, bundle.overlap.projected_overlap_depth_mm / 2
    )
    scales = series.apparent_scale_px_per_mm.copy()
    scales[0, 0] *= 2
    report = build_model_overlap_report(
        replace(series, apparent_scale_px_per_mm=scales),
        bundle.mesh,
        holder_models=models,
        acquisition_image_size_px=(100, 100),
    )
    assert np.isnan(report.projected_overlap_depth_mm).all()


def test_viewer_timeline_heatmap_and_session_share_scale(workspace, bundle):
    panel = workspace
    report = replace(bundle.overlap, projected_overlap_depth_mm=np.array([[4.0], [0.0], [np.nan]]))
    digest = report.report_sha256
    provider = Model3DSeriesPoseProvider(bundle.poses, report, cad_asset=bundle.cad_asset)
    panel.viewer.set_pose_provider(provider)
    panel.viewer.show_synchronized_frame(frame_index=0, pts=0, timestamp_s=0)
    panel.analysis_panel.set_report(report)
    custom = ((0, "#008877"), (3, "#9988aa"), (6, "#ff0000"))
    panel.viewer.set_interference_scale(custom)
    assert panel.analysis_panel._interference_scale == custom
    snapshot = panel.viewer.current_render_snapshot()
    assert snapshot["S1"]["interference_color"] == "#9988aa"
    assert snapshot["S2"]["interference_color"] == "#9988aa"
    figure = Figure()
    ax = draw_timeline(figure, report, custom)
    marks = next(item for item in ax.collections if item.get_label() == "≥ 3 mm")
    np.testing.assert_allclose(marks.get_facecolors()[0], to_rgba("#9988aa"))
    figure = Figure()
    ax = draw_heatmap(figure, report, "depth", custom)
    plot = ax.images[0]
    assert plot.get_array()[0, 1] == 1
    np.testing.assert_allclose(plot.cmap(plot.norm(1)), to_rgba("#9988aa"))
    settings = panel.session_state()["display_settings"]
    panel.viewer.set_interference_scale(DEFAULT_SCALE)
    from PySide6.QtCore import QSignalBlocker
    with QSignalBlocker(panel.viewer):
        panel.restore_display_settings(settings)
    assert panel.viewer.interference_scale == custom
    assert panel.analysis_panel._interference_scale == custom
    assert report.report_sha256 == digest


def test_missing_partner_never_means_all_clear():
    report = SimpleNamespace(
        frame_indices=np.array([0]),
        sensor_pairs=(("S1", "S2"), ("S1", "S3")),
        measured_pair=np.array([[True, False]]),
        projected_overlap_depth_mm=np.array([[0.0, np.nan]]),
    )
    assert holder_color(report, 0, "S1") == UNKNOWN_COLOR
    report.projected_overlap_depth_mm[0, 0] = 10
    assert holder_color(report, 0, "S1") == DEFAULT_SCALE[-1][1]


def test_editor_add_remove_cancel_and_validation(qtbot):
    dialog = InterferenceScaleDialog()
    qtbot.addWidget(dialog)
    assert dialog.scale() == DEFAULT_SCALE
    dialog.add_row()
    assert dialog.scale()[-1][0] == 12
    dialog.table.selectRow(4)
    dialog.remove_row()
    assert dialog.scale() == DEFAULT_SCALE
    dialog.table.cellWidget(1, 0).setValue(0)
    dialog.accept()
    assert "unique" in dialog.error.text()
    dialog.reset_defaults()
    dialog.reject()
    assert dialog.result() == dialog.DialogCode.Rejected
