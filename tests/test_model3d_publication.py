"""Exact-revision 3D exports reuse saved acquisition-projection evidence."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from test_model3d_workspace import workspace as _workspace_fixture
from test_video_model3d_sidecar import _asset, _registration, _timeline_kwargs, _tracking

from cervical_imu_lab.services.model3d_figures import (
    capture_source,
    report_from_source,
    source_digest,
    validate_source,
)
from cervical_imu_lab.ui.model3d_figure_export import Model3DFigureExportPanel
from cervical_imu_lab.ui.model3d_overlap_panel import pair_heatmap_values
from cervical_imu_lab.video.model3d import (
    AnalyticalHolderSpec,
    Model3DDiagnosticBundle,
    build_analytical_holder_mesh,
    build_model_overlap_report,
    build_video_driven_pose_series,
)

workspace = _workspace_fixture


@pytest.fixture
def evidence(tmp_path):
    tracking = replace(
        _tracking(),
        metadata={
            "tracking_revision": {
                "id": "exact-revision",
                "mode": "forward_only",
                "inputs_sha256": "d" * 64,
            }
        },
    )
    asset = _asset(tmp_path)
    poses = build_video_driven_pose_series(
        tracking, asset, _registration(), source_video_sha256="8" * 64, **_timeline_kwargs()
    )
    mesh = build_analytical_holder_mesh(
        AnalyticalHolderSpec(width_mm=10, height_mm=20, depth_mm=2),
        asset_sha256=asset.asset_sha256,
    )
    report = build_model_overlap_report(poses, mesh, acquisition_image_size_px=(100, 100))
    bundle = Model3DDiagnosticBundle("a" * 64, "8" * 64, (100, 100), asset, mesh, poses, report)
    return bundle, tracking


def test_capture_roundtrip_same_engine_data_and_missingness(evidence):
    bundle, tracking = evidence
    source = capture_source(bundle, tracking)
    restored = json.loads(json.dumps(source, allow_nan=False))
    assert validate_source(restored) == source["source_sha256"]
    report = report_from_source(restored)
    assert report.report_sha256 == bundle.overlap.report_sha256
    assert not report.status.flags.writeable
    np.testing.assert_array_equal(report.pair_available, bundle.overlap.pair_available)
    for metric in ("duration", "covered_edge"):
        np.testing.assert_equal(
            pair_heatmap_values(report, metric)[1], pair_heatmap_values(bundle.overlap, metric)[1]
        )
    assert source["tracking_revision_id"] == "exact-revision"
    assert "registration" in source["manifest"]["poses"]
    assert "model_matrices" not in source["manifest"]["poses"]


def test_wrong_revision_and_tampered_values_fail_closed(evidence):
    bundle, tracking = evidence
    other = replace(
        tracking,
        metadata={
            "tracking_revision": {"id": "other-revision", "mode": "forward_only", "inputs_sha256": "d" * 64}
        },
    )
    with pytest.raises(ValueError):
        capture_source(bundle, other)
    source = capture_source(bundle, tracking)
    source["overlap"]["status"][0][0] = "clear"
    with pytest.raises(ValueError, match="changed"):
        report_from_source(source)
    source["source_sha256"] = source_digest(source)
    with pytest.raises(ValueError, match="provenance"):
        report_from_source(source)


def test_draft_label_and_frozen_metadata(evidence):
    bundle, tracking = evidence
    draft = {"enabled": True, "policy": "test", "inclusion_mask": [[True, False]]}
    tracking = replace(tracking, metadata={**tracking.metadata, "draft_calculations": draft})
    source = capture_source(bundle, tracking)
    assert "Draft — includes unreviewed predictions." in source["limitations"]
    draft["policy"] = "later-change"
    assert source["draft_calculations"]["policy"] == "test"
    source["limitations"].remove("Draft — includes unreviewed predictions.")
    source["source_sha256"] = source_digest(source)
    with pytest.raises(ValueError, match="Draft"):
        report_from_source(source)


def test_panel_exports_exact_data_and_never_overwrites(evidence, qtbot, tmp_path):
    bundle, tracking = evidence
    source = capture_source(bundle, tracking)
    original = deepcopy(source)
    panel = Model3DFigureExportPanel(source)
    qtbot.addWidget(panel)
    source["tracking_revision_id"] = "external-edit"
    panel.set_figure("3D-HEATMAP")
    assert panel.preview.tabs.currentIndex() == 1
    destination = panel.export_to_directory(tmp_path)
    assert (destination / "3D-HEATMAP.svg").is_file()
    assert (destination / "model_overlap_events.csv").is_file()
    assert json.loads((destination / "source.json").read_text(encoding="utf-8")) == original
    assert "not measured 3D" not in (destination / "3D-HEATMAP.svg").read_text(encoding="utf-8")
    assert "not measured 3D" in (destination / "source.json").read_text(encoding="utf-8")
    panel.set_figure("3D-EVENTS")
    second = panel.export_to_directory(tmp_path)
    assert second != destination
    assert (second / "model_overlap_frame_metrics.csv").is_file()
    assert panel.source == original


def test_workspace_freezes_source_and_exports_selected_figure(
    evidence, workspace, monkeypatch, qtbot, tmp_path
):
    bundle, tracking = evidence
    workspace.video._model3d_bundle = bundle
    monkeypatch.setattr(workspace, "_sidecar_matches", lambda **_: True)
    monkeypatch.setattr(workspace, "selected_tracking_result", lambda: tracking)
    monkeypatch.setattr(workspace.alignment_controller, "refresh", lambda: None)
    monkeypatch.setattr(workspace.review_controller, "refresh", lambda: None)
    workspace.refresh_sidecar()
    frozen = workspace.figure_source()
    assert frozen["tracking_revision_id"] == "exact-revision"
    workspace.refresh_sidecar()
    assert workspace.figure_source() == frozen
    workspace.analysis_panel.tabs.setCurrentIndex(1)
    scale = ((0., "#008877"), (3., "#9988aa"), (6., "#ff0000"))
    workspace.viewer.set_interference_scale(scale)
    scales = []
    from cervical_imu_lab.ui.model3d_figure_export import Model3DFigureExportPanel

    export = Model3DFigureExportPanel.export_to_directory

    def exact_scale(panel, directory):
        scales.append(panel.preview._interference_scale)
        return export(panel, directory)

    monkeypatch.setattr(Model3DFigureExportPanel, "export_to_directory", exact_scale)
    with qtbot.waitSignal(workspace.exportCompleted):
        target = workspace.export_figure(directory=tmp_path)
    assert scales == [scale]
    specification = json.loads((target / "figure_specification.json").read_text(encoding="utf-8"))
    assert specification["interference_scale"] == [list(row) for row in scale]
    assert workspace.viewer.interference_scale == scale
    assert (target / "3D-HEATMAP.svg").is_file()
    assert json.loads((target / "source.json").read_text(encoding="utf-8")) == frozen
    snapshot = workspace.figure_source()
    snapshot["tracking_revision_id"] = "caller edit"
    assert workspace.figure_source() == frozen
    monkeypatch.setattr(workspace, "_sidecar_matches", lambda **_: False)
    workspace.refresh_sidecar()
    assert workspace.figure_source() is None
    assert not workspace.export_figure_button.isEnabled()
