"""Focused UI-contract tests for the read-only synchronized model sidecar."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from cervical_imu_lab.ui.model3d_viewer import (
    HolderModelPose,
    Model3DFrame,
    Model3DSeriesPoseProvider,
    Model3DViewer,
)


@pytest.mark.parametrize(
    ("statuses", "expected"),
    [
        (["near_overlap"], "clear"),
        (["clear", "near_overlap"], "clear"),
        (["near_overlap", "missing"], "indeterminate"),
        (["near_overlap", "raster_limit_indeterminate"], "indeterminate"),
        (["near_overlap", "model_only_indeterminate"], "indeterminate"),
        (["near_overlap", "projected_overlap_order_unknown"], "projected_overlap"),
        (["near_overlap", "high_susceptibility_order_unknown"], "high_susceptibility"),
    ],
)
def test_near_overlap_is_not_a_warning_but_preserves_other_evidence(statuses, expected):
    assert Model3DSeriesPoseProvider._holder_susceptibility(statuses) == expected


@pytest.mark.parametrize("evidence", ["observed", "tracker_derived"])
def test_clear_and_legacy_near_overlap_models_are_green(evidence):
    green = (13, 148, 136)
    for status in ("clear", "near_overlap"):
        assert Model3DViewer._pose_color(HolderModelPose("S1", np.eye(4), evidence, status)) == green
    for status in ("indeterminate", "projected_overlap", "high_susceptibility"):
        assert Model3DViewer._pose_color(HolderModelPose("S1", np.eye(4), evidence, status)) != green
    assert Model3DViewer._pose_color(HolderModelPose("S1", np.eye(4), "model_only", "near_overlap")) != green


def test_legacy_near_overlap_is_not_listed_as_interfering_partner():
    report = SimpleNamespace(
        frame_indices=np.array([8]), sensor_pairs=(("S1", "S2"),),
        status=np.array([["near_overlap"]]), measured_pair=np.array([[True]]),
        model_only_pair=np.array([[False]]), covered_edge_fraction_a=np.array([[0.0]]),
        covered_edge_fraction_b=np.array([[0.0]]), thresholds=SimpleNamespace(validation_state="test"),
    )
    provider = object.__new__(Model3DSeriesPoseProvider)
    provider.overlap_report = report
    statuses, partners, events, _ = provider._overlap_for_row(8)
    assert statuses == {"S1": "clear", "S2": "clear"}
    assert not partners and not events
    assert report.status[0, 0] == "near_overlap"


class _Provider:
    def __init__(self) -> None:
        self.calls: list[tuple[int | None, int | None, float | None]] = []

    def frame_for(
        self,
        *,
        frame_index: int | None,
        pts: int | None,
        timestamp_s: float | None,
    ) -> Model3DFrame | None:
        self.calls.append((frame_index, pts, timestamp_s))
        if frame_index == 3:
            return Model3DFrame(
                frame_index=3,
                pts=103,
                timestamp_s=0.1,
                pose_mode="planar_2_5d",
                component_status={"xy": "observed", "depth": "assumed"},
                holders={
                    "S1": HolderModelPose(
                        "S1",
                        np.eye(4),
                        "observed",
                        susceptibility="near_overlap",
                    ),
                    "S2": HolderModelPose(
                        "S2",
                        np.eye(4),
                        "model_only",
                        susceptibility="order_ambiguous",
                    ),
                },
                overlap_events=("S1/S2 near overlap · order unknown",),
            )
        if frame_index == 4:
            return Model3DFrame(
                frame_index=4,
                pts=104,
                timestamp_s=0.133,
                holders={"S2": HolderModelPose("S2", None, "missing")},
            )
        return None


def test_model_view_replaces_frame_state_and_never_carries_missing_pose(qtbot) -> None:
    viewer = Model3DViewer()
    qtbot.addWidget(viewer)
    provider = _Provider()
    viewer.set_pose_provider(provider)

    viewer.show_synchronized_frame(frame_index=3, pts=103, timestamp_s=0.1)
    first = viewer.current_render_snapshot()
    assert first["S1"]["visible"] is True
    assert first["S1"]["evidence_state"] == "observed"
    assert first["S2"]["visible"] is True
    assert first["S2"]["evidence_state"] == "model_only"
    assert "order unknown" in viewer.overlap_status.text()
    assert "pose=planar_2_5d" in viewer.frame_status.text()
    assert "depth=assumed" in viewer.pose_assumptions_label.text()

    viewer.show_synchronized_frame(frame_index=4, pts=104, timestamp_s=0.133)
    second = viewer.current_render_snapshot()
    assert "S1" not in second
    assert second["S2"]["visible"] is False
    assert second["S2"]["transform"] is None

    viewer.show_synchronized_frame(frame_index=5, pts=105, timestamp_s=0.166)
    assert viewer.current_render_snapshot() == {}
    assert "no stale pose retained" in viewer.frame_status.text().lower()


def test_display_camera_settings_are_explicitly_non_scientific(qtbot) -> None:
    viewer = Model3DViewer()
    qtbot.addWidget(viewer)
    provider = _Provider()
    viewer.set_pose_provider(provider)
    viewer.show_synchronized_frame(frame_index=3, pts=103, timestamp_s=0.1)
    call_count = len(provider.calls)

    with qtbot.waitSignal(viewer.displaySettingsChanged, timeout=1000) as changed:
        viewer.azimuth_spin.setValue(25.0)

    assert len(provider.calls) == call_count
    assert changed.args is not None
    assert changed.args[0]["azimuth_deg"] == pytest.approx(25.0)
    assert changed.args[0]["scientific_overlap_camera_affected"] is False


def test_step_discovery_hash_and_review_state_are_investigator_visible(qtbot, tmp_path: Path) -> None:
    folder = tmp_path / "measurments" / "3D models"
    folder.mkdir(parents=True)
    step_path = folder / "Holder.STEP"
    step_path.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="ascii")

    viewer = Model3DViewer()
    qtbot.addWidget(viewer)
    assert viewer.discover_cad_source(tmp_path) == step_path.resolve()
    payload = viewer.cad_registration_payload()
    assert payload["step_path"] == str(step_path.resolve())
    assert len(str(payload["step_sha256"])) == 64
    assert payload["review_state"] == "unreviewed"
    assert payload["statistics_provisional"] is True
    assert viewer.cad_review_label.text() == "UNREVIEWED"

    viewer.cad_units_combo.setCurrentIndex(viewer.cad_units_combo.findData("mm"))
    viewer.cad_facing_combo.setCurrentIndex(viewer.cad_facing_combo.findData("front_to_camera"))
    viewer.cad_anterior_axis_combo.setCurrentIndex(viewer.cad_anterior_axis_combo.findData("+X"))
    viewer.cad_cranial_axis_combo.setCurrentIndex(viewer.cad_cranial_axis_combo.findData("+Y"))
    viewer.cad_point_spins["rear_edge_upper_xyz"][1].setValue(24.0)
    with qtbot.waitSignal(viewer.cadRegistrationReviewRequested, timeout=1000):
        viewer._review_cad_registration()
    assert viewer.cad_registration_payload()["review_state"] == "reviewed"
    assert viewer.cad_registration_payload()["statistics_provisional"] is False
    assert viewer.cad_review_label.text() == "REVIEWED"


def test_missing_pose_rejects_transform_at_contract_boundary() -> None:
    with pytest.raises(ValueError, match="stale transform"):
        HolderModelPose("S1", np.eye(4), "missing")


def test_cad_registration_review_rejects_coincident_edge_parallel_axes_and_units(
    qtbot, tmp_path: Path
) -> None:
    step_path = tmp_path / "Holder.step"
    step_path.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="ascii")
    viewer = Model3DViewer()
    qtbot.addWidget(viewer)
    viewer.set_cad_source(step_path, units="inch")
    viewer.cad_facing_combo.setCurrentIndex(viewer.cad_facing_combo.findData("front_to_camera"))
    viewer.cad_anterior_axis_combo.setCurrentIndex(viewer.cad_anterior_axis_combo.findData("+X"))
    viewer.cad_cranial_axis_combo.setCurrentIndex(viewer.cad_cranial_axis_combo.findData("-X"))

    viewer._review_cad_registration()
    assert viewer.cad_review_label.text() == "UNREVIEWED"
    status = viewer.frame_status.text().lower()
    assert "units must be explicitly mm or m" in status
    assert "rear-edge endpoints are coincident" in status
    assert "axes cannot be parallel" in status


def test_successful_cad_review_replaces_a_stale_facing_side_error(qtbot, tmp_path: Path) -> None:
    step_path = tmp_path / "Holder.step"
    step_path.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="ascii")
    viewer = Model3DViewer()
    qtbot.addWidget(viewer)
    viewer.set_cad_source(step_path, units="mm")
    viewer.cad_point_spins["rear_edge_upper_xyz"][1].setValue(24.0)
    viewer.cad_anterior_axis_combo.setCurrentIndex(
        viewer.cad_anterior_axis_combo.findData("+X")
    )
    viewer.cad_cranial_axis_combo.setCurrentIndex(
        viewer.cad_cranial_axis_combo.findData("+Y")
    )

    viewer._review_cad_registration()
    assert "facing side is unknown" in viewer.frame_status.text().lower()

    viewer.cad_facing_combo.setCurrentIndex(
        viewer.cad_facing_combo.findData("front_to_camera")
    )
    viewer._review_cad_registration()

    assert viewer.cad_registration_payload()["review_state"] == "reviewed"
    assert "reviewed and saved" in viewer.frame_status.text().lower()
    assert "facing side is unknown" not in viewer.frame_status.text().lower()


def test_cad_source_rejects_mismatched_declared_hash(qtbot, tmp_path: Path) -> None:
    step_path = tmp_path / "Holder.step"
    step_path.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="ascii")
    viewer = Model3DViewer()
    qtbot.addWidget(viewer)
    with pytest.raises(ValueError, match="does not match"):
        viewer.set_cad_source(step_path, units="mm", source_sha256="0" * 64)


def test_core_series_provider_preserves_pose_and_overlap_evidence() -> None:
    matrices = np.full((1, 2, 4, 4), np.nan, dtype=float)
    matrices[0, 0] = np.eye(4)
    series = SimpleNamespace(
        pose_series_sha256="a" * 64,
        sensor_ids=("S1", "S2"),
        frame_indices=np.asarray([8]),
        presentation_pts=np.asarray([308]),
        timestamps_s=np.asarray([0.266]),
        model_matrices=matrices,
        pose_available=np.asarray([[True, False]]),
        evidence=np.asarray([["tracker_derived", "missing"]]),
        configuration=SimpleNamespace(
            mode="planar_2_5d",
            fixed_pitch_rad=0.0,
            fixed_yaw_rad=0.0,
            default_depth_px=0.0,
        ),
        component_provenance={"image_xy": "measured", "depth": "assumed"},
    )
    report = SimpleNamespace(
        pose_series_sha256="a" * 64,
        frame_indices=np.asarray([8]),
        timestamps_s=np.asarray([0.266]),
        sensor_pairs=(("S1", "S2"),),
        status=np.asarray([["model_only_indeterminate"]]),
        measured_pair=np.asarray([[False]]),
        model_only_pair=np.asarray([[False]]),
        covered_edge_fraction_a=np.asarray([[np.nan]]),
        covered_edge_fraction_b=np.asarray([[np.nan]]),
        thresholds=SimpleNamespace(validation_state="provisional_unvalidated"),
    )
    provider = Model3DSeriesPoseProvider(series, report)

    frame = provider.frame_for(frame_index=8, pts=308, timestamp_s=0.266)
    assert frame is not None
    assert frame.pose_mode == "planar_2_5d"
    assert frame.holders["S1"].evidence_state == "tracker_derived"
    assert frame.holders["S1"].susceptibility == "indeterminate"
    assert frame.holders["S2"].transform is None
    assert frame.holders["S2"].evidence_state == "missing"
    assert "provisional_unvalidated" in frame.status
    with pytest.raises(ValueError, match="timestamp does not match"):
        provider.frame_for(frame_index=8, pts=308, timestamp_s=9.0)
    with pytest.raises(ValueError, match="pose PTS does not match"):
        provider.frame_for(frame_index=8, pts=999, timestamp_s=0.266)

    series.registration = SimpleNamespace(sensor_center_landmark="sensor")
    series.cad_asset_sha256 = "c" * 64
    asset = SimpleNamespace(
        asset_sha256="c" * 64,
        landmark=lambda name: SimpleNamespace(point_mm=(1.0, 2.0, 3.0)),
    )
    # The exact transformed CAD landmark, not the matrix translation or mesh centre.
    series.model_matrices[0, 0, :3, 3] = [10.0, 20.0, 30.0]
    bound = Model3DSeriesPoseProvider(series, report, cad_asset=asset)
    bound_frame = bound.frame_for(frame_index=8, pts=308, timestamp_s=0.266)
    assert bound_frame.holders["S1"].sensor_center_xyz == (11.0, 22.0, 33.0)
    assert bound_frame.holders["S2"].sensor_center_xyz is None
    assert bound_frame.mm_per_scene_unit is None
    series.configuration.projection_plane = "xy"
    series.apparent_scale_px_per_mm = np.array([[2.0, np.nan]])
    metric_provider = Model3DSeriesPoseProvider(series, report, cad_asset=asset)
    assert metric_provider.frame_for(frame_index=8, pts=308, timestamp_s=0.266).mm_per_scene_unit == 0.5
    series.apparent_scale_px_per_mm[0, 0] = 0
    assert Model3DSeriesPoseProvider(series, report, cad_asset=asset)._mm_per_scene_unit is None
    asset.asset_sha256 = "d" * 64
    with pytest.raises(ValueError, match="CAD asset does not match"):
        Model3DSeriesPoseProvider(series, report, cad_asset=asset)


def test_series_provider_rejects_mismatched_pose_or_pts_evidence() -> None:
    series = SimpleNamespace(
        pose_series_sha256="a" * 64,
        sensor_ids=("S1", "S2"),
        frame_indices=np.asarray([8]),
        presentation_pts=np.asarray([308]),
        timestamps_s=np.asarray([0.266]),
        model_matrices=np.repeat(np.eye(4)[None, None], 2, axis=1),
        pose_available=np.asarray([[True, True]]),
        evidence=np.asarray([["observed", "tracker_derived"]]),
        configuration=SimpleNamespace(
            mode="planar_2_5d",
            fixed_pitch_rad=0.0,
            fixed_yaw_rad=0.0,
            default_depth_px=0.0,
        ),
        component_provenance={"image_xy": "measured"},
    )
    report = SimpleNamespace(
        pose_series_sha256="b" * 64,
        frame_indices=np.asarray([8]),
        timestamps_s=np.asarray([999.0]),
        sensor_pairs=(("S1", "S2"),),
    )
    with pytest.raises(ValueError, match="another model-pose series"):
        Model3DSeriesPoseProvider(series, report)

    report.pose_series_sha256 = series.pose_series_sha256
    with pytest.raises(ValueError, match="PTS timeline"):
        Model3DSeriesPoseProvider(series, report)


def test_changing_step_or_units_clears_previous_mapping(qtbot, tmp_path: Path) -> None:
    first = tmp_path / "first.step"
    second = tmp_path / "second.step"
    first.write_text("ISO-10303-21;\nFIRST;\nEND-ISO-10303-21;\n", encoding="ascii")
    second.write_text("ISO-10303-21;\nSECOND;\nEND-ISO-10303-21;\n", encoding="ascii")
    viewer = Model3DViewer()
    qtbot.addWidget(viewer)
    viewer.set_cad_source(first, units="mm")
    viewer.cad_point_spins["rear_edge_upper_xyz"][1].setValue(24.0)
    viewer.cad_facing_combo.setCurrentIndex(viewer.cad_facing_combo.findData("front_to_camera"))
    viewer.cad_anterior_axis_combo.setCurrentIndex(viewer.cad_anterior_axis_combo.findData("+X"))
    viewer.cad_cranial_axis_combo.setCurrentIndex(viewer.cad_cranial_axis_combo.findData("+Y"))
    viewer._review_cad_registration()
    assert viewer.cad_registration_payload()["review_state"] == "reviewed"

    viewer.set_cad_source(second, units="mm")
    payload = viewer.cad_registration_payload()
    assert payload["review_state"] == "unreviewed"
    assert payload["rear_edge_lower_xyz"] == (0.0, 0.0, 0.0)
    assert payload["rear_edge_upper_xyz"] == (0.0, 0.0, 0.0)
    assert payload["facing_side"] == "unknown"
    assert payload["anterior_axis"] == "unknown"

    viewer.cad_point_spins["rear_edge_upper_xyz"][1].setValue(24.0)
    viewer.cad_units_combo.setCurrentIndex(viewer.cad_units_combo.findData("m"))
    payload = viewer.cad_registration_payload()
    assert payload["rear_edge_upper_xyz"] == (0.0, 0.0, 0.0)
    assert payload["review_state"] == "unreviewed"
