"""Exercise actual installed PyVista/VTK camera APIs, not permissive mock setters."""

import numpy as np
import pytest
from PySide6.QtCore import Qt

from cervical_imu_lab.ui.model3d_viewer import HolderModelPose, Model3DFrame, Model3DViewer


@pytest.fixture
def rendered_viewer(qtbot, monkeypatch):
    pv = pytest.importorskip("pyvista")
    viewer = Model3DViewer()
    qtbot.addWidget(viewer)
    plotter = pv.Plotter(off_screen=True)
    # Keep real renderer/camera/actors; no OpenGL window or live application needed.
    monkeypatch.setattr(plotter, "render", lambda: None)
    actor = plotter.add_mesh(pv.Cube(), render=False)
    viewer._plotter = plotter
    viewer._actors = {"S1": actor}
    viewer._current_snapshot = {"S1": {"evidence_state": "tracker_derived"}}
    viewer._display_settings_changed()
    assert viewer.display_error_label.isHidden(), viewer.display_error_label.text()
    yield viewer, plotter, actor
    viewer.shutdown()


def assert_ok(viewer):
    assert viewer.display_error_label.isHidden(), viewer.display_error_label.text()


def test_projection_opacity_axes_grid_and_wireframe_reach_real_renderer(rendered_viewer):
    viewer, plotter, actor = rendered_viewer
    viewer.projection_combo.setCurrentIndex(viewer.projection_combo.findData("orthographic"))
    assert_ok(viewer)
    assert plotter.camera.GetParallelProjection()
    viewer.zoom_spin.setValue(2.0)
    scale = plotter.camera.parallel_scale
    viewer.opacity_spin.setValue(0.35)
    assert actor.GetProperty().GetOpacity() == pytest.approx(0.35)
    # Unrelated controls must not reset parallel zoom on each update.
    assert plotter.camera.parallel_scale == pytest.approx(scale)
    viewer.axes_checkbox.setChecked(False)
    assert not plotter.renderer.axes_widget.GetEnabled()
    viewer.axes_checkbox.setChecked(True)
    assert plotter.renderer.axes_widget.GetEnabled()
    viewer.grid_checkbox.setChecked(True)
    assert plotter.renderer.cube_axes_actor is not None
    viewer.grid_checkbox.setChecked(False)
    assert plotter.renderer.cube_axes_actor is None
    viewer.wireframe_checkbox.setChecked(True)
    assert actor.GetProperty().GetRepresentationAsString() == "Wireframe"
    viewer.wireframe_checkbox.setChecked(False)
    assert actor.GetProperty().GetRepresentationAsString() == "Surface"
    viewer.projection_combo.setCurrentIndex(viewer.projection_combo.findData("perspective"))
    assert not plotter.camera.GetParallelProjection()
    angle = plotter.camera.view_angle
    viewer.zoom_spin.setValue(4.0)
    assert plotter.camera.view_angle == pytest.approx(angle / 2)
    assert_ok(viewer)


@pytest.mark.parametrize("name", ["azimuth", "elevation", "roll"])
def test_repeated_angle_edits_are_increments_not_absolute_setter_deltas(rendered_viewer, name):
    viewer, plotter, _ = rendered_viewer
    expected = plotter.camera.copy()
    control = getattr(viewer, f"{name}_spin")
    for value, delta in ((10, 10), (20, 10), (-5, -25), (0, 5)):
        getattr(expected, name.capitalize())(delta)
        expected.OrthogonalizeViewUp()
        control.setValue(value)
        np.testing.assert_allclose(plotter.camera.position, expected.position, atol=1e-10)
        np.testing.assert_allclose(plotter.camera.up, expected.up, atol=1e-10)
        assert_ok(viewer)


@pytest.mark.parametrize(
    ("plane", "normal"), [("xy", (0, 0, 1)), ("xz", (0, -1, 0)), ("yz", (1, 0, 0))]
)
def test_plane_buttons_align_normal_flip_and_preserve_scientific_snapshot(
    rendered_viewer, qtbot, plane, normal
):
    viewer, plotter, _ = rendered_viewer
    before = viewer.current_render_snapshot()
    qtbot.mouseClick(viewer.plane_buttons[plane], Qt.MouseButton.LeftButton)
    np.testing.assert_allclose(-np.asarray(plotter.camera.direction), normal, atol=1e-10)
    assert plotter.camera.GetParallelProjection()
    qtbot.mouseClick(viewer.flip_view_button, Qt.MouseButton.LeftButton)
    np.testing.assert_allclose(np.asarray(plotter.camera.direction), normal, atol=1e-10)
    assert viewer.current_render_snapshot() == before
    assert viewer.display_settings()["scientific_overlap_camera_affected"] is False
    assert_ok(viewer)


def test_restore_and_fit_keep_direction_and_reset_preserves_display_toggles(rendered_viewer):
    viewer, plotter, _ = rendered_viewer
    viewer.align_view("xz", flipped=True)
    viewer.azimuth_spin.setValue(20)
    viewer.elevation_spin.setValue(15)
    viewer.roll_spin.setValue(12)
    viewer.zoom_spin.setValue(2)
    saved = viewer.display_settings()
    position, up, scale = plotter.camera.position, plotter.camera.up, plotter.camera.parallel_scale
    viewer.align_view("yz")
    viewer.set_display_settings(saved)
    np.testing.assert_allclose(plotter.camera.position, position)
    np.testing.assert_allclose(plotter.camera.up, up)
    assert plotter.camera.parallel_scale == pytest.approx(scale)
    direction = plotter.camera.direction
    viewer.fit_camera()
    np.testing.assert_allclose(plotter.camera.direction, direction)
    assert viewer.zoom_spin.value() == 1.0
    viewer.wireframe_checkbox.setChecked(True)
    viewer.reset_camera()
    assert viewer.display_settings()["view_plane"] == "iso"
    assert viewer.azimuth_spin.value() == viewer.elevation_spin.value() == viewer.roll_spin.value() == 0
    assert viewer.wireframe_checkbox.isChecked()
    assert_ok(viewer)


def test_xy_projection_matches_video_right_and_down_without_reflecting_geometry(rendered_viewer):
    viewer, plotter, actor = rendered_viewer
    matrix = actor.GetMatrix()
    before = np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])

    def projected(point):
        plotter.renderer.SetWorldPoint(*point, 1.0)
        plotter.renderer.WorldToDisplay()
        return np.array(plotter.renderer.GetDisplayPoint())

    def assert_video_axes():
        origin = projected((0, 0, 0))
        right = projected((0.25, 0, 0)) - origin
        down_point = viewer._display_transform(np.eye(4)) @ [0, 0.25, 0, 1]
        down = projected(down_point[:3]) - origin
        assert right[0] > 0
        # VTK display Y is bottom-up, opposite to video/screenshot pixel rows.
        assert down[1] < 0
        assert abs(right[1]) < 1e-8 and abs(down[0]) < 1e-8
        assert projected((0, 0.25, 0))[1] > origin[1]  # Display +Y is now upward.

    viewer.align_view("xy")
    assert_video_axes()
    saved = viewer.display_settings()
    viewer.fit_camera()
    assert_video_axes()
    viewer.align_view("yz")
    viewer.set_display_settings(saved)
    assert_video_axes()
    # Old view settings acquire the corrected video convention on restore too.
    viewer.set_display_settings({"view_plane": "xy", "projection": "orthographic"})
    assert_video_axes()
    after = actor.GetMatrix()
    np.testing.assert_array_equal(
        [[after.GetElement(i, j) for j in range(4)] for i in range(4)], before
    )
    assert_ok(viewer)


def test_renderer_failure_is_visible_not_silently_ignored(rendered_viewer, monkeypatch):
    viewer, plotter, _ = rendered_viewer

    def fail():
        raise RuntimeError("test renderer error")

    monkeypatch.setattr(plotter, "enable_parallel_projection", fail)
    viewer.projection_combo.setCurrentIndex(viewer.projection_combo.findData("orthographic"))
    assert not viewer.display_error_label.isHidden()
    assert "test renderer error" in viewer.display_error_label.text()


def test_real_offscreen_render_changes_when_view_controls_change(rendered_viewer, monkeypatch):
    viewer, plotter, _ = rendered_viewer
    monkeypatch.setattr(plotter, "render", lambda: type(plotter).render(plotter))
    plotter.window_size = (320, 240)
    viewer.align_view("xy")
    plotter.show(auto_close=False, interactive=False)
    before = plotter.screenshot(return_img=True)
    viewer.azimuth_spin.setValue(35)
    after = plotter.screenshot(return_img=True)
    assert before.shape == after.shape == (240, 320, 3)
    assert np.count_nonzero(before != after) > 1000
    assert_ok(viewer)


def test_planes_are_display_only_and_do_not_change_camera_fit_bounds(rendered_viewer):
    viewer, plotter, _ = rendered_viewer
    before = np.array(plotter.bounds)
    camera = tuple(plotter.camera.position)
    viewer.planes_checkbox.setChecked(True)
    assert set(viewer._plane_actors) == {"XY", "XZ", "YZ"}
    for actor in viewer._plane_actors.values():
        assert actor.GetVisibility() and not actor.GetUseBounds() and not actor.GetPickable()
    np.testing.assert_allclose(plotter.bounds, before)
    np.testing.assert_allclose(plotter.camera.position, camera)
    ids = [id(actor) for actor in viewer._plane_actors.values()]
    viewer.planes_checkbox.setChecked(False)
    assert all(not actor.GetVisibility() for actor in viewer._plane_actors.values())
    viewer.planes_checkbox.setChecked(True)
    assert ids == [id(actor) for actor in viewer._plane_actors.values()]
    assert_ok(viewer)


def test_fix_s8_centres_landmark_and_preserves_geometry_missingness_and_playback(rendered_viewer):
    import pyvista as pv

    viewer, plotter, _ = rendered_viewer
    viewer._actors["S8"] = plotter.add_mesh(pv.Cube(), render=False)
    local_centre = np.array([1.0, 2.0, 3.0, 1.0])

    def frame(index, shift=0.0, s8_evidence="tracker_derived"):
        holders = {}
        for sensor, x in (("S1", 10.0), ("S8", 30.0)):
            matrix = np.eye(4)
            matrix[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
            matrix[:3, 3] = np.array([x, 20, 40]) + shift
            holders[sensor] = HolderModelPose(
                sensor, None if sensor == "S8" and s8_evidence == "missing" else matrix,
                s8_evidence if sensor == "S8" else "tracker_derived",
                sensor_center_xyz=tuple((matrix @ local_centre)[:3]),
            )
        return Model3DFrame(frame_index=index, pts=index, timestamp_s=index / 30, holders=holders)

    source = frame(1)
    original = source.holders["S8"].transform.copy()
    viewer._replace_frame(source)
    viewer.fix_s8_checkbox.setChecked(True)
    shown = viewer.current_render_snapshot()
    np.testing.assert_allclose((shown["S8"]["display_transform"] @ local_centre)[:3], 0)
    np.testing.assert_allclose((shown["S1"]["display_transform"] @ local_centre)[:3], [-20, 0, 0])
    np.testing.assert_array_equal(shown["S8"]["transform"], original)
    np.testing.assert_array_equal(source.holders["S8"].transform, original)
    actor_matrix = viewer._actors["S8"].GetUserMatrix()
    rendered = np.array([[actor_matrix.GetElement(i, j) for j in range(4)] for i in range(4)])
    np.testing.assert_allclose((rendered @ local_centre)[:3], 0)
    basis = np.diag([1.0, -1.0, -1.0, 1.0])
    np.testing.assert_array_equal(rendered[:3, :3], (basis @ original)[:3, :3])
    assert np.linalg.det(rendered[:3, :3]) == pytest.approx(np.linalg.det(original[:3, :3]))
    viewer._replace_frame(frame(2, 7.0))
    np.testing.assert_allclose(viewer.current_render_snapshot()["S8"]["display_transform"],
                               shown["S8"]["display_transform"])
    for evidence in ("missing", "model_only"):
        viewer._replace_frame(frame(3, s8_evidence=evidence))
        assert all(not row["visible"] for row in viewer.current_render_snapshot().values())
        assert all(not actor.GetVisibility() for actor in viewer._actors.values())
        assert not viewer.fix_s8_status.isHidden()
    viewer._replace_frame(source)
    assert viewer.fix_s8_status.isHidden()
    viewer.fix_s8_checkbox.setChecked(False)
    np.testing.assert_array_equal(
        viewer.current_render_snapshot()["S8"]["display_transform"], basis @ original
    )
    assert_ok(viewer)


def test_new_overlay_options_restore_and_older_settings_default_off(rendered_viewer):
    viewer, _, _ = rendered_viewer
    viewer.planes_checkbox.setChecked(True)
    viewer.fix_s8_checkbox.setChecked(True)
    saved = viewer.display_settings()
    viewer.set_display_settings({"view_plane": "xy"})
    assert not viewer.planes_checkbox.isChecked() and not viewer.fix_s8_checkbox.isChecked()
    viewer.set_display_settings(saved)
    assert viewer.planes_checkbox.isChecked() and viewer.fix_s8_checkbox.isChecked()
    assert not viewer.fix_s8_status.isHidden()  # No frame; never invent an origin.


def test_metric_scene_uses_common_scale_y_up_and_grid_refreshes_with_fix_s8(rendered_viewer):
    import pyvista as pv

    viewer, plotter, _ = rendered_viewer
    viewer._actors["S8"] = plotter.add_mesh(pv.Cube(), render=False)
    holders = {}
    for sensor, point in (("S1", [20, 60, 8]), ("S8", [20, 100, 8])):
        matrix = np.eye(4)
        matrix[:3, :3] *= 2  # Two pixels per CAD millimetre, shared across holders.
        matrix[:3, 3] = point
        holders[sensor] = HolderModelPose(sensor, matrix, "tracker_derived", sensor_center_xyz=tuple(point))
    source = Model3DFrame(1, 1, 0.1, holders=holders, mm_per_scene_unit=0.5)
    viewer.grid_checkbox.setChecked(True)
    viewer._replace_frame(source)
    axes = plotter.renderer.cube_axes_actor
    assert axes.GetXTitle() == "X (mm)" and axes.GetYTitle() == "Y (mm)"
    viewer.fix_s8_checkbox.setChecked(True)
    shown = viewer.current_render_snapshot()
    np.testing.assert_allclose(shown["S8"]["display_transform"][:3, 3], [0, 0, 0])
    np.testing.assert_allclose(shown["S1"]["display_transform"][:3, 3], [0, 20, 0])
    np.testing.assert_allclose(np.linalg.svd(shown["S1"]["display_transform"][:3, :3])[1], [1, 1, 1])
    np.testing.assert_allclose(axes.GetBounds(), plotter.bounds)
    np.testing.assert_array_equal(source.holders["S8"].transform[:3, 3], [20, 100, 8])
    assert viewer.units_status.isHidden()
    viewer._replace_frame(Model3DFrame(2, 2, 0.2, holders=holders))
    assert axes.GetXTitle() == "X (px)"
    assert not viewer.units_status.isHidden()
    assert_ok(viewer)
