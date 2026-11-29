"""Planar setup stays explicit, hash-bound and independent of OpenGL."""

from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QFormLayout

from cervical_imu_lab.ui.model3d_alignment_panel import Model3DAlignmentPanel, _feature_edges


@pytest.fixture
def panel(qtbot):
    widget = Model3DAlignmentPanel()
    qtbot.addWidget(widget)
    widget.resize(420, 640)
    widget.show()
    mesh = SimpleNamespace(
        vertices_mm=np.array([[0, 0, 0], [20, 0, 0], [20, 12, 0], [0, 12, 0]], dtype=float),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
        mesh_sha256="a" * 64,
    )
    widget.set_mesh(mesh, sensor_center_mm=[10, 6, 0])
    widget.set_mapping(
        {
            "frame_index": 12,
            "timestamp_s": 0.4,
            "video_sha256": "b" * 64,
            "tracking_revision_id": "revision-one",
            "mm_per_px": 0.2,
        }
    )
    return widget


def select_edge(panel, qtbot):
    panel.pick_mode_combo.setCurrentIndex(panel.pick_mode_combo.findData("edge"))
    points = panel.edge_picker.screen_points()
    midpoint = (points[0] + points[1]) / 2
    qtbot.mouseClick(panel.edge_picker, Qt.MouseButton.LeftButton, pos=QPoint(*midpoint.astype(int)))


def test_setup_buttons_have_left_column_labels(panel):
    form = panel.findChild(QFormLayout)
    for button, text in (
        (panel.models_button, "3D model per sensor"),
        (panel.interference_scale_button, "Interference scale"),
    ):
        label = form.labelForField(button)
        assert label is not None and label.text() == text
        row, role = form.getWidgetPosition(button)
        assert role == QFormLayout.ItemRole.FieldRole
        assert form.itemAt(row, QFormLayout.ItemRole.LabelRole).widget() is label


def test_only_feature_edges_are_pickable_not_triangle_diagonal(panel):
    edges = _feature_edges(panel.edge_picker.vertices, panel.edge_picker.faces)
    assert set(edges) == {(0, 1), (1, 2), (2, 3), (0, 3)}
    assert panel.projection_combo.count() == 3
    assert all(not panel.projection_combo.itemIcon(i).isNull() for i in range(3))


def test_click_selects_and_reverses_direction_and_confirms_exact_context(panel, qtbot):
    assert not panel.confirm_button.isEnabled()
    select_edge(panel, qtbot)
    assert panel.confirm_button.isEnabled()
    first = panel.state()["mapped_model_edge_mm"]
    select_edge(panel, qtbot)
    assert panel.state()["mapped_model_edge_mm"] == first[::-1]
    with qtbot.waitSignal(panel.confirmRequested) as emitted:
        qtbot.mouseClick(panel.confirm_button, Qt.MouseButton.LeftButton)
    assert emitted.args[0]["reference_identity"]["tracking_revision_id"] == "revision-one"
    assert emitted.args[0]["sensor_center_mm"] == [10, 6, 0]
    assert emitted.args[0]["forward_back_offset_mm"] == 0


def test_projection_changes_reset_edge_and_explain_fixed_normal(panel, qtbot):
    select_edge(panel, qtbot)
    panel.projection_combo.setCurrentIndex(1)
    assert panel.state()["mapped_model_edge_mm"] is None
    assert not panel.confirm_button.isEnabled()
    assert "−Y" in panel.offset_spin.toolTip()
    assert "not viewer camera" in panel.offset_spin.toolTip()
    assert "cannot be inferred" in panel.offset_spin.toolTip()


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
@pytest.mark.parametrize("selector_already_restored", [False, True])
def test_blocked_session_restore_reconciles_projection_without_losing_edge(
    panel, qtbot, plane, selector_already_restored,
):
    from cervical_imu_lab.ui.session_widget_state import blocked_tree

    saved = panel.state()
    saved.update(
        projection_plane=plane,
        cad_edge_vertex_indices=[0, 2],
        mapped_model_edge_mm=panel.edge_picker.vertices[[0, 2]].tolist(),
    )
    # Restart creates a fresh picker; generic widget restoration may already
    # have set the selector, without delivering currentIndexChanged.
    other = "YZ" if plane == "XY" else "XY"
    panel.projection_combo.setCurrentIndex(panel.projection_combo.findData(other))
    changes, builds = [], []
    panel.alignmentChanged.connect(changes.append)
    panel.confirmRequested.connect(builds.append)
    panel.hide()
    with blocked_tree(panel):
        if selector_already_restored:
            panel.projection_combo.setCurrentIndex(panel.projection_combo.findData(plane))
        panel.restore_state(saved)
    panel.show()
    qtbot.wait(10)
    assert panel.projection_combo.currentData() == plane
    assert panel.edge_picker.plane == plane
    assert panel.edge_picker.selected_edge == (0, 2)
    assert panel.state() == saved
    assert not changes and not builds
    # Repeated restoration / expanding Setup must not lose the mapping either.
    panel.restore_state(saved)
    panel.hide()
    panel.show()
    assert panel.edge_picker.plane == plane
    assert panel.state() == saved
    assert not changes and not builds


def test_requested_explanatory_text_is_not_in_panel_labels(panel):
    from PySide6.QtWidgets import QLabel

    labels = "\n".join(label.text() for label in panel.findChildren(QLabel))
    for removed in ("Planar, video-driven", "Camera → holder", "Depth does not", "First mapping frame"):
        assert removed not in labels
    assert panel.state()["reference_identity"]["frame_index"] == 12


def test_missing_landmark_scale_or_review_blocks_build(panel, qtbot):
    select_edge(panel, qtbot)
    panel._sensor_center = None
    panel.set_mapping({"frame_index": 0})
    assert not panel.confirm_button.isEnabled()
    assert "sensor-centre landmark" in panel.status_label.text()
    assert "metric scale" in panel.status_label.text()
    panel.set_readiness("Selected revision has no valid mapped edges.")
    assert "no valid mapped edges" in panel.status_label.text()


def test_busy_prevents_duplicate_confirm_and_editing(panel, qtbot):
    select_edge(panel, qtbot)
    panel.set_busy(True)
    assert not panel.confirm_button.isEnabled()
    assert not panel.edge_picker.isEnabled()
    assert not panel.projection_combo.isEnabled()
    assert not panel.rotation_spin.isEnabled()
    panel.set_busy(False)
    assert panel.confirm_button.isEnabled()
    assert panel.rotation_spin.isEnabled()


def test_build_progress_survives_refresh_but_not_next_build(panel):
    saved = panel.state()
    panel.set_busy(True)
    panel.set_build_progress("Overlap · 120/3,332 frames")
    panel.set_busy(True)
    panel.set_readiness("Waiting")
    assert panel.status_label.text() == "Building sidecar… · Overlap · 120/3,332 frames"
    assert panel.state() == saved
    panel.set_busy(False)
    assert "Overlap" not in panel.status_label.text()
    panel.set_build_progress("Late progress")
    panel.set_busy(True)
    assert panel.status_label.text() == "Building sidecar…"


def test_save_restore_keeps_exact_mesh_binding_and_does_not_trust_saved_landmark(panel, qtbot):
    select_edge(panel, qtbot)
    panel.offset_spin.setValue(-3.25)
    panel.rotation_spin.setValue(42.5)
    panel.contour_checkbox.setChecked(False)
    saved = panel.state()
    panel.projection_combo.setCurrentIndex(2)
    panel.restore_state(saved)
    assert panel.state() == saved
    saved["sensor_center_mm"] = [999, 999, 999]
    saved["reference_identity"] = {"video_sha256": "wrong"}
    panel.restore_state(saved)
    assert panel.state()["sensor_center_mm"] == [10, 6, 0]
    assert panel.state()["reference_identity"]["video_sha256"] == "b" * 64
    panel.projection_combo.setCurrentIndex(2)
    saved["mesh_identity"] = "wrong"
    panel.restore_state(saved)
    assert panel.state()["mapped_model_edge_mm"] is None


def test_rotation_below_offset_emits_change_and_older_setup_defaults_to_zero(panel, qtbot):
    assert panel.rotation_spin.y() > panel.offset_spin.y()
    assert panel.rotation_spin.value() == 0
    with qtbot.waitSignal(panel.alignmentChanged) as emitted:
        panel.rotation_spin.setValue(-90)
    assert emitted.args[0]["rotation_offset_deg"] == -90
    saved = panel.state()
    saved.pop("rotation_offset_deg")
    panel.restore_state(saved)
    assert panel.rotation_spin.value() == 0


@pytest.mark.parametrize("scale", [None, 0, -1, float("nan"), float("inf")])
def test_invalid_metric_scale_is_not_buildable(panel, qtbot, scale):
    select_edge(panel, qtbot)
    reference = panel.state()["reference_identity"]
    reference["mm_per_px"] = scale
    panel.set_mapping(reference)
    assert not panel.confirm_button.isEnabled()


def test_contour_toggle_does_not_change_mapping_or_geometry(panel, qtbot):
    select_edge(panel, qtbot)
    original = panel.state()
    with qtbot.waitSignal(panel.contourVisibilityChanged) as emitted:
        panel.contour_checkbox.setChecked(False)
    assert emitted.args == [False]
    changed = panel.state()
    changed["show_model_contour"] = original["show_model_contour"]
    assert changed == original


@pytest.mark.parametrize("plane", ["XY", "XZ", "YZ"])
def test_picker_matches_sidecar_projection_without_mirroring(panel, plane):
    from cervical_imu_lab.video.model3d.alignment import projection_rotation

    panel.edge_picker.set_mesh(
        np.array([[0, 0, 0], [1, 2, 3], [4, 5, 6], [2, 5, 1]], dtype=float),
        panel.edge_picker.faces,
    )
    panel.edge_picker.set_plane(plane)
    points = panel.edge_picker.screen_points(400, 300)
    expected = (panel.edge_picker.vertices @ projection_rotation(plane).T)[:, :2]
    expected -= expected[0]
    actual = points - points[0]
    scale = actual[1, 0] / expected[1, 0]
    np.testing.assert_allclose(actual, expected * scale)
    assert scale > 0


def test_static_mesh_and_thumbnail_are_cached_across_selection_repaints(panel, monkeypatch):
    from PySide6.QtGui import QPainter, QPixmap

    picker = panel.edge_picker
    picker._backgrounds.clear()
    picker._thumbnail_cache.clear()
    calls = []
    original = picker._draw_static

    def counted(*args):
        calls.append(picker.plane)
        return original(*args)

    monkeypatch.setattr(picker, "_draw_static", counted)
    pixmap = QPixmap(400, 200)
    painter = QPainter(pixmap)
    picker._draw(painter, 400, 200)
    picker.selected_edge = (0, 1)
    picker._draw(painter, 400, 200)
    picker.selected_edge = (1, 0)
    picker._draw(painter, 400, 200)
    painter.end()
    assert calls == ["XY"]
    picker.thumbnail("XZ")
    picker.thumbnail("XZ")
    assert calls == ["XY", "XZ"]
    picker.set_mesh(picker.vertices, picker.faces, picker.sensor_center)
    picker.thumbnail("XZ")
    assert calls == ["XY", "XZ"]  # identical mesh replacement reuses its thumbnail


def test_hidden_setup_defers_thumbnails_until_shown(qtbot, monkeypatch):
    widget = Model3DAlignmentPanel()
    qtbot.addWidget(widget)
    calls = []
    original = widget.edge_picker.thumbnail
    monkeypatch.setattr(
        widget.edge_picker, "thumbnail", lambda plane: (calls.append(plane), original(plane))[1]
    )
    mesh = SimpleNamespace(vertices_mm=np.eye(3), faces=np.array([[0, 1, 2]]), mesh_sha256="a" * 64)
    widget.set_mesh(mesh)
    assert calls == []
    widget.show()
    assert calls == ["XY", "XZ", "YZ"]
    widget.hide()
    widget.show()
    assert len(calls) == 3


def test_mesh_cache_detects_mutation_under_unchanged_identity(panel, monkeypatch):
    import cervical_imu_lab.ui.model3d_alignment_panel as module

    picker = panel.edge_picker
    vertices, faces = picker.vertices.copy(), picker.faces.copy()
    calls = []
    original = module._feature_edges
    monkeypatch.setattr(module, "_feature_edges", lambda *args: (calls.append(1), original(*args))[1])
    picker.set_mesh(vertices, faces, [10, 6, 0])
    original_icon = picker.thumbnail("XY").cacheKey()
    assert calls == []
    vertices[0, 0] += 5
    picker.set_mesh(vertices, faces, [10, 6, 0])
    assert calls == [1]
    assert picker.thumbnail("XY").cacheKey() != original_icon
    picker.set_mesh(vertices, faces, [11, 6, 0])
    assert calls == [1]
    assert picker.thumbnail("XY").cacheKey() != original_icon
    for index in range(20):
        vertices[0, 0] = index
        picker.set_mesh(vertices, faces)
        picker.thumbnail("XY")
    assert len(picker._feature_cache) <= 4
    assert len(picker._thumbnail_cache) <= 12


def test_wide_setup_keeps_contour_and_confirm_inside_310px(panel, qtbot):
    from PySide6.QtWidgets import QBoxLayout

    select_edge(panel, qtbot)
    panel.resize(1200, 310)
    qtbot.waitUntil(lambda: panel._columns.direction() == QBoxLayout.Direction.LeftToRight)
    panel.layout().activate()
    panel.resize(1200, 310)
    assert panel.minimumSizeHint().height() <= 310
    assert panel.confirm_button.geometry().bottom() <= 310
    assert panel.contour_checkbox.geometry().bottom() <= 310
    assert panel.projection_combo.iconSize().height() == 28


def test_narrow_setup_stacks_columns_without_forcing_wide_view(panel):
    from PySide6.QtWidgets import QBoxLayout

    assert panel._columns.direction() == QBoxLayout.Direction.TopToBottom
    assert panel.minimumSizeHint().width() <= 420


def click_vertex(panel, qtbot, index):
    point = np.rint(panel.edge_picker.screen_points()[index]).astype(int)
    qtbot.mouseClick(panel.edge_picker, Qt.MouseButton.LeftButton, pos=QPoint(*point))


def test_two_vertices_define_exact_pair_not_restricted_to_tessellation_edge(panel, qtbot):
    panel.pick_mode_combo.setCurrentIndex(panel.pick_mode_combo.findData("vertices"))
    click_vertex(panel, qtbot, 0)
    assert panel.edge_picker.pending_vertex == 0
    assert panel.state()["mapped_model_edge_mm"] is None
    assert not panel.confirm_button.isEnabled()
    assert "vertex 2" in panel.status_label.text()
    click_vertex(panel, qtbot, 2)  # diagonal is intentionally not a selectable feature edge
    assert panel.edge_picker.selected_edge == (0, 2)
    np.testing.assert_array_equal(panel.state()["mapped_model_edge_mm"], [[0, 0, 0], [20, 12, 0]])
    assert panel.confirm_button.isEnabled()
    saved = panel.state()
    panel.reverse_button.click()
    assert panel.edge_picker.selected_edge == (2, 0)
    panel.restore_state(saved)
    assert panel.state() == saved
    assert panel.pick_mode_combo.currentData() == "vertices"


def test_vertex_miss_and_coincident_endpoint_cannot_complete_selection(panel, qtbot):
    panel.pick_mode_combo.setCurrentIndex(panel.pick_mode_combo.findData("vertices"))
    qtbot.mouseClick(panel.edge_picker, Qt.MouseButton.LeftButton, pos=QPoint(2, 2))
    assert panel.edge_picker.pending_vertex is None
    click_vertex(panel, qtbot, 0)
    click_vertex(panel, qtbot, 0)
    assert panel.edge_picker.selected_edge is None
    assert not panel.confirm_button.isEnabled()
    panel.projection_combo.setCurrentIndex(1)
    assert panel.edge_picker.pending_vertex is None


def test_zoom_pan_are_display_only_and_picking_uses_transformed_vertices(panel, qtbot):
    panel.pick_mode_combo.setCurrentIndex(panel.pick_mode_combo.findData("vertices"))
    picker = panel.edge_picker
    original = panel.state()
    changes = []
    panel.alignmentChanged.connect(changes.append)
    anchor = picker.screen_points()[0].copy()
    picker.zoom_by(4, anchor)
    np.testing.assert_allclose(picker.screen_points()[0], anchor, atol=1e-12)
    assert picker.zoom == 4
    assert changes == [] and panel.state() == original
    click_vertex(panel, qtbot, 0)
    assert picker.pending_vertex == 0
    # Pan the opposite vertex into view, retaining exact CAD coordinates.
    point = picker.screen_points()[2].copy()
    target = np.array([picker.width(), picker.height()]) / 2
    picker.pan += target - point
    picker._view_changed()
    click_vertex(panel, qtbot, 2)
    assert picker.selected_edge == (0, 2)
    selected = panel.state()
    panel.fit_button.click()
    assert picker.zoom == 1 and np.array_equal(picker.pan, [0, 0])
    assert panel.state() == selected


def test_pending_vertex_invalidates_previous_selection_and_busy_blocks_controls(panel, qtbot):
    select_edge(panel, qtbot)
    panel.pick_mode_combo.setCurrentIndex(panel.pick_mode_combo.findData("vertices"))
    click_vertex(panel, qtbot, 0)
    assert panel.state()["mapped_model_edge_mm"] is None
    panel.set_busy(True)
    assert not panel.pick_mode_combo.isEnabled()
    assert not panel.reverse_button.isEnabled()
    assert not panel.zoom_in_button.isEnabled()


def test_thumbnails_stay_fitted_without_changing_zoom_or_selection(panel, qtbot):
    select_edge(panel, qtbot)
    picker = panel.edge_picker
    picker.zoom_by(3, [20, 30])
    before = picker.screen_points().copy()
    saved = panel.state()
    picker.thumbnail("YZ")
    np.testing.assert_array_equal(picker.screen_points(), before)
    assert picker.zoom == 3 and panel.state() == saved


def test_wheel_zoom_and_right_drag_use_same_display_transform(panel, qtbot):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QMouseEvent, QWheelEvent
    from PySide6.QtWidgets import QApplication

    picker = panel.edge_picker
    point = QPointF(80, 60)
    saved = panel.state()
    before = picker.screen_points().copy()
    wheel = QWheelEvent(
        point, point, QPoint(), QPoint(0, 120), Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.ScrollUpdate, False,
    )
    QApplication.sendEvent(picker, wheel)
    np.testing.assert_allclose(picker.screen_points(), (before - [80, 60]) * 1.25 + [80, 60])
    before = picker.screen_points().copy()
    qtbot.mousePress(picker, Qt.MouseButton.RightButton, pos=QPoint(80, 60))
    move = QMouseEvent(
        QMouseEvent.Type.MouseMove, QPointF(100, 70), QPointF(100, 70),
        Qt.MouseButton.NoButton, Qt.MouseButton.RightButton, Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(picker, move)
    qtbot.mouseRelease(picker, Qt.MouseButton.RightButton, pos=QPoint(100, 70))
    np.testing.assert_allclose(picker.screen_points(), before + [20, 10])
    assert panel.state() == saved


def test_loaded_vertex_pair_cannot_escape_mesh_or_coordinate_binding(panel, qtbot):
    select_edge(panel, qtbot)
    saved = panel.state()
    saved["cad_edge_vertex_indices"] = [-1, 2]
    panel.restore_state(saved)
    assert panel.edge_picker.selected_edge is None
    saved["cad_edge_vertex_indices"] = [0, 2]
    saved["mapped_model_edge_mm"] = [[0, 0, 0], [20.01, 12, 0]]
    panel.restore_state(saved)
    assert panel.edge_picker.selected_edge is None


def test_default_two_vertices_and_snap_control_placement_persistence(panel, qtbot):
    assert panel.pick_mode_combo.itemData(0) == "vertices"
    assert panel.pick_mode_combo.currentData() == "vertices"
    assert panel.edge_picker.selection_mode == "vertices"
    assert panel.snap_point_combo.y() > panel.rotation_spin.y()
    assert panel.snap_point_combo.currentText() == "Centers"
    with qtbot.waitSignal(panel.alignmentChanged) as emitted:
        panel.snap_point_combo.setCurrentIndex(panel.snap_point_combo.findData("edges"))
    assert emitted.args[0]["model_snap_point"] == "edges"
    saved = panel.state()
    panel.snap_point_combo.setCurrentIndex(0)
    panel.restore_state(saved)
    assert panel.snap_point_combo.currentText() == "Edges"
    saved.pop("model_snap_point")
    panel.restore_state(saved)
    assert panel.snap_point_combo.currentText() == "Centers"
    panel.set_busy(True)
    assert not panel.snap_point_combo.isEnabled()
