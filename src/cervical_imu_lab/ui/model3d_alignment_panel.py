"""Small, renderer-independent controls for explicit planar CAD alignment."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from copy import deepcopy
from hashlib import sha256
from typing import Any

import numpy as np
from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.loading_diagnostics import loading_stage
from cervical_imu_lab.video.model3d.alignment import projection_rotation

_PLANES = {"XY": (0, 1, "+Z"), "XZ": (0, 2, "−Y"), "YZ": (1, 2, "+X")}


def _feature_edges(vertices: np.ndarray, faces: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Retain boundaries and creases; do not offer triangle diagonals as CAD edges."""
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    normals = normals / np.where(lengths > 1e-12, lengths, 1.0)[:, None]
    attached: dict[tuple[int, int], list[int]] = {}
    for face_index, face in enumerate(faces):
        if lengths[face_index] <= 1e-12:
            continue
        for start, stop in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((int(face[start]), int(face[stop]))))
            attached.setdefault(edge, []).append(face_index)
    return tuple(
        edge
        for edge, face_ids in attached.items()
        if len(face_ids) != 2 or abs(float(normals[face_ids[0]] @ normals[face_ids[1]])) < 0.999
    )


class ProjectedEdgePicker(QWidget):
    """Orthographic rear-view CAD feature picking without an OpenGL context."""

    edgeSelected = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.vertices = np.empty((0, 3))
        self.faces = np.empty((0, 3), dtype=int)
        self.edges: tuple[tuple[int, int], ...] = ()
        self.plane = "XY"
        self.selected_edge: tuple[int, int] | None = None
        self.sensor_center: np.ndarray | None = None
        self.selection_mode = "vertices"
        self.pending_vertex: int | None = None
        self.hover_vertex: int | None = None
        self.zoom = 1.0
        self.pan = np.zeros(2)
        self._pan_position: np.ndarray | None = None
        self.setMouseTracking(True)
        self._backgrounds: OrderedDict[tuple[Any, ...], QPixmap] = OrderedDict()
        self._point_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._feature_cache: OrderedDict[str, tuple[tuple[int, int], ...]] = OrderedDict()
        self._thumbnail_cache: OrderedDict[tuple[Any, ...], QIcon] = OrderedDict()
        self._mesh_content = ""
        self.setMinimumSize(180, 130)
        self.setMaximumHeight(220)
        self.setToolTip(
            "Select two CAD vertices represented by the video mapping. "
            "Arrow 1 → 2 corresponds to the mapped lower → upper endpoint. "
            "Use Reverse to swap endpoints. Wheel: zoom; right/middle drag: pan."
        )

    def set_mesh(self, vertices: np.ndarray, faces: np.ndarray, sensor_center: Any = None) -> None:
        self.vertices = vertices.copy()
        self.faces = faces.copy()
        # Caller-supplied mesh IDs are provenance, not a mutable-content cache key.
        digest = sha256()
        for array in (self.vertices, self.faces):
            digest.update(str((array.dtype.str, array.shape)).encode("ascii"))
            digest.update(np.ascontiguousarray(array).tobytes())
        self._mesh_content = digest.hexdigest()
        if self._mesh_content not in self._feature_cache:
            self._feature_cache[self._mesh_content] = _feature_edges(self.vertices, self.faces)
            if len(self._feature_cache) > 4:
                self._feature_cache.popitem(last=False)
        self._feature_cache.move_to_end(self._mesh_content)
        self.edges = self._feature_cache[self._mesh_content]
        self.sensor_center = None if sensor_center is None else np.asarray(sensor_center).copy()
        self._backgrounds.clear()
        self._point_cache.clear()
        self.selected_edge = None
        self.pending_vertex = None
        self.hover_vertex = None
        self.fit_view()
        self.update()

    def set_plane(self, plane: str) -> None:
        self.plane = plane
        self.selected_edge = None
        self.pending_vertex = None
        self.hover_vertex = None
        self.fit_view()
        self.update()

    def set_selection_mode(self, mode: str) -> None:
        self.selection_mode = mode
        self.pending_vertex = None
        self.hover_vertex = None
        self.update()

    def reverse_selection(self) -> None:
        if self.selected_edge is not None:
            self.selected_edge = self.selected_edge[::-1]
            self.update()
            self.edgeSelected.emit(self.selected_edge)

    def fit_view(self) -> None:
        self.zoom = 1.0
        self.pan = np.zeros(2)
        self._view_changed()

    def _view_changed(self) -> None:
        self._backgrounds.clear()
        self._point_cache.clear()
        self.update()

    def zoom_by(self, factor: float, anchor: Any = None) -> None:
        anchor = np.array([self.width(), self.height()]) / 2 if anchor is None else np.asarray(anchor)
        before = self.zoom
        self.zoom = float(np.clip(before * factor, 1.0, 32.0))
        middle = np.array([self.width(), self.height()]) / 2
        self.pan = anchor - middle - (anchor - middle - self.pan) * (self.zoom / before)
        self._view_changed()

    def projection_transform(self, width: int, height: int) -> tuple[float, np.ndarray]:
        points = (self.vertices @ projection_rotation(self.plane).T)[:, :2]
        low, high = points.min(axis=0), points.max(axis=0)
        size = np.array([width, height], dtype=float)
        scale = float(np.min((size - 36) / np.maximum(high - low, 1e-9))) * self.zoom
        return scale, size / 2 + self.pan - (low + high) / 2 * scale

    def screen_points(self, width: int | None = None, height: int | None = None) -> np.ndarray:
        if not len(self.vertices):
            return np.empty((0, 2))
        key = (self.plane, width or self.width(), height or self.height(), self.zoom, *self.pan)
        if key in self._point_cache:
            self._point_cache.move_to_end(key)
            return self._point_cache[key]
        # Use exactly the acquisition-projection convention used by sidecar poses:
        # projection X is image right and projection Y is image down.
        points = (self.vertices @ projection_rotation(self.plane).T)[:, :2]
        scale, offset = self.projection_transform(width or self.width(), height or self.height())
        result = points * scale + offset
        self._point_cache[key] = result
        if len(self._point_cache) > 8:
            self._point_cache.popitem(last=False)
        return result

    def _draw_static(self, painter: QPainter, width: int, height: int) -> None:
        painter.fillRect(0, 0, width, height, QColor("#f6f9fc"))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        points = self.screen_points(width, height)
        if not len(points):
            painter.setPen(QColor("#65758b"))
            painter.drawText(0, 0, width, height, Qt.AlignmentFlag.AlignCenter, "Load holder CAD mesh")
            return
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#dde5eb"))
        for face in self.faces:
            painter.drawPolygon(QPolygonF([QPointF(*points[index]) for index in face]))
        painter.setPen(QPen(QColor("#58718a"), 1.0))
        for start, stop in self.edges:
            painter.drawLine(QPointF(*points[start]), QPointF(*points[stop]))
        if self.sensor_center is not None:
            rotation = projection_rotation(self.plane)
            scale, offset = self.projection_transform(width, height)
            centre = (rotation @ self.sensor_center)[:2]
            centre = centre * scale + offset
            painter.setPen(QPen(QColor("#b73766"), 1.0))
            painter.drawLine(QPointF(*(centre - [4, 0])), QPointF(*(centre + [4, 0])))
            painter.drawLine(QPointF(*(centre - [0, 4])), QPointF(*(centre + [0, 4])))
        painter.setPen(QColor("#45586b"))
        painter.drawText(6, 14, f"{self.plane} · rear projection · {self.zoom:g}×")
        painter.drawText(6, height - 5, f"+{self.plane[0]} →   +{self.plane[1]} ↓")

    def _background(self, width: int, height: int) -> QPixmap:
        key = (self.plane, width, height, self.zoom, *self.pan)
        if key not in self._backgrounds:
            pixmap = QPixmap(width, height)
            painter = QPainter(pixmap)
            self._draw_static(painter, width, height)
            painter.end()
            self._backgrounds[key] = pixmap
            if len(self._backgrounds) > 8:
                self._backgrounds.popitem(last=False)
        self._backgrounds.move_to_end(key)
        return self._backgrounds[key]

    def _draw(self, painter: QPainter, width: int, height: int) -> None:
        painter.drawPixmap(0, 0, self._background(width, height))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        points = self.screen_points(width, height)
        for index in (self.pending_vertex, self.hover_vertex):
            if index is not None:
                painter.setPen(QPen(QColor("#c66d00"), 1.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(*points[index]), 5, 5)
        if self.selected_edge is not None:
            start, stop = self.selected_edge
            delta = points[stop] - points[start]
            norm = np.linalg.norm(delta)
            if norm > 1e-9:
                painter.setPen(QPen(QColor("#007e87"), 2.0))
                painter.drawLine(QPointF(*points[start]), QPointF(*points[stop]))
                unit = delta / norm
                side = np.array([-unit[1], unit[0]])
                for sign in (-1, 1):
                    painter.drawLine(
                        QPointF(*points[stop]),
                        QPointF(*(points[stop] - 8 * unit + sign * 4 * side)),
                    )
                painter.drawText(QPointF(*(points[start] + [4, -4])), "1")
                painter.drawText(QPointF(*(points[stop] + [4, -4])), "2")
                painter.setBrush(QColor("#ffffff"))
                for index in (start, stop):
                    painter.drawEllipse(QPointF(*points[index]), 3, 3)

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        self._draw(painter, self.width(), self.height())

    def thumbnail(self, plane: str) -> QIcon:
        key = (self._mesh_content, plane, None if self.sensor_center is None else tuple(self.sensor_center))
        if key in self._thumbnail_cache:
            self._thumbnail_cache.move_to_end(key)
            return self._thumbnail_cache[key]
        previous = self.plane
        zoom, pan = self.zoom, self.pan.copy()
        self.zoom, self.pan = 1.0, np.zeros(2)
        self.plane = plane
        pixmap = self._background(100, 64)
        self.plane = previous
        self.zoom, self.pan = zoom, pan
        icon = QIcon(pixmap)
        self._thumbnail_cache[key] = icon
        if len(self._thumbnail_cache) > 12:
            self._thumbnail_cache.popitem(last=False)
        return icon

    def _nearest_vertex(self, point: np.ndarray) -> int | None:
        points = self.screen_points()
        if not len(points):
            return None
        distances = np.linalg.norm(points - point, axis=1)
        index = int(np.argmin(distances))
        return index if distances[index] <= 9 else None

    def wheelEvent(self, event: Any) -> None:
        self.zoom_by(1.25 ** (event.angleDelta().y() / 120), (event.position().x(), event.position().y()))
        event.accept()

    def mouseMoveEvent(self, event: Any) -> None:
        point = np.array([event.position().x(), event.position().y()])
        if self._pan_position is not None:
            self.pan += point - self._pan_position
            self._pan_position = point
            self._view_changed()
            return
        self.hover_vertex = self._nearest_vertex(point) if self.selection_mode == "vertices" else None
        if self.hover_vertex is not None:
            xyz = self.vertices[self.hover_vertex]
            self.setToolTip(
                f"Vertex {self.hover_vertex}: X={xyz[0]:.4f}, Y={xyz[1]:.4f}, Z={xyz[2]:.4f} mm. "
                "Snapped CAD vertex; coincident projected vertices use the lowest vertex index. "
                "Wheel: zoom; right/middle drag: pan."
            )
        else:
            self.setToolTip("Select edge or two CAD vertices. Wheel: zoom; right/middle drag: pan.")
        self.update()

    def mouseReleaseEvent(self, event: Any) -> None:
        self._pan_position = None

    def leaveEvent(self, event: Any) -> None:
        self.hover_vertex = None
        self.update()

    def mousePressEvent(self, event: Any) -> None:
        if event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan_position = np.array([event.position().x(), event.position().y()])
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        points = self.screen_points()
        point = np.array([event.position().x(), event.position().y()])
        if self.selection_mode == "vertices":
            vertex = self._nearest_vertex(point)
            if vertex is None:
                return
            if self.pending_vertex is None:
                self.pending_vertex = vertex
                self.selected_edge = None
                self.edgeSelected.emit(None)
            elif np.linalg.norm(points[vertex] - points[self.pending_vertex]) > 1e-6:
                self.selected_edge = (self.pending_vertex, vertex)
                self.pending_vertex = None
                self.edgeSelected.emit(self.selected_edge)
            self.update()
            return
        best: tuple[int, int] | None = None
        distance = 9.0
        for edge in self.edges:
            start, stop = edge
            delta = points[stop] - points[start]
            squared = float(delta @ delta)
            if squared < 1e-9:
                continue
            fraction = np.clip(float((point - points[start]) @ delta) / squared, 0, 1)
            error = float(np.linalg.norm(point - (points[start] + fraction * delta)))
            if error < distance:
                best, distance = edge, error
        if best is None:
            return
        if self.selected_edge is not None and set(best) == set(self.selected_edge):
            best = self.selected_edge[::-1]
        elif np.linalg.norm(point - points[best[1]]) < np.linalg.norm(point - points[best[0]]):
            best = best[::-1]
        self.selected_edge = best
        self.update()
        self.edgeSelected.emit(best)


class Model3DAlignmentPanel(QWidget):
    """Controls only: confirmation requests a build; this widget never changes tracking."""

    alignmentChanged = Signal(object)
    confirmRequested = Signal(object)
    contourVisibilityChanged = Signal(bool)
    sensorCentreRequested = Signal()
    modelsRequested = Signal()
    modelSelected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._reference: dict[str, Any] = {}
        self._mesh_identity = ""
        self._sensor_center: np.ndarray | None = None
        self._readiness_reason = ""
        self._busy = False
        self._build_progress = ""
        self._restoring = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self._columns = QBoxLayout(QBoxLayout.Direction.TopToBottom)
        self._columns.setSpacing(12)
        layout.addLayout(self._columns)
        left = QWidget()
        controls = QVBoxLayout(left)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(4)
        self._columns.addWidget(left, 1)
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.projection_combo = QComboBox()
        for plane in _PLANES:
            self.projection_combo.addItem(plane, plane)
        self.projection_combo.setIconSize(QSize(48, 28))
        self.projection_combo.view().setIconSize(QSize(100, 64))
        form.addRow("Projection plane", self.projection_combo)
        self.models_button = QPushButton("3D models per sensor…")
        self.models_button.clicked.connect(self.modelsRequested.emit)
        form.addRow("3D model per sensor", self.models_button)
        self.sensor_centre_button = QPushButton("Set CAD sensor centre…")
        self.sensor_centre_button.clicked.connect(self.sensorCentreRequested.emit)
        form.addRow("Sensor centre", self.sensor_centre_button)
        controls.addLayout(form)
        right = QWidget()
        edge_layout = QVBoxLayout(right)
        edge_layout.setContentsMargins(0, 0, 0, 0)
        edge_layout.setSpacing(4)
        edge_hint = QLabel("Mapped model edge · 1 → 2 matches video lower → upper")
        self.edge_hint = edge_hint
        edge_hint.setWordWrap(True)
        edge_hint.setToolTip(
            "Model snapping point chooses sensor-centre or edge-midpoint alignment. "
            "Edge direction aligns exactly at 0° rotation. Two vertices need not share a mesh edge."
        )
        edge_layout.addWidget(edge_hint)
        self.edge_picker = ProjectedEdgePicker()
        toolbar = QHBoxLayout()
        toolbar.setSpacing(4)
        self.model_combo = QComboBox()
        self.model_combo.setMinimumContentsLength(12)
        self.model_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_combo.setToolTip("Choose the CAD model whose edge and alignment settings you are editing")
        self.model_combo.currentIndexChanged.connect(
            lambda: self.modelSelected.emit(str(self.model_combo.currentData() or "")))
        edge_layout.addWidget(self.model_combo)
        self.pick_mode_combo = QComboBox()
        self.pick_mode_combo.addItem("Two vertices", "vertices")
        self.pick_mode_combo.addItem("Select edge", "edge")
        self.pick_mode_combo.currentIndexChanged.connect(
            lambda: self.edge_picker.set_selection_mode(str(self.pick_mode_combo.currentData()))
        )
        self.pick_mode_combo.currentIndexChanged.connect(self._refresh_readiness)
        toolbar.addWidget(self.pick_mode_combo)
        self.reverse_button = QPushButton("Reverse")
        self.reverse_button.clicked.connect(self.edge_picker.reverse_selection)
        toolbar.addWidget(self.reverse_button)
        self.zoom_out_button = QPushButton("−")
        self.zoom_in_button = QPushButton("+")
        self.fit_button = QPushButton("Fit")
        self.zoom_out_button.setToolTip("Zoom out; right/middle drag to pan")
        self.zoom_in_button.setToolTip("Zoom in; wheel zooms around the pointer")
        self.zoom_out_button.clicked.connect(lambda: self.edge_picker.zoom_by(1 / 1.25))
        self.zoom_in_button.clicked.connect(lambda: self.edge_picker.zoom_by(1.25))
        self.fit_button.clicked.connect(self.edge_picker.fit_view)
        for button in (self.zoom_out_button, self.zoom_in_button, self.fit_button):
            button.setFixedWidth(32)
            toolbar.addWidget(button)
        toolbar.addStretch(1)
        edge_layout.addLayout(toolbar)
        edge_layout.addWidget(self.edge_picker, 1)
        self._columns.addWidget(right, 1)
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setRange(-10000, 10000)
        self.offset_spin.setDecimals(3)
        self.offset_spin.setSuffix(" mm")
        form.addRow("Forward/back offset", self.offset_spin)
        self.rotation_spin = QDoubleSpinBox()
        self.rotation_spin.setRange(-180, 180)
        self.rotation_spin.setDecimals(2)
        self.rotation_spin.setSingleStep(1.0)
        self.rotation_spin.setSuffix(" °")
        self.rotation_spin.setToolTip(
            "In-plane adjustment after edge alignment, around the selected model snapping point. "
            "Positive = clockwise on the video; independent of the viewer camera. "
            "Changing rotation requires rebuilding the sidecar."
        )
        form.addRow("Rotation (+ clockwise)", self.rotation_spin)
        self.snap_point_combo = QComboBox()
        self.snap_point_combo.addItem("Centers", "centers")
        self.snap_point_combo.addItem("Edges", "edges")
        self.snap_point_combo.setToolTip(
            "Centers: CAD sensor centre → calculated video sensor centre. "
            "Edges: selected CAD edge midpoint → mapped edge midpoint. "
            "Rotation is around this anchor; holder scale is unchanged. Rebuild after changing."
        )
        form.addRow("Model snapping point", self.snap_point_combo)
        self.interference_scale_button = QPushButton("Interference scale…")
        form.addRow("Interference scale", self.interference_scale_button)
        self.contour_checkbox = QCheckBox("Show model contour")
        self.contour_checkbox.setChecked(True)
        controls.addStretch(1)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.confirm_button = QPushButton("Confirm alignment and build")
        self._footer = QBoxLayout(QBoxLayout.Direction.TopToBottom)
        self._footer.addWidget(self.contour_checkbox)
        self._footer.addStretch(1)
        self._footer.addWidget(self.confirm_button)
        layout.addLayout(self._footer)
        self.projection_combo.currentIndexChanged.connect(self._projection_changed)
        self.edge_picker.edgeSelected.connect(self._changed)
        self.offset_spin.valueChanged.connect(self._changed)
        self.rotation_spin.valueChanged.connect(self._changed)
        self.snap_point_combo.currentIndexChanged.connect(self._changed)
        self.contour_checkbox.toggled.connect(self._contour_changed)
        self.confirm_button.clicked.connect(self._confirm)
        self._projection_changed()

    def resizeEvent(self, event: Any) -> None:
        direction = (
            QBoxLayout.Direction.LeftToRight if self.width() >= 720 else QBoxLayout.Direction.TopToBottom
        )
        if self._columns.direction() != direction:
            self._columns.setDirection(direction)
            self._footer.setDirection(direction)
        super().resizeEvent(event)

    def set_mesh(self, mesh: Any, *, sensor_center_mm: Any = None, mesh_identity: str = "") -> None:
        vertices = np.asarray(mesh.vertices_mm, dtype=float)
        faces = np.asarray(mesh.faces, dtype=int)
        if vertices.ndim != 2 or vertices.shape[1:] != (3,) or not np.isfinite(vertices).all():
            raise ValueError("Holder mesh requires finite XYZ vertices")
        if faces.ndim != 2 or faces.shape[1:] != (3,) or np.any(faces < 0) or np.any(faces >= len(vertices)):
            raise ValueError("Holder mesh requires valid triangular faces")
        centre = None if sensor_center_mm is None else np.asarray(sensor_center_mm, dtype=float)
        self._sensor_center = (
            centre if centre is not None and centre.shape == (3,) and np.isfinite(centre).all() else None
        )
        self._mesh_identity = mesh_identity or str(getattr(mesh, "mesh_sha256", ""))
        self.edge_picker.set_mesh(vertices, faces, self._sensor_center)
        self._thumbnails_dirty = True
        # Hidden Setup panels must not rasterize three dense meshes during load.
        for index in range(self.projection_combo.count()):
            self.projection_combo.setItemIcon(index, QIcon())
        if self.isVisible():
            self._update_thumbnails()
        self._changed()

    @loading_stage("3D CAD projection thumbnails", nested_only=True)
    def _update_thumbnails(self) -> None:
        if not getattr(self, "_thumbnails_dirty", False):
            return
        for index, plane in enumerate(_PLANES):
            self.projection_combo.setItemIcon(index, self.edge_picker.thumbnail(plane))
        self._thumbnails_dirty = False

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._update_thumbnails()

    def set_mapping(self, reference: Mapping[str, Any] | None) -> None:
        self._reference = deepcopy(dict(reference or {}))
        self._refresh_readiness()

    def set_readiness(self, reason: str = "") -> None:
        self._readiness_reason = str(reason)
        self._refresh_readiness()

    def set_busy(self, busy: bool) -> None:
        if bool(busy) != self._busy:
            self._build_progress = ""
        self._busy = bool(busy)
        for widget in (
            self.projection_combo, self.edge_picker, self.offset_spin,
            self.rotation_spin, self.snap_point_combo, self.contour_checkbox,
            self.pick_mode_combo, self.reverse_button,
            self.zoom_out_button, self.zoom_in_button, self.fit_button,
            self.model_combo, self.models_button,
        ):
            widget.setEnabled(not self._busy)
        self._refresh_readiness()

    def set_build_progress(self, message: str) -> None:
        """Display worker progress without changing saved alignment inputs."""
        if self._busy:
            self._build_progress = str(message).strip()
            self._refresh_readiness()

    def _projection_changed(self, *_args: Any) -> None:
        plane = str(self.projection_combo.currentData())
        self.edge_picker.set_plane(plane)
        self.offset_spin.setToolTip(
            f"Camera → holder → + offset ({_PLANES[plane][2]}); − offset toward camera. "
            "Fixed acquisition projection, not viewer camera. "
            "Depth does not change an orthographic contour and cannot be inferred from it."
        )
        self._changed()

    def _contour_changed(self, enabled: bool) -> None:
        if not self._restoring:
            self.contourVisibilityChanged.emit(enabled)
            self.alignmentChanged.emit(self.state())

    def _changed(self, *_args: Any) -> None:
        self._refresh_readiness()
        if not self._restoring:
            self.alignmentChanged.emit(self.state())

    def _refresh_readiness(self, *_args: Any) -> None:
        reasons = []
        self.sensor_centre_button.setEnabled(bool(len(self.edge_picker.vertices)) and not self._busy)
        self.sensor_centre_button.setToolTip(
            "Define and review the sensor centre in CAD-native millimetres."
            if self._sensor_center is None
            else "Reviewed CAD centre (mm): "
            + ", ".join(f"{axis}={v:g}" for axis, v in zip("XYZ", self._sensor_center, strict=True))
        )
        if not len(self.edge_picker.vertices):
            reasons.append("Holder CAD mesh is unavailable.")
        if self._sensor_center is None:
            reasons.append("Reviewed CAD sensor-centre landmark is unavailable.")
        edge = self.edge_picker.selected_edge
        if edge is None:
            self.edge_hint.setText("Mapped model edge · select 1 (lower), then 2 (upper)")
            reasons.append(
                "Select vertex 2 (video upper endpoint)."
                if self.edge_picker.pending_vertex is not None
                else "Select the mapped CAD edge or two vertices."
            )
        else:
            axes = _PLANES[self.edge_picker.plane][:2]
            projected = self.edge_picker.vertices[list(edge)][:, list(axes)]
            delta = projected[1] - projected[0]
            self.edge_hint.setText(
                f"V{edge[0]} → V{edge[1]} · {np.linalg.norm(delta):.3f} mm · "
                f"{np.degrees(np.arctan2(delta[1], delta[0])):.2f}°"
            )
            if np.linalg.norm(projected[1] - projected[0]) <= 1e-9:
                reasons.append("Selected CAD edge has zero projected length.")
        for key, description in (
            ("frame_index", "first mapping frame"),
            ("timestamp_s", "mapping timestamp"),
            ("video_sha256", "video identity"),
            ("tracking_revision_id", "tracking revision"),
            ("mm_per_px", "common-reference metric scale"),
        ):
            value = self._reference.get(key)
            valid = value is not None and value != ""
            if valid and key in {"frame_index", "timestamp_s", "mm_per_px"}:
                try:
                    valid = bool(np.isfinite(float(value))) and float(value) >= 0
                    if key == "mm_per_px":
                        valid = valid and float(value) > 0
                except (TypeError, ValueError):
                    valid = False
            if not valid:
                reasons.append(f"Missing or invalid {description}.")
        if self._readiness_reason:
            reasons.append(self._readiness_reason)
        busy_text = "Building sidecar…"
        if self._build_progress:
            busy_text += f" · {self._build_progress}"
        self.status_label.setText(busy_text if self._busy else " ".join(reasons))
        self.status_label.setVisible(bool(self.status_label.text()))
        self.confirm_button.setEnabled(not reasons and not self._busy)

    def _confirm(self) -> None:
        self._refresh_readiness()
        if self.confirm_button.isEnabled():
            self.confirmRequested.emit(self.state())

    def state(self) -> dict[str, Any]:
        edge = self.edge_picker.selected_edge
        return {
            "projection_plane": str(self.projection_combo.currentData()),
            "cad_edge_vertex_indices": None if edge is None else list(edge),
            "mapped_model_edge_mm": None if edge is None else self.edge_picker.vertices[list(edge)].tolist(),
            "forward_back_offset_mm": float(self.offset_spin.value()),
            "rotation_offset_deg": float(self.rotation_spin.value()),
            "model_snap_point": str(self.snap_point_combo.currentData()),
            "show_model_contour": self.contour_checkbox.isChecked(),
            "sensor_center_mm": None if self._sensor_center is None else self._sensor_center.tolist(),
            "mesh_identity": self._mesh_identity,
            "reference_identity": deepcopy(self._reference),
        }

    def restore_state(self, state: Mapping[str, Any]) -> None:
        """Restore controls, but never trust saved coordinates as a new CAD landmark."""
        self._restoring = True
        try:
            self.edge_picker.selected_edge = None
            self.edge_picker.pending_vertex = None
            self.edge_picker.hover_vertex = None
            index = self.projection_combo.findData(state.get("projection_plane", "XY"))
            self.projection_combo.setCurrentIndex(max(0, index))
            # Session restoration blocks the widget tree's signals, and the
            # selector may already hold this value. Reconcile the actual picker
            # explicitly BEFORE restoring the hash-bound edge: changing planes
            # intentionally clears selection during normal interactive edits.
            self._projection_changed()
            self.offset_spin.setValue(float(state.get("forward_back_offset_mm", 0.0)))
            self.rotation_spin.setValue(float(state.get("rotation_offset_deg", 0.0)))
            snap_index = self.snap_point_combo.findData(state.get("model_snap_point", "centers"))
            self.snap_point_combo.setCurrentIndex(max(0, snap_index))
            self.contour_checkbox.setChecked(bool(state.get("show_model_contour", True)))
            edge = state.get("cad_edge_vertex_indices")
            if edge is not None and state.get("mesh_identity") == self._mesh_identity:
                candidate = tuple(int(value) for value in edge)
                if (
                    len(candidate) == 2 and candidate[0] != candidate[1]
                    and all(0 <= value < len(self.edge_picker.vertices) for value in candidate)
                ):
                    expected = np.asarray(state.get("mapped_model_edge_mm"), dtype=float)
                    if expected.shape == (2, 3) and np.array_equal(
                        expected, self.edge_picker.vertices[list(candidate)]
                    ):
                        self.edge_picker.selected_edge = candidate
                        if tuple(sorted(candidate)) not in self.edge_picker.edges:
                            self.pick_mode_combo.setCurrentIndex(self.pick_mode_combo.findData("vertices"))
            self.edge_picker.set_selection_mode(str(self.pick_mode_combo.currentData()))
            self.edge_picker.update()
            self._refresh_readiness()
        finally:
            self._restoring = False
