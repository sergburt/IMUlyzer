"""Interactive video-frame canvas for traceable holder-edge annotation.

The canvas is deliberately an editor rather than an estimator: it stores image
coordinates supplied by an investigator or a tracking backend and never
silently invents an occluded sensing centre.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from .style import COLORS, PLOT_COLORS
from .video_observation_status import observation_display

SENSOR_IDS = tuple(f"S{index}" for index in range(1, 9))
EDGE_STROKE_WIDTH = 2.4


def _point_array(value: object) -> np.ndarray:
    coordinates = np.asarray(value, dtype=np.float64).reshape(2)
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("annotation coordinates must contain two finite image coordinates")
    return coordinates.copy()


class _EndpointHandle(QGraphicsEllipseItem):
    """Draggable image-space endpoint with geometry-change notifications."""

    def __init__(
        self,
        sensor_id: str,
        endpoint: str,
        position: np.ndarray,
        color: str,
        changed: Any,
    ) -> None:
        super().__init__(-5.0, -5.0, 10.0, 10.0)
        self.sensor_id = sensor_id
        self.endpoint = endpoint
        self._changed = changed
        self.setBrush(QColor(color))
        self.setPen(QPen(QColor("#FFFFFF"), 1.4))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
        self.setAcceptHoverEvents(True)
        self.setToolTip(f"{sensor_id} {endpoint} rear-edge endpoint · drag to correct")
        self.setZValue(30.0)
        self.setPos(float(position[0]), float(position[1]))

    def itemChange(self, change: QGraphicsItem.GraphicsItemChange, value: Any) -> Any:  # noqa: N802
        if (
            change is QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged
            and self.scene() is not None
        ):
            self._changed(self.sensor_id, self.endpoint, np.array([value.x(), value.y()]))
        return super().itemChange(change, value)


class VideoAnnotationCanvas(QGraphicsView):
    """Zoomable, pannable and drag-correctable holder annotation surface."""

    annotationChanged = Signal()
    edgeChanged = Signal(str, object, object)
    endpointPlaced = Signal(str, str, object)
    imagePointClicked = Signal(object)
    mappingCompleted = Signal(str)
    roiChanged = Signal(object)
    roiDrawingFinished = Signal(object)

    def __init__(self, parent: object | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("scientificVideoAnnotationCanvas")
        self.setMinimumSize(380, 260)
        self.setBackgroundBrush(QColor("#0B1728"))
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setMouseTracking(True)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setToolTip(
            "Click two endpoints of the selected holder's rear edge; drag an endpoint to "
            "correct it; use the mouse wheel to zoom and middle-drag to pan."
        )

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setZValue(-10.0)
        self._scene.addItem(self._pixmap_item)
        self._rgb_image: np.ndarray | None = None
        self._edges: dict[str, dict[str, np.ndarray]] = {}
        self._handles: dict[tuple[str, str], _EndpointHandle] = {}
        self._overlay_items: list[QGraphicsItem] = []
        self._model_contours = {}
        self._centers: dict[str, np.ndarray] = {}
        self._visibility: dict[str, bool] = {}
        self._confidence: dict[str, float] = {}
        self._endpoint_observed: dict[str, tuple[bool, bool]] = {}
        self._observation_source: dict[str, str] = {}
        self._review_status: dict[str, dict] = {}
        self._active_sensor: str | None = SENSOR_IDS[0]
        self._active_endpoint = "lower"
        self._mapping_enabled = True
        self._editable = True
        self._suppress_changes = False
        self._auto_fit_pending = True
        self._last_pan_position: QPoint | None = None
        self._show_edges = True
        self._show_centers = True
        self._show_chain = True
        self._show_labels = True
        self._roi_rect: QRectF | None = None
        self._roi_start: QPointF | None = None
        self._roi_drawing_enabled = False
        self._roi_locked = False

    @property
    def image_rgb(self) -> np.ndarray | None:
        return self._rgb_image

    @property
    def active_sensor(self) -> str | None:
        return self._active_sensor

    @property
    def roi_locked(self) -> bool:
        return self._roi_locked

    def roi_rect(self) -> tuple[float, float, float, float] | None:
        """Return the investigator ROI in upright native-image pixels."""

        if self._roi_rect is None:
            return None
        rect = self._roi_rect.normalized()
        return (float(rect.x()), float(rect.y()), float(rect.width()), float(rect.height()))

    def set_roi(
        self,
        rect_xywh: Sequence[float] | None,
        *,
        locked: bool | None = None,
        emit: bool = True,
    ) -> None:
        """Set a display ROI without changing or cropping the immutable frame."""

        if rect_xywh is None:
            self._roi_rect = None
        else:
            values = np.asarray(rect_xywh, dtype=np.float64).reshape(4)
            if not np.all(np.isfinite(values)):
                raise ValueError("ROI coordinates must be finite")
            x, y, width, height = (float(value) for value in values)
            if width <= 0.0 or height <= 0.0:
                raise ValueError("ROI width and height must be positive")
            image = self._rgb_image
            if image is not None:
                max_height, max_width = image.shape[:2]
                x = min(max(0.0, x), float(max_width))
                y = min(max(0.0, y), float(max_height))
                width = min(width, float(max_width) - x)
                height = min(height, float(max_height) - y)
            if width < 1.0 or height < 1.0:
                raise ValueError("ROI lies outside the displayed source frame")
            self._roi_rect = QRectF(x, y, width, height)
        if locked is not None:
            self._roi_locked = bool(locked)
            if self._roi_locked:
                self._roi_drawing_enabled = False
                self._roi_start = None
        self._redraw_overlays()
        if emit:
            self.roiChanged.emit(self.roi_rect())

    def clear_roi(self, *, emit: bool = True) -> None:
        self.set_roi(None, locked=False, emit=emit)

    def set_roi_locked(self, locked: bool) -> None:
        self._roi_locked = bool(locked)
        if self._roi_locked:
            self._roi_start = None
            self._roi_drawing_enabled = False
        self._update_cursor()
        self._redraw_overlays()

    def set_roi_drawing_enabled(self, enabled: bool) -> None:
        self._roi_drawing_enabled = bool(enabled) and not self._roi_locked and self._editable
        self._roi_start = None
        self._update_cursor()

    def _update_cursor(self) -> None:
        use_crosshair = self._roi_drawing_enabled or self._mapping_enabled
        self.viewport().setCursor(
            Qt.CursorShape.CrossCursor if use_crosshair else Qt.CursorShape.ArrowCursor
        )

    @property
    def active_endpoint(self) -> str:
        return self._active_endpoint

    def annotation_edges(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {
            sensor_id: (points["lower"].copy(), points["upper"].copy())
            for sensor_id, points in self._edges.items()
            if "lower" in points and "upper" in points
        }

    def completed_sensor_ids(self) -> tuple[str, ...]:
        complete = self.annotation_edges()
        return tuple(
            sensor_id
            for sensor_id in SENSOR_IDS
            if sensor_id in complete and self._visibility.get(sensor_id, True)
        )

    def is_holder_visible(self, sensor_id: str) -> bool:
        if sensor_id not in SENSOR_IDS:
            raise ValueError(f"unrecognised holder identity: {sensor_id}")
        return bool(self._visibility.get(sensor_id, sensor_id in self.annotation_edges()))

    def set_holder_visible(self, sensor_id: str, visible: bool) -> None:
        if sensor_id not in SENSOR_IDS:
            raise ValueError(f"unrecognised holder identity: {sensor_id}")
        self._visibility[sensor_id] = bool(visible)
        for endpoint in ("lower", "upper"):
            handle = self._handles.get((sensor_id, endpoint))
            if handle is not None:
                handle.setVisible(bool(visible) and self._show_edges)
        self._redraw_overlays()

    def clear_holder(self, sensor_id: str, *, emit: bool = True) -> None:
        """Forget stale endpoints so an occluded holder can be identified again."""

        if sensor_id not in SENSOR_IDS:
            raise ValueError(f"unrecognised holder identity: {sensor_id}")
        for endpoint in ("lower", "upper"):
            handle = self._handles.pop((sensor_id, endpoint), None)
            if handle is not None:
                self._scene.removeItem(handle)
        self._edges.pop(sensor_id, None)
        self._centers.pop(sensor_id, None)
        self._visibility.pop(sensor_id, None)
        self._confidence.pop(sensor_id, None)
        self._endpoint_observed.pop(sensor_id, None)
        self._observation_source.pop(sensor_id, None)
        self._redraw_overlays()
        if emit:
            self.annotationChanged.emit()

    def set_frame(self, image_rgb: np.ndarray, *, fit: bool = False) -> None:
        image = np.asarray(image_rgb)
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError("video frame must be an H×W×3 RGB or H×W×4 RGBA array")
        if image.dtype != np.uint8:
            raise ValueError("video-frame display requires uint8 colour samples")
        self._rgb_image = np.ascontiguousarray(image)
        height, width, channels = self._rgb_image.shape
        image_format = (
            QImage.Format.Format_RGB888 if channels == 3 else QImage.Format.Format_RGBA8888
        )
        qt_image = QImage(
            self._rgb_image.data,
            width,
            height,
            channels * width,
            image_format,
        ).copy()
        self._pixmap_item.setPixmap(QPixmap.fromImage(qt_image))
        self._scene.setSceneRect(QRectF(0.0, 0.0, float(width), float(height)))
        if fit or self._auto_fit_pending:
            self.fit_frame()
            self._auto_fit_pending = False

    def fit_frame(self) -> None:
        if not self._pixmap_item.pixmap().isNull():
            self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def set_mapping_target(self, sensor_id: str | None, endpoint: str = "lower") -> None:
        if sensor_id is not None and sensor_id not in SENSOR_IDS:
            raise ValueError(f"unrecognised holder identity: {sensor_id}")
        if endpoint not in ("lower", "upper"):
            raise ValueError("endpoint must be 'lower' or 'upper'")
        self._active_sensor = sensor_id
        self._active_endpoint = endpoint
        self._mapping_enabled = sensor_id is not None and self._editable
        self._update_cursor()

    def set_mapping_enabled(self, enabled: bool) -> None:
        self._mapping_enabled = bool(enabled) and self._editable
        self._update_cursor()

    def set_editable(self, editable: bool) -> None:
        """Freeze investigator coordinates while a scientific worker consumes them."""

        self._editable = bool(editable)
        for handle in self._handles.values():
            handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, self._editable)
        self.set_mapping_enabled(self._editable and self._active_sensor is not None)
        if not self._editable:
            self._roi_drawing_enabled = False
            self._roi_start = None
        self._update_cursor()

    def set_overlay_visibility(
        self,
        *,
        edges: bool | None = None,
        centers: bool | None = None,
        chain: bool | None = None,
        labels: bool | None = None,
    ) -> None:
        if edges is not None:
            self._show_edges = bool(edges)
        if centers is not None:
            self._show_centers = bool(centers)
        if chain is not None:
            self._show_chain = bool(chain)
        if labels is not None:
            self._show_labels = bool(labels)
        for (sensor_id, _endpoint), handle in self._handles.items():
            handle.setVisible(self._show_edges and self._visibility.get(sensor_id, True))
        self._redraw_overlays()

    def set_edge(
        self,
        sensor_id: str,
        lower_xy: Sequence[float],
        upper_xy: Sequence[float],
        *,
        emit: bool = True,
    ) -> None:
        if sensor_id not in SENSOR_IDS:
            raise ValueError(f"unrecognised holder identity: {sensor_id}")
        lower = _point_array(lower_xy)
        upper = _point_array(upper_xy)
        if np.linalg.norm(upper - lower) < 1.0e-9:
            raise ValueError("holder rear-edge endpoints must not coincide")
        self._suppress_changes = True
        try:
            self._edges[sensor_id] = {"lower": lower, "upper": upper}
            if emit:
                self._visibility[sensor_id] = True
                self._endpoint_observed[sensor_id] = (True, True)
            self._set_handle(sensor_id, "lower", lower)
            self._set_handle(sensor_id, "upper", upper)
        finally:
            self._suppress_changes = False
        self._redraw_overlays()
        if emit:
            self.edgeChanged.emit(sensor_id, lower.copy(), upper.copy())
            self.annotationChanged.emit()

    def set_edges(
        self,
        edges: Mapping[str, tuple[Sequence[float], Sequence[float]]],
        *,
        emit: bool = True,
    ) -> None:
        self.clear_annotations(emit=False)
        for sensor_id, (lower, upper) in edges.items():
            self.set_edge(sensor_id, lower, upper, emit=False)
        if emit:
            self.annotationChanged.emit()

    def set_tracking_overlay(
        self,
        edges: Mapping[str, tuple[Sequence[float], Sequence[float]]],
        *,
        centers: Mapping[str, Sequence[float]] | None = None,
        visibility: Mapping[str, bool] | None = None,
        confidence: Mapping[str, float] | None = None,
        endpoint_observed: Mapping[str, Sequence[bool]] | None = None,
        observation_source: Mapping[str, str] | None = None,
        review_status: Mapping[str, dict] | None = None,
    ) -> None:
        self._review_status = dict(review_status or {})
        self._visibility = dict(visibility or {})
        self._confidence = {key: float(value) for key, value in (confidence or {}).items()}
        self._endpoint_observed = {
            sensor_id: (bool(values[0]), bool(values[1]))
            for sensor_id, values in (endpoint_observed or {}).items()
        }
        self._observation_source = {
            str(sensor_id): str(source)
            for sensor_id, source in (observation_source or {}).items()
        }
        self._centers = {
            key: _point_array(value)
            for key, value in (centers or {}).items()
            if np.all(np.isfinite(value))
        }
        self._suppress_changes = True
        try:
            for sensor_id, pair in edges.items():
                if not self._visibility.get(sensor_id, True):
                    continue
                lower, upper = pair
                if np.all(np.isfinite(lower)) and np.all(np.isfinite(upper)):
                    self.set_edge(sensor_id, lower, upper, emit=False)
            for sensor_id in SENSOR_IDS:
                visible = self._visibility.get(sensor_id, sensor_id in edges)
                for endpoint in ("lower", "upper"):
                    handle = self._handles.get((sensor_id, endpoint))
                    if handle is not None:
                        handle.setVisible(visible and self._show_edges)
            for sensor_id, review in self._review_status.items():
                for index, endpoint in enumerate(("lower", "upper")):
                    if review["status"][index] == "missing":
                        self._edges.get(sensor_id, {}).pop(endpoint, None)
                        handle = self._handles.get((sensor_id, endpoint))
                        if handle is not None:
                            handle.setVisible(False)
                        continue
                    point = np.asarray(review["points"][index], float)
                    if np.isfinite(point).all():
                        self._edges.setdefault(sensor_id, {})[endpoint] = point.copy()
                        self._set_handle(sensor_id, endpoint, point)
                        self._handles[(sensor_id, endpoint)].setVisible(self._show_edges)
        finally:
            self._suppress_changes = False
        self._redraw_overlays()

    def set_centers(self, centers: Mapping[str, Sequence[float]]) -> None:
        self._centers = {sensor_id: _point_array(value) for sensor_id, value in centers.items()}
        self._redraw_overlays()

    def clear_annotations(self, *, emit: bool = True) -> None:
        for handle in self._handles.values():
            self._scene.removeItem(handle)
        self._handles.clear()
        self._edges.clear()
        self._centers.clear()
        self._visibility.clear()
        self._confidence.clear()
        self._endpoint_observed.clear()
        self._observation_source.clear()
        self._review_status.clear()
        self._redraw_overlays()
        if emit:
            self.annotationChanged.emit()

    def _set_handle(self, sensor_id: str, endpoint: str, position: np.ndarray) -> None:
        key = (sensor_id, endpoint)
        handle = self._handles.get(key)
        if handle is None:
            color = PLOT_COLORS[SENSOR_IDS.index(sensor_id) % len(PLOT_COLORS)]
            handle = _EndpointHandle(sensor_id, endpoint, position, color, self._handle_moved)
            handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, self._editable)
            handle.setVisible(self._show_edges and self._visibility.get(sensor_id, True))
            self._scene.addItem(handle)
            self._handles[key] = handle
        else:
            handle.setPos(float(position[0]), float(position[1]))
            handle.setVisible(self._show_edges and self._visibility.get(sensor_id, True))
        observed = self._endpoint_observed.get(sensor_id, (True, True))[
            0 if endpoint == "lower" else 1
        ]
        display = observation_display(
            self._observation_source.get(sensor_id, "unreported"),
            self._endpoint_observed.get(sensor_id, (True, True)),
            self._confidence.get(sensor_id, 1.0),
        )
        color = PLOT_COLORS[SENSOR_IDS.index(sensor_id) % len(PLOT_COLORS)]
        if display.model_prediction:
            handle.setBrush(Qt.BrushStyle.NoBrush)
            handle.setPen(QPen(QColor(COLORS["orange"] if display.warning else color), 2.2))
            handle.setToolTip(f"{sensor_id} {endpoint} · {display.detail}")
        elif observed:
            handle.setBrush(QColor(color))
            handle.setPen(QPen(QColor("#FFFFFF"), 1.4))
            handle.setToolTip(
                f"{sensor_id} {endpoint} rear-edge endpoint · "
                + (display.detail if display.qualifier else "image observed")
            )
        else:
            handle.setBrush(Qt.BrushStyle.NoBrush)
            handle.setPen(QPen(QColor(COLORS["orange"]), 2.2))
            handle.setToolTip(
                f"{sensor_id} {endpoint} endpoint is MODEL-INFERRED from a partial rear edge; "
                "it is not an independent image observation."
            )
        review = self._review_status.get(sensor_id)
        if review:
            source_warning = handle.toolTip() if not observed or display.model_prediction else ""
            status = review["status"][0 if endpoint == "lower" else 1]
            color = {"green": "#16a34a", "blue": "#2563eb", "missing": "#dc2626"}.get(status, "#eab308")
            handle.setBrush(Qt.BrushStyle.NoBrush if status == "invisible" else QColor(color))
            handle.setPen(QPen(QColor(color), 1.2))
            handle.setToolTip(
                f"{endpoint} endpoint\n{review['tooltip']}"
                + (f"\n{source_warning}" if source_warning else "")
            )
        elif display.qualifier in {"manual reviewed", "manual draft"}:
            handle.setBrush(QColor("#2563eb" if display.qualifier == "manual reviewed" else "#eab308"))

    def _draw_review_evidence(self):
        """Missing markers live in an explicitly labelled gutter, not invented positions."""
        if not self._show_edges:
            return
        for sensor, review in self._review_status.items():
            for endpoint, status in enumerate(review["status"]):
                if status != "missing":
                    continue
                x, y = 12 + endpoint * 100, 18 + SENSOR_IDS.index(sensor) * 18
                for sign in (-1, 1):
                    cross = QGraphicsLineItem(x - 4, y - sign * 4, x + 4, y + sign * 4)
                    cross.setPen(QPen(QColor("#dc2626"), 1.4))
                    cross.setToolTip(review["tooltip"] + "\nMissing marker: no image position assigned.")
                    self._add_overlay(cross)
                label = QGraphicsSimpleTextItem(f"{sensor} {'lower' if endpoint == 0 else 'upper'} missing")
                label.setPos(x + 6, y - 7)
                label.setBrush(QColor("#dc2626"))
                label.setToolTip(review["tooltip"])
                self._add_overlay(label)
            if review["disagreement"]:
                for endpoint in (0, 1):
                    if review["direction_usable"][:, endpoint].all():
                        points = review["directions"][:, endpoint]
                        line = QGraphicsLineItem(*points[0], *points[1])
                        pen = QPen(QColor("#eab308"), 0.8)
                        pen.setCosmetic(True)
                        line.setPen(pen)
                        line.setToolTip(review["tooltip"])
                        self._add_overlay(line)
                        for direction, point in enumerate(points):
                            dot = QGraphicsEllipseItem(-3, -3, 6, 6)
                            dot.setPos(*point)
                            dot.setBrush(QColor("#eab308") if review["direction_visible"][direction, endpoint]
                                         else Qt.BrushStyle.NoBrush)
                            dot.setPen(pen)
                            dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                            dot.setToolTip(review["tooltip"])
                            self._add_overlay(dot)
            if self._show_labels and not self._visibility.get(sensor, False):
                points = np.asarray(review["points"])
                usable = np.isfinite(points).all(-1)
                if usable.any():
                    label = QGraphicsSimpleTextItem(f"{sensor} · needs review")
                    label.setPos(*(points[usable][0] + [7, -15]))
                    label.setBrush(QColor("#eab308"))
                    label.setToolTip(review["tooltip"])
                    self._add_overlay(label)

    def set_observation_provenance(self, sensor_id: str, source: str) -> None:
        """Refresh manual edit/review presentation without changing tracking evidence."""
        self._observation_source[sensor_id] = source
        self._review_status.pop(sensor_id, None)
        self._endpoint_observed[sensor_id] = (True, True)
        self._confidence.pop(sensor_id, None)
        for endpoint, position in self._edges.get(sensor_id, {}).items():
            self._set_handle(sensor_id, endpoint, position)
        self._redraw_overlays()

    def _place_endpoint(self, image_xy: np.ndarray) -> None:
        if self._active_sensor is None:
            return
        sensor_id = self._active_sensor
        endpoint = self._active_endpoint
        self._visibility[sensor_id] = True
        observed = list(self._endpoint_observed.get(sensor_id, (False, False)))
        observed[0 if endpoint == "lower" else 1] = True
        self._endpoint_observed[sensor_id] = (observed[0], observed[1])
        self._edges.setdefault(sensor_id, {})[endpoint] = image_xy.copy()
        self._set_handle(sensor_id, endpoint, image_xy)
        self.endpointPlaced.emit(sensor_id, endpoint, image_xy.copy())
        if endpoint == "lower":
            self._active_endpoint = "upper"
        else:
            points = self._edges[sensor_id]
            if np.linalg.norm(points["upper"] - points["lower"]) < 1.0e-9:
                self._active_endpoint = "upper"
                return
            self.edgeChanged.emit(sensor_id, points["lower"].copy(), points["upper"].copy())
            index = SENSOR_IDS.index(sensor_id)
            # Continuing an incomplete map must not overwrite loaded/reviewed edges.
            complete = self.annotation_edges()
            following = next((key for key in SENSOR_IDS[index + 1:] if key not in complete), None)
            self.set_mapping_target(following, "lower")
            self.mappingCompleted.emit(sensor_id)
        self._redraw_overlays()
        self.annotationChanged.emit()

    def _handle_moved(self, sensor_id: str, endpoint: str, value: np.ndarray) -> None:
        if self._suppress_changes:
            return
        self._edges.setdefault(sensor_id, {})[endpoint] = _point_array(value)
        points = self._edges[sensor_id]
        self._redraw_overlays()
        if "lower" in points and "upper" in points:
            self.edgeChanged.emit(sensor_id, points["lower"].copy(), points["upper"].copy())
        self.annotationChanged.emit()

    def set_model_contours(self, contours) -> None:
        """Display-only outlines; never feed annotation or tracking calculations."""
        self._model_contours = {}
        for sensor, paths in contours.items():
            values = []
            for path in paths:
                value = np.asarray(path, float)
                if value.ndim == 2 and value.shape[1] == 2 and len(value) >= 3 and np.isfinite(value).all():
                    values.append(value.copy())
            if values:
                self._model_contours[sensor] = values
        self._redraw_overlays()

    def _redraw_overlays(self) -> None:
        for item in self._overlay_items:
            self._scene.removeItem(item)
        self._overlay_items.clear()
        if self._model_contours:
            from PySide6.QtGui import QPainterPath

            for sensor, contours in self._model_contours.items():
                path = QPainterPath()
                for contour in contours:
                    path.moveTo(float(contour[0, 0]), float(contour[0, 1]))
                    for point in contour[1:]:
                        path.lineTo(float(point[0]), float(point[1]))
                    path.closeSubpath()
                item = QGraphicsPathItem(path)
                pen = QPen(QColor("#16c6dd"), 1.0)
                pen.setCosmetic(True)
                item.setPen(pen)
                item.setToolTip(f"{sensor} · planar, video-driven model contour · not measured 3D motion")
                item.setZValue(15)
                self._add_overlay(item)
        self._draw_review_evidence()
        reference = getattr(self, "_reference_scale_line", None)
        if reference is not None:
            line = QGraphicsLineItem(*reference[0], *reference[1])
            pen = QPen(QColor("#ffcf40"), EDGE_STROKE_WIDTH)
            pen.setCosmetic(True)  # Pixel inspection must not magnify the annotation stroke.
            line.setPen(pen)
            line.setZValue(45)
            self._add_overlay(line)
            for x, y in reference:
                dot = QGraphicsEllipseItem(-4, -4, 8, 8)
                dot.setPos(float(x), float(y))
                dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                dot.setBrush(Qt.BrushStyle.NoBrush)
                dot.setPen(QPen(QColor("#ffcf40"), 1.0))
                dot.setZValue(46)
                self._add_overlay(dot)
        visible_centers: list[np.ndarray] = []

        for sensor_id in reversed(SENSOR_IDS):
            points = self._edges.get(sensor_id, {})
            visible = self._visibility.get(sensor_id, True)
            if "lower" not in points or "upper" not in points or not visible:
                continue
            lower, upper = points["lower"], points["upper"]
            color = QColor(PLOT_COLORS[SENSOR_IDS.index(sensor_id) % len(PLOT_COLORS)])
            confidence = self._confidence.get(sensor_id, 1.0)
            observed = self._endpoint_observed.get(sensor_id, (True, True))
            source = self._observation_source.get(sensor_id, "unreported")
            display = observation_display(source, observed, confidence)
            partial = display.partial
            if display.warning:
                color = QColor(COLORS["orange"])
            if self._show_edges:
                line = QGraphicsLineItem(float(lower[0]), float(lower[1]), float(upper[0]), float(upper[1]))
                line.setPen(
                    QPen(color, EDGE_STROKE_WIDTH, Qt.PenStyle.DashLine if partial else Qt.PenStyle.SolidLine)
                )
                line.setToolTip(f"{sensor_id}: {display.detail}")
                line.setZValue(15.0)
                self._add_overlay(line)

            center = self._centers.get(sensor_id)
            if center is not None:
                visible_centers.append(center)
                if self._show_centers:
                    dot = QGraphicsEllipseItem(float(center[0]) - 3.8, float(center[1]) - 3.8, 7.6, 7.6)
                    dot.setBrush(color)
                    dot.setPen(QPen(QColor("#FFFFFF"), 1.1))
                    dot.setZValue(24.0)
                    if partial:
                        dot.setToolTip(
                            f"{sensor_id} sensing centre uses coordinate source={source}; "
                            "underlying raw endpoint evidence remains separate."
                        )
                    self._add_overlay(dot)
            if self._show_labels:
                anchor = center if center is not None else (lower + upper) / 2.0
                qualifier = display.qualifier
                if display.low_confidence:
                    qualifier = f"{qualifier} · low confidence" if qualifier else "low confidence"
                label = QGraphicsSimpleTextItem(
                    f"{sensor_id} · {qualifier}" if qualifier else sensor_id
                )
                label.setBrush(color)
                label.setPos(float(anchor[0]) + 7.0, float(anchor[1]) - 15.0)
                label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
                label.setZValue(25.0)
                self._add_overlay(label)

        if self._show_chain and len(visible_centers) >= 2:
            from PySide6.QtGui import QPainterPath

            path = QPainterPath(QPointF(float(visible_centers[0][0]), float(visible_centers[0][1])))
            for point in visible_centers[1:]:
                path.lineTo(float(point[0]), float(point[1]))
            item = QGraphicsPathItem(path)
            item.setPen(QPen(QColor("#36D7C3"), 2.0, Qt.PenStyle.DashLine))
            item.setZValue(12.0)
            self._add_overlay(item)

        base = self._centers.get("S8")
        if base is not None and self._show_labels:
            label = QGraphicsSimpleTextItem("S8/C7 origin")
            label.setBrush(QColor("#8FFFE6"))
            label.setPos(float(base[0]) + 8.0, float(base[1]) + 5.0)
            label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations, True)
            label.setZValue(26.0)
            self._add_overlay(label)

        if self._roi_rect is not None:
            roi_item = QGraphicsRectItem(self._roi_rect.normalized())
            roi_color = QColor("#FFD166" if not self._roi_locked else "#36D7C3")
            roi_item.setPen(QPen(roi_color, 2.0, Qt.PenStyle.DashLine))
            roi_item.setBrush(QColor(roi_color.red(), roi_color.green(), roi_color.blue(), 24))
            roi_item.setZValue(40.0)
            roi_item.setToolTip(
                "Locked upright native-pixel holder ROI"
                if self._roi_locked
                else "Uncommitted upright native-pixel holder ROI"
            )
            self._add_overlay(roi_item)

    def _add_overlay(self, item: QGraphicsItem) -> None:
        # Overlays are display-only. In particular, the filled ROI lies above
        # endpoint handles in paint order but must not capture their drags.
        item.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self._scene.addItem(item)
        self._overlay_items.append(item)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt API
        factor = 1.18 if event.angleDelta().y() > 0 else 1.0 / 1.18
        scale_now = float(self.transform().m11())
        if 0.04 <= scale_now * factor <= 24.0:
            self.scale(factor, factor)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        if event.button() is Qt.MouseButton.MiddleButton:
            self._last_pan_position = event.position().toPoint()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() is Qt.MouseButton.LeftButton:
            image_point = self.mapToScene(event.position().toPoint())
            image_xy = np.array([image_point.x(), image_point.y()], dtype=np.float64)
            if (
                self._roi_drawing_enabled
                and not self._roi_locked
                and self._pixmap_item.contains(self._pixmap_item.mapFromScene(image_point))
            ):
                self._roi_start = QPointF(image_point)
                self._roi_rect = QRectF(self._roi_start, self._roi_start)
                self._redraw_overlays()
                event.accept()
                return
            reference_drawing = getattr(self, "_reference_edge_drawing", False)
            self.imagePointClicked.emit(image_xy.copy())
            if reference_drawing:
                event.accept()
                return
            # itemAt() returns the painted ROI even when it ignores mouse buttons.
            # Find an endpoint anywhere under the cursor before arming placement;
            # Qt then routes the ordinary drag past the display-only overlays.
            endpoint_hit = any(
                isinstance(item, _EndpointHandle)
                for item in self.items(event.position().toPoint())
            )
            if (
                self._mapping_enabled
                and self._active_sensor is not None
                and not endpoint_hit
                and self._pixmap_item.contains(self._pixmap_item.mapFromScene(image_point))
            ):
                self._place_endpoint(image_xy)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        if self._last_pan_position is not None:
            point = event.position().toPoint()
            delta = point - self._last_pan_position
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            self._last_pan_position = point
            event.accept()
            return
        if self._roi_start is not None:
            point = self.mapToScene(event.position().toPoint())
            if self._rgb_image is not None:
                height, width = self._rgb_image.shape[:2]
                point = QPointF(
                    min(max(0.0, point.x()), float(width)),
                    min(max(0.0, point.y()), float(height)),
                )
            self._roi_rect = QRectF(self._roi_start, point).normalized()
            self._redraw_overlays()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        if event.button() is Qt.MouseButton.MiddleButton:
            self._last_pan_position = None
            self._update_cursor()
            event.accept()
            return
        if event.button() is Qt.MouseButton.LeftButton and self._roi_start is not None:
            self._roi_start = None
            rect = self._roi_rect.normalized() if self._roi_rect is not None else None
            if rect is None or rect.width() < 2.0 or rect.height() < 2.0:
                self._roi_rect = None
            self._roi_drawing_enabled = False
            self._update_cursor()
            self._redraw_overlays()
            payload = self.roi_rect()
            self.roiChanged.emit(payload)
            self.roiDrawingFinished.emit(payload)
            event.accept()
            return
        super().mouseReleaseEvent(event)
