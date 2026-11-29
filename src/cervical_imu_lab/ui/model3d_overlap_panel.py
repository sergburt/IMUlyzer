"""Read-only acquisition-camera overlap views for the dedicated 3D workspace."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PySide6.QtCore import QLineF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.services.model3d_figures import draw_heatmap, draw_timeline
from cervical_imu_lab.video.model3d.display import pair_heatmap_values as pair_heatmap_values
from cervical_imu_lab.video.model3d.grading import DEFAULT_SCALE, DEPTH_DESCRIPTION, normalize_scale
from cervical_imu_lab.video.model3d.overlap import ModelOverlapReport

from .loading_figure_canvas import FigureCanvasQTAgg
from .style import COLORS


class _TimelineCanvas(FigureCanvasQTAgg):
    """Paint the live cursor over every Qt repaint, independent of Agg blitting.

    The frozen plot stays in Agg. Its animated line supplies axes/time geometry
    only; it is not part of saved scientific figures or a cached pixel buffer.
    """

    playhead = None

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        line = self.playhead
        if line is None or not line.get_visible() or not hasattr(self, "renderer"):
            return
        axes = line.axes
        if axes not in self.figure.axes:
            return
        ratio = self.device_pixel_ratio
        bounds = axes.bbox
        x = float(axes.transData.transform((line.get_xdata()[0], 0))[0]) / ratio
        top = (self.figure.bbox.height - bounds.y1) / ratio
        rect = QRectF(bounds.x0 / ratio, top, bounds.width / ratio, bounds.height / ratio)
        if not np.isfinite(x) or not rect.left() <= x <= rect.right():
            return
        painter = QPainter(self)
        try:
            # Deliberately contrast with every grade (including orange). A thin
            # antialiased orange line can blend into the dense status raster at
            # native Windows scaling even though it is present in a pixel test.
            # Use logical-pixel widths, independent of plot DPI/interface scale.
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.save()
            painter.setClipRect(rect)
            for color, width in (("#FFFFFF", 7.0), (COLORS["navy"], 5.0), (line.get_color(), 1.5)):
                pen = QPen(QColor(color))
                pen.setWidthF(width)
                painter.setPen(pen)
                painter.drawLine(QLineF(x, rect.top(), x, rect.bottom()))
            painter.restore()
            # A tag also makes the marker recognizable amongst vertical status
            # marks. Keep it inside the axes, away from titles and the legend.
            font = QFont(self.font())
            font.setPixelSize(12)
            font.setBold(True)
            painter.setFont(font)
            label = f"{float(line.get_xdata()[0]):.3f} s"
            width = painter.fontMetrics().horizontalAdvance(label) + 12
            height = painter.fontMetrics().height() + 6
            left = max(rect.left(), min(x + 5, rect.right() - width))
            tag = QRectF(left, rect.top() + 3, width, height)
            painter.fillRect(tag, QColor(COLORS["navy"]))
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)
        finally:
            painter.end()


class Model3DOverlapPanel(QWidget):
    """Analysis content; its parent owns full collapse and vertical resizing."""

    frameSeekRequested = Signal(int)

    def __init__(self, parent: QWidget | None = None, *, defer_hidden_rendering: bool = False) -> None:
        super().__init__(parent)
        self._report: ModelOverlapReport | None = None
        self._interference_scale = DEFAULT_SCALE
        self._frame_index: int | None = None
        self._timestamp_s: float | None = None
        self._playhead = None
        self._heatmap_dirty = True
        self._timeline_dirty = True
        self._defer_hidden_rendering = defer_hidden_rendering
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.interpretation = QLabel(
            "Projected visual overlap is measured in the acquisition-camera projection. "
            "Possible model intersection is a separate, unconfirmed model check. "
            "Neither proves physical contact. Depth/order may be assumed or unknown; "
            "rotating the display camera does not change these results."
        )
        self.interpretation.setWordWrap(True)
        self.interpretation.hide()
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.hide()
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self.timeline_figure = Figure(figsize=(9, 3), layout="constrained")
        self.timeline_canvas = _TimelineCanvas(self.timeline_figure)
        self.timeline_canvas.setToolTip(
            "Clear includes close outlines without projected overlap. "
            "Projected overlap is shared area in the acquisition-camera view, not physical penetration."
        )
        self.tabs.addTab(self.timeline_canvas, "Timeline")
        heatmap_page = QWidget()
        heatmap_layout = QVBoxLayout(heatmap_page)
        self.metric_selector = QComboBox()
        self.metric_selector.addItem("Maximum projected overlap thickness (mm)", "depth")
        self.metric_selector.addItem("Projected overlap duration (s)", "duration")
        self.metric_selector.addItem("Maximum covered-edge fraction", "covered_edge")
        self.metric_selector.setToolTip(
            "Measured pair observations only. Missing/model-only observations are not treated as clear. "
            "Covered-edge fraction is the maximum across both holders and observed frames."
        )
        heatmap_layout.addWidget(self.metric_selector)
        self.heatmap_figure = Figure(figsize=(6, 3), layout="constrained")
        self.heatmap_canvas = FigureCanvasQTAgg(self.heatmap_figure)
        heatmap_layout.addWidget(self.heatmap_canvas, 1)
        self.tabs.addTab(heatmap_page, "Pair heatmap")
        self.event_table = QTableWidget(0, 8)
        self.event_table.setHorizontalHeaderLabels(
            [
                "Holders",
                "Start (s / frame)",
                "End (s / frame)",
                "Duration (s)",
                "Max covered edge",
                "Evidence",
                "Depth / order",
                "Interpretation",
            ]
        )
        self.event_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.event_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.event_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.event_table.horizontalHeader().setStretchLastSection(True)
        self.event_table.cellClicked.connect(self._event_clicked)
        self.tabs.addTab(self.event_table, "Events")
        self.frame_status = QLabel()
        self.frame_status.setWordWrap(True)
        self.frame_status.hide()
        self.metric_selector.currentIndexChanged.connect(self._metric_changed)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.set_report(None)

    @property
    def report(self) -> ModelOverlapReport | None:
        return self._report

    def set_interference_scale(self, scale):
        scale = normalize_scale(scale)
        if scale != self._interference_scale:
            self._interference_scale = scale
            # Grading is a view change, not new evidence. Keep the current
            # frame/cursor and event table alive while hidden, then replace the
            # artwork and restore its cursor together when it becomes visible.
            self._timeline_dirty = True
            self._heatmap_dirty = True
            if not self._defer_hidden_rendering or self.isVisible():
                self._draw_timeline()
                if self.tabs.currentIndex() == 1:
                    self._draw_heatmap()

    def set_report(self, report: ModelOverlapReport | None) -> None:
        self._report = report
        self._heatmap_dirty = True
        self._timeline_dirty = True
        self._playhead = None
        self.timeline_canvas.playhead = None
        self.event_table.setRowCount(0 if report is None else len(report.events))
        if report is None:
            self.status_label.setText("No overlap report. Build or load a compatible 3D sidecar.")
        else:
            self.timeline_canvas.setToolTip(
                "Clear includes close outlines without projected overlap. "
                "Projected overlap is shared area in the acquisition-camera view, not physical penetration. "
                "High covered-edge fraction: at least "
                f"{report.thresholds.high_covered_edge_fraction:.0%} of either mapped model edge "
                "lies within the other holder's projected silhouette. Front/back order is unknown."
            )
            missing = int(np.count_nonzero(~report.pair_available))
            model_only = int(np.count_nonzero(report.model_only_pair))
            self.status_label.setText(
                f"{len(report.sensor_pairs)} holder pairs · {len(report.frame_indices)} sampled frames · "
                f"{missing} missing pair observations · {model_only} model-only pair observations · "
                f"thresholds: {report.thresholds.validation_state.replace('_', ' ')}. "
                "Timeline marks are individual observations; gaps are not interpolated."
            )
            for row, event in enumerate(report.events):
                values = (
                    f"{event.sensor_a} / {event.sensor_b}",
                    f"{event.start_pts_s:.3f} / {event.start_frame_index}",
                    f"{event.end_pts_s:.3f} / {event.end_frame_index}",
                    f"{event.duration_s:.3f}",
                    f"{event.maximum_covered_edge_fraction:.1%}",
                    event.evidence_class.replace("_", " "),
                    event.depth_order.replace("_", " "),
                    "Projected overlap; not contact",
                )
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setData(Qt.ItemDataRole.UserRole, event.start_frame_index)
                    item.setToolTip(
                        f"Seek frame {event.start_frame_index}. {event.sample_count} observations; "
                        "duration is saved end PTS minus start PTS (a single-frame event has zero span). "
                        "Acquisition-camera projection; model depth/order is not independently measured."
                    )
                    self.event_table.setItem(row, column, item)
        self.timeline_canvas.setToolTip(DEPTH_DESCRIPTION)
        if not self._defer_hidden_rendering or self.isVisible():
            self._draw_timeline()
            if self.tabs.currentIndex() == 1 or report is None:
                self._draw_heatmap()
        self.set_frame(self._frame_index, timestamp_s=self._timestamp_s)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._timeline_dirty:
            self._draw_timeline()
        elif self.tabs.currentIndex() == 0 and self._playhead is not None:
            self.timeline_canvas.update()
        if self.tabs.currentIndex() == 1 and self._heatmap_dirty:
            self._draw_heatmap()

    def _draw_timeline(self) -> None:
        self._timeline_dirty = False
        self._playhead = None
        self.timeline_canvas.playhead = None
        ax = draw_timeline(self.timeline_figure, self._report, self._interference_scale)
        if self._report is not None:
            # This is a display overlay, not data. axvline/add_line attempts to
            # invert transData to update data limits; a collapsed splitter can
            # still have a zero-height canvas in showEvent, making that matrix
            # singular. add_artist skips data-limit inference and remains safe
            # until Qt gives the reopened plot its final nonzero geometry.
            self._playhead = Line2D(
                [ax.get_xlim()[0]] * 2, [0, 1], transform=ax.get_xaxis_transform(),
                color=COLORS["orange"], linewidth=1.2, visible=False, animated=True, zorder=10,
            )
            ax.add_artist(self._playhead)
        self.timeline_canvas.playhead = self._playhead
        # Rebuilding the axes must be a complete operation: never leave the new
        # line hidden until a later playback tick or an external caller repairs
        # it. This also covers grading changes while playback is paused.
        self.set_frame(self._frame_index, timestamp_s=self._timestamp_s)
        self.timeline_canvas.draw_idle()

    def _paint_playhead(self) -> None:
        """Playback moves one line, not thousands of frozen status marks."""
        self.timeline_canvas.update()

    def _draw_heatmap(self) -> None:
        draw_heatmap(
            self.heatmap_figure, self._report, self.metric_selector.currentData(), self._interference_scale
        )
        self._heatmap_dirty = False
        self.heatmap_canvas.draw_idle()

    def _metric_changed(self, _index: int) -> None:
        self._heatmap_dirty = True
        if self.tabs.currentIndex() == 1 and (not self._defer_hidden_rendering or self.isVisible()):
            self._draw_heatmap()

    def _tab_changed(self, index: int) -> None:
        if self._defer_hidden_rendering and not self.isVisible():
            return
        if index == 1 and self._heatmap_dirty:
            self._draw_heatmap()
        elif index == 0:
            if self._timeline_dirty:
                self._draw_timeline()
            else:
                self.set_frame(self._frame_index, timestamp_s=self._timestamp_s)
                self.timeline_canvas.draw_idle()

    def _event_clicked(self, row: int, column: int) -> None:
        item = self.event_table.item(row, column)
        if item is not None:
            self.frameSeekRequested.emit(int(item.data(Qt.ItemDataRole.UserRole)))

    def set_frame(self, frame_index: int | None, *, timestamp_s: float | None = None) -> None:
        self._frame_index = frame_index
        self._timestamp_s = timestamp_s
        report = self._report
        matches = (
            np.array([], dtype=int)
            if report is None or frame_index is None
            else np.flatnonzero(report.frame_indices == frame_index)
        )
        # Follow the decoded video PTS even between sampled overlap frames.
        # This does not interpolate observations or imply evidence at that frame.
        cursor_time = timestamp_s
        if cursor_time is None and matches.size:
            cursor_time = float(report.timestamps_s[int(matches[0])])
        if self._playhead is not None:
            visible = frame_index is not None and cursor_time is not None and np.isfinite(cursor_time)
            self._playhead.set_visible(bool(visible))
            if visible:
                self._playhead.set_xdata([cursor_time] * 2)
            self._paint_playhead()
        if not matches.size:
            self.frame_status.setText("No overlap observations at this exact frame.")
            return
        row = int(matches[0])
        possible = int(
            np.count_nonzero(report.model_consistency_state[row] == "aabb_candidate_not_confirmed")
        )
        missing = int(np.count_nonzero(~report.pair_available[row]))
        model_only = int(np.count_nonzero(report.model_only_pair[row]))
        self.frame_status.setText(
            f"Frame {frame_index} · {report.timestamps_s[row]:.3f} s · "
            f"{missing} missing / {model_only} model-only pairs. "
            f"Possible model intersection: {possible} unconfirmed bounding-box candidates; "
            "not a contact test."
        )
