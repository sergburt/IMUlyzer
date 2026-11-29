"""Interaction controls outside the unchanged publication artwork."""

import numpy as np
from matplotlib.backend_bases import ResizeEvent
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from .loading_figure_canvas import FigureCanvasQTAgg


class ExplorationToolbar(NavigationToolbar2QT):
    # Scientific exports go through the workspace's exact-source export route.
    toolitems = tuple(item for item in NavigationToolbar2QT.toolitems
                      if item[0] in (None, "Home", "Back", "Forward", "Pan", "Zoom"))


class ScaledArtworkCanvas(FigureCanvasQTAgg):
    """Scale physical publication dimensions; resizing is not a new figure layout."""

    def __init__(self, figure):
        self.artwork_inches = tuple(figure.get_size_inches())
        super().__init__(figure)

    def resizeEvent(self, event):  # noqa: N802
        if self._in_resize_event or self.figure is None:
            return
        self._in_resize_event = True
        try:
            width, height = self.artwork_inches
            dpi = min(event.size().width() / width, event.size().height() / height)
            self.figure.set_dpi(max(1.0, dpi * self.device_pixel_ratio))
            self.figure.set_size_inches(width, height, forward=False)
            QWidget.resizeEvent(self, event)
            ResizeEvent("resize_event", self)._process()
            self.draw_idle()
        finally:
            self._in_resize_event = False


class ArtworkHost(QWidget):
    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        canvas.setParent(self)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        width, height = self.canvas.artwork_inches
        scale = min(self.width() / width, self.height() / height)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
        self.canvas.setGeometry((self.width() - w) // 2, (self.height() - h) // 2, w, h)


class ScientificFigureCanvas(QWidget):
    def __init__(self, figure, parent=None):
        super().__init__(parent)
        self.canvas = ScaledArtworkCanvas(figure)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.toolbar = ExplorationToolbar(self.canvas, self)
        layout.addWidget(self.toolbar)
        self.curves = QListWidget()
        self.curves.setMaximumHeight(75)
        self.curves.setToolTip("Display only: hiding a curve does not change cohort statistics.")
        self._lines = []
        for panel_index, ax in enumerate(figure.axes, 1):
            for line_index, line in enumerate(ax.lines, 1):
                label = getattr(line, "_exploration_label", line.get_label())
                if not label or label.startswith("_"):
                    label = f"Panel {panel_index} · curve {line_index}"
                item = QListWidgetItem(label)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if line.get_visible() else Qt.CheckState.Unchecked)
                self.curves.addItem(item)
                self._lines.append(line)
        self.curves.setVisible(bool(self._lines))
        self.curves.itemChanged.connect(self._visibility)
        layout.addWidget(self.curves)
        layout.addWidget(ArtworkHost(self.canvas), 1)
        self.hover = QLabel("Zoom / pan or hover a curve to inspect values.")
        layout.addWidget(self.hover)
        self.canvas.mpl_connect("motion_notify_event", self._hover)

    def set_controls_visible(self, visible):
        """Presentation only; keep the existing canvas, lines and scientific data."""
        self.toolbar.setVisible(visible)
        self.curves.setVisible(visible and bool(self._lines))

    def _visibility(self, item):
        self._lines[self.curves.row(item)].set_visible(item.checkState() == Qt.CheckState.Checked)
        self.canvas.draw_idle()

    def _hover(self, event):
        if event.inaxes is None:
            return
        nearest = None
        for line in event.inaxes.lines:
            if not line.get_visible():
                continue
            try:
                xy = np.asarray(line.get_xydata(), dtype=float)
                pixels = event.inaxes.transData.transform(xy)
                distances = np.hypot(pixels[:, 0] - event.x, pixels[:, 1] - event.y)
                valid = np.flatnonzero(np.isfinite(distances))
                if not valid.size:
                    continue
                index = valid[np.argmin(distances[valid])]
                candidate = (
                    distances[index],
                    getattr(line, "_exploration_label", line.get_label()),
                    xy[index],
                )
                if nearest is None or candidate[0] < nearest[0]:
                    nearest = candidate
            except (ValueError, TypeError):
                continue
        if nearest is not None and nearest[0] < 20:
            self.hover.setText(f"{nearest[1]} · x={nearest[2][0]:.6g} · y={nearest[2][1]:.6g}")
        else:
            self.hover.setText("Hover a visible curve to inspect its values.")
