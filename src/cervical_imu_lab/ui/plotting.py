"""Interactive plotting facade with PyQtGraph and Matplotlib fallbacks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from html import escape
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from cervical_imu_lab.scientific_figures import (
    draw_endpoint_boxplot_grid,
    draw_sensor_displacement_boxplot_grid,
)
from cervical_imu_lab.services.endpoint_statistics import (
    EndpointObservation,
    SensorDisplacementObservation,
)

from .style import COLORS, PLOT_COLORS

try:  # preferred for interactive scientific traces
    import pyqtgraph as pg

    _PG_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    pg = None
    _PG_AVAILABLE = False

try:  # fallback and publication backend
    from matplotlib.figure import Figure

    from .loading_figure_canvas import FigureCanvasQTAgg

    _MPL_AVAILABLE = True
except Exception:  # pragma: no cover - environment dependent
    FigureCanvasQTAgg = None
    Figure = None
    _MPL_AVAILABLE = False


@dataclass(frozen=True, slots=True)
class PlotSeries:
    x: np.ndarray
    y: np.ndarray
    name: str
    color: str | None = None
    width: float = 1.5
    alpha: float = 1.0
    style: str = "solid"
    symbol: str | None = None


@dataclass(frozen=True, slots=True)
class ChainSeries:
    points: np.ndarray
    name: str
    color: str
    width: float = 2.0
    style: str = "solid"
    symbol: str | None = "o"
    sensor_names: tuple[str, ...] = ()


class ScientificPlotWidget(QWidget):
    """Small common surface for responsive traces and chain animation."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        title: str = "",
        x_label: str = "",
        y_label: str = "",
        minimum_height: int = 180,
        legend_above: bool = False,
    ) -> None:
        super().__init__(parent)
        self._title = title
        self._x_label = x_label
        self._y_label = y_label
        self._backend = "label"
        self._cursor_value: float | None = None
        self._cursor_item: Any = None
        self._chain_item: Any = None
        self._chain_nodes: Any = None
        self._chain_view_range: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._plot = None
        self._axes = None
        self._canvas = None
        self._legend_above = legend_above

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.top_legend = QLabel()
        self.top_legend.setWordWrap(True)
        self.top_legend.setTextFormat(Qt.TextFormat.RichText)
        self.top_legend.hide()
        if legend_above:
            layout.setSpacing(2)
            layout.addWidget(self.top_legend)
        else:
            self.top_legend.setParent(self)
        if _PG_AVAILABLE:
            self._backend = "pyqtgraph"
            self._plot = pg.PlotWidget(background="w")
            self._plot.setMinimumHeight(minimum_height)
            self._plot.showGrid(x=True, y=True, alpha=0.16)
            self._plot.getPlotItem().setDownsampling(auto=True, mode="peak")
            self._plot.getPlotItem().setClipToView(True)
            self._plot.setTitle(title or None, color=COLORS["navy"], size="11pt")
            self._plot.setLabel("bottom", x_label, color=COLORS["muted"])
            self._plot.setLabel("left", y_label, color=COLORS["muted"])
            self._plot.getAxis("bottom").setTextPen(COLORS["muted"])
            self._plot.getAxis("left").setTextPen(COLORS["muted"])
            self._plot.getAxis("bottom").setPen(COLORS["line"])
            self._plot.getAxis("left").setPen(COLORS["line"])
            self._plot.getAxis("bottom").enableAutoSIPrefix(False)
            self._plot.getAxis("left").enableAutoSIPrefix(False)
            layout.addWidget(self._plot)
        elif _MPL_AVAILABLE:
            self._backend = "matplotlib"
            figure = Figure(figsize=(5.2, 3.0), constrained_layout=True)
            self._canvas = FigureCanvasQTAgg(figure)
            self._axes = figure.subplots()
            self._configure_mpl_axes()
            layout.addWidget(self._canvas)
        else:
            label = QLabel(
                "Interactive plotting backend unavailable.\nInstall pyqtgraph or matplotlib.",
                self,
            )
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setProperty("muted", True)
            layout.addWidget(label)

    @property
    def backend_name(self) -> str:
        return self._backend

    def _set_top_legend(self, entries) -> None:
        if not self._legend_above:
            return
        labels = []
        for index, entry in enumerate(entries):
            color = escape(entry.color or PLOT_COLORS[index % len(PLOT_COLORS)], quote=True)
            line = "--" if entry.style == "dash" else "—"
            name = escape(entry.name).replace(" ", "&nbsp;")
            labels.append(f'<span style="color:{color}">{line}</span>&nbsp;{name}')
        text = " &nbsp; · &nbsp; ".join(labels)
        if text != self.top_legend.text():
            self.top_legend.setText(text)
        self.top_legend.setVisible(bool(labels))

    @property
    def chain_view_range(
        self,
    ) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Fixed playback ranges, or ``None`` when chain auto-ranging is active."""

        return self._chain_view_range

    def set_chain_view_range(
        self,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
    ) -> None:
        """Keep the coordinate plane fixed while chain frames are replaced."""

        self._chain_view_range = (
            _validated_axis_range(x_range),
            _validated_axis_range(y_range),
        )
        self._apply_chain_view_range()

    def clear_chain_view_range(self) -> None:
        self._chain_view_range = None
        self._apply_chain_view_range()

    def set_titles(
        self, *, title: str | None = None, x_label: str | None = None, y_label: str | None = None
    ) -> None:
        if title is not None:
            self._title = title
        if x_label is not None:
            self._x_label = x_label
        if y_label is not None:
            self._y_label = y_label
        if self._backend == "pyqtgraph":
            self._plot.setTitle(self._title or None, color=COLORS["navy"], size="11pt")
            self._plot.setLabel("bottom", self._x_label, color=COLORS["muted"])
            self._plot.setLabel("left", self._y_label, color=COLORS["muted"])
        elif self._backend == "matplotlib":
            self._configure_mpl_axes()
            self._canvas.draw_idle()

    def set_series(self, series: Sequence[PlotSeries], *, legend: bool = True) -> None:
        self._set_top_legend(series if legend else ())
        if self._backend == "pyqtgraph":
            item = self._plot.getPlotItem()
            item.clear()
            self._cursor_item = None
            old_legend = item.legend
            if old_legend is not None:
                old_legend.scene().removeItem(old_legend)
                item.legend = None
            if legend and series and not self._legend_above:
                item.addLegend(offset=(8, 8), labelTextColor=COLORS["ink"])
            for index, data in enumerate(series):
                color = data.color or PLOT_COLORS[index % len(PLOT_COLORS)]
                dash = Qt.PenStyle.DashLine if data.style == "dash" else Qt.PenStyle.SolidLine
                pen = pg.mkPen(color=color, width=data.width, style=dash)
                symbol_brush = pg.mkBrush(color) if data.symbol else None
                item.plot(
                    np.asarray(data.x),
                    np.asarray(data.y),
                    name=data.name if legend else None,
                    pen=pen,
                    symbol=data.symbol,
                    symbolBrush=symbol_brush,
                    symbolSize=6,
                    connect="finite",
                    antialias=False,
                )
            self._restore_cursor()
        elif self._backend == "matplotlib":
            self._axes.clear()
            self._configure_mpl_axes()
            for index, data in enumerate(series):
                color = data.color or PLOT_COLORS[index % len(PLOT_COLORS)]
                linestyle = "--" if data.style == "dash" else "-"
                self._axes.plot(
                    data.x,
                    data.y,
                    label=data.name,
                    color=color,
                    linewidth=data.width,
                    alpha=data.alpha,
                    linestyle=linestyle,
                    marker=data.symbol,
                )
            if legend and series and not self._legend_above:
                self._axes.legend(frameon=False, fontsize=7, loc="best")
            self._restore_cursor()
            self._canvas.draw_idle()

    def set_cursor(self, value: float | None) -> None:
        self._cursor_value = value
        self._restore_cursor()

    def set_chain(self, points: np.ndarray, *, label: str = "sensor chain") -> None:
        self.set_chains((ChainSeries(np.asarray(points), label, COLORS["teal"], width=3.0),))

    def set_chains(self, chains: Sequence[ChainSeries]) -> None:
        valid = [
            chain
            for chain in chains
            if np.asarray(chain.points).ndim == 2 and np.asarray(chain.points).shape[1] >= 2
        ]
        if not valid:
            self.clear()
            return
        self._set_top_legend(valid)
        if self._backend == "pyqtgraph":
            item = self._plot.getPlotItem()
            item.clear()
            old_legend = item.legend
            if old_legend is not None:
                old_legend.scene().removeItem(old_legend)
                item.legend = None
            if not self._legend_above:
                item.addLegend(offset=(8, 8), labelTextColor=COLORS["ink"])
            reference_pen = pg.mkPen(COLORS["muted"], width=1.0, style=Qt.PenStyle.DashLine)
            item.addItem(pg.InfiniteLine(pos=0.0, angle=90, movable=False, pen=reference_pen))
            item.addItem(pg.InfiniteLine(pos=0.0, angle=0, movable=False, pen=reference_pen))
            for chain in valid:
                points = np.asarray(chain.points, dtype=float)
                dash = Qt.PenStyle.DashLine if chain.style == "dash" else Qt.PenStyle.SolidLine
                item.plot(
                    points[:, 0],
                    points[:, 1],
                    pen=pg.mkPen(chain.color, width=chain.width, style=dash),
                    symbol=chain.symbol,
                    symbolSize=7 if chain.symbol else 0,
                    connect="finite",
                    symbolBrush=pg.mkBrush(chain.color),
                    symbolPen=pg.mkPen("w", width=0.8),
                    name=chain.name,
                )
                if len(chain.sensor_names) == len(points):
                    for name, point in zip(chain.sensor_names, points, strict=True):
                        if np.isfinite(point[:2]).all():
                            label = pg.TextItem(text=str(name), color=chain.color, anchor=(-0.2, 0.5))
                            label.setPos(float(point[0]), float(point[1]))
                            item.addItem(label, ignoreBounds=True)
            item.plot(
                np.asarray([0.0]),
                np.asarray([0.0]),
                pen=None,
                symbol="x",
                symbolSize=12,
                symbolPen=pg.mkPen(COLORS["navy"], width=2.0),
                symbolBrush=None,
            )
            self._plot.setAspectLocked(True, ratio=1.0)
            self._apply_chain_view_range()
            self._chain_item = None
        elif self._backend == "matplotlib":
            self._axes.clear()
            self._configure_mpl_axes()
            self._axes.axvline(
                0.0,
                color=COLORS["muted"],
                linewidth=0.8,
                linestyle="--",
                zorder=0,
            )
            self._axes.axhline(
                0.0,
                color=COLORS["muted"],
                linewidth=0.8,
                linestyle="--",
                zorder=0,
            )
            for chain in valid:
                points = np.asarray(chain.points, dtype=float)
                self._axes.plot(
                    points[:, 0],
                    points[:, 1],
                    linestyle="--" if chain.style == "dash" else "-",
                    marker=chain.symbol,
                    color=chain.color,
                    linewidth=chain.width,
                    markersize=4,
                    label=chain.name,
                )
                if len(chain.sensor_names) == len(points):
                    for name, point in zip(chain.sensor_names, points, strict=True):
                        if np.isfinite(point[:2]).all():
                            self._axes.annotate(str(name), point[:2], xytext=(5, 0),
                                                textcoords="offset points", color=chain.color,
                                                fontsize=7, va="center")
            self._axes.scatter(
                [0.0],
                [0.0],
                marker="x",
                s=42,
                linewidths=1.6,
                color=COLORS["navy"],
                zorder=5,
            )
            if not self._legend_above:
                self._axes.legend(frameon=False, fontsize=7, loc="best")
            if self._chain_view_range is None:
                self._axes.set_aspect("equal", adjustable="datalim")
            else:
                self._axes.set_aspect("equal", adjustable="box")
            self._apply_chain_view_range()
            self._canvas.draw_idle()

    def clear(self) -> None:
        self._set_top_legend(())
        self._chain_item = None
        if self._backend == "pyqtgraph":
            self._plot.getPlotItem().clear()
            item = self._plot.getPlotItem()
            if item.legend is not None:
                item.legend.scene().removeItem(item.legend)
                item.legend = None
        elif self._backend == "matplotlib":
            self._axes.clear()
            self._configure_mpl_axes()
            self._canvas.draw_idle()

    def _restore_cursor(self) -> None:
        if self._cursor_value is None:
            return
        if self._backend == "pyqtgraph":
            if self._cursor_item is None or self._cursor_item.scene() is None:
                self._cursor_item = pg.InfiniteLine(
                    pos=self._cursor_value,
                    angle=90,
                    movable=False,
                    pen=pg.mkPen(COLORS["orange"], width=1.4),
                )
                self._plot.addItem(self._cursor_item, ignoreBounds=True)
            else:
                self._cursor_item.setValue(self._cursor_value)
        elif self._backend == "matplotlib":
            self._axes.axvline(self._cursor_value, color=COLORS["orange"], linewidth=1.2)

    def _apply_chain_view_range(self) -> None:
        if self._backend == "pyqtgraph":
            if self._chain_view_range is None:
                self._plot.enableAutoRange()
                return
            self._plot.disableAutoRange()
            x_range, y_range = self._chain_view_range
            self._plot.setXRange(*x_range, padding=0.0)
            self._plot.setYRange(*y_range, padding=0.0)
        elif self._backend == "matplotlib" and self._axes is not None:
            if self._chain_view_range is None:
                self._axes.relim()
                self._axes.autoscale_view()
                return
            x_range, y_range = self._chain_view_range
            self._axes.set_xlim(*x_range)
            self._axes.set_ylim(*y_range)

    def _configure_mpl_axes(self) -> None:
        if self._axes is None:
            return
        self._axes.set_title(self._title, color=COLORS["navy"], fontsize=10)
        self._axes.set_xlabel(self._x_label, color=COLORS["muted"], fontsize=8)
        self._axes.set_ylabel(self._y_label, color=COLORS["muted"], fontsize=8)
        self._axes.grid(alpha=0.18)
        self._axes.tick_params(labelsize=7, colors=COLORS["muted"])
        for spine in self._axes.spines.values():
            spine.set_color(COLORS["line"])


class EndpointBoxPlotWidget(QWidget):
    """Three trial-level endpoint box plots rendered with the publication backend."""

    def __init__(self, parent: QWidget | None = None, *, minimum_height: int = 245) -> None:
        super().__init__(parent)
        self._observations: tuple[EndpointObservation, ...] = ()
        self._figure = None
        self._canvas = None
        self._fallback_label = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if _MPL_AVAILABLE:
            self._figure = Figure(figsize=(11.0, 3.2), facecolor="white")
            self._canvas = FigureCanvasQTAgg(self._figure)
            self._canvas.setMinimumHeight(minimum_height)
            self._canvas.setAccessibleName("Flexion, extension, and combined trial endpoint box plots")
            layout.addWidget(self._canvas)
            draw_endpoint_boxplot_grid(self._figure, self._observations)
            self._canvas.draw_idle()
        else:  # pragma: no cover - required dependency is environment dependent
            self._fallback_label = QLabel(
                "Endpoint box plots require Matplotlib, which is unavailable.",
                self,
            )
            self._fallback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._fallback_label.setProperty("muted", True)
            layout.addWidget(self._fallback_label)

    @property
    def observation_count(self) -> int:
        return len(self._observations)

    def set_observations(self, observations: Sequence[EndpointObservation]) -> None:
        self._observations = tuple(observations)
        if self._figure is not None:
            draw_endpoint_boxplot_grid(self._figure, self._observations)
            self._canvas.draw_idle()
        elif self._fallback_label is not None:
            self._fallback_label.setText(
                f"Matplotlib unavailable · {len(self._observations)} trial endpoints not rendered"
            )

    def clear(self) -> None:
        self.set_observations(())


class SensorDisplacementBoxPlotWidget(QWidget):
    """Flexion and extension per-sensor displacement box plots."""

    def __init__(self, parent: QWidget | None = None, *, minimum_height: int = 245) -> None:
        super().__init__(parent)
        self._observations: tuple[SensorDisplacementObservation, ...] = ()
        self._figure = None
        self._canvas = None
        self._fallback_label = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if _MPL_AVAILABLE:
            self._figure = Figure(figsize=(11.0, 3.2), facecolor="white")
            self._canvas = FigureCanvasQTAgg(self._figure)
            self._canvas.setMinimumHeight(minimum_height)
            self._canvas.setAccessibleName(
                "Separate flexion and extension endpoint displacement box plots for eight sensors"
            )
            layout.addWidget(self._canvas)
            draw_sensor_displacement_boxplot_grid(self._figure, self._observations)
            self._canvas.draw_idle()
        else:  # pragma: no cover - required dependency is environment dependent
            self._fallback_label = QLabel(
                "Sensor displacement box plots require Matplotlib, which is unavailable.",
                self,
            )
            self._fallback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._fallback_label.setProperty("muted", True)
            layout.addWidget(self._fallback_label)

    @property
    def observation_count(self) -> int:
        return len(self._observations)

    @property
    def trial_count(self) -> int:
        return len({observation.trial_id for observation in self._observations})

    def set_observations(self, observations: Sequence[SensorDisplacementObservation]) -> None:
        self._observations = tuple(observations)
        if self._figure is not None:
            draw_sensor_displacement_boxplot_grid(self._figure, self._observations)
            self._canvas.draw_idle()
        elif self._fallback_label is not None:
            self._fallback_label.setText(
                f"Matplotlib unavailable · {len(self._observations)} sensor-trial observations not rendered"
            )

    def clear(self) -> None:
        self.set_observations(())


def plotting_capabilities() -> dict[str, bool]:
    return {"pyqtgraph": _PG_AVAILABLE, "matplotlib": _MPL_AVAILABLE}


def _validated_axis_range(values: tuple[float, float]) -> tuple[float, float]:
    axis_range = np.asarray(values, dtype=float)
    if axis_range.shape != (2,) or not np.all(np.isfinite(axis_range)):
        raise ValueError("plot range must contain two finite values")
    lower, upper = sorted(float(value) for value in axis_range)
    if upper - lower < 1e-9:
        centre = 0.5 * (lower + upper)
        return centre - 1.0, centre + 1.0
    return lower, upper
