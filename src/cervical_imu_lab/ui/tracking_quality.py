"""Display-only tracking validity lanes, kept separate from backend confidence."""

import numpy as np
from PySide6.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget

from . import plotting
from .plotting import ScientificPlotWidget


def validity_intervals(times, frames, valid):
    """Merge adjacent observations, never paint across absent original frames.

    Cell edges are display boundaries halfway between adjacent timestamps, not
    interpolated measurements. Unobserved frame gaps remain blank.
    """
    times = np.asarray(times, float)
    frames = np.asarray(frames, int)
    valid = np.asarray(valid, bool)
    if not times.size:
        return []
    steps = np.diff(times) / np.maximum(np.diff(frames), 1)
    half_step = float(np.median(steps)) / 2 if steps.size else .001
    left, right = times - half_step, times + half_step
    adjacent = np.diff(frames) == 1
    midpoints = (times[:-1] + times[1:]) / 2
    right[:-1] = np.where(adjacent, midpoints, right[:-1])
    left[1:] = np.where(adjacent, midpoints, left[1:])
    intervals = []
    for column in range(valid.shape[1]):
        breaks = np.flatnonzero((valid[1:, column] != valid[:-1, column]) | ~adjacent) + 1
        bounds = np.r_[0, breaks, times.size]
        for start, stop in zip(bounds[:-1], bounds[1:], strict=True):
            intervals.append((float(left[start]), float(right[stop - 1]), column,
                              bool(valid[start, column])))
    return intervals


class TrackingQualityWidget(QScrollArea):
    """Eight explicit validity lanes plus an independent confidence panel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        body = QWidget()
        self.setWidget(body)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 4, 4, 4)
        self.source_note = QLabel()
        self.source_note.setWordWrap(True)
        layout.addWidget(self.source_note)
        self.key = QLabel(
            "Teal = valid observation · Red × = missing or rejected · Blank = no tracked samples. "
            "Row counts are missing/rejected observations."
        )
        self.key.setWordWrap(True)
        layout.addWidget(self.key)
        self.visibility = ScientificPlotWidget(
            title="Tracking visibility / validity by sensor", x_label="Video PTS (s)",
            minimum_height=250,
        )
        self.visibility.setMinimumHeight(250)
        self.visibility.setMaximumHeight(300)
        layout.addWidget(self.visibility)
        self.confidence_note = QLabel(
            "Confidence is backend-reported, not tracking accuracy or a calibrated probability. "
            "TAPNext++ uses a binary visible/not-visible decision. "
            "Only valid observations are drawn below; rejected or unknown values remain gaps."
        )
        self.confidence_note.setWordWrap(True)
        layout.addWidget(self.confidence_note)
        self.confidence = ScientificPlotWidget(
            title="Backend confidence", x_label="Video PTS (s)", y_label="Confidence",
            minimum_height=160, legend_above=True,
        )
        self.confidence.setMinimumHeight(190)
        self.confidence.setMaximumHeight(230)
        layout.addWidget(self.confidence)
        self.intervals = []
        self.row_labels = []

    def set_tracking(self, tracking, confidence_series):
        cursor = self.confidence._cursor_value
        self.confidence._cursor_value = None
        self.confidence.set_series(confidence_series)
        self.confidence._cursor_value = cursor
        self.intervals = []
        self.row_labels = []
        if tracking is not None:
            valid = np.asarray(tracking["valid"], bool)
            self.intervals = validity_intervals(
                tracking["timestamps_s"], tracking["frame_indices"], valid,
            )
            self.row_labels = [
                f"{sensor} ({np.count_nonzero(~valid[:, column])}/{len(valid)})"
                for column, sensor in enumerate(tracking["sensor_ids"])
            ]
        self._draw_visibility()

    def _draw_visibility(self):
        plot = self.visibility
        plot.clear()
        plot._cursor_item = None
        count = len(self.row_labels)
        ticks = [(count - 1 - column, name) for column, name in enumerate(self.row_labels)]
        colors = {True: "#008980", False: "#c43b40"}
        if plot.backend_name == "pyqtgraph":
            item = plot._plot.getPlotItem()
            item.getAxis("left").setTicks([ticks])
            item.setYRange(-.6, max(count - .4, .6), padding=0)
            for state in (True, False):
                runs = [run for run in self.intervals if run[3] == state]
                if not runs:
                    continue
                item.addItem(plotting.pg.BarGraphItem(
                    x0=[run[0] for run in runs], x1=[run[1] for run in runs],
                    y=[count - 1 - run[2] for run in runs], height=.55,
                    brush=colors[state], pen=plotting.pg.mkPen(colors[state], width=1),
                ))
                if not state:
                    # A short loss must remain visible even at full-video zoom.
                    item.plot(
                        [(run[0] + run[1]) / 2 for run in runs],
                        [count - 1 - run[2] for run in runs], pen=None,
                        symbol="x", symbolSize=7, symbolPen=colors[state],
                    )
            item.enableAutoRange(axis="x")
        elif plot.backend_name == "matplotlib":
            axes = plot._axes
            axes.set_yticks([tick[0] for tick in ticks], [tick[1] for tick in ticks])
            axes.set_ylim(-.6, max(count - .4, .6))
            for state in (True, False):
                runs = [run for run in self.intervals if run[3] == state]
                axes.barh(
                    [count - 1 - run[2] for run in runs],
                    [run[1] - run[0] for run in runs],
                    left=[run[0] for run in runs], height=.55, color=colors[state],
                )
                if not state:
                    axes.scatter([(run[0] + run[1]) / 2 for run in runs],
                                 [count - 1 - run[2] for run in runs],
                                 marker="x", color=colors[state], s=20)
        self.set_cursor(plot._cursor_value)

    def set_cursor(self, value):
        for plot in (self.visibility, self.confidence):
            # Unlike adding a fresh Matplotlib axvline on every playback tick,
            # retain one cursor artist per panel.
            if plot.backend_name == "matplotlib":
                previous = getattr(plot, "_quality_cursor", None)
                if previous is not None and previous in plot._axes.lines:
                    previous.remove()
                plot._cursor_value = value
                plot._quality_cursor = (
                    plot._axes.axvline(value, color="#ed8b23", linewidth=1.2)
                    if value is not None else None
                )
                plot._canvas.draw_idle()
            else:
                if value is None and plot._cursor_item is not None:
                    if plot._cursor_item.scene() is not None:
                        plot._plot.removeItem(plot._cursor_item)
                    plot._cursor_item = None
                plot.set_cursor(value)
