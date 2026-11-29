"""Read-only, bounded numerical inspection of loaded and detached session results."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


def array_inventory(value: Any) -> dict[str, np.ndarray]:
    """Inspect only built-in containers and known package data models, without copying arrays."""
    arrays: dict[str, np.ndarray] = {}
    ancestors: set[int] = set()

    def walk(item: Any, path: str, depth: int = 0) -> None:
        if isinstance(item, np.ndarray):
            if not item.dtype.hasobject:
                arrays[path or "array"] = item
            return
        if depth > 20 or id(item) in ancestors:
            return
        children = None
        if isinstance(item, Mapping):
            children = ((str(key), child) for key, child in item.items())
        elif isinstance(item, (tuple, list)):
            children = ((str(index), child) for index, child in enumerate(item))
        elif (is_dataclass(item) and not isinstance(item, type)
              and type(item).__module__.startswith("cervical_imu_lab.")):
            children = ((field.name, getattr(item, field.name)) for field in fields(item))
        if children is not None:
            ancestors.add(id(item))
            for key, child in children:
                walk(child, f"{path}.{key}" if path else key, depth + 1)
            ancestors.remove(id(item))

    walk(value, "")
    return arrays


def _datasets(window: Any) -> list[tuple[str, Any, str]]:
    entries: list[tuple[str, Any, str]] = []
    seen: set[int] = set()

    def add(label: str, result: Any, note: str = "") -> None:
        from cervical_imu_lab.persistence.video_history import TrackingHistoryDescriptor

        if result is None or id(result) in seen:
            return
        if isinstance(result, TrackingHistoryDescriptor):
            label += " · unloaded / unverified"
        seen.add(id(result))
        entries.append((label, result, note))

    current = getattr(window, "current_result", None)
    if current is not None:
        add(f"Current IMU · {current.run_id}", current)
    ledger = getattr(window, "ledger", None)
    catalogue = getattr(window, "_session_run_catalogue", None)
    runs = dict(catalogue.descriptors) if catalogue is not None else {}
    runs.update(getattr(window, "_session_all_runs", {}))
    if ledger is not None:
        runs.update({result.run_id: result for result in ledger.values()})
    for run_id, result in runs.items():
        add(f"Retained IMU · {run_id}", result)
    comparison_tab = getattr(window, "imu_comparison_tab", None)
    comparison = getattr(comparison_tab, "_result", None)
    if comparison is not None:
        add(f"Current comparison · {comparison.manifest.run_id}", comparison)
    for run_id, result in getattr(window, "_session_comparison_results", {}).items():
        add(f"Retained comparison · {run_id}", result)
    tab = getattr(window, "video_tracking_tab", None)
    current = getattr(tab, "_tracking_result", None)
    if current is not None:
        add(f"Current tracking · {current.backend_id}", current)
    for backend, result in getattr(tab, "_tracking_results_by_backend", {}).items():
        add(f"Tracking · {backend}", result)
    for index, result in enumerate(getattr(tab, "_tapnext_result_revisions", ())):
        add(f"TAPNext accepted revision {index + 1}", result)
    for mode, history in getattr(tab, "_tapnext_mode_history", {}).items():
        for index, result in enumerate(history):
            add(f"TAPNext {mode} revision {index + 1}", result)
    for title, attribute in (("Offline multipass evidence", "_offline_multipass_result"),
                             ("Geometry assistance evidence", "_geometry_assisted_tracking"),
                             ("Neutral-reference outputs", "_neutral_analysis")):
        add(title, getattr(tab, attribute, None))
    detached = getattr(tab, "_session_detached_tracking", None)
    if detached:
        for index, value in enumerate(detached.get("tapnext_revisions") or ()):
            add(f"Detached tracking revision {index + 1}", value,
                "Detached historical arrays; not applied to a movie.")
        for mode, history in (detached.get("tapnext_mode_history") or {}).items():
            for index, value in enumerate(history):
                add(f"Detached {mode} revision {index + 1}", value,
                    "Detached historical arrays; not applied to a movie.")
        add("Detached video results · source unavailable or unverified", detached,
            "DETACHED: numerical artifacts only. No coordinates are applied to a movie. "
            "Use Locate missing source to reconnect the byte-identical recording.")
    return entries


def _summary(value: Any, note: str) -> str:
    lines = [note] if note else []
    if isinstance(value, Mapping) and value.get("current") is not None:
        value = value["current"]
    for key in ("run_id", "backend_id", "mode", "evidence_tier", "frame", "position_unit", "angle_unit"):
        item = getattr(value, key, None)
        if item is not None:
            lines.append(f"{key}: {getattr(item, 'value', item)}")
    if hasattr(value, "sensor_ids"):
        lines.append("Holder order: " + ", ".join(value.sensor_ids))
    metadata = getattr(value, "metadata", {})
    if isinstance(metadata, Mapping) and metadata.get("source_video_sha256"):
        lines.append(f"Source video SHA-256: {metadata['source_video_sha256']}")
    if hasattr(value, "timestamps_s"):
        lines.append("timestamps_s: source video presentation time, seconds; "
                     "frame_indices: source frame index.")
        lines.append("endpoints_xy / centers_xy: image pixels; orientation_rad: image-plane radians.")
    if hasattr(value, "manifest"):
        lines.append(f"Manifest: {value.manifest.manifest_sha256}")
        lines.append(f"State: {value.state.value}; "
                     f"completed attempts: {value.completed_count}/{len(value.records)}")
    lines.append("Raw saved values only. Inspect valid / endpoint_observed / observation_source masks; "
                 "finite values are not automatically observations, ground truth, or accuracy evidence.")
    return "\n".join(lines)


class SavedResultsDialog(QDialog):
    """Browse loaded immutable arrays; this dialog cannot run, edit, save, or qualify data."""

    ROWS_PER_PAGE = 200
    COLUMNS_PER_PAGE = 24

    def __init__(self, window: Any):
        super().__init__(window if isinstance(window, QWidget) else None)
        self.setWindowTitle("Session results · read-only numerical inspection")
        self.resize(1120, 740)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.entries = _datasets(window)
        self.arrays: dict[str, np.ndarray] = {}
        self._array: np.ndarray | None = None
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            "Inspect restored results without rerunning algorithms or loading the movie."
        ))
        splitter = QSplitter()
        self.datasets = QListWidget()
        self.datasets.setObjectName("savedResultDatasets")
        splitter.addWidget(self.datasets)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.provenance = QLabel()
        self.provenance.setTextFormat(Qt.TextFormat.PlainText)
        self.provenance.setWordWrap(True)
        self.provenance.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right_layout.addWidget(self.provenance)
        self.array_combo = QComboBox()
        self.array_combo.setObjectName("savedResultArrays")
        right_layout.addWidget(self.array_combo)
        self.description = QLabel()
        self.description.setWordWrap(True)
        right_layout.addWidget(self.description)
        pages = QHBoxLayout()
        self.row_page = QSpinBox()
        self.column_page = QSpinBox()
        for label, control in (("Row page", self.row_page), ("Column page", self.column_page)):
            control.setMinimum(1)
            pages.addWidget(QLabel(label))
            pages.addWidget(control)
        pages.addStretch()
        right_layout.addLayout(pages)
        self.table = QTableWidget()
        self.table.setObjectName("savedResultValues")
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        right_layout.addWidget(self.table, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([290, 830])
        layout.addWidget(splitter, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        layout.addWidget(close)
        self.datasets.currentRowChanged.connect(self._select_dataset)
        self.array_combo.currentIndexChanged.connect(self._select_array)
        self.row_page.valueChanged.connect(self._render_page)
        self.column_page.valueChanged.connect(self._render_page)
        for label, _result, _note in self.entries:
            self.datasets.addItem(label)
        if self.entries:
            self.datasets.setCurrentRow(0)
        else:
            self.provenance.setText("No numerical results loaded. Open a saved Session or generate a run.")

    def _select_dataset(self, index: int) -> None:
        if not 0 <= index < len(self.entries):
            return
        _label, result, note = self.entries[index]
        from cervical_imu_lab.persistence.video_history import TrackingHistoryDescriptor

        from .session_history_ui import resolve_entry

        try:
            if isinstance(result, TrackingHistoryDescriptor):
                from .video_history_loading import resolve_detached_tracking

                result = resolve_detached_tracking(self.parentWidget(), result)
            else:
                result = resolve_entry(self.parentWidget(), result)
        except Exception as exc:
            self.arrays = {}
            self.provenance.setText(f"Exact historical result unavailable: {exc}")
            self.array_combo.clear()
            self._select_array()
            return
        self.arrays = array_inventory(result)
        self.provenance.setText(_summary(result, note))
        self.array_combo.blockSignals(True)
        self.array_combo.clear()
        for name, array in self.arrays.items():
            self.array_combo.addItem(f"{name} · {array.shape} · {array.dtype}", name)
        self.array_combo.blockSignals(False)
        self._select_array()

    def _select_array(self, _index: int = -1) -> None:
        self._array = self.arrays.get(self.array_combo.currentData())
        array = self._array
        rows = array.shape[0] if array is not None and array.ndim else 1
        columns = math.prod(array.shape[1:]) if array is not None and array.ndim else 1
        for control, total, count in ((self.row_page, rows, self.ROWS_PER_PAGE),
                                      (self.column_page, columns, self.COLUMNS_PER_PAGE)):
            control.blockSignals(True)
            control.setRange(1, max(1, math.ceil(total / count)))
            control.setValue(1)
            control.blockSignals(False)
        self._render_page()

    def _render_page(self, *_args: Any) -> None:
        array = self._array
        if array is None:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            self.description.setText("This dataset contains no numerical arrays.")
            return
        rows = array.shape[0] if array.ndim else 1
        trailing = array.shape[1:] if array.ndim else ()
        columns = math.prod(trailing)
        start_row = (self.row_page.value() - 1) * self.ROWS_PER_PAGE
        start_column = (self.column_page.value() - 1) * self.COLUMNS_PER_PAGE
        row_indices = range(start_row, min(rows, start_row + self.ROWS_PER_PAGE))
        column_indices = range(start_column, min(columns, start_column + self.COLUMNS_PER_PAGE))
        coordinates = [np.unravel_index(index, trailing) if trailing else () for index in column_indices]
        self.table.setRowCount(len(row_indices))
        self.table.setColumnCount(len(coordinates))
        self.table.setVerticalHeaderLabels([str(index) for index in row_indices])
        self.table.setHorizontalHeaderLabels([str(tuple(map(int, index))) if index else "value"
                                              for index in coordinates])
        for row, source_row in enumerate(row_indices):
            for column, coordinate in enumerate(coordinates):
                index = (source_row, *coordinate) if array.ndim else ()
                value = array[index]
                if np.issubdtype(array.dtype, np.floating) and np.isnan(value):
                    text = "NaN (missing)"
                else:
                    text = repr(value.item()) if isinstance(value, np.generic) else repr(value)
                item = QTableWidgetItem(text)
                item.setToolTip(f"index={index}; dtype={array.dtype}; raw={value!r}")
                self.table.setItem(row, column, item)
        self.description.setText(
            f"Shape {array.shape} · dtype {array.dtype} · {array.size:,} elements. "
            f"Rows {start_row}–{start_row + len(row_indices) - 1}; "
            f"trailing-axis columns {start_column}–{start_column + len(coordinates) - 1}. "
            "Zero-based indices; column headers identify trailing dimensions. Values are not rounded."
        )


def show_saved_results(window: Any) -> SavedResultsDialog:
    dialog = SavedResultsDialog(window)
    # Keep a Python reference for callers that connect this function directly to an action.
    window._session_result_browser = dialog
    dialog.show()
    return dialog
