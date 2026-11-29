"""Methods execution and explicit read-only comparisons of retained primary runs."""

import math

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .style import muted_label


class MethodsWorkspace(QWidget):
    exportCompleted = Signal(object)

    def __init__(self, comparison, runs, parent=None):
        super().__init__(parent)
        self.comparison = comparison
        self.runs = runs
        layout = QVBoxLayout(self)
        self.views = QTabWidget()
        layout.addWidget(self.views, 1)
        self.views.addTab(comparison, "Parameter sensitivity")
        saved = QWidget()
        saved_layout = QVBoxLayout(saved)
        saved_layout.addWidget(
            muted_label(
                "Historical A/B compares stored results without recomputation. Multiple changed inputs "
                "are confounded; differences are not accuracy estimates. B minus A is shown only for "
                "numeric metrics with matching frame/units."
            )
        )
        saved_layout.addWidget(runs.comparison_panel)
        self.comparison_scope = QLabel("Choose Run A and Run B.")
        self.comparison_scope.setWordWrap(True)
        saved_layout.addWidget(self.comparison_scope)
        self.comparison_table = QTableWidget(0, 4)
        self.comparison_table.setHorizontalHeaderLabels(("Field", "Run A", "Run B", "B − A / status"))
        self.comparison_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        saved_layout.addWidget(self.comparison_table, 1)
        self.views.addTab(saved, "Compare saved runs")
        from .timing_sensitivity import TimingSensitivityPanel
        self.timing_sensitivity = TimingSensitivityPanel()
        self.views.addTab(self.timing_sensitivity, "Timing Sensitivity")
        # The legacy numerical evidence remains readable, but its dedicated
        # smoothing-sweep workflow is no longer exposed in Methods.
        runs.sensitivity_panel.hide()
        runs.comparisonChanged.connect(self.refresh_saved_comparison)
        self.export_figure_button = QPushButton("Export selected figure…")
        self.export_figure_button.setToolTip(
            "Export this exact comparison, selected branches and figure with provenance; no rerun."
        )
        comparison.figure_toolbar_layout.addWidget(self.export_figure_button)
        self.export_figure_button.clicked.connect(lambda: self.export_figure())

    def open_view(self, view):
        self.views.setCurrentIndex({"comparison": 0, "saved_runs": 1, "smoothing": 1,
                                   "timing_sensitivity": 2}.get(view, 0))

    def restore_view(self, state):
        """Prefer stable names; migrate pre-removal tab indices without substitution."""
        name = state.get("methods_view_name")
        if name is not None:
            index = next((i for i in range(self.views.count()) if self.views.tabText(i) == name), 0)
        else:
            index = {0: 0, 1: 1, 2: 0, 3: 2}.get(state.get("methods_view", 0), 0)
        self.views.setCurrentIndex(index)

    def shutdown(self, timeout_ms=0):
        return self.timing_sensitivity.shutdown(timeout_ms)

    def refresh_saved_comparison(self, *_):
        lookup = {result.run_id: result for result in self.runs._runs}
        a = lookup.get(self.runs.run_a.currentData())
        b = lookup.get(self.runs.run_b.currentData())
        self.comparison_table.setRowCount(0)
        if a is None or b is None:
            self.comparison_scope.setText("Choose both exact saved run identities.")
            return
        from .session_history_ui import resolve_entry

        try:
            a, b = resolve_entry(self, a), resolve_entry(self, b)
        except Exception as exc:
            self.comparison_scope.setText(f"Exact saved comparison unavailable; no substitute: {exc}")
            return
        compatible = (a.frame, a.position_unit, a.angle_unit) == (b.frame, b.position_unit, b.angle_unit)
        self.comparison_scope.setText(
            f"A: {a.run_id} · B: {b.run_id}\nHistorical descriptive comparison; "
            + (
                "compatible units/frame, not a controlled experiment."
                if compatible
                else "INCOMPATIBLE units/frame: numeric subtraction disabled."
            )
        )
        rows = [
            ("Algorithm", a.algorithm_name, b.algorithm_name, "identity"),
            ("Version", a.algorithm_version, b.algorithm_version, "identity"),
            ("Frame", a.frame, b.frame, "same" if a.frame == b.frame else "different"),
        ]
        for group in ("source_hashes", "parameters", "metrics"):
            left, right = getattr(a, group), getattr(b, group)
            for key in sorted(set(left) | set(right)):
                x, y = left.get(key), right.get(key)
                delta = "same" if x == y else "different"
                if x is None or y is None:
                    delta = "missing (not zero)"
                elif group == "metrics" and compatible:
                    if (
                        isinstance(x, (int, float))
                        and isinstance(y, (int, float))
                        and not isinstance(x, bool)
                        and not isinstance(y, bool)
                    ):
                        delta = (
                            f"{y - x:+.8g}"
                            if math.isfinite(x) and math.isfinite(y)
                            else "nonfinite / unavailable"
                        )
                rows.append((f"{group} · {key}", str(x), str(y), delta))
        self.comparison_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for col, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                self.comparison_table.setItem(row, col, item)
        self.comparison_table.resizeColumnsToContents()
    def selected_figure_specification(self):
        """Bind the selected retained execution and visible figure controls."""
        from cervical_imu_lab.services.comparison_registry import comparison_execution_sha256
        from cervical_imu_lab.services.methods_figures import specify

        result = self.comparison._result
        if result is None or not (
            self.comparison.result_matches_parent(result) or self.comparison.historical_view_allowed(result)
        ):
            raise ValueError("Load or execute a comparison before exporting its figure.")
        specification = specify(
            result, str(self.comparison.figure_combo.currentData()),
            comparator_ids=tuple(self.comparison._selected_figure_comparators()),
            c2_unit=str(self.comparison.c2_unit_combo.currentData()),
            execution_sha256=comparison_execution_sha256(result),
            sensitivity_slice=self.comparison.sensitivity_selection(),
            sensitivity_summary=self.comparison.sensitivity_summary_selection(),
        )
        return result, specification

    def export_figure(self, *, directory=None):
        from cervical_imu_lab.services.methods_figures import export

        try:
            result, specification = self.selected_figure_specification()
            if directory is None:
                directory = QFileDialog.getExistingDirectory(self, "Export selected Methods figure")
            if not directory:
                return None
            receipt = export(result, specification, directory)
            self.exportCompleted.emit(receipt)
            self.comparison.statusMessage.emit(f"Methods figure exported: {receipt.directory}")
            return receipt
        except (OSError, ValueError, TypeError) as exc:
            self.comparison.statusMessage.emit(f"Methods figure export unavailable: {exc}")
            return None
