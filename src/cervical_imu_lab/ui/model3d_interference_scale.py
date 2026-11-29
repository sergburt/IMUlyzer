"""Transactional editor for live-view projected interference grading."""

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
)

from cervical_imu_lab.video.model3d.grading import DEFAULT_SCALE, DEPTH_DESCRIPTION, normalize_scale


class InterferenceScaleDialog(QDialog):
    def __init__(self, scale=DEFAULT_SCALE, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Interference scale")
        self.resize(540, 420)
        layout = QVBoxLayout(self)
        description = QLabel(DEPTH_DESCRIPTION)
        description.setWordWrap(True)
        layout.addWidget(description)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Projected overlap ≥ (mm)", "Colour"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 230)
        layout.addWidget(self.table)
        actions = QHBoxLayout()
        for text, callback in (
            ("Add", self.add_row),
            ("Remove selected", self.remove_row),
            ("Defaults", self.reset_defaults),
        ):
            button = QPushButton(text)
            button.clicked.connect(lambda _checked=False, fn=callback: fn())
            actions.addWidget(button)
        layout.addLayout(actions)
        self.error = QLabel()
        self.error.setWordWrap(True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        for value, color in normalize_scale(scale):
            self.add_row(value, color)

    def add_row(self, value=None, color="#dc2626"):
        row = self.table.rowCount()
        if row >= 32:
            return
        if value is None:
            value = max((self.table.cellWidget(i, 0).value() for i in range(row)), default=0) + 2
        self.table.insertRow(row)
        spin = QDoubleSpinBox()
        spin.setRange(0, 1_000_000)
        spin.setDecimals(3)
        spin.setSuffix(" mm")
        spin.setValue(value)
        self.table.setCellWidget(row, 0, spin)
        button = QPushButton()
        self._set_color(button, color)
        button.clicked.connect(lambda: self._pick_color(button))
        self.table.setCellWidget(row, 1, button)

    @staticmethod
    def _set_color(button, color):
        button.setProperty("scaleColor", color)
        button.setText(color)
        foreground = "black" if QColor(color).lightnessF() > 0.5 else "white"
        button.setStyleSheet(f"background-color: {color}; color: {foreground};")

    def _pick_color(self, button):
        color = QColorDialog.getColor(QColor(button.property("scaleColor")), self, "Grade colour")
        if color.isValid():
            self._set_color(button, color.name())

    def remove_row(self):
        row = self.table.currentRow()
        if row >= 0:
            self.table.removeRow(row)

    def reset_defaults(self):
        self.table.setRowCount(0)
        for value, color in DEFAULT_SCALE:
            self.add_row(value, color)

    def scale(self):
        return normalize_scale(
            [
                (self.table.cellWidget(i, 0).value(), self.table.cellWidget(i, 1).property("scaleColor"))
                for i in range(self.table.rowCount())
            ]
        )

    def accept(self):
        try:
            self.scale()
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        super().accept()
