"""Declarative scientific parameter controls."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from functools import partial
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.services import ParameterSpec, canonical_parameter_values

CHOICE_LABELS = {
    "direction-aware extension": "Direction-aware extension",
    "trial start": "Trial start", "trial end": "Trial end",
    "C7 translated / gravity-aligned": "C7 gravity-aligned",
}

SETUP_GROUP_STYLE = (
    "QGroupBox { margin-top: 0px; padding-top: 24px; }"
    "QGroupBox::title { subcontrol-origin: padding; subcontrol-position: top left; "
    "left: 10px; top: 6px; padding: 0px; }")


class ParameterPanel(QWidget):
    """Generate controls, tooltips, reset logic, and values from specs."""

    valuesChanged = Signal(dict)
    valueChanged = Signal(str, object)

    def __init__(self, specs: Sequence[ParameterSpec], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._specs = tuple(specs)
        self._widgets: dict[str, QWidget] = {}
        self.groups: dict[str, QGroupBox] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        toolbar = QHBoxLayout()
        title = QLabel("Setup")
        title.setProperty("sectionTitle", True)
        toolbar.addWidget(title)
        toolbar.addStretch(1)
        reset = QPushButton("Reset")
        reset.clicked.connect(self.reset_defaults)
        toolbar.addWidget(reset)
        outer.addLayout(toolbar)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        groups_layout = QVBoxLayout(content)
        self.groups_layout = groups_layout
        groups_layout.setContentsMargins(0, 4, 5, 4)
        self.presentation_controls = QVBoxLayout()
        groups_layout.addLayout(self.presentation_controls)
        grouped: dict[str, list[ParameterSpec]] = defaultdict(list)
        for spec in self._specs:
            grouped[spec.group].append(spec)
        for group_name, group_specs in grouped.items():
            group = QGroupBox(group_name)
            self.groups[group_name] = group
            group.setStyleSheet(SETUP_GROUP_STYLE)
            form = QFormLayout(group)
            form.setContentsMargins(10, 4, 10, 10)
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            form.setLabelAlignment(form.labelAlignment())
            form.setHorizontalSpacing(10)
            form.setVerticalSpacing(7)
            for spec in group_specs:
                label_widget = self._make_label(spec)
                editor = self._make_editor(spec)
                form.addRow(label_widget, editor)
            groups_layout.addWidget(group)
        self.presentation_notes = QVBoxLayout()
        groups_layout.addLayout(self.presentation_notes)
        groups_layout.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

    @property
    def specs(self) -> tuple[ParameterSpec, ...]:
        return self._specs

    def values(self) -> dict[str, float | int | bool | str]:
        values: dict[str, Any] = {}
        for spec in self._specs:
            widget = self._widgets[spec.key]
            if isinstance(widget, QDoubleSpinBox):
                values[spec.key] = widget.value()
            elif isinstance(widget, QSpinBox):
                values[spec.key] = widget.value()
            elif isinstance(widget, QCheckBox):
                values[spec.key] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                values[spec.key] = widget.currentData()
        if "compute_uncertainty" in values:
            values["compute_uncertainty"] = True
        return canonical_parameter_values(self._specs, values)

    def set_values(self, values: dict[str, float | int | bool | str]) -> None:
        canonical = canonical_parameter_values(self._specs, values)
        for spec in self._specs:
            widget = self._widgets[spec.key]
            widget.blockSignals(True)
            value = canonical[spec.key]
            if isinstance(widget, QDoubleSpinBox):
                widget.setValue(float(value))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(True if spec.key == "compute_uncertainty" else bool(value))
            elif isinstance(widget, QComboBox):
                widget.setCurrentIndex(widget.findData(value))
            widget.blockSignals(False)
        self.valuesChanged.emit(self.values())

    def reset_defaults(self) -> None:
        self.set_values({spec.key: spec.default for spec in self._specs})

    def _make_label(self, spec: ParameterSpec) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        label_text = spec.label + (f" ({spec.unit})" if spec.unit else "")
        label = QLabel(label_text)
        label.setToolTip(spec.description)
        row.addWidget(label, 1)
        holder.setToolTip(spec.description)
        return holder

    def _make_editor(self, spec: ParameterSpec) -> QWidget:
        if spec.kind == "float":
            widget: QWidget = QDoubleSpinBox()
            widget.setDecimals(spec.decimals)
            widget.setRange(
                float(spec.minimum if spec.minimum is not None else -1e12),
                float(spec.maximum if spec.maximum is not None else 1e12),
            )
            widget.setSingleStep(float(spec.step or 0.1))
            widget.setValue(float(spec.default))
            widget.valueChanged.connect(partial(self._changed, spec.key))
        elif spec.kind == "int":
            widget = QSpinBox()
            widget.setRange(
                int(spec.minimum if spec.minimum is not None else -2_000_000_000),
                int(spec.maximum if spec.maximum is not None else 2_000_000_000),
            )
            widget.setSingleStep(int(spec.step or 1))
            widget.setValue(int(spec.default))
            widget.valueChanged.connect(partial(self._changed, spec.key))
        elif spec.kind == "bool":
            widget = QCheckBox("Enabled")
            widget.setChecked(bool(spec.default))
            widget.toggled.connect(partial(self._changed, spec.key))
        else:
            widget = QComboBox()
            for choice in spec.choices:
                widget.addItem(CHOICE_LABELS.get(choice, choice), choice)
            widget.setCurrentIndex(widget.findData(spec.default))
            widget.currentIndexChanged.connect(lambda _, key=spec.key, combo=widget:
                                              self._changed(key, combo.currentData()))
        widget.setToolTip(spec.description)
        widget.setAccessibleName(spec.label)
        self._widgets[spec.key] = widget
        return widget

    def _changed(self, key: str, value: object) -> None:
        self.valueChanged.emit(key, value)
        self.valuesChanged.emit(self.values())
