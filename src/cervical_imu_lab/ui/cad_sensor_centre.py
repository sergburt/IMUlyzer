"""Explicit, renderer-independent definition of a CAD-native sensor landmark."""

import json
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
)

from cervical_imu_lab.persistence.hashing import hash_object

from .model3d_alignment_panel import ProjectedEdgePicker


def validate_landmark(record, source_hash):
    if (
        not isinstance(source_hash, str)
        or len(source_hash) != 64
        or any(c not in "0123456789abcdef" for c in source_hash)
    ):
        raise ValueError("Invalid CAD identity")
    if (
        not isinstance(record, Mapping)
        or record.get("cad_sha256") != source_hash
        or record.get("units") != "mm"
        or record.get("reviewed") is not True
        or record.get("schema") != 1
    ):
        raise ValueError("CAD sensor-centre review does not match this model")
    point = np.asarray(record.get("point_mm"), float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("CAD sensor centre requires three finite millimetre coordinates")
    if hash_object({k: v for k, v in record.items() if k != "sha256"}) != record.get("sha256"):
        raise ValueError("CAD sensor-centre record failed its integrity check")
    return point


def save_landmark(root, source_hash, point):
    record = {
        "schema": 1,
        "cad_sha256": source_hash,
        "point_mm": list(map(float, point)),
        "units": "mm",
        "reviewed": True,
        "reviewed_at": datetime.now(UTC).isoformat(),
        "definition": "user-reviewed CAD-native sensor centre",
    }
    record["sha256"] = hash_object(record)
    validate_landmark(record, source_hash)
    directory = Path(root) / "CAD Landmarks"
    directory.mkdir(parents=True, exist_ok=True)
    # Only the reusable default is replaced. Frozen session/sidecar copies remain unchanged.
    destination = directory / f"{source_hash}.json"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, prefix=".landmark-", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(record, stream, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return record


def load_landmark(root, source_hash):
    if len(source_hash) != 64 or any(c not in "0123456789abcdef" for c in source_hash):
        raise ValueError("Invalid CAD identity")
    path = Path(root) / "CAD Landmarks" / f"{source_hash}.json"
    if not path.exists():
        return None
    if path.stat().st_size > 65536:
        raise ValueError("Oversized CAD sensor-centre record")
    record = json.loads(path.read_text(encoding="utf-8"))
    validate_landmark(record, source_hash)
    return record


class ProjectedCentrePicker(ProjectedEdgePicker):
    pointSelected = Signal(object)

    def mousePressEvent(self, event):  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not len(self.vertices):
            super().mousePressEvent(event)
            return
        scale, offset = self.projection_transform(self.width(), self.height())
        if scale <= 0:
            return
        click = np.array([event.position().x(), event.position().y()])
        self.pointSelected.emit((click - offset) / scale)


class CadSensorCentreDialog(QDialog):
    def __init__(self, mesh, centre=None, *, plane="XY", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Set CAD sensor centre")
        self.resize(680, 530)
        layout = QVBoxLayout(self)
        text = QLabel(
            "Click the sensor centre in two projections, or enter CAD-native X/Y/Z in mm. "
            "A click sets only the two displayed coordinates; the third is never guessed."
        )
        text.setWordWrap(True)
        layout.addWidget(text)
        self.plane = QComboBox()
        self.plane.addItems(["XY", "XZ", "YZ"])
        self.plane.setCurrentText(plane)
        layout.addWidget(self.plane)
        self.picker = ProjectedCentrePicker()
        self.picker.setMaximumHeight(300)
        self.picker.set_mesh(mesh.vertices_mm, mesh.faces)
        self.picker.set_plane(plane)
        self.picker.setToolTip(
            "Click the projected sensor centre. No snapping to the mesh surface or origin."
        )
        layout.addWidget(self.picker, 1)
        form = QFormLayout()
        self.coordinates = []
        for index, axis in enumerate("XYZ"):
            spin = QDoubleSpinBox()
            spin.setRange(-1e9, 1e9)
            spin.setDecimals(6)
            spin.setSpecialValueText("Not set")
            spin.setSuffix(" mm")
            spin.setKeyboardTracking(False)
            spin.setValue(float(centre[index]) if centre is not None else spin.minimum())
            self.coordinates.append(spin)
            form.addRow(axis, spin)
        layout.addLayout(form)
        self.reviewed = QCheckBox("I have reviewed this CAD sensor-centre position")
        layout.addWidget(self.reviewed)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        layout.addWidget(self.buttons)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.reviewed.toggled.connect(self._readiness)
        for spin in self.coordinates:
            spin.valueChanged.connect(self._edited)
        self.plane.currentTextChanged.connect(self._plane_changed)
        self.picker.pointSelected.connect(self._picked)
        self._edited()

    def point(self):
        if any(spin.value() == spin.minimum() for spin in self.coordinates):
            return None
        return np.array([spin.value() for spin in self.coordinates])

    def _picked(self, point):
        for axis, value in zip(self.plane.currentText(), point, strict=True):
            self.coordinates["XYZ".index(axis)].setValue(float(value))

    def _plane_changed(self, plane):
        self.picker.set_plane(plane)
        self._update_marker()

    def _edited(self, *_):
        self.reviewed.setChecked(False)
        self._update_marker()
        self._readiness()

    def _update_marker(self):
        axes = ["XYZ".index(axis) for axis in self.plane.currentText()]
        visible = all(self.coordinates[i].value() != self.coordinates[i].minimum() for i in axes)
        # Unset hidden coordinates are zero for drawing this 2-D marker only;
        # point()/Save still require all three explicitly defined coordinates.
        self.picker.sensor_center = (
            np.array([spin.value() if spin.value() != spin.minimum() else 0.0 for spin in self.coordinates])
            if visible
            else None
        )
        self.picker._backgrounds.clear()
        self.picker.update()

    def _readiness(self, *_):
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(
            self.point() is not None and self.reviewed.isChecked()
        )

    def accept(self):
        if self.point() is not None and self.reviewed.isChecked():
            super().accept()
