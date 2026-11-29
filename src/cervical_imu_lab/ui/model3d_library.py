"""CAD catalogue and per-sensor assignment UI; separate from frozen sidecars."""

from copy import deepcopy
from dataclasses import replace

from cervical_imu_lab.video.model3d.assets import resolve_saved_step

import numpy as np
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from cervical_imu_lab.video.model3d.multi_model import pack_model, unpack_model

from .cad_sensor_centre import CadSensorCentreDialog, load_landmark, save_landmark, validate_landmark


class SensorModelsDialog(QDialog):
    def __init__(self, models, assignments, sensors, parent=None):
        super().__init__(parent)
        self.setWindowTitle("3D models per sensor")
        self.resize(560, 520)
        self.models = models
        self.centres = {key: value["state"].get("sensor_center_mm") for key, value in models.items()}
        self.edited_centres = set()
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Assign a loaded holder model to each sensor."))
        form = QFormLayout()
        self.assignments = {}
        for sensor in sensors:
            combo = QComboBox()
            combo.addItem("Select model…", None)
            for key, value in models.items():
                combo.addItem(value["asset"].source_name, key)
            combo.setCurrentIndex(max(0, combo.findData(assignments.get(sensor))))
            self.assignments[sensor] = combo
            form.addRow(sensor, combo)
        layout.addLayout(form)
        layout.addWidget(QLabel("Sensor-centre coordinates are defined once per CAD model (mm)."))
        self.model = QComboBox()
        for key, value in models.items():
            self.model.addItem(value["asset"].source_name, key)
        layout.addWidget(self.model)
        self.coordinates = QLabel()
        layout.addWidget(self.coordinates)
        self.map_button = QPushButton("Map sensor-centre coordinates…")
        self.map_button.clicked.connect(self.map_centre)
        layout.addWidget(self.map_button)
        self.model.currentIndexChanged.connect(self.update_coordinates)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for combo in self.assignments.values():
            combo.currentIndexChanged.connect(self.update_coordinates)
        self.update_coordinates()

    def update_coordinates(self):
        point = self.centres.get(self.model.currentData())
        self.coordinates.setText(
            "Not mapped"
            if point is None
            else " · ".join(f"{axis}: {value:g} mm" for axis, value in zip("XYZ", point, strict=True))
        )
        self.map_button.setEnabled(bool(self.models))
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(
            bool(self.assignments) and all(combo.currentData() for combo in self.assignments.values())
        )

    def map_centre(self):
        key = self.model.currentData()
        value = self.models[key]
        dialog = CadSensorCentreDialog(
            value["mesh"], self.centres[key], plane=value["state"].get("projection_plane", "XY"), parent=self
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.centres[key] = list(dialog.point())
            self.edited_centres.add(key)
            self.update_coordinates()
        dialog.deleteLater()


class ModelLibraryMixin:
    def _init_library(self):
        self.models = {}
        self.assignments = {}
        self.selected_model = None
        self.panel.modelsRequested.connect(self.edit_assignments)
        self.panel.modelSelected.connect(self.select_model)

    def _stash_model(self):
        if self.selected_model in self.models:
            self.models[self.selected_model]["state"] = deepcopy(self.panel.state())

    def add_model(self, asset, mesh):
        self._stash_model()
        key = asset.source_sha256
        if key not in self.models:
            try:
                record = self._centre_records.get(key) or load_landmark(self.video.repo_root, key)
            except (ValueError, OSError, TypeError) as exc:
                record = None
                self._landmark_error = f"Saved centre for {asset.source_name} is unavailable: {exc}"
            centre = validate_landmark(record, key).tolist() if record else None
            if centre is None:
                centre = next(
                    (
                        list(item.point_mm)
                        for item in asset.landmarks
                        if item.reviewed and item.role == "imu_sensing_center"
                    ),
                    None,
                )
            if record:
                self._centre_records[key] = record
            self.models[key] = {
                "asset": asset,
                "mesh": mesh,
                "state": {
                    "projection_plane": self.panel.state()["projection_plane"],
                    "mesh_identity": mesh.mesh_sha256,
                    "sensor_center_mm": centre,
                },
            }
        self.selected_model = key
        self._mesh_signature = None
        self._sync_model_combo()
        self.refresh()
        self.workspace.stateChanged.emit()

    def _sync_model_combo(self):
        combo = self.panel.model_combo
        with QSignalBlocker(combo):
            combo.clear()
            for key, value in self.models.items():
                combo.addItem(value["asset"].source_name, key)
                combo.setItemData(combo.count() - 1, str(value["asset"].source_path), 3)
            combo.setCurrentIndex(max(0, combo.findData(self.selected_model)))

    def select_model(self, key):
        if key not in self.models or key == self.selected_model or self._updating:
            return
        self._stash_model()
        self.selected_model = key
        self._mesh_signature = None
        self.refresh()
        self.seek_reference()

    def _library_asset_context(self):
        value = self.models[self.selected_model]
        asset, mesh, state = value["asset"], value["mesh"], value["state"]
        point = state.get("sensor_center_mm")
        record = self._centre_records.get(asset.source_sha256)
        if record and point is None:
            point = validate_landmark(record, asset.source_sha256).tolist()
        self._source = {
            "step_path": asset.source_path,
            "step_sha256": asset.source_sha256,
            "units": asset.units,
        }
        self._mesh, self._centre = mesh, None if point is None else np.asarray(point, float)
        signature = (asset.source_sha256, mesh.mesh_sha256, None if point is None else tuple(point))
        if signature != self._mesh_signature:
            self.panel.set_mesh(mesh, sensor_center_mm=point, mesh_identity=mesh.mesh_sha256)
            self.panel.restore_state(state)
            self._mesh_signature = signature
            self._contour_cache.clear()

    def _ensure_assignments(self):
        tracking = self.workspace.selected_tracking_result()
        sensors = tuple(tracking.sensor_ids) if tracking is not None else ()
        if len(self.models) == 1 and not self.assignments:
            self.assignments = dict.fromkeys(sensors, next(iter(self.models)))
        return sensors

    def library_states(self):
        self._stash_model()
        return {
            key: {**deepcopy(value["state"]), "reference_identity": deepcopy(self._reference or {})}
            for key, value in self.models.items()
        }

    def library_readiness(self):
        sensors = self._ensure_assignments()
        if len(self.models) < 2:
            return ""
        states = self.library_states()
        missing = []
        for sensor in sensors:
            key = self.assignments.get(sensor)
            if key not in states:
                missing.append(f"{sensor}: select a model")
                continue
            state = states[key]
            label = self.models[key]["asset"].source_name
            if state.get("sensor_center_mm") is None:
                missing.append(f"{sensor} ({label}): map sensor centre")
            if state.get("mapped_model_edge_mm") is None:
                missing.append(f"{sensor} ({label}): select two edge vertices")
        return "; ".join(missing)

    def edit_assignments(self):
        self._stash_model()
        dialog = SensorModelsDialog(self.models, self.assignments, self._ensure_assignments(), self.workspace)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                reviewed = {
                    key: save_landmark(self.video.repo_root, key, dialog.centres[key])
                    for key in dialog.edited_centres
                }
            except (ValueError, OSError) as exc:
                QMessageBox.warning(self.workspace, "Cannot save CAD coordinates", str(exc))
                dialog.deleteLater()
                return
            self.assignments = {sensor: combo.currentData() for sensor, combo in dialog.assignments.items()}
            for key in dialog.edited_centres:
                self._centre_records[key] = reviewed[key]
                self.models[key]["state"]["sensor_center_mm"] = dialog.centres[key]
            self._mesh_signature = None
            self._confirmed = None
            self.video._invalidate_model3d_result("CAD assignments changed; confirm alignment to rebuild.")
            self.refresh()
            self.seek_reference()
            self.workspace.stateChanged.emit()
        dialog.deleteLater()

    def library_payload(self):
        states = self.library_states()
        return {
            "models": {
                key: {**pack_model(value["asset"], value["mesh"]), "state": states[key]}
                for key, value in self.models.items()
            },
            "assignments": dict(self.assignments),
            "selected_model": self.selected_model,
        }

    def restore_library(self, payload):
        models = {}
        for key, value in payload["models"].items():
            asset, mesh = unpack_model(value)
            if key != asset.source_sha256:
                raise ValueError("CAD library key does not match its source")
            location = resolve_saved_step(asset.source_path, key, self.video.repo_root)
            if location is not None:
                asset = replace(asset, source_path=str(location))
            models[key] = {"asset": asset, "mesh": mesh, "state": deepcopy(value["state"])}
        if set(payload["assignments"].values()) - set(models):
            raise ValueError("Saved sensor assignment references an unavailable CAD model")
        selected = payload.get("selected_model")
        if selected is not None and selected not in models:
            raise ValueError("Saved alignment model is unavailable")
        self.models, self.assignments = models, dict(payload["assignments"])
        self.selected_model = selected or next(iter(models), None)
        self._mesh_signature = None
        self._sync_model_combo()

    def import_bundle_models(self, bundle):
        from types import SimpleNamespace

        bundle_models = getattr(bundle, "models", None) or {
            bundle.cad_asset.source_sha256: SimpleNamespace(
                asset=bundle.cad_asset,
                mesh=bundle.mesh,
                configuration=bundle.poses.configuration,
                registration=bundle.poses.registration,
            )
        }
        models = {}
        for key, value in bundle_models.items():
            if value.configuration.projection_plane is None:
                return  # Historical advanced registrations retain their original workflow.
            edge = np.asarray(value.configuration.mapped_model_edge_mm)
            indices = []
            for point in edge:
                matches = np.flatnonzero(np.linalg.norm(value.mesh.vertices_mm - point, axis=1) < 1e-8)
                if not len(matches):
                    # Historical programmatic registrations may use coordinates
                    # rather than vertices. Keep their sidecar viewable; require
                    # explicit vertex selection before rebuilding in this UI.
                    indices = None
                    break
                indices.append(int(matches[0]))
            models[key] = {
                **pack_model(value.asset, value.mesh),
                "state": {
                    "projection_plane": value.configuration.projection_plane,
                    "forward_back_offset_mm": value.configuration.forward_back_offset_mm,
                    "rotation_offset_deg": value.configuration.rotation_offset_deg,
                    "model_snap_point": value.configuration.model_snap_point,
                    "show_model_contour": self.panel.contour_checkbox.isChecked(),
                    "cad_edge_vertex_indices": indices,
                    "mapped_model_edge_mm": edge.tolist(),
                    "mesh_identity": value.mesh.mesh_sha256,
                    "sensor_center_mm": list(
                        value.asset.landmark(value.registration.sensor_center_landmark).point_mm
                    ),
                },
            }
        # Keep other uploaded models available; the frozen sidecar owns only used models.
        retained = self.library_payload()["models"] if self.models else {}
        retained.update(models)
        assignments = getattr(bundle, "assignments", None) or dict.fromkeys(
            bundle.poses.sensor_ids, next(iter(models))
        )
        selected = self.selected_model if self.selected_model in models else next(iter(models))
        self.restore_library(
            {"models": retained, "assignments": dict(assignments), "selected_model": selected}
        )
