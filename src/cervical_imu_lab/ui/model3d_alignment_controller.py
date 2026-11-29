"""Model-alignment UI orchestration; no writes to video tracking or RUNs."""

from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np
from PySide6.QtWidgets import QDialog, QMessageBox

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.video.model3d import (
    Planar25DConfiguration,
    planar_alignment_matrix,
    projected_mesh_contours,
    projection_rotation,
)

from .cad_sensor_centre import CadSensorCentreDialog, load_landmark, save_landmark, validate_landmark
from .contour_diagnostics import ContourDiagnostics, trace_contour_errors
from .model3d_alignment_binding import first_mapping_reference
from .model3d_library import ModelLibraryMixin


def calculation_state(state):
    return {key: value for key, value in state.items() if key != "show_model_contour"}


def configuration_from_state(state):
    reference = state["reference_identity"]
    return Planar25DConfiguration(
        projection_plane=state["projection_plane"],
        mapped_model_edge_mm=state["mapped_model_edge_mm"],
        forward_back_offset_mm=state["forward_back_offset_mm"],
        rotation_offset_deg=state.get("rotation_offset_deg", 0.0),
        model_snap_point=state.get("model_snap_point", "centers"),
        reference_frame_index=reference["frame_index"],
        reference_timestamp_s=reference["timestamp_s"],
        reference_video_sha256=reference["video_sha256"],
    )


class ModelAlignmentController(ModelLibraryMixin):
    def __init__(self, workspace):
        self.workspace = workspace
        self.video = workspace.video
        self.panel = workspace.alignment_panel
        self._source = None
        self._mesh = None
        self._centre = None
        self._mesh_signature = None
        self._reference = None
        self._mapped = {}
        self._confirmed = None
        self._updating = False
        self._last_state = None
        self._contour_cache = {}
        self._pending_state = None
        self._loaded_bundle = None
        self._reviewed_landmarks = {}
        self._centre_records = {}
        self._landmark_lookups = set()
        self._landmark_error = ""
        self._contour_diagnostics = ContourDiagnostics(self.video.repo_root)
        self.panel.alignmentChanged.connect(self.changed)
        self.panel.confirmRequested.connect(self.confirm)
        self.panel.sensorCentreRequested.connect(self.edit_sensor_centre)
        workspace.setup.collapsedChanged.connect(self._setup_toggled)
        self._init_library()

    def _asset_context(self):
        if self.models:
            self._library_asset_context()
            return
        # A matching, reviewed landmark may be retained when only registration
        # changes. Never replace it with a mesh centre or the CAD origin.
        registered = self.workspace.viewer.cad_registration_payload()
        registered_hash = registered.get("step_sha256")
        if registered_hash and registered.get("review_state") == "reviewed":
            point = np.asarray(registered.get("sensing_centre_xyz"), float)
            if point.shape == (3,) and np.isfinite(point).all() and registered.get("units") in {"m", "mm"}:
                self._reviewed_landmarks[registered_hash] = point * (
                    1000.0 if registered.get("units") == "m" else 1.0
                )
        if self._source and registered_hash not in (None, "", self._source["step_sha256"]):
            self._clear_asset_context()
        bundle = self.video._model3d_bundle
        asset = getattr(self.video, "_model3d_preview_asset", None)
        mesh = getattr(self.video, "_model3d_preview_mesh", None)
        if bundle is not None and getattr(bundle, "cad_asset", None) is not None:
            asset, mesh = bundle.cad_asset, bundle.mesh
        if asset is None or mesh is None:
            return
        source_hash = str(asset.source_sha256)
        if registered.get("step_sha256") not in (None, "", source_hash):
            self._clear_asset_context()
            return
        if source_hash not in self._landmark_lookups:
            self._landmark_error = ""
            self._landmark_lookups.add(source_hash)
            try:
                record = load_landmark(self.video.repo_root, source_hash)
                if record is not None:
                    self._centre_records.setdefault(source_hash, record)
            except (ValueError, OSError, TypeError) as exc:
                self._landmark_error = f"Saved CAD centre could not be loaded: {exc}. Set it again."
        record = self._centre_records.get(source_hash)
        centre = validate_landmark(record, source_hash) if record is not None else None
        if centre is None:
            centre = self._reviewed_landmarks.get(source_hash)
        if centre is None and self._source and self._source["step_sha256"] == source_hash:
            centre = self._centre
        for landmark in asset.landmarks:
            if (
                (centre is None or bundle is not None)
                and landmark.reviewed
                and landmark.role == "imu_sensing_center"
            ):
                centre = np.asarray(landmark.point_mm, float)
                break
        signature = (source_hash, mesh.mesh_sha256, None if centre is None else tuple(centre))
        self._source = {"step_path": asset.source_path, "step_sha256": source_hash, "units": asset.units}
        self._mesh, self._centre = mesh, centre
        if signature != self._mesh_signature:
            self._confirmed = None
            prior = self._pending_state or self.panel.state()
            self.panel.set_mesh(mesh, sensor_center_mm=centre, mesh_identity=mesh.mesh_sha256)
            self.panel.restore_state(prior)
            self._mesh_signature = signature
            self._contour_cache.clear()
        if hasattr(asset, "to_dict") and hasattr(mesh, "to_manifest_dict"):
            self.models[source_hash] = {"asset": asset, "mesh": mesh, "state": self.panel.state()}
            self.selected_model = source_hash
            self._sync_model_combo()

    def _clear_asset_context(self):
        self._source = self._mesh = self._centre = self._mesh_signature = self._confirmed = None
        self._contour_cache.clear()
        self.panel.set_mesh(
            SimpleNamespace(vertices_mm=np.empty((0, 3)), faces=np.empty((0, 3), int)),
            sensor_center_mm=None,
            mesh_identity="",
        )

    @trace_contour_errors
    def refresh(self):
        if self._updating:
            return
        self._updating = True
        self.panel.blockSignals(True)
        try:
            bundle = self.video._model3d_bundle
            if (bundle is not None and bundle is not self._loaded_bundle
                    and hasattr(getattr(bundle, "cad_asset", None), "to_dict")):
                self.import_bundle_models(bundle)
            self._asset_context()
            try:
                self._reference, self._mapped = first_mapping_reference(
                    self.workspace.selected_tracking_result(),
                    self.video._video_sha256,
                    self.video._timestamps,
                )
                reason = ""
            except (ValueError, TypeError, KeyError) as exc:
                self._reference, self._mapped = None, {}
                reason = str(exc)
            self.panel.set_mapping(self._reference)
            if self._centre is None and self._mesh is not None:
                reason = (reason + " Use Set CAD sensor centre to define and review the landmark.").strip()
            if self._landmark_error:
                reason = (reason + " " + self._landmark_error).strip()
            reason = (reason + " " + self.library_readiness()).strip()
            self.panel.set_readiness(reason)
            self.panel.set_busy(self.video._active_model3d_worker is not None)
            if self._pending_state and self._mesh is not None:
                self.panel.restore_state(self._pending_state)
                self._pending_state = None
            bundle = self.video._model3d_bundle
            if bundle is not None and bundle is not self._loaded_bundle:
                self._loaded_bundle = bundle
                if (
                    getattr(getattr(bundle.poses, "configuration", None), "projection_plane", None)
                    is not None
                ):
                    if not hasattr(bundle, "models"):
                        self._restore_bundle_alignment(bundle)
                    else:
                        config = bundle.poses.configuration
                        reference = self._reference or {}
                        if (config.reference_frame_index == reference.get("frame_index")
                                and config.reference_timestamp_s == reference.get("timestamp_s")
                                and config.reference_video_sha256 == reference.get("video_sha256")):
                            self._confirmed = self._signature()
                            self._last_state = self._confirmed
            current = self._signature()
            if self._last_state is not None and current != self._last_state:
                self._confirmed = None
            self._last_state = current
        finally:
            self.panel.blockSignals(False)
            self._updating = False
        self._contour_diagnostics.record(self, "setup", None, "refreshed", readiness=reason)

    def _restore_bundle_alignment(self, bundle):
        config = bundle.poses.configuration
        edge = np.asarray(config.mapped_model_edge_mm, float)
        indices = []
        for point in edge:
            matches = np.flatnonzero(np.linalg.norm(self._mesh.vertices_mm - point, axis=1) < 1e-8)
            if not len(matches):
                return
            indices.append(int(matches[0]))
        state = {
            **self.panel.state(),
            "projection_plane": config.projection_plane,
            "mapped_model_edge_mm": edge.tolist(),
            "cad_edge_vertex_indices": indices,
            "forward_back_offset_mm": config.forward_back_offset_mm,
            "rotation_offset_deg": config.rotation_offset_deg,
            "model_snap_point": config.model_snap_point,
            "mesh_identity": self._mesh.mesh_sha256,
        }
        self.panel.restore_state(state)
        reference = self._reference or {}
        if (
            config.reference_frame_index == reference.get("frame_index")
            and config.reference_timestamp_s == reference.get("timestamp_s")
            and config.reference_video_sha256 == reference.get("video_sha256")
        ):
            self._confirmed = self._signature()
            self._last_state = self._confirmed

    def _setup_toggled(self, collapsed):
        if not collapsed:
            if self._mesh is None and self.workspace.viewer.cad_registration_payload().get("step_path"):
                self.video.prepare_model3d_viewer()
            self.seek_reference()
        else:
            self.draw_contours(self.workspace._frame_index)

    def edit_sensor_centre(self):
        self.refresh()
        if self._mesh is None or self._source is None or self.video._active_model3d_worker is not None:
            return
        source_hash = self._source["step_sha256"]
        dialog = CadSensorCentreDialog(
            self._mesh, self._centre, plane=self.panel.state()["projection_plane"], parent=self.workspace
        )
        try:
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            self.refresh()
            if self._source is None or self._source["step_sha256"] != source_hash:
                raise ValueError("CAD source changed during review; reopen Set CAD sensor centre")
            self.set_sensor_centre(dialog.point())
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self.workspace, "Cannot save CAD sensor centre", str(exc))
        finally:
            dialog.deleteLater()

    def set_sensor_centre(self, point):
        """Commit an explicitly reviewed landmark, not a pose or tracking edit."""
        if self._source is None or self.video._active_model3d_worker is not None:
            raise ValueError("Load the CAD mesh and wait for the current operation to finish")
        source_hash = self._source["step_sha256"]
        record = save_landmark(self.video.repo_root, source_hash, point)
        self._centre_records[source_hash] = record
        if source_hash in self.models:
            self.models[source_hash]["state"]["sensor_center_mm"] = list(point)
        self._landmark_error = ""
        self._confirmed = None
        # Retain CAD data before invalidating a loaded bundle; some sessions have
        # no separate preview mesh. The frozen bundle itself is never modified.
        self.video._invalidate_model3d_result("CAD sensor centre changed; confirm alignment to rebuild.")
        self._centre = np.asarray(point, float)
        self._reviewed_landmarks[source_hash] = self._centre
        # Retained controller mesh also supports sidecar-only source restoration.
        prior = self.panel.state()
        self.panel.blockSignals(True)
        try:
            self.panel.set_mesh(
                self._mesh, sensor_center_mm=self._centre, mesh_identity=self._mesh.mesh_sha256
            )
            self.panel.restore_state(prior)
        finally:
            self.panel.blockSignals(False)
        self._mesh_signature = None
        self.refresh()
        self.seek_reference()
        self.workspace.stateChanged.emit()

    def seek_reference(self):
        self.refresh()
        if self._reference:
            self.workspace.pause()
            self.workspace.show_frame(self._reference["frame_index"])

    def changed(self, state):
        if self._updating:
            return
        signature = self._signature(state)
        if signature != self._last_state:
            self._confirmed = None
            self._last_state = signature
            self.video._invalidate_model3d_result("Model alignment changed; confirm the contour to rebuild.")
            self.seek_reference()
        else:
            self.draw_contours(self.workspace._frame_index)
        self.workspace.stateChanged.emit()
        self.draw_video_contours(self.video._frame_index)

    def confirm(self, _state=None):
        self.refresh()
        if not self.panel.confirm_button.isEnabled() or not self._reference:
            return
        if self.workspace._frame_index != self._reference["frame_index"]:
            self.seek_reference()
            self.panel.status_label.setText("Review the contour on this first mapping frame, then confirm.")
            return
        if self.workspace.video_stack.currentWidget() is not self.workspace.canvas:
            self.panel.status_label.setText(
                "The first mapping video frame must be available for contour review."
            )
            return
        if not self.panel.contour_checkbox.isChecked():
            self.panel.contour_checkbox.setChecked(True)
            self.panel.status_label.setText("Review the displayed contour, then confirm.")
            return
        self._confirmed = self._signature()
        self._last_state = self._confirmed
        self.video.request_model3d_sidecar_build()
        self.refresh()
        self.workspace.stateChanged.emit()

    def registration_payload(self):
        state = self.panel.state()
        confirmed = self._confirmed == self._signature(state)
        payload = {
            **(self._source or {}),
            "review_state": "reviewed" if confirmed else "unreviewed",
            "model_alignment": state,
        }
        if len(self.models) > 1:
            states = self.library_states()
            payload["holder_models"] = {
                key: {"step_path": value["asset"].source_path, "step_sha256": key,
                      "units": value["asset"].units, "review_state": payload["review_state"],
                      "model_alignment": states[key]}
                for key, value in self.models.items() if key in self.assignments.values()}
            payload["sensor_assignments"] = dict(self.assignments)
        return payload

    def _signature(self, state=None):
        if len(self.models) > 1:
            return hash_object({"models": {key: calculation_state(value)
                                          for key, value in self.library_states().items()},
                                "assignments": self.assignments})
        return hash_object(
            {
                "alignment": calculation_state(self.panel.state() if state is None else state),
                "cad_source_sha256": (self._source or {}).get("step_sha256"),
            }
        )

    @trace_contour_errors
    def draw_video_contours(self, index):
        from .model3d_review import same_editable_revision

        self.video.canvas.set_model_contours({})
        reason = (
            "video_contours_disabled" if not self.video.show_holder_contours.isChecked() else
            "tracking_identity_mismatch" if not same_editable_revision(self.workspace) else
            "blinded_validation" if self.video._validation_annotation_mode else ""
        )
        if reason:
            self._contour_diagnostics.record(self, "video", int(index), "skipped", reason=reason)
        else:
            self.draw_contours(index, canvas=self.video.canvas)

    @trace_contour_errors
    def draw_contours(self, index, *, canvas=None):
        from .model3d_review import editable_observations

        target = self.workspace.canvas if canvas is None else canvas
        target_name = "3d_video" if canvas is None else "video"
        target.set_model_contours({})
        state = self.panel.state()
        reason = (
            "3d_contours_disabled" if canvas is None and not state["show_model_contour"] else
            "missing_mesh" if self._mesh is None else
            "missing_centre" if self._centre is None and not self.models else
            "missing_reference" if not self._reference else ""
        )
        if reason:
            self._contour_diagnostics.record(self, target_name, int(index), "skipped", reason=reason)
            return
        if state["mapped_model_edge_mm"] is None and not self.models:
            self._contour_diagnostics.record(self, target_name, int(index), "skipped", reason="missing_edge")
            return
        tracking = self.workspace.selected_tracking_result()
        if tracking is None:
            self._contour_diagnostics.record(
                self, target_name, int(index), "skipped", reason="missing_tracking",
            )
            return
        # The first mapping frame uses its saved manual edges for alignment only;
        # every other frame must have an actual valid tracking observation.
        observations = (
            self._mapped
            if index == self._reference["frame_index"]
            and (canvas is not None or not self.workspace.setup.is_collapsed)
            else {}
        )
        if not observations:
            matches = np.flatnonzero(tracking.frame_indices == index)
            if len(matches):
                row = int(matches[0])
                observations = {
                    sensor: (tracking.endpoints_xy[row, col], tracking.centers_xy[row, col])
                    for col, sensor in enumerate(tracking.sensor_ids)
                    if tracking.valid[row, col]
                }
        # A manual draft is an explicit alignment preview, not a change to saved poses/interference.
        observations = {**observations, **editable_observations(self.workspace, index)}
        try:
            contours = {}
            skipped = {}
            states = self.library_states() if self.models else {}
            for sensor, (edge, centre) in observations.items():
                if not np.isfinite(edge).all() or not np.isfinite(centre).all():
                    skipped[sensor] = "nonfinite_observation"
                    continue
                key = self.assignments.get(sensor)
                model_state = states.get(key, state) if len(self.models) <= 1 else states.get(key)
                if (model_state is None or model_state.get("mapped_model_edge_mm") is None
                        or model_state.get("sensor_center_mm") is None):
                    skipped[sensor] = (
                        "missing_assignment" if model_state is None else
                        "missing_model_edge" if model_state.get("mapped_model_edge_mm") is None else
                        "missing_model_centre"
                    )
                    continue
                model_mesh = self.models[key]["mesh"] if key in self.models else self._mesh
                config = configuration_from_state(model_state)
                plane = config.projection_plane
                cache_key = (model_mesh.mesh_sha256, plane)
                if cache_key not in self._contour_cache:
                    self._contour_cache[cache_key] = projected_mesh_contours(model_mesh, plane)
                projection = projection_rotation(plane)
                matrix = planar_alignment_matrix(
                    centre, edge, model_state["sensor_center_mm"], config, 1.0 / self._reference["mm_per_px"]
                )
                linear = matrix[:2, :3] @ projection.T
                contours[sensor] = [
                    points @ linear[:, :2].T + matrix[:2, 3] for points in self._contour_cache[cache_key]
                ]
            target.set_model_contours(contours)
            self._contour_diagnostics.record(
                self, target_name, int(index), "drawn" if any(contours.values()) else "empty",
                observation_count=len(observations), skipped=skipped,
                path_counts={sensor: len(paths) for sensor, paths in contours.items()},
                canvas_holder_count=len(getattr(target, "_model_contours", {})),
            )
        except ValueError as exc:
            self._contour_diagnostics.record(
                self, target_name, int(index), "render_error", error_type=type(exc).__name__, error=str(exc),
            )
            self.panel.status_label.setText(str(exc))

    def session_state(self):
        return {
            "controls": self.panel.state(),
            "confirmed_sha256": self._confirmed,
            "cad_sensor_centres": self._centre_records.copy(),
        }

    def restore_state(self, payload):
        if not isinstance(payload, Mapping):
            return
        records = payload.get("cad_sensor_centres") or {}
        for source_hash, record in records.items() if isinstance(records, Mapping) else ():
            try:
                validate_landmark(record, source_hash)
            except (ValueError, TypeError, AttributeError):
                continue  # Invalid imported metadata can never approve a landmark.
            self._centre_records[source_hash] = dict(record)
        self._pending_state = payload.get("controls")
        self._confirmed = None  # Restore cannot certify a newly substituted source.
        self.refresh()
        signature = self._signature()
        if signature == payload.get("confirmed_sha256"):
            self._confirmed = signature
        self._last_state = signature
