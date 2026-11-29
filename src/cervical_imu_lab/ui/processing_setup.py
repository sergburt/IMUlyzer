"""Portable Processing setup actions; source verification runs outside the UI thread."""

from pathlib import Path

from PySide6.QtCore import QObject, QSignalBlocker, QThread, Qt, Slot
from PySide6.QtWidgets import QFileDialog, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services.processing_geometry import capture_geometry, restore_geometry
from cervical_imu_lab.services.processing_setup import read_setup, save_setup, setup_path
from .parameter_panel import SETUP_GROUP_STYLE
from .data_setup import capture_data_setup, restore_data_setup


def install(tab):
    group = QGroupBox("Session")
    group.setObjectName("processingSessionBlock")
    group.setStyleSheet(SETUP_GROUP_STYLE)
    layout = QVBoxLayout(group)
    row = QHBoxLayout()
    tab.save_setup_button = QPushButton("Save Session…")
    tab.load_setup_button = QPushButton("Load Session…")
    row.addWidget(tab.save_setup_button)
    row.addWidget(tab.load_setup_button)
    layout.addLayout(row)
    tab.setup_status = QLabel("Reusable Data and Processing setup for all E-series.")
    tab.setup_status.setWordWrap(True)
    tab.setup_status.setTextFormat(Qt.TextFormat.PlainText)
    tab.setup_status.setProperty("muted", True)
    layout.addWidget(tab.setup_status)
    group.setToolTip("Processing setup files are separate from full experiment sessions and Video setup files. "
                     "They include all trials' Data calibration settings and Processing parameters, "
                     "but no RUN results, tracking results or calculated calibration acceptance.")
    tab.parameter_panel.groups_layout.insertWidget(tab.parameter_panel.groups_layout.count() - 1, group)


def _choices(combo):
    return [combo.itemData(i) for i in range(combo.count())]


def _checked(combo):
    # Retain disabled trajectories too: they can become available in the next RUN.
    return [combo.itemData(i) for i in range(combo.count())
            if combo.model().item(i).checkState() == Qt.CheckState.Checked]


def capture_state(window):
    tab = window.algorithm_tab
    getter = getattr(window.adapter, "get_geometry_provider", None)
    return {
        "data_setup": capture_data_setup(window),
        "parameters": tab.parameter_values(),
        "estimators": {"selected": _checked(tab.estimator_controls.selected),
                       "primary": tab.estimator_controls.primary.currentData()},
        "active_trial": tab.active_trial_id(),
        "views": {"trajectories": _checked(tab.trajectories),
                  "sensor_names": tab.show_sensor_names.isChecked(),
                  "live_preview": tab.auto_preview.isChecked(),
                  "advanced": True},  # Retain the portable schema; settings are always visible.
        "geometry": capture_geometry(getter()) if callable(getter) else None,
        "allow_workbook_fallback": tab.geometry_controls.allow_fallback.isChecked(),
        "tracking_selections": tab.geometry_controls.capture_tracking_selection(),
        "video_segments": tab.video.capture_segments(),
        "trial_ids": _choices(tab.active_trial),
        "estimator_ids": _choices(tab.estimator_controls.selected),
        "trajectory_ids": _choices(tab.trajectories),
    }


def _set_checked(combo, selected):
    with QSignalBlocker(combo), QSignalBlocker(combo.model()):
        for i in range(combo.count()):
            combo.model().item(i).setCheckState(
                Qt.CheckState.Checked if combo.itemData(i) in selected else Qt.CheckState.Unchecked)
        combo._update_summary()


def _restore_controls(window, state):
    tab = window.algorithm_tab
    with QSignalBlocker(tab), QSignalBlocker(tab.parameter_panel), \
            QSignalBlocker(tab.estimator_controls), QSignalBlocker(tab.active_trial), \
            QSignalBlocker(tab.video), QSignalBlocker(tab.auto_preview), \
            QSignalBlocker(tab.show_sensor_names):
        tab.parameter_panel.set_values(state["parameters"])
        _set_checked(tab.estimator_controls.selected, state["estimators"]["selected"])
        primary = tab.estimator_controls.primary
        primary.setCurrentIndex(primary.findData(state["estimators"]["primary"]))
        _set_checked(tab.trajectories, state["views"]["trajectories"])
        tab.show_sensor_names.setChecked(state["views"]["sensor_names"])
        tab.auto_preview.setChecked(state["views"]["live_preview"])
        # Legacy drafts may say advanced=False; this no longer hides settings.
        if state["geometry"] is not None:
            window.adapter.set_geometry_provider(restore_geometry(state["geometry"]))
        tab.geometry_controls.restore_fallback(state.get("allow_workbook_fallback", False))
        tab.geometry_controls.restore_tracking_selection(state.get("tracking_selections", {}))
        tab.set_active_trial(state["active_trial"])
        tab.video.restore_segments(state["video_segments"], state["active_trial"])
        tab.geometry_controls.refresh()
        tab._refresh_trial_display(reset_time=False)


def apply_state(window, state):
    """Apply an already validated draft without triggering Preview or mutating RUNs."""
    previous = capture_state(window)
    previous_reviews = window.calibration_tab.capture_reviews()
    previous_pristine = set(window.calibration_tab._pristine_scopes)
    restoring = window._session_restoring
    window._preview_timer.stop()
    window.clock.pause()
    window._session_restoring = True
    try:
        try:
            _restore_controls(window, state)
            if "data_setup" in state:
                restore_data_setup(window, state["data_setup"])
            else:
                window._sync_calibration_scope(restoring=True)
        except Exception:
            _restore_controls(window, previous)
            restore_data_setup(window, previous["data_setup"])
            window.calibration_tab.restore_reviews(previous_reviews)
            window.calibration_tab._pristine_scopes = previous_pristine
            window._sync_calibration_scope(restoring=True)
            window._refresh_calibration_status()
            raise
    finally:
        window._preview_timer.stop()
        window._session_restoring = restoring
    # Video reads the same Processing draft via its existing shared alignment provider.
    window.video_tracking_tab._alignment_for_display()
    window.sessions.dirty = True
    window.sessions.refresh()


class _Worker(QThread):
    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.operation()
        except Exception as exc:
            self.error = str(exc)


class ProcessingSetupActions(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.worker = None
        self.loading = False
        self.before = None
        tab = window.algorithm_tab
        tab.save_setup_button.clicked.connect(self.save_dialog)
        tab.load_setup_button.clicked.connect(self.load_dialog)

    def _ready(self):
        if self.window.sessions.busy():
            QMessageBox.information(self.window, "Processing setup", "Finish the active work before saving or loading a setup.")
            return False
        return True

    def save_dialog(self):
        if not self._ready():
            return
        name, _ = QFileDialog.getSaveFileName(
            self.window, "Save Processing Session", str(self.window.repo_root / "Processing.processingsetup.json"),
            "Processing setup (*.processingsetup.json)")
        if not name:
            return
        destination = setup_path(name)
        # Qt confirmed the entered path, which can differ after suffix normalization.
        if destination.exists() and destination != Path(name) and QMessageBox.question(
                self.window, "Replace Processing setup?", f"Replace {destination.name}?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self.start(destination, loading=False)

    def load_dialog(self):
        if not self._ready():
            return
        name, _ = QFileDialog.getOpenFileName(
            self.window, "Load Processing Session", str(self.window.repo_root),
            "Processing setup (*.processingsetup.json)")
        if name:
            self.start(Path(name), loading=True)

    def start(self, path, *, loading):
        if self.worker is not None:
            return
        window, tab = self.window, self.window.algorithm_tab
        try:
            state = capture_state(window)
        except Exception as exc:
            self._error(str(exc))
            return
        window._preview_timer.stop()
        window.clock.pause()
        self.loading, self.before = loading, hash_object(state)
        timing = tab.video._timing_provider
        specs = tab.parameter_panel.specs
        operation = (lambda: read_setup(path, state, specs, timing)) if loading else (
            lambda: save_setup(state, path, timing))
        self.worker = _Worker(operation, self)
        window._processing_setup_worker = self.worker
        tab.setEnabled(False)
        tab.save_setup_button.setEnabled(False)
        tab.load_setup_button.setEnabled(False)
        tab.setup_status.setText("Checking video and IMU identities…" if loading else "Saving setup and checking source identities…")
        self.worker.finished.connect(self._finished)
        self.worker.start()

    @Slot()
    def _finished(self):
        worker = self.worker
        try:
            if worker.error is not None:
                raise ValueError(worker.error)
            if self.loading:
                if hash_object(capture_state(self.window)) != self.before:
                    raise ValueError("Processing setup changed during verification. Load the file again.")
                state, warnings = worker.result
                apply_state(self.window, state)
                if (state.get("geometry") or {}).get("source_kind") == "video_holder_geometry":
                    warnings.append("Video geometry still requires matching tracks; the existing workbook-fallback policy applies.")
                message = "Data and Processing setup loaded. Use Preview or Commit full run to recalculate."
                if warnings:
                    message += " " + " · ".join(warnings)
            else:
                message = f"Saved Data and Processing setup: {worker.result.name}"
            self.window.algorithm_tab.setup_status.setText(message)
            self.window.statusBar().showMessage(message)
        except Exception as exc:
            self._error(str(exc))
        finally:
            self.worker = None
            self.window._processing_setup_worker = None
            self.window.algorithm_tab.setEnabled(True)
            self.window.algorithm_tab.save_setup_button.setEnabled(True)
            self.window.algorithm_tab.load_setup_button.setEnabled(True)
            worker.deleteLater()

    def _error(self, message):
        self.window.algorithm_tab.setup_status.setText(f"Processing setup not saved/loaded: {message}")
        QMessageBox.warning(self.window, "Processing setup", message)


def bind(window):
    window.processing_setup_actions = ProcessingSetupActions(window)
