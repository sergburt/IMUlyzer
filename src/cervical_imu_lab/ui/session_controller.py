"""Session actions and persistence lifecycle; workers are never resumed by loading."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import CancelledError
from datetime import UTC, datetime
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QFileDialog, QInputDialog, QLabel, QMessageBox, QPushButton

from cervical_imu_lab.loading_diagnostics import loading_call, loading_event, loading_stage
from cervical_imu_lab.persistence.session_store import SessionConflictError, SessionStore, SessionStoreError
from cervical_imu_lab.services.session_workflow import (
    complete_step,
    create_workflow,
    evaluate_workflow,
    set_required,
    upgrade_workflow,
)

from .session_preferences import LIBRARY_ROOT_KEY, selected_session_root
from .session_widget_state import blocked_tree, capture_controls, restore_controls, restore_visible_splitters
from .sessions_tab import SessionsTab

TAB_ATTRIBUTES = {
    "project": "project_tab",
    "calibration": "calibration_tab",
    "algorithm": "algorithm_tab",
    "overlay": "overlay_tab",
    "differences": "differences_tab",
    "runs": "runs_tab",
    "imu_comparison": "imu_comparison_tab",
    "video_tracking": "video_tracking_tab",
    "model3d": "model3d_workspace",
    "analysis": "analysis_workspace",
}


class SessionController(QObject):
    """One active session, explicit investigator review, immutable saved revisions."""

    def __init__(self, window, root=None, *, restore_last=True):
        super().__init__(window)
        self.window = window
        window.sessions = self
        self._library_override = root or os.environ.get("CERVICAL_IMU_SESSION_ROOT")
        self.store = SessionStore(selected_session_root(root, window.interface_scale.settings))
        self.record = None
        self.workflow = create_workflow()
        self.exports = []
        self.attempts = []
        self.warnings = []
        self._records_cache = []
        self.dirty = False
        self._saving = False
        self._loading = False
        self._install_started = False
        self._installation_failure = None
        self._quarantined_actions = []
        self._save_again = False
        self._change_serial = 0
        self._baseline = ""
        self._snapshot_dir = None
        self._snapshot_lease = None
        self._pending_auto = False
        self._epoch = 0
        self._closed = False
        self._bars = {}
        self.timer = QTimer(self)
        self.timer.setInterval(1500)
        self.timer.timeout.connect(self.poll)
        self.recovery_timer = QTimer(self)
        self.recovery_timer.setInterval(15000)
        self.recovery_timer.timeout.connect(self.save_recovery)
        self.save_action = QAction("Save session", window)
        self.save_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_action.triggered.connect(lambda: self.guarded(self.save))
        window.file_menu.addAction(self.save_action)
        draft_action = QAction("Restore unsaved settings draft…", window)
        draft_action.triggered.connect(lambda: self.guarded(self.restore_draft))
        window.file_menu.addAction(draft_action)
        deep_action = QAction("Deep verify saved RUNs…", window)
        deep_action.triggered.connect(lambda: self.guarded(self.deep_verify_saved_runs))
        window.file_menu.addAction(deep_action)
        self._workspace_actions = (self.save_action, draft_action, deep_action)
        self.preview_save_timer = QTimer(self)
        self.preview_save_timer.setSingleShot(True)
        self.preview_save_timer.setInterval(10000)
        self.preview_save_timer.timeout.connect(self._save_completed)
        self.attach()
        for diagnostic in self.store.library_diagnostics():
            self.warnings.append(f"Session library needs attention: {diagnostic}")
        self.timer.start()
        self.recovery_timer.start()
        restored = self.restore_last_session() if restore_last else False
        if not restored:
            self.refresh()

    def restore_last_session(self):
        last = self.store.last_saved_session_id()
        if last:
            try:
                return self.open(last, startup=True)
            except Exception as exc:
                self.warnings.append(f"Last session could not be restored: {exc}")
                self.refresh()
        return False

    def guarded(self, function, *args):
        try:
            return function(*args)
        except Exception as exc:
            if str(exc) not in self.warnings:
                self.warnings.append(str(exc))
            self.window.statusBar().showMessage(f"Session operation failed: {exc}")
            QMessageBox.warning(self.window, "Session operation failed", str(exc))
            self.refresh()
            return False

    def attach(self):
        self._epoch += 1
        self._pending_auto = False
        w = self.window
        self.page = SessionsTab()
        self.page.install_runs_view(w.runs_tab)
        self.page.browse_results_button.clicked.connect(lambda: self.guarded(self.browse_results))
        library_row = self.page.library_layout
        self.library_label = QLabel(f"Session library: {self.store.root}")
        self.library_label.setTextFormat(Qt.TextFormat.PlainText)
        self.library_label.setWordWrap(True)
        self.library_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        library_row.addWidget(self.library_label, 1)
        self.library_button = QPushButton("Change library folder…")
        self.library_button.setToolTip(
            "Select or create another session library. Existing sessions stay in their current folder."
            + (" A launch override takes priority again on restart." if self._library_override else "")
        )
        self.library_button.clicked.connect(lambda: self.guarded(self.choose_library))
        library_row.addWidget(self.library_button)
        w.sessions_tab = self.page
        w.tabs.insertTab(0, self.page, "Sessions")
        w.tabs.setCurrentWidget(self.page)
        w.tabs.currentChanged.connect(self._tab_shown)
        self._bars = {}
        from .workspace_chrome import WorkspaceChrome

        w.chrome = WorkspaceChrome(w)
        connections = (
            (self.page.newRequested, self.new_dialog),
            (self.page.openRequested, self.open),
            (self.page.saveRequested, self.save),
            (self.page.renameRequested, self.rename),
            (self.page.duplicateRequested, self.duplicate),
            (self.page.templateRequested, self.template),
            (self.page.historyRequested, self.show_history),
            (self.page.restoreRevisionRequested, self.restore_revision),
            (self.page.archiveRequested, self.archive),
            (self.page.trashRequested, self.trash),
            (self.page.restoreRequested, self.restore),
            (self.page.importRequested, self.import_session),
            (self.page.exportRequested, self.export_session),
            (self.page.locateMissingRequested, self.locate_missing),
            (self.page.workflowChanged, self.change_workflow),
            (self.page.continueStepRequested, self.navigate),
            (self.page.stepNavigationRequested, self.navigate),
        )
        for signal, function in connections:
            signal.connect(lambda *args, function=function: self.guarded(function, *args))
        self._result_connection = w.resultDisplayed.connect(self.result_available)
        w.video_tracking_tab.trackingCompleted.connect(self.result_available)
        w.imu_comparison_tab.comparisonResultReady.connect(self.comparison_available)
        w.video_tracking_tab.annotationSessionChanged.connect(self.changed)
        w.video_tracking_tab.geometryProviderChanged.connect(self.changed)
        w.algorithm_tab.geometry_controls.changed.connect(self.changed)
        w.video_tracking_tab.cadRegistrationChanged.connect(self.changed)
        w.model3d_workspace.stateChanged.connect(self.changed)
        w.model3d_workspace.exportCompleted.connect(self.record_export)
        w.methods_workspace.exportCompleted.connect(self.record_export)
        w.analysis_workspace.exportCompleted.connect(self.record_export)
        w.methods_workspace.timing_sensitivity.stateChanged.connect(self.changed)
        w.calibration_tab.reviewChanged.connect(self.changed)
        w.analysis_workspace.stateChanged.connect(self.changed)
        self._baseline = self.signature()

    def _tab_shown(self, index):
        if self.window._session_restoring:
            return
        tab = self.window.tabs.widget(index)
        if tab is not self.page:
            epoch = self._epoch
            QTimer.singleShot(
                0,
                lambda: restore_visible_splitters(tab) if epoch == self._epoch and not self._closed else None,
            )

    def settings(self):
        state = {
            key: capture_controls(getattr(self.window, attribute))
            for key, attribute in TAB_ATTRIBUTES.items()
        }
        state["_consolidated_controls"] = {
            "data_qc": capture_controls(self.window.data_qc_workspace),
            "methods": capture_controls(self.window.methods_workspace),
        }
        state["_processing_video_segments"] = self.window.algorithm_tab.video.capture_segments()
        deferred = getattr(self.window, "_deferred_workspace", None)
        state = deferred.settings(state) if deferred is not None else state
        from .retired_workspace import active_controls

        state["imu_comparison"] = active_controls(state["imu_comparison"], "imu_comparison")
        controls = state["_consolidated_controls"]
        state["_consolidated_controls"] = {**controls, "methods": active_controls(controls["methods"], "methods")}
        return state

    def signature(self):
        w = self.window
        return json.dumps(
            {
                "controls": self.settings(),
                "included": w._selected_trials,
                "calibration": w.calibration_tab.run_context(),
                "calibration_reviews": w.calibration_tab.capture_reviews(),
                "consolidated_views": self._consolidated_state(include_evidence=False),
                "header": w.hide_top_bar_action.isChecked(),
                "scale": w.interface_scale.percent,
                "window_geometry": bytes(w.saveGeometry()).hex(),
            },
            sort_keys=True,
            default=str,
        )

    def _consolidated_state(self, *, include_evidence=True):
        state = {
            "data_qc_view": self.window.data_qc_workspace.views.currentIndex(),
            "methods_view": self.window.methods_workspace.views.currentIndex(),
            "methods_view_name": self.window.methods_workspace.views.tabText(
                self.window.methods_workspace.views.currentIndex()),
            "sessions_view": self.page.views.currentIndex(),
            "analysis": self.window.analysis_workspace.capture_state(),
            "timing_sensitivity": self.window.methods_workspace.timing_sensitivity.review_state(),
            "methods_study": self.window.imu_comparison_tab.capture_methods_state(),
        }
        deferred = getattr(self.window, "_deferred_workspace", None)
        # Only active owners are merged here. Archived bulk evidence is carried
        # by RetiredWorkspace during explicit capture, never signature polling.
        return deferred.views(state) if deferred is not None else state

    def facts(self, *, verify_files=False):
        from .session_facts import collect_facts
        return collect_facts(self.window, verify_files=verify_files)

    def poll(self):
        if self._saving or self.window._session_restoring or self.busy():
            return
        try:
            self.dirty = self.dirty or self.signature() != self._baseline
            self.refresh(reload_library=False)
        except Exception as exc:
            self.window.statusBar().showMessage(f"Session status unavailable: {exc}")

    def refresh(self, *, reload_library=True):
        if reload_library:
            self._records_cache = self.store.list_sessions(include_archived=True, include_trash=True)
        self.page.set_sessions(self._records_cache, self.record["session_id"] if self.record else "")
        if self._installation_failure and not self._loading:
            self.page.set_active_session(None, [], dirty=False, warnings=self.warnings)
            return
        steps = evaluate_workflow(self.workflow, self.facts())
        self.page.set_active_session(self.record, steps, dirty=self.dirty, warnings=self.warnings)
        self.window.chrome.update_steps(steps)
        self.window._refresh_calibration_status()

    def busy(self):
        w = self.window
        return bool(
            self._saving
            or self._loading
            or bool(getattr(getattr(w, "_deferred_workspace", None), "busy", False))
            or w.jobs.is_busy
            or getattr(w, "_processing_setup_worker", None) is not None
            or getattr(w.analysis_workspace, "_preview_future", None) is not None
            or getattr(w.methods_workspace.timing_sensitivity, "_future", None) is not None
            or w.imu_comparison_tab._thread is not None
            or w.video_tracking_tab._active_worker is not None
            or w.video_tracking_tab._active_model3d_worker is not None
            or w.video_tracking_tab._pool.activeThreadCount() > 0
            or w.video_tracking_tab._model3d_pool.activeThreadCount() > 0
        )

    def can_leave(self):
        if self._installation_failure and not self._loading:
            return True
        if self.busy():
            QMessageBox.information(
                self.window,
                "Experiment is running",
                "Finish or cancel the active work before switching sessions.",
            )
            return False
        # Cancel before any new/library/archive operation mutates session state.
        if not self.window.analysis_workspace.shutdown(1600):
            self.window.statusBar().showMessage(
                "Cancelling Analysis preview; retry switching sessions shortly."
            )
            return False
        return self.can_close()

    def can_close(self):
        if self._loading:
            self.window.statusBar().showMessage("Finish or cancel session preparation before closing.")
            return False
        if self._saving:
            self.window.statusBar().showMessage("Saving session; wait for verification before closing.")
            return False
        if self._installation_failure:
            return True
        if getattr(self.window, "_processing_setup_worker", None) is not None:
            self.window.statusBar().showMessage("Wait for the Processing setup operation to finish before closing.")
            return False
        if self._closed:
            return True
        self.dirty = self.dirty or self.signature() != self._baseline
        if self.record is None:
            return True
        if not self.dirty:
            return True
        answer = QMessageBox.question(
            self.window,
            "Unsaved session",
            "Save your changes before leaving this session?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            return bool(self.guarded(self.save))
        if self.record:
            if getattr(self, "_defer_recovery_discard", False):
                self._pending_recovery_discard = self.record["session_id"]
            else:
                self.store.clear_recovery(self.record["session_id"])
        return True

    def new_dialog(self, template="combined"):
        name, accepted = QInputDialog.getText(self.window, "New session", "Session name:")
        if accepted and name.strip():
            return self.new(name.strip(), template)
        return False

    def choose_library(self):
        path = QFileDialog.getExistingDirectory(
            self.window,
            "Select session library folder (existing sessions are not moved)",
            str(self.store.root),
        )
        return self.change_library(path) if path else False

    def change_library(self, path):
        destination = Path(path).expanduser().resolve()
        if destination == self.store.root:
            return True
        if self.busy():
            return self.can_leave()  # Explain why switching is blocked; do not touch the target.
        # Test access and inventory before asking to save/discard the active workspace.
        candidate = SessionStore(destination)
        with tempfile.TemporaryFile(dir=candidate.root) as probe:
            probe.write(b"session-library-write-check")
            probe.flush()
            os.fsync(probe.fileno())
        records = candidate.list_sessions(include_archived=True, include_trash=True)
        warnings = [f"Session library needs attention: {item}" for item in candidate.library_diagnostics()]
        if not self.can_leave():
            return False
        if self.record is None and self.dirty:
            answer = QMessageBox.question(
                self.window,
                "Unsaved experiment",
                "Save this experiment in the current library before switching folders?",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                return False
            if answer == QMessageBox.StandardButton.Save and not self.guarded(self.save):
                return False
        settings = self.window.interface_scale.settings
        previous = settings.value(LIBRARY_ROOT_KEY, "", type=str)
        settings.setValue(LIBRARY_ROOT_KEY, str(candidate.root))
        settings.sync()
        if settings.status() != QSettings.Status.NoError:
            settings.setValue(LIBRARY_ROOT_KEY, previous)
            settings.sync()
            raise OSError("Could not remember the library folder; the active library was not changed.")
        self.preview_save_timer.stop()
        self.store = candidate
        self.record = None
        self.workflow = create_workflow()
        self.exports, self.attempts, self.warnings = [], [], warnings
        self._snapshot_dir = None
        self._records_cache = records
        self.window._reset_session_workspace()
        self._clear_installation_failure()
        self._baseline = self.signature()
        self.dirty = False
        self.refresh()
        self.window.statusBar().showMessage(
            "Session library changed. Create or open a session; existing libraries were not moved."
        )
        return True

    def new(self, name, template="combined"):
        if not self.can_leave():
            return False
        record = self.store.create_session(name, template)
        self.window._reset_session_workspace()
        self._clear_installation_failure()
        self.record = record
        self.workflow = create_workflow(template)
        self.exports, self.attempts, self.warnings = [], [], []
        self._snapshot_dir = None
        self.window._sync_calibration_scope()
        self.dirty = True
        self._baseline = self.signature()
        return self.save()

    def save(self):
        if self._installation_failure or self._saving or self.window._session_restoring:
            return False
        if self.busy():
            self.window.statusBar().showMessage("Finish the active work before saving the session.")
            return False
        if self.record is None:
            name, accepted = QInputDialog.getText(self.window, "Save experiment", "Session name:")
            if not accepted or not name.strip():
                return False
            self.record = self.store.create_session(name.strip(), self.workflow["template"])
            self.window.calibration_tab.adopt_unsaved_drafts(self.record["session_id"])
            self.window._sync_calibration_scope()
        from .session_bindings import capture_workspace
        from .session_save_io import SessionSaveIO

        self._saving = True
        self.window._preview_timer.stop()
        try:
            signature = self.signature()
            change_serial = self._change_serial
            evaluate_workflow(self.workflow, self.facts())
            payload = {
                "schema_version": 1,
                "generation_counter": self.window.jobs.current_generation,
                "workflow": copy.deepcopy(self.workflow),
                "attempts": copy.deepcopy(self.attempts),
                "exports": [],
            }

            exports = copy.deepcopy(self.exports)
            snapshot_dir = self._snapshot_dir

            def write_artifacts(directory):
                # All widget reads completed in capture_workspace on Qt's thread.
                # This writer receives only detached data and prepared file paths.
                shutil.copytree(capture_dir, directory, dirs_exist_ok=True)
                for index, receipt in enumerate(exports):
                    saved = dict(receipt)
                    saved["files"] = []
                    saved["file_hashes"] = {}
                    saved["original_names"] = []
                    for file_index, raw in enumerate(receipt.get("files", [])):
                        source = Path(raw)
                        if not source.is_absolute() and snapshot_dir:
                            source = snapshot_dir / source
                        if not source.is_file():
                            raise FileNotFoundError(f"Previously generated export is missing: {source}")
                        original_names = receipt.get("original_names", [])
                        original_name = (
                            original_names[file_index] if file_index < len(original_names) else source.name
                        )
                        relative = Path("exports") / str(index) / f"file_{file_index:03d}{source.suffix}"
                        target = directory / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
                        saved["files"].append(relative.as_posix())
                        saved["original_names"].append(original_name)
                        with target.open("rb") as stream:
                            saved["file_hashes"][relative.as_posix()] = hashlib.file_digest(
                                stream, "sha256"
                            ).hexdigest()
                    payload["exports"].append(saved)

            with SessionSaveIO(self.window) as io, tempfile.TemporaryDirectory(prefix="cervical-session-capture-") as temporary:
                capture_dir = Path(temporary)
                payload.update(capture_workspace(self.window, capture_dir))
                record = io.run("Writing and verifying session revision", self.store.save_snapshot,
                    self.record["session_id"], payload, write_artifacts, expected_revision=self.record["revision"])
                self.record = record  # CURRENT is committed even if a later read fails.
                _, saved_directory, _ = io.run("Verifying published revision", self.store.load_snapshot,
                                               record["session_id"])
            self.record = record
            for evidence in payload.get("domain", {}).get("generated_evidence", []):
                if evidence.get("warning") and evidence["warning"] not in self.warnings:
                    self.warnings.append(evidence["warning"])
            self._snapshot_dir = saved_directory
            # Capture temporaries are gone. Rebind immutable Methods cache entries
            # to the revision whose complete file inventory was verified above.
            from cervical_imu_lab.services.comparison_registry import normalize_execution_registry

            comparisons = normalize_execution_registry(
                getattr(self.window, "_session_comparison_results", {}))
            for row in payload.get("comparisons", ()):
                result = comparisons.get(row["id"])
                if result is not None and result._bundle_source is not None:
                    object.__setattr__(result, "_bundle_source", (
                        str(saved_directory / row["artifact"]), result._bundle_source[1]))
            self.exports = payload["exports"]
            try:
                self.store.clear_recovery(record["session_id"])
            except OSError as exc:
                self.warnings.append(
                    f"Session saved, but the older recovery draft could not be removed: {exc}"
                )
            current_signature = self.signature()
            before, after = json.loads(signature), json.loads(current_signature)
            # Qt can apply its queued initial window sizing while the I/O event
            # loop is active. Geometry-only layout changes are not unsaved science.
            before.pop("window_geometry", None)
            after.pop("window_geometry", None)
            self.dirty = self._change_serial != change_serial or before != after
            self._baseline = signature if self.dirty else current_signature
            self.warnings = [
                warning
                for warning in self.warnings
                if not warning.startswith("Completed result is still in memory; automatic save failed:")
                and not warning.startswith("enum not allowlisted:")
            ]
            if record.get("startup_restore_warning"):
                self.warnings.append(record["startup_restore_warning"])
            self.window.statusBar().showMessage(f"Saved {record['name']} · revision {record['revision']}")
            return True
        except Exception:
            self.dirty = True
            raise
        finally:
            self._saving = False
            self.refresh()
            if self._save_again:
                self._save_again = False
                epoch = self._epoch
                QTimer.singleShot(0, lambda: self._save_completed() if epoch == self._epoch else None)

    @loading_stage("Open saved session")
    def open(self, session_id, *, startup=False, revision=None):
        if self._loading:
            return False
        recovery_discard = None
        if not startup:
            self._defer_recovery_discard = True
            self._pending_recovery_discard = None
            try:
                allowed = self.can_leave()
                recovery_discard = self._pending_recovery_discard
            finally:
                del self._defer_recovery_discard, self._pending_recovery_discard
            if not allowed:
                return False
        from cervical_imu_lab.services.session_verification import session_verification_scope
        from cervical_imu_lab.persistence.verified_files import verified_file_hashes

        from .session_load_io import SessionLoadIO
        from .workspace_transaction import WorkspaceTransaction

        self._loading = True
        self._install_started = False
        completed = False
        was_restoring = self.window._session_restoring and not self._installation_failure
        self.window._session_restoring = True
        try:
            with (
                WorkspaceTransaction(self.window, self) as transaction,
                SessionLoadIO(self.window) as io,
                verified_file_hashes(checkpoint=io.checkpoint),
                session_verification_scope(cancel=io.cancel, dispatch=io.verify) as verification,
            ):
                transaction.recovery_discard = recovery_discard
                try:
                    completed = self._open_prepared(
                        session_id, startup=startup, revision=revision, io=io, transaction=transaction
                    )
                    return completed
                finally:
                    loading_event("Session verification statistics", **verification.statistics())
        except CancelledError:
            if self._install_started:
                self._quarantine_failed_install("Installation was interrupted")
                raise
            self.window.statusBar().showMessage(
                "Session loading cancelled; partial workspace remains disabled."
                if self._installation_failure else
                "Session loading cancelled; previous workspace retained."
            )
            return False
        except Exception as exc:
            if self._install_started:
                self._quarantine_failed_install(str(exc))
            raise
        finally:
            self._loading = False
            self.window._session_restoring = bool(self._installation_failure) or was_restoring
            # A cancelled preparation may have introduced temporary dialog
            # widgets. Resume ordinary scaling without forcing a data reload.
            if not self.window._session_restoring and not completed:
                self.window.interface_scale._timer.start(0)
            if not self.window._session_restoring:
                # The surviving owner may be either the committed candidate or
                # the exact rollback target. Its layout timer intentionally
                # did not poll while verification pumped the event loop.
                try:
                    self.window.chrome.sync()
                    from .loading_figure_canvas import resume_deferred_figure_draws

                    resume_deferred_figure_draws(self.window.centralWidget())
                    if self.window.tabs.currentWidget() is self.window.algorithm_tab:
                        self.window.algorithm_tab.video_overlay.activate()
                except Exception as exc:
                    # Presentation cleanup must not replace the original load
                    # exception or mislabel a committed workspace as failed.
                    self.warnings.append("Session navigation could not refresh.")
                    loading_event("Restored navigation refresh failed", error_type=type(exc).__name__)

    def _quarantine_failed_install(self, detail):
        """Contain a partial object tree; this is deliberately not UI rollback."""
        detail = detail or "Installation raised an error without details"
        self._installation_failure = detail
        self.window._session_restoring = True
        self._epoch += 1  # Invalidate already queued automatic saves.
        self._pending_auto = self._save_again = False
        # No partial candidate may be attributed to either saved experiment.
        self.record = self._snapshot_dir = None
        self.exports, self.attempts = [], []
        self.workflow = create_workflow()
        self.dirty = False
        warning = (
            f"Session installation failed: {detail}. The partial workspace is disabled; "
            "open a saved session or create a new one. Saved revisions are unchanged."
        )
        self.warnings = [warning]
        from shiboken6 import isValid

        self.preview_save_timer.stop()
        self.window._preview_timer.stop()
        if isValid(self.window.clock):
            self.window.clock.pause()
        widgets = [*self.window._workspace_widgets.values(), self.window.runs_tab,
                   self.window.chrome.bar, self.page.save_button, self.page.continue_button,
                   self.page.apply_workflow_button]
        for widget in widgets:
            if isValid(widget):
                widget.setEnabled(False)
        for action in (*self._workspace_actions, self.window.export_action,
                       self.window.export_shared_video_action):
            if not any(saved is action for saved, _ in self._quarantined_actions):
                self._quarantined_actions.append((action, action.isEnabled()))
            action.setEnabled(False)
        if isValid(self.page):
            self.window.tabs.setCurrentWidget(self.page)
            self.page.set_active_session(None, [], dirty=False, warnings=self.warnings)
        self.window.statusBar().showMessage(warning)
        loading_event("Partial session installation quarantined")

    def _clear_installation_failure(self):
        """Only call after replacing the quarantined tree with a usable one."""
        if not self._installation_failure:
            return
        self._installation_failure = None
        for action, enabled in self._quarantined_actions:
            action.setEnabled(enabled)
        self._quarantined_actions.clear()
        if not self._loading:
            self.window._session_restoring = False

    def _prepare_open(self, session_id, revision):
        """Worker-only decode and verification; never accesses widgets."""
        from cervical_imu_lab.persistence.session_store import MAX_LEGACY_PAYLOAD_BYTES, _read_json
        from cervical_imu_lab.persistence.verified_files import VerifiedSnapshotLease, register_snapshot
        from .session_load_io import load_checkpoint

        head_record = self.store.get_record(session_id)
        _, directory, record, manifest = loading_call(
            "Read and verify session snapshot files", self.store.load_snapshot,
            session_id, revision, include_manifest=True
        )
        lease = VerifiedSnapshotLease.capture(
            directory, expected_manifest=manifest, checkpoint=load_checkpoint
        )
        try:
            register_snapshot(lease)
            # All following decode and deferred reads refer to our held copy,
            # never a path which another process can replace after preflight.
            payload = _read_json(lease.root / "payload.json", max_bytes=MAX_LEGACY_PAYLOAD_BYTES)
            result = self._prepare_owned_snapshot(
                session_id, revision, head_record, payload, lease.root, record, snapshot_lease=lease
            )
            # The lease is a private copy of one snapshot, not its owning
            # library directory. Retain that explicit owner for recovery reads.
            result[-1].recovery_snapshot_root = directory
            if not result[-1].metadata_only:
                from cervical_imu_lab.persistence.methods_recovery import load_recovered_results

                result[-1].comparisons.update(load_recovered_results(
                    directory, result[-1].comparisons, load_checkpoint))
            result[-1].snapshot_lease = lease
            return result
        except BaseException:
            lease.close()
            raise

    def _prepare_owned_snapshot(self, session_id, revision, head_record, payload, directory, record,
                                *, snapshot_lease=None):
        from .session_bindings import PreparedWorkspace, preflight_workspace

        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported session version; the current experiment was not changed.")
        prepared = PreparedWorkspace(snapshot_lease=snapshot_lease)
        indexed = (not payload.get("settings_only") and str(payload.get("result_graph", "")).lower().endswith(".json"))
        if indexed:
            from .deferred_workspace import metadata_preflight
            verification = ("deep" if record.get("imported_from_session_id")
                            and not record.get("imported_runs_deep_verified") else "fast")
            metadata_preflight(payload, directory, prepared, verification=verification)
            loading_event("Saved RUN loading policy", mode=verification,
                          scientific_identity_recomputation=verification == "deep")
        else:
            loading_event("Legacy eager session compatibility path", reason="Session has no indexed RUN catalogue")
            preflight_workspace(payload, directory, prepared=prepared)
        loading_event(
            "Prepared session inventory",
            retained_run_count=len((prepared.graph or {}).get("runs", {})),
            comparison_bundle_count=len(prepared.comparisons),
            snapshot_file_count=len(prepared.files),
            snapshot_bytes=sum((directory / relative).stat().st_size for relative in prepared.files),
        )
        restored_workflow = upgrade_workflow(
            payload.get("workflow") or create_workflow(record["template"], payload.get("template_required"))
        )
        evaluate_workflow(restored_workflow, {})
        if self.store.get_record(session_id)["revision"] != head_record["revision"]:
            raise SessionConflictError("Session changed while opening; retry. Current work was not replaced.")
        generation_counter = payload.get("generation_counter", 0)
        if revision is not None and revision != head_record["revision"]:
            head_payload, _, _ = self.store.load_snapshot(session_id)
            generation_counter = max(generation_counter, head_payload.get("generation_counter", 0))
        if type(generation_counter) is not int or generation_counter < 0:
            raise ValueError("Invalid saved generation counter")
        if prepared.graph is not None and prepared.metadata_only:
            generation_counter = max(generation_counter, max(
                (entry.generation_id for entry in prepared.graph["runs"].values()), default=0))
        if prepared.graph is not None and not prepared.metadata_only:
            from cervical_imu_lab.services.session_verification import prewarm_run_results

            graph, domain = prepared.graph, prepared.domain or {}
            generation_counter = max(
                generation_counter,
                max((entry.generation_id for entry in graph["runs"].values()), default=0),
            )
            analysis = domain.get("consolidated_views", {}).get("analysis", {})
            ids = {graph.get("current_id")}
            ids.add(analysis.get("selected_run_id"))
            current = graph["runs"].get(graph.get("current_id"))
            trial = current.diagnostics.get("active_trial") if current is not None else None
            for review in domain.get("calibration_reviews", {}).get("reviews", []):
                if trial is not None and review.get("scope", {}).get("trial_id") == trial:
                    ids.add((review.get("acceptance") or {}).get("result_id"))
            prewarm_run_results(graph["runs"][key] for key in sorted(ids - {None}) if key in graph["runs"])
        prepared.verify_files()
        if self.store.get_record(session_id)["revision"] != head_record["revision"]:
            raise SessionConflictError("Session changed during preparation; current work was not replaced.")
        return head_record, payload, directory, record, restored_workflow, generation_counter, prepared

    def _open_prepared(self, session_id, *, startup, revision, io, transaction):
        from .session_bindings import restore_workspace

        head_record, payload, directory, record, restored_workflow, generation_counter, prepared = io.run(
            "Read, decode and verify saved session", self._prepare_open, session_id, revision,
            discard_result=lambda result: result[-1].snapshot_lease.close(),
        )
        self._snapshot_lease = prepared.snapshot_lease
        journal_additions, journal_warning = [], ""
        if revision is None:
            try:
                known = {entry.get("receipt_id") for entry in payload.get("exports", [])}
                journal_additions = [entry for entry in io.run(
                    "Read export receipt journal", self.store.load_export_receipts, session_id)
                    if entry["receipt_id"] not in known]
            except (SessionStoreError, OSError) as exc:
                journal_warning = f"Additional export receipts could not be loaded: {exc}"
        # Preparation verified a private snapshot, but another writer may have
        # advanced CURRENT while its result was queued for the GUI thread.
        # Own the candidate lease before checking so rollback always releases it.
        io.checkpoint()
        if self.store.get_record(session_id)["revision"] != head_record["revision"]:
            raise SessionConflictError("Session changed after preparation; current work was not replaced.")
        io.begin_install(cancellable=True)
        self._install_started = True
        self.window._session_restoring = True
        try:
            loading_call("Stage candidate workspace tabs", transaction.stage)
            self.record = head_record
            self.workflow = restored_workflow
            self.exports = copy.deepcopy(payload.get("exports", []))
            self.exports.extend(journal_additions)
            self.attempts = copy.deepcopy(payload.get("attempts", []))
            self._snapshot_dir = directory
            with blocked_tree(self.window.centralWidget()):
                self.warnings = restore_workspace(
                    self.window, payload, directory, prepared=prepared, replay_comparisons=False
                )
            if journal_warning:
                self.warnings.append(journal_warning)
            from .legacy_review_migration import migrate_legacy_methods_review, migrate_legacy_reviews

            if not prepared.metadata_only:
                self.warnings.extend(migrate_legacy_reviews(self.window, self.workflow, payload))
                self.warnings.extend(migrate_legacy_methods_review(self.window, self.workflow, payload))
            retained = [*self.window._session_all_runs.values(), self.window.current_result]
            generation_counter = max(
                [generation_counter, *[result.generation_id for result in retained if result is not None]]
            )
            self.window.jobs.restore_generation(generation_counter)
            self.window.clock.pause()
            self.window._preview_timer.stop()
            self.window.tabs.setCurrentWidget(self.page)
            self._baseline = loading_call("Capture restored session signature", self.signature)
            self.dirty = bool(journal_additions) or (
                revision is not None and revision != head_record["revision"])
            recovery = self.store.load_recovery(session_id)
            if recovery:
                self.warnings.append(
                    "A newer unsaved settings draft is available; use Restore draft in File."
                )
        finally:
            # The outer open() owns this guard through final facts collection.
            # Worker verification pumps the event loop: queued callbacks must
            # not autosave or refresh a partially installed workspace.
            self.window._session_restoring = True
        loading_call("Refresh restored workflow facts", self.refresh)
        loading_call("Apply final restored UI scale", self.window.interface_scale.apply, force=True)
        io.checkpoint()
        if self.store.get_record(session_id)["revision"] != head_record["revision"]:
            raise SessionConflictError("Session changed during installation; current work was not replaced.")
        io.checkpoint()
        io.begin_commit()
        self._clear_installation_failure()
        transaction.commit()
        if not record["archived"] and not record["trashed"]:
            try:
                io.run("Remember opened session", self.store.set_last_saved_session, session_id)
            except Exception as exc:
                self.warnings.append(f"Session opened; remembering it for next startup failed: {exc}")
        return True

    def mark_complete(self, key):
        if self.busy():
            raise ValueError("Wait for the active calculation to finish before marking a step complete.")
        before = copy.deepcopy(self.workflow)
        self.dirty = True
        complete_step(self.workflow, key, self.facts(verify_files=True))
        try:
            if not self.save():
                self.workflow = before
        except Exception:
            self.workflow = before
            raise
        self.refresh()

    def mark_complete_group(self, keys):
        """One visible tab review; retain every existing evidence gate atomically."""
        if not keys:
            return
        if len(keys) == 1:
            return self.mark_complete(keys[0])
        if self.busy():
            raise ValueError("Wait for the active calculation before marking this tab complete.")
        before = copy.deepcopy(self.workflow)
        try:
            facts = self.facts(verify_files=True)
            for key in keys:
                complete_step(self.workflow, key, facts)
            self.dirty = True
            if not self.save():
                self.workflow = before
        except Exception:
            self.workflow = before
            raise
        self.refresh()

    def change_workflow(self, ids):
        set_required(self.workflow, ids)
        self.dirty = True
        self.refresh()

    def navigate(self, key):
        if key in {"stage_k", "stage14", "validation", "publication", "publications2"}:
            self.window.tabs.setCurrentWidget(self.page)
            self.window.statusBar().showMessage("This workspace was retired; its saved history and artifacts are preserved.")
            return
        self.window.navigate_view(key)

    def browse_results(self):
        from .session_result_browser import show_saved_results

        self._result_browser = show_saved_results(self.window)

    def keep_preview(self):
        from cervical_imu_lab.services import RunMode

        result = self.window.current_result
        if result is None or result.mode is not RunMode.PREVIEW:
            raise ValueError("Display a preview first. Committed runs are already retained automatically.")
        self.window._session_all_runs[result.run_id] = result
        self.window._session_kept_preview_ids.add(result.run_id)
        self.dirty = True
        return self.save()

    def result_available(self, *_args):
        if self.window._session_restoring:
            return
        self.dirty = True
        self._change_serial += 1
        from cervical_imu_lab.services import RunMode, RunResult

        if _args and isinstance(_args[0], RunResult):
            result = _args[0]
            if result.mode is RunMode.PREVIEW:
                self.preview_save_timer.start()
                return
            self.window._session_all_runs[result.run_id] = result
        self.preview_save_timer.stop()
        if not self._pending_auto:
            self._pending_auto = True
            epoch = self._epoch
            QTimer.singleShot(0, lambda: self._save_completed() if epoch == self._epoch else None)

    def changed(self, *_args):
        if not self.window._session_restoring:
            self.dirty = True
            self._change_serial += 1

    def comparison_available(self, result):
        if not self.window._session_restoring:
            from cervical_imu_lab.services.comparison_registry import register_execution

            from .methods_session import refresh_methods_catalogue

            register_execution(self.window._session_comparison_results, result)
            refresh_methods_catalogue(self.window)
            self.result_available(result)

    def _save_completed(self):
        self._pending_auto = False
        if self._closed or self.window._session_restoring:
            return
        if self._saving:
            self._save_again = True
            return
        if self.busy():
            self._pending_auto = True
            epoch = self._epoch
            QTimer.singleShot(250, lambda: self._save_completed() if epoch == self._epoch else None)
            return
        if self.record is None:
            self.record = self.store.create_session("Recovered experiment", "combined")
        try:
            self.save()
        except Exception as exc:
            self.dirty = True
            warning = f"Completed result is still in memory; automatic save failed: {exc}"
            if warning not in self.warnings:
                self.warnings.append(warning)
            self.window.statusBar().showMessage(warning)
            self.refresh()

    def record_attempt(self, status, generation, detail=""):
        if not self.window._session_restoring:
            self.attempts.append(
                {
                    "status": status,
                    "generation": generation,
                    "detail": detail,
                    "at": datetime.now(UTC).isoformat(),
                }
            )
            self.dirty = True

    def record_export(self, receipt):
        if self._installation_failure or self.window._session_restoring:
            return
        from cervical_imu_lab.services.generated_figure_artifact import GeneratedExportReceipt

        if isinstance(receipt, GeneratedExportReceipt):
            if receipt.session_id and (not self.record or receipt.session_id != self.record["session_id"]):
                return  # Its durable receipt belongs to the session active when export began.
            self.exports.append(receipt.ledger_entry())
            if receipt.journal_saved:
                self.changed()  # Durable receipt now; include it in the next ordinary session snapshot.
            else:
                self.result_available()  # Preserve legacy recovery if no receipt journal was available.
            return
        files = getattr(receipt, "files", ())
        directory = Path(getattr(receipt, "directory", "."))
        paths = [Path(p) if Path(p).is_absolute() else directory / p for p in files]
        hashes = {}
        for path in paths:
            with path.open("rb") as stream:
                hashes[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
        self.exports.append(
            {
                "at": datetime.now(UTC).isoformat(),
                "run_id": str(getattr(receipt, "run_id", "")),
                "specification_sha256": getattr(receipt, "specification_sha256", None),
                "mode": str(getattr(getattr(receipt, "mode", None), "value", "")),
                "kind": type(receipt).__name__,
                "file_hashes": hashes,
                "files": [str(p) for p in paths],
            }
        )
        self.result_available()

    def save_recovery(self):
        if self.record and self.dirty and not self._saving and not self.window._session_restoring:
            try:
                self.store.save_recovery(
                    self.record["session_id"],
                    {
                        "settings": self.settings(),
                        "calibration_reviews": self.window.calibration_tab.capture_reviews(),
                        "consolidated_views": self._consolidated_state(include_evidence=False),
                    },
                )
            except Exception as exc:
                self.window.statusBar().showMessage(f"Settings recovery draft could not be saved: {exc}")

    def restore_draft(self):
        if not self.record or self.busy():
            return False
        recovery = self.store.load_recovery(self.record["session_id"])
        if not recovery:
            raise ValueError("No unsaved settings draft is available for this session.")
        if recovery["base_revision"] != self.record["revision"]:
            raise ValueError("Recovery draft belongs to an older revision; it was not applied.")
        self.window._session_restoring = True
        try:
            payload = recovery["payload"]
            from .retired_workspace import active_controls
            retired = getattr(self.window, "_retired_workspace", None)
            if retired is not None:
                retired.retain_draft(payload)
            with blocked_tree(self.window.centralWidget()):
                for key, settings in payload["settings"].items():
                    if key not in TAB_ATTRIBUTES and key not in {"_consolidated_controls", "_processing_video_segments"}:
                        continue  # Retired settings remain in historical storage; no widget is reconstructed.
                    if key == "_processing_video_segments":
                        continue  # Restore after Active trial and the legacy controls below.
                    elif key == "_consolidated_controls":
                        for name, widget in (
                            ("data_qc", self.window.data_qc_workspace),
                            ("methods", self.window.methods_workspace),
                        ):
                            self.warnings.extend(restore_controls(widget, active_controls(settings.get(name, {}), name)))
                    else:
                        self.warnings.extend(
                            restore_controls(getattr(self.window, TAB_ATTRIBUTES[key]), active_controls(settings, key))
                        )
                self.window.algorithm_tab.video.restore_segments(
                    payload["settings"].get("_processing_video_segments"),
                    self.window.algorithm_tab.active_trial_id(),
                )
                self.window.algorithm_tab._refresh_trial_display()
                if "calibration_reviews" in payload:
                    self.window.calibration_tab.restore_reviews(payload["calibration_reviews"])
                    self.window._sync_calibration_scope(restoring=True)
                views = payload.get("consolidated_views", {})
                if "analysis" in views:
                    self.window.analysis_workspace.restore_state(
                        views["analysis"], self.window.analysis_workspace._runs
                    )
                if "methods_study" in views:
                    from .methods_session import restore_methods_view

                    restore_methods_view(self.window, views["methods_study"])
                self.window.runs_tab._plot_sensitivity()
                self.window.methods_workspace.refresh_saved_comparison()
            self.window._preview_timer.stop()
        finally:
            self.window._session_restoring = False
        self.dirty = True
        self.refresh()

    def rename(self, session_id):
        record = self.store.get_record(session_id)
        name, accepted = QInputDialog.getText(self.window, "Rename session", "Name:", text=record["name"])
        if accepted and name.strip():
            result = self.store.rename(session_id, name.strip())
            if self.record and self.record["session_id"] == session_id:
                # A metadata-only rename cannot acknowledge unseen numerical revisions.
                self.record = {**result, "revision": self.record["revision"]}
            self.refresh()

    def duplicate(self, session_id):
        if self.record and session_id == self.record["session_id"] and not self.save():
            return False
        result = self.store.duplicate(session_id)
        self.refresh()
        return result

    def template(self, session_id):
        if self.record and session_id == self.record["session_id"] and not self.save():
            return False
        result = self.store.duplicate(session_id, template_only=True)
        self.refresh()
        return result

    def show_history(self, session_id):
        self.page.set_history(self.store.history(session_id))

    def restore_revision(self, session_id, revision):
        if self.open(session_id, revision=revision):
            # Restore creates a new head, never rewrites or removes old history.
            return self.save()
        return False

    def _managed(self, session_id, action):
        active = self.record and self.record["session_id"] == session_id
        if active and not self.can_leave():
            return False
        result = action(session_id)
        if active:
            self.window._reset_session_workspace()
            self.record = None
            self.workflow = create_workflow()
            self.exports, self.attempts, self.warnings = [], [], []
            self._snapshot_dir = None
            self.dirty = False
            self._baseline = self.signature()
        self.refresh()
        return result

    def archive(self, session_id):
        return self._managed(session_id, self.store.archive)

    def trash(self, session_id):
        answer = QMessageBox.question(
            self.window,
            "Move session to Trash?",
            "This is recoverable. Original recordings and model files are not deleted.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            return self._managed(session_id, self.store.trash)
        return False

    def restore(self, session_id):
        self.store.restore(session_id)
        self.refresh()

    def export_session(self, session_id):
        if self.record and session_id == self.record["session_id"] and not self.save():
            return False
        path, _ = QFileDialog.getSaveFileName(
            self.window, "Export saved session", "experiment.zip", "Session (*.zip)"
        )
        if path:
            self.store.export_session(session_id, path)

    def import_session(self):
        path, _ = QFileDialog.getOpenFileName(self.window, "Import saved session", "", "Session (*.zip)")
        if path:
            from .session_load_io import SessionLoadIO

            if self.busy():
                raise ValueError("Wait for active work to finish before importing a session.")
            self._loading = True
            try:
                with SessionLoadIO(self.window) as io:
                    record = io.run("Import and deeply verify saved RUNs", self.store.import_session,
                                    path, checkpoint=io.checkpoint)
            finally:
                self._loading = False
            self.refresh()
            return record

    def deep_verify_saved_runs(self):
        """Audit the last saved revision, without replacing live state or approving it."""
        from cervical_imu_lab.persistence.session_history import deep_verify_saved_history

        from .session_bindings import _owned
        from .session_load_io import SessionLoadIO

        if not self.record or self.busy():
            raise ValueError("Open a session and wait for active work to finish first.")
        session_id = self.record["session_id"]
        revision = self.record["revision"]
        self._loading = True
        try:
            with SessionLoadIO(self.window) as io:
                def audit():
                    payload, directory, _ = self.store.load_snapshot(session_id, revision=revision)
                    io.checkpoint()
                    graph = payload.get("result_graph")
                    if not graph:
                        return 0
                    return deep_verify_saved_history(_owned(directory, graph), checkpoint=io.checkpoint)

                count = io.run("Deep verification: fresh saved RUN identities", audit)
            QMessageBox.information(
                self.window, "Deep verification complete",
                f"Saved revision {revision}: {count} RUN(s) checked.\n"
                "File integrity and saved RUN scientific identities passed.\n"
                "Unsaved edits were not audited. Scientific approval is unchanged.",
            )
        finally:
            self._loading = False

    def locate_missing(self, session_id):
        if not self.record or session_id != self.record["session_id"]:
            raise ValueError("Open the session first, then locate its missing source.")
        from .session_video import relocate_video

        payload, directory, _ = self.store.load_snapshot(session_id)
        # The source must be byte-identical: never attach saved annotations to a different recording.
        path, _ = QFileDialog.getOpenFileName(self.window, "Locate original video (identity will be checked)")
        if not path:
            return False
        video = payload.get("video", payload.get("domain", {}).get("video"))
        if video is None:
            raise ValueError("This session has no saved video source to relocate.")
        self.window._session_restoring = True
        try:
            warnings = relocate_video(self.window.video_tracking_tab, video, directory, Path(path))
        finally:
            self.window._session_restoring = False
        self.warnings = warnings
        self.dirty = True
        self.refresh()
        return not warnings
