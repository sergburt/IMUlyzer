"""Read-only session inspection when the real numerical adapter cannot start.

No demo replacement, active scientific workflow, or worker is instantiated.
Stored review decisions are historical information, not revalidated evidence.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.persistence.comparison_bundle import load_comparison_bundle
from cervical_imu_lab.persistence.session_history import load_session_graph
from cervical_imu_lab.persistence.session_store import SessionStore
from cervical_imu_lab.services.session_workflow import WORKFLOW_STEPS

from .session_bindings import _owned, preflight_workspace
from .session_preferences import selected_session_root
from .session_result_browser import SavedResultsDialog
from .session_video import load_video_results
from .sessions_tab import SessionsTab


class _ReadOnlySessionsTab(SessionsTab):
    def restrict_actions(self):
        # Reading a trashed revision does not restore or otherwise mutate it.
        self._selection_buttons["open"].setEnabled(bool(self._selected_id()))
        for key, button in self._selection_buttons.items():
            if key not in {"open", "history", "export"}:
                button.setEnabled(False)
                button.setToolTip("Unavailable in read-only source-recovery mode")
        for name in (
            "new_button",
            "import_button",
            "save_button",
            "continue_button",
            "template_combo",
            "workflow_group",
            "apply_workflow_button",
        ):
            getattr(self, name).setEnabled(False)
        self.restore_revision_button.setText("View revision (read-only)")

    def _selection_changed(self, *args):
        super()._selection_changed(*args)
        self.restrict_actions()

    def set_active_session(self, *args, **kwargs):
        super().set_active_session(*args, **kwargs)
        self.restrict_actions()


class SessionRecoveryWindow(QMainWindow):
    """Saved numerical results stay available without a workbook, CSV or movie."""

    def __init__(self, repo_root, error, session_root=None):
        super().__init__()
        self.repo_root = Path(repo_root)
        self.store = SessionStore(selected_session_root(session_root))
        self.record = None
        self.payload = None
        self.current_result = None
        self._session_all_runs = {}
        self._session_comparison_results = {}
        self.video_tracking_tab = SimpleNamespace(_session_detached_tracking={})
        self.imu_comparison_tab = SimpleNamespace(_result=None)
        self._result_dialogs = []
        self.setWindowTitle("Cervical IMU Lab · Saved-session recovery (read-only)")
        self.resize(1400, 900)
        root = QWidget()
        layout = QVBoxLayout(root)
        self.banner = QLabel(
            "SOURCE UNAVAILABLE · READ-ONLY RECOVERY\n"
            "Saved arrays and settings can be inspected and exported. No algorithms can run, "
            "no reviews can be completed, and saved scientific gates are not revalidated.\n"
            f"Adapter initialization error: {error}"
        )
        self.banner.setTextFormat(Qt.TextFormat.PlainText)
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet("background:#FFF2CC;color:#6B4700;padding:12px;font-weight:600;")
        layout.addWidget(self.banner)
        self.diagnostic_label = QLabel()
        self.diagnostic_label.setTextFormat(Qt.TextFormat.PlainText)
        self.diagnostic_label.setWordWrap(True)
        layout.addWidget(self.diagnostic_label)
        splitter = QSplitter(Qt.Orientation.Vertical)
        self.page = _ReadOnlySessionsTab()
        splitter.addWidget(self.page)
        self.settings_view = QPlainTextEdit()
        self.settings_view.setReadOnly(True)
        self.settings_view.setPlaceholderText("Open a saved session to inspect its settings and provenance.")
        self.settings_view.setAccessibleName("Read-only saved settings and provenance")
        splitter.addWidget(self.settings_view)
        splitter.setSizes([650, 220])
        layout.addWidget(splitter, 1)
        actions = QHBoxLayout()
        self.browse_button = QPushButton("Inspect saved numerical results…")
        self.browse_button.setEnabled(False)
        self.browse_button.clicked.connect(self.browse_results)
        actions.addWidget(self.browse_button)
        self.refresh_button = QPushButton("Refresh saved-session list")
        self.refresh_button.clicked.connect(self.refresh)
        actions.addWidget(self.refresh_button)
        actions.addStretch()
        close = QPushButton("Close recovery viewer")
        close.clicked.connect(self.close)
        actions.addWidget(close)
        layout.addLayout(actions)
        self.setCentralWidget(root)
        self.page.openRequested.connect(lambda identity: self.guarded(self.open_session, identity))
        self.page.historyRequested.connect(lambda identity: self.guarded(self.show_history, identity))
        self.page.restoreRevisionRequested.connect(
            lambda identity, revision: self.guarded(self.open_session, identity, revision)
        )
        self.page.exportRequested.connect(lambda identity: self.guarded(self.export_dialog, identity))
        self.refresh()
        last = self.store.last_saved_session_id()
        if last is not None:
            self.guarded(self.open_session, last)

    def guarded(self, callback, *args):
        try:
            return callback(*args)
        except Exception as exc:
            self.statusBar().showMessage(f"Saved session could not be opened: {exc}")
            self.page.warning_label.setText(
                f"Read-only recovery error: {exc}\nStored files were not changed."
            )
            self.page.warning_label.show()
            return False

    def refresh(self):
        diagnostics = self.store.library_diagnostics()
        self.diagnostic_label.setText(
            "\n".join(
                f"Saved-library issue (files retained): {row['path']} — {row['error']}"
                for row in diagnostics[:8]
            )
        )
        self.diagnostic_label.setVisible(bool(diagnostics))
        self.page.set_sessions(
            self.store.list_sessions(include_archived=True, include_trash=True),
            self.record["session_id"] if self.record else None,
        )
        self.page.restrict_actions()

    def open_session(self, session_id, revision=None):
        payload, directory, record = self.store.load_snapshot(session_id, revision)
        preflight_workspace(payload, directory)
        # Fully decode new data before replacing the currently browsable inventory.
        graph = (
            {}
            if payload.get("settings_only")
            else load_session_graph(_owned(directory, payload["result_graph"]))
        )
        comparisons = {
            row["id"]: load_comparison_bundle(_owned(directory, row["artifact"]))
            for row in payload.get("comparisons", [])
        }
        video = {} if payload.get("settings_only") else load_video_results(payload["video"], directory)
        self.current_result = graph.get("runs", {}).get(graph.get("current_id"))
        from cervical_imu_lab.persistence.session_history import RunHistoryCatalogue

        runs = graph.get("runs", {})
        self._session_run_catalogue = runs if isinstance(runs, RunHistoryCatalogue) else None
        self._session_all_runs = ({} if self._session_run_catalogue is not None else runs)
        self._session_comparison_results = comparisons
        self.imu_comparison_tab = SimpleNamespace(
            _result=comparisons.get(payload.get("domain", {}).get("comparison_current_id"))
        )
        self.video_tracking_tab = SimpleNamespace(_session_detached_tracking=video)
        self.record, self.payload = record, payload
        steps = []
        saved_steps = payload.get("workflow", {}).get("steps", {})
        for key, state in saved_steps.items():
            steps.append(
                {
                    "key": key,
                    "title": WORKFLOW_STEPS.get(key, {}).get("title", key),
                    "required": state.get("required", False),
                    "status": "unverified",
                    "detail": f"Historical saved state: {state.get('status', 'not_started')} · "
                    "source unavailable; not revalidated",
                }
            )
        self.page.set_active_session(
            record,
            steps,
            warnings=["READ-ONLY: every saved step is historical and UNVERIFIED in this recovery viewer."],
        )
        required = [state for state in saved_steps.values() if state.get("required")]
        completed = sum(state.get("status") == "complete" for state in required)
        self.page.progress_bar.setValue(round(100 * completed / len(required)) if required else 0)
        self.page.progress_bar.setFormat(
            f"Historical only: {completed}/{len(required)} saved reviews · UNVERIFIED"
        )
        self.page.saved_label.setText(
            f"Saved revision {record['revision']} · {record['updated_at']} · READ-ONLY"
        )
        self.settings_view.setPlainText(
            json.dumps(
                {
                    "session": record,
                    "settings": payload.get("settings", {}),
                    "domain": payload.get("domain", {}),
                    "saved_workflow": payload.get("workflow", {}),
                    "note": "Historical provenance only; source references are not current verification.",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        self.browse_button.setEnabled(bool(
            self._session_all_runs or self._session_run_catalogue or comparisons or video))
        self.refresh()
        self.statusBar().showMessage(f"Inspecting {record['name']} revision {record['revision']} · read-only")
        return True

    def show_history(self, session_id):
        self.page.set_history(self.store.history(session_id))
        self.page.restrict_actions()

    def browse_results(self):
        dialog = SavedResultsDialog(self)
        self._result_dialogs.append(dialog)
        dialog.show()
        return dialog

    def export_session(self, session_id, destination):
        result = self.store.export_session(session_id, destination)
        self.statusBar().showMessage(f"Exported latest saved revision with retained results to {result}")
        return result

    def export_dialog(self, session_id):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export saved session", str(self.repo_root / "session.zip"), "Session archive (*.zip)"
        )
        return self.export_session(session_id, path) if path else False


def run_session_recovery(repo_root, error) -> int:
    app = QApplication.instance() or QApplication([])
    window = SessionRecoveryWindow(repo_root, error)
    window.show()
    return app.exec()
