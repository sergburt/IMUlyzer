"""Presentation-only session home and per-tab completion controls.

Storage, dialogs, completion guards, and navigation belong to the workbench
controller.  No widget in this module reads or changes experiment files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

STATUS_LABELS = {
    "not_started": "○ Not started",
    "deferred": "○ Not loaded",
    "in_progress": "◐ In progress",
    "awaiting_review": "◐ Awaiting review",
    "complete": "✓ Complete",
    "needs_update": "↻ Needs update",
    "blocked": "! Blocked",
    "not_required": "— Not required",
}
WORKFLOW_TEMPLATES = (
    ("IMU analysis", "imu"),
    ("Video tracking", "video"),
    ("Combined IMU / video", "combined"),
    ("All available workflows", "full"),
    ("Custom workflow", "custom"),
)


def _field(record: Any, key: str, default: Any = "") -> Any:
    return record.get(key, default) if isinstance(record, Mapping) else getattr(record, key, default)


def _record_id(record: Any) -> str:
    return str(_field(record, "session_id", _field(record, "id", "")))


def _state_label(status: Any) -> str:
    text = str(getattr(status, "value", status))
    return STATUS_LABELS.get(text, text.replace("_", " ").capitalize())


class StepStatusBar(QFrame):
    """Compact saved-work/review status, inserted into an existing tab layout."""

    saveRequested = Signal()
    completeRequested = Signal()
    backRequested = Signal()
    nextRequested = Signal()

    def __init__(self, parent: QWidget | None = None, *, compact: bool = False) -> None:
        super().__init__(parent)
        self.setObjectName("sessionStepStatusBar")
        self.setProperty("card", True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        self.status_label = QLabel("No active session")
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.status_label, 1)
        actions = QHBoxLayout()
        self.save_button = QPushButton("Save session")
        self.complete_button = QPushButton("Save && mark complete")
        self.back_button = QPushButton("Back to Sessions")
        self.next_button = QPushButton("Next")
        self.next_button.setToolTip("Go to the next main tab without saving, completing or computing.")
        self.save_button.setToolTip("Save all tabs without declaring this step complete (Ctrl+S).")
        self.complete_button.setToolTip(
            "Save and record review only if the step's requirements are satisfied."
        )
        for button, signal in (
            (self.save_button, self.saveRequested),
            (self.complete_button, self.completeRequested),
            (self.back_button, self.backRequested),
            (self.next_button, self.nextRequested),
        ):
            actions.addWidget(button)
            button.clicked.connect(signal.emit)
        layout.addLayout(actions)
        self._compact = compact
        self._elide_timer = QTimer(self)
        self._elide_timer.setSingleShot(True)
        self._elide_timer.timeout.connect(self._elide_status)
        self.next_button.setVisible(compact)
        if compact:
            self.setProperty("card", False)
            self.setObjectName("globalSessionStatus")
            layout.setContentsMargins(2, 0, 2, 0)
            layout.setSpacing(5)
            actions.setSpacing(5)
            self.status_label.setWordWrap(False)
            self.status_label.setMinimumWidth(0)
            self.status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.status_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            for button in (self.save_button, self.complete_button, self.back_button, self.next_button):
                # These extents come from the scaled stylesheet, not a second
                # multiplication of QWidget's style-derived minimum height.
                button.setProperty("dynamicLayoutSize", True)
                actions.setAlignment(button, Qt.AlignmentFlag.AlignVCenter)
            self.setStyleSheet(
                "QFrame#globalSessionStatus, QFrame#globalSessionStatus QLabel, "
                "QFrame#globalSessionStatus QPushButton { font-size: 10pt; } "
                "QFrame#globalSessionStatus { min-height: 26px; } "
                "QPushButton { padding: 0px 8px; min-height: 20px; }"
            )
        self.set_state("", "", "not_started")

    def set_state(
        self,
        session_name: str,
        step_title: str,
        status: str,
        dirty: bool = False,
        detail: str = "",
    ) -> None:
        saved = "Unsaved changes" if dirty else "All changes saved"
        self.status_label.setText(
            f"Session: {session_name}  ·  {step_title}  ·  {_state_label(status)}  ·  {saved}"
            if session_name
            else "No active session — create or open one in Sessions."
        )
        self.status_label.setToolTip(self.status_label.text() + "\n" + detail if self._compact else detail)
        self._status_text = self.status_label.text()
        if self._compact:
            self._elide_status()
        self.save_button.setEnabled(bool(session_name))
        self.complete_button.setEnabled(bool(session_name) and status != "not_required")

    def _elide_status(self):
        self.status_label.setText(self.status_label.fontMetrics().elidedText(
            self._status_text, Qt.TextElideMode.ElideRight, max(0, self.status_label.width())
        ))

    def sizeHint(self):  # noqa: N802
        size = super().sizeHint()
        return QSize(getattr(self, "chrome_width", size.width()), size.height())

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        if getattr(self, "_compact", False):
            self._elide_timer.start(0)


class SessionsTab(QWidget):
    """Sessions front page. All user actions are requests to its controller."""

    newRequested = Signal(str)
    openRequested = Signal(str)
    renameRequested = Signal(str)
    duplicateRequested = Signal(str)
    saveRequested = Signal()
    templateRequested = Signal(str)
    historyRequested = Signal(str)
    restoreRevisionRequested = Signal(str, int)
    archiveRequested = Signal(str)
    trashRequested = Signal(str)
    restoreRequested = Signal(str)
    importRequested = Signal()
    exportRequested = Signal(str)
    locateMissingRequested = Signal(str)
    continueStepRequested = Signal(str)
    stepNavigationRequested = Signal(str)
    workflowChanged = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._records: list[Any] = []
        self._active_id = ""
        self._steps: list[Any] = []
        self._history_session_id = ""
        self._updating = False
        self._workflow_draft = False
        self._workflow_session_id = ""
        # Display-only timestamps/dismissals, never saved warnings or evidence.
        self._session_logs: dict[str, dict[str, str | None]] = {}
        outer = QVBoxLayout(self)
        self.views = QTabWidget()
        self.views.setObjectName("sessionsViews")
        outer.addWidget(self.views, 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.views.addTab(scroll, "Overview")
        body = QWidget()
        scroll.setWidget(body)
        layout = QVBoxLayout(body)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, 1)
        left = QWidget()
        left.setMinimumWidth(250)
        sidebar = QVBoxLayout(left)
        sidebar.setContentsMargins(0, 0, 8, 0)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Find a session…")
        self.search_edit.setAccessibleName("Find a session")
        sidebar.addWidget(self.search_edit)
        self.filter_combo = QComboBox()
        for label, value in (
            ("Active sessions", "active"),
            ("Archived sessions", "archived"),
            ("Trash (recoverable)", "trash"),
            ("All sessions", "all"),
        ):
            self.filter_combo.addItem(label, value)
        sidebar.addWidget(self.filter_combo)
        self.session_list = QListWidget()
        self.session_list.setAccessibleName("Saved sessions")
        sidebar.addWidget(self.session_list, 1)
        self.template_combo = QComboBox()
        for label, value in WORKFLOW_TEMPLATES:
            self.template_combo.addItem(label, value)
        self.template_combo.setToolTip(
            "Workflow for a new session. Existing completion marks are not copied."
        )
        sidebar.addWidget(self.template_combo)
        actions = QGridLayout()
        self.new_button = QPushButton("New session")
        self.new_button.clicked.connect(
            lambda: self.newRequested.emit(str(self.template_combo.currentData()))
        )
        actions.addWidget(self.new_button, 0, 0)
        self.import_button = QPushButton("Import…")
        self.import_button.clicked.connect(self.importRequested.emit)
        actions.addWidget(self.import_button, 0, 1)
        self._selection_buttons: dict[str, QPushButton] = {}
        definitions = (
            ("open", "Open", self.openRequested, "Open the selected saved session."),
            ("rename", "Rename…", self.renameRequested, "Rename the selected session."),
            ("duplicate", "Duplicate…", self.duplicateRequested, "Create an independent session copy."),
            (
                "template",
                "Save as template…",
                self.templateRequested,
                "Reuse settings without results or completion marks.",
            ),
            ("history", "History", self.historyRequested, "View saved revisions for the selected session."),
            ("export", "Export…", self.exportRequested, "Export only the latest saved session revision, including its retained results."),
            (
                "archive",
                "Archive",
                self.archiveRequested,
                "Hide from the active list without deleting results.",
            ),
            (
                "trash",
                "Move to trash",
                self.trashRequested,
                "Recoverable removal; original recordings are never deleted.",
            ),
            ("restore", "Restore session", self.restoreRequested, "Restore an archived or trashed session."),
            (
                "locate",
                "Locate missing files…",
                self.locateMissingRequested,
                "Repair external file references without rerunning analyses.",
            ),
        )
        for index, (key, label, signal, tip) in enumerate(definitions):
            button = QPushButton(label)
            button.setToolTip(tip)
            button.clicked.connect(lambda checked=False, action=signal: self._emit_selected(action))
            self._selection_buttons[key] = button
            actions.addWidget(button, 1 + index // 2, index % 2)
        sidebar.addLayout(actions)
        splitter.addWidget(left)
        right = QWidget()
        panel = QVBoxLayout(right)
        panel.setContentsMargins(8, 0, 0, 0)
        self.active_label = QLabel("No active session")
        self.active_label.setWordWrap(True)
        self.active_label.setTextFormat(Qt.TextFormat.PlainText)
        panel.addWidget(self.active_label)
        self.saved_label = QLabel("Create or open a session to save experiment work.")
        self.saved_label.setWordWrap(True)
        self.saved_label.setTextFormat(Qt.TextFormat.PlainText)
        saved_row = QHBoxLayout()
        saved_row.addWidget(self.saved_label, 1)
        self.clear_log_button = QPushButton("Clear log")
        self.clear_log_button.setObjectName("clearSessionLog")
        self.clear_log_button.setProperty("dynamicLayoutSize", True)
        self.clear_log_button.setStyleSheet("padding: 0px 8px; min-height: 18px;")
        self.clear_log_button.setToolTip(
            "Clear displayed messages only. Keep Last saved, session data and saved diagnostics."
        )
        self.clear_log_button.clicked.connect(self.clear_log)
        saved_row.addWidget(self.clear_log_button, 0, Qt.AlignmentFlag.AlignTop)
        panel.addLayout(saved_row)
        self.warning_label = QLabel()
        self.warning_label.setWordWrap(True)
        self.warning_label.setTextFormat(Qt.TextFormat.PlainText)
        self.warning_label.setToolTip(
            "Timestamps are local time when each message first appeared in this app."
        )
        self.warning_label.hide()
        panel.addWidget(self.warning_label)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        panel.addWidget(self.progress_bar)
        self.steps_table = QTableWidget(0, 3)
        self.steps_table.setHorizontalHeaderLabels(
            ["Experiment step", "Status", "Saved evidence / next action"]
        )
        self.steps_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.steps_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.steps_table.verticalHeader().hide()
        self.steps_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.steps_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.steps_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.steps_table.setWordWrap(True)
        self._row_resize_timer = QTimer(self)
        self._row_resize_timer.setSingleShot(True)
        self._row_resize_timer.timeout.connect(self.steps_table.resizeRowsToContents)
        self.steps_table.horizontalHeader().sectionResized.connect(
            lambda *_args: self._row_resize_timer.start(0)
        )
        self.steps_table.setAccessibleName("Experiment workflow checklist")
        self.steps_table.setToolTip("Click a step, or select it and press Enter, to open its workbench tab.")
        panel.addWidget(self.steps_table, 1)
        row = QHBoxLayout()
        self.continue_button = QPushButton("Continue next step")
        self.continue_button.clicked.connect(self._continue_next)
        row.addWidget(self.continue_button, 1)
        self.save_button = QPushButton("Save session")
        self.save_button.clicked.connect(self.saveRequested.emit)
        self.save_button.setToolTip("Save all experiment settings and retained results (Ctrl+S).")
        row.addWidget(self.save_button, 1)
        panel.addLayout(row)
        self.workflow_group = QPushButton()
        self.workflow_group.setText("Required workflow steps")
        self.workflow_group.setAccessibleName("Required workflow steps dropdown")
        self.workflow_group.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.workflow_menu = QMenu(self.workflow_group)
        self.workflow_group.setMenu(self.workflow_menu)
        workflow_panel = QWidget()
        workflow_panel.setMinimumWidth(380)
        workflow_layout = QVBoxLayout(workflow_panel)
        workflow_layout.addWidget(QLabel("Select the steps required for this session:"))
        self.workflow_list = QListWidget()
        self.workflow_list.setMinimumHeight(240)
        self.workflow_list.setAccessibleName("Required workflow steps")
        self.workflow_list.itemChanged.connect(self._workflow_edited)
        workflow_layout.addWidget(self.workflow_list)
        self.apply_workflow_button = QPushButton("Apply required steps…")
        self.apply_workflow_button.setToolTip(
            "Change the checklist; the controller records the decision and applies completion guards."
        )
        workflow_layout.addWidget(self.apply_workflow_button)
        workflow_action = QWidgetAction(self.workflow_menu)
        workflow_action.setDefaultWidget(workflow_panel)
        self.workflow_menu.addAction(workflow_action)
        self.apply_workflow_button.clicked.connect(self._apply_workflow)
        tools_row = QHBoxLayout()
        tools_row.addWidget(self.workflow_group, 1)
        self.browse_results_button = QPushButton("Browse saved numerical results…")
        tools_row.addWidget(self.browse_results_button, 1)
        panel.addLayout(tools_row)
        history_row = QHBoxLayout()
        history_row.addWidget(QLabel("History"))
        self.history_combo = QComboBox()
        self.history_combo.setAccessibleName("Saved revisions")
        self.history_combo.setMinimumContentsLength(18)
        history_row.addWidget(self.history_combo, 1)
        self.restore_revision_button = QPushButton("Restore revision…")
        self.restore_revision_button.clicked.connect(self._restore_revision)
        self.restore_revision_button.setEnabled(False)
        history_row.addWidget(self.restore_revision_button)
        panel.addLayout(history_row)
        self.library_layout = QHBoxLayout()
        panel.addLayout(self.library_layout)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([290, 850])
        self.search_edit.textChanged.connect(self._refresh_list)
        self.filter_combo.currentIndexChanged.connect(self._refresh_list)
        self.session_list.currentItemChanged.connect(self._selection_changed)
        self.session_list.itemDoubleClicked.connect(lambda _item: self._emit_selected(self.openRequested))
        self.steps_table.cellClicked.connect(self._navigate_step)
        self.steps_table.cellActivated.connect(self._navigate_step)
        self.set_active_session(None, [])
        self._refresh_list()

    def _selected_id(self) -> str:
        item = self.session_list.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item else ""

    def install_runs_view(self, runs):
        self.views.insertTab(1, runs, "Runs && Results")

    def open_view(self, key):
        # History and library controls now live in Overview; keep older links valid.
        self.views.setCurrentIndex(1 if key == "runs" else 0)

    def _emit_selected(self, signal: Any) -> None:
        selected = self._selected_id()
        if selected:
            if signal == self.historyRequested:
                self._history_session_id = selected
            signal.emit(selected)

    def set_sessions(self, records: Sequence[Any], active_id: str | None = None) -> None:
        self._records = list(records)
        self._active_id = str(active_id or "")
        self._refresh_list()

    def _refresh_list(self, *_args: Any) -> None:
        selected = self._selected_id() or self._active_id
        blocker = QSignalBlocker(self.session_list)
        self.session_list.clear()
        query = self.search_edit.text().strip().casefold()
        category = self.filter_combo.currentData()
        for record in self._records:
            name = str(_field(record, "name", "Untitled session"))
            archived = bool(_field(record, "archived", False))
            trashed = bool(_field(record, "trashed", _field(record, "deleted", False)))
            if query and query not in name.casefold():
                continue
            if category == "active" and (archived or trashed):
                continue
            if category == "archived" and (not archived or trashed):
                continue
            if category == "trash" and not trashed:
                continue
            session_id = _record_id(record)
            suffix = " [trash]" if trashed else " [archived]" if archived else ""
            marker = "● " if session_id == self._active_id else ""
            saved = str(_field(record, "updated_at", "—")).replace("T", " ")[:19]
            summary = f"Revision {_field(record, 'revision', '—')} · {saved}"
            complete = _field(record, "completed_steps", None)
            required = _field(record, "required_steps", None)
            if complete is not None and required is not None:
                summary += f" · {complete}/{required} complete"
            item = QListWidgetItem(f"{marker}{name}{suffix}\n{summary}")
            item.setData(Qt.ItemDataRole.UserRole, session_id)
            item.setToolTip(
                f"{name}\nLast saved: {_field(record, 'updated_at', '—')}"
                f"\nRevision: {_field(record, 'revision', '—')}"
            )
            self.session_list.addItem(item)
            if session_id == selected:
                self.session_list.setCurrentItem(item)
        del blocker
        self._selection_changed()

    def _selection_changed(self, *_args: Any) -> None:
        selected = self._selected_id()
        record = next((record for record in self._records if _record_id(record) == selected), None)
        trashed = bool(_field(record, "trashed", _field(record, "deleted", False)))
        archived = bool(_field(record, "archived", False))
        for key, button in self._selection_buttons.items():
            enabled = bool(selected)
            if key == "restore":
                enabled = enabled and (archived or trashed)
            elif key == "archive":
                enabled = enabled and not (archived or trashed)
            elif key in {"open", "rename", "duplicate", "template", "trash", "locate"}:
                enabled = enabled and not trashed
            button.setEnabled(enabled)
        if selected != self._history_session_id:
            self.history_combo.clear()
            self.restore_revision_button.setEnabled(False)

    def set_active_session(
        self,
        record: Any,
        steps: Sequence[Any],
        dirty: bool = False,
        warnings: Sequence[str] = (),
    ) -> None:
        new_id = _record_id(record) if record is not None else ""
        if new_id != self._workflow_session_id:
            self._workflow_draft = False
        self._workflow_session_id = new_id
        self._active_id = new_id
        from .workflow_groups import grouped_steps

        self._steps = grouped_steps(steps)
        self.active_label.setText(str(_field(record, "name", "No active session")))
        self.saved_label.setText(
            f"Last saved: {_field(record, 'updated_at', '—')}  ·  Revision: {_field(record, 'revision', '—')}"
            f"  ·  {'Unsaved changes' if dirty else 'All changes saved'}"
            if self._active_id
            else "Create or open a session to save experiment work."
        )
        self._update_log(warnings)
        required = [step for step in self._steps if bool(_field(step, "required", True))]
        self.workflow_group.setText(f"Required workflow steps · {len(required)} selected")
        completed = sum(_field(step, "status") == "complete" for step in required)
        self.progress_bar.setValue(round(100 * completed / len(required)) if required else 0)
        self.progress_bar.setFormat(
            f"{completed} of {len(required)} required steps complete · %p%"
            if required
            else "No required steps selected"
        )
        self.steps_table.setRowCount(len(self._steps))
        workflow_blocker = QSignalBlocker(self.workflow_list)
        rebuild_workflow = not self._workflow_draft
        if rebuild_workflow:
            self.workflow_list.clear()
        for index, step in enumerate(self._steps):
            key = str(_field(step, "key", _field(step, "step_id", _field(step, "tab_id"))))
            title = str(_field(step, "title", key))
            required_step = bool(_field(step, "required", True))
            status = str(_field(step, "status", "not_started"))
            detail = str(_field(step, "detail", ""))
            for column, text in enumerate((title, _state_label(status), detail)):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                item.setData(Qt.ItemDataRole.UserRole, str(_field(step, "tab_id", key)))
                self.steps_table.setItem(index, column, item)
            if rebuild_workflow:
                check = QListWidgetItem(title)
                check.setFlags(check.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                check.setCheckState(Qt.CheckState.Checked if required_step else Qt.CheckState.Unchecked)
                if required_step and len(step["required_keys"]) < len(step["keys"]):
                    check.setCheckState(Qt.CheckState.PartiallyChecked)
                check.setData(Qt.ItemDataRole.UserRole, step["keys"])
                check.setData(Qt.ItemDataRole.UserRole + 1, step["required_keys"])
                self.workflow_list.addItem(check)
        del workflow_blocker
        self.steps_table.resizeRowsToContents()
        self.save_button.setEnabled(bool(self._active_id))
        self.workflow_group.setEnabled(bool(self._active_id))
        self.continue_button.setEnabled(
            bool(self._active_id) and any(_field(step, "status") != "complete" for step in required)
        )

    def _update_log(self, warnings: Sequence[str]) -> None:
        previous = self._session_logs.get(self._active_id, {})
        timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
        self._session_logs[self._active_id] = {
            str(message): previous.get(str(message), timestamp) for message in warnings
        }
        self._render_log()

    def _render_log(self) -> None:
        messages = self._session_logs.get(self._active_id, {})
        text = "\n".join(
            f"[{timestamp}] ! {message}" for message, timestamp in messages.items() if timestamp is not None
        )
        self.warning_label.setText(text)
        self.warning_label.setVisible(bool(text))
        self.clear_log_button.setEnabled(bool(text))

    def clear_log(self) -> None:
        """Dismiss current messages without changing saved state or hiding new ones."""
        self._session_logs[self._active_id] = dict.fromkeys(self._session_logs.get(self._active_id, {}))
        self._render_log()

    def _navigate_step(self, row: int, _column: int) -> None:
        item = self.steps_table.item(row, 0)
        if item:
            self.stepNavigationRequested.emit(str(item.data(Qt.ItemDataRole.UserRole)))

    def _continue_next(self) -> None:
        for step in self._steps:
            if _field(step, "required", True) and _field(step, "status") != "complete":
                self.continueStepRequested.emit(
                    str(_field(step, "tab_id"))
                )
                return

    def _apply_workflow(self) -> None:
        self.workflow_menu.hide()
        self._workflow_draft = False
        self.workflowChanged.emit(
            [
                key
                for index in range(self.workflow_list.count())
                for key in (
                    self.workflow_list.item(index).data(Qt.ItemDataRole.UserRole)
                    if self.workflow_list.item(index).checkState() == Qt.CheckState.Checked
                    else self.workflow_list.item(index).data(Qt.ItemDataRole.UserRole + 1)
                    if self.workflow_list.item(index).checkState() == Qt.CheckState.PartiallyChecked else ()
                )
            ]
        )

    def _workflow_edited(self, _item: QListWidgetItem) -> None:
        self._workflow_draft = True

    def set_history(self, revisions: Sequence[Any]) -> None:
        self.open_view("history")
        self._history_session_id = self._selected_id() or self._active_id
        self.history_combo.clear()
        for revision in revisions:
            number = int(_field(revision, "revision", 0))
            saved = _field(revision, "saved_at", _field(revision, "updated_at", ""))
            self.history_combo.addItem(f"Revision {number} · {saved}", number)
        self.restore_revision_button.setEnabled(bool(revisions) and bool(self._history_session_id))

    def _restore_revision(self) -> None:
        revision = self.history_combo.currentData()
        if self._history_session_id and revision is not None:
            self.restoreRevisionRequested.emit(self._history_session_id, int(revision))
