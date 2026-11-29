"""Native offline IMU algorithm-comparison and sensitivity workspace."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import perf_counter
from typing import Any

from PySide6.QtCore import QObject, QSignalBlocker, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.estimation.comparison_runner import (
    BoundedAttemptCache,
    ComparisonRunResult,
    OfflineComparisonRunner,
)
from cervical_imu_lab.estimation.comparison_specs import (
    AlgorithmConfiguration,
    AnalysisScope,
    ComparisonFamily,
    ComparisonManifest,
    ComparisonMode,
    EvidenceDigest,
    EvidenceInventory,
    FunctionalAxisSource,
    FunctionalAxisSpec,
    GyroscopeBiasPolicy,
    OrientationEstimator,
    ReconstructionMode,
    ScopeKind,
    StaticCalibrationSource,
    StaticCalibrationSpec,
    canonical_sha256,
    preflight_manifest,
)
from cervical_imu_lab.estimation.corpus_comparison import (
    ComparisonCommonConfig,
    ComparisonEvidenceResolver,
)
from cervical_imu_lab.loading_diagnostics import loading_stage
from cervical_imu_lab.persistence.comparison_bundle import (
    load_comparison_bundle,
)
from cervical_imu_lab.persistence.comparison_compact import export_compact_bundle as export_comparison_bundle
from cervical_imu_lab.services.comparison_registry import (
    comparison_execution_key,
    comparison_execution_sha256,
    normalize_execution_registry,
)
from cervical_imu_lab.services.models import TrialRecord

from .methods_run_binding import MethodsRunBinding
from .methods_video_reference import MethodsVideoReference
from .style import COLORS, make_card, muted_label, section_label

_FAMILY_LABELS = {
    ComparisonFamily.MATCHED_ORIENTATION: "Orientation method",
    ComparisonFamily.OFFLINE_VQF_BIAS_POLICY: "Bias handling",
    ComparisonFamily.STATIC_CALIBRATION: "Calibration window",
    ComparisonFamily.FUNCTIONAL_AXIS: "Functional axis",
    ComparisonFamily.RECONSTRUCTION: "Reconstruction",
    ComparisonFamily.FIXED_PARAMETER_GRID: "Parameter sensitivity",
    ComparisonFamily.COMPOUND_EXPLORATORY: "Combined changes — Advanced",
}


class _AxisMappingDelegate(QStyledItemDelegate):
    """Create one selector only while editing, not a QWidget for every trial."""

    def __init__(self, owner):
        super().__init__(owner.axis_mapping_table)
        self.owner = owner

    def createEditor(self, parent, option, index):  # noqa: N802
        combo = QComboBox(parent)
        selected = index.data(Qt.ItemDataRole.UserRole)
        for label, digest in self.owner._axis_mapping_choices(selected):
            combo.addItem(label, digest)
        combo.activated.connect(lambda _index: self.commitData.emit(combo))
        return combo

    def setEditorData(self, editor, index):  # noqa: N802
        with QSignalBlocker(editor):
            editor.setCurrentIndex(max(0, editor.findData(index.data(Qt.ItemDataRole.UserRole))))

    def setModelData(self, editor, model, index):  # noqa: N802
        if not index.isValid():
            return
        trial = model.index(index.row(), 0).data(Qt.ItemDataRole.DisplayRole)
        if trial not in self.owner._selected_trial_ids():
            return
        digest = editor.currentData()
        if self.owner._axis_trial_mapping.get(trial) == digest:
            return
        self.owner._axis_trial_changed(trial, digest)
        self.owner._populate_axis_mapping()


class _CheckableComboBox(QComboBox):
    """Compact multiselect dropdown that stores immutable configuration hashes."""

    selectionChanged = Signal()

    def __init__(self, parent: QWidget | None = None, *, noun="compatible outputs") -> None:
        super().__init__(parent)
        self._summary_noun = noun
        self.setEditable(True)
        self.lineEdit().setReadOnly(True)
        self.lineEdit().setPlaceholderText(f"Select {noun}")
        self.setModel(QStandardItemModel(self))
        self.view().pressed.connect(self._toggle_item)

    def add_check_item(self, label: str, value: str, *, checked: bool = True) -> None:
        item = QStandardItem(label)
        item.setData(value, Qt.ItemDataRole.UserRole)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.model().appendRow(item)
        self._update_summary()

    def checked_data(self) -> tuple[str, ...]:
        model = self.model()
        return tuple(
            str(model.item(row).data(Qt.ItemDataRole.UserRole))
            for row in range(model.rowCount())
            if model.item(row).checkState() == Qt.CheckState.Checked
        )

    def set_all_checked(self, checked: bool) -> None:
        model = self.model()
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for row in range(model.rowCount()):
            model.item(row).setCheckState(state)
        self._update_summary()
        self.selectionChanged.emit()

    @Slot(object)
    def _toggle_item(self, index: Any) -> None:
        item = self.model().itemFromIndex(index)
        item.setCheckState(
            Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked else Qt.CheckState.Checked
        )
        self._update_summary()
        self.selectionChanged.emit()

    def _update_summary(self) -> None:
        count = len(self.checked_data())
        total = self.model().rowCount()
        self.lineEdit().setText(f"{count} of {total} {self._summary_noun} selected" if total else "")


def _configuration_label(configuration: AlgorithmConfiguration) -> str:
    orientation = {
        OrientationEstimator.CAUSAL_VQF_6D: "Causal VQF 6-D",
        OrientationEstimator.OFFLINE_VQF: "True OfflineVQF",
        OrientationEstimator.COMPLEMENTARY: "Complementary filter",
        OrientationEstimator.GYRO_ONLY: "Gyro-only negative control",
    }[configuration.orientation]
    if configuration.orientation is OrientationEstimator.OFFLINE_VQF:
        orientation += (
            " · native/raw-gyro bias"
            if configuration.bias_policy is GyroscopeBiasPolicy.NATIVE_VQF_RAW_GYRO
            else " · external prebias"
        )
    if configuration.grid_cell is not None:
        cell = configuration.grid_cell
        return (
            f"tauAcc={cell.tau_acc_s:g} s · lambda={cell.spatial_lambda:g} · "
            f"Huber={cell.huber_threshold_deg:g}°"
        )
    return orientation


class _ComparisonWorker(QObject):
    studyStarted = Signal(str, str)
    progress = Signal(float, str)
    attemptProgress = Signal(int, int, float)
    completed = Signal(str, object)
    failed = Signal(str, str)
    finished = Signal()

    def __init__(
        self,
        runner: OfflineComparisonRunner,
        manifest: ComparisonManifest,
        inventory: EvidenceInventory,
        *,
        jobs=None,
    ) -> None:
        super().__init__()
        self.runner = runner
        self.manifest = manifest
        self.inventory = inventory
        self.cancel_event = Event()
        self.jobs = jobs or ((runner, manifest, inventory, ""),)

    @Slot()
    def run(self) -> None:
        try:
            for index, (runner, manifest, inventory, draft_identity) in enumerate(self.jobs):
                if self.cancel_event.is_set():
                    break
                self.studyStarted.emit(manifest.manifest_sha256, draft_identity)
                label = _FAMILY_LABELS[manifest.family]

                def report(value, message, index=index, label=label):
                    self.progress.emit(
                        (index + value) / len(self.jobs),
                        f"{index + 1}/{len(self.jobs)} · {label} · {message}",
                    )

                result = runner.run(
                    manifest, inventory, cancel_event=self.cancel_event, progress=report,
                    attempt_progress=lambda done, total, eta: self.attemptProgress.emit(
                        done, total, -1.0 if eta is None else eta),
                )
                report(1.0, "Sealing immutable result receipt")
                comparison_execution_key(result)  # Worker only; UI reads this cached identity.
                self.completed.emit(manifest.manifest_sha256, result)
        except Exception as exc:
            import traceback

            self.failed.emit(str(exc), traceback.format_exc())
        finally:
            self.finished.emit()

    def cancel(self) -> None:
        self.cancel_event.set()


class ImuComparisonWorkspace(MethodsVideoReference, MethodsRunBinding, QWidget):
    """Build, execute, inspect and export exact offline comparison manifests."""

    statusMessage = Signal(str)
    comparisonResultReady = Signal(object)
    reviewInDataQcRequested = Signal(str)
    sessionReviewsRequested = Signal(object)

    def __init__(
        self,
        *,
        adapter: Any,
        trials: tuple[TrialRecord, ...],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.adapter = adapter
        self.trials = trials
        self._trial_by_id = {item.trial_id: item for item in trials}
        self._active_trial_id = trials[0].trial_id if trials else ""
        self._manifest: ComparisonManifest | None = None
        self._inventory: EvidenceInventory | None = None
        self._checked_batch = ()
        self._result: ComparisonRunResult | None = None
        self._resolver = ComparisonEvidenceResolver()
        self._reviewed_static_path: Path | None = None
        self._shared_axes_paths: tuple[Path, ...] = ()
        self._thread: QThread | None = None
        self._worker: _ComparisonWorker | None = None
        self._running_manifest_sha256: str | None = None
        self._cache = BoundedAttemptCache(max_entries=96, max_bytes=768 * 1024**2)
        self._figure_configurations: dict[str, AlgorithmConfiguration] = {}
        self._selected_trial_snapshot = (self._active_trial_id,) if trials else ()
        self._trial_source_snapshot: dict[str, str] = {}
        self._variant_selections: dict[str, tuple[str, ...]] = {}
        self._displayed_draft_identity: str | None = None
        self._setup_width = 380
        self._session_context_provider = None
        self._session_evidence_snapshot = None
        self._selected_axis_digest: str | None = None
        self._axis_trial_mapping: dict[str, str] = {}
        self._available_results: dict[str, ComparisonRunResult] = {}
        self._unavailable_result_id: str | None = None
        self._rendered_result_key: str | None = None
        self.setObjectName("imuComparisonWorkspace")

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)
        # Keep nonvisual state bindings compatible with saved studies, but remove
        # the redundant setup banner and its controls from the visible layout.
        self._legacy_header = self._build_header()
        self._legacy_header.setParent(self)
        self._legacy_header.hide()
        self.comparison_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.comparison_splitter.setObjectName("imuComparisonSplitter")
        self.comparison_splitter.setChildrenCollapsible(True)
        self.setup_panel = self._build_setup_panel()
        self.results_panel = self._build_results_panel()
        self.comparison_splitter.addWidget(self.setup_panel)
        self.comparison_splitter.addWidget(self.results_panel)
        self.comparison_splitter.setCollapsible(1, False)
        self.comparison_splitter.setStretchFactor(0, 0)
        self.comparison_splitter.setStretchFactor(1, 1)
        self.comparison_splitter.setSizes((380, 1000))
        self.comparison_splitter.splitterMoved.connect(self._remember_splitter)
        root.addWidget(self.comparison_splitter, 1)
        self._refresh_scope_choices()
        self._refresh_family_choices()
        self._update_actions()
        for table in (self.trial_table, self.variant_table, self.axis_mapping_table, self.metrics_table):
            table.setProperty("sessionTransient", True)
        focus_order = (
            self.toggle_setup_button,
            self.family_combo,
            self.scope_combo,
            self.scope_detail_combo,
            self.refresh_trials_button,
            self.show_trials_button,
            self.trial_filter,
            self.trial_table,
            self.variant_table,
            self.edit_shared_button,
            self.static_combo,
            self.axis_combo,
            self.reconstruction_combo,
            self.use_session_reviews_button,
            self.review_in_qc_button,
            self.axis_artifact_combo,
            self.apply_axis_button,
            self.axis_mapping_table,
            self.lock_button,
            self.run_button,
            self.cancel_button,
            self.executed_result_combo,
            self.figure_combo,
            self.figure_comparator_combo,
            self.c2_unit_combo,
            self.render_button,
        )
        for left, right in zip(focus_order, focus_order[1:], strict=False):
            QWidget.setTabOrder(left, right)

    def _build_header(self) -> QWidget:
        card, layout = make_card(margins=6, spacing=4)
        row = QHBoxLayout()
        title = section_label("Study setup · offline recorded data")
        title.setWordWrap(False)
        row.addWidget(title)
        row.addStretch(1)
        self.state_badge = QLabel("NEEDS CHECK")
        self.state_badge.setProperty("badge", True)
        self.state_badge.setObjectName("imuComparisonState")
        row.addWidget(self.state_badge)
        self.toggle_setup_button = QPushButton("Hide setup")
        self.toggle_setup_button.setObjectName("imuComparisonToggleSetup")
        self.toggle_setup_button.clicked.connect(self._toggle_setup_panel)
        row.addWidget(self.toggle_setup_button)
        self.toggle_attempts_button = QPushButton("Hide attempts")
        self.toggle_attempts_button.setObjectName("imuComparisonToggleAttempts")
        self.toggle_attempts_button.setToolTip("Show or hide executed attempts without discarding results.")
        self.toggle_attempts_button.clicked.connect(self._toggle_attempts_panel)
        row.addWidget(self.toggle_attempts_button)
        self.toggle_attempts_button.hide()
        layout.addLayout(row)
        card.setToolTip(
            "Choose what changes, select trials, check setup, then run. "
            "The comparison baseline is not ground truth; differences are not accuracy estimates."
        )
        return card

    @Slot()
    def _toggle_setup_panel(self) -> None:
        if not hasattr(self, "comparison_splitter"):
            return
        sizes = self.comparison_splitter.sizes()
        collapsed = not sizes or sizes[0] == 0
        if collapsed:
            total = max(sum(sizes), 900)
            width = min(self._setup_width, total // 2)
            self.comparison_splitter.setSizes((width, max(total - width, 1)))
            self.toggle_setup_button.setText("Hide setup")
        else:
            self._setup_width = sizes[0]
            self.comparison_splitter.setSizes((0, max(sum(sizes), 1)))
            self.toggle_setup_button.setText("Show setup")
            self.toggle_setup_button.setFocus()

    def _remember_splitter(self, *_args) -> None:
        sizes = self.comparison_splitter.sizes()
        if sizes and sizes[0] > 0:
            self._setup_width = sizes[0]
        self.toggle_setup_button.setText("Hide setup" if sizes and sizes[0] else "Show setup")

    @Slot()
    def _toggle_attempts_panel(self) -> None:
        hidden = not self.attempts_card.isHidden()
        self.attempts_card.setVisible(not hidden)
        self.toggle_attempts_button.setText("Show attempts" if hidden else "Hide attempts")

    def _build_setup_panel(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(300)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(8)

        scope_card, scope_layout = make_card(margins=10, spacing=6)
        scope_layout.addWidget(section_label("1 · Comparison"))
        self.scope_combo = QComboBox()
        self.scope_combo.setObjectName("imuComparisonScope")
        self.scope_combo.addItem("Current trial", ScopeKind.CURRENT_TRIAL)
        self.scope_combo.addItem("Series and direction", ScopeKind.SERIES_DIRECTION)
        self.scope_combo.addItem("Shared analysis cohort", "data_qc_included")
        self.scope_combo.addItem("Custom selection", ScopeKind.EXPLICIT_TRIALS)
        self.scope_combo.addItem("All available trials", ScopeKind.COMPLETE_CORPUS)
        self.scope_combo.currentIndexChanged.connect(self._refresh_scope_choices)
        scope_layout.addWidget(self.scope_combo)
        self.scope_detail_combo = QComboBox()
        self.scope_detail_combo.setObjectName("imuComparisonScopeDetail")
        self.scope_detail_combo.currentIndexChanged.connect(self._snapshot_scope_detail)
        scope_layout.addWidget(self.scope_detail_combo)
        from .comparison_family_selector import ComparisonFamilySelector

        self.family_combo = ComparisonFamilySelector()
        self.family_combo.setObjectName("imuComparisonFamily")
        self.family_combo.addItem("Parameter sensitivity", ComparisonFamily.FIXED_PARAMETER_GRID)
        self.family_combo.currentIndexChanged.connect(self._refresh_family_choices)
        self.family_combo.selectionChanged.connect(self._invalidate_manifest)
        scope_layout.addWidget(self.family_combo)
        scope_layout.addWidget(QLabel("Target estimator from selected RUN"))
        self.target_branch_combo = QComboBox()
        self.target_branch_combo.setObjectName("methodsTargetEstimatorBranch")
        self.target_branch_combo.setProperty("sessionTransient", True)
        self.target_branch_combo.currentIndexChanged.connect(lambda: self.sync_parent_run(force=True))
        scope_layout.addWidget(self.target_branch_combo)
        scope_layout.addWidget(
            muted_label(
                "One editable parameter grid. Joint and single-parameter views reuse the same results; "
                "sensitivity is not an accuracy ranking."
            )
        )
        self.mode_combo = QComboBox()
        self.mode_combo.setObjectName("imuComparisonMode")
        self.mode_combo.addItem(
            "Scientific comparable · one declared factor", ComparisonMode.SCIENTIFIC_COMPARABLE
        )
        self.mode_combo.addItem("Compound exploratory · diagnostic only", ComparisonMode.COMPOUND_EXPLORATORY)
        self.mode_combo.currentIndexChanged.connect(self._refresh_family_choices)
        scope_layout.addWidget(self.mode_combo)
        self.mode_combo.hide()
        self.comparison_question = muted_label("")
        self.comparison_question.setWordWrap(True)
        scope_layout.addWidget(self.comparison_question)
        self.comparison_card = scope_card
        scope_card.setParent(content)
        scope_card.hide()  # Retain calculation/state bindings, not the obsolete UI block.

        trial_card, trial_layout = make_card(margins=10, spacing=6)
        trial_layout.addWidget(section_label("Trials"))
        trial_layout.addWidget(QLabel("Comparison reference"))
        self.comparison_reference_combo = QComboBox()
        self.comparison_reference_combo.setObjectName("methodsComparisonReference")
        self.comparison_reference_combo.addItem("Processing RUN configuration", "processing_run")
        self.comparison_reference_combo.addItem("Video-derived measurement", "video_measurement")
        self.comparison_reference_combo.model().item(1).setEnabled(False)
        self.comparison_reference_combo.currentIndexChanged.connect(self._comparison_reference_changed)
        trial_layout.addWidget(self.comparison_reference_combo)
        self.comparison_reference_status = muted_label(
            "Video reference requires compatible shared measurements")
        self.comparison_reference_status.setWordWrap(True)
        trial_layout.addWidget(self.comparison_reference_status)
        trial_layout.addWidget(self.scope_combo)
        trial_layout.addWidget(self.scope_detail_combo)
        self.refresh_trials_button = QPushButton("Refresh selection from preset")
        self.refresh_trials_button.clicked.connect(self._refresh_scope_choices)
        trial_layout.addWidget(self.refresh_trials_button)
        self.trial_summary = muted_label("")
        self.trial_summary.setWordWrap(True)
        trial_layout.addWidget(self.trial_summary)
        self.show_trials_button = QPushButton("Show trial selection")
        self.show_trials_button.setCheckable(True)
        trial_layout.addWidget(self.show_trials_button)
        trial_details = QWidget()
        self.trial_details = trial_details
        trial_details_layout = QVBoxLayout(trial_details)
        trial_details_layout.setContentsMargins(0, 0, 0, 0)
        trial_details.hide()
        self.show_trials_button.toggled.connect(trial_details.setVisible)
        self.show_trials_button.toggled.connect(lambda checked: self.show_trials_button.setText(
            "Hide trial selection" if checked else "Show trial selection"))
        trial_layout.addWidget(trial_details)
        self.trial_filter = QLineEdit()
        self.trial_filter.setPlaceholderText("Filter visible trials (does not change inclusion)")
        self.trial_filter.textChanged.connect(self._filter_trials)
        trial_details_layout.addWidget(self.trial_filter)
        self.trial_table = QTableWidget(0, 4)
        self.trial_table.setObjectName("methodsTrialSelection")
        self.trial_table.setHorizontalHeaderLabels(("Selected", "Trial", "Series / direction", "Status"))
        self.trial_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.trial_table.setMaximumHeight(220)
        self.trial_table.itemChanged.connect(self._trial_selection_changed)
        trial_details_layout.addWidget(self.trial_table)
        trial_buttons = QHBoxLayout()
        for title, include in (("Select visible", True), ("Clear visible", False)):
            button = QPushButton(title)
            button.clicked.connect(lambda _=False, value=include: self._select_visible_trials(value))
            trial_buttons.addWidget(button)
        trial_details_layout.addLayout(trial_buttons)
        layout.addWidget(trial_card)

        base_card, base_layout = make_card(margins=10, spacing=6)
        base_layout.addWidget(section_label("Shared settings"))
        base_layout.addWidget(
            muted_label(
                "Shared settings stay fixed; only the declared parameter grid varies."
            )
        )
        self.static_combo = QComboBox()
        self.static_combo.setObjectName("imuComparisonStaticSource")
        self.static_combo.addItem("Automatic quiet window", StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW)
        self.static_combo.addItem(
            "Investigator-reviewed interval", StaticCalibrationSource.INVESTIGATOR_REVIEWED
        )
        self.axis_combo = QComboBox()
        self.axis_combo.setObjectName("imuComparisonAxisSource")
        self.axis_combo.addItem("Same-trial functional axis", FunctionalAxisSource.SAME_TRIAL)
        self.axis_combo.addItem(
            "Held-out / session-shared axis", FunctionalAxisSource.HELD_OUT_SESSION_SHARED
        )
        self.axis_combo.addItem("Declared nominal local Y", FunctionalAxisSource.DECLARED_NOMINAL)
        self.reconstruction_combo = QComboBox()
        self.reconstruction_combo.setObjectName("imuComparisonReconstruction")
        self.reconstruction_combo.addItem("Robust spatial reconstruction", ReconstructionMode.ROBUST_SPATIAL)
        self.reconstruction_combo.addItem(
            "Discrete fixed-link reconstruction", ReconstructionMode.DISCRETE_FIXED_LINK
        )
        self.edit_shared_button = QPushButton("Edit shared settings / full specification")
        self.edit_shared_button.setCheckable(True)
        base_layout.addWidget(self.edit_shared_button)
        shared_editor = QWidget()
        shared_edit_layout = QVBoxLayout(shared_editor)
        shared_edit_layout.setContentsMargins(0, 0, 0, 0)
        shared_editor.hide()
        self.edit_shared_button.toggled.connect(shared_editor.setVisible)
        base_layout.addWidget(shared_editor)
        for label, widget in (
            ("Static calibration", self.static_combo),
            ("Functional axis", self.axis_combo),
            ("Reconstruction", self.reconstruction_combo),
        ):
            shared_edit_layout.addWidget(QLabel(label))
            shared_edit_layout.addWidget(widget)
        self.common_specification_details = QPlainTextEdit()
        self.common_specification_details.setReadOnly(True)
        self.common_specification_details.setMaximumHeight(180)
        shared_edit_layout.addWidget(self.common_specification_details)
        for widget in (self.static_combo, self.axis_combo, self.reconstruction_combo):
            widget.currentIndexChanged.connect(self._refresh_family_choices)
        self.shared_settings_summary = muted_label("")
        self.shared_settings_summary.setWordWrap(True)
        base_layout.insertWidget(1, self.shared_settings_summary)
        layout.addWidget(base_card)

        # Retain legacy state holders for historical study inspection only.
        # They are not a card or an input path for new RUN-bound studies.
        legacy_evidence = QWidget(content)
        legacy_evidence.hide()
        evidence_layout = QVBoxLayout(legacy_evidence)
        self.use_session_reviews_button = QPushButton("Use session calibration reviews")
        self.use_session_reviews_button.clicked.connect(
            lambda: self.sessionReviewsRequested.emit(self._selected_trial_ids())
        )
        evidence_layout.addWidget(self.use_session_reviews_button)
        self.review_in_qc_button = QPushButton("Review in Data QC")
        self.review_in_qc_button.clicked.connect(
            lambda: self.reviewInDataQcRequested.emit(
                next(iter(self._selected_trial_ids()), self._active_trial_id)
            )
        )
        evidence_layout.addWidget(self.review_in_qc_button)
        self.axis_artifact_combo = QComboBox()
        self.axis_artifact_combo.addItem("Select saved axis calibration…", None)
        self.axis_artifact_combo.currentIndexChanged.connect(self._select_axis_artifact)
        evidence_layout.addWidget(self.axis_artifact_combo)
        self.apply_axis_button = QPushButton("Apply selected axis to all selected trials")
        self.apply_axis_button.clicked.connect(self._apply_axis_to_trials)
        evidence_layout.addWidget(self.apply_axis_button)
        self.axis_mapping_table = QTableWidget(0, 2)
        self.axis_mapping_table.setHorizontalHeaderLabels(("Evaluation trial", "Protected/shared artifact"))
        self.axis_mapping_table.setMaximumHeight(200)
        self.axis_mapping_table.setEditTriggers(
            QTableWidget.EditTrigger.DoubleClicked | QTableWidget.EditTrigger.EditKeyPressed
        )
        self.axis_mapping_table.setItemDelegateForColumn(1, _AxisMappingDelegate(self))
        evidence_layout.addWidget(self.axis_mapping_table)
        self.evidence_label = muted_label("No optional reviewed evidence loaded")
        self.evidence_label.setWordWrap(True)
        self.evidence_label.setObjectName("imuComparisonEvidenceStatus")
        evidence_layout.addWidget(self.evidence_label)

        branch_card, branch_layout = make_card(margins=10, spacing=6)
        branch_layout.addWidget(section_label("Variants"))
        self.reference_label = QLabel()
        self.reference_label.setObjectName("imuComparisonReference")
        self.reference_label.setWordWrap(True)
        self.reference_label.setParent(branch_card)
        self.reference_label.hide()
        self.comparator_list = QListWidget()
        self.comparator_list.setObjectName("imuComparisonComparators")
        self.comparator_list.setMinimumHeight(180)
        self.comparator_list.itemChanged.connect(self._comparator_changed)
        branch_layout.addWidget(self.comparator_list)
        self.comparator_list.hide()
        self.variant_table = QTableWidget(0, 5)
        self.variant_table.setObjectName("methodsVariants")
        self.variant_table.setHorizontalHeaderLabels(
            ("Selected", "Role", "Configuration", "Difference", "Availability")
        )
        self.variant_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.variant_table.setMaximumHeight(260)
        self.variant_table.verticalHeader().hide()
        self.variant_table.itemChanged.connect(self._variant_changed)
        branch_layout.addWidget(self.variant_table)
        self.grid_inputs = {}
        self.grid_labels = {}
        for key, label, default in (
            ("grid_tau_acc_s", "τAcc values (s)", "1.5, 3, 6"),
            ("grid_spatial_lambda", "Spatial λ values", "0, 0.2, 0.5"),
            ("grid_huber_deg", "Huber thresholds (°)", "1.5, 3, 6"),
        ):
            self.grid_labels[key] = QLabel(label)
            branch_layout.addWidget(self.grid_labels[key])
            editor = QLineEdit(default)
            editor.setObjectName(key)
            editor.setProperty("sessionTransient", True)
            editor.setToolTip(
                "Comma-separated numeric values. Duplicates are removed; "
                "the complete Cartesian grid is executed."
            )
            editor.textChanged.connect(self._invalidate_manifest)
            editor.editingFinished.connect(self._refresh_family_choices)
            self.grid_inputs[key] = editor
            branch_layout.addWidget(editor)
        self.grid_summary = muted_label("")
        self.grid_summary.setWordWrap(True)
        branch_layout.addWidget(self.grid_summary)
        layout.insertWidget(2, branch_card)

        lock_card, lock_layout = make_card(margins=10, spacing=6)
        lock_layout.addWidget(section_label("Check setup"))
        self.lock_button = QPushButton("Check setup")
        self.lock_button.setObjectName("imuComparisonLockManifest")
        self.lock_button.clicked.connect(self._lock_manifest)
        lock_layout.addWidget(self.lock_button)
        self.manifest_hash_label = muted_label("Manifest hash: —")
        self.manifest_hash_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.manifest_hash_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lock_layout.addWidget(self.manifest_hash_label)
        self.preflight_label = QLabel("Not evaluated")
        self.preflight_label.setWordWrap(True)
        self.preflight_label.setObjectName("imuComparisonPreflight")
        lock_layout.addWidget(self.preflight_label)
        row = QHBoxLayout()
        self.run_button = QPushButton("Run offline comparison")
        self.run_button.setObjectName("imuComparisonRun")
        self.run_button.clicked.connect(self._run)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("imuComparisonCancel")
        self.cancel_button.clicked.connect(self._cancel)
        row.addWidget(self.run_button, 1)
        row.addWidget(self.cancel_button)
        lock_layout.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setObjectName("imuComparisonProgress")
        lock_layout.addWidget(self.progress)
        self.progress_label = muted_label("idle")
        lock_layout.addWidget(self.progress_label)
        self.timing_label = muted_label("")
        self.timing_label.setWordWrap(True)
        lock_layout.addWidget(self.timing_label)
        self._progress_timer = QTimer(self)
        self._progress_timer.setInterval(1000)
        self._progress_timer.timeout.connect(self._refresh_execution_timing)
        layout.addWidget(lock_card)
        for combo in (
            self.family_combo,
            self.scope_combo,
            self.scope_detail_combo,
            self.static_combo,
            self.axis_combo,
            self.reconstruction_combo,
            self.axis_artifact_combo,
        ):
            combo.setMinimumContentsLength(15)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        scroll.setWidget(content)
        return scroll

    def _build_results_panel(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.executed_identity = muted_label("No executed study selected")
        self.executed_identity.setWordWrap(True)
        self.executed_identity.setObjectName("methodsExecutedIdentity")
        layout.addWidget(self.executed_identity)
        # Exact identity remains in the always-visible receipt selector and Details.
        self.executed_identity.hide()
        self.executed_result_combo = QComboBox()
        self.executed_result_combo.setObjectName("methodsExecutedResult")
        self.executed_result_combo.addItem("No executed study selected", None)
        self.executed_result_combo.currentIndexChanged.connect(self._select_saved_result)
        self.executed_result_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.executed_result_combo.setMinimumContentsLength(18)
        self.result_identity_layout = QHBoxLayout()
        self.result_identity_layout.addWidget(self.executed_result_combo, 1)
        layout.addLayout(self.result_identity_layout)
        self.draft_difference_label = muted_label("")
        self.draft_difference_label.setWordWrap(True)
        layout.addWidget(self.draft_difference_label)
        self.result_views = QTabWidget()
        self.result_views.setObjectName("methodsResultViews")
        layout.addWidget(self.result_views, 1)

        status_card, status_layout = make_card(margins=10, spacing=6)
        self.attempts_card = status_card
        status_card.setObjectName("imuComparisonAttemptsPanel")
        # Keep legacy actions callable without exposing a second save/load UI.
        # Session persistence continues to use the same bundle services.
        self.import_button = QPushButton("Load bundle…", status_card)
        self.import_button.setObjectName("imuComparisonImport")
        self.import_button.clicked.connect(self._import_bundle)
        self.export_button = QPushButton("Export bundle…", status_card)
        self.export_button.setObjectName("imuComparisonExport")
        self.export_button.clicked.connect(self._export_bundle)
        self.import_button.hide()
        self.export_button.hide()
        self.result_summary = muted_label("No comparison result loaded")
        self.result_summary.setObjectName("imuComparisonResultSummary")
        self.result_summary.setWordWrap(True)
        self.result_identity_layout.addWidget(self.result_summary)
        self.attempt_table = QTableWidget(0, 6)
        self.attempt_table.setHorizontalHeaderLabels(
            ("Trial", "Role", "Configuration", "Status", "Runtime (s)", "Message")
        )
        self.attempt_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.attempt_table.setObjectName("imuComparisonAttempts")
        status_layout.addWidget(self.attempt_table, 1)
        details = QWidget()
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        details_layout.addWidget(status_card, 1)
        self.specification_details = QLabel("No executed specification", details)
        self.specification_details.setWordWrap(True)
        self.specification_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.specification_details.hide()  # Execution metadata remains in the saved result, not the UI.

        figure_card, figure_layout = make_card(margins=10, spacing=6)
        self.figure_card = figure_card
        figure_card.setObjectName("imuComparisonFiguresPanel")
        row = QHBoxLayout()
        self.figure_toolbar_layout = row
        row.addWidget(QLabel("Figure"))
        self.figure_combo = QComboBox()
        self.figure_combo.setObjectName("imuComparisonFigure")
        from cervical_imu_lab.services.methods_figure_labels import (
            METHODS_DISPLAY_FIGURES,
            methods_figure_label,
        )

        for figure_id in METHODS_DISPLAY_FIGURES:
            self.figure_combo.addItem(methods_figure_label(figure_id), figure_id)
        self.figure_combo.setMinimumContentsLength(14)
        self.figure_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.render_button = QPushButton("Render")
        self.render_button.setObjectName("imuComparisonRender")
        self.render_button.clicked.connect(self._render_figure)
        row.addWidget(self.figure_combo, 1)
        self.render_button.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        row.addWidget(self.render_button)
        figure_layout.addLayout(row)
        self.figure_comparator_combo = _CheckableComboBox(figure_card)
        self.figure_comparator_combo.setObjectName("imuComparisonFigureComparators")
        self.figure_comparator_combo.selectionChanged.connect(self._display_selection_changed)
        self.figure_comparator_combo.setMinimumContentsLength(12)
        self.figure_comparator_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.figure_comparator_combo.hide()
        self.c2_unit_combo = QComboBox(figure_card)
        self.c2_unit_combo.setObjectName("imuComparisonC2Unit")
        self.c2_unit_combo.setMinimumContentsLength(12)
        self.c2_unit_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.c2_unit_combo.addItem("C2: difference (°)", "deg")
        self.c2_unit_combo.addItem("C2: difference (% of causal angle)", "%")
        self.c2_unit_combo.setToolTip(
            "Signed OfflineVQF minus causal difference. Percentage uses each trial's causal angle "
            "at the same phase; N/A below 1° magnitude. Display only: no estimator rerun."
        )
        self.c2_unit_combo.setVisible(False)
        self.c2_unit_combo.currentIndexChanged.connect(self._change_c2_unit)
        self.figure_selection_note = muted_label(
            "The locked reference is always included. Above two comparators, figures use "
            "small multiples rather than an unreadable curve overlay."
        )
        self.figure_selection_note.setWordWrap(True)
        figure_layout.addWidget(self.figure_selection_note)
        self.figure_combo.currentIndexChanged.connect(self._configure_figure_selector)
        from .sensitivity_controls import SensitivityControls

        self.sensitivity_controls = SensitivityControls(figure_card)
        self.sensitivity_controls.changed.connect(self._sensitivity_view_changed)
        self.sensitivity_controls.hide()
        from cervical_imu_lab.services.sensitivity_views import SensitivitySummary

        self.sensitivity_summary_row = QWidget(figure_card)
        summary_layout = QHBoxLayout(self.sensitivity_summary_row)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        summary_label = QLabel("Summary")
        summary_layout.addWidget(summary_label)
        self.sensitivity_summary_combo = QComboBox()
        self.sensitivity_summary_combo.setObjectName("methodsSensitivitySummary")
        self.sensitivity_summary_combo.setProperty("sessionTransient", True)
        for mode in SensitivitySummary:
            self.sensitivity_summary_combo.addItem(mode.label, mode.value)
        summary_label.setBuddy(self.sensitivity_summary_combo)
        self.sensitivity_summary_combo.setToolTip(
            "Absolute: median of each trial's absolute change; signed: median of signed changes. "
            "Uses saved outputs only; no estimator rerun. Percentages follow the same rule.")
        summary_layout.addWidget(self.sensitivity_summary_combo, 1)
        self.sensitivity_summary_row.hide()
        figure_layout.addWidget(self.sensitivity_summary_row)
        self.sensitivity_summary_combo.currentIndexChanged.connect(self._sensitivity_summary_changed)
        self.figure_host = QWidget()
        self.figure_host.setObjectName("imuComparisonFigureHost")
        self.figure_host_layout = QVBoxLayout(self.figure_host)
        self.figure_host_layout.setContentsMargins(0, 0, 0, 0)
        self.figure_placeholder = muted_label(
            "Run or load a comparison bundle, choose compatible branches, then render."
        )
        self.figure_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.figure_host_layout.addWidget(self.figure_placeholder)
        self.figure_scroll = QScrollArea()
        self.figure_scroll.setObjectName("methodsPlotViewport")
        self.figure_scroll.setWidgetResizable(True)
        self.figure_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.figure_scroll.setWidget(self.figure_host)
        self.figure_scroll.setToolTip(
            "Plots retain a readable minimum height; scroll when the viewport is compact."
        )
        figure_layout.addWidget(self.figure_scroll, 1)
        self.result_views.addTab(figure_card, "Plots")
        metrics = QWidget()
        metrics_layout = QVBoxLayout(metrics)
        self.metrics_identity = muted_label(
            "Metrics use the selected executed figure's existing data tables."
        )
        self.metrics_identity.setWordWrap(True)
        metrics_layout.addWidget(self.metrics_identity)
        self.metrics_table_combo = QComboBox()
        self.metrics_table_combo.currentIndexChanged.connect(self._show_metrics_table)
        metrics_layout.addWidget(self.metrics_table_combo)
        self.metrics_table = QTableWidget()
        self.metrics_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        metrics_layout.addWidget(self.metrics_table, 1)
        self._metric_tables = ()
        self.result_views.addTab(metrics, "Metrics")
        self.result_views.addTab(details, "Run details")
        self.result_views.currentChanged.connect(self._result_view_changed)

        return content

    @Slot(str)
    def set_active_trial(self, trial_id: str) -> None:
        if trial_id in self._trial_by_id:
            self._active_trial_id = trial_id
            if self.scope_combo.currentData() == ScopeKind.CURRENT_TRIAL:
                self.refresh_trials_button.setText(f"Use current trial: {trial_id}")

    def _refresh_scope_choices(self) -> None:
        if not hasattr(self, "scope_detail_combo"):
            return
        value = self.scope_combo.currentData()
        kind = ScopeKind.EXPLICIT_TRIALS if value == "data_qc_included" else ScopeKind(value)
        self.scope_detail_combo.blockSignals(True)
        self.scope_detail_combo.clear()
        if kind is ScopeKind.CURRENT_TRIAL:
            record = self._trial_by_id.get(self._active_trial_id)
            text = (
                self._active_trial_id
                if record is None
                else f"{record.trial_id} · {record.series} · {record.direction}"
            )
            self.scope_detail_combo.addItem(text, self._active_trial_id)
            self.scope_detail_combo.setEnabled(False)
        elif kind is ScopeKind.SERIES_DIRECTION:
            pairs: dict[tuple[str, str], list[str]] = {}
            for item in self.trials:
                pairs.setdefault((item.series, item.direction), []).append(item.trial_id)
            for (series, direction), trial_ids in sorted(pairs.items()):
                self.scope_detail_combo.addItem(
                    f"{series} · {direction} · N={len(trial_ids)}", tuple(trial_ids)
                )
            self.scope_detail_combo.setEnabled(True)
        elif kind is ScopeKind.EXPLICIT_TRIALS:
            if value == "data_qc_included":
                context = self._session_context_provider() if self._session_context_provider else {}
                selected = tuple(
                    context.get("analysis_cohort_trial_ids", context.get("included_trial_ids", ()))
                )
            else:
                selected = self._selected_trial_snapshot
            self.scope_detail_combo.addItem(f"Explicit snapshot · N={len(selected)}", selected)
            self.scope_detail_combo.setEnabled(False)
        else:
            self.scope_detail_combo.addItem(
                f"Complete immutable corpus · N={len(self.trials)}",
                tuple(item.trial_id for item in self.trials),
            )
            self.scope_detail_combo.setEnabled(False)
        self.scope_detail_combo.blockSignals(False)
        self._snapshot_scope_detail()
        self._invalidate_manifest()
        self._populate_trial_table()

    def _refresh_family_choices(self) -> None:
        if not hasattr(self, "comparator_list"):
            return
        try:
            study = self._effective_study()
        except ValueError as exc:
            self.grid_summary.setText(f"Invalid parameter grid: {exc}")
            self._invalidate_manifest()
            return
        self._study = study
        self.mode_combo.blockSignals(True)
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(study.mode))
        self.mode_combo.blockSignals(False)
        self.reference_label.setText(f"Comparison baseline — not ground truth: {study.baseline.label}")
        self.comparison_question.setText(
            "Several factors change; no single-factor causal attribution."
            if study.mode is ComparisonMode.COMPOUND_EXPLORATORY
            else "Compare the declared varying factor while preserving the effective shared settings."
        )
        self.comparator_list.blockSignals(True)
        self.comparator_list.clear()
        selected_ids = {item.variant_id for item in study.selected_variants}
        grid = ComparisonFamily(self.family_combo.currentData()) is ComparisonFamily.FIXED_PARAMETER_GRID
        self.grid_summary.setVisible(grid)
        if grid:
            draft = study.draft
            self.grid_summary.setText(
                f"{len(draft.grid_tau_acc_s)} × {len(draft.grid_spatial_lambda)} "
                f"× {len(draft.grid_huber_deg)} "
                f"= {len(study.variants)} cells · {len(self._selected_trial_ids())} trials · "
                f"{study.planned_attempt_count(len(self._selected_trial_ids()))} "
                "attempts"
            )
        bound = self.current_parent_source() is not None
        self.edit_shared_button.setVisible(not bound and not hasattr(self, "_parent_run_provider"))
        if bound:
            self.edit_shared_button.setChecked(False)
        for widget in (self.static_combo, self.axis_combo, self.reconstruction_combo):
            widget.setEnabled(not bound)
        self.variant_table.blockSignals(True)
        self.variant_table.setRowCount(1 + len(study.variants))
        for row, descriptor in enumerate((study.baseline, *study.variants)):
            checked = row == 0 or descriptor.variant_id in selected_ids or grid
            values = (
                "",
                "Baseline" if row == 0 else ("Diagnostic" if "negative" in descriptor.role else "Variant"),
                descriptor.label,
                ", ".join(descriptor.difference_components) or "Baseline",
                "; ".join(
                    (
                        *descriptor.unavailable_reasons,
                        *self._variant_requirement_issues(descriptor.configuration),
                    )
                )
                or "Available",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setToolTip(str(value))
                if column == 2 and descriptor.configuration is not None:
                    item.setToolTip(json.dumps(descriptor.configuration.to_dict(), indent=2))
                if column == 0:
                    item.setData(Qt.ItemDataRole.UserRole, descriptor.variant_id)
                    item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                    if row == 0 or grid:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsUserCheckable)
                self.variant_table.setItem(row, column, item)
        for descriptor in study.variants:
            item = QListWidgetItem(descriptor.label)
            item.setData(Qt.ItemDataRole.UserRole, descriptor.configuration)
            item.setData(Qt.ItemDataRole.UserRole + 1, descriptor.variant_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked
                if descriptor.variant_id in selected_ids or grid
                else Qt.CheckState.Unchecked
            )
            self.comparator_list.addItem(item)
        self.comparator_list.blockSignals(False)
        self.variant_table.blockSignals(False)
        for column, width in enumerate((60, 76, 152, 200, 230)):
            self.variant_table.setColumnWidth(column, width)
        from .methods_shared_settings import settings_summary

        self.shared_settings_summary.setText(
            settings_summary(study, self.current_parent_source(), self._selected_trial_ids())
        )
        self.common_specification_details.setPlainText(json.dumps(study.common_pipeline.to_dict(), indent=2))
        self._setting_editability = {item.key: item.editable for item in study.settings}
        for widget in (self.use_session_reviews_button, self.review_in_qc_button):
            widget.setVisible(self._uses_reviewed_static())
        for widget in (self.axis_artifact_combo, self.apply_axis_button, self.axis_mapping_table):
            widget.setVisible(self._uses_protected_axes())
        self.evidence_label.setText(
            "\n".join(
                dict.fromkeys(
                    reason
                    for item in (study.baseline, *study.selected_variants)
                    for reason in item.unavailable_reasons
                )
            )
            or "Selected design requirements available; Check setup verifies selected-trial coverage."
        )
        self._invalidate_manifest()
        self._populate_trial_table()

    def _variant_requirement_issues(self, configuration) -> tuple[str, ...]:
        if configuration is None:
            return ()
        issues = []
        for trial_id in self._selected_trial_ids():
            if not self._trial_source_snapshot.get(trial_id):
                issues.append(f"{trial_id}: source hash missing")
            if (
                configuration.static_calibration.source is StaticCalibrationSource.INVESTIGATOR_REVIEWED
                and trial_id not in self._resolver.reviewed_static
            ):
                issues.append(f"{trial_id}: reviewed calibration missing")
            if configuration.functional_axis.source is FunctionalAxisSource.HELD_OUT_SESSION_SHARED:
                artifact = self._resolver.shared_axes.get(self._axis_trial_mapping.get(trial_id))
                if artifact is None:
                    issues.append(f"{trial_id}: protected-axis selection missing")
                elif trial_id in artifact.contributing_trial_ids:
                    issues.append(f"{trial_id}: protected axis includes this evaluated trial")
        return tuple(issues)

    def _proposed_configurations(
        self,
    ) -> tuple[AlgorithmConfiguration, tuple[AlgorithmConfiguration, ...]]:
        study = self._effective_study()
        unavailable = [
            reason
            for item in (study.baseline, *study.selected_variants)
            for reason in item.unavailable_reasons
        ]
        if unavailable:
            raise ValueError("; ".join(dict.fromkeys(unavailable)))
        return study.baseline.configuration, tuple(item.configuration for item in study.variants)

    def _effective_study(self, family=None):
        from cervical_imu_lab.services.methods_study import StudyDraft, StudyEvidence, build_effective_study

        family = ComparisonFamily(family or self.family_combo.currentData())
        parent = self.current_parent_source()
        reviewed = shared = None
        if parent is None:
            try:
                reviewed = self._static_spec(StaticCalibrationSource.INVESTIGATOR_REVIEWED)
            except ValueError:
                pass
            try:
                shared = self._axis_spec(FunctionalAxisSource.HELD_OUT_SESSION_SHARED)
            except ValueError:
                pass
        options = self._grid_values()
        common = None
        if parent is not None:
            parameters = parent.parameters
            branch = parent.context.get("estimator_branch_id", "causal_vqf")
            estimator = {
                "causal_vqf": OrientationEstimator.CAUSAL_VQF_6D,
                "offline_vqf": OrientationEstimator.OFFLINE_VQF,
                "complementary": OrientationEstimator.COMPLEMENTARY,
                "gyro_only": OrientationEstimator.GYRO_ONLY,
            }[branch]
            tau_applicable = estimator in {
                OrientationEstimator.CAUSAL_VQF_6D,
                OrientationEstimator.OFFLINE_VQF,
            }
            self.grid_inputs["grid_tau_acc_s"].setEnabled(tau_applicable)
            self.grid_labels["grid_tau_acc_s"].setText(
                "τAcc values (s)" if tau_applicable else "τAcc — not applicable to this estimator"
            )
            self.grid_inputs["grid_tau_acc_s"].setToolTip(
                "VQF acceleration time constant"
                if tau_applicable
                else "Not applicable to this estimator; only λ and Huber vary"
            )
            nominal_tau = float(parameters.get("tau_acc_s", 3.0))
            if not tau_applicable:
                options["grid_tau_acc_s"] = (nominal_tau,)
            options.update(
                orientation_estimator=estimator,
                nominal_tau_acc_s=nominal_tau,
                nominal_spatial_lambda=float(parameters.get("spatial_smoothness", 0.2)),
                nominal_huber_deg=float(parameters.get("robust_huber_deg", 3.0)),
            )
            geometry_kind = parent.context.get("processing_geometry", {}).get("source_kind", "workbook")
            common = ComparisonCommonConfig(
                reverse_sensor_assignment=bool(parameters.get("reverse_sensor_assignment", False)),
                reference_frame_mode={
                    "C7 body-relative": "base_body_relative",
                    "C7 translated / gravity-aligned": "base_translated_gravity_aligned",
                }[parameters.get("reference_frame", "C7 body-relative")],
                reference_sample_policy={
                    "direction-aware extension": "direction_aware_extension",
                    "trial start": "trial_start",
                    "trial end": "trial_end",
                }.get(parameters.get("geometry_reference"), "direction_aware_extension")
                if geometry_kind != "video_holder_geometry"
                else "mapped_time",
                automatic_static_window_s=float(parameters.get("static_window_s", 0.5)),
                compute_uncertainty=bool(parameters.get("compute_uncertainty", True)),
                uncertainty_stride=int(parameters.get("uncertainty_stride", 1)),
                complementary_gain=float(parameters.get("complementary_gain", 1.8)),
                complementary_acceleration_tolerance_g=float(
                    parameters.get("complementary_acceleration_tolerance_g", 0.18)),
            ).to_spec()
        return build_effective_study(
            StudyDraft(
                family=family,
                static_source=(StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW if parent is not None
                               else StaticCalibrationSource(self.static_combo.currentData())),
                axis_source=(FunctionalAxisSource.SAME_TRIAL if parent is not None
                             else FunctionalAxisSource(self.axis_combo.currentData())),
                reconstruction_mode=ReconstructionMode(self.reconstruction_combo.currentData()),
                selected_variant_ids=self._variant_selections.get(family.value),
                **options,
            ),
            StudyEvidence(
                reviewed_static=reviewed,
                shared_axis=shared,
                nominal_axis=self._axis_spec(FunctionalAxisSource.DECLARED_NOMINAL),
            ),
            common,
        )

    def _grid_values(self):
        values = {}
        for key, editor in self.grid_inputs.items():
            try:
                values[key] = tuple(
                    float(token.strip())
                    for token in editor.text().replace(";", ",").split(",")
                    if token.strip()
                )
            except ValueError as exc:
                raise ValueError("Enter comma-separated numbers for each grid dimension") from exc
        return values

    def _static_spec(self, source: StaticCalibrationSource | str) -> StaticCalibrationSpec:
        source = StaticCalibrationSource(source)
        if source is StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW:
            return StaticCalibrationSpec(source)
        if self._session_evidence_snapshot is not None:
            return self._session_evidence_snapshot.static_spec
        if not self._resolver.reviewed_static:
            raise ValueError("load a reviewed-static evidence JSON first")
        digests = {item.evidence_sha256 for item in self._resolver.reviewed_static.values()}
        if len(digests) != 1:
            raise ValueError("reviewed-static intervals must come from one immutable evidence file")
        return StaticCalibrationSpec(source, evidence_sha256=next(iter(digests)))

    def _axis_spec(self, source: FunctionalAxisSource | str) -> FunctionalAxisSpec:
        source = FunctionalAxisSource(source)
        if source is FunctionalAxisSource.SAME_TRIAL:
            return FunctionalAxisSpec(source)
        if source is FunctionalAxisSource.DECLARED_NOMINAL:
            digest = canonical_sha256(
                {"kind": "declared_nominal_functional_axis", "axis": "Y", "reviewed": True}
            )
            return FunctionalAxisSpec(source, evidence_sha256=digest)
        if not self._resolver.shared_axes:
            raise ValueError("load a protected/shared-axis evidence JSON first")
        return self._axis_selection()[0]

    def _axis_selection(self):
        from cervical_imu_lab.services.methods_evidence import build_axis_selection

        missing = [
            trial_id for trial_id in self._selected_trial_ids() if trial_id not in self._axis_trial_mapping
        ]
        if missing:
            raise ValueError("Select protected-axis evidence for: " + ", ".join(missing))
        return build_axis_selection(
            {trial_id: self._axis_trial_mapping[trial_id] for trial_id in self._selected_trial_ids()},
            self._resolver.shared_axes,
        )

    def _uses_reviewed_static(self, family=None) -> bool:
        if self.current_parent_source() is not None:
            return False
        return (
            (family or self.family_combo.currentData()) == ComparisonFamily.STATIC_CALIBRATION
            or self.static_combo.currentData() == StaticCalibrationSource.INVESTIGATOR_REVIEWED
        )

    def _uses_protected_axes(self, family=None) -> bool:
        if self.current_parent_source() is not None:
            return False
        return (
            (family or self.family_combo.currentData()) == ComparisonFamily.FUNCTIONAL_AXIS
            or self.axis_combo.currentData() == FunctionalAxisSource.HELD_OUT_SESSION_SHARED
        )

    def _selected_evidence_snapshots(self, family=None):
        if self.current_parent_source() is not None:
            video = self._video_reference_snapshot()
            return (self.parent_processing_snapshot(),) + ((video,) if video else ())
        snapshots = []
        if self._uses_reviewed_static(family) and self._session_evidence_snapshot is not None:
            snapshots.append(self._session_evidence_snapshot.manifest_snapshot)
        elif self._uses_reviewed_static(family):
            snapshots.extend(
                item
                for item in self._resolver.evidence_snapshots
                if item.name.startswith("external:reviewed_static:")
            )
        if self._uses_protected_axes(family):
            snapshots.append(self._axis_selection()[2])
        return tuple(snapshots)

    def _selected_trial_ids(self) -> tuple[str, ...]:
        return self._selected_trial_snapshot

    def _scope(self) -> AnalysisScope:
        value = self.scope_combo.currentData()
        kind = ScopeKind.EXPLICIT_TRIALS if value == "data_qc_included" else ScopeKind(value)
        trial_ids = self._selected_trial_ids()
        if kind is ScopeKind.SERIES_DIRECTION:
            first = self._trial_by_id[trial_ids[0]]
            return AnalysisScope(kind, trial_ids, first.series, first.direction)
        return AnalysisScope(kind, trial_ids)

    def _sources_and_inventory(
        self, trial_ids: tuple[str, ...], family=None
    ) -> tuple[tuple[EvidenceDigest, ...], EvidenceInventory]:
        if not hasattr(self.adapter, "comparison_source_digests"):
            raise RuntimeError("injected adapter does not expose comparison source hashes")
        values = dict(self.adapter.comparison_source_digests(trial_ids))
        parent = self.current_parent_source()
        geometry = parent.context.get("processing_geometry") if parent is not None else None
        if geometry is not None:
            from cervical_imu_lab.services.processing_geometry import restore_geometry

            frozen = restore_geometry(geometry)
            values = {key: value for key, value in values.items() if not key.startswith("geometry:")}
            values.update({f"geometry:{key}": value for key, value in frozen.source_hashes().items()})
        sources = [EvidenceDigest(name, digest) for name, digest in sorted(values.items())]
        reviewed_receipts: list[EvidenceDigest] = []
        inherited = self.current_parent_source() is not None
        for trial_id, interval in (() if inherited else self._resolver.reviewed_static.items()):
            sources.append(EvidenceDigest(f"reviewed_static:{trial_id}", interval.evidence_sha256))
            reviewed_receipts.append(EvidenceDigest(trial_id, interval.evidence_sha256))
        for digest in (() if inherited else self._resolver.shared_axes):
            sources.append(EvidenceDigest(f"functional_axis:{digest[:16]}", digest))
        if (not inherited and self._uses_reviewed_static(family)
                and self._session_evidence_snapshot is not None):
            sources.extend(self._session_evidence_snapshot.source_digests())
        if not inherited and self._uses_protected_axes(family):
            sources.extend(self._axis_selection()[1])
        sources.extend(
            EvidenceDigest(item.name, item.sha256) for item in self._selected_evidence_snapshots(family)
        )
        sources.append(
            EvidenceDigest(
                "common_pipeline", self._effective_study(family).common_pipeline.common_pipeline_sha256
            )
        )
        nominal_digest = canonical_sha256(
            {"kind": "declared_nominal_functional_axis", "axis": "Y", "reviewed": True}
        )
        sources.append(EvidenceDigest("declared_nominal:Y", nominal_digest))
        unique = {item.name: item for item in sources}
        inventory = EvidenceInventory(
            reviewed_static_receipts=tuple(reviewed_receipts),
            available_source_names=tuple(unique),
        )
        return tuple(unique[name] for name in sorted(unique)), inventory

    @Slot()
    def _lock_manifest(self) -> None:
        self._checked_batch = ()
        try:
            self.validate_parent_run()
            self.validate_parent_sources()
            scope = self._scope()
            if not hasattr(self.adapter, "comparison_code_identity"):
                raise RuntimeError("injected adapter does not expose comparison code identity")
            families = self.family_combo.checked_data()
            if not families:
                raise ValueError("Select at least one comparison")
            checked = []
            messages = []
            for family in families:
                try:
                    self._validate_current_bindings(family)
                    study = self._effective_study(family)
                    sources, inventory = self._sources_and_inventory(scope.trial_ids, family)
                    manifest = study.build_manifest(
                        scope=scope,
                        sources=sources,
                        code_identity=EvidenceDigest(
                            "comparison_code", self.adapter.comparison_code_identity()
                        ),
                        evidence_snapshots=self._selected_evidence_snapshots(family),
                    )
                    manifest = replace(manifest, parent_run=self.current_parent_run())
                    readiness = preflight_manifest(manifest, inventory)
                    messages.append(
                        f"{_FAMILY_LABELS[manifest.family]}: {readiness.planned_attempt_count} attempts"
                        + (
                            " · " + "; ".join(item.message for item in readiness.issues)
                            if readiness.issues
                            else ""
                        )
                    )
                    if not readiness.ready:
                        raise ValueError("; ".join(item.message for item in readiness.issues))
                    checked.append((manifest, inventory, self._draft_identity(family)))
                except Exception as exc:
                    raise ValueError(f"{_FAMILY_LABELS[ComparisonFamily(family)]}: {exc}") from exc
            self._checked_batch = tuple(checked)
            manifest, inventory, _draft = next(
                (item for item in checked if item[0].family == self.family_combo.currentData()), checked[0]
            )
            readiness = preflight_manifest(manifest, inventory)
            self._manifest = manifest
            self._inventory = inventory
            self.manifest_hash_label.setText(f"Manifest hash: {manifest.manifest_sha256}")
            if readiness.ready:
                warnings = [item.message for item in readiness.issues]
                self.preflight_label.setText(
                    (
                        f"READY · {readiness.planned_attempt_count} attempts"
                        + (" · " + "; ".join(warnings) if warnings else "")
                    )
                    if len(checked) == 1
                    else f"READY · {len(checked)} separate comparison(s)\n" + "\n".join(messages)
                )
                self.preflight_label.setStyleSheet(f"color:{COLORS['teal']};font-weight:650;")
                self.state_badge.setText("CHECKED · READY")
            else:
                self.preflight_label.setText(
                    "NOT READY · " + "; ".join(f"{item.code}: {item.message}" for item in readiness.issues)
                )
                self.preflight_label.setStyleSheet(f"color:{COLORS['red']};font-weight:650;")
                self.state_badge.setText("CHECKED · NOT READY")
            self._update_actions()
        except Exception as exc:
            self._checked_batch = ()
            self._manifest = None
            self._inventory = None
            self.preflight_label.setText(f"NOT READY · {exc}")
            self.preflight_label.setStyleSheet(f"color:{COLORS['red']};font-weight:650;")
            self.state_badge.setText("NOT LOCKED")
            self._update_actions()

    @Slot()
    def _run(self) -> None:
        if self._manifest is None or self._inventory is None or self._thread is not None:
            return
        try:
            self.validate_parent_sources()
            checked = self._checked_batch or ((self._manifest, self._inventory, self._draft_identity()),)
            if self._checked_batch and self.family_combo.checked_data() != tuple(
                manifest.family.value for manifest, _, _ in checked
            ):
                raise ValueError("Comparison selection changed after Check setup; check again")
            for manifest, _inventory, draft in checked:
                self.validate_parent_run(manifest)
                self._validate_current_bindings(manifest.family)
                sources, _fresh_inventory = self._sources_and_inventory(
                    manifest.scope.trial_ids, manifest.family
                )
                if sources != manifest.sources or draft != self._draft_identity(manifest.family):
                    raise ValueError("Sources, settings or evidence changed after Check setup; check again")
                if self.adapter.comparison_code_identity() != manifest.code_identity.sha256:
                    raise ValueError("Implementation changed after Check setup; check again")
        except Exception as exc:
            self._invalidate_manifest()
            self.preflight_label.setText(f"NOT READY · {exc}")
            return
        readiness = preflight_manifest(self._manifest, self._inventory)
        if not readiness.ready:
            QMessageBox.warning(self, "Comparison not ready", self.preflight_label.text())
            return
        if not hasattr(self.adapter, "comparison_execution_adapter"):
            QMessageBox.critical(
                self, "Comparison unavailable", "The numerical adapter has no comparison executor."
            )
            return
        jobs = []
        try:
            for manifest, inventory, draft in checked:
                execution_evidence = ComparisonEvidenceResolver(
                    reviewed_static={} if manifest.parent_run else dict(self._resolver.reviewed_static),
                    shared_axes={} if manifest.parent_run else dict(self._resolver.shared_axes),
                    evidence_snapshots=manifest.evidence_snapshots,
                )
                execution = self.adapter.comparison_execution_adapter(
                    evidence=execution_evidence,
                    common=ComparisonCommonConfig.from_spec(manifest.common_pipeline),
                )
                jobs.append(
                    (OfflineComparisonRunner(execution, cache=self._cache), manifest, inventory, draft)
                )
        except Exception as exc:
            self._invalidate_manifest()
            self.preflight_label.setText(f"NOT READY · No comparisons started: {exc}")
            return
        runner, first, first_inventory, _draft = jobs[0]
        thread = QThread(self)
        worker = _ComparisonWorker(runner, first, first_inventory, jobs=tuple(jobs))
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self._on_progress)
        worker.attemptProgress.connect(self._on_attempt_progress)
        worker.studyStarted.connect(self._batch_study_started)
        worker.completed.connect(self._set_result)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        self._worker = worker
        self._running_manifest_sha256 = first.manifest_sha256
        self._running_draft_identity = jobs[0][3]
        self._running_batch_hashes = {item[1].manifest_sha256 for item in jobs}
        self._batch_study_count = len(jobs)
        self._batch_result_count = 0
        self.progress.setValue(0)
        self.progress_label.setText(f"Starting {len(jobs)} separate comparison(s)")
        self._execution_started = perf_counter()
        self._attempt_counts = None
        self._eta_deadline = None
        self._progress_timer.start()
        self._refresh_execution_timing()
        self.state_badge.setText("RUNNING")
        self._update_result_identity()
        self.set_result_choices(self._available_results)
        self._update_actions()
        thread.start()

    @Slot(str, str)
    def _batch_study_started(self, manifest_sha256, draft_identity):
        if manifest_sha256 in getattr(self, "_running_batch_hashes", ()):
            self._running_manifest_sha256 = manifest_sha256
            self._running_draft_identity = draft_identity
            self._attempt_counts = None
            self._eta_deadline = None

    @Slot()
    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._eta_deadline = None
            self.progress_label.setText("cancellation requested · preserving attempt states")

    @Slot(int, int, float)
    def _on_attempt_progress(self, done, total, eta):
        self._attempt_counts = (done, total)
        self._eta_deadline = None if eta < 0 else perf_counter() + eta
        self._refresh_execution_timing()

    def _refresh_execution_timing(self):
        if not hasattr(self, "_execution_started"):
            return
        elapsed = max(0, int(perf_counter() - self._execution_started))
        counts = getattr(self, "_attempt_counts", None)
        message = f"Elapsed {elapsed // 60} min {elapsed % 60:02d} s"
        if counts is not None:
            message += f" · {counts[0]}/{counts[1]} attempts finished (current study)"
        deadline = getattr(self, "_eta_deadline", None)
        if self._worker is not None and self._worker.cancel_event.is_set():
            message += " · cancelling at a safe checkpoint"
        elif counts is not None and counts[0] == counts[1]:
            message += " · finalizing results"
        elif deadline is None:
            message += " · ETA: measuring completed attempts"
        else:
            remaining = int(deadline - perf_counter())
            message += (f" · Approx. remaining: {remaining // 60} min {remaining % 60:02d} s"
                        " (current study)" if remaining > 0 else " · ETA: re-estimating")
        self.timing_label.setText(message)

    @Slot(float, str)
    def _on_progress(self, value: float, message: str) -> None:
        self.progress.setValue(round(100 * max(0.0, min(1.0, value))))
        self.progress_label.setText(message)
        self.statusMessage.emit(message)

    @Slot(str, object)
    def _set_result(self, manifest_sha256: str, result: ComparisonRunResult) -> None:
        expected = self._running_manifest_sha256 or (
            self._manifest.manifest_sha256 if self._manifest is not None else None
        )
        if manifest_sha256 != expected or result.manifest.manifest_sha256 != manifest_sha256:
            self.statusMessage.emit(
                "Ignored an unrelated comparison completion; it does not match the running study."
            )
            return
        self._batch_result_count = getattr(self, "_batch_result_count", 0) + 1
        if not self.result_matches_parent(result):
            # A RUN may be selected while the worker finishes. Retain the output
            # for its frozen parent, never show it as the newly selected RUN's.
            self.comparisonResultReady.emit(result)
            self.statusMessage.emit("Methods finished for its original RUN; selected RUN is unchanged.")
            return
        self._result = result
        self._displayed_draft_identity = getattr(self, "_running_draft_identity", self._draft_identity())
        if (
            result.manifest.family is ComparisonFamily.FIXED_PARAMETER_GRID
            and self.figure_combo.currentData() == "IMU-C1"
        ):
            self.figure_combo.setCurrentIndex(self.figure_combo.findData("IMU-C3"))
        self.progress.setValue(100)
        self.progress_label.setText(f"{result.state.value} · runtime {result.runtime_seconds:.2f} s")
        self.state_badge.setText(result.state.value.upper())
        self._populate_result()
        self._populate_figure_comparators()
        self.comparisonResultReady.emit(result)
        self._update_actions()

    @Slot(str, str)
    def _on_failed(self, message: str, details: str) -> None:
        self._progress_timer.stop()
        self.state_badge.setText("FAILED")
        self.progress_label.setText(message)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("Comparison execution failed")
        box.setText(message)
        box.setDetailedText(details)
        box.exec()

    @Slot()
    def _thread_finished(self) -> None:
        self._progress_timer.stop()
        elapsed = max(0, int(perf_counter() - getattr(self, "_execution_started", perf_counter())))
        self.timing_label.setText(f"Elapsed {elapsed // 60} min {elapsed % 60:02d} s · worker finished")
        self._thread = None
        self._worker = None
        self._running_manifest_sha256 = None
        self._running_batch_hashes = set()
        if getattr(self, "_batch_study_count", 1) > 1:
            self.progress_label.setText(
                f"Batch ended · {self._batch_result_count}/{self._batch_study_count} "
                "separate study results retained; inspect each receipt's status."
            )
        self._update_actions()
        self._update_result_identity()

    def _populate_result(self) -> None:
        result = self._result
        if result is None:
            return
        if self._rendered_result_key != comparison_execution_key(result):
            self._clear_figure_host()
            self.figure_host_layout.addWidget(
                muted_label("Choose Render to plot the selected executed receipt.")
            )
        self._update_result_identity()
        self.set_result_choices(self._available_results)
        self._update_specification_details()
        self.result_summary.setText(
            f"{result.state.value} · "
            f"{result.completed_count}/{len(result.records)} complete/cached · "
            f"missing {result.missing_count} · failed {result.failed_count}"
        )
        self.attempt_table.setRowCount(len(result.records))
        for row, record in enumerate(result.records):
            values = (
                record.attempt.trial_id,
                record.attempt.role,
                _configuration_label(record.attempt.configuration),
                record.status.value,
                f"{record.runtime_seconds:.3f}",
                record.message,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(record.attempt.configuration.configuration_sha256)
                self.attempt_table.setItem(row, column, item)
        self.attempt_table.resizeColumnsToContents()

    def _populate_figure_comparators(self) -> None:
        self._figure_configurations.clear()
        if self._result is None:
            self.figure_comparator_combo.clear()
            return
        for record in self._result.records:
            if record.attempt.role != "comparator":
                continue
            configuration = record.attempt.configuration
            digest = configuration.configuration_sha256
            self._figure_configurations.setdefault(digest, configuration)
        self._configure_figure_selector()

    def _selected_figure_comparators(self) -> tuple[str, ...]:
        # No hidden or restored subset may prune the complete declared grid.
        return tuple(config.configuration_sha256 for config in self._eligible_figure_configurations(
            str(self.figure_combo.currentData())
        ))

    @Slot()
    def _configure_figure_selector(self) -> None:
        figure_id = str(self.figure_combo.currentData())
        if hasattr(self, "sensitivity_controls"):
            self.sensitivity_controls.hide()
        self.c2_unit_combo.setVisible(figure_id == "IMU-C2")
        configurations = self._eligible_figure_configurations(figure_id)
        if hasattr(self, "sensitivity_summary_row"):
            self.sensitivity_summary_row.setVisible(
                bool(configurations) and self.sensitivity_summary_selection() is not None)
        if figure_id == "IMU-C3" and configurations:
            self.sensitivity_controls.set_grid(configurations)
        self.figure_comparator_combo.clear()
        for configuration in configurations:
            self.figure_comparator_combo.add_check_item(
                _configuration_label(configuration),
                configuration.configuration_sha256,
                checked=True,
            )
        exact_grid = figure_id in {"IMU-C3", "IMU-C4"}
        self.figure_comparator_combo.setEnabled(not exact_grid)
        if not configurations:
            self.figure_selection_note.setText(self._figure_unavailable_reason(figure_id))
            self.figure_selection_note.show()
        elif exact_grid:
            self.figure_comparator_combo.set_all_checked(True)
            self.figure_selection_note.clear()
            self.figure_selection_note.hide()
        else:
            self.figure_selection_note.setText(
                "The locked reference is always included. Any scientifically compatible subset may "
                "be selected; above two comparators the renderer uses small multiples."
            )
            self.figure_selection_note.hide()
        self.figure_comparator_combo.setToolTip(self.figure_selection_note.text())
        if hasattr(self, "render_button"):
            self.render_button.setEnabled(self._result is not None and bool(configurations))
        self._display_selection_changed()

    def _display_selection_changed(self) -> None:
        if hasattr(self, "metrics_table") and self.result_views.currentIndex() == 1:
            self._populate_metrics()

    def _eligible_figure_configurations(self, figure_id: str) -> tuple[AlgorithmConfiguration, ...]:
        """Return only branches that answer the selected figure's declared question."""
        from cervical_imu_lab.services.methods_figures import eligible_configurations

        return eligible_configurations(self._result, figure_id)

    def _figure_unavailable_reason(self, figure_id: str) -> str:
        requirements = {
            "IMU-C2": (
                "Choose Matched orientation estimators; C2 accepts only the matched-prebias "
                "OfflineVQF branch against the causal reference."
            ),
            "IMU-C3": (
                "Execute the declared parameter grid for this RUN/estimator. "
                "C3 displays its joint effects and conditional slices."
            ),
            "IMU-C4": (
                "Execute the declared parameter grid; C4 requires all declared cells."
            ),
            "IMU-C6": "Choose Matched orientation estimators and execute the gyro-only negative control.",
            "IMU-C7": (
                "Choose OfflineVQF bias policy; C7 compares external-prebias and native/raw-gyro "
                "policies within OfflineVQF only."
            ),
        }
        return requirements.get(
            figure_id,
            "The loaded bundle contains no scientifically compatible comparator for this figure.",
        )

    @Slot()
    def _change_c2_unit(self) -> None:
        if self.figure_combo.currentData() == "IMU-C2" and self._result is not None:
            self._render_figure()

    @Slot()
    def _render_figure(self) -> None:
        if self._result is None:
            return
        try:
            from cervical_imu_lab.estimation.comparison_figure_data import (
                adapt_comparison_run_result,
                build_comparison_figure_data,
            )
            from cervical_imu_lab.services.comparison_figure_renderers import (
                render_comparison_figure,
            )

            selected = self._selected_figure_comparators()
            if not selected:
                raise ValueError("select at least one scientifically compatible comparison output")
            dataset = adapt_comparison_run_result(self._result)
            figure_data = build_comparison_figure_data(
                dataset,
                str(self.figure_combo.currentData()),
                comparator_ids=selected,
                c2_unit=str(self.c2_unit_combo.currentData()),
            )
            from cervical_imu_lab.services.sensitivity_views import (
                apply_sensitivity_slice,
                apply_sensitivity_summary,
            )

            figure_data = apply_sensitivity_summary(figure_data, self.sensitivity_summary_selection())
            figure_data = apply_sensitivity_slice(figure_data, self.sensitivity_selection())
            rendered = render_comparison_figure(figure_data)
            if not rendered.rendered or rendered.figure is None:
                raise ValueError(rendered.message)
            figure = rendered.figure
            from .loading_figure_canvas import FigureCanvasQTAgg

            self._clear_figure_host()
            canvas = FigureCanvasQTAgg(figure)
            canvas.setObjectName("imuComparisonFigureCanvas")
            canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            canvas.setMinimumHeight(340)
            self.figure_host_layout.addWidget(canvas)
            self._rendered_result_key = comparison_execution_key(self._result)
        except Exception as exc:
            self._clear_figure_host()
            label = QLabel(f"Figure unavailable: {exc}")
            label.setWordWrap(True)
            label.setProperty("muted", True)
            self.figure_host_layout.addWidget(label)

    def _clear_figure_host(self) -> None:
        self._rendered_result_key = None
        while self.figure_host_layout.count():
            item = self.figure_host_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def sensitivity_selection(self):
        # Methods shows joint effects only. Slice machinery remains available for
        # previously saved publication specifications, without changing their evidence.
        return None

    def sensitivity_summary_selection(self):
        if self.figure_combo.currentData() != "IMU-C3" or self._result is None:
            return None
        if any(item.name == "methods:video_reference" for item in self._result.manifest.evidence_snapshots):
            return None  # Video closeness uses its independently defined absolute estimand.
        return self.sensitivity_summary_combo.currentData()

    def _sensitivity_summary_changed(self):
        if self.sensitivity_summary_selection() is None:
            return
        if self.result_views.currentIndex() == 1:
            self._populate_metrics()
        # Redraw only an already rendered view. Otherwise retain explicit Render
        # so restoring a session cannot trigger expensive hidden figure work.
        if self._rendered_result_key is not None:
            self._render_figure()

    def _sensitivity_view_changed(self):
        self._clear_figure_host()
        self.figure_host_layout.addWidget(
            muted_label("Choose Render to view this slice of the same saved grid.")
        )
        if self.result_views.currentIndex() == 1:
            self._populate_metrics()

    @Slot()
    def _export_bundle(self) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export immutable IMU comparison bundle",
            str(Path.cwd() / f"{self._result.manifest.run_id}.zip"),
            "ZIP bundle (*.zip)",
        )
        if path:
            from .session_save_io import SessionSaveIO

            with SessionSaveIO(self.window()) as io:
                output = io.run(
                    "Exporting verified Methods result", export_comparison_bundle, self._result, path)
            self.statusMessage.emit(f"Comparison bundle exported: {output}")

    @Slot()
    def _import_bundle(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load immutable IMU comparison bundle",
            str(Path.cwd()),
            "Methods bundle (*.imucmp *.zip)",
        )
        if not path:
            return
        try:
            from .session_save_io import SessionSaveIO

            with SessionSaveIO(self.window()) as io:
                result = io.run("Loading verified Methods result", load_comparison_bundle, path)
        except Exception as exc:
            QMessageBox.critical(self, "Invalid comparison bundle", str(exc))
            return
        if not self.result_matches_parent(result):
            self.comparisonResultReady.emit(result)
            self.statusMessage.emit(
                "Imported Methods evidence retained, but it is not attached to the selected main RUN."
            )
            return
        self._result = result
        self._displayed_draft_identity = None
        self._populate_result()
        self._populate_figure_comparators()
        self.comparisonResultReady.emit(result)
        self._update_actions()

    def _reload_evidence(
        self, *, reviewed_static_path=None, shared_axes_paths=None, replace_static=False
    ) -> None:
        try:
            reviewed_path = (
                self._reviewed_static_path if reviewed_static_path is None else reviewed_static_path
            )
            axes_paths = self._shared_axes_paths if shared_axes_paths is None else shared_axes_paths
            resolver = ComparisonEvidenceResolver.from_json_files(
                reviewed_static_path=reviewed_path,
                shared_axes_paths=axes_paths,
            )
            resolver = ComparisonEvidenceResolver(
                reviewed_static=resolver.reviewed_static,
                shared_axes={**self._resolver.shared_axes, **resolver.shared_axes},
                evidence_snapshots=resolver.evidence_snapshots,
            )
            if self._session_evidence_snapshot is not None and not replace_static:
                resolver = self._session_evidence_snapshot.to_resolver(resolver)
            # Imported files are parsed before changing any selected evidence or persisted path.
            self._resolver = resolver
            self._reviewed_static_path = reviewed_path
            self._shared_axes_paths = axes_paths
            if replace_static:
                self._session_evidence_snapshot = None
            self.evidence_label.setText(
                f"Reviewed static: {len(self._resolver.reviewed_static)} trials · "
                f"shared-axis artifacts: {len(self._resolver.shared_axes)}"
            )
            self._refresh_family_choices()
            self.register_saved_axes({})
        except Exception as exc:
            QMessageBox.critical(self, "Invalid comparison evidence", str(exc))

    def _invalidate_manifest(self) -> None:
        self.refresh_video_reference()
        self._checked_batch = ()
        self._manifest = None
        self._inventory = None
        if hasattr(self, "manifest_hash_label"):
            self.manifest_hash_label.setText("Manifest hash: —")
            self.preflight_label.setText("Not evaluated")
            self.preflight_label.setStyleSheet("")
            self.state_badge.setText("NEEDS CHECK")
            self._update_actions()
            self._update_result_identity()
            self._update_specification_details()

    def _update_specification_details(self) -> None:
        if not hasattr(self, "specification_details"):
            return
        manifest = self._result.manifest if self._result else None
        details = {"executed_manifest": {
            **manifest._base_dict(), "manifest_sha256": manifest.manifest_sha256,
            "evidence_snapshots": [{"name": item.name, "sha256": item.sha256}
                                   for item in manifest.evidence_snapshots],
        } if manifest else None}
        if hasattr(self, "_legacy_methods_intent"):
            details["legacy_draft_intent_requires_explicit_check"] = self._legacy_methods_intent
        self.specification_details.setText(json.dumps(details, indent=2))

    def _update_actions(self) -> None:
        self.trial_details.setVisible(self.show_trials_button.isChecked())
        self.show_trials_button.setText(
            "Hide trial selection" if self.show_trials_button.isChecked() else "Show trial selection")
        busy = self._thread is not None
        if hasattr(self, "run_button"):
            self.run_button.setEnabled(
                not busy
                and self._manifest is not None
                and self._inventory is not None
                and preflight_manifest(self._manifest, self._inventory).ready
            )
            self.cancel_button.setEnabled(busy)
            self.lock_button.setEnabled(not busy)
            self.export_button.setEnabled(not busy and self._result is not None)
            self.import_button.setEnabled(not busy)
            self.render_button.setEnabled(
                self._result is not None and self.figure_comparator_combo.model().rowCount() > 0
            )
            for widget in (
                self.scope_combo,
                self.scope_detail_combo,
                self.family_combo,
                self.mode_combo,
                self.static_combo,
                self.axis_combo,
                self.reconstruction_combo,
                self.comparator_list,
            ):
                widget.setEnabled(not busy)
            self.scope_detail_combo.setEnabled(
                not busy and self.scope_combo.currentData() == ScopeKind.SERIES_DIRECTION
            )
            for key, widget in (
                ("static_calibration", self.static_combo),
                ("functional_axis", self.axis_combo),
                ("reconstruction", self.reconstruction_combo),
            ):
                widget.setEnabled(not busy and getattr(self, "_setting_editability", {}).get(key, True))
            for widget in (
                self.trial_table,
                self.variant_table,
                self.refresh_trials_button,
                self.use_session_reviews_button,
                self.axis_artifact_combo,
                self.axis_mapping_table,
                self.apply_axis_button,
            ):
                widget.setEnabled(not busy)

    def _snapshot_scope_detail(self, *_args) -> None:
        value = self.scope_detail_combo.currentData()
        ids = (value,) if isinstance(value, str) else tuple(value or ())
        self._selected_trial_snapshot = tuple(dict.fromkeys(str(item) for item in ids))
        self._trial_source_snapshot = {}
        if self._session_context_provider:
            context = self._session_context_provider()
            self._trial_source_snapshot = {
                trial_id: context.get("source_hashes", {}).get(trial_id, "")
                for trial_id in self._selected_trial_snapshot
            }
        elif hasattr(self.adapter, "comparison_source_digests"):
            digests = self.adapter.comparison_source_digests(self._selected_trial_snapshot)
            self._trial_source_snapshot = {
                trial_id: digests.get(f"trial:{trial_id}", "") for trial_id in self._selected_trial_snapshot
            }
        self._populate_trial_table()
        self._populate_axis_mapping()
        self._invalidate_manifest()

    def _populate_trial_table(self) -> None:
        if not hasattr(self, "trial_table"):
            return
        known = list(self.trials)
        missing = set(self._selected_trial_snapshot) - set(self._trial_by_id)
        self.trial_table.blockSignals(True)
        self.trial_table.setRowCount(len(known) + len(missing))
        for row, trial in enumerate(known):
            selected = QTableWidgetItem()
            selected.setData(Qt.ItemDataRole.UserRole, trial.trial_id)
            selected.setCheckState(
                Qt.CheckState.Checked
                if trial.trial_id in self._selected_trial_snapshot
                else Qt.CheckState.Unchecked
            )
            self.trial_table.setItem(row, 0, selected)
            for col, text in enumerate(
                (
                    trial.trial_id,
                    f"{trial.series} / {trial.direction}",
                    self._trial_requirement_status(trial.trial_id),
                ),
                1,
            ):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.trial_table.setItem(row, col, item)
        for row, trial_id in enumerate(sorted(missing), len(known)):
            selected = QTableWidgetItem()
            selected.setData(Qt.ItemDataRole.UserRole, trial_id)
            selected.setCheckState(Qt.CheckState.Checked)
            self.trial_table.setItem(row, 0, selected)
            for column, value in enumerate((trial_id, "Unavailable", "Missing registered trial/source"), 1):
                self.trial_table.setItem(row, column, QTableWidgetItem(value))
        self.trial_table.blockSignals(False)
        selected_count = len(self._selected_trial_snapshot)
        self.trial_summary.setText(
            f"{selected_count} trial{'s' if selected_count != 1 else ''} selected"
            + (f" · Missing trials: {', '.join(sorted(missing))}" if missing else "")
        )
        if hasattr(self, "_study") and hasattr(self, "shared_settings_summary"):
            from .methods_shared_settings import settings_summary

            self.shared_settings_summary.setText(
                settings_summary(self._study, self.current_parent_source(), self._selected_trial_ids()))
        self._filter_trials()

    def _trial_requirement_status(self, trial_id: str) -> str:
        if trial_id not in self._selected_trial_snapshot:
            return "Registered; not selected"
        states = ["Source bound" if self._trial_source_snapshot.get(trial_id) else "Source hash missing"]
        if self._uses_reviewed_static():
            interval = self._resolver.reviewed_static.get(trial_id)
            if interval is None:
                states.append("Reviewed calibration missing")
            elif self._session_evidence_snapshot is None:
                states.append("External reviewed interval; no session acceptance inferred")
            else:
                receipt = next(
                    (item for item in self._session_evidence_snapshot.receipts if item.trial_id == trial_id),
                    None,
                )
                if receipt is None:
                    states.append("Session review receipt missing")
                elif receipt.review.scope.source_sha256 != self._trial_source_snapshot.get(trial_id):
                    states.append("Review/source mismatch")
                elif receipt.review.acceptance is None:
                    states.append("Reviewed request; no core acceptance reference")
                else:
                    states.append("Reviewed request with core acceptance reference")
        if self._uses_protected_axes():
            digest = self._axis_trial_mapping.get(trial_id)
            artifact = self._resolver.shared_axes.get(digest)
            if artifact is None:
                states.append("Protected-axis selection missing/unavailable")
            elif trial_id in artifact.contributing_trial_ids:
                states.append("INVALID: evaluated trial contributes to protected axis")
            else:
                states.append(f"Protected axis selected: {digest[:10]}")
        states.append("Check required")
        return "; ".join(states)

    def _filter_trials(self, *_args) -> None:
        value = self.trial_filter.text().casefold()
        for row in range(self.trial_table.rowCount()):
            text = " ".join(self.trial_table.item(row, col).text() for col in (1, 2)).casefold()
            self.trial_table.setRowHidden(row, value not in text)

    def _trial_selection_changed(self, *_args) -> None:
        ids = tuple(
            self.trial_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            for row in range(self.trial_table.rowCount())
            if self.trial_table.item(row, 0).checkState() == Qt.CheckState.Checked
        )
        self.scope_combo.blockSignals(True)
        self.scope_combo.setCurrentIndex(self.scope_combo.findData(ScopeKind.EXPLICIT_TRIALS))
        self.scope_combo.blockSignals(False)
        self._selected_trial_snapshot = ids
        self._refresh_scope_choices()

    def _select_visible_trials(self, included: bool) -> None:
        self.trial_table.blockSignals(True)
        for row in range(self.trial_table.rowCount()):
            if not self.trial_table.isRowHidden(row):
                self.trial_table.item(row, 0).setCheckState(
                    Qt.CheckState.Checked if included else Qt.CheckState.Unchecked
                )
        self.trial_table.blockSignals(False)
        self._trial_selection_changed()

    def _variant_changed(self, *_args) -> None:
        if ComparisonFamily(self.family_combo.currentData()) is ComparisonFamily.FIXED_PARAMETER_GRID:
            self._refresh_family_choices()
            return
        selected = tuple(
            self.variant_table.item(row, 0).data(Qt.ItemDataRole.UserRole)
            for row in range(1, self.variant_table.rowCount())
            if self.variant_table.item(row, 0).checkState() == Qt.CheckState.Checked
        )
        self._variant_selections[str(self.family_combo.currentData())] = selected
        self._refresh_family_choices()

    def _comparator_changed(self, *_args) -> None:
        self._variant_selections[str(self.family_combo.currentData())] = tuple(
            self.comparator_list.item(row).data(Qt.ItemDataRole.UserRole + 1)
            for row in range(self.comparator_list.count())
            if self.comparator_list.item(row).checkState() == Qt.CheckState.Checked
        )
        self._invalidate_manifest()

    def bind_session_evidence(self, *, context_provider, review_provider, review_validator) -> None:
        self._session_context_provider = context_provider
        self._session_review_provider = review_provider
        self._session_review_validator = review_validator
        self.use_session_reviews_button.clicked.connect(self._use_session_reviews)

    def _use_session_reviews(self) -> None:
        try:
            snapshot = self._session_review_provider(self._selected_trial_ids())
            self._session_evidence_snapshot = snapshot
            self._resolver = snapshot.to_resolver(self._resolver)
            self._refresh_family_choices()
            self.evidence_label.setText(snapshot.status_summary)
        except Exception as exc:
            self.evidence_label.setText(f"Session reviews unavailable: {exc}")
            self._invalidate_manifest()

    def external_evidence_changed(self, *_args) -> None:
        if self._uses_reviewed_static() and self._session_evidence_snapshot is not None:
            errors = self._session_review_validator(self._session_evidence_snapshot)
            if errors:
                self._invalidate_manifest()
                self.evidence_label.setText("Stale session review snapshot: " + "; ".join(errors))

    def register_saved_axes(self, mapping) -> None:
        self._resolver = ComparisonEvidenceResolver(
            reviewed_static=self._resolver.reviewed_static,
            shared_axes={**self._resolver.shared_axes, **mapping},
            evidence_snapshots=self._resolver.evidence_snapshots,
        )
        self.axis_artifact_combo.blockSignals(True)
        self.axis_artifact_combo.clear()
        self.axis_artifact_combo.addItem("Select saved axis calibration…", None)
        for digest, artifact in sorted(self._resolver.shared_axes.items()):
            self.axis_artifact_combo.addItem(
                f"{digest[:12]} · contributors: {', '.join(artifact.contributing_trial_ids)}", digest
            )
            self.axis_artifact_combo.setItemData(
                self.axis_artifact_combo.count() - 1,
                self._axis_artifact_details(digest),
                Qt.ItemDataRole.ToolTipRole,
            )
        self.axis_artifact_combo.setCurrentIndex(
            max(0, self.axis_artifact_combo.findData(self._selected_axis_digest))
        )
        self.axis_artifact_combo.blockSignals(False)
        self._populate_axis_mapping()

    def _select_axis_artifact(self, *_args) -> None:
        self._selected_axis_digest = self.axis_artifact_combo.currentData()
        self.axis_artifact_combo.setToolTip(self._axis_artifact_details(self._selected_axis_digest))

    def _axis_artifact_details(self, digest) -> str:
        artifact = self._resolver.shared_axes.get(digest)
        if artifact is None:
            return "No saved protected/shared-axis artifact selected; no axis will be estimated here."
        return json.dumps(
            {
                "sha256": digest,
                "sensors_in_order": list(artifact.sensor_ids),
                "coordinate_frame": "sensor_local_xyz",
                "contributing_trials": list(artifact.contributing_trial_ids),
                "provenance": artifact.provenance or "Creation/source/configuration metadata unavailable",
                "original_bytes_retained": artifact.source_bytes is not None,
            },
            indent=2,
        )

    def _apply_axis_to_trials(self) -> None:
        if self._selected_axis_digest is not None:
            self._axis_trial_mapping.update(
                {trial_id: self._selected_axis_digest for trial_id in self._selected_trial_ids()}
            )
            self._populate_axis_mapping()
            self._refresh_family_choices()

    def _axis_mapping_choices(self, selected=None):
        choices = [("Select artifact…", None)] + [
            (f"{digest[:12]} · contributors {', '.join(artifact.contributing_trial_ids)}", digest)
            for digest, artifact in sorted(self._resolver.shared_axes.items())
        ]
        if selected and selected not in self._resolver.shared_axes:
            choices.append((f"Unavailable: {selected[:12]}", selected))
        return choices

    @loading_stage("Update Methods axis selectors", nested_only=True, observe=False)
    def _populate_axis_mapping(self) -> None:
        if not hasattr(self, "axis_mapping_table"):
            return
        # This legacy inspection table is normally hidden. Cheap items retain
        # exact display state; a delegate creates only the actively edited combo.
        # Scientific requests/session capture always use _axis_trial_mapping.
        trials = self._selected_trial_ids()
        table = self.axis_mapping_table
        updates = table.updatesEnabled()
        table.setUpdatesEnabled(False)
        try:
            with QSignalBlocker(table):
                existing = tuple(
                    table.item(row, 0).text() if table.item(row, 0) is not None else None
                    for row in range(table.rowCount())
                )
                if existing != tuple(trials):
                    table.setRowCount(0)
                    table.setRowCount(len(trials))
                labels = {digest: label for label, digest in self._axis_mapping_choices()}
                details = {}
                for row, trial_id in enumerate(trials):
                    if table.item(row, 0) is None:
                        identity = QTableWidgetItem(trial_id)
                        identity.setFlags(identity.flags() & ~Qt.ItemFlag.ItemIsEditable)
                        table.setItem(row, 0, identity)
                    item = table.item(row, 1)
                    if item is None:
                        item = QTableWidgetItem()
                        table.setItem(row, 1, item)
                    selected = self._axis_trial_mapping.get(trial_id)
                    label = labels.get(selected, f"Unavailable: {str(selected)[:12]}")
                    if item.text() != label:
                        item.setText(label)
                    if item.data(Qt.ItemDataRole.UserRole) != selected:
                        item.setData(Qt.ItemDataRole.UserRole, selected)
                    if selected not in details:
                        details[selected] = self._axis_artifact_details(selected)
                    item.setToolTip(details[selected])
        finally:
            table.setUpdatesEnabled(updates)

    def _axis_trial_changed(self, trial_id, digest) -> None:
        if digest:
            self._axis_trial_mapping[trial_id] = digest
        else:
            self._axis_trial_mapping.pop(trial_id, None)
        self._refresh_family_choices()
        self._populate_trial_table()

    def _validate_current_bindings(self, family=None) -> None:
        if not self._selected_trial_ids():
            raise ValueError("Trials: select at least one trial")
        if set(self._selected_trial_ids()) - set(self._trial_by_id):
            raise ValueError("Trials: selected source is unavailable; revise the explicit selection")
        if (
            self._uses_reviewed_static(family)
            and self._session_evidence_snapshot is not None
            and hasattr(self, "_session_review_validator")
        ):
            errors = self._session_review_validator(self._session_evidence_snapshot)
            if errors:
                raise ValueError("Session calibration reviews: " + "; ".join(errors))
        if hasattr(self.adapter, "comparison_source_digests"):
            current = self.adapter.comparison_source_digests(self._selected_trial_ids())
            for trial_id in self._selected_trial_ids():
                digest = self._trial_source_snapshot.get(trial_id)
                if not digest:
                    raise ValueError(
                        f"Trials: {trial_id} has no bound source hash; refresh selection explicitly"
                    )
                if current.get(f"trial:{trial_id}") != digest:
                    raise ValueError(f"Trials: {trial_id} source changed; refresh selection explicitly")
        if hasattr(self.adapter, "validate_comparison_inputs"):
            self.adapter.validate_comparison_inputs(self._selected_trial_ids(), self._trial_source_snapshot)

    def set_result_choices(self, results) -> None:
        """Present host-owned retained results; this is not a second persistence catalogue."""
        self._available_results = normalize_execution_registry(results)
        if self._result is not None:
            self._available_results.setdefault(comparison_execution_key(self._result), self._result)
            self._unavailable_result_id = None
        selected = comparison_execution_key(self._result) if self._result else self._unavailable_result_id
        self.executed_result_combo.blockSignals(True)
        self.executed_result_combo.clear()
        self.executed_result_combo.addItem("Select an executed study…", None)
        # Number receipts in retained insertion order, before grouping matching
        # sources first. Switching the top-bar RUN must not renumber studies.
        counts = {}
        labels = {}
        for identity, result in self._available_results.items():
            parent = result.manifest.parent_run
            root = parent.name.split("::", 1)[0] if parent else None
            counts[root] = counts.get(root, 0) + 1
            source = self.study_source_label(result, include_branch=False) if parent else "Unlinked study"
            labels[identity] = f"{source}-{counts[root]}"
        choices = sorted(
            self._available_results.items(), key=lambda pair: not self.result_matches_parent(pair[1])
        )
        for identity, result in choices:
            historical = not self.result_matches_parent(result)
            self.executed_result_combo.addItem(
                labels[identity],
                identity,
            )
            parent = result.manifest.parent_run
            self.executed_result_combo.setItemData(
                self.executed_result_combo.count() - 1,
                ("Historical study: not calculated for the selected RUN.\n" if historical else "")
                + f"{_FAMILY_LABELS[result.manifest.family]}\n"
                f"Source: {self.study_source_label(result)}\n"
                f"Original parent: {parent.name if parent else 'not recorded'}\n"
                f"Parent SHA-256: {parent.sha256 if parent else 'not recorded'}\nExecution: {identity}",
                Qt.ItemDataRole.ToolTipRole,
            )
        if (
            selected is not None
            and selected not in self._available_results
            and not hasattr(self, "_parent_run_provider")
        ):
            self.executed_result_combo.addItem(f"Unavailable executed receipt: {selected}", selected)
        self.executed_result_combo.setCurrentIndex(max(0, self.executed_result_combo.findData(selected)))
        self.executed_result_combo.blockSignals(False)
        if (self._result is None and selected in self._available_results
                and (self.result_matches_parent(self._available_results[selected])
                     or self.historical_view_allowed(self._available_results[selected]))):
            self._select_saved_result()

    def _select_saved_result(self, *_args) -> None:
        identity = self.executed_result_combo.currentData()
        if identity is None:
            return
        result = self._available_results.get(identity)
        if result is not None and not self.result_matches_parent(result):
            parent = self.current_parent_run()
            self._historical_view = {
                "execution_key": identity,
                "view_parent": parent.to_dict() if parent else None,
            }
        else:
            self._historical_view = None
        if result is None:
            self._result = None
            self._unavailable_result_id = identity
            self._update_result_identity()
            self.executed_identity.setText(f"Unavailable executed study: {identity}")
            return
        self._result = result
        self._unavailable_result_id = None
        self._displayed_draft_identity = None
        self._populate_result()
        self._populate_figure_comparators()
        self._clear_figure_host()
        self.figure_host_layout.addWidget(muted_label("Select a figure to render this executed study."))
        self._metric_tables = ()
        self.metrics_table.setRowCount(0)
        if self.result_views.currentIndex() == 1:
            self._populate_metrics()
        self._update_actions()

    def _draft_identity(self, family=None) -> str:
        study = self._effective_study(family)
        return canonical_sha256(
            {
                "family": str(family or self.family_combo.currentData()),
                "trials": self._selected_trial_ids(),
                "comparison_reference": self.comparison_reference_combo.currentData(),
                "video_reference_bindings": self._video_reference_selection_identity(),
                "sources": self._trial_source_snapshot,
                "effective": [
                    (
                        item.variant_id,
                        item.configuration.configuration_sha256
                        if item.configuration
                        else item.unavailable_reasons,
                    )
                    for item in (study.baseline, *study.selected_variants)
                ],
                "axis_mapping": {
                    trial: self._axis_trial_mapping.get(trial) for trial in self._selected_trial_ids()
                }
                if self._uses_protected_axes(family)
                else {},
                "reviews": getattr(self._session_evidence_snapshot, "snapshot_sha256", None)
                if self._uses_reviewed_static(family)
                else None,
            }
        )

    def _update_result_identity(self) -> None:
        if not hasattr(self, "executed_identity"):
            return
        historical = self._result is not None and not self.result_matches_parent(self._result)
        if self._result is None:
            self.executed_result_combo.setToolTip("")
            self.executed_identity.setText(
                f"Unavailable executed receipt: {self._unavailable_result_id}"
                if self._unavailable_result_id
                else "No executed study selected"
            )
            self.draft_difference_label.setText("")
            self.draft_difference_label.hide()
            return
        manifest = self._result.manifest
        self.executed_identity.setText(
            ("Historical study · Not calculated for the selected RUN.\n" if historical else "")
            + f"Executed: {_FAMILY_LABELS[manifest.family]} · {manifest.run_id} · "
            f"source {self.study_source_label(self._result)} · "
            f"manifest {manifest.manifest_sha256[:12]} · "
            f"receipt {comparison_execution_sha256(self._result)[:10]}"
        )
        self.executed_result_combo.setToolTip(self.executed_identity.text())
        try:
            different = self._displayed_draft_identity != self._draft_identity()
        except (ValueError, KeyError):
            different = True  # Incomplete editing never destroys displayed evidence.
        self.draft_difference_label.setText(
            ("Setup differs from displayed result. " if different else "")
            + ("A new study is running; showing the previously selected result." if self._thread else "")
        )
        self.draft_difference_label.setVisible(bool(self.draft_difference_label.text()))

    def _result_view_changed(self, index) -> None:
        if index == 1:
            self._populate_metrics()

    def _populate_metrics(self) -> None:
        self._metric_tables = ()
        try:
            if self._result is None:
                raise ValueError("No executed study selected")
            from cervical_imu_lab.estimation.comparison_figure_data import (
                adapt_comparison_run_result,
                build_comparison_figure_data,
            )

            data = build_comparison_figure_data(
                adapt_comparison_run_result(self._result),
                str(self.figure_combo.currentData()),
                comparator_ids=self._selected_figure_comparators(),
                c2_unit=str(self.c2_unit_combo.currentData()),
            )
            from cervical_imu_lab.services.sensitivity_views import (
                apply_sensitivity_slice,
                apply_sensitivity_summary,
            )

            data = apply_sensitivity_summary(data, self.sensitivity_summary_selection())
            self._metric_tables = apply_sensitivity_slice(data, self.sensitivity_selection()).tables
            self.metrics_identity.setText(
                f"{self._result.manifest.run_id} · {self.figure_combo.currentData()} · "
                "Existing figure-data tables; null is unavailable, never zero. "
                "Sample counts and metric definitions are retained in their original columns."
            )
        except Exception as exc:
            self.metrics_identity.setText(f"Metrics unavailable: {exc}")
        self.metrics_table_combo.blockSignals(True)
        self.metrics_table_combo.clear()
        for index, table in enumerate(self._metric_tables):
            self.metrics_table_combo.addItem(table.name, index)
        self.metrics_table_combo.blockSignals(False)
        self._show_metrics_table()

    def _show_metrics_table(self, *_args) -> None:
        self.metrics_table.clear()
        index = self.metrics_table_combo.currentData()
        if index is None:
            self.metrics_table.setRowCount(0)
            self.metrics_table.setColumnCount(0)
            return
        table = self._metric_tables[index]
        self.metrics_table.setColumnCount(len(table.columns))
        self.metrics_table.setHorizontalHeaderLabels(
            tuple(
                f"{name} ({unit})" if unit else name
                for name, unit in zip(table.columns, table.units, strict=True)
            )
        )
        self.metrics_table.setRowCount(len(table.rows))
        for row, values in enumerate(table.rows):
            for column, value in enumerate(values):
                self.metrics_table.setItem(
                    row, column, QTableWidgetItem("Unavailable" if value is None else str(value))
                )

    def capture_methods_state(self) -> dict:
        return {
            **(
                {"legacy_intent": self._legacy_methods_intent}
                if hasattr(self, "_legacy_methods_intent")
                else {}
            ),
            "schema": "methods_workspace.v1",
            "family": str(self.family_combo.currentData()),
            "selected_families": list(self.family_combo.checked_data()),
            "parameter_grid": {key: editor.text() for key, editor in self.grid_inputs.items()},
            "target_estimator_branch": self.target_branch_combo.currentData(),
            "comparison_reference": self.comparison_reference_combo.currentData(),
            "preset": str(self.scope_combo.currentData()),
            "trial_ids": list(self._selected_trial_ids()),
            "trial_sources": dict(self._trial_source_snapshot),
            "variant_selections": self._variant_selections,
            "static_source": str(self.static_combo.currentData()),
            "axis_source": str(self.axis_combo.currentData()),
            "reconstruction": str(self.reconstruction_combo.currentData()),
            "axis_digest": self._selected_axis_digest,
            "axis_mapping": dict(self._axis_trial_mapping),
            "session_evidence": self._session_evidence_snapshot.to_dict()
            if self._session_evidence_snapshot
            else None,
            "displayed_result_id": comparison_execution_key(self._result)
            if self._result
            else self._unavailable_result_id,
            "historical_view": self._historical_view
            if self.historical_view_allowed(self._result) else None,
            "displayed_draft_identity": self._displayed_draft_identity,
            "view": ("plots", "metrics", "run_details")[self.result_views.currentIndex()],
            "figure_id": str(self.figure_combo.currentData()),
            "c2_unit": str(self.c2_unit_combo.currentData()),
            "sensitivity_slice": self.sensitivity_controls.selection(),
            "sensitivity_summary": self.sensitivity_summary_combo.currentData(),
            "displayed_branches": list(self._selected_figure_comparators()),
            "setup_width": self._setup_width,
            "setup_collapsed": self.comparison_splitter.sizes()[0] == 0,
        }

    def restore_methods_state(self, payload: dict) -> None:
        self._historical_view = payload.get("historical_view")
        if payload.get("schema") != "methods_workspace.v1":
            raise ValueError("Unsupported Methods workspace state")
        self.comparison_reference_combo.blockSignals(True)
        self.comparison_reference_combo.setCurrentIndex(max(0, self.comparison_reference_combo.findData(
            payload.get("comparison_reference", "processing_run"))))
        self.comparison_reference_combo.blockSignals(False)
        for key, editor in self.grid_inputs.items():
            if key in payload.get("parameter_grid", {}):
                editor.setText(payload["parameter_grid"][key])
        selected_branch = payload.get("target_estimator_branch")
        if selected_branch is not None:
            self.target_branch_combo.blockSignals(True)
            index = self.target_branch_combo.findData(selected_branch)
            if index < 0:
                self.target_branch_combo.addItem(selected_branch, selected_branch)
                index = self.target_branch_combo.count() - 1
            self.target_branch_combo.setCurrentIndex(index)
            self.target_branch_combo.blockSignals(False)
        if "legacy_intent" in payload:
            self._legacy_methods_intent = payload["legacy_intent"]
        elif hasattr(self, "_legacy_methods_intent"):
            del self._legacy_methods_intent
        for widget, key in (
            (self.family_combo, "family"),
            (self.scope_combo, "preset"),
            (self.static_combo, "static_source"),
            (self.axis_combo, "axis_source"),
            (self.reconstruction_combo, "reconstruction"),
        ):
            widget.blockSignals(True)
            widget.setCurrentIndex(max(0, widget.findData(payload[key])))
            widget.blockSignals(False)
        self._selected_trial_snapshot = tuple(payload["trial_ids"])
        self.family_combo.set_checked_data([ComparisonFamily.FIXED_PARAMETER_GRID])
        if len(self._selected_trial_snapshot) != len(set(self._selected_trial_snapshot)):
            raise ValueError("Saved Methods selection contains duplicate trial identities")
        self._trial_source_snapshot = dict(payload.get("trial_sources", {}))
        self.scope_detail_combo.blockSignals(True)
        self.scope_detail_combo.clear()
        if self.scope_combo.currentData() == ScopeKind.SERIES_DIRECTION:
            pairs = {}
            for trial in self.trials:
                pairs.setdefault((trial.series, trial.direction), []).append(trial.trial_id)
            for (series, direction), trial_ids in sorted(pairs.items()):
                self.scope_detail_combo.addItem(
                    f"{series} · {direction} · N={len(trial_ids)}", tuple(trial_ids)
                )
            index = self.scope_detail_combo.findData(self._selected_trial_snapshot)
            if index < 0:
                self.scope_detail_combo.addItem(
                    "Restored exact series snapshot", self._selected_trial_snapshot
                )
                index = self.scope_detail_combo.count() - 1
            self.scope_detail_combo.setCurrentIndex(index)
        else:
            value = (
                (self._selected_trial_snapshot[0] if self._selected_trial_snapshot else "")
                if self.scope_combo.currentData() == ScopeKind.CURRENT_TRIAL
                else self._selected_trial_snapshot
            )
            self.scope_detail_combo.addItem(
                "Restored snapshot: " + ", ".join(self._selected_trial_snapshot), value
            )
        self.scope_detail_combo.blockSignals(False)
        self._variant_selections = {
            key: tuple(value) for key, value in payload.get("variant_selections", {}).items()
        }
        self._selected_axis_digest = payload.get("axis_digest")
        self._axis_trial_mapping = dict(payload.get("axis_mapping", {}))
        self._displayed_draft_identity = payload.get("displayed_draft_identity")
        self._unavailable_result_id = payload.get("displayed_result_id") if self._result is None else None
        self.set_result_choices(self._available_results)
        self._setup_width = max(250, int(payload.get("setup_width", 380)))
        self._populate_trial_table()
        self._populate_axis_mapping()
        self.attempts_card.show()
        self._refresh_family_choices()
        self.figure_combo.setCurrentIndex(
            max(0, self.figure_combo.findData(payload.get("figure_id", "IMU-C3")))
        )
        self.c2_unit_combo.setCurrentIndex(self.c2_unit_combo.findData(payload.get("c2_unit", "deg")))
        self.sensitivity_controls.set_selection(payload.get("sensitivity_slice"))
        from cervical_imu_lab.services.sensitivity_views import SensitivitySummary

        summary = SensitivitySummary(payload.get("sensitivity_summary", SensitivitySummary.ABSOLUTE))
        summary_changed = self.sensitivity_summary_combo.currentData() != summary.value
        with QSignalBlocker(self.sensitivity_summary_combo):
            self.sensitivity_summary_combo.setCurrentIndex(self.sensitivity_summary_combo.findData(summary.value))
        if summary_changed:
            self._clear_figure_host()
            self.figure_host_layout.addWidget(muted_label("Choose Render to view the restored summary."))
        self._populate_figure_comparators()
        selected = set(payload.get("displayed_branches", ()))
        model = self.figure_comparator_combo.model()
        for row in range(model.rowCount()):
            model.item(row).setCheckState(
                Qt.CheckState.Checked
                if model.item(row).data(Qt.ItemDataRole.UserRole) in selected
                else Qt.CheckState.Unchecked
            )
        self.figure_comparator_combo._update_summary()
        self.result_views.setCurrentIndex(
            {"plots": 0, "metrics": 1, "run_details": 2}.get(payload.get("view"), 0)
        )
        self.comparison_splitter.setSizes((0 if payload.get("setup_collapsed") else self._setup_width, 1000))
        self._remember_splitter()
        self._invalidate_manifest()

    def shutdown(self) -> None:
        self._progress_timer.stop()
        if hasattr(self, "_video_reference_loader"):
            self._video_reference_loader.shutdown()
        registry = getattr(self, "_shared_video_registry", None)
        if registry is not None:
            registry.unsubscribe(self._shared_video_reference_updated)
        if self._worker is not None:
            self._worker.cancel()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(30000)


__all__ = ["ImuComparisonWorkspace"]
