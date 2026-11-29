"""Main PySide6 scientific workbench window."""

from __future__ import annotations

import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenuBar,
    QMessageBox,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.loading_diagnostics import loading_event, loading_log_path, loading_stage
from cervical_imu_lab.services import (
    GenerationJobManager,
    PlaybackClock,
    RunLedger,
    RunMode,
    RunRequest,
    RunResult,
    ScientificExportService,
    WorkbenchAdapter,
    validate_adapter,
)

from .analysis_workspace import AnalysisWorkspace
from .data_qc_workspace import CalibrationReviewPanel, DataQCWorkspace
from .imu_comparison_workspace import ImuComparisonWorkspace
from .interface_scale import SCALE_PRESETS, InterfaceScaleController
from .methods_workspace import MethodsWorkspace
from .model3d_workspace import Model3DWorkspace
from .style import COLORS, badge, make_card, muted_label, workbench_stylesheet
from .tabs import (
    AlgorithmLabTab,
    DifferencesTab,
    OverlayTab,
    ProjectQCTab,
    RunsTab,
)
from .video_workbench import VideoTrackingWorkbench
from .workspace_navigation import VIEW_OWNERS, WorkspaceTabs


class WorkbenchWindow(QMainWindow):
    """Local scientific workbench with an injected numerical adapter.

    Parameters
    ----------
    adapter:
        Required implementation of ``WorkbenchAdapter``.  ``None`` creates a
        visible blocking initialization screen; it never selects demo data.
    repo_root:
        Repository root used only for optional existing video/context discovery.
    """

    runCommitted = Signal(object)
    resultDisplayed = Signal(object)

    EXPERIMENT_TAB_TITLES = (
        "Data",
        "Processing",
        "Video",
        "3D",
        "Methods",
        "Analysis",
    )
    TAB_TITLES = ("Sessions", *EXPERIMENT_TAB_TITLES)

    @loading_stage("Construct workbench and restore last session")
    def __init__(
        self,
        adapter: WorkbenchAdapter | None,
        repo_root: Path | str,
        parent: QWidget | None = None,
        *,
        interface_settings: QSettings | None = None,
        session_root: Path | str | None = None,
        restore_session: bool = True,
        defer_session_restore: bool = False,
    ) -> None:
        from .gui_garbage_collector import install_gui_garbage_collector

        install_gui_garbage_collector()
        super().__init__(parent)
        self.adapter = adapter
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.clock = PlaybackClock(self)
        self.ledger = RunLedger(max_items=None)
        self._session_restoring = False
        self._session_all_runs = {}
        self._retired_workspace = None
        self._session_kept_preview_ids = set()
        self._session_comparison_results = {}
        self._session_generated_evidence = []
        self._session_facts_cache = {}
        self._initial_geometry_provider = (
            adapter.get_geometry_provider()
            if adapter is not None and hasattr(adapter, "get_geometry_provider")
            else None
        )
        self.export_service = ScientificExportService()
        self.jobs: GenerationJobManager | None = None
        self.current_result: RunResult | None = None
        self._selected_trials: tuple[str, ...] = ()
        self._last_error_details = ""
        self._top_header: QFrame | None = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(230)
        self._preview_timer.timeout.connect(lambda: self.start_run(RunMode.PREVIEW))

        self.setObjectName("workbenchWindow")
        self.setWindowTitle("IMUlyzer")
        self.resize(1540, 940)
        self.setMinimumSize(1180, 720)
        self.setStyleSheet(workbench_stylesheet())
        self.interface_scale = InterfaceScaleController(
            self,
            interface_settings
            if interface_settings is not None
            else QSettings("Cervical IMU Research", "Cervical IMU Lab"),
        )
        self._build_menus()
        QTimer.singleShot(0, self._apply_initial_interface_size)

        if adapter is None:
            self._build_initialization_error(
                "No numerical WorkbenchAdapter was supplied.",
                "The application does not silently substitute demo data. "
                "The launcher must inject the real corpus/core adapter.",
            )
            return
        try:
            validate_adapter(adapter)
        except Exception as exc:
            self._build_initialization_error(
                "The supplied numerical adapter failed validation.",
                str(exc),
            )
            return

        self.jobs = GenerationJobManager(adapter, self)
        self._build_workbench(suppress_default_media=restore_session)
        self._wire_services()
        from .session_controller import SessionController

        self.sessions = SessionController(
            self, session_root, restore_last=restore_session and not defer_session_restore
        )
        if not defer_session_restore:
            self._finish_startup_media_initialization(restored=self.sessions.record is not None)
        # restore_workspace already establishes and verifies the exact scope.
        if self.sessions.record is None and not self.sessions._installation_failure:
            self._sync_calibration_scope()

    def _reset_session_workspace(self) -> None:
        """Fresh tab objects prevent hidden state from leaking between experiments."""
        deferred = getattr(self, "_deferred_workspace", None)
        if deferred is not None and not deferred.shutdown():
            raise RuntimeError("Saved-view loading cancellation pending; retry session switch shortly")
        if not self.methods_workspace.shutdown(1600):
            raise RuntimeError("Methods diagnostics cancellation pending; retry session switch shortly")
        if not self.analysis_workspace.shutdown(1600):
            raise RuntimeError("Analysis preview cancellation pending; retry session switch shortly")
        was_restoring = self._session_restoring
        self._session_restoring = True
        self._preview_timer.stop()
        self.sessions.preview_save_timer.stop()
        self.clock.pause()
        tracking_library = self.algorithm_tab.geometry_controls.tracking_library
        if tracking_library is not None:
            tracking_library.shutdown()
        self.algorithm_tab.video_overlay.shutdown()
        old_root = self.takeCentralWidget()
        old_clock, old_jobs = self.clock, self.jobs
        self.model3d_workspace.shutdown()
        self.video_tracking_tab.shutdown(1600)
        self.imu_comparison_tab.shutdown()
        if old_jobs is not None:
            old_jobs.shutdown(1600)
            for signal, slot in (
                (old_jobs.started, self._job_started),
                (old_jobs.progress, self._job_progress),
                (old_jobs.resultReady, self._job_result),
                (old_jobs.failed, self._job_failed),
                (old_jobs.cancelled, self._job_cancelled),
                (old_jobs.busyChanged, self._busy_changed),
            ):
                signal.disconnect(slot)
        self.resultDisplayed.disconnect(self.sessions.result_available)
        if self._initial_geometry_provider is not None:
            self.adapter.set_geometry_provider(self._initial_geometry_provider)
        self.statusBar().removeWidget(self.progress)
        self.statusBar().removeWidget(self.status_generation)
        self.progress.deleteLater()
        self.status_generation.deleteLater()
        self._create_session_workspace(restore_pending=False)
        old_lease = getattr(self.sessions, "_snapshot_lease", None)
        if old_lease is not None:
            old_root.destroyed.connect(lambda *_: old_lease.close())
            self.sessions._snapshot_lease = None
        old_root.deleteLater()
        old_clock.deleteLater()
        if old_jobs is not None:
            old_jobs.deleteLater()
        self._session_restoring = was_restoring

    def _create_session_workspace(self, *, restore_pending: bool | None = None) -> None:
        """Construct fresh owners; disposal of previous owners is caller-owned."""
        if self._initial_geometry_provider is not None:
            self.adapter.set_geometry_provider(self._initial_geometry_provider)
        self.clock = PlaybackClock(self)
        self.ledger = RunLedger(max_items=None)
        self.current_result = None
        self._session_all_runs = {}
        self._retired_workspace = None
        self._session_kept_preview_ids = set()
        self._session_comparison_results = {}
        self._session_generated_evidence = []
        self._session_facts_cache = {}
        self._session_run_catalogue = None
        self._session_history_bindings = {}
        self._deferred_workspace = None
        self._deferred_shared_video_installed = False
        self._analysis_artifacts_restored = False
        self.jobs = GenerationJobManager(self.adapter, self)
        self._build_workbench(suppress_default_media=(
            self.sessions._install_started if restore_pending is None else restore_pending))
        self._wire_services()
        self.sessions.attach()

    def _finish_startup_media_initialization(self, *, restored: bool) -> None:
        if not self.sessions._installation_failure and getattr(self, "_deferred_workspace", None) is None:
            self.video_tracking_tab.finish_pending_source_discovery(restored=restored)
            self.algorithm_tab.geometry_controls.tracking_library.set_suspended(False)

    @property
    def is_initialized(self) -> bool:
        return self.jobs is not None

    def menuBar(self) -> QMenuBar:  # noqa: N802
        """Return the stable menu inside the separately laid-out top row."""
        if hasattr(self, "_main_menu"):
            return self._main_menu
        return super().menuBar()

    def _build_menus(self) -> None:
        self._menu_row = QWidget(self)
        self._menu_row.setObjectName("applicationMenuRow")
        self._menu_row.setProperty("dynamicLayoutSize", True)
        self._menu_row_layout = QHBoxLayout(self._menu_row)
        self._menu_row_layout.setContentsMargins(0, 0, 0, 0)
        self._menu_row_layout.setSpacing(12)
        self._main_menu = QMenuBar(self._menu_row)
        self._main_menu.setNativeMenuBar(False)
        self._menu_row_layout.addWidget(self._main_menu)
        self.setMenuWidget(self._menu_row)
        file_menu = self.menuBar().addMenu("&File")
        self.file_menu = file_menu
        self.export_action = QAction("Export reproducibility bundle…", self)
        self.export_action.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.export_action.triggered.connect(lambda: self._export("bundle"))
        self.addAction(self.export_action)
        self.export_shared_video_action = QAction("Export shared video measurements…", self)
        self.export_shared_video_action.triggered.connect(self._export_shared_video)
        file_menu.addAction(self.export_shared_video_action)
        file_menu.addSeparator()
        exit_action = QAction("Exit", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        preview_action = QAction("Preview current parameters", self)
        preview_action.setShortcut(QKeySequence("Ctrl+Return"))
        preview_action.triggered.connect(lambda: self.start_run(RunMode.PREVIEW))
        self.addAction(preview_action)
        commit_action = QAction("Commit full run", self)
        commit_action.setShortcut(QKeySequence("Ctrl+Shift+Return"))
        commit_action.triggered.connect(lambda: self.start_run(RunMode.COMMITTED))
        self.addAction(commit_action)
        cancel_action = QAction("Cancel active computation", self)
        cancel_action.setShortcut(QKeySequence.StandardKey.Cancel)
        cancel_action.triggered.connect(self._cancel)
        self.addAction(cancel_action)

        view_menu = self.menuBar().addMenu("&View")
        self.view_menu = view_menu
        self.analysis_figure_controls_action = QAction("Analysis and Methods plot controls", self)
        self.analysis_figure_controls_action.setCheckable(True)
        self.analysis_figure_controls_action.setChecked(False)
        self.analysis_figure_controls_action.setEnabled(False)
        self.analysis_figure_controls_action.setToolTip(
            "Show plot navigation toolbars and curve checklists in Analysis and Methods Timing Sensitivity")
        self.analysis_figure_controls_action.toggled.connect(self._set_figure_controls_visible)
        view_menu.addAction(self.analysis_figure_controls_action)
        view_menu.addSeparator()
        scale_menu = view_menu.addMenu("Interface size")
        self.interface_scale_actions: dict[int, QAction] = {}
        self.interface_scale_group = QActionGroup(self)
        self.interface_scale_group.setExclusive(True)
        for percent in SCALE_PRESETS:
            action = QAction(f"{percent}%", self)
            action.setCheckable(True)
            action.setChecked(percent == self.interface_scale.percent)
            action.setToolTip(
                "UI size relative to Windows scaling; does not change video coordinates or exports"
            )
            action.triggered.connect(
                lambda checked=False, percent=percent: self.interface_scale.set_percent(percent)
            )
            self.interface_scale_group.addAction(action)
            scale_menu.addAction(action)
            self.interface_scale_actions[percent] = action
        scale_menu.addSeparator()
        reset_scale = scale_menu.addAction("Reset to default (100%)")
        reset_scale.triggered.connect(lambda: self.interface_scale_actions[100].trigger())

        help_menu = self.menuBar().addMenu("&Help")
        self.help_menu = help_menu
        self.user_guide_action = help_menu.addAction("User’s Guide…")
        self.user_guide_action.setShortcut(QKeySequence("F1"))
        self.user_guide_action.triggered.connect(self._show_user_guide)
        self.about_licenses_action = help_menu.addAction("About IMUlyzer…")
        self.about_licenses_action.triggered.connect(self._show_about_licenses)
        help_menu.addSeparator()
        self.loading_log_action = help_menu.addAction("Open loading logs folder…")
        self.loading_log_action.triggered.connect(self._open_loading_logs)
        self.hide_top_bar_action = QAction("Hide top bar", self)
        self.hide_top_bar_action.setCheckable(True)
        self.hide_top_bar_action.setEnabled(False)
        self.hide_top_bar_action.setToolTip("Hide or restore the IMUlyzer title bar")
        self.hide_top_bar_action.toggled.connect(self._set_top_bar_hidden)
        view_menu.addSeparator()
        view_menu.addAction(self.hide_top_bar_action)

    def _show_about_licenses(self) -> None:
        from .about_licenses import AboutLicensesDialog

        if getattr(self, "_about_licenses_dialog", None) is None:
            self._about_licenses_dialog = AboutLicensesDialog(self)
        self._about_licenses_dialog.show()
        self._about_licenses_dialog.raise_()
        self._about_licenses_dialog.activateWindow()

    def _show_user_guide(self) -> None:
        from .user_guide import UserGuideDialog

        if getattr(self, "_user_guide_dialog", None) is None:
            self._user_guide_dialog = UserGuideDialog(self)
        self._user_guide_dialog.show()
        self._user_guide_dialog.raise_()
        self._user_guide_dialog.activateWindow()

    def _set_figure_controls_visible(self, visible: bool) -> None:
        self.analysis_workspace.set_figure_controls_visible(visible)
        self.methods_workspace.timing_sensitivity.set_figure_controls_visible(visible)

    def _apply_initial_interface_size(self) -> None:
        self.interface_scale.apply()
        self.interface_scale.fit_to_screen(initial=True)

    def show_for_startup(self) -> None:
        """Apply launch preferences after restoration of any saved session layout."""
        self.hide_top_bar_action.setChecked(True)
        self.showMaximized()

    @Slot(bool)
    def _set_top_bar_hidden(self, hidden: bool) -> None:
        """Hide or restore the decorative application header."""

        if self._top_header is not None:
            self._top_header.setHidden(hidden)

    def _build_initialization_error(self, title: str, detail: str) -> None:
        root = QWidget()
        root.setObjectName("workbenchRoot")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(80, 60, 80, 60)
        layout.addStretch(1)
        card, card_layout = make_card(margins=24, spacing=12)
        heading = QLabel(title)
        heading.setStyleSheet(f"font-size:18pt;font-weight:650;color:{COLORS['red']};")
        heading.setWordWrap(True)
        card_layout.addWidget(heading)
        card_layout.addWidget(badge("INITIALIZATION BLOCKED", "evidenceBadge"))
        card_layout.addWidget(muted_label(detail))
        contract = QLabel(
            "Required constructor: WorkbenchWindow(adapter=<real WorkbenchAdapter>, "
            "repo_root=<repository path>)"
        )
        contract.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        contract.setStyleSheet("font-family:'Cascadia Mono','Consolas';background:#F1F5F9;padding:10px;")
        card_layout.addWidget(contract)
        note = QLabel(
            "DemoWorkbenchAdapter exists only for explicit UI tests and development previews. "
            "Source-load or adapter failures remain visible and are never converted into "
            "plausible trajectories."
        )
        note.setWordWrap(True)
        note.setStyleSheet(
            f"background:{COLORS['soft_orange']};color:#7C2D12;padding:10px;border-radius:5px;"
        )
        card_layout.addWidget(note)
        layout.addWidget(card)
        layout.addStretch(1)
        self.setCentralWidget(root)
        self.statusBar().showMessage("Initialization blocked: numerical adapter required")

    @loading_stage("Build workspace tabs")
    def _build_workbench(self, *, suppress_default_media: bool = False) -> None:
        self._suspend_tracking_library = suppress_default_media
        assert self.adapter is not None
        trials = tuple(self.adapter.trial_records())
        specs = tuple(self.adapter.parameter_specs())
        self._selected_trials = tuple(trial.trial_id for trial in trials if trial.included)

        root = QWidget()
        root.setObjectName("workbenchRoot")
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        header = QFrame()
        self._top_header = header
        header.setObjectName("topHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(18, 11, 18, 11)
        titles = QVBoxLayout()
        title = QLabel("IMUlyzer")
        title.setObjectName("appTitle")
        titles.addWidget(title)
        header_layout.addLayout(titles)
        header_layout.addStretch(1)
        root_layout.addWidget(header)
        self.hide_top_bar_action.setEnabled(True)
        self._set_top_bar_hidden(self.hide_top_bar_action.isChecked())

        self.tabs = WorkspaceTabs()
        self.tabs.setDocumentMode(True)
        self.tabs.setMovable(False)
        self.project_tab = ProjectQCTab(trials)
        self.project_tab.contract_badge.setText("REAL ADAPTER CONNECTED · NOT YET RUN")
        self.project_tab.contract_badge.setObjectName("frameBadge")
        self.calibration_tab = CalibrationReviewPanel(self.adapter)
        self.algorithm_tab = AlgorithmLabTab(specs, trials, self.clock, self.repo_root)
        self.overlay_tab = OverlayTab(trials, self.clock)
        self.differences_tab = DifferencesTab(trials)
        self.runs_tab = RunsTab()
        self.imu_comparison_tab = ImuComparisonWorkspace(
            adapter=self.adapter,
            trials=trials,
        )
        self.video_tracking_tab = VideoTrackingWorkbench(
            repo_root=self.repo_root,
            adapter=self.adapter,
            trials=trials,
            open_default_source=not suppress_default_media,
        )
        self.model3d_workspace = Model3DWorkspace(self.video_tracking_tab)
        self.data_qc_workspace = DataQCWorkspace(self.project_tab, self.calibration_tab, self.adapter, trials)
        self.methods_workspace = MethodsWorkspace(self.imu_comparison_tab, self.runs_tab)
        self.analysis_workspace = AnalysisWorkspace(
            self.overlay_tab,
            self.differences_tab,
            trials,
            self.clock,
            settings=self.interface_scale.settings,
        )
        self._workspace_widgets = {
            "data_qc": self.data_qc_workspace,
            "processing": self.algorithm_tab,
            "video": self.video_tracking_tab,
            "model3d": self.model3d_workspace,
            "methods": self.methods_workspace,
            "analysis": self.analysis_workspace,
        }
        for tab, title_text in zip(
            (
                self.data_qc_workspace,
                self.algorithm_tab,
                self.video_tracking_tab,
                self.model3d_workspace,
                self.methods_workspace,
                self.analysis_workspace,
            ),
            self.EXPERIMENT_TAB_TITLES,
            strict=True,
        ):
            self.tabs.addTab(tab, title_text)
        root_layout.addWidget(self.tabs, 1)
        self.setCentralWidget(root)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setMaximumWidth(250)
        self.progress.setVisible(False)
        self.status_generation = QLabel("idle")
        self.status_generation.setProperty("muted", True)
        self.statusBar().addPermanentWidget(self.status_generation)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Ready · choose a trial, review QC/calibration, then preview or commit")

    def _open_loading_logs(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        path = loading_log_path()
        if path is None:
            QMessageBox.information(self, "Loading log", "Launch the application normally to enable loading logs.")
        elif not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent))):
            QMessageBox.information(self, "Loading log", f"Loading log: {path}")

    @loading_stage("Connect workspace services")
    def _wire_services(self) -> None:
        assert self.jobs is not None
        from .methods_session import bind_methods_session

        bind_methods_session(self)
        from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

        self.shared_video_registry = SharedVideoRegistry()
        self.video_tracking_tab.set_shared_video_registry(self.shared_video_registry)
        self.algorithm_tab.video_overlay.bind(self.shared_video_registry)
        self.analysis_workspace.set_shared_video_registry(self.shared_video_registry)
        self.analysis_figure_controls_action.setEnabled(True)
        self._set_figure_controls_visible(self.analysis_figure_controls_action.isChecked())
        self.imu_comparison_tab.set_shared_video_registry(self.shared_video_registry)
        from .video_session_sources import processing_alignment, processing_sources

        self.video_tracking_tab.session_video_sources_provider = (
            lambda: processing_sources(self))
        if hasattr(self.adapter, "inspect_trial_timing"):
            self.algorithm_tab.video.bind_trial_timing(self.adapter.inspect_trial_timing)
            self.video_tracking_tab.shared_alignment_provider = (
                lambda trial, video: processing_alignment(self, trial, video))
            self.video_tracking_tab.shared_alignment_restorer = (
                self.algorithm_tab.video.restore_trial_alignment)
            self.algorithm_tab.video.alignmentChanged.connect(self.video_tracking_tab._alignment_for_display)
            self.algorithm_tab.video.alignmentChanged.connect(lambda: self._video_geometry_changed({
                "geometry_source": "shared trial/video alignment"}))
        self.project_tab.inclusionChanged.connect(self._set_selected_trials)
        self.project_tab.activeTrialChanged.connect(self.algorithm_tab.set_active_trial)
        self.project_tab.activeTrialChanged.connect(self.imu_comparison_tab.set_active_trial)
        self.project_tab.activeTrialChanged.connect(lambda *_: self._sync_calibration_scope())
        self.algorithm_tab.activeTrialChanged.connect(self._processing_trial_changed)
        self.calibration_tab.previewRequested.connect(lambda: self.start_run(RunMode.PREVIEW))
        self.calibration_tab.reviewChanged.connect(self._refresh_calibration_status)
        self.calibration_tab.sourceChanged.connect(self._refresh_calibration_status)
        self.algorithm_tab.previewRequested.connect(lambda: self.start_run(RunMode.PREVIEW))
        self.algorithm_tab.commitRequested.connect(lambda: self.start_run(RunMode.COMMITTED))
        self.algorithm_tab.cancelRequested.connect(self._cancel)
        self.algorithm_tab.parameterValuesChanged.connect(self._parameters_changed)
        self.runs_tab.exportRequested.connect(self._export)
        self.runs_tab.comparisonChanged.connect(self._comparison_changed)
        self.imu_comparison_tab.statusMessage.connect(self.statusBar().showMessage)
        self.analysis_workspace.stateChanged.connect(self._sync_selected_run_context)
        self.video_tracking_tab.statusMessage.connect(self.statusBar().showMessage)
        self.video_tracking_tab.geometryProviderChanged.connect(self._video_geometry_changed)
        self.algorithm_tab.geometry_controls.bind(self.adapter, self.video_tracking_tab)
        self.algorithm_tab.geometry_controls.bind_tracking_library(
            self.algorithm_tab.video, self.shared_video_registry, self.repo_root / "Tracking Library",
            suspended=self._suspend_tracking_library)
        self.algorithm_tab.active_trial.currentIndexChanged.connect(
            self.algorithm_tab.geometry_controls.tracking_library.refresh)
        from .processing_setup import bind as bind_processing_setup
        bind_processing_setup(self)
        self.video_tracking_tab.mappingAvailabilityChanged.connect(
            lambda: self.algorithm_tab.geometry_controls.refresh(offer_draft=True))
        self.algorithm_tab.geometry_controls.changed.connect(self._video_geometry_changed)
        self.video_tracking_tab.trialSelectionRequested.connect(self.algorithm_tab.set_active_trial)
        self.tabs.currentChanged.connect(self._workspace_tab_changed)
        self.video_tracking_tab.draftCalculationsChanged.connect(self._video_draft_changed)
        self.jobs.started.connect(self._job_started)
        self.jobs.progress.connect(self._job_progress)
        self.jobs.resultReady.connect(self._job_result)
        self.jobs.failed.connect(self._job_failed)
        self.jobs.cancelled.connect(self._job_cancelled)
        self.jobs.busyChanged.connect(self._busy_changed)

    @Slot(tuple)
    def _set_selected_trials(self, trials: tuple[str, ...]) -> None:
        self._selected_trials = tuple(trials)
        self.statusBar().showMessage(f"{len(trials)} trial(s) included for the next run")
        self._parameters_changed(self.algorithm_tab.parameter_values())

    @Slot(dict)
    def _parameters_changed(self, _values: dict) -> None:
        if getattr(self, "_processing_setup_worker", None) is not None:
            return
        if "orientation_method" in _values:
            try:
                self.algorithm_tab.estimator_controls.run_context()
            except ValueError:
                self._preview_timer.stop()
                return  # Let the user finish the multiselect before auto-preview.
        if not self._session_restoring:
            self._sync_calibration_scope()
        if (
            self._session_restoring
            or not self.is_initialized
            or not self.algorithm_tab.auto_preview.isChecked()
        ):
            return
        self._preview_timer.start()

    def _video_draft_changed(self):
        if self._session_restoring:
            return
        self._preview_timer.stop()
        if self.jobs is not None:
            self.jobs.cancel_current()
        self.algorithm_tab.set_processing_error("Video draft policy changed — create a fresh Preview/RUN.")
        # Retained scientific sources are frozen. A live draft setting invalidates new
        # calculations, not an already prepared historical figure.
        self.statusBar().showMessage("Video draft policy changed. Saved RUNs are unchanged; Preview/RUN again.")

    def start_run(self, mode: RunMode) -> int | None:
        if self._session_restoring:
            return None
        deferred = getattr(self, "_deferred_workspace", None)
        if deferred is not None and not deferred.ready("processing"):
            deferred.request("processing")
            self.statusBar().showMessage("Load saved Processing inputs before starting a new calculation.")
            return None
        if hasattr(self, "sessions") and self.sessions._saving:
            self.statusBar().showMessage("Wait for session saving to finish before processing.")
            return None
        if getattr(self, "_processing_setup_worker", None) is not None:
            self.statusBar().showMessage("Wait for the Processing setup operation to finish before processing.")
            return None
        if self._session_restoring:
            return None
        if self.jobs is None or self.adapter is None:
            self.statusBar().showMessage("Cannot run: numerical adapter is not initialized")
            return None
        selected = self._selected_trials
        active = self.algorithm_tab.active_trial_id()
        if not selected:
            self.statusBar().showMessage("No trials included; select at least one trial in Project & QC")
            self.navigate_view("project")
            return None
        if active not in selected:
            self.statusBar().showMessage(
                f"Inspected trial {active} is excluded. "
                "Select an included trial or explicitly include it before running."
            )
            self.navigate_view("project")
            return None
        parameters = self.algorithm_tab.parameter_values()
        self._sync_calibration_scope()
        try:
            from .calibration_status import trial_source_hash

            processing_trials = (active,) if mode is RunMode.PREVIEW else selected
            records = {record.trial_id: record for record in self.adapter.trial_records()}
            calibration_by_trial = self.calibration_tab.contexts_for_trials(
                {trial: trial_source_hash(self.adapter, records[trial]) for trial in processing_trials},
                parameters,
            )
            calibration_context = calibration_by_trial[active]
        except (OSError, KeyError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Calibration request is not ready", str(exc))
            self.navigate_view("calibration")
            return None
        run_context = {
            "calibration": calibration_context,
            "calibration_by_trial": calibration_by_trial,
            "video": self.algorithm_tab.video.run_context(),
            "video_alignment_draft": self.algorithm_tab.video.capture_segments(),
            "video_draft_predictions": self.video_tracking_tab.allow_yellow_predictions.isChecked(),
            "processing_tracking_selections": self.algorithm_tab.geometry_controls.capture_tracking_selection(),
        }
        try:
            geometry = self.algorithm_tab.geometry_controls.request_snapshot()
            if geometry is not None:
                run_context["processing_geometry"] = geometry
                if geometry["source_kind"] == "video_holder_geometry" or run_context["video_draft_predictions"]:
                    from cervical_imu_lab.services.video_trial_geometry import SEGMENT_FALLBACK_POLICY

                    if self.algorithm_tab.geometry_controls.allow_fallback.isChecked():
                        run_context["processing_geometry_policy"] = SEGMENT_FALLBACK_POLICY
            # Commit the selected tracking evidence even with workbook geometry;
            # comparison provenance must not depend on subsequently opening Video.
            run_context["processing_video_datasets"] = (
                self.algorithm_tab.geometry_controls.request_datasets()
                if (run_context["processing_tracking_selections"] or run_context["video_draft_predictions"]
                    or (geometry is not None and geometry["source_kind"] == "video_holder_geometry"))
                else {})
            from cervical_imu_lab.services.processing_video_evidence import POLICY

            run_context["processing_video_policy"] = POLICY
        except (OSError, TypeError, ValueError) as exc:
            QMessageBox.warning(self, "Geometry source is not ready", str(exc))
            return None
        if "orientation_method" in parameters:
            try:
                run_context["processing_estimators"] = self.algorithm_tab.estimator_controls.run_context()
            except ValueError as exc:
                QMessageBox.warning(self, "Estimator selection", str(exc))
                return None

        def request_factory(generation: int) -> RunRequest:
            return RunRequest(
                generation_id=generation,
                mode=mode,
                parameters=parameters,
                selected_trials=tuple(dict.fromkeys(selected)),
                active_trial=active,
                context=run_context,
            )

        return self.jobs.submit(request_factory)

    @Slot()
    def _cancel(self) -> None:
        self._preview_timer.stop()
        if self.jobs is not None:
            self.jobs.cancel_current()
            self.statusBar().showMessage("Cancellation requested; waiting for adapter checkpoint")

    @Slot(int, str)
    def _job_started(self, generation: int, mode: str) -> None:
        if self._session_restoring or (self.sender() is not None and self.sender() is not self.jobs):
            return
        self.algorithm_tab.set_processing_error("")
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.status_generation.setText(f"generation {generation} · {mode}")
        self.statusBar().showMessage(f"Generation {generation}: {mode} computation started")

    @Slot(int, float, str)
    def _job_progress(self, generation: int, value: float, message: str) -> None:
        if self._session_restoring or (self.sender() is not None and self.sender() is not self.jobs):
            return
        self.progress.setValue(round(100 * value))
        self.status_generation.setText(f"generation {generation} · {round(100 * value)}%")
        self.statusBar().showMessage(message)

    @Slot(int, object)
    def _job_result(self, generation: int, result: RunResult) -> None:
        if self._session_restoring or (self.sender() is not None and self.sender() is not self.jobs):
            return
        # Acceptance is independent of view installation. A plotting/digest
        # failure must not leave a completed RUN outside the saved catalogue.
        committed = result.mode is RunMode.COMMITTED
        if committed:
            self.ledger.commit(result)
            self._session_all_runs[result.run_id] = result
        self.current_result = result
        errors = []

        def install(label, callback):
            try:
                callback()
                return True
            except Exception:
                errors.append((label, traceback.format_exc()))
                loading_event("Completed RUN view failed", view=label,
                              run_id=result.run_id, details=errors[-1][1])
                return False

        install("Data view", lambda: self.project_tab.set_result(result))
        install("Calibration view", lambda: self.calibration_tab.set_result(result))
        install("Processing view", lambda: self.algorithm_tab.set_result(result))
        registered = install(
            "Analysis registration", lambda: self.analysis_workspace.register_processing_result(
                result, kept_preview_ids=getattr(self, "_session_kept_preview_ids", ())
            )
        )
        if committed:
            # A completed Processing RUN becomes the shared source. Transient
            # previews above remain local and never replace this selection.
            if registered:
                install("Analysis selection", lambda: self.analysis_workspace.select_result(result.run_id))
            runs = self.ledger.values()
            install("RUN list", lambda: self.runs_tab.set_runs(runs))
            install("Processing RUN list", lambda: self.algorithm_tab.set_runs(runs))
        install("Selected RUN context", self._sync_selected_run_context)
        if committed:
            self.runCommitted.emit(result)
        if errors:
            self._last_error_details = "\n\n".join(f"{label}:\n{detail}" for label, detail in errors)
            message = ("RUN completed; view update failed: " + ", ".join(label for label, _ in errors)
                       + ". Result retained; check session save status before reopening.")
            self.algorithm_tab.set_processing_error(message, self._last_error_details)
            # resultDisplayed is not emitted for a partial view installation,
            # but completed evidence must still reach the ordinary autosave path.
            self.sessions.result_available(result)
            self.progress.setValue(100)
            self.status_generation.setText(f"generation {generation} · view update failed")
            self.statusBar().showMessage(message)
            return
        self.resultDisplayed.emit(result)
        self.progress.setValue(100)
        self.status_generation.setText(f"generation {generation} · displayed")
        self.statusBar().showMessage(
            f"{result.run_id} displayed · {result.evidence_tier.display_name} · frame {result.frame}"
        )

    @Slot(int, str, str)
    def _job_failed(self, generation: int, message: str, details: str) -> None:
        if self._session_restoring or (self.sender() is not None and self.sender() is not self.jobs):
            return
        if hasattr(self, "sessions"):
            self.sessions.record_attempt("failed", generation, message)
        self._last_error_details = details
        self.progress.setVisible(False)
        self.status_generation.setText(f"generation {generation} · failed")
        self.algorithm_tab.set_processing_error(f"Processing failed: {message}", details)
        self.statusBar().showMessage(f"Processing failed: {message}")

    def _sync_selected_run_context(self):
        """Video comparisons follow the selected RUN, never the latest preview."""
        deferred = getattr(self, "_deferred_workspace", None)
        if deferred is not None and not deferred.ready("analysis"):
            return  # Cached artwork browsing is not a Video source change.
        result = self.analysis_workspace.result
        if result is None:
            self.video_tracking_tab.clear_imu_run()
        else:
            self.video_tracking_tab.set_imu_run(result)

    def display_selected_run(self):
        """Show an explicitly selected RUN without applying its settings to the draft."""
        result = self.analysis_workspace.result
        if result is None or result is self.current_result:
            return
        self.current_result = result
        # Data owns its per-trial review windows. Selecting a historical result
        # must not clamp those inputs to that result's displayed time range.
        self.algorithm_tab.set_result(result)
        self.resultDisplayed.emit(result)

    @Slot(int)
    def _job_cancelled(self, generation: int) -> None:
        if self._session_restoring or (self.sender() is not None and self.sender() is not self.jobs):
            return
        if hasattr(self, "sessions"):
            self.sessions.record_attempt("cancelled", generation)
        self.progress.setVisible(False)
        self.status_generation.setText(f"generation {generation} · cancelled")
        self.statusBar().showMessage("Computation cancelled; previous displayed result was retained")

    @Slot(object)
    def _video_geometry_changed(self, metadata: object) -> None:
        """Invalidate stale geometry results without claiming an automatic rerun."""

        source = str(metadata.get("geometry_source", "updated")) if isinstance(metadata, dict) else "updated"
        if isinstance(metadata, dict) and metadata.get("requires_new_run"):
            self._preview_timer.stop()
            if self.jobs is not None:
                self.jobs.cancel_current()
            if hasattr(self, "sessions"):
                self.sessions.dirty = True
        self.algorithm_tab.geometry_controls.refresh()
        self.statusBar().showMessage(
            f"Estimator initial geometry changed to {source}; preview or commit a fresh run."
        )

    @Slot(bool)
    def _busy_changed(self, busy: bool) -> None:
        if self._session_restoring or (self.sender() is not None and self.sender() is not self.jobs):
            return
        self.algorithm_tab.geometry_controls.setEnabled(not busy)
        if not busy:
            from shiboken6 import isValid

            owner, progress = self.jobs, self.progress
            QTimer.singleShot(700, lambda: progress.setVisible(False)
                              if isValid(progress) and self.jobs is owner else None)

    @Slot(str, str)
    def _comparison_changed(self, run_a: str, run_b: str) -> None:
        if self._session_restoring or not run_a or not run_b:
            return
        # Methods owns the earlier connection to this signal and resolves each
        # exact selection once. This bridge only reports its resulting state.
        if not self.methods_workspace.comparison_table.rowCount():
            self.statusBar().showMessage(self.methods_workspace.comparison_scope.text())
            return
        self.statusBar().showMessage(
            f"Saved-run comparison: {run_a} / {run_b} · inspect Methods > Compare saved runs; "
            "missing metrics are unavailable and differences are not accuracy."
        )

    @Slot(str)
    def _export(self, kind: str) -> None:
        if self._session_restoring:
            return
        from concurrent.futures import CancelledError

        try:
            result = self.runs_tab.selected_result() if hasattr(self, "runs_tab") else None
        except CancelledError:
            return
        except Exception as exc:
            self.statusBar().showMessage(f"Scientific export source unavailable: {exc}")
            return
        if result is None and self.current_result and self.current_result.mode is RunMode.COMMITTED:
            result = self.current_result
        if result is None:
            self.statusBar().showMessage("Commit a full run before scientific export")
            return
        if kind == "analysis":
            self.analysis_workspace.register_result(result, select=True)
            self.navigate_view("analysis")
            return
        directory = QFileDialog.getExistingDirectory(
            self,
            "Export data tables and provenance"
            if kind == "csv"
            else "Export scientific reproducibility bundle",
        )
        if not directory:
            return
        try:
            receipt = self.export_service.export_bundle(
                result, Path(directory), include_figures=kind != "csv"
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        QMessageBox.information(
            self,
            "Export complete",
            f"Exported {len(receipt.files)} files for {receipt.run_id}.\n\n{receipt.directory}",
        )
        self.statusBar().showMessage(f"Scientific export complete: {receipt.directory}")
        if hasattr(self, "sessions"):
            self.sessions.record_export(receipt)

    def _export_shared_video(self):
        """Shared numerical export remains available outside Video's setup-only block."""
        if self._session_restoring:
            return
        from cervical_imu_lab.services.shared_video_export import export_shared_video

        video = self.video_tracking_tab
        video._refresh_comparison()
        dataset = video.shared_plots.dataset
        if dataset is None:
            self.statusBar().showMessage("Prepare shared video measurements before numerical export.")
            return
        directory = QFileDialog.getExistingDirectory(self, "Export shared video measurements and provenance")
        if not directory:
            return
        try:
            target = export_shared_video(dataset, video._shared_comparison_records, directory)
        except (OSError, TypeError, ValueError) as exc:
            QMessageBox.critical(self, "Shared video export failed", str(exc))
            return
        self.statusBar().showMessage(f"Shared numerical video measurements exported: {target}")

    def _show_evidence_boundaries(self) -> None:
        QMessageBox.information(
            self,
            "Evidence boundaries",
            "Current permanent tiers are exploratory, synthetic_verified, "
            "corpus_regression_verified, and video_registered.\n\n"
            "Video registration means a manually registered 2D context proxy; it is not "
            "per-node ground truth. "
            "External coordinates are not vertebral anatomy, and repeatability differences are not accuracy.",
        )

    def navigate_view(self, view_id: str) -> None:
        owner, internal = VIEW_OWNERS.get(view_id, (view_id, None))
        if owner == "sessions":
            self.tabs.setCurrentWidget(self.sessions_tab)
            self.sessions_tab.open_view(internal or "overview")
            return
        widget = self._workspace_widgets.get(owner)
        if widget is None:
            raise ValueError(f"Unknown workspace/view: {view_id}")
        self.tabs.setCurrentWidget(widget)
        if internal and hasattr(widget, "open_view"):
            widget.open_view(internal)

    def _processing_trial_changed(self, trial_id):
        if self._session_restoring:
            return
        # Inspection selects the shared manifest row but never changes inclusion.
        model = self.project_tab.trial_model
        for row in range(model.rowCount()):
            if model.trial_at(row).trial_id == trial_id:
                if self.project_tab.table.currentIndex().row() != row:
                    self.project_tab.table.selectRow(row)
                break
        self._sync_calibration_scope()

    def _workspace_tab_changed(self, index):
        if not self._session_restoring:
            deferred = getattr(self, "_deferred_workspace", None)
            if deferred is not None and deferred.activate(self.tabs.widget(index)):
                return
        if not self._session_restoring and self.tabs.widget(index) is self.algorithm_tab:
            self.algorithm_tab.video_overlay.activate()
        if self._session_restoring or self.tabs.widget(index) is not self.video_tracking_tab:
            return
        trial_id = self.algorithm_tab.active_trial_id()
        if not self.video_tracking_tab.select_processing_trial(trial_id):
            self.statusBar().showMessage(
                f"Video could not select {trial_id}: video is unavailable or a Video job is running.")

    def _sync_calibration_scope(self, *, restoring=False):
        if (self._session_restoring and not restoring) or not hasattr(self, "calibration_tab"):
            return
        from cervical_imu_lab.services.calibration_review import configuration_sha256

        from .calibration_status import trial_source_hash

        trial_id = self.algorithm_tab.active_trial_id()
        record = next((item for item in self.adapter.trial_records() if item.trial_id == trial_id), None)
        if record is None:
            return
        # Manifest hash is the expected identity; the read-only input accessor
        # verifies actual source bytes before exposing raw samples or requests.
        source_hash = trial_source_hash(self.adapter, record)
        active = getattr(getattr(self, "sessions", None), "record", None)
        session_id = active["session_id"] if active else "unsaved-experiment"
        self.calibration_tab.set_scope(
            session_id, trial_id, source_hash, configuration_sha256(self.algorithm_tab.parameter_values())
        )
        self.algorithm_tab.set_calibration_context(self.calibration_tab.run_context())

    def _refresh_calibration_status(self, *_args):
        from .calibration_status import trial_calibration_status

        self.project_tab.trial_model.set_calibration_status(trial_calibration_status(self))
        self.algorithm_tab.set_calibration_context(self.calibration_tab.run_context())

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt API
        deferred = getattr(self, "_deferred_workspace", None)
        if deferred is not None and deferred.busy:
            for group in tuple(deferred._jobs):
                deferred.cancel(group)
            self.statusBar().showMessage("Cancelling saved-view loading; close again after it stops.")
            event.ignore()
            return
        if getattr(self, "_retired_workspace_owners", None):
            from .workspace_transaction import retire_pending_workspaces

            if not retire_pending_workspaces(self):
                self.statusBar().showMessage("Retired workspace services are stopping; close again shortly.")
                event.ignore()
                return
        if hasattr(self, "methods_workspace") and not self.methods_workspace.shutdown(1600):
            self.statusBar().showMessage("Cancelling Methods diagnostics; close again shortly.")
            event.ignore()
            return
        if hasattr(self, "analysis_workspace") and not self.analysis_workspace.shutdown(1600):
            self.statusBar().showMessage("Cancelling Analysis preview; close again shortly.")
            event.ignore()
            return
        if hasattr(self, "sessions") and not self.sessions.can_close():
            event.ignore()
            return
        if deferred is not None:
            deferred.close()
        self._preview_timer.stop()
        self.clock.pause()
        if hasattr(self, "model3d_workspace"):
            self.model3d_workspace.shutdown()
        if hasattr(self, "video_tracking_tab"):
            self.video_tracking_tab.shutdown(1600)
        if hasattr(self, "imu_comparison_tab"):
            self.imu_comparison_tab.shutdown()
        if self.jobs is not None:
            self.jobs.shutdown(1600)
        if hasattr(self, "algorithm_tab"):
            tracking_library = self.algorithm_tab.geometry_controls.tracking_library
            if tracking_library is not None:
                tracking_library.shutdown()
            self.algorithm_tab.video_overlay.shutdown()
        if hasattr(self, "sessions"):
            self.sessions._closed = True
            self.sessions.timer.stop()
            self.sessions.recovery_timer.stop()
            self.sessions.preview_save_timer.stop()
            lease = getattr(self.sessions, "_snapshot_lease", None)
            if lease is not None:
                # All numerical/video services are stopped above; a closed
                # window cannot issue a new lazy selection. Release held bytes
                # even if QApplication retains the hidden QWidget wrapper.
                lease.close()
                self.sessions._snapshot_lease = None
        event.accept()


def run_workbench(
    adapter: WorkbenchAdapter | None,
    repo_root: Path | str,
    argv: Sequence[str] | None = None,
) -> int:
    """Create the Qt application and show the workbench."""

    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication(list(argv if argv is not None else sys.argv))
    app.setApplicationName("IMUlyzer")
    app.setOrganizationName("Cervical IMU Research")
    window = WorkbenchWindow(adapter=adapter, repo_root=repo_root, defer_session_restore=True)
    window.show_for_startup()
    loading_event("Application shell shown; saved session not yet restored")
    from .session_startup import start_session_restore

    QTimer.singleShot(0, lambda: start_session_restore(window))
    if owns_app:
        return app.exec()
    return 0
