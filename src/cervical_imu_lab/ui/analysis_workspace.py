"""Independent exploratory analysis and exact scientific-figure investigation.

Legacy interactive estimands remain labelled; scientific figures and exports use
the shared scientific service, never an implicit reinterpretation of that UI.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import replace
from queue import Empty, Queue
from threading import Event
from time import perf_counter

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.persistence.session_history import RunHistoryCatalogue, RunHistoryDescriptor
from cervical_imu_lab.services.analysis_catalogue import DEFAULT_FIGURES, FIGURE_HOMES
from cervical_imu_lab.services.analysis_state_compatibility import RETIRED_EXPERIMENTAL_IDS, active_analysis_state
from cervical_imu_lab.services.analysis_figure_labels import analysis_navigation_label
from cervical_imu_lab.services.analysis_selection import (
    AnalysisSpecification,
    _project_validated_result,
    make_analysis_specification,
    project_result,
    result_semantic_sha256,
)
from cervical_imu_lab.services.endpoint_statistics import endpoint_observations
from cervical_imu_lab.services.scientific_figures import ScientificFigureService

from .result_selection import ResultSourceSelector
from .style import CollapsibleCard, muted_label, section_label

ANALYSIS_VIEW_SCHEMA = "cervical_imu_lab.analysis_workspace.v1"
ANALYSIS_VIEWS = (*FIGURE_HOMES, "supplementary")


class AnalysisWorkspace(QWidget):
    stateChanged = Signal()
    statusMessage = Signal(str)
    pairedVideoChanged = Signal()
    exportCompleted = Signal(object)

    def __init__(self, overlay_tab, differences_tab, trials, clock, parent=None, *, settings=None):
        super().__init__(parent)
        self.overlay_tab = overlay_tab
        self.differences_tab = differences_tab
        self._trials = {trial.trial_id: trial for trial in trials}
        self.clock = clock
        self.service = ScientificFigureService()
        self._runs = {}
        self._digests = {}
        self._result = None
        self._unresolved_state = None
        self._deferred_state = None
        self._updating = False
        self._preview_binding = None
        self._preview_figure_spec = None
        self._scientific_numerical_state = None
        self._figure_choices = {home: ids[0] for home, ids in FIGURE_HOMES.items()}
        self._previous_view = "explore"
        self._canvas = None
        self._figure_controls_visible = False
        from cervical_imu_lab.services.preview_snapshot import PreviewCache

        self._source_cache = PreviewCache()
        self._recent_previews = OrderedDict()
        self._prepared_previews = OrderedDict()
        self._batch_request = None
        self._batch_reused_count = 0
        self._export_request = None
        self._export_artifacts = {}
        from cervical_imu_lab.services.analysis_figure_cache import AnalysisFigureCache

        self._figure_artifacts = AnalysisFigureCache()
        self._batch_progress = Queue()
        self._settings = settings
        self._preview_future = None
        self._preview_cancel = Event()
        self._preview_generation = 0
        self._preview_poll = QTimer(self)
        self._preview_poll.setInterval(50)
        self._preview_poll.timeout.connect(self._finish_preview_job)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        self.analysis_heading = section_label("Scientific Analysis")
        layout.addWidget(self.analysis_heading)
        row = QHBoxLayout()
        self.source_selector = ResultSourceSelector("primary_run")
        self.source_selector.setObjectName("analysisResultSource")
        self.source_selector.sourceSelected.connect(self._source_selected)
        self.source_label = QLabel("Exact result")
        row.addWidget(self.source_label)
        row.addWidget(self.source_selector, 1)
        self.view_mode = QComboBox()
        self.view_mode.addItem("Interactive exploration · legacy UI v1", "interactive")
        self.view_mode.addItem("Scientific figure investigation · shared service", "scientific")
        self.view_mode.setCurrentIndex(1)
        self.view_mode.hide()  # Legacy mode remains parseable for old snapshots, not a live UI choice.
        self.view_mode.currentIndexChanged.connect(self._mode_changed)
        row.addWidget(self.view_mode)
        layout.addLayout(row)
        self.scope_label = muted_label("Select an exact result; registering results does not select them.")
        self.scope_label.setWordWrap(True)
        layout.addWidget(self.scope_label)
        from .checkable_list import CheckableList

        self.estimator_selector = CheckableList()
        self.estimator_selector.setObjectName("analysisEstimatorBranches")
        self.estimator_selector.setToolTip(
            "Selected RUN branches only. Hiding an estimator does not alter the trial cohort."
        )
        self.estimator_selector.checksChanged.connect(self._estimator_selection_changed)

        self.selection_card = CollapsibleCard("Analysis cohort and visible traces", margins=8)
        self.selection_card.content_layout.addWidget(
            muted_label(
                "Cohort membership determines statistics and LOO peers. Hiding a trace never removes a peer."
            )
        )
        selection_row = QHBoxLayout()
        self.selection_columns = selection_row
        self.cohort_list = QListWidget()
        self.cohort_list.setObjectName("analysisCohortTrials")
        self.visible_list = QListWidget()
        self.visible_list.setObjectName("analysisVisibleTrials")
        for title, widget in (("Analysis cohort", self.cohort_list), ("Visible traces", self.visible_list)):
            box = QVBoxLayout()
            box.addWidget(QLabel(title))
            widget.setMinimumHeight(70)
            box.addWidget(widget)
            selection_row.addLayout(box, 1)
        estimator_column = QVBoxLayout()
        estimator_column.addWidget(QLabel("Estimator trajectories"))
        estimator_column.addWidget(self.estimator_selector, 1)
        selection_row.addLayout(estimator_column, 1)
        self.figure_selector = CheckableList()
        self.figure_selector.setObjectName("analysisEnabledFigures")
        self.figure_selector.setToolTip(
            "Only checked figures appear in Analysis and participate in Generate all.")
        for figures in FIGURE_HOMES.values():
            for figure_id in figures:
                self.figure_selector.add_check_item(
                    analysis_navigation_label(figure_id, self.service.definition(figure_id).title),
                    figure_id, checked=figure_id in DEFAULT_FIGURES)
                item = self.figure_selector.item(self.figure_selector.count() - 1)
                item.setToolTip(item.text())
        self.figure_selector.checksChanged.connect(self._enabled_figures_changed)
        figure_column = QVBoxLayout()
        figure_column.addWidget(QLabel("Enabled figures"))
        figure_column.addWidget(self.figure_selector, 1)
        selection_row.addLayout(figure_column, 1)
        from .analysis_video_selection import AnalysisVideoSelection

        self.video_selection = AnalysisVideoSelection(
            [trial.series for trial in self._trials.values()], self)
        self.video_selection.changed.connect(self._video_selection_changed)
        self.video_selection.loadRequested.connect(self._load_video_choices)
        from .analysis_style_selector import AnalysisStyleSelector
        self.style_selector = AnalysisStyleSelector(self)
        self.video_selection.layout().insertWidget(self.video_selection.layout().count() - 2, self.style_selector)
        self.style_selector.changed.connect(self._style_changed)
        selection_row.addWidget(self.video_selection, 1)
        self.selection_card.content_layout.addLayout(selection_row)
        apply_row = QHBoxLayout()
        self.apply_selection_button = QPushButton("Apply cohort / visibility")
        self.apply_selection_button.clicked.connect(self.apply_selection)
        apply_row.addWidget(self.apply_selection_button)
        all_button = QPushButton("Select all trials and traces")
        all_button.clicked.connect(self._select_all)
        apply_row.addWidget(all_button)
        apply_row.addStretch(1)
        self.selection_card.content_layout.addLayout(apply_row)
        self.selection_card.set_collapsed(True)
        self.cohort_splitter = QSplitter(Qt.Orientation.Vertical)
        self.cohort_splitter.setObjectName("analysisCohortSplitter")
        self.cohort_splitter.setChildrenCollapsible(False)
        self.cohort_splitter.addWidget(self.selection_card)
        layout.addWidget(self.cohort_splitter, 1)

        self.views = QTabWidget()
        self.views.setObjectName("analysisViews")
        self._pages = {}
        self._legacy_widgets = {
            "explore": overlay_tab,
            "repeatability": differences_tab,
            "distributions": overlay_tab.distributions_panel,
        }
        for home, title in (
            ("explore", "Trajectories"),
            ("distributions", "Distributions"),
            ("repeatability", "Repeatability"),
            ("geometry", "Geometry"),
        ):
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(0, 0, 0, 0)
            if home in self._legacy_widgets:
                page_layout.addWidget(self._legacy_widgets[home])
            self._pages[home] = page
            self.views.addTab(page, title)
        from .analysis_supplementary import SupplementaryPanel

        self.supplementary = SupplementaryPanel()
        self._all_generation_force = None
        self.supplementary.stateChanged.connect(self.stateChanged.emit)
        self.supplementary.stateChanged.connect(self._update_shared_actions)
        self.supplementary.exportCompleted.connect(self.exportCompleted.emit)
        self.supplementary.jobFinished.connect(self._supplementary_job_finished)
        self.supplementary.jobProgress.connect(self._supplementary_progress)
        self.supplementary.busyChanged.connect(self._update_shared_actions)
        self.supplementary.figure_combo.currentIndexChanged.connect(self._update_shared_actions)
        self.views.addTab(self.supplementary, "Supplementary")
        self.cohort_splitter.addWidget(self.views)
        self.cohort_splitter.setStretchFactor(1, 1)
        from .panel_preferences import CohortPanelPreferences

        self.panel_preferences = CohortPanelPreferences(
            self, self.cohort_splitter, self.selection_card, settings
        )
        self.views.currentChanged.connect(self._view_changed)

        self.scientific_panel = QWidget()
        scientific_layout = QVBoxLayout(self.scientific_panel)
        self.shared_toolbar = QWidget()
        toolbar_layout = QVBoxLayout(self.shared_toolbar)
        toolbar_layout.setContentsMargins(0, 0, 0, 0)
        figure_row = QHBoxLayout()
        self.figure_combo = QComboBox()
        self.figure_combo.setObjectName("analysisScientificFigure")
        self.figure_combo.currentIndexChanged.connect(self._figure_changed)
        figure_row.addWidget(self.figure_combo, 1)
        figure_row.addWidget(self.supplementary.figure_combo, 1)
        self.supplementary.local_toolbar.hide()
        self.paired_connections = QCheckBox("Dashed connections")
        self.paired_connections.setChecked(True)
        self.paired_connections.setToolTip(
            "Connect matched IMU–Video trials in box plots; does not change statistics. "
            "Figures without paired connections, including Supplementary, are unchanged.")
        self.paired_connections.toggled.connect(self._connection_visibility_changed)
        figure_row.addWidget(self.paired_connections)
        self.preview_button = QPushButton("Generate selected")
        self.preview_button.clicked.connect(self.start_scientific_preview)
        figure_row.addWidget(self.preview_button)
        self.generate_all_button = QPushButton("Generate all")
        self.generate_all_button.setToolTip(
            "Generate checked Analysis figures and Supplementary S1–S4 across all five tabs. "
            "S1–S4 use saved Methods studies and their original cohorts. "
            "Reuse them until source or settings change; no exports are modified.")
        self.generate_all_button.clicked.connect(self.generate_all_figures)
        figure_row.addWidget(self.generate_all_button)
        self.regenerate_all_button = QPushButton("Re-generate all")
        self.regenerate_all_button.setToolTip("Rebuild enabled figures even when saved artwork is available.")
        self.regenerate_all_button.clicked.connect(lambda: self.generate_all_figures(force=True))
        figure_row.addWidget(self.regenerate_all_button)
        self.interactive_preview_button = QPushButton("Enable interactive view")
        self.interactive_preview_button.setEnabled(False)
        self.interactive_preview_button.setToolTip(
            "Explore the selected figure's saved data with zoom, pan and curve visibility; no study rerun.")
        self.interactive_preview_button.clicked.connect(
            lambda: self.start_scientific_preview(interactive=True))
        self.cancel_preview_button = QPushButton("Cancel")
        self.cancel_preview_button.clicked.connect(self.cancel_scientific_preview)
        self.cancel_preview_button.hide()
        figure_row.addWidget(self.cancel_preview_button)
        self.export_all_button = QPushButton("Export all")
        self.export_all_button.setObjectName("analysisExportAll")
        self.export_all_button.setToolTip(
            "Export generated Analysis figures and saved S1–S4. Style 3 also renders "
            "the Figure 2 workflow and manuscript Figures 3–10 from the selected run, with TIFFs, PNGs and a print PDF.")
        self.export_all_button.clicked.connect(lambda: self.export_all_figures())
        figure_row.addWidget(self.export_all_button)
        self.article_pdf_button = QPushButton("View manuscript figures…")
        self.article_pdf_button.setToolTip("Browse manuscript figures and captions from the last complete export")
        self.article_pdf_button.hide()
        self.article_pdf_button.clicked.connect(self._open_exported_article)
        self.export_selected_button = QPushButton("Export selected figure…")
        self.export_selected_button.setToolTip(
            "Export the selected figure with its standard publication view, "
            "ignoring interactive zoom, pan and curve-visibility changes.")
        self.export_selected_button.setObjectName("analysisExportSelected")
        self.export_selected_button.setEnabled(False)
        self.export_selected_button.clicked.connect(lambda: self.export_selected_figure())
        figure_row.addWidget(self.export_selected_button)
        figure_row.addWidget(self.article_pdf_button)
        self.use_view_button = QPushButton("Export current view…")
        self.use_view_button.setToolTip(
            "Export the interactive figure with the current axis limits and visible curves. "
            "Enable interactive view first; saved artwork is unchanged.")
        self.use_view_button.setEnabled(False)
        self.use_view_button.clicked.connect(lambda: self.export_selected_figure(use_current_view=True))
        figure_row.addWidget(self.interactive_preview_button)
        figure_row.addWidget(self.use_view_button)
        toolbar_layout.addLayout(figure_row)
        self.generation_progress = QProgressBar()
        self.generation_progress.hide()
        toolbar_layout.addWidget(self.generation_progress)
        self.figure_message = QLabel("Select a source and preview this scientific figure.")
        self.figure_message.setWordWrap(True)
        self.figure_message.hide()
        toolbar_layout.addWidget(self.figure_message)
        scientific_layout.addWidget(self.shared_toolbar)
        self.figure_host = QWidget()
        self.figure_host_layout = QVBoxLayout(self.figure_host)
        self.figure_host_layout.setContentsMargins(0, 0, 0, 0)
        scientific_layout.addWidget(self.figure_host, 1)
        self._preview_poll.timeout.connect(self._update_shared_actions)

        self._cohort_ids = ()
        self._visible_ids = ()
        for control in (overlay_tab.series_filter, overlay_tab.direction_filter, overlay_tab.alignment):
            control.currentIndexChanged.connect(self._interactive_changed)
        for control in (overlay_tab.show_median, overlay_tab.show_individual):
            control.toggled.connect(self._interactive_changed)
        for control in (differences_tab.metric_combo, differences_tab.pairwise_policy):
            control.currentIndexChanged.connect(self._interactive_changed)
        for control in (differences_tab.series_filter, differences_tab.direction_filter):
            control.currentIndexChanged.connect(self._repeatability_filter_changed)
        self._populate_figures()
        self._mode_changed()

    def use_global_run_selector(self):
        for widget in (self.analysis_heading, self.source_label, self.source_selector,
                       self.scope_label, self.view_mode):
            widget.hide()

    def set_figure_controls_visible(self, visible):
        self._figure_controls_visible = bool(visible)
        self.supplementary.set_figure_controls_visible(visible)
        for widget in self._recent_previews.values():
            widget.set_controls_visible(self._figure_controls_visible)

    def capture_artifacts(self, root):
        """Save prepared artwork only; never render on the GUI/save path."""
        from .session_save_io import save_io

        return save_io("Saving generated Analysis figures", self._figure_artifacts.capture, root)

    @property
    def has_saved_artifacts(self):
        return bool(self.supplementary.artifacts.records) or any(
            key[1] not in RETIRED_EXPERIMENTAL_IDS for key in self._figure_artifacts._records)

    def _deferred_specification_payload(self):
        state = self._deferred_state or {}
        return state.get("source_specification") or (state.get("preview") or {}).get(
            "analysis_specification", {})

    def restore_artifacts(self, root, state=None):
        from cervical_imu_lab.services.analysis_figure_cache import AnalysisFigureCache

        self._figure_artifacts = AnalysisFigureCache()
        try:
            self._figure_artifacts.restore(root, state)
        except (OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
            self.statusMessage.emit(f"Saved Analysis artwork unavailable: {exc}; numerical results retained.")
        self._schedule_cached_preview()

    def hydrate_source(self):
        """Explicit numerical interaction; a saved raster alone needs no source."""
        if self._result is not None:
            return True
        if self._deferred_state is None:
            raise ValueError("Select an exact Analysis result")
        manager = getattr(self.window(), "_deferred_workspace", None)
        if manager is not None and not manager.ready("analysis"):
            manager.request("analysis")
            self.figure_message.setText(
                "Loading exact numerical inputs in the background; then choose Preview.")
            self.figure_message.show()
            return False
        state = self.capture_state()
        self.restore_state(state, self._runs, defer_source=False)
        if self._result is None:
            raise ValueError("The exact Analysis numerical source could not be loaded")
        return True

    def _install_saved_artifact(self, analysis):
        self._verify_artifact_source()
        cached = self._figure_artifacts.get(
            analysis, self.selected_figure_id, self.paired_connections.isChecked())
        if cached is None:
            return False
        from PySide6.QtGui import QPixmap

        from .saved_figure_preview import SavedFigurePreview

        pixmap = QPixmap()
        if not pixmap.loadFromData(dict(cached.artifact.files)["figure.png"], "PNG"):
            raise ValueError("Saved Analysis preview PNG cannot be decoded")
        self._invalidate_preview("")
        self._artifact_preview = True
        self.figure_host_layout.addWidget(SavedFigurePreview(pixmap, self.figure_host))
        self.interactive_preview_button.show()
        self.interactive_preview_button.setToolTip(
            "Saved generated artwork · exact source and settings · numerical data not loaded for display. "
            "Enable interactive view to explore; exported artwork remains unchanged.")
        self.figure_message.clear()
        self.figure_message.hide()
        # Keep exact selection provenance for the next save, but a raster alone
        # does not enable interactive export or grant scientific approval.
        import json

        specification = json.loads(dict(cached.artifact.files)["specification.json"])
        self._preview_binding = {
            "figure_id": self.selected_figure_id, "analysis_specification": analysis.canonical_payload(),
            "analysis_sha256": analysis.sha256, "figure_data_sha256": specification["figure_data_sha256"],
        }
        self.export_selected_button.setEnabled(True)
        self.interactive_preview_button.setEnabled(True)
        self.use_view_button.setEnabled(False)
        return True

    def _verify_artifact_source(self):
        """Saved sealed owners are immutable; live mutable callers keep guards."""
        if self._result is None:
            return
        from cervical_imu_lab.services.immutable_result import is_sealed_result
        from cervical_imu_lab.services.preview_snapshot import source_stamp

        if is_sealed_result(self._result):
            return
        digest = self._digests[self._result.run_id]
        entry = self._source_cache.sources.get((id(self._result), digest))
        changed = (source_stamp(self._result) != entry[1] if entry is not None else
                   result_semantic_sha256(self._result) != digest)
        if changed:
            raise ValueError("Analysis source changed; register its new revision before reusing figures")

    @property
    def result(self):
        return self._result

    @property
    def selected_figure_id(self):
        if self.current_view == "supplementary":
            return ""
        return str(self.figure_combo.currentData() or "")

    @property
    def current_view(self):
        return ANALYSIS_VIEWS[max(0, self.views.currentIndex())]

    def set_shared_video_registry(self, registry):
        self._paired_video_registry = registry
        self.pairedVideoChanged.connect(self._paired_video_changed)
        registry.subscribe(self.pairedVideoChanged.emit)
        self._refresh_video_choices()

    def _refresh_video_choices(self):
        self.video_selection.refresh(self._result, getattr(self, '_paired_video_registry', None))

    def _load_video_choices(self):
        if self.hydrate_source():
            self._refresh_video_choices()

    def _video_selection_changed(self):
        if not self._updating:
            self._invalidate_preview("Analysis video tracking changed; generate figures for this selection. "
                                     "Processing geometry and timing are unchanged.")
            self.stateChanged.emit()

    def _style_changed(self):
        if not self._updating:
            self.supplementary.set_style(self.style_selector.encoded())
            self._invalidate_preview("Figure style changed. Generate artwork to apply; no study rerun.")
            self.stateChanged.emit()

    def _paired_video_changed(self):
        self._refresh_video_choices()
        if self._preview_binding and (self._result is not None or self._deferred_state is not None):
            old = self._preview_binding['analysis_specification'].get('video_sources_sha256', '')
            if old != self._video_binding_identity():
                self._invalidate_preview('Video binding changed; preview the newly selected exact revision.')

    def register_result(self, result, select=False):
        # Descriptor hashes are declarations for an exact selector, not proof
        # that numerical data has already been materialized or verified.
        digest = (result.publication_sha256 if isinstance(result, RunHistoryDescriptor)
                  else result_semantic_sha256(result))
        if result.run_id in self._digests and self._digests[result.run_id] != digest:
            raise ValueError("Analysis already contains a different result with this run ID")
        existing = self._runs.get(result.run_id)
        # Reopening a saved entry must not turn the selector into an unbounded
        # strong-reference cache. The selected numerical result has its own slot.
        self._runs[result.run_id] = existing if isinstance(existing, RunHistoryDescriptor) else result
        self._digests[result.run_id] = digest
        self.source_selector.set_sources(
            [
                (run_id, self._digests[run_id], f"{run_id} · {item.algorithm_name}"
                 + (" · load on selection" if isinstance(item, RunHistoryDescriptor) else ""))
                for run_id, item in self._runs.items()
            ]
        )
        if select:
            self.select_result(result.run_id)

    def register_processing_result(self, result, *, kept_preview_ids=()):
        """Keep the latest unselected preview, not every transient Processing edit.

        Explicitly selected/kept previews and calibration evidence are retained by
        their own owners. None of these registrations changes the Analysis source.
        """
        retained = set(kept_preview_ids)
        if self._result is not None:
            retained.add(self._result.run_id)
        for run_id, old in tuple(self._runs.items()):
            if isinstance(old, RunHistoryDescriptor):
                continue  # Retained saved history is not a transient Processing preview.
            if old.mode.value == "preview" and run_id not in retained and run_id != result.run_id:
                self._runs.pop(run_id)
                self._digests.pop(run_id)
        self.register_result(result, select=False)

    def select_result(self, run_id):
        if run_id not in self._runs:
            raise ValueError("The requested Analysis result is not registered")
        blocker = QSignalBlocker(self.source_selector)
        self.source_selector.select_identity(run_id, self._digests[run_id])
        del blocker
        if self._result is None or self._result.run_id != run_id:
            self._source_selected(self.source_selector.currentData())

    def _source_selected(self, reference):
        if self._updating:
            return
        if not reference or reference["id"] not in self._runs:
            self._clear_source("No exact Analysis source selected.")
            return
        result = self._runs[reference["id"]]
        if reference["sha256"] != self._digests[result.run_id]:
            self._clear_source("The selected Analysis source changed; explicit selection is required.")
            return
        from .session_history_ui import resolve_entry

        pending = self.capture_state()
        pending.update(selected_run_id=result.run_id, source_sha256=self._digests[result.run_id])
        if isinstance(result, RunHistoryDescriptor):
            pending.update(cohort_trial_ids=list(result.trial_ids), visible_trial_ids=list(result.trial_ids))
            manager = getattr(self.window(), "_deferred_workspace", None)
            if manager is not None and not manager.ready("analysis"):
                pending.update(preview=None, source_specification=None, scientific_numerical_state=None)
                pending.pop("estimator_branch_ids", None)
                self.restore_state(pending, self._runs, defer_source=True)
                manager.request("analysis")
                return
        try:
            result = resolve_entry(self, result)
        except Exception as exc:
            self._clear_source(f"Exact Analysis source could not be loaded: {exc}")
            self._unresolved_state = pending
            return
        self._result = result
        self._deferred_state = None
        self._populate_estimators()
        self._unresolved_state = None
        self._cohort_ids = tuple(result.trial_series)
        self._visible_ids = self._cohort_ids
        self._fill_selection_lists()
        self._apply_current_selection()

    def _clear_source(self, message):
        self._result = None
        self._deferred_state = None
        self._unresolved_state = None
        self._cohort_ids = self._visible_ids = ()
        self._refresh_video_choices()
        self.cohort_list.clear()
        self.visible_list.clear()
        self.estimator_selector.clear()
        self.estimator_selector.setEnabled(False)
        self.overlay_tab.result = None
        self.differences_tab.result = None
        self.overlay_tab._replot()
        self.differences_tab._replot()
        self.overlay_tab.endpoint_boxplots.set_observations(())
        self.overlay_tab.sensor_displacement_boxplots.set_observations(())
        self.scope_label.setText(message)
        self._invalidate_preview(message)
        self.stateChanged.emit()

    def _populate_estimators(self, selected=None, *, legacy_single_default=False):
        from cervical_imu_lab.services.estimator_branches import iter_estimator_branches
        from cervical_imu_lab.services.estimator_overlays import BRANCH_LABELS

        self.estimator_selector.clear()
        branches = iter_estimator_branches(self._result) if self._result is not None else {}
        if len(branches) == 1 and legacy_single_default and not selected:
            selected = None  # Older sessions hid this selector; empty meant the primary, not no traces.
        if selected is None:
            saved = (self._settings.value("appearance/analysis_estimator_branches", [])
                     if self._settings else [])
            selected = (tuple(key for key in saved if key in branches)
                        if isinstance(saved, (list, tuple)) else ())
            if not selected:
                from cervical_imu_lab.services.estimator_branches import primary_branch_id

                selected = (("causal_vqf",) if "causal_vqf" in branches
                            else (primary_branch_id(self._result),) if branches else ())
        for key in branches:
            self.estimator_selector.add_check_item(BRANCH_LABELS.get(key, key), key,
                                                    checked=selected is None or key in selected)
        self.estimator_selector.setEnabled(bool(branches))
        self.estimator_selector.setToolTip(
            f"{len(branches)} estimator trajectory/trajectories stored in this RUN. "
            "Requested but uncomputed estimators cannot be displayed."
            if branches else "Select a saved RUN with calculated trajectories.")
        if len(branches) > 1 and not self._updating:
            self.view_mode.setCurrentIndex(self.view_mode.findData("scientific"))

    def _estimator_selection_changed(self):
        if not self._updating:
            if self._settings is not None:
                selected = self.estimator_selector.checked_data()
                key = "appearance/analysis_estimator_branches"
                if len(selected) > 1:
                    self._settings.setValue(key, list(selected))
                else:
                    self._settings.remove(key)
            self._invalidate_preview("Estimator visibility changed; preview before figure export.")
            self.stateChanged.emit()

    def _fill_selection_lists(self):
        self._refresh_video_choices()
        self.cohort_list.clear()
        self.visible_list.clear()
        if self._result is None:
            return
        for name in self._result.trial_series:
            trial = self._trials.get(name)
            label = name if trial is None else f"{name} · {trial.series} · {trial.direction}"
            for widget, selected in (
                (self.cohort_list, self._cohort_ids),
                (self.visible_list, self._visible_ids),
            ):
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, name)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if name in selected else Qt.CheckState.Unchecked)
                widget.addItem(item)

    @staticmethod
    def _checked(widget):
        return tuple(
            widget.item(index).data(Qt.ItemDataRole.UserRole)
            for index in range(widget.count())
            if widget.item(index).checkState() == Qt.CheckState.Checked
        )

    def apply_selection(self):
        if self._result is None:
            return
        cohort = self._checked(self.cohort_list)
        visible = self._checked(self.visible_list)
        if not cohort:
            self.scope_label.setText("Select at least one trial for the analysis cohort.")
            return
        # Explicitly explain pending selection mismatch; do not silently drop IDs.
        if not set(visible).issubset(cohort):
            self.scope_label.setText("Visible traces must be in the cohort; uncheck excluded visible trials.")
            return
        self._cohort_ids, self._visible_ids = cohort, visible
        self._apply_current_selection()

    def set_selection(self, cohort_trial_ids, visible_trial_ids=None):
        if self._result is None:
            raise ValueError("select an Analysis source first")
        spec = make_analysis_specification(
            self._result,
            cohort_trial_ids=cohort_trial_ids,
            visible_trial_ids=visible_trial_ids,
            statistics_policy="legacy_ui_v1",
        )
        self._cohort_ids, self._visible_ids = spec.cohort_trial_ids, spec.visible_trial_ids
        self._fill_selection_lists()
        self._apply_current_selection()

    def _select_all(self):
        if self._result is not None:
            self.set_selection(tuple(self._result.trial_series))

    def _apply_current_selection(self, *, prepared_spec=None):
        if self._updating or self._result is None:
            return
        spec = prepared_spec or make_analysis_specification(
            self._result,
            cohort_trial_ids=self._cohort_ids,
            visible_trial_ids=self._visible_ids,
            statistics_policy="legacy_ui_v1",
        )
        # make_analysis_specification computes the current source fingerprint
        # and validates cohort membership in this same synchronous operation.
        # Restoration passes that exact spec without another make/hash pass.
        projected = _project_validated_result(self._result, spec)
        self.overlay_tab.set_analysis_selection(self._cohort_ids, self._visible_ids)
        self.overlay_tab.set_result(projected)
        self.differences_tab.set_visible_trials(self._visible_ids)
        self.differences_tab.set_result(projected)
        self._update_scope_label()
        self._invalidate_preview("Selection changed. Preview the exact scientific figure again.")
        self.stateChanged.emit()
        self._schedule_cached_preview()

    def _update_scope_label(self):
        if self._result is None:
            return
        self.scope_label.setText(
            f"Source {self._result.run_id} · cohort n={len(self._cohort_ids)} · "
            f"visible n={len(self._effective_visible_ids())} · "
            f"distributions n={len(self._cohort_ids)} (shared analysis cohort) · "
            "phase or native trial-relative time; no hardware cross-trial synchronization."
        )

    def _effective_visible_ids(self):
        if self.current_view != "explore":
            return self._visible_ids
        return tuple(
            name
            for name in self._visible_ids
            if name in self._trials
            and (
                self.overlay_tab.series_filter.currentText() == "All"
                or self._trials[name].series == self.overlay_tab.series_filter.currentText()
            )
            and (
                self.overlay_tab.direction_filter.currentText() == "All"
                or self._trials[name].direction == self.overlay_tab.direction_filter.currentText()
            )
        )

    def current_specification(self):
        if self._result is None and self._deferred_state is None:
            raise ValueError("Select an exact Analysis result")
        if self.estimator_selector.count() and not self.estimator_selector.checked_data():
            raise ValueError("Select at least one estimator trajectory")
        cohort = self._cohort_ids
        visible = self._effective_visible_ids()
        scope = "declared_cohort"
        native = (
            self.current_view == "explore" and self.overlay_tab.alignment.currentText() == "Absolute time"
        )
        run_id = self._result.run_id if self._result is not None else self._deferred_state["selected_run_id"]
        return AnalysisSpecification(
            run_id,
            self._digests[run_id],
            tuple(cohort),
            tuple(visible),
            time_basis="native_trial_time" if native else "normalized_phase",
            statistics_policy="legacy_stage14_v1"
            if self.view_mode.currentData() == "scientific"
            else "legacy_ui_v1",
            scope=scope,
            estimator_branch_ids=(tuple(self._deferred_specification_payload().get(
                "estimator_branch_ids", ()))
                if self._result is None else
                (self.estimator_selector.checked_data() if self.estimator_selector.count() > 1 else ())),
            video_sources_sha256=self._video_binding_identity(),
            figure_style=self.style_selector.encoded(),
        )

    def _video_bindings(self):
        from cervical_imu_lab.services.paired_video_boxplots import capture_bindings
        return capture_bindings(getattr(self, '_paired_video_registry', None),
                                (self._result.run_id if self._result is not None else
                                 self._deferred_state["selected_run_id"]), self._cohort_ids,
                                run=self._result, selections=self.video_selection.selections())

    def _video_binding_identity(self):
        if self._result is None and self._deferred_state is not None:
            registry = getattr(self, "_paired_video_registry", None)
            run_id = self._deferred_state["selected_run_id"]
            loaded = (getattr(self.window(), "_deferred_shared_video_installed", False)
                      or run_id in getattr(registry, "runs", {}))
            if not loaded:
                return self._deferred_specification_payload().get("video_sources_sha256", "")
        if not hasattr(self, '_paired_video_registry'):
            from cervical_imu_lab.services.processing_video_evidence import has_frozen_video

            if self._result is None or not has_frozen_video(self._result):
                return ''
        from cervical_imu_lab.services.paired_video_boxplots import binding_identity
        return binding_identity(self._video_bindings())

    def _connection_visibility_changed(self, *_args):
        if getattr(self, '_canvas', None) is not None:
            from cervical_imu_lab.services.paired_boxplot_rendering import set_connections
            set_connections(self._canvas.figure, self.paired_connections.isChecked())
            self._canvas.draw_idle()
        if not self._updating:
            self.stateChanged.emit()
            if getattr(self, "_artifact_preview", False):
                self._invalidate_preview(
                    "Connection styling changed; choose Preview to prepare this variant.")
                self._schedule_cached_preview()

    def open_view(self, view_id):
        if view_id not in ANALYSIS_VIEWS:
            raise ValueError("Unknown Analysis view")
        self.views.setCurrentIndex(ANALYSIS_VIEWS.index(view_id))

    def _view_changed(self, *_args):
        if self._updating:
            return
        if self._previous_view in FIGURE_HOMES and self.figure_combo.currentData():
            self._figure_choices[self._previous_view] = self.figure_combo.currentData()
        self._previous_view = self.current_view
        self._populate_figures()
        self._mode_changed()

    def _populate_figures(self):
        if self.current_view == "supplementary":
            return
        blocker = QSignalBlocker(self.figure_combo)
        self.figure_combo.clear()
        for figure_id in FIGURE_HOMES[self.current_view]:
            if figure_id not in self.figure_selector.checked_data():
                continue
            self.figure_combo.addItem(
                analysis_navigation_label(figure_id, self.service.definition(figure_id).title), figure_id
            )
        index = self.figure_combo.findData(self._figure_choices[self.current_view])
        self.figure_combo.setCurrentIndex(max(0, index))
        del blocker

    def _enabled_figures_changed(self):
        if self._updating:
            return
        self._populate_figures()
        self._invalidate_preview("Select an enabled figure to preview.")
        self.stateChanged.emit()
        self._schedule_cached_preview()

    def _mode_changed(self, *_args):
        if self._updating:
            return
        if self.current_view == "supplementary":
            self._attach_current_panel()
            self.stateChanged.emit()
            return
        if (
            self.estimator_selector.count() > 1 or self.current_view == "geometry"
        ) and self.view_mode.currentData() == "interactive":
            # The legacy interactive plots contain only the primary result and
            # must not advertise a checked multibranch selection they cannot draw.
            # Geometry has only the shared scientific renderer.
            blocker = QSignalBlocker(self.view_mode)
            self.view_mode.setCurrentIndex(self.view_mode.findData("scientific"))
            del blocker
        self._attach_current_panel()
        if (self._batch_request is not None or self._export_request is not None
                or self._all_generation_force is not None):
            self.stateChanged.emit()
            return
        self._update_scope_label()
        self._invalidate_preview("Select a source and preview this scientific figure.")
        self.stateChanged.emit()
        self._schedule_cached_preview()

    def _attach_current_panel(self):
        """Reconcile layout after signal-blocked startup/session tab restoration."""
        supplementary = self.current_view == "supplementary"
        self.selection_card.show()
        self.figure_combo.setVisible(not supplementary)
        self.supplementary.figure_combo.setVisible(supplementary)
        self.paired_connections.show()
        self.use_view_button.show()
        self.interactive_preview_button.show()
        self.preview_button.setText("Generate selected")
        toolbar_host = self.supplementary if supplementary else self.scientific_panel
        if toolbar_host.layout().indexOf(self.shared_toolbar) < 0:
            toolbar_host.layout().insertWidget(0, self.shared_toolbar)
        self.shared_toolbar.show()
        self._update_shared_actions()
        if supplementary:
            with QSignalBlocker(self.view_mode):
                self.view_mode.setCurrentIndex(self.view_mode.findData("scientific"))
            # A standard figure's missing-source warning does not describe S1–S4.
            if self.figure_message.text().startswith(("Saved figure unavailable:", "Figure unavailable:")):
                self.figure_message.hide()
            self.scientific_panel.hide()
            return
        if self.current_view == "geometry":
            blocker = QSignalBlocker(self.view_mode)
            self.view_mode.setCurrentIndex(self.view_mode.findData("scientific"))
            del blocker
        scientific = self.view_mode.currentData() == "scientific"
        for widget in self._legacy_widgets.values():
            widget.setVisible(not scientific)
        page = self._pages[self.current_view]
        if page.layout().indexOf(self.scientific_panel) < 0:
            page.layout().addWidget(self.scientific_panel)
        self.scientific_panel.setVisible(scientific)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if self._updating:
            return
        if self._previous_view != self.current_view:
            self._view_changed()
        else:
            self._attach_current_panel()
        # Opening a tab is layout-only. Saved preview identity is retained;
        # expensive validation/rendering requires an explicit Preview action.

    def _figure_changed(self, *_args):
        if not self._updating:
            self._figure_choices[self.current_view] = self.selected_figure_id
            self._invalidate_preview("Selected scientific figure changed. Preview before export.")
            self.stateChanged.emit()
            self._schedule_cached_preview()

    def _schedule_cached_preview(self):
        # Never calculate an uncached figure just because a tab is opened.
        generation = self._preview_generation
        QTimer.singleShot(0, self, lambda: self._open_cached_preview()
                          if generation == self._preview_generation else None)

    def _open_cached_preview(self):
        if (self._updating or self._preview_future is not None or self._canvas is not None
                or getattr(self, "_artifact_preview", False) or not self.selected_figure_id):
            return
        try:
            analysis = self.current_specification()
            if self._install_saved_artifact(analysis):
                return
            if self._cached_figure(analysis) is not None:
                self.start_scientific_preview()
        except ValueError as exc:
            self.figure_message.setText(
                f"Saved figure unavailable: {exc}; use Generate selected or Re-generate all.")
            self.figure_message.show()

    def _interactive_changed(self, *_args):
        if not self._updating:
            self._update_scope_label()
            self._invalidate_preview(
                "Analysis display/settings changed; preview again before figure export."
            )
            self.stateChanged.emit()

    def _repeatability_filter_changed(self, *_args):
        if self._updating or self._result is None:
            return
        series = self.differences_tab.series_filter.currentText()
        direction = self.differences_tab.direction_filter.currentText()
        names = tuple(
            name
            for name in self._result.trial_series
            if name in self._trials
            and (series == "All" or self._trials[name].series == series)
            and (direction == "All" or self._trials[name].direction == direction)
        )
        if names:
            self.set_selection(names)
        else:
            self.scope_label.setText("No trials match those repeatability cohort filters.")
            self._invalidate_preview("No eligible repeatability cohort.")

    def _invalidate_preview(self, message):
        self._preview_generation += 1
        self._preview_cancel.set()
        self._preview_binding = None
        self._preview_figure_spec = None
        self._artifact_preview = False
        self.interactive_preview_button.setEnabled(False)
        self.export_selected_button.setEnabled(False)
        self.use_view_button.setEnabled(False)
        self.generation_progress.hide()
        self.figure_message.setText(message)
        self.figure_message.setVisible(message.startswith("Figure unavailable:"))
        while self.figure_host_layout.count():
            item = self.figure_host_layout.takeAt(0)
            if item.widget() is not None:
                if item.widget() in self._recent_previews.values():
                    item.widget().hide()
                else:
                    item.widget().deleteLater()
        self._canvas = None

        if message and not message.startswith("Figure unavailable:"):
            placeholder = QLabel("Select a RUN and use Generate selected.")
            placeholder.setWordWrap(True)
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.figure_host_layout.addWidget(placeholder)

    def start_scientific_preview(self, *, interactive=False):
        """User action: capture controls only, then prepare in a cancellable worker."""
        if self._preview_future is not None or self.supplementary.busy:
            return False
        if self.current_view == "supplementary":
            if interactive:
                return self.supplementary.enable_interactive()
            self.supplementary.generate()
            return True
        try:
            if not self.selected_figure_id:
                raise ValueError("Enable at least one figure in this tab")
            if self.view_mode.currentData() != "scientific":
                raise ValueError("Choose Scientific figure investigation first")
            analysis = self.current_specification()
            if not interactive and self._install_saved_artifact(analysis):
                return True
            if self._result is None:
                if not self.hydrate_source():
                    return False
                analysis = self.current_specification()
            self._invalidate_preview("Preparing scientific preview…")
            self._preview_cancel = Event()
            self._preview_started = perf_counter()
            self._preview_request = (
                self._preview_generation, self._result, analysis, self.selected_figure_id)
            from .analysis_preview_job import EXECUTOR, prepare_preview

            self._preview_future = EXECUTOR.submit(
                prepare_preview, self.service, self._result, analysis, self.selected_figure_id,
                self._preview_cancel, cache=self._source_cache,
                video_bindings=self._video_bindings(),
                artifact_store=self._figure_artifacts, connections=self.paired_connections.isChecked(),
                existing_figure=self._cached_figure(analysis),
                existing_specification=self._cached_specification(analysis))
            self.preview_button.setEnabled(False)
            self.generate_all_button.setEnabled(False)
            self.cancel_preview_button.show()
            self.figure_message.setText("Preparing scientific preview… You can change tabs or cancel.")
            self.figure_message.show()
            self._preview_poll.start()
            return True
        except Exception as exc:
            self._invalidate_preview(f"Figure unavailable: {exc}")
            return False

    def cancel_scientific_preview(self):
        self._all_generation_force = None
        self.supplementary._cancel.set()
        self._invalidate_preview("Preview cancelled. Select Generate selected to try again.")
        self.figure_message.show()

    def generate_all_figures(self, *, force=False):
        """One action across all five tabs; Methods evidence is never recomputed."""
        if self._preview_future is not None or self.supplementary.busy:
            return False
        self._all_generation_force = force
        self._supplementary_generation_summary = ""
        if self._result is not None or self._deferred_state is not None:
            if not self._generate_standard_figures(force=force):
                self._all_generation_force = None
                self._update_shared_actions()
                return False
        else:
            self.figure_message.setText("Other Analysis groups skipped: no Processing result selected.")
        if self._preview_future is None:
            self._start_supplementary_generation()
        self._update_shared_actions()
        return True

    def _start_supplementary_generation(self):
        if self._all_generation_force is None:
            return
        self._standard_generation_summary = self.figure_message.text()
        try:
            self.supplementary.generate(True, force=self._all_generation_force)
        except Exception as exc:
            self._all_generation_force = None
            self.figure_message.setText(self.figure_message.text() + f" · Supplementary unavailable: {exc}")
        self.figure_message.show()

    def _supplementary_job_finished(self, success):
        force, self._all_generation_force = self._all_generation_force, None
        summary = self.supplementary.status.text()
        if force is not None:
            self._supplementary_generation_summary = summary
            self.figure_message.setText(
                self._standard_generation_summary + " · Supplementary: " + summary)
        else:
            self.figure_message.setText(summary)
        self.figure_message.setToolTip(summary)
        self.figure_message.setVisible(not success or not self.supplementary.status.isHidden())
        if self.generation_progress.maximum() == 0:
            self.generation_progress.hide()
        self._update_shared_actions()

    def _supplementary_progress(self, message):
        self.figure_message.setText("Supplementary · " + message)
        self.figure_message.show()
        self.generation_progress.setRange(0, 0)
        self.generation_progress.show()

    def _update_shared_actions(self, *_args):
        if not hasattr(self, "preview_button"):
            return
        busy = (self._preview_future is not None or self.supplementary.busy
                or self._all_generation_force is not None)
        for button in (self.preview_button, self.generate_all_button, self.regenerate_all_button,
                       self.export_all_button):
            button.setEnabled(not busy)
        self.selection_card.setEnabled(not busy)
        self.figure_combo.setEnabled(not busy)
        self.supplementary.figure_combo.setEnabled(not busy)
        self.supplementary.summary.setEnabled(not busy)
        self.paired_connections.setEnabled(not busy)
        self.interactive_preview_button.setEnabled(not busy)
        self.cancel_preview_button.setVisible(busy)
        if self.current_view == "supplementary":
            ready = self.supplementary.figure_combo.currentData() in self.supplementary.artifacts.records
            self.export_selected_button.setEnabled(
                not busy and ready)
            self.interactive_preview_button.setEnabled(
                not busy and ready and not self.supplementary.interactive_ready)
            self.use_view_button.setEnabled(not busy and self.supplementary.interactive_ready)
        else:
            ready = self._preview_binding is not None and (self._canvas is not None or self._artifact_preview)
            self.export_selected_button.setEnabled(not busy and ready)
            self.use_view_button.setEnabled(not busy and ready and self._canvas is not None)
            self.interactive_preview_button.setEnabled(not busy and self._canvas is None and ready)

    def _generate_standard_figures(self, *, force=False):
        """Prepare all Analysis groups for one exact source/settings selection."""
        if self._preview_future is not None:
            return False
        try:
            self._verify_artifact_source()
            if self.view_mode.currentData() != "scientific":
                raise ValueError("Choose Scientific figure investigation first")
            analysis = self.current_specification()
            requests = []
            for home, figures in FIGURE_HOMES.items():
                native = home == "explore" and self.overlay_tab.alignment.currentText() == "Absolute time"
                selection = replace(
                    analysis, time_basis="native_trial_time" if native else "normalized_phase")
                requests.extend((selection, figure_id) for figure_id in figures
                                if figure_id in self.figure_selector.checked_data())
            if not requests:
                self.figure_message.setText("No standard figures enabled.")
                return True
            reused = [] if force else [(selection, fid) for selection, fid in requests
                if self._figure_artifacts.get(selection, fid,
                    self.paired_connections.isChecked()) is not None]
            requests = [item for item in requests if item not in reused]
            self._batch_reused_count = len(reused)
            if not requests:
                self._install_saved_artifact(analysis)
                self.figure_message.setText(
                    f"Completed · {len(reused)} saved figures reused; no recalculation. "
                    + getattr(self, "_supplementary_generation_summary", ""))
                self.figure_message.show()
                return True
            if self._result is None:
                if not self.hydrate_source():
                    return False
            self._invalidate_preview("Generating all scientific figures…")
            self._preview_cancel = Event()
            self._preview_started = perf_counter()
            self._batch_request = (self._preview_generation, self._result, requests)
            self._batch_progress = Queue()
            existing = {} if force else dict(self._prepared_previews)
            from .analysis_preview_job import EXECUTOR, prepare_all_previews

            self._preview_future = EXECUTOR.submit(
                prepare_all_previews, self.service, self._result, requests,
                self._preview_cancel, self._source_cache, self._batch_progress, existing,
                self._video_bindings(), self._figure_artifacts, self.paired_connections.isChecked(), force)
            self.preview_button.setEnabled(False)
            self.generate_all_button.setEnabled(False)
            self.cancel_preview_button.show()
            self.generation_progress.setRange(0, len(requests))
            self.generation_progress.setValue(0)
            self.generation_progress.show()
            self.figure_message.setText("Running · Preparing immutable source…")
            self.figure_message.show()
            self._preview_poll.start()
            return True
        except Exception as exc:
            self._batch_request = None
            self._invalidate_preview(f"Figure unavailable: {exc}")
            return False

    def export_all_figures(self, *, directory=None):
        if self._preview_future is not None or self.supplementary.busy:
            return False
        records = []
        try:
            # A Methods-only session can export saved S figures without a Processing RUN.
            analysis = None
            if self._result is not None or self._deferred_state is not None:
                self._verify_artifact_source()
                analysis = self.current_specification()
            if self.view_mode.currentData() != "scientific":
                raise ValueError("Choose Scientific figure investigation first")
            skipped = []
            enabled = set(self.figure_selector.checked_data())
            for home, figures in FIGURE_HOMES.items():
                if analysis is None:
                    skipped.extend({"figure_id": fid, "reason": "No Processing result selected"}
                                   for fid in figures if fid in enabled)
                    continue
                native = home == "explore" and self.overlay_tab.alignment.currentText() == "Absolute time"
                selection = replace(analysis,
                                    time_basis="native_trial_time" if native else "normalized_phase")
                for figure_id in figures:
                    if figure_id not in enabled:
                        continue
                    prepared = self._prepared_previews.get((selection.sha256, figure_id))
                    cached = self._figure_artifacts.get(selection, figure_id,
                                                       self.paired_connections.isChecked())
                    if cached is not None:
                        from types import SimpleNamespace

                        artifact_key = (cached.specification_sha256, cached.connections)
                        self._export_artifacts[artifact_key] = cached.artifact
                        records.append((selection, figure_id, None,
                                        SimpleNamespace(sha256=cached.specification_sha256)))
                    elif prepared is None:
                        skipped.append({"figure_id": figure_id,
                                        "reason": "Not generated for the current selection"})
                    else:
                        records.append((selection, figure_id, *prepared))
            from cervical_imu_lab.services.analysis_supplementary import FIGURES as SUPPLEMENTARY_FIGURES

            supplementary = []
            for figure_id in SUPPLEMENTARY_FIGURES:
                artifact = self.supplementary.styled_artifact(figure_id)
                if artifact is None:
                    skipped.append({"figure_id": figure_id, "reason": "Supplementary figure not generated"})
                else:
                    supplementary.append(artifact)
            if not records and not supplementary:
                raise ValueError("Generate enabled figures for the current selection before exporting")
            if directory is None:
                directory = QFileDialog.getExistingDirectory(self, "Export Analysis figures")
            if not directory:
                return False
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            from cervical_imu_lab.services.figure_view import apply_view

            from .analysis_export_job import export_analysis_figures
            from .analysis_preview_job import EXECUTOR

            detached = []
            connections = self.paired_connections.isChecked()
            for selection, figure_id, figure, spec in records:
                copy = None
                if (spec.sha256, connections) not in self._export_artifacts:
                    copy = deepcopy(figure)  # Matplotlib detaches its Qt canvas when copied.
                    FigureCanvasAgg(copy)
                    default = getattr(copy, "_analysis_export_default_view", None)
                    if default:
                        apply_view(copy, default)
                detached.append((selection, figure_id, copy, spec))
            self._preview_cancel = Event()
            self._batch_progress = Queue()
            count = len(records) + len(supplementary)
            self._export_request = {"count": count, "skipped": len(skipped)}
            historical_source = None
            if self._result is None and self._deferred_state is not None:
                catalogue = getattr(self.window(), "_session_run_catalogue", None)
                if catalogue is not None:
                    historical_source = (catalogue, self._deferred_state["selected_run_id"])
            self._preview_future = EXECUTOR.submit(
                export_analysis_figures, self.service, self._result, detached, directory,
                self._preview_cancel, self._source_cache, self._batch_progress,
                self._export_artifacts, connections, tuple(skipped), tuple(supplementary),
                manuscript=True, video_bindings=self._video_bindings() if self._result is not None else None,
                historical_source=historical_source)
            self.preview_button.setEnabled(False)
            self.generate_all_button.setEnabled(False)
            self.export_all_button.setEnabled(False)
            self.cancel_preview_button.show()
            self.generation_progress.setRange(0, count)
            self.generation_progress.setValue(0)
            self.generation_progress.show()
            self.figure_message.setText("Exporting generated Analysis figures…")
            self.figure_message.show()
            self._preview_poll.start()
            self._update_shared_actions()
            return True
        except Exception as exc:
            self._export_request = None
            self.figure_message.setText(f"Export unavailable: {exc}")
            self.figure_message.show()
            return False

    def _finish_export_job(self):
        try:
            while True:
                done, total, figure_id = self._batch_progress.get_nowait()
                self.generation_progress.setMaximum(max(1, total))
                self.generation_progress.setValue(done)
                self.generation_progress.setFormat(f"{done}/{total} · {figure_id}")
        except Empty:
            pass
        if not self._preview_future.done():
            return
        future, self._preview_future = self._preview_future, None
        request, self._export_request = self._export_request, None
        self._preview_poll.stop()
        self.preview_button.setEnabled(True)
        self.generate_all_button.setEnabled(True)
        self.export_all_button.setEnabled(True)
        self.cancel_preview_button.hide()
        try:
            receipt = future.result()
            manuscript_pdf = receipt.directory / "Article" / "Figures_2-10.pdf"
            if not manuscript_pdf.is_file():
                manuscript_pdf = receipt.directory / "Article" / "Figures_3-10.pdf"
            if manuscript_pdf.is_file():
                self._exported_manuscript_pdf = manuscript_pdf
                self.article_pdf_button.show()
            article_status = ""
            if receipt.article_exported is not None:
                article_status = f" · Article {receipt.article_exported}/{receipt.article_expected}"
                if receipt.article_exported < receipt.article_expected:
                    article_status += " (incomplete; see Article/manifest.json)"
            self.figure_message.setText(
                f"Exported {request['count']} figures · {request['skipped']} skipped"
                f"{article_status} · {receipt.directory}")
            self.exportCompleted.emit(receipt)
        except CancelledError:
            self.figure_message.setText("Export cancelled · generated figures retained.")
        except Exception as exc:
            self.figure_message.setText(f"Export failed: {exc} · generated figures retained.")
        self.figure_message.show()
        self._update_shared_actions()

    def _open_exported_article(self):
        from .manuscript_view import ManuscriptView

        try:
            ManuscriptView(self._exported_manuscript_pdf, self).show()
        except (ValueError, OSError) as exc:
            self.figure_message.setText(str(exc))
            self.figure_message.show()

    def _finish_batch_job(self):
        try:
            while True:
                done, total, figure_id = self._batch_progress.get_nowait()
                self.generation_progress.setValue(done)
                self.generation_progress.setFormat(f"{done}/{total} · {figure_id}")
        except Empty:
            pass
        if not self._preview_future.done():
            if not self._preview_cancel.is_set():
                self.figure_message.setText(
                    f"Running · {self._source_cache.status} · "
                    f"{perf_counter() - self._preview_started:.1f} s")
            return
        future, self._preview_future = self._preview_future, None
        generation, source, requests = self._batch_request
        self._batch_request = None
        self._preview_poll.stop()
        self.preview_button.setEnabled(True)
        self.generate_all_button.setEnabled(True)
        self.cancel_preview_button.hide()
        success = False
        try:
            completed, unavailable, elapsed = future.result()
            if (self._preview_cancel.is_set() or generation != self._preview_generation
                    or source is not self._result):
                for key, (figure, _) in completed.items():
                    if key not in self._prepared_previews and key not in self._recent_previews:
                        figure.clear()
                raise CancelledError()
            for key, value in completed.items():
                self._remember_prepared(key, value)
            analysis = self.current_specification()
            current = completed.get((analysis.sha256, self.selected_figure_id))
            if current is not None:
                self._install_preview(*current, analysis)
            else:
                self._install_saved_artifact(analysis)
            self.figure_message.setText(
                f"Completed · {len(completed)}/{len(requests)} figures ready · {elapsed:.1f} s"
                + (f" · {self._batch_reused_count} saved figures reused" if self._batch_reused_count else "")
                + (" · Unavailable: " + "; ".join(
                    f"{key[1]}: {reason}" for key, reason in unavailable.items())
                   if unavailable else "")
                + (" · Warnings: " + "; ".join(
                    warning for figure, _ in completed.values()
                    for warning in getattr(figure, "_analysis_warnings", ()))
                   if any(getattr(figure, "_analysis_warnings", ()) for figure, _ in completed.values())
                   else ""))
            success = True
        except CancelledError:
            self.figure_message.setText("Cancelled · Previous generated figures retained.")
        except Exception as exc:
            self.figure_message.setText(f"Failed · {exc}")
            self.statusMessage.emit(str(exc))
        self.figure_message.show()

        self.generation_progress.show()
        self.stateChanged.emit()
        if success:
            self._start_supplementary_generation()
        else:
            self._all_generation_force = None
        self._update_shared_actions()

    def _remember_prepared(self, key, value):
        self._prepared_previews[key] = value
        self._prepared_previews.move_to_end(key)
        # Two full suites, bounded even after repeated changes of cohort/source.
        while len(self._prepared_previews) > 2 * sum(map(len, FIGURE_HOMES.values())):
            self._prepared_previews.popitem(last=False)

    def _finish_preview_job(self):
        if self._export_request is not None:
            self._finish_export_job()
            return
        if self._batch_request is not None:
            self._finish_batch_job()
            return
        if self._preview_future is None or not self._preview_future.done():
            if self._preview_future is not None and not self._preview_cancel.is_set():
                self.figure_message.setText(
                    f"{self._source_cache.status} · {perf_counter() - self._preview_started:.1f} s")
            return
        future, self._preview_future = self._preview_future, None
        self._preview_poll.stop()
        self.preview_button.setEnabled(True)
        self.generate_all_button.setEnabled(True)
        self.cancel_preview_button.hide()
        generation, source, analysis, figure_id = self._preview_request
        try:
            figure, specification = future.result()
            if (self._preview_cancel.is_set() or generation != self._preview_generation
                    or source is not self._result or figure_id != self.selected_figure_id
                    or analysis.sha256 != self.current_specification().sha256):
                if not any(widget.canvas.figure is figure for widget in self._recent_previews.values()):
                    figure.clear()
                return
            self._install_preview(figure, specification, analysis)
        except CancelledError:
            pass
        except Exception as exc:
            if generation == self._preview_generation:
                self._invalidate_preview(f"Figure unavailable: {exc}")
                self.statusMessage.emit(str(exc))

    def shutdown(self, timeout_ms=1600):
        if not self.supplementary.shutdown(timeout_ms):
            return False
        self._preview_cancel.set()
        future = self._preview_future
        if future is None:
            return True
        future.cancel()
        try:
            future.result(timeout=timeout_ms / 1000)
        except TimeoutError:
            return False
        except Exception:
            pass
        self._preview_poll.stop()
        self._preview_future = None
        self._batch_request = None
        self._export_request = None
        self.export_all_button.setEnabled(True)
        self.preview_button.setEnabled(True)
        self.generate_all_button.setEnabled(True)
        self.cancel_preview_button.hide()
        self.figure_message.hide()
        return True

    def refresh_scientific_preview(self):
        """Synchronous programmatic/test API; UI actions use start_scientific_preview."""
        try:
            if self.view_mode.currentData() != "scientific":
                raise ValueError("Choose Scientific figure investigation first")
            from .analysis_preview_job import prepare_preview

            analysis = self.current_specification()
            figure, figure_spec = prepare_preview(
                self.service, self._result, analysis, self.selected_figure_id, Event(),
                cache=self._source_cache, existing_figure=self._cached_figure(analysis),
                video_bindings=self._video_bindings(),
                artifact_store=self._figure_artifacts, connections=self.paired_connections.isChecked(),
                existing_specification=self._cached_specification(analysis))
            return self._install_preview(figure, figure_spec, analysis)
        except Exception as exc:
            self._invalidate_preview(f"Figure unavailable: {exc}")
            self.statusMessage.emit(str(exc))
            return False

    def _cached_figure(self, analysis):
        key = (analysis.sha256, self.selected_figure_id)
        widget = self._recent_previews.get(key)
        prepared = self._prepared_previews.get(key)
        return widget.canvas.figure if widget is not None else prepared[0] if prepared else None

    def _cached_specification(self, analysis):
        prepared = self._prepared_previews.get((analysis.sha256, self.selected_figure_id))
        return prepared[1] if prepared else None

    def _install_preview(self, figure, figure_spec, analysis):
        try:
            from .scientific_figure_canvas import ScientificFigureCanvas

            self._invalidate_preview("")
            key = (analysis.sha256, self.selected_figure_id)
            self._remember_prepared(key, (figure, figure_spec))
            widget = self._recent_previews.get(key)
            if widget is not None and widget.canvas.figure is not figure:
                widget.deleteLater()
                widget = None
            if widget is None:
                widget = ScientificFigureCanvas(figure, self.figure_host)
                self._recent_previews[key] = widget
            widget.set_controls_visible(self._figure_controls_visible)
            self._recent_previews.move_to_end(key)
            while len(self._recent_previews) > 4:
                _, old = self._recent_previews.popitem(last=False)
                old.deleteLater()
            self._canvas = widget.canvas
            self._connection_visibility_changed()
            self._preview_figure_spec = figure_spec
            self.figure_host_layout.addWidget(widget)
            widget.show()
            self._preview_binding = {
                "figure_id": self.selected_figure_id,
                "analysis_specification": analysis.canonical_payload(),
                "analysis_sha256": analysis.sha256,
                "figure_data_sha256": figure_spec.figure_data_sha256,
            }
            self._scientific_numerical_state = self.numerical_review_state()
            self.figure_message.setText(
                f"Exact scientific preview · {self.selected_figure_id} · "
                f"cohort n={len(analysis.cohort_trial_ids)} · "
                f"legacy_stage14_v1 · data {figure_spec.figure_data_sha256[:16]} · diagnostic, not accuracy."
                + (" Warnings: " + "; ".join(figure._analysis_warnings)
                   if getattr(figure, "_analysis_warnings", ()) else "")
            )
            self.export_selected_button.setEnabled(True)
            self.use_view_button.setEnabled(True)
            self.stateChanged.emit()
            return True
        except Exception as exc:
            self._invalidate_preview(f"Figure unavailable: {exc}")
            self.statusMessage.emit(str(exc))
            return False

    def export_selected_figure(self, *, directory=None, use_current_view=False):
        """Export this exact preview, preserving default and interactive view choices."""
        if self._preview_future is not None or self.supplementary.busy:
            return False
        if self.current_view == "supplementary":
            if use_current_view:
                return self.supplementary.export_current_view(directory)
            self.supplementary.export(False, directory)
            return True
        try:
            self._verify_artifact_source()
            analysis = self.current_specification()
            connections = self.paired_connections.isChecked()
            cached = (self._figure_artifacts.get(analysis, self.selected_figure_id, connections)
                      if self._canvas is None and not use_current_view else None)
            if cached is None and (self._result is None or self._canvas is None):
                raise ValueError("Load exact numerical inputs and preview the selected figure first")
            if cached is not None and not self._artifact_preview:
                raise ValueError("Preview the exact saved figure before exporting")
            if (self.view_mode.currentData() != "scientific"
                    or self._preview_binding is None
                    or self._preview_binding["analysis_sha256"] != analysis.sha256
                    or self._preview_binding["figure_id"] != self.selected_figure_id):
                raise ValueError("Preview this exact scientific figure before exporting")
            if directory is None:
                directory = QFileDialog.getExistingDirectory(self, "Export selected Analysis figure")
            if not directory:
                return False
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            from cervical_imu_lab.services.figure_view import apply_view, capture_view
            from cervical_imu_lab.services.paired_boxplot_rendering import publication_view

            from .analysis_export_job import export_analysis_figures
            from .analysis_preview_job import EXECUTOR

            if cached is not None:
                from types import SimpleNamespace

                specification = SimpleNamespace(sha256=cached.specification_sha256)
                self._export_artifacts[(specification.sha256, connections)] = cached.artifact
                figure = None
            else:
                figure = deepcopy(self._canvas.figure)
                FigureCanvasAgg(figure)
                if not use_current_view:
                    default = getattr(figure, "_analysis_export_default_view", None)
                    if default:
                        apply_view(figure, default)
                    elif hasattr(figure, "_paired_default_view"):
                        apply_view(figure, publication_view(figure, False))
                specification = replace(self._preview_figure_spec, view_state=capture_view(figure))
            records = [(analysis, self.selected_figure_id, figure, specification)]
            self._preview_cancel = Event()
            self._batch_progress = Queue()
            self._export_request = {"count": 1, "skipped": 0}
            self._preview_future = EXECUTOR.submit(
                export_analysis_figures, self.service, self._result, records, directory,
                self._preview_cancel, self._source_cache, self._batch_progress,
                self._export_artifacts, self.paired_connections.isChecked(), ())
            self.preview_button.setEnabled(False)
            self.generate_all_button.setEnabled(False)
            self.export_all_button.setEnabled(False)
            self.cancel_preview_button.show()
            self.generation_progress.setRange(0, 1)
            self.generation_progress.setValue(0)
            self.generation_progress.show()
            self.figure_message.setText("Exporting selected Analysis figure…")
            self.figure_message.show()
            self._preview_poll.start()
            return True
        except Exception as exc:
            self._export_request = None
            self.figure_message.setText(f"Export unavailable: {exc}")
            self.figure_message.show()
            return False

    def ready_for_review(self):
        try:
            if self._result is None and self._deferred_state is not None:
                return False, "Load numerical inputs before scientific review; saved artwork is view-only."
            self.current_specification()
            if self.view_mode.currentData() == "scientific":
                if self._scientific_numerical_state != self.numerical_review_state():
                    return False, "Preview the exact selected scientific figure before reviewing it."
                return (
                    True,
                    "Exact scientific source/specification reviewed independently "
                    "of publication eligibility.",
                )
            if self.current_view == "repeatability":
                names, values = self.differences_tab._loo_differences()
                if not names or not np.all(np.isfinite(values)):
                    return (
                        False,
                        "Repeatability needs replicated strata and finite legacy-policy differences.",
                    )
            if self.current_view == "explore":
                if self.overlay_tab.alignment.currentText().startswith("DTW"):
                    return False, "DTW is unavailable."
                if self.overlay_tab.alignment.currentText() == "Absolute time" and any(
                    f"trial_native_time::{name}" not in self._result.arrays
                    or f"trial_native_external_angle::{name}" not in self._result.arrays
                    for name in self._cohort_ids
                ):
                    return False, "Native-time data are missing; no phase-as-seconds substitution."
            if self.current_view == "distributions" and not endpoint_observations(
                project_result(self._result, self.current_specification()),
                self._trials,
            ):
                return False, "No trial endpoint observations are available."
            return True, "Exact diagnostic figure and source are ready for review."
        except Exception as exc:
            return False, str(exc)

    def review_state(self):
        return {
            "schema": ANALYSIS_VIEW_SCHEMA,
            "specification": self.current_specification().canonical_payload(),
            "view": self.current_view,
            "mode": self.view_mode.currentData(),
            "figure_id": self.selected_figure_id,
            "metric": self.differences_tab.metric_combo.currentText(),
            "pairwise_policy": self.differences_tab.pairwise_policy.currentData(),
            "show_individual": self.overlay_tab.show_individual.isChecked(),
            "show_median": self.overlay_tab.show_median.isChecked(),
            "preview": self._preview_binding,
        }

    def numerical_review_state(self):
        """Cheap workflow identity; display-only edits do not invalidate science."""
        specification = self.current_specification().canonical_payload()
        specification.pop("visible_trial_ids")
        return {
            "schema": ANALYSIS_VIEW_SCHEMA,
            "specification": specification,
            "view": self.current_view,
            "mode": self.view_mode.currentData(),
            "figure_id": self.selected_figure_id if self.view_mode.currentData() == "scientific" else None,
            "metric": self.differences_tab.metric_combo.currentText()
            if self.current_view == "repeatability"
            else None,
            "pairwise_policy": self.differences_tab.pairwise_policy.currentData()
            if self.current_view == "repeatability"
            and self.differences_tab.metric_combo.currentText() == "Pairwise RMS profiles"
            else None,
        }

    def capture_state(self):
        if self._unresolved_state is not None:
            state = deepcopy(self._unresolved_state)
            state.update(view=self.current_view, supplementary=self.supplementary.capture_state(),
                         figure_styles=self.style_selector.capture())
            return state
        try:
            source_specification = self.current_specification().canonical_payload()
        except ValueError:
            source_specification = None
        state = {
            "schema": ANALYSIS_VIEW_SCHEMA,
            "selected_run_id": self._result.run_id if self._result is not None else
                (self._deferred_state or {}).get("selected_run_id"),
            "source_sha256": self._digests.get(self._result.run_id) if self._result is not None else
                (self._deferred_state or {}).get("source_sha256"),
            "source_specification": source_specification,
            "view": self.current_view,
            "supplementary": self.supplementary.capture_state(),
            "mode": self.view_mode.currentData(),
            "cohort_trial_ids": list(self._cohort_ids),
            "visible_trial_ids": list(self._visible_ids),
            "estimator_branch_ids": list(self.estimator_selector.checked_data()),
            "estimator_selector_schema": 1,
            "video_tracking_by_run": self.video_selection.capture(),
            "figure_styles": self.style_selector.capture(),
            "distribution_scope": "cohort",
            "paired_connections": self.paired_connections.isChecked(),
            "enabled_figure_ids": list(self.figure_selector.checked_data()),
            "figure_choices": dict(self._figure_choices),
            "preview": self._preview_binding,
            "scientific_numerical_state": self._scientific_numerical_state,
            "selection_collapsed": self.selection_card.is_collapsed,
            "overlay": {
                "series": self.overlay_tab.series_filter.currentText(),
                "direction": self.overlay_tab.direction_filter.currentText(),
                "alignment": self.overlay_tab.alignment.currentText(),
                "show_median": self.overlay_tab.show_median.isChecked(),
                "show_individual": self.overlay_tab.show_individual.isChecked(),
                "distribution_tab": self.overlay_tab.distribution_tabs.currentIndex(),
            },
            "differences": {
                "series": self.differences_tab.series_filter.currentText(),
                "direction": self.differences_tab.direction_filter.currentText(),
                "metric": self.differences_tab.metric_combo.currentText(),
                "pairwise_policy": self.differences_tab.pairwise_policy.currentData(),
            },
        }
        if self._result is None and self._deferred_state is not None:
            # The disabled selector is only a loading placeholder. Preserve
            # unset (choose the source default), explicit empty, and legacy
            # selection semantics until the actual estimator inventory loads.
            for key in ("estimator_branch_ids", "estimator_selector_schema"):
                if key in self._deferred_state:
                    state[key] = deepcopy(self._deferred_state[key])
                else:
                    state.pop(key, None)
        return state

    def restore_state(self, state, runs, *, defer_source=False):
        """Restore stored identities/views without selecting substitutes or launching jobs."""
        state = active_analysis_state(state)
        self._scientific_numerical_state = None
        if not isinstance(state, Mapping):
            self._clear_source("No Analysis view state was saved; select an exact result.")
            return
        self.supplementary.restore_state(state.get("supplementary"))
        self._updating = True
        try:
            self.style_selector.restore(state.get("figure_styles"))
            self.supplementary.set_style(self.style_selector.encoded())
            self.video_selection.restore(state.get("video_tracking_by_run", {}))
            self.paired_connections.setChecked(bool(state.get('paired_connections', True)))
            enabled = set(state.get("enabled_figure_ids", DEFAULT_FIGURES))
            with QSignalBlocker(self.figure_selector):
                for index in range(self.figure_selector.count()):
                    item = self.figure_selector.item(index)
                    item.setCheckState(Qt.CheckState.Checked if
                        item.data(Qt.ItemDataRole.UserRole) in enabled else Qt.CheckState.Unchecked)
            inventory = runs.descriptors if isinstance(runs, RunHistoryCatalogue) else runs
            if state.get("selected_run_id") is None:
                # An explicitly unselected saved owner must not inherit a
                # preview/combo selection from workspace construction. The
                # global selector filters that preview and would look blank.
                with QSignalBlocker(self.source_selector):
                    self.source_selector.setCurrentIndex(0)
            for result in inventory.values():
                self.register_result(result, select=False)
            run_id = state.get("selected_run_id")
            if run_id is None:
                raise ValueError("Select a saved RUN in the top RUN selector.")
            if run_id not in self._runs:
                raise ValueError("Saved Analysis source is unavailable; no substitute was selected")
            exact = state.get("source_sha256")
            if exact is not None and exact != self._digests[run_id]:
                raise ValueError(
                    "Saved Analysis source hash changed; review requires explicit source selection"
                )
            if state.get("source_specification") is not None:
                declared = AnalysisSpecification.from_dict(state["source_specification"])
                if declared.source_run_id != run_id or declared.source_sha256 != self._digests[run_id]:
                    raise ValueError("Saved Analysis selection source identity mismatch")
            from .session_history_ui import resolve_entry

            deferred = defer_source and isinstance(self._runs[run_id], RunHistoryDescriptor)
            self._result = None if deferred else resolve_entry(self, self._runs[run_id])
            self._deferred_state = deepcopy(state) if deferred else None
            if deferred:
                self.estimator_selector.clear()
                for branch in state.get("estimator_branch_ids", ()):
                    self.estimator_selector.add_check_item(branch, branch, checked=True)
                self.estimator_selector.setEnabled(False)
            else:
                self._populate_estimators(
                    state.get("estimator_branch_ids"),
                    legacy_single_default="estimator_selector_schema" not in state)
            self._unresolved_state = None
            self.source_selector.select_identity(run_id, self._digests[run_id])
            legacy = state.get("schema") != ANALYSIS_VIEW_SCHEMA
            available = self._runs[run_id].trial_ids if deferred else tuple(self._result.trial_series)
            self._cohort_ids = tuple(state.get("cohort_trial_ids", available))
            self._visible_ids = tuple(state.get("visible_trial_ids", self._cohort_ids))
            prepared_spec = None if deferred else make_analysis_specification(
                self._result, cohort_trial_ids=self._cohort_ids, visible_trial_ids=self._visible_ids,
                statistics_policy="legacy_ui_v1",
            )
            self.open_view(state.get("view", "explore"))
            self.view_mode.setCurrentIndex(max(0, self.view_mode.findData(state.get("mode", "interactive"))))
            # Old full-result distributions now use the same saved cohort as
            # every other Analysis view. Exact preview hashes below prevent an
            # old full-result review from silently qualifying a changed figure.
            overlay = state.get("overlay", {})
            differences = state.get("differences", {})
            for control, payload, key, fallback in (
                (self.overlay_tab.series_filter, overlay, "series", "All"),
                (self.overlay_tab.direction_filter, overlay, "direction", "All"),
                (self.overlay_tab.alignment, overlay, "alignment", "Event-locked linear phase"),
                (self.differences_tab.series_filter, differences, "series", "All"),
                (self.differences_tab.direction_filter, differences, "direction", "All"),
                (self.differences_tab.metric_combo, differences, "metric", "Leave-one-out signed difference"),
            ):
                blocker = QSignalBlocker(control)
                control.setCurrentText(str(payload.get(key, fallback)))
                del blocker
            self.overlay_tab.show_median.setChecked(bool(overlay.get("show_median", True)))
            self.overlay_tab.show_individual.setChecked(bool(overlay.get("show_individual", True)))
            self.overlay_tab.distribution_tabs.setCurrentIndex(int(overlay.get("distribution_tab", 0)))
            policy = differences.get("pairwise_policy", "cross_group" if legacy else "within_stratum")
            self.differences_tab.pairwise_policy.setCurrentIndex(
                max(0, self.differences_tab.pairwise_policy.findData(policy))
            )
            choices = state.get("figure_choices", {})
            self._figure_choices = {
                home: choices.get(home) if choices.get(home) in ids else ids[0]
                for home, ids in FIGURE_HOMES.items()
            }
            self._previous_view = self.current_view
            self._populate_figures()
            self.selection_card.set_collapsed(bool(state.get("selection_collapsed", True)))
            self._fill_selection_lists()
        except Exception as exc:
            self._updating = False
            self._clear_source(str(exc))
            # Restore the selected view even when its source is missing. Keep
            # the exact unresolved state for saving, never substitute a source.
            self._updating = True
            self.open_view(state.get("view", "explore"))
            self.view_mode.setCurrentIndex(max(0, self.view_mode.findData(state.get("mode", "interactive"))))
            choices = state.get("figure_choices", {})
            self._figure_choices = {
                home: choices.get(home) if choices.get(home) in ids else ids[0]
                for home, ids in FIGURE_HOMES.items()
            }
            self._populate_figures()
            self._updating = False
            self._mode_changed()
            self._unresolved_state = deepcopy(state) if state.get("selected_run_id") else None
            return
        finally:
            self._updating = False
        if not deferred:
            self._apply_current_selection(prepared_spec=prepared_spec)
        self._mode_changed()
        preview = state.get("preview")
        numerical = state.get("scientific_numerical_state")
        try:
            current_numerical = self.numerical_review_state()
        except ValueError:
            current_numerical = None  # An explicitly empty trajectory selection is view state, not evidence.
        if isinstance(numerical, Mapping) and numerical == current_numerical:
            self._scientific_numerical_state = dict(numerical)
        if isinstance(preview, Mapping):
            try:
                restored = AnalysisSpecification.from_dict(preview["analysis_specification"])
                if not deferred:
                    restored.validate_source(self._result)
                if (
                    restored.sha256 == self.current_specification().sha256
                    and preview.get("figure_id") == self.selected_figure_id
                    and preview.get("analysis_sha256") == restored.sha256
                ):
                    self._preview_binding = dict(preview)
                    self.export_selected_button.setEnabled(False)
                    self.figure_message.setText(
                        "Exact saved scientific preview identity restored; "
                        "Preview redraws it without model jobs."
                    )
            except (KeyError, TypeError, ValueError):
                pass
        self.stateChanged.emit()
        self._schedule_cached_preview()
