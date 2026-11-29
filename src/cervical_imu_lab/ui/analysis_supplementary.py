"""Analysis Supplementary browser; explicit generation from saved Methods only."""

import json
from concurrent.futures import CancelledError
from queue import Queue
from threading import Event
from time import perf_counter

from PySide6.QtCore import QSignalBlocker, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from cervical_imu_lab.services import analysis_supplementary as service
from cervical_imu_lab.services.generated_figure_artifact import export_generated
from cervical_imu_lab.services.sensitivity_views import SensitivitySummary

from .analysis_preview_job import EXECUTOR, _render_lock
from .saved_figure_preview import SavedFigurePreview


class SupplementaryPanel(QWidget):
    stateChanged = Signal()
    exportCompleted = Signal(object)
    jobFinished = Signal(bool)
    busyChanged = Signal()
    jobProgress = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.artifacts = service.SupplementaryArtifacts()
        self._future = None
        self._cancel = Event()
        self._preview = None
        self._interactive_artifact = None
        self._figure_controls_visible = False
        self._generation = 0
        self._waiting = False
        self._style = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.local_toolbar = QWidget()
        row = QHBoxLayout(self.local_toolbar)
        row.setContentsMargins(0, 0, 0, 0)
        self.figure_combo = QComboBox()
        self.figure_combo.setMinimumContentsLength(24)
        self.figure_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.figure_combo.setObjectName("supplementaryFigure")
        self.figure_combo.setProperty("sessionTransient", True)
        for figure_id, (title, _) in service.FIGURES.items():
            self.figure_combo.addItem(f"{figure_id} · {title}", figure_id)
        row.addWidget(self.figure_combo, 1)
        self.generate_button = QPushButton("Generate selected")
        self.all_button = QPushButton("Generate all")
        self.export_button = QPushButton("Export selected…")
        self.export_all_button = QPushButton("Export all…")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.hide()
        for button in (
            self.generate_button,
            self.all_button,
            self.export_button,
            self.export_all_button,
            self.cancel_button,
        ):
            row.addWidget(button)
        layout.addWidget(self.local_toolbar)
        options = QHBoxLayout()
        self.summary_label = QLabel("S1 summary")
        self.summary = QComboBox()
        self.summary.setObjectName("supplementarySummary")
        self.summary.setProperty("sessionTransient", True)
        for mode in SensitivitySummary:
            self.summary.addItem(mode.label, mode.value)
        options.addWidget(self.summary_label)
        options.addWidget(self.summary)
        options.addStretch(1)
        layout.addLayout(options)
        self.source_label = QLabel(
            "S1–S3: latest retained parameter study. S4: latest saved timing sweep. "
            "Uses each Methods study's full cohort, not the Analysis cohort filters. No study rerun."
        )
        self.source_label.setWordWrap(True)
        self.source_label.hide()
        self.generate_button.setToolTip(self.source_label.text())
        layout.addWidget(self.source_label)
        self.provenance = QLabel()
        self.provenance.setWordWrap(True)
        self.provenance.hide()
        layout.addWidget(self.provenance)
        self.status = QLabel("Generate from Methods or reopen saved Supplementary artwork.")
        self.status.setWordWrap(True)
        self.status.hide()
        layout.addWidget(self.status)
        self.host = QVBoxLayout()
        layout.addLayout(self.host, 1)
        self.figure_combo.currentIndexChanged.connect(self.show_saved)
        self.summary.currentIndexChanged.connect(self._summary_changed)
        self.generate_button.clicked.connect(lambda: self.generate(False))
        self.all_button.clicked.connect(lambda: self.generate(True))
        self.export_button.clicked.connect(lambda: self.export(False))
        self.export_all_button.clicked.connect(lambda: self.export(True))
        self.cancel_button.clicked.connect(self._cancel.set)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.poll)

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self.show_saved()

    def _summary_changed(self):
        self.show_saved()
        self._set_status("Choose Generate selected to apply this S1 summary to the latest saved study.")
        self.stateChanged.emit()

    def set_style(self, style):
        if style != self._style:
            self._style = style
            self._generation += 1
            self._cancel.set()
            self.show_saved()

    def styled_artifact(self, figure_id):
        artifact = self.artifacts.get(figure_id)
        return artifact if service.matches_style(artifact, self._style) else None

    def show_saved(self):
        self._interactive_artifact = None
        figure_id = self.figure_combo.currentData()
        self.provenance.clear()
        self.figure_combo.setToolTip(self.source_label.text())
        self.status.hide()
        self.summary.setVisible(figure_id == "S1")
        self.summary_label.setVisible(figure_id == "S1")
        if self._preview is not None:
            self.host.removeWidget(self._preview)
            self._preview.deleteLater()
            self._preview = None
        try:
            artifact = self.styled_artifact(figure_id)
            if artifact:
                files = dict(artifact.files)
                spec = json.loads(files["specification.json"])
                source = spec["source"]
                pixmap = QPixmap()
                if not pixmap.loadFromData(files["figure.png"]):
                    raise ValueError("Saved preview is not a valid image")
                self._preview = SavedFigurePreview(pixmap)
                self.host.addWidget(self._preview)
                identity = source.get("execution_sha256") or source["result_sha256"]
                self.provenance.setText(
                    f"Saved {figure_id} · {spec['title']} · source {source['run_id']} · "
                    f"{identity[:12]}. Generate refreshes from the latest Methods run."
                )
                self.figure_combo.setToolTip(self.provenance.text() + "\n" + self.source_label.text())
            else:
                self._set_status(f"{figure_id} not generated. Choose Generate selected; no study rerun.")
        except (OSError, ValueError, KeyError) as exc:
            self._set_status(f"Saved figure unavailable: {exc}")
        self.stateChanged.emit()

    @property
    def interactive_ready(self):
        return self._interactive_artifact is not None and self._preview is not None

    def set_figure_controls_visible(self, visible):
        self._figure_controls_visible = bool(visible)
        if self.interactive_ready:
            self._preview.set_controls_visible(visible)

    def enable_interactive(self):
        if self.busy or self.interactive_ready:
            return False
        try:
            from cervical_imu_lab.services.supplementary_interactive import render_saved

            artifact = self.styled_artifact(self.figure_combo.currentData())
            if artifact is None:
                raise ValueError("Generate the selected Supplementary figure first")
            self._cancel = Event()

            def build():
                with _render_lock:
                    return artifact, render_saved(artifact)

            self._begin(EXECUTOR.submit(build), "Preparing interactive saved figure", "interactive")
            return True
        except (OSError, ValueError, KeyError) as exc:
            self._set_status(f"Interactive view unavailable: {exc}")
            return False

    def export_current_view(self, directory=None):
        if self.busy or not self.interactive_ready:
            return False
        from cervical_imu_lab.services.analysis_figure_labels import supplementary_export_folder
        from cervical_imu_lab.services.figure_view import capture_view
        from cervical_imu_lab.services.supplementary_interactive import current_view_artifact, render_saved

        directory = directory or QFileDialog.getExistingDirectory(self, "Export current Supplementary view")
        if not directory:
            return False
        artifact = self._interactive_artifact
        view = capture_view(self._preview.canvas.figure)
        self._cancel = Event()
        cancel = self._cancel

        def export():
            with _render_lock:
                variant = current_view_artifact(artifact, render_saved(artifact), view, cancel)
            return export_generated(
                (variant,), directory, cancel, Queue(),
                folder_names=(supplementary_export_folder(variant),),
                export_label="Supplementary current view",
            )

        self._begin(EXECUTOR.submit(export), "Exporting current view", "export")
        return True

    def _set_status(self, text, *, visible=True):
        """Show actionable feedback, not a permanent saved-artwork caption."""
        self.status.setText(text)
        self.status.setVisible(visible)
        self.export_button.setToolTip(text)

    def _sources(self):
        window = self.window()
        tab = getattr(window, "imu_comparison_tab", None)
        results = dict(getattr(window, "_session_comparison_results", {}))
        if tab is not None:
            results.update(tab._available_results)
            if tab._result is not None:
                from cervical_imu_lab.services.comparison_registry import comparison_execution_key

                results.setdefault(comparison_execution_key(tab._result), tab._result)
        methods = getattr(window, "methods_workspace", None)
        timing = getattr(getattr(methods, "timing_sensitivity", None), "_history", ())
        return service.latest_parameter_result(results), timing[-1] if timing else None

    @property
    def busy(self):
        return self._future is not None or self._waiting

    def generate(self, all_figures=False, *, force=True):
        if self.busy:
            return
        self._cancel = Event()
        cancel = self._cancel
        generation = self._generation

        def resume():
            if not self._waiting:
                return
            self._waiting = False
            if cancel.is_set() or generation != self._generation:
                self.jobFinished.emit(False)
                self.busyChanged.emit()
            else:
                self.generate(all_figures, force=force)

        manager = getattr(self.window(), "_deferred_workspace", None)
        if manager is not None and manager.defer_action("methods", resume):
            self._waiting = True
            self._set_status("Loading saved Methods evidence; studies will not be rerun.")
            self.timer.start()
            self.jobProgress.emit(self.status.text())
            self.busyChanged.emit()
            return
        try:
            parameter, timing = self._sources()
        except Exception as exc:
            self.timer.stop()
            self._set_status(f"Saved Methods evidence unavailable: {exc}")
            self.jobFinished.emit(False)
            self.busyChanged.emit()
            return
        if parameter is None and timing is None:
            self.timer.stop()
            self._set_status("S1–S4 unavailable: no saved Methods studies; previous artwork retained.")
            self.jobFinished.emit(True)
            self.busyChanged.emit()
            return
        ids = tuple(service.FIGURES) if all_figures else (self.figure_combo.currentData(),)
        summary = self.summary.currentData()
        style = self._style

        def build():
            artifacts, missing, reused = [], [], 0
            for figure_id in ids:
                if cancel.is_set():
                    raise CancelledError()
                try:
                    with _render_lock:
                        result = timing if figure_id == "S4" else parameter
                        artifact = None if force else self.artifacts.get(figure_id)
                        if service.matches_source(artifact, result, summary, style):
                            reused += 1
                        else:
                            artifact = service.prepare(figure_id, result, summary, cancel, style)
                    artifacts.append(artifact)
                except ValueError as exc:
                    missing.append(f"{figure_id}: {exc}")
            return artifacts, missing, reused

        self._begin(EXECUTOR.submit(build), "Generating saved-result artwork", "generate")

    def _begin(self, future, label, kind):
        self._future, self._kind, self._label = future, kind, label
        self._started = perf_counter()
        self._job_generation = self._generation
        for button in (self.generate_button, self.all_button, self.export_button, self.export_all_button):
            button.setEnabled(False)
        self.figure_combo.setEnabled(False)
        self.summary.setEnabled(False)
        self.cancel_button.show()
        self.timer.start()
        self.jobProgress.emit(label)
        self.busyChanged.emit()

    def poll(self):
        if self._waiting:
            manager = getattr(self.window(), "_deferred_workspace", None)
            state = getattr(manager, "states", {}).get("methods")
            if self._cancel.is_set() or state in ("failed", "unloaded"):
                self._waiting = False
                self._cancel.set()
                self.timer.stop()
                self._set_status("Methods loading cancelled or unavailable · saved artwork retained.")
                self.jobFinished.emit(False)
                self.busyChanged.emit()
            return
        if self._future is None:
            return
        self._set_status(f"{self._label} · elapsed {perf_counter() - self._started:.1f} s")
        self.jobProgress.emit(self.status.text())
        if not self._future.done():
            return
        future, self._future = self._future, None
        self.timer.stop()
        for button in (self.generate_button, self.all_button, self.export_button, self.export_all_button):
            button.setEnabled(True)
        self.figure_combo.setEnabled(True)
        self.summary.setEnabled(True)
        self.cancel_button.hide()
        success = False
        try:
            value = future.result()
            if self._job_generation != self._generation or self._cancel.is_set():
                raise CancelledError()
            if self._kind == "interactive":
                from .scientific_figure_canvas import ScientificFigureCanvas

                artifact, figure = value
                if artifact is not self.styled_artifact(self.figure_combo.currentData()):
                    raise CancelledError()
                if self._preview is not None:
                    self.host.removeWidget(self._preview)
                    self._preview.deleteLater()
                self._preview = ScientificFigureCanvas(figure)
                self._interactive_artifact = artifact
                self._preview.set_controls_visible(self._figure_controls_visible)
                self.host.addWidget(self._preview)
                self._set_status("Interactive saved figure ready; no study rerun.", visible=False)
                self.stateChanged.emit()
            elif self._kind == "generate":
                artifacts, missing, reused = value
                for artifact in artifacts:
                    self.artifacts.remember(artifact)
                self.show_saved()
                self._set_status(
                    f"Ready {len(artifacts)} figure(s) ({reused} reused) in "
                    f"{perf_counter() - self._started:.1f} s. Save session to retain artwork. "
                    + ("Unavailable (previous artwork retained): " + "; ".join(missing) if missing else ""),
                    visible=bool(missing),
                )
                self.stateChanged.emit()
            else:
                self._set_status(f"Exported saved artwork and source data · {value.directory}", visible=False)
                self.exportCompleted.emit(value)
            success = True
        except CancelledError:
            self._set_status("Cancelled · saved artwork retained.")
        except Exception as exc:
            self._set_status(f"Operation failed: {exc} · saved artwork retained.")
        self.jobFinished.emit(success)
        self.busyChanged.emit()

    def export(self, all_figures=False, directory=None):
        from cervical_imu_lab.services.analysis_figure_labels import supplementary_export_folder

        if self.busy:
            return
        try:
            ids = tuple(service.FIGURES) if all_figures else (self.figure_combo.currentData(),)
            artifacts = tuple(a for key in ids if (a := self.styled_artifact(key)) is not None)
            if not artifacts:
                raise ValueError("Generate a Supplementary figure first")
            directory = directory or QFileDialog.getExistingDirectory(self, "Export Supplementary figures")
            if not directory:
                return
            self._cancel = Event()
            future = EXECUTOR.submit(
                export_generated,
                artifacts,
                directory,
                self._cancel,
                Queue(),
                folder_names=tuple(supplementary_export_folder(a) for a in artifacts),
                export_label="Supplementary export",
                skipped=tuple(key for key in ids if key not in {a.figure_id for a in artifacts}),
            )
            self._begin(future, "Exporting generated figures", "export")
        except (OSError, ValueError) as exc:
            self._set_status(f"Export unavailable: {exc}")

    def capture_state(self):
        return {"figure_id": self.figure_combo.currentData(), "summary": self.summary.currentData()}

    def restore_state(self, state):
        state = state or {}
        figure_id = state.get("figure_id", "S1")
        summary = SensitivitySummary(state.get("summary", "median_absolute"))
        if figure_id not in service.FIGURES:
            raise ValueError("Unknown Supplementary figure")
        with QSignalBlocker(self.figure_combo), QSignalBlocker(self.summary):
            self.figure_combo.setCurrentIndex(self.figure_combo.findData(figure_id))
            self.summary.setCurrentIndex(self.summary.findData(summary.value))

    def restore_artifacts(self, root, descriptor):
        self._generation += 1
        self._cancel.set()
        try:
            self.artifacts.restore(root, descriptor)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self._set_status(f"Saved Supplementary artwork unavailable: {exc}; study data retained.")
            return
        if self.isVisible():
            self.show_saved()

    def shutdown(self, timeout_ms=1600):
        self._cancel.set()
        if self._future is not None:
            try:
                self._future.result(timeout=timeout_ms / 1000)
            except TimeoutError:
                return False
            except Exception:
                pass
        self.timer.stop()
        return True
