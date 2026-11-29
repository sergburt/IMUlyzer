"""On-demand timing sweep: frozen sources, background calculation, compact saved history."""

import csv
import json
from concurrent.futures import CancelledError, ThreadPoolExecutor, TimeoutError
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from time import perf_counter

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.services import timing_sensitivity as service
from cervical_imu_lab.services.estimator_branches import BRANCH_LABELS, branch_result
from cervical_imu_lab.services.paired_video_boxplots import capture_bindings
from cervical_imu_lab.services.tracking_chronology import revision_date_label

from .style import CollapsibleCard
from .trial_multiselect import TrialMultiSelect

EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="timing-sensitivity")


class TimingSensitivityPanel(QWidget):
    stateChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._future, self._result, self._canvas = None, None, None
        self._figure_controls_visible = False
        self._history = []
        from .run_selector import RunNames
        self._fallback_run_names = RunNames()
        self._cancel, self._closed = Event(), False
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.radius, self.step = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, value in ((self.radius, 100), (self.step, 25)):
            spin.setRange(1, 2000)
            spin.setDecimals(1)
            spin.setSuffix(" ms")
            spin.setValue(value)
        self.trial_ids = TrialMultiSelect()
        self.trial_ids.selectionChanged.connect(self.stateChanged)
        self._trial_source_selector = None
        self.generate_button = QPushButton("Calculate timing sensitivity")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        for w in (QLabel("± range"), self.radius, QLabel("Step"), self.step, self.trial_ids,
                  self.generate_button, self.cancel_button):
            controls.addWidget(w)
        controls.setStretch(4, 1)
        layout.addLayout(controls)
        self.generate_button.setToolTip(
            "Uses Causal VQF from the saved RUN selected in the top bar.\n" + service.LIMITATIONS)
        history_row = QHBoxLayout()
        self.history = QComboBox()
        for name, widget in (("timingRadius", self.radius), ("timingStep", self.step),
                             ("timingTrials", self.trial_ids), ("timingHistory", self.history)):
            widget.setObjectName(name)
        self.export_button = QPushButton("Export figure and data…")
        self.export_button.setEnabled(False)
        history_row.addWidget(self.history, 1)
        history_row.addWidget(self.export_button)
        layout.addLayout(history_row)
        self.figure_host = QVBoxLayout()
        layout.addLayout(self.figure_host, 1)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(("Trial", "Status / reason", "Common angle samples",
                                             "Common position pairs", "Coverage at zero / common"))
        self.table.setMaximumHeight(160)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.results_section = CollapsibleCard("Run results")
        self.results_section.setObjectName("timingRunResults")
        self.results_section.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Maximum)
        self.results_section.content_layout.addWidget(self.table)
        self.results_section.set_collapsed(True)
        self.status = QLabel("Select a saved RUN. Calculation starts only when requested.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(self.results_section)
        self.generate_button.clicked.connect(self.start)
        self.cancel_button.clicked.connect(self._cancel_requested)
        self.history.currentIndexChanged.connect(self.select_history)
        self.history.currentIndexChanged.connect(lambda: self.stateChanged.emit())
        self.export_button.clicked.connect(lambda: self.export())
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self.poll)

    def set_figure_controls_visible(self, visible):
        self._figure_controls_visible = bool(visible)
        if self._canvas is not None:
            self._canvas.set_controls_visible(self._figure_controls_visible)

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_history_labels()
        selector = getattr(getattr(self.window(), "analysis_workspace", None), "source_selector", None)
        if selector is not None and self._trial_source_selector is not selector:
            if self._trial_source_selector is not None:
                self._trial_source_selector.currentIndexChanged.disconnect(self._refresh_trials)
            selector.currentIndexChanged.connect(self._refresh_trials)
            self._trial_source_selector = selector
        self._refresh_trials()

    def _refresh_trials(self, *_):
        try:
            entry = self._selected_run_entry()
        except ValueError:
            self.trial_ids.set_trials(None, ())
            return
        self._install_trials(entry)

    def _install_trials(self, entry):
        # History descriptors expose trial IDs without loading numerical arrays.
        trials = getattr(entry, "trial_ids", None)
        if trials is None:
            trials = tuple(entry.trial_series)
        self.trial_ids.set_trials(entry.run_id, trials)

    def _selected_run_entry(self):
        from .session_history_ui import history_entries, publication_digest
        from cervical_imu_lab.services.models import RunMode
        window = self.window()
        selector = getattr(getattr(window, "analysis_workspace", None), "source_selector", None)
        reference = selector.currentData() if selector is not None else None
        if not isinstance(reference, dict) or reference.get("kind") != "primary_run":
            raise ValueError("Select an exact saved committed RUN in the top bar")
        ledger = getattr(window, "ledger", None)
        values = [r for r in history_entries(window, ledger.values() if ledger is not None else ())
                  if r.mode == RunMode.COMMITTED]
        entry = next((r for r in values if r.run_id == reference.get("id")), None)
        if entry is None or publication_digest(entry) != reference.get("sha256"):
            raise ValueError("The top-bar RUN is unavailable, changed, or is not a committed RUN")
        return entry

    def busy(self, value):
        for w in (self.radius, self.step,
                  self.trial_ids, self.generate_button, self.history):
            w.setEnabled(not value)
        self.cancel_button.setEnabled(value)
        self.export_button.setEnabled(not value and self._result is not None)

    def start(self):
        if self._future is not None:
            return
        try:
            if len(self._history) >= 10:
                raise ValueError("Ten saved timing sweeps already retained; start a separate session for more sweeps")
            offsets = service.offsets_ms(self.radius.value(), self.step.value())
            from .session_history_ui import resolve_entry
            entry = self._selected_run_entry()
            self._install_trials(entry)
            self.busy(True)
            run = resolve_entry(self, entry)
            # Fail explicitly if this RUN has no Causal VQF; never substitute its primary branch.
            branch_result(run, "causal_vqf")
            wanted = self.trial_ids.checked_data()
            if not wanted:
                raise ValueError("Select at least one trial")
            registry = getattr(self.window(), "shared_video_registry", None)
            # Newly committed RUNs own their exact video evidence even before
            # Video has published a session-registry binding. Match Analysis:
            # prefer frozen RUN evidence and never replace broken evidence
            # with the editor's current tracking selection.
            bindings = capture_bindings(registry, run.run_id, wanted, run=run)
            self._cancel, self._events = Event(), Queue()
            self._started, self._closed = perf_counter(), False
            self._stage = "Freeze exact sources"
            self._future = EXECUTOR.submit(service.generate, run, bindings, wanted,
                "causal_vqf", offsets, self._cancel, lambda *a: self._events.put(a))
            self.timer.start()
        except Exception as exc:
            self.busy(False)
            self.status.setText(f"Cannot calculate · {exc}")

    def _cancel_requested(self):
        self._cancel.set()

    def poll(self):
        if self._future is None:
            return
        try:
            while True:
                done, total, stage = self._events.get_nowait()
                self._stage = f"{done}/{total} · {stage}"
        except Empty:
            pass
        self.status.setText(f"Running · {self._stage} · elapsed {perf_counter() - self._started:.1f} s")
        if not self._future.done():
            return
        future, self._future = self._future, None
        self.timer.stop()
        try:
            result = future.result()
            if self._cancel.is_set() or self._closed:
                raise CancelledError()
            service.validate_result(result)
            self._history.append(result)
            self.install_history(len(self._history) - 1)
            self.status.setText(f"Calculated in {perf_counter() - self._started:.1f} s · Save session to retain this sweep")
            self.stateChanged.emit()
        except CancelledError:
            self.status.setText("Cancelled · previous results retained")
        except Exception as exc:
            self.status.setText(f"Calculation failed · {exc} · previous results retained")
        self.busy(False)

    def install_history(self, selected):
        with QSignalBlocker(self.history):
            self.history.clear()
            for result in self._history:
                self.history.addItem("", result["result_sha256"])
            self._refresh_history_labels()
            self.history.setCurrentIndex(selected)
        self.select_history(selected)

    def _refresh_history_labels(self):
        names = getattr(getattr(self.window(), "chrome", None), "names", self._fallback_run_names)
        counts = {}
        with QSignalBlocker(self.history):
            for index, result in enumerate(self._history):
                run_id = result["run_id"]
                counts[run_id] = counts.get(run_id, 0) + 1
                name = f"{names.label(run_id)}-{counts[run_id]}"
                timestamp = revision_date_label({"created_utc": result["generated_at"]})
                self.history.setItemText(index, f"{name} · {timestamp}")
                self.history.setItemData(index,
                    f"{name}\nSource RUN: {run_id}\nEstimator: "
                    f"{BRANCH_LABELS.get(result['branch_id'], result['branch_id'])}\n"
                    f"Calculated: {timestamp}\nSweep SHA-256: {result['result_sha256']}",
                    Qt.ItemDataRole.ToolTipRole)

    def select_history(self, index):
        self.history.setToolTip(self.history.itemData(index, Qt.ItemDataRole.ToolTipRole) or "")
        self._result = self._history[index] if 0 <= index < len(self._history) else None
        if self._canvas is not None:
            self.figure_host.removeWidget(self._canvas)
            self._canvas.deleteLater()
            self._canvas = None
        self.table.setRowCount(0)
        self.export_button.setEnabled(self._result is not None and self._future is None)
        if self._result:
            from .scientific_figure_canvas import ScientificFigureCanvas
            self._canvas = ScientificFigureCanvas(service.figure(self._result))
            self._canvas.hover.hide()
            self._canvas.set_controls_visible(self._figure_controls_visible)
            self.figure_host.addWidget(self._canvas)
            zero = self._result["offsets_ms"].index(0)
            self.table.setRowCount(len(self._result["trials"]))
            for row, (name, trial) in enumerate(self._result["trials"].items()):
                cov = trial.get("coverage", {})
                text = (f"Angle {cov['angle_available_samples'][zero]} / {cov['angle_common_samples']}; "
                        f"position {cov['position_available_pairs'][zero]} / {cov['position_common_pairs']}"
                        if cov else "Unavailable")
                values = (name, trial["status"] + " · " + trial.get("reason", ""),
                          f"{cov.get('angle_common_samples', 0)}/{cov.get('native_samples', 0)}",
                          f"{cov.get('position_common_pairs', 0)}/{cov.get('possible_position_pairs', 0)}", text)
                for col, value in enumerate(values):
                    self.table.setItem(row, col, QTableWidgetItem(str(value)))
            self.table.resizeColumnsToContents()

    def capture_artifact(self):
        return {"schema": 1, "results": list(self._history), "selected": self.history.currentIndex()}

    def review_state(self):
        return {"selected": self.history.currentIndex(), "results": [r["result_sha256"] for r in self._history]}

    def restore_artifact(self, state):
        service.validate_state(state)
        self._history = list(state["results"])
        self.install_history(state["selected"])
        self.status.setText("Saved timing sensitivity restored · no numerical recalculation")

    def export(self, directory=None):
        if self._result is None:
            return
        directory = directory or QFileDialog.getExistingDirectory(self, "Export timing sensitivity")
        if not directory:
            return
        try:
            root = Path(directory) / ("timing-" + self._result["result_sha256"][:12])
            root.mkdir(exist_ok=False)
            fig = service.figure(self._result)  # Fresh exact artwork, not display-only hidden curves.
            for suffix in ("png", "svg", "pdf"):
                fig.savefig(root / f"timing-sensitivity.{suffix}", dpi=160)
            (root / "data.json").write_text(json.dumps(self._result, indent=2, allow_nan=False), encoding="utf-8")
            with (root / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["trial", "direction", "offset_ms", *service.METRICS, "angle_common_samples", "position_common_pairs", "status", "reason"])
                for name, trial in self._result["trials"].items():
                    for i, offset in enumerate(self._result["offsets_ms"]):
                        writer.writerow([name, trial.get("direction", ""), offset,
                            *(trial.get("metrics", {}).get(m, [None] * len(self._result["offsets_ms"]))[i] for m in service.METRICS),
                            trial.get("coverage", {}).get("angle_common_samples", 0),
                            trial.get("coverage", {}).get("position_common_pairs", 0), trial["status"], trial.get("reason", "")])
            self.status.setText(f"Exported exact figure and source-bound data · {root}")
            return root
        except (OSError, ValueError) as exc:
            self.status.setText(f"Export failed · {exc}")

    def shutdown(self, timeout_ms=0):
        self._closed = True
        self._cancel.set()
        self.timer.stop()
        if self._future is not None:
            try:
                self._future.result(timeout=timeout_ms / 1000)
            except TimeoutError:
                return False
            except Exception:
                pass
            self._future = None
        return True
