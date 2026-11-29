"""Explicit per-experiment reference choices, separate from Processing geometry."""

from copy import deepcopy

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget

from cervical_imu_lab.services.paired_video_boxplots import capture_bindings
from cervical_imu_lab.services.processing_video_evidence import (
    available_datasets,
    comparison_binding,
    has_frozen_video,
    trial_series,
)
from cervical_imu_lab.services.tracking_chronology import revision_sort_key
from cervical_imu_lab.services.tracking_labels import tracking_result_label


def dataset_label(dataset):
    tracking = dataset.get("tracking", {})
    metadata = tracking.get("metadata", {})
    revision = metadata.get("tracking_revision", {})
    mode = (revision.get("mode") or metadata.get("tapnext_corrections", {}).get("correction_mode")
            or metadata.get("offline_workbench_run", {}).get(
                "tapnext_correction_mode",
                "forward_backward" if tracking.get("backend_id") == "tapnext" else ""))
    return tracking_result_label(tracking.get("backend_id"), mode, revision)


class AnalysisVideoSelection(QWidget):
    changed = Signal()
    loadRequested = Signal()

    def __init__(self, series, parent=None):
        super().__init__(parent)
        self.by_run = {}
        self.run = None
        self.registry = None
        self.selectors = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        heading = QLabel("Video tracking results")
        heading.setToolTip("Default: Processing RUN tracking. Other choices change Analysis only; "
                           "saved Processing timing stays fixed.")
        layout.addWidget(heading)
        for name in sorted(set(series)):
            layout.addWidget(QLabel(name))
            combo = QComboBox()
            combo.setObjectName(f"analysisVideoTracking_{name}")
            combo.setMinimumWidth(150)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(18)
            combo.currentIndexChanged.connect(lambda _index, s=name: self._choose(s))
            self.selectors[name] = combo
            layout.addWidget(combo)
        self.load_button = QPushButton("Load video choices")
        self.load_button.clicked.connect(self.loadRequested)
        layout.addWidget(self.load_button)
        layout.addStretch(1)
        self.refresh(None, None)

    def capture(self):
        return deepcopy(self.by_run)

    def restore(self, state):
        from cervical_imu_lab.services.tracking_library import digest

        if not isinstance(state, dict):
            raise ValueError("Invalid Analysis video selections")
        self.by_run = {str(run): {str(series): digest(key) for series, key in choices.items()}
                       for run, choices in state.items()}

    def selections(self):
        return self.by_run.get(self.run.run_id, {}) if self.run is not None else {}

    def refresh(self, run, registry):
        self.run, self.registry = run, registry
        datasets = available_datasets(run, registry)
        self.load_button.setVisible(run is None)
        for series, combo in self.selectors.items():
            with QSignalBlocker(combo):
                combo.clear()
                trials = [t for t in run.trial_series if trial_series(run, t) == series] if run else []
                defaults = capture_bindings(registry, run.run_id, trials, run=run) if run else {}
                keys = {b["dataset"]["dataset_sha256"] for b in defaults.values() if "dataset" in b}
                if len(keys) == 1 and all("dataset" in b for b in defaults.values()):
                    default = next(b["dataset"] for b in defaults.values() if "dataset" in b)
                    label = ("Processing default · " if has_frozen_video(run) else
                             "Saved RUN binding · ") + dataset_label(default)
                elif keys:
                    label = "Processing default · per-trial / partial coverage"
                else:
                    label = "Processing default · unavailable" if run else "Processing default · load inputs"
                combo.addItem(label, None)
                for key, dataset in sorted(
                        datasets.items(), key=lambda item: revision_sort_key({
                            **item[1]["tracking"].get("metadata", {}).get("tracking_revision", {}),
                            "dataset_sha256": item[0],
                        }), reverse=True):
                    if not trials:
                        continue
                    try:
                        for trial in trials:
                            comparison_binding(run, trial, dataset)
                    except (ValueError, KeyError, TypeError):
                        continue
                    combo.addItem(dataset_label(dataset), key)
                    combo.model().item(combo.count() - 1).setToolTip(
                        f"{dataset_label(dataset)}\nDataset: {key}")
                selected = self.selections().get(series)
                index = combo.findData(selected)
                if index < 0:
                    combo.addItem(f"Unavailable saved selection · {selected[:8]}", selected)
                    index = combo.count() - 1
                combo.setCurrentIndex(index)
                combo.setEnabled(bool(trials))
                combo.setToolTip(combo.currentText()
                                 + "\nAlternatives keep the RUN's timing and IMU geometry unchanged.")

    def _choose(self, series):
        if self.run is None:
            return
        selected = self.selectors[series].currentData()
        choices = self.by_run.setdefault(self.run.run_id, {})
        if selected is None:
            choices.pop(series, None)
        else:
            choices[series] = selected
        self.selectors[series].setToolTip(self.selectors[series].currentText())
        self.changed.emit()
