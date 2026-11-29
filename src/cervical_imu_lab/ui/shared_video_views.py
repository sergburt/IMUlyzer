"""Video and Analysis projections of identical frozen comparison records."""

from copy import deepcopy
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
from cervical_imu_lab.services.estimator_branches import BRANCH_LABELS, iter_estimator_branches
from cervical_imu_lab.services.shared_video_registry import identity
from cervical_imu_lab.video.shared_comparison import aggregate_endpoint_disagreement

from .plotting import ChainSeries, PlotSeries, ScientificPlotWidget
from .tracking_quality import TrackingQualityWidget

GRAPH_TITLES = (
    "Holder chain / IMU overlay",
    "External angle / disagreement",
    "Per-sensor displacement",
    "Tracking confidence / visibility",
)


class QuickViewTitleLabel(QLabel):
    """Keep controls reachable in a narrow pane; expose the full title in a tooltip."""

    def __init__(self, title, parent=None):
        super().__init__(title, parent)
        self.full_title = title
        self.setToolTip(title)
        self.setProperty("sectionTitle", True)
        self.setMinimumWidth(80)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

    def sizeHint(self):  # noqa: N802
        hint = super().sizeHint()
        hint.setWidth(self.fontMetrics().horizontalAdvance(getattr(self, "full_title", self.text())))
        return hint

    def minimumSizeHint(self):  # noqa: N802
        hint = super().minimumSizeHint()
        hint.setWidth(self.minimumWidth())
        return hint

    def _fit_title(self):
        self.setText(self.fontMetrics().elidedText(
            self.full_title, Qt.TextElideMode.ElideRight, self.width()))

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self._fit_title()

    def changeEvent(self, event):  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and hasattr(self, "full_title"):
            self._fit_title()


class SharedVideoPlots(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset = None
        self.records = []
        self._tracking_diagnostics = None
        self._comparison_labels = {}
        self.visible_branch_ids = None
        self._reason = ""
        self.navigation_note = ""
        self._frame_note = ""
        self._series = [[], [], [], []]
        self._chains = []
        self._playhead = None
        self._base_message = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.message = QLabel("Shared tracked measurements unavailable; prepare and track video first.")
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        self.plots = []
        for title, x, y in zip(
            GRAPH_TITLES,
            ("Anterior position (mm)", "IMU time (s)", "IMU time (s)", "Video PTS (s)"),
            ("Cranial position (mm)", "Angle (deg)", "Displacement (mm)", "Confidence"),
            strict=True,
        ):
            plot = (TrackingQualityWidget() if title == GRAPH_TITLES[3] else
                    ScientificPlotWidget(title=title, x_label=x, y_label=y, minimum_height=180))
            self.plots.append(plot)
            self.tabs.addTab(plot, title)

    def set_measurements(self, dataset, records, *, reason="", comparison_labels=None,
                         tracking_diagnostics=None):
        self._reason = reason
        self._comparison_labels = dict(comparison_labels or {})
        records = list(records)
        if dataset is not None and any(record.get("binding", {}).get("dataset_sha256") not in
                                       {None, dataset["dataset_sha256"]} for record in records):
            raise ValueError("Displayed comparison and video dataset identities differ")
        from .session_load_io import load_data

        # During loading only the detached plain-data copy runs in a worker.
        # All selection, curve preparation and Qt drawing remain on this thread.
        self.dataset, self.records, self._tracking_diagnostics = load_data(
            "Copy saved shared-video plot data", deepcopy, (dataset, records, tracking_diagnostics),
        )
        self._draft_view = None
        if dataset and dataset.get("draft_calculations"):
            from cervical_imu_lab.video.measurement_dataset import tracking_from_dataset

            self._draft_view = tracking_from_dataset(dataset)
        self._series = [[], [], [], []]
        reasons = [reason] if reason else []
        for record in self._visible_records():
            label = self._comparison_labels.get(record.get("comparison_sha256")) or (
                BRANCH_LABELS.get(
                    record.get("binding", {}).get("branch_id"),
                    record.get("binding", {}).get("branch_id", "IMU"),
                )
                or "IMU"
            )
            if record.get("reason"):
                reasons.append(f"{label}: {record['reason']}")
            elif not record.get("available"):
                reasons.append(f"{label}: Comparison unavailable")
            draft = record.get("draft_calculations", {})
            if "calculation_yellow_count" in draft:
                reasons.append(f"{label}: {draft['calculation_yellow_count']}/{draft['calculation_usable_count']} "
                               f"({draft['calculation_yellow_fraction']:.1%}) usable holder samples are yellow-derived.")
            flags = draft.get("yellow_at_requested_times", [])
            if any(flags):
                endpoints = "/".join(name for name, flag in zip(("start", "end"), flags) if flag)
                reasons.append(f"{label}: yellow geometry at outcome {endpoints}.")
            angle = record.get("angle", {})
            times = np.asarray(angle.get("imu_time_s", []), float)
            if times.size:
                for key, name, style in (
                    ("video_angle_deg", "Video", "solid"),
                    ("imu_angle_deg", label, "dash"),
                    ("signed_difference_deg", f"{label} − Video", "dot"),
                ):
                    self._series[1].append(
                        PlotSeries(times, np.asarray(angle[key], float), name, style=style)
                    )
            spatial = record.get("spatial", {})
            if spatial.get("available") is False:
                continue  # Keep angle views; unavailable spatial values are not zero or an alternate frame.
            times = np.asarray(spatial.get("imu_time_s", []), float)
            for column, sensor in enumerate(spatial.get("sensor_ids", [])):
                for key, name, style in (
                    ("video_displacement_mm", "Video", "solid"),
                    ("imu_displacement_mm", label, "dash"),
                ):
                    values = np.asarray(spatial.get(key, []), float)
                    if values.ndim == 2 and times.size:
                        self._series[2].append(
                            PlotSeries(times, values[:, column], f"{sensor} {name}", style=style)
                        )
        if dataset:
            if dataset.get("draft_calculations"):
                draft = dataset["draft_calculations"]
                reasons.append(f"{draft['label']} Yellow-derived: {draft['included_count']}/{draft['total_count']} "
                               f"({draft['included_fraction']:.1%}) holder observations.")
        # Only Video supplies a separate diagnostic source. Analysis and historical
        # specifications continue to use their exact RUN-bound dataset by default.
        tracking = (self._tracking_diagnostics["tracking"] if self._tracking_diagnostics is not None
                    else self.dataset["tracking"] if self.dataset else None)
        source_label = (self._tracking_diagnostics["source_label"] if self._tracking_diagnostics is not None
                        else "Visibility/confidence source: selected comparison dataset.")
        self.plots[3].source_note.setText(source_label)
        self.plots[3].visibility.setToolTip(source_label + "\n" + self.plots[3].key.text())
        if tracking is not None:
            times = np.asarray(tracking["timestamps_s"], float)
            confidence = np.asarray(tracking["confidence"], float)
            valid = np.asarray(tracking["valid"], bool)
            for column, sensor in enumerate(tracking["sensor_ids"]):
                self._series[3].append(
                    PlotSeries(times, np.where(valid[:, column], confidence[:, column], np.nan), sensor)
                )
            missing = int(np.count_nonzero(~valid))
            reasons.append(f"Visibility source: {missing}/{valid.size} "
                           "holder observations missing or rejected.")
        if not self.records:
            reasons.insert(0, "Comparison unavailable: select a compatible RUN and tracked trial.")
        self._base_message = (
            " · ".join(dict.fromkeys(item for item in reasons if item))
            or "Shared RUN-bound measurements; disagreement is not ground-truth accuracy."
        )
        self.message.setText(self._base_message)
        self.tabs.setToolTip(self.message.text())
        for index in (1, 2):
            self.plots[index].set_series(self._series[index])
        self.plots[3].set_tracking(tracking, self._series[3])
        self.set_playhead(self._playhead)

    def _visible_records(self):
        return [record for record in self.records if self.visible_branch_ids is None
                or record.get("binding", {}).get("branch_id", "primary") in self.visible_branch_ids]

    def set_visible_branches(self, branch_ids):
        """Display-only filter over already computed, unchanged comparison records."""
        self.visible_branch_ids = set(branch_ids)
        self.set_measurements(self.dataset, self.records, reason=self._reason,
                              comparison_labels=self._comparison_labels,
                              tracking_diagnostics=self._tracking_diagnostics)

    def set_navigation_note(self, note):
        self.navigation_note = note
        self.message.setText(" · ".join(filter(None, (note, self._base_message, self._frame_note))))
        self.tabs.setToolTip(self.message.text())

    def set_playhead(self, video_time_s):
        """Cursor/frame selection only: never recalculate a metric or valid mask."""
        self._playhead = video_time_s
        chains = []
        for record in self._visible_records():
            branch = record.get("binding", {}).get("branch_id", "primary")
            label = (self._comparison_labels.get(record.get("comparison_sha256"))
                     or BRANCH_LABELS.get(branch, branch) or "IMU")
            from cervical_imu_lab.services.estimator_overlays import BRANCH_COLORS

            spatial = record.get("spatial", {})
            if spatial.get("available") is False:
                continue
            times = np.asarray(record.get("angle", {}).get("video_time_s", []), float)
            if not times.size:
                continue
            timestamp = times[0] if video_time_s is None else video_time_s
            if not times[0] <= timestamp <= times[-1]:
                continue
            row = int(np.argmin(np.abs(times - timestamp)))
            for key, name, color, style in (
                ("video_positions_mm", "Video", "#008980", "solid"),
                ("imu_positions_mm", label, BRANCH_COLORS.get(branch, "#526dfa"), "dash"),
            ):
                points = np.asarray(spatial.get(key, []), float)
                if points.ndim == 3 and np.isfinite(points[row, :, :2]).all(axis=1).any():
                    chains.append(
                        ChainSeries(
                            points[row, :, :2],
                            name,
                            color,
                            style=style,
                            sensor_names=tuple(spatial["sensor_ids"]),
                        )
                    )
        self._chains = chains
        note = ""
        if not chains and self.dataset:
            chain, note = self._video_only_chain(video_time_s)
            if chain is not None:
                chains.append(chain)
        self._frame_note = note
        self.set_navigation_note(self.navigation_note)
        self.plots[0].set_chains(chains)
        self.plots[3].set_cursor(video_time_s)

    def _video_only_chain(self, video_time_s):
        """Project one original tracked frame; never invent a motion baseline."""
        dataset = self.dataset
        tracking = dataset["tracking"]
        if dataset.get("draft_calculations"):
            view = self._draft_view
            tracking = {**tracking, "valid": view.valid, "centers_xy": view.centers_xy}
        scale = dataset.get("scale", {}).get("mm_per_px")
        sign = dataset.get("coordinate_conventions", {}).get("camera_anterior_x_sign")
        ids = tuple(tracking["sensor_ids"])
        if scale is None or not np.isfinite(scale) or scale <= 0 or sign not in (-1, 1):
            return None, "Unpaired holder chain unavailable: frozen scale or camera convention is missing."
        if "S8" not in ids:
            return None, "Unpaired holder chain unavailable: mapped S8 holder is missing."
        times = np.asarray(tracking["timestamps_s"], dtype=float)
        timestamp = times[0] if video_time_s is None else video_time_s
        if not times[0] <= timestamp <= times[-1]:
            return None, "Unpaired holder chain unavailable at this video time; no extrapolation."
        row = int(np.argmin(np.abs(times - timestamp)))
        valid = np.asarray(tracking["valid"][row], dtype=bool)
        points = np.asarray(tracking["centers_xy"][row], dtype=float).copy()
        base = ids.index("S8")
        if not valid[base] or not np.isfinite(points[base]).all():
            return None, "Unpaired holder chain unavailable: S8 is missing in this original frame."
        points -= points[base]
        points *= (float(scale) * sign, -float(scale))
        points[~valid] = np.nan
        frame = tracking["frame_indices"][row]
        return (
            ChainSeries(points, "Video only — unpaired", "#008980", sensor_names=ids),
            f"Unpaired video holder chain: original frame {frame}, PTS {times[row]:.3f} s; "
            "frozen scale, S8-relative coordinates. No angle/displacement reference substituted.",
        )

    def specification(self):
        if not self.records:
            raise ValueError("No shared comparison record is available for publication preparation.")
        payload = {
            "schema": "cervical_imu_lab.shared_video_figure.v1",
            "figure_index": self.tabs.currentIndex(),
            "dataset": deepcopy(self.dataset),
            "comparisons": deepcopy(self.records),
            "playhead_video_time_s": self._playhead,
            "visible_branch_ids": (sorted(self.visible_branch_ids)
                                   if self.visible_branch_ids is not None else None),
            "comparison_identities": [item["comparison_sha256"] for item in self.records],
            "export_tier": "diagnostic_video_measurement_not_ground_truth",
        }
        if self._comparison_labels:
            payload["comparison_labels"] = deepcopy(self._comparison_labels)
        if self.tabs.currentIndex() == 3 and self._tracking_diagnostics is not None:
            from cervical_imu_lab.video.measurement_dataset import json_safe

            payload["tracking_diagnostics"] = json_safe(self._tracking_diagnostics)
        return {**payload, "specification_sha256": identity(payload)}

    def restore_specification(self, specification):
        payload = deepcopy(specification)
        digest = payload.pop("specification_sha256")
        if identity(payload) != digest:
            raise ValueError("Shared video figure specification identity mismatch")
        visible = payload.get("visible_branch_ids")
        self.visible_branch_ids = set(visible) if visible is not None else None
        self.set_measurements(payload["dataset"], payload["comparisons"],
                              comparison_labels=payload.get("comparison_labels"),
                              tracking_diagnostics=payload.get("tracking_diagnostics"))
        self.tabs.setCurrentIndex(payload["figure_index"])
        self.set_playhead(payload["playhead_video_time_s"])

    def render_figure(self):
        from cervical_imu_lab.services.shared_video_figure import render_shared_video_figure

        return render_shared_video_figure(self.specification())


class SharedVideoAnalysisPanel(QWidget):
    exportCompleted = Signal(object)

    def __init__(self, registry, parent=None):
        super().__init__(parent)
        self.registry = registry
        self.run = None
        self.cohort = ()
        self.branches = ()
        self.run_digest = None
        self._prepared = None
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self.trial = QComboBox()
        self.trial.currentIndexChanged.connect(self.refresh)
        row.addWidget(QLabel("Trial"))
        row.addWidget(self.trial, 1)
        self.prepare = QPushButton("Export shared video figure…")
        self.prepare.clicked.connect(lambda: self.export_figure())
        row.addWidget(self.prepare)
        layout.addLayout(row)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.plots = SharedVideoPlots()
        layout.addWidget(self.plots)
        registry.subscribe(self.refresh)

    def set_scope(self, run, cohort, branches):
        same_run = self.run is run
        self.run, self.cohort, self.branches = run, tuple(cohort), tuple(branches)
        if not same_run:
            self.run_digest = result_semantic_sha256(run) if run is not None else None
        old = self.trial.currentData()
        blocker = QSignalBlocker(self.trial)
        self.trial.clear()
        for trial in self.cohort:
            self.trial.addItem(trial, trial)
        self.trial.setCurrentIndex(max(0, self.trial.findData(old)))
        del blocker
        self.refresh()

    def refresh(self, *_):
        self._prepared = None
        self.prepare.setEnabled(False)
        if not self.isVisible():
            return  # Opening Analysis is cheap; materialize only an expanded quick view.
        if self.run is None:
            self.plots.set_measurements(None, [], reason="Select a Processing RUN.")
            return
        branches = iter_estimator_branches(self.run)
        records, summaries = [], []
        dataset = None
        for branch in self.branches:
            if branch not in branches:
                continue
            cohort_records = []
            for trial in self.cohort:
                try:
                    record = self.registry.compare(
                        branches[branch], trial, branch_id=branch, run_sha256=self.run_digest
                    )
                    cohort_records.append(record)
                    if trial == self.trial.currentData():
                        dataset = self.registry.resolve(self.run.run_id, trial)["dataset"]
                        records.append(record)
                except ValueError:
                    cohort_records.append({"endpoint": {"available": False}})
            stats = aggregate_endpoint_disagreement(cohort_records)
            value = f"{stats['value']:.2f}°" if stats["value"] is not None else "Unavailable"
            summaries.append(
                f"{BRANCH_LABELS.get(branch, branch)}: Median absolute endpoint disagreement {value}; "
                f"compatible endpoints {stats['included_trials']}/{stats['total_trials']} trials "
                f"({stats['coverage']:.0%} coverage)."
            )
        self.summary.setText("\n".join(summaries) or "No selected estimator measurements available.")
        self.plots.set_measurements(dataset, records)
        self.prepare.setEnabled(bool(records))

    def export_figure(self, *, path=None):
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export shared video diagnostic figure", "", "PNG (*.png)")
        if not path:
            return None
        from types import SimpleNamespace

        from cervical_imu_lab.persistence.atomic_json import atomic_json
        from cervical_imu_lab.services.shared_video_figure import render_shared_video_figure

        self._prepared = self.plots.specification()
        target = Path(path).with_suffix(".png")
        figure = render_shared_video_figure(self._prepared)
        try:
            figure.savefig(target, dpi=200)
            atomic_json(target.with_suffix(".json"), self._prepared)
        finally:
            figure.clear()
        self.exportCompleted.emit(SimpleNamespace(directory=target.parent,
            files=(target, target.with_suffix(".json")),
            specification_sha256=self._prepared["specification_sha256"]))
        return target

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self.refresh()
