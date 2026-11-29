"""Six workbench tabs and their view-only behavior."""

from __future__ import annotations

import csv
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.services import (
    ParameterSpec,
    PlaybackClock,
    RunMode,
    RunResult,
    TrialRecord,
    endpoint_observations,
    sensor_displacement_observations,
)

from .models import CalibrationIndicatorDelegate, CenteredCheckDelegate, RunTableModel, TrialTableModel
from .parameter_panel import SETUP_GROUP_STYLE, ParameterPanel
from .plotting import (
    ChainSeries,
    EndpointBoxPlotWidget,
    PlotSeries,
    ScientificPlotWidget,
    SensorDisplacementBoxPlotWidget,
)
from .run_selector import RunSelector
from .style import (
    COLORS,
    PLOT_COLORS,
    CollapsibleCard,
    badge,
    make_card,
    muted_label,
    section_label,
)


class MetricCard(QFrame):
    def __init__(self, title: str, value: str = "—", detail: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        self.title = muted_label(title, word_wrap=False)
        self.value = QLabel(value)
        self.value.setStyleSheet(f"color:{COLORS['navy']};font-size:15pt;font-weight:650;")
        self.detail = muted_label(detail)
        layout.addWidget(self.title)
        layout.addWidget(self.value)
        layout.addWidget(self.detail)

    def set_metric(self, value: str, detail: str = "") -> None:
        self.value.setText(value)
        self.detail.setText(detail)


class PlaybackControls(QWidget):
    """Transport controls bound to one shared :class:`PlaybackClock`."""

    scrubbed = Signal(float)

    def __init__(self, clock: PlaybackClock, parent=None) -> None:
        super().__init__(parent)
        self.clock = clock
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        self.play_button = QPushButton("Play")
        self.play_button.setAccessibleName("Play or pause measurement playback")
        self.play_button.clicked.connect(clock.toggle)
        layout.addWidget(self.play_button)
        back = QPushButton("−1 frame")
        back.clicked.connect(lambda: clock.step(-1.0 / 148.148148))
        layout.addWidget(back)
        forward = QPushButton("+1 frame")
        forward.clicked.connect(lambda: clock.step(1.0 / 148.148148))
        layout.addWidget(forward)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 10_000)
        self.slider.sliderMoved.connect(self._slider_moved)
        layout.addWidget(self.slider, 1)
        self.time_label = QLabel("0.000 / 1.000 s")
        self.time_label.setMinimumWidth(116)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.time_label)
        self.speed = QComboBox()
        self.speed.addItems(("0.25×", "0.5×", "1×", "2×", "4×"))
        self.speed.setCurrentText("1×")
        self.speed.currentTextChanged.connect(lambda text: clock.set_speed(float(text.removesuffix("×"))))
        layout.addWidget(self.speed)
        self.loop = QCheckBox("Loop")
        self.loop.setChecked(True)
        self.loop.toggled.connect(clock.set_loop)
        layout.addWidget(self.loop)
        clock.timeChanged.connect(self._time_changed)
        clock.rangeChanged.connect(self._range_changed)
        clock.playingChanged.connect(lambda playing: self.play_button.setText("Pause" if playing else "Play"))

    def _slider_moved(self, value: int) -> None:
        self.clock.pause()
        span = self.clock.maximum - self.clock.minimum
        self.clock.seek(self.clock.minimum + span * value / 10_000.0)
        self.scrubbed.emit(self.clock.time)

    def _time_changed(self, value: float) -> None:
        span = self.clock.maximum - self.clock.minimum
        slider = 0 if span <= 0 else round(10_000 * (value - self.clock.minimum) / span)
        with QSignalBlocker(self.slider):
            self.slider.setValue(slider)
        self.time_label.setText(f"{value:.3f} / {self.clock.maximum:.3f} s")

    def _range_changed(self, minimum: float, maximum: float) -> None:
        self._time_changed(self.clock.time)


class ProjectQCTab(QWidget):
    activeTrialChanged = Signal(str)
    inclusionChanged = Signal(tuple)

    def __init__(self, trials: tuple[TrialRecord, ...], parent=None) -> None:
        super().__init__(parent)
        self.trial_model = TrialTableModel(trials, self)
        self.trial_model.inclusionChanged.connect(self.inclusionChanged)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        summary = QHBoxLayout()
        self.trial_card = MetricCard("Corpus", f"{len(trials)} trials", "E1=7 · E2=7 · E3=8")
        self.node_card = MetricCard("Inertial topology", "8 nodes", "6 IMU channels/node")
        self.sample_card = MetricCard("IMU sampling", "148.148 Hz", "EMG kept on native timebase")
        self.evidence_card = MetricCard("Evidence boundary", "N=1", "one session · unchanged attachment")
        for card in (self.trial_card, self.node_card, self.sample_card, self.evidence_card):
            summary.addWidget(card, 1)
        layout.addLayout(summary)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        table_card, table_layout = make_card()
        heading = QHBoxLayout()
        heading.addWidget(section_label("Trials"))
        heading.addStretch(1)
        select_all = QPushButton("Include all")
        select_all.clicked.connect(lambda: self.trial_model.set_all_included(True))
        heading.addWidget(select_all)
        select_none = QPushButton("Exclude all")
        select_none.clicked.connect(lambda: self.trial_model.set_all_included(False))
        heading.addWidget(select_none)
        table_layout.addLayout(heading)
        self.table = QTableView()
        self.table.setToolTip(
            "Inclusion is explicit. Filenames do not determine protocol meaning, "
            "direction, or statistical independence."
        )
        self.table.setModel(self.trial_model)
        self.table.setItemDelegateForColumn(0, CenteredCheckDelegate(self.table))
        self.table.setItemDelegateForColumn(1, CalibrationIndicatorDelegate(self.table))
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(9, QHeaderView.ResizeMode.Stretch)
        self.table.selectionModel().currentRowChanged.connect(self._row_changed)
        table_layout.addWidget(self.table, 1)
        splitter.addWidget(table_card)

        qc_card, qc_layout = make_card()
        self.quality_heading = section_label(
            "The checklist below describes required checks. "
            "It is not a set of independently evaluated PASS states."
        )
        self.quality_heading.setWordWrap(True)
        qc_layout.addWidget(self.quality_heading)
        self.contract_badge = badge("SOURCE ADAPTER NOT CONNECTED", "previewBadge")
        qc_layout.addWidget(self.contract_badge)
        checks = (
            ("Immutable source", "SHA-256 and parser version required"),
            ("Validity mask", "zero padding must never become physical data"),
            ("Clock audit", "timestamp monotonicity, jitter, and cross-node skew"),
            ("Calibration", "valid near-1 g quiet interval or explicit rejection"),
            (
                "Coordinate frame",
                "S8/C7-anchored physiological sagittal: +X anterior, +Y cranial",
            ),
            (
                "Geometry provenance",
                "workbook coordinates confirmed as mm; acquisition method unverified",
            ),
        )
        self.check_labels: list[QLabel] = []
        for name, detail in checks:
            line = QLabel(f"○  {name} — {detail}")
            line.setWordWrap(True)
            line.setStyleSheet(f"color:{COLORS['muted']};padding:3px;")
            qc_layout.addWidget(line)
            self.check_labels.append(line)
        self.qc_plot = ScientificPlotWidget(
            title="Raw/QC preview · masked samples remain gaps",
            x_label="Time (s)",
            y_label="Signal / diagnostic",
        )
        qc_layout.addWidget(self.qc_plot, 1)
        splitter.addWidget(qc_card)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)
        if trials:
            self.table.selectRow(0)

    def included_trial_ids(self) -> tuple[str, ...]:
        return self.trial_model.included_trial_ids()

    @Slot(int, object)
    def _row_changed(self, current, _previous) -> None:
        trial = self.trial_model.trial_at(current.row())
        if trial:
            self.activeTrialChanged.emit(trial.trial_id)

    def set_result(self, result: RunResult) -> None:
        if hasattr(self, "_consolidated_raw_qc"):
            self._consolidated_raw_qc()
            return
        self.contract_badge.setText(result.evidence_tier.display_name)
        self.contract_badge.setObjectName("evidenceBadge")
        self.contract_badge.style().unpolish(self.contract_badge)
        self.contract_badge.style().polish(self.contract_badge)
        series = []
        for index, (name, values) in enumerate(result.signal_series.items()):
            series.append(PlotSeries(result.time_s, np.asarray(values), name, PLOT_COLORS[index]))
        self.qc_plot.set_series(series[:3])


class CalibrationTab(QWidget):
    calibrationWindowChanged = Signal(float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._request_mode = "not_requested"
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        header = QHBoxLayout()
        header.addWidget(section_label("Calibration evidence and sensor-to-body alignment"))
        header.addStretch(1)
        self.status = badge("NOT ESTABLISHED", "previewBadge")
        header.addWidget(self.status)
        layout.addLayout(header)
        layout.addWidget(
            muted_label(
                "A valid calibration window must contain real samples, acceleration consistent "
                "with gravity, and low angular rate. "
                "Failure is an output; the app does not substitute padding or continue silently."
            )
        )

        splitter = QSplitter(Qt.Orientation.Horizontal)
        left, left_layout = make_card()
        left_layout.addWidget(section_label("Quiet-window review"))
        form = QFormLayout()
        self.start_s = QDoubleSpinBox()
        self.start_s.setRange(0.0, 600.0)
        self.start_s.setDecimals(3)
        self.end_s = QDoubleSpinBox()
        self.end_s.setRange(0.0, 600.0)
        self.end_s.setDecimals(3)
        self.end_s.setValue(0.5)
        form.addRow("Start (s)", self.start_s)
        form.addRow("End (s)", self.end_s)
        self.accel_range = QLineEdit("0.85–1.15 g")
        self.accel_range.setReadOnly(True)
        form.addRow("Gravity gate", self.accel_range)
        self.gyro_gate = QLineEdit("core adapter required")
        self.gyro_gate.setReadOnly(True)
        form.addRow("Gyro gate", self.gyro_gate)
        left_layout.addLayout(form)
        row = QHBoxLayout()
        auto = QPushButton("Find candidates")
        auto.setToolTip("Requests candidate windows from the numerical adapter; no zero-padding fallback.")
        auto.clicked.connect(lambda: self._emit_window("find_candidates"))
        row.addWidget(auto)
        use = QPushButton("Use reviewed window")
        use.setProperty("primary", True)
        use.clicked.connect(lambda: self._emit_window("reviewed_window"))
        row.addWidget(use)
        reject = QPushButton("Reject calibration")
        reject.setProperty("danger", True)
        reject.clicked.connect(self._reject_window)
        row.addWidget(reject)
        left_layout.addLayout(row)
        self.quiet_plot = ScientificPlotWidget(
            title="Calibration window · padding and invalid rows shaded by core",
            x_label="Time (s)",
            y_label="Acceleration norm / angular rate",
        )
        left_layout.addWidget(self.quiet_plot, 1)
        splitter.addWidget(left)

        right, right_layout = make_card()
        right_layout.addWidget(section_label("Per-node calibration diagnostics"))
        right_layout.addWidget(
            muted_label(
                "Mount transforms and biases require traceable origin; labels C0–C7 are external "
                "placement labels, not validated vertebral states."
            )
        )
        self.sensor_table = QTableWidget(8, 6)
        self.sensor_table.setHorizontalHeaderLabels(
            ("Node", "Placement", "Bias norm", "Noise RMS", "Mount transform", "Status")
        )
        self.sensor_table.verticalHeader().setVisible(False)
        self.sensor_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.sensor_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for row in range(8):
            entries = (f"S{row + 1}", f"C{row}", "—", "—", "not supplied", "not run")
            for column, text in enumerate(entries):
                self.sensor_table.setItem(row, column, QTableWidgetItem(text))
        right_layout.addWidget(self.sensor_table, 1)
        warning = QLabel(
            "Calibration, mounting alignment, and attachment motion are separate error sources. "
            "The workbench keeps their diagnostics separate."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet(
            f"background:{COLORS['soft_orange']};color:#7C2D12;padding:9px;border-radius:5px;"
        )
        right_layout.addWidget(warning)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

    def _emit_window(self, request_mode: str) -> None:
        if self.end_s.value() <= self.start_s.value():
            self._request_mode = "invalid"
            self.status.setText("INVALID WINDOW")
            return
        self._request_mode = request_mode
        self.calibrationWindowChanged.emit(self.start_s.value(), self.end_s.value())
        self.status.setText("WINDOW PENDING CORE REVIEW")

    def _reject_window(self) -> None:
        self._request_mode = "rejected"
        self.status.setText("REJECTED BY USER")

    def run_context(self) -> dict[str, object]:
        """Return the reviewed calibration request for the next computation."""

        return {
            "request": self._request_mode,
            "window_s": [self.start_s.value(), self.end_s.value()],
            "gravity_gate_display": self.accel_range.text(),
            "gyro_gate_display": self.gyro_gate.text(),
        }

    def set_result(self, result: RunResult) -> None:
        acc = result.signal_series.get("acceleration norm proxy")
        gyro = result.signal_series.get("S1 sagittal rate")
        series: list[PlotSeries] = []
        if acc is not None:
            series.append(
                PlotSeries(result.time_s, np.asarray(acc), "acceleration norm proxy", COLORS["blue"])
            )
        if gyro is not None:
            series.append(PlotSeries(result.time_s, np.asarray(gyro), "S1 sagittal rate", COLORS["orange"]))
        self.quiet_plot.set_series(series)
        self.end_s.setMaximum(result.time_s[-1])
        self.start_s.setMaximum(result.time_s[-1])
        self.status.setText(str(result.diagnostics.get("calibration_status", "not established")).upper())


class VideoContextPanel(CollapsibleCard):
    """Optional manually registered video with one editable per-trial clock origin."""

    alignmentChanged = Signal()

    def __init__(self, clock: PlaybackClock, repo_root: Path, parent=None) -> None:
        super().__init__("Video", parent, collapsible=False)
        self.clock = clock
        self.repo_root = Path(repo_root)
        self._video_path: Path | None = None
        self._trial_id = ""
        self._segments = {}
        self._video_sources = {}
        self._switching_segment = False
        self._timing_provider = None
        self._aligned_duration = None
        self._proxy_time = np.array([], dtype=float)
        self._proxy_angle = np.array([], dtype=float)
        self._player = None
        self._video_widget = None
        self._pending_video_position = 0
        self._priming_video = False
        self._needs_video_frame = True
        self._frame_requested = False
        layout = self.content_layout
        self.video_detail_splitter = QSplitter(Qt.Orientation.Vertical)
        self.video_detail_splitter.setObjectName("videoContextInternalSplitter")
        self.video_detail_splitter.setChildrenCollapsible(False)
        self.video_detail_splitter.setHandleWidth(8)

        self.video_surface_host = QFrame()
        surface_layout = QVBoxLayout(self.video_surface_host)
        surface_layout.setContentsMargins(0, 0, 0, 0)

        try:
            from PySide6.QtMultimedia import QMediaPlayer
            from PySide6.QtMultimediaWidgets import QVideoWidget

            self._player = QMediaPlayer(self)
            self._video_widget = QVideoWidget()
            self._video_widget.setObjectName("contextVideoSurface")
            self._video_widget.setMinimumHeight(140)
            self._video_widget.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Expanding,
            )
            self._video_widget.setToolTip(
                "Drag the horizontal divider inside Video to resize the video area."
            )
            self._video_widget.setStyleSheet("background:#0B1320;border-radius:5px;")
            self._player.setVideoOutput(self._video_widget)
            self._player.mediaStatusChanged.connect(self._media_ready)
            self._video_widget.videoSink().videoFrameChanged.connect(self._video_frame_ready)
            surface_layout.addWidget(self._video_widget, 1)
        except Exception:
            placeholder = QLabel("Qt Multimedia video surface unavailable")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder.setMinimumHeight(120)
            placeholder.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Expanding,
            )
            placeholder.setStyleSheet("background:#0B1320;color:#9FB3C8;border-radius:5px;")
            surface_layout.addWidget(placeholder, 1)

        self.video_detail_splitter.addWidget(self.video_surface_host)
        self.video_details_scroll = QScrollArea()
        self.video_details_scroll.setObjectName("videoContextDetailsScroll")
        self.video_details_scroll.setWidgetResizable(True)
        self.video_details_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.video_details_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.video_details_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.video_details_scroll.setMinimumHeight(90)
        self.video_details_content = QWidget()
        details_layout = QVBoxLayout(self.video_details_content)
        details_layout.setContentsMargins(0, 3, 2, 0)
        details_layout.setSpacing(7)
        details_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        details_layout.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)

        self.source = QLabel("Video source: not linked")
        self.source.setWordWrap(True)
        self.source.setProperty("muted", True)
        source_row = QHBoxLayout()
        source_row.addWidget(self.source, 1)
        details_layout.addLayout(source_row)
        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(3)
        self.segment_start = QDoubleSpinBox()
        self.segment_start.setRange(0.0, 3600.0)
        self.segment_start.setDecimals(3)
        self.segment_end = QDoubleSpinBox()
        self.segment_end.setRange(0.0, 3600.0)
        self.segment_end.setDecimals(3)
        self.segment_end.setValue(10.0)
        self.segment_end.setParent(self)
        self.segment_end.hide()  # Legacy session restore only; never an editable bound.
        self.segment_end.setReadOnly(True)
        self.segment_start.setToolTip("Video time of the first aligned IMU sample of this trial")
        self.alignment_status = QLabel("Trial duration unavailable until aligned IMU samples are loaded")
        self.alignment_status.setWordWrap(True)
        self.alignment_status.setProperty("muted", True)
        self.offset = QDoubleSpinBox()
        self.offset.setRange(-120.0, 120.0)
        self.offset.setDecimals(3)
        self.offset.setSingleStep(0.01)
        self.offset.setSuffix(" s")
        self.offset.setParent(self)
        self.offset.hide()  # Restore-only compatibility; migrated into segment bounds.
        self.follow = QCheckBox("Follow measurement playhead")
        self.follow.setChecked(True)
        form.addWidget(QLabel("Segment start"), 0, 0)
        form.addWidget(self.segment_start, 0, 1)
        source_row.addWidget(self.follow, 0, Qt.AlignmentFlag.AlignRight)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(3, 1)
        details_layout.addLayout(form)
        details_layout.addWidget(self.alignment_status)
        actions = QHBoxLayout()
        link = QPushButton("Link video…")
        link.clicked.connect(self._choose_video)
        actions.addWidget(link)
        open_file = QPushButton("Open externally")
        open_file.clicked.connect(self._open_external)
        actions.addWidget(open_file)
        details_layout.addLayout(actions)
        self.proxy_plot = ScientificPlotWidget(
            title="Saved video-derived head-to-shoulder 2D proxy",
            x_label="Video time (s)",
            y_label="Proxy angle (deg)",
            minimum_height=85,
        )
        self.proxy_plot.setMaximumHeight(135)
        details_layout.addWidget(self.proxy_plot)
        self.video_details_scroll.setWidget(self.video_details_content)
        self.video_detail_splitter.addWidget(self.video_details_scroll)
        self.video_detail_splitter.setStretchFactor(0, 3)
        self.video_detail_splitter.setStretchFactor(1, 2)
        self.video_detail_splitter.setSizes([300, 230])
        self.video_detail_splitter.handle(1).setToolTip(
            "Drag to enlarge the video; the context controls and proxy remain scrollable below."
        )
        layout.addWidget(self.video_detail_splitter, 1)
        clock.timeChanged.connect(self._sync_time)
        clock.playingChanged.connect(self._sync_play_state)
        clock.speedChanged.connect(self._sync_speed)
        self.offset.valueChanged.connect(lambda _value: self._sync_time(clock.time))
        self.segment_start.valueChanged.connect(lambda _: self._segment_edited(True))
        self.follow.toggled.connect(lambda _: self._sync_time(clock.time))

    def _segment_key(self) -> str:
        return str(self._video_path.resolve()).casefold() if self._video_path else ""

    def _remember_segment(self) -> None:
        if self._trial_id and not self._switching_segment:
            videos = self._segments.setdefault(self._trial_id, {})
            previous = videos.get(self._segment_key(), {})
            videos[self._segment_key()] = {
                "start_s": self.segment_start.value(),
                **({"legacy_segment": previous["legacy_segment"]}
                   if "legacy_segment" in previous else {}),
            }

    def _load_segment(self) -> None:
        bounds = self._segments.get(self._trial_id, {}).get(self._segment_key(), {})
        if self._video_path and self._video_path.is_file() and "unavailable" not in self.source.text():
            status = "saved segment start" if "start_s" in bounds else "manual registration required"
            self.source.setText(f"Video source: {self._video_path.name} · {status}")
        with (QSignalBlocker(self.segment_start), QSignalBlocker(self.segment_end),
              QSignalBlocker(self.offset)):
            self.segment_start.setValue(bounds.get("start_s", 0.0))
            self.offset.setValue(0.0)
        self._update_aligned_duration()
        self._sync_time(self.clock.time)

    def _segment_edited(self, start_changed: bool) -> None:
        if self._switching_segment:
            return
        self._update_aligned_duration()
        self._remember_segment()
        self._sync_time(self.clock.time)
        self.alignmentChanged.emit()

    def bind_trial_timing(self, provider):
        self._timing_provider = provider
        self._update_aligned_duration()

    def _update_aligned_duration(self):
        self._aligned_duration = None
        self.alignment_status.setText("Trial duration unavailable until aligned IMU samples are loaded")
        self.alignment_status.show()
        self.segment_start.setToolTip("Video time of the first aligned IMU sample of this trial")
        with QSignalBlocker(self.segment_end):
            self.segment_end.setValue(0)
        if self._timing_provider is not None and self._trial_id:
            try:
                row = self._timing_provider(self._trial_id)
                times = np.asarray(row["native_time_s"])
                from cervical_imu_lab.video.trial_alignment import timeline_identity

                self._aligned_duration = timeline_identity(times)["duration_s"]
            except (OSError, KeyError, ValueError) as exc:
                self.alignment_status.setText(f"Aligned trial timing unavailable: {exc}")
                self.alignment_status.show()
                return
        if self._aligned_duration is not None:
            self.alignment_status.hide()
            end = self.segment_start.value() + self._aligned_duration
            with QSignalBlocker(self.segment_end):
                self.segment_end.setRange(0, max(3600, end))
                self.segment_end.setValue(end)
            self.segment_start.setToolTip(
                f"Next RUN: end {end:.3f} s · aligned IMU duration {self._aligned_duration:.3f} s · "
                "1:1 timing; coverage checked when processing")

    def alignment_for_trial(self, trial_id, video, *, segments=None):
        from cervical_imu_lab.video.trial_alignment import capture_alignment, draft_segment

        # Video may be the first hydrated owner. In that case its bridge supplies
        # the saved Processing draft instead of reading uninitialized controls.
        segment = draft_segment(self.capture_segments() if segments is None else segments, trial_id)
        if segment is None or self._timing_provider is None:
            raise ValueError("Set this trial's Segment start and video source in Processing")
        source, start, legacy = segment
        if Path(source).resolve() != Path(video["path"]).resolve():
            raise ValueError("Video source differs from this trial's Processing alignment")
        raw = self._timing_provider(trial_id)
        return capture_alignment(trial_id, raw["native_time_s"], raw["source_sha256"], start,
                                 video, legacy=legacy.get("legacy_segment"))

    def set_trial(self, trial_id: str) -> None:
        if trial_id != self._trial_id:
            self.clock.pause()
        self._remember_segment()
        self._trial_id = trial_id
        self._switching_segment = True
        try:
            self.set_series(trial_id.split("_", 1)[0])
        finally:
            self._switching_segment = False
        self._load_segment()

    def restore_trial_alignment(self, record):
        """Restore a Video setup clock only into the matching mutable Processing trial."""
        from cervical_imu_lab.video.trial_alignment import validate_alignment

        if self._timing_provider is None:
            raise ValueError("No aligned IMU trial is available for timing restoration")
        trial = record["trial_id"]
        current = self.alignment_for_trial(trial, record["video_source"])
        raw = self._timing_provider(trial)
        validate_alignment(record, trial_id=trial,
                           video_sha256=current["video_source"]["sha256"],
                           native_times=raw["native_time_s"], source_sha256=raw["source_sha256"])
        path = str(Path(record["video_source"]["path"]).resolve()).casefold()
        self._segments.setdefault(trial, {})[path] = {"start_s": record["segment_start_s"]}
        if trial == self._trial_id and path == self._segment_key():
            self._load_segment()
        self.alignmentChanged.emit()

    def capture_segments(self) -> dict:
        self._remember_segment()
        from copy import deepcopy

        return {"schema": 2, "sources": dict(self._video_sources), "segments": {
            trial: {path: deepcopy(bounds) for path, bounds in videos.items()}
            for trial, videos in self._segments.items()
        }}

    def restore_segments(self, payload: dict | None, trial_id: str, *, load_source: bool = True) -> None:
        if payload is None:
            # Legacy controls described only the saved active trial. Do not copy
            # that global segment into every other trial on the experiment video.
            self._segments = {}
            self._trial_id = trial_id
            self._video_sources = (
                {trial_id.split("_", 1)[0]: str(self._video_path)} if self._video_path else {}
            )
            shift = self.offset.value()
            start = max(0.0, self.segment_start.value() + shift)
            end = max(start, self.segment_end.value() + shift)
            with (QSignalBlocker(self.segment_start), QSignalBlocker(self.segment_end),
                  QSignalBlocker(self.offset)):
                self.segment_start.setValue(start)
                self.segment_end.setValue(end)
                self.offset.setValue(0.0)
            self._remember_segment()
            self._segments[self._trial_id][self._segment_key()]["legacy_segment"] = {
                "start_s": start, "end_s": end, "manual_offset_s": shift,
            }
            self._update_aligned_duration()
            self._sync_time(self.clock.time)
            return
        if not isinstance(payload, dict) or payload.get("schema") not in (1, 2):
            raise ValueError("Unsupported Processing video segment settings")
        segments = payload.get("segments", {})
        sources = payload.get("sources", {})
        if not isinstance(segments, dict) or not isinstance(sources, dict):
            raise ValueError("Invalid Processing video segment settings")
        for trial, videos in segments.items():
            if not isinstance(trial, str) or not isinstance(videos, dict):
                raise ValueError("Invalid video segment trial")
            for path, bounds in videos.items():
                if not isinstance(path, str) or not isinstance(bounds, dict):
                    raise ValueError("Invalid video segment bounds")
                start, end = bounds.get("start_s"), bounds.get("end_s", bounds.get("start_s"))
                if (not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                        or not np.isfinite([start, end]).all() or not 0 <= start <= end <= 3600):
                    raise ValueError("Invalid video segment time range")
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in sources.items()):
            raise ValueError("Invalid experiment video sources")
        from cervical_imu_lab.video.trial_alignment import resolve_segment_paths

        resolved = resolve_segment_paths(payload, self.repo_root)
        sources, segments = resolved["sources"], resolved["segments"]
        self._segments = {t: {p: dict(b) for p, b in videos.items()} for t, videos in segments.items()}
        if payload["schema"] == 1:
            self._segments = {t: {p: {"start_s": b["start_s"], "legacy_segment": dict(b)}
                                  for p, b in videos.items()} for t, videos in segments.items()}
        self._video_sources = dict(sources)
        self._trial_id = trial_id
        self._switching_segment = True
        try:
            if load_source:
                self.set_series(trial_id.split("_", 1)[0])
            else:
                source = sources.get(trial_id.split("_", 1)[0])
                self._video_path = Path(source) if source else None
                self._clear_proxy()
                self.source.setText(
                    f"Video source: {self._video_path.name} · unavailable"
                    if self._video_path else "Video source: not linked"
                )
                if self._player is not None:
                    self._player.setSource(QUrl())
        finally:
            self._switching_segment = False
        self._load_segment()

    def set_series(self, series: str) -> None:
        if not series or len(series) < 2 or not series[1].isdigit():
            return
        root = self.repo_root
        experiment_number = series[1]
        video = self._video_sources.get(series)
        video = Path(video) if video else None
        try:
            from cervical_imu_lab.video.io import discover_corpus_videos

            if video is None:
                video = discover_corpus_videos(root).get(f"E{experiment_number}")
        except (ImportError, OSError, TypeError, ValueError):
            pass
        if video is None:
            candidates = (
                root / "measurments" / "video" / "Public" / f"E{experiment_number}.MOV",
                root / "measurments" / "video" / f"E{experiment_number}.MOV",
                root / "measurments" / "video" / f"E{experiment_number}.mp4",
            )
            video = next((candidate for candidate in candidates if candidate.is_file()), None)
        if video is not None and video.exists():
            self.load_video(video)
        elif self._switching_segment:
            self._video_path = video
            self._clear_proxy()
            self.source.setText(
                f"Video source: {video.name} · unavailable" if video else "Video source: not linked"
            )
            if self._player is not None:
                self._player.setSource(QUrl())
    def _clear_proxy(self):
        self._proxy_identity = None
        self.proxy_plot.set_titles(title="Saved video-derived head-to-shoulder 2D proxy", x_label="Video time (s)")
        self._proxy_time = np.array([], dtype=float)
        self._proxy_angle = np.array([], dtype=float)
        self.proxy_plot.clear()

    def _select_proxy(self, video):
        from cervical_imu_lab.video.io import VideoSourceIdentity
        import json

        if not video.is_file():
            self._clear_proxy()
            return
        stat = video.stat()
        identity = (video.resolve(), stat.st_size, stat.st_mtime_ns)
        if identity == getattr(self, "_proxy_identity", None):
            return
        self._clear_proxy()
        for config in (self.repo_root / "app/config", self.repo_root / "local app/config"):
            manifest = config / "trials.json"
            if not manifest.is_file():
                continue
            entries = json.loads(manifest.read_bytes()).get("videos", [])
            digest = VideoSourceIdentity.inspect(video).sha256
            for record in entries:
                proxy = record.get("pose_landmarks", {})
                if (proxy.get("path") and proxy.get("mapped_raw_video_id") == record["video_id"]
                        and digest in (record["source"].get("sha256"), proxy.get("historical_video_sha256"))):
                    curve = self.repo_root / proxy["path"]
                    self.load_proxy(curve)
                    if self._proxy_time.size:
                        self.proxy_plot.set_titles(title=f"{record['video_id']} · Original MP4 head-to-shoulder 2D proxy",
                                                   x_label="Original MP4 time (s)")
                        self._proxy_identity = identity
                    return
        self._proxy_identity = identity

    def load_video(self, path: Path) -> None:
        if not self._switching_segment:
            self._remember_segment()
        changed = self._video_path != Path(path)
        self._video_path = Path(path)
        self._select_proxy(self._video_path)
        if self._trial_id:
            self._video_sources[self._trial_id.split("_", 1)[0]] = str(self._video_path)
        self.source.setText(f"Video source: {self._video_path.name} · manual registration required")
        if self._player is not None and changed:
            self.clock.pause()
            self._priming_video = False
            self._needs_video_frame = True
            self._frame_requested = False
            self._player.setSource(QUrl.fromLocalFile(str(self._video_path)))
            self._player.pause()
        if not self._switching_segment:
            self._load_segment()
            if changed:
                self.alignmentChanged.emit()

    def load_proxy(self, path: Path) -> None:
        time: list[float] = []
        angle: list[float] = []
        try:
            with Path(path).open(newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    time.append(float(row["pts_s"]))
                    angle.append(float(row["head_to_shoulder_deg"]))
        except (OSError, ValueError, KeyError):
            return
        self._show_proxy(time, angle)

    def restore_saved_proxy(self, source, time, angle):
        if (source and self._video_path and Path(source).resolve() == self._video_path.resolve()
                and not self._proxy_time.size and time is not None and angle is not None):
            self._show_proxy(time, angle)

    def _show_proxy(self, time, angle):
        self._proxy_time = np.asarray(time)
        self._proxy_angle = np.asarray(angle)
        self.proxy_plot.set_series(
            (PlotSeries(self._proxy_time, self._proxy_angle, "2D proxy / context", COLORS["purple"]),),
            legend=False,
        )

    def run_context(self) -> dict[str, object]:
        """Return operator context without promoting it to ground truth."""

        return {
            "evidence_level": "context",
            "trial_id": self._trial_id,
            "synchronization": "manual_offset_not_hardware_synchronized",
            "video_path": str(self._video_path) if self._video_path else None,
            "segment_start_s": self.segment_start.value(),
            "segment_end_s": (self.segment_start.value() + self._aligned_duration
                              if self._aligned_duration is not None else None),
            "manual_offset_s": self.offset.value(),
            "follow_measurement_playhead": self.follow.isChecked(),
            "saved_2d_proxy_loaded": bool(self._proxy_time.size),
        }

    def _mapped_time(self, measurement_time: float) -> float:
        return self.segment_start.value() + measurement_time

    def _sync_time(self, measurement_time: float) -> None:
        if not self.follow.isChecked():
            return
        mapped = self._mapped_time(measurement_time)
        self.proxy_plot.set_cursor(mapped)
        if self._player is not None:
            target = max(0, int(round(mapped * 1000.0)))
            self._pending_video_position = target
            if self._aligned_duration is not None and measurement_time >= self._aligned_duration:
                self._player.pause()
            # Paused scrubbing must also seek sub-120 ms changes.
            if abs(self._player.position() - target) > (120 if self.clock.is_playing else 0):
                self._player.setPosition(target)

    def _media_ready(self, status) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        if status not in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
            return
        if self._player is None or self._player.source().isEmpty() or self._priming_video:
            return
        self._sync_time(self.clock.time)
        if self._needs_video_frame and self._frame_requested:
            # Decode on explicit slider interaction only, then pause on the first
            # frame. Opening/restoring a source never starts playback.
            self._priming_video = True
            self._player.setPosition(self._pending_video_position)
            self._player.play()

    def scrub_to(self, measurement_time: float) -> None:
        """An explicit Processing slider gesture may initialize paused decoding."""
        self.clock.pause()
        if self._player is not None:
            self._player.pause()
        self._frame_requested = True
        self._sync_time(measurement_time)
        if self._player is not None and self.follow.isChecked():
            self._media_ready(self._player.mediaStatus())

    def _video_frame_ready(self, frame) -> None:
        if not frame.isValid():
            return
        self._needs_video_frame = False
        if not self._priming_video:
            return
        self._priming_video = False
        if not self.clock.is_playing or not self.follow.isChecked():
            self._player.pause()
            self._player.setPosition(self._pending_video_position)

    def _sync_play_state(self, playing: bool) -> None:
        if self._player is None or not self.follow.isChecked():
            return
        if playing and (self._aligned_duration is None or self.clock.time < self._aligned_duration):
            self._player.play()
        else:
            self._player.pause()

    def _sync_speed(self, speed: float) -> None:
        if self._player is not None:
            self._player.setPlaybackRate(speed)

    def _choose_video(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "Link context video", "", "Video (*.mp4 *.mov *.avi *.mkv)"
        )
        if filename:
            self.load_video(Path(filename))

    def _open_external(self) -> None:
        if self._video_path:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._video_path)))


class AlgorithmLabTab(QWidget):
    previewRequested = Signal()
    commitRequested = Signal()
    cancelRequested = Signal()
    activeTrialChanged = Signal(str)
    parameterValuesChanged = Signal(dict)

    def __init__(
        self,
        specs: tuple[ParameterSpec, ...],
        trials: tuple[TrialRecord, ...],
        clock: PlaybackClock,
        repo_root: Path,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.clock = clock
        self.result: RunResult | None = None
        self._runs: tuple[RunResult, ...] = ()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        top_controls = QHBoxLayout()
        top_controls.addWidget(QLabel("Active trial"))
        self.active_trial = QComboBox()
        for trial in trials:
            self.active_trial.addItem(f"{trial.trial_id} · {trial.direction}", trial.trial_id)
        self.active_trial.currentIndexChanged.connect(self._trial_changed)
        top_controls.addWidget(self.active_trial)
        self.auto_preview = QCheckBox("Live preview")
        self.auto_preview.setToolTip("Preview automatically after parameter changes")
        self.auto_preview.setChecked(True)
        top_controls.addWidget(self.auto_preview)
        top_controls.addStretch(1)
        self.mode_badge = badge("NOT AVAILABLE", "previewBadge")
        top_controls.addWidget(self.mode_badge)
        preview = QPushButton("Preview")
        preview.clicked.connect(self.previewRequested)
        top_controls.addWidget(preview)
        commit = QPushButton("Commit full run")
        commit.setProperty("primary", True)
        commit.clicked.connect(self.commitRequested)
        top_controls.addWidget(commit)
        cancel = QPushButton("Cancel")
        cancel.setProperty("danger", True)
        cancel.clicked.connect(self.cancelRequested)
        top_controls.addWidget(cancel)
        layout.addLayout(top_controls)

        from .processing_estimators import ProcessingEstimatorControls

        self.estimator_controls = ProcessingEstimatorControls()
        self.estimator_controls.setVisible(any(spec.key == "orientation_method" for spec in specs))
        self.estimator_controls.changed.connect(
            lambda: self.parameterValuesChanged.emit(self.parameter_values())
        )
        top_controls.insertWidget(3, self.estimator_controls)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.parameter_panel = ParameterPanel(specs)
        self.parameter_panel.setMinimumWidth(315)
        self.parameter_panel.valuesChanged.connect(self.parameterValuesChanged)
        # The typed legacy parameter is retained for saved compatibility, but
        # new requests select their exact estimators through the multiselect.
        editor = self.parameter_panel._widgets.get("orientation_method")
        if editor is not None:
            editor.hide()
            label = editor.parentWidget().layout().labelForField(editor)
            if label is not None:
                label.hide()
        obsolete = self.parameter_panel._widgets.get("run_smoothing_sweep")
        if obsolete is not None:
            obsolete.parentWidget().hide()
        automatic = self.parameter_panel._widgets.get("static_window_s")
        if automatic is not None:
            automatic.setEnabled(False)
            automatic.parentWidget().hide()  # Calibration is owned by Data, not Processing.
        self.calibration_source = muted_label("Calibration: Data default · automatic 0.5 s window.")
        self.calibration_source.setParent(self.parameter_panel)
        self.calibration_source.hide()
        from .processing_geometry import ProcessingGeometryControls

        self.geometry_controls = ProcessingGeometryControls()
        geometry_group = self.parameter_panel.groups.get("Geometry")
        if geometry_group is not None:
            geometry_group.layout().insertRow(0, self.geometry_controls)
        else:
            self.parameter_panel.presentation_controls.addWidget(self.geometry_controls)
        self.geometry_controls.anchor_editor = self.parameter_panel._widgets.get("geometry_reference")
        uncertainty = self.parameter_panel._widgets.get("compute_uncertainty")
        if uncertainty is not None:
            uncertainty.setChecked(True)
            uncertainty.setEnabled(False)
            uncertainty.parentWidget().layout().setRowVisible(uncertainty, False)
        splitter.addWidget(self.parameter_panel)

        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 0, 0, 0)
        self.center_splitter = QSplitter(Qt.Orientation.Vertical)
        center_split = self.center_splitter
        self.chain_section = CollapsibleCard("Sagittal reconstruction", collapsible=False)
        chain_layout = self.chain_section.content_layout
        self.trial_availability = muted_label("")
        self.trial_availability.hide()
        chain_layout.addWidget(self.trial_availability)
        self.chain_plot = ScientificPlotWidget(
            title="",
            legend_above=True,
            x_label="Posterior (−X) ↔ Anterior (+X) (mm)",
            y_label="Cranial (+Y) distance from fixed S8/C7 origin (mm)",
        )
        chain_layout.addWidget(self.chain_plot, 1)
        center_split.addWidget(self.chain_section)
        self.chain_section.bind_splitter(
            center_split,
            section_index=0,
            expansion_index=1,
        )
        self.signal_section = CollapsibleCard("Synchronized signal and residual traces", collapsible=False)
        signal_layout = self.signal_section.content_layout
        self.signal_plot = ScientificPlotWidget(
            title="",
            legend_above=True,
            x_label="Time (s)",
            y_label="Declared units",
        )
        signal_layout.addWidget(self.signal_plot, 1)
        center_split.addWidget(self.signal_section)
        self.signal_section.bind_splitter(
            center_split,
            section_index=1,
            expansion_index=0,
        )
        center_split.setStretchFactor(0, 3)
        center_split.setStretchFactor(1, 2)
        center_layout.addWidget(center_split, 1)
        self.transport = PlaybackControls(clock)
        center_layout.addWidget(self.transport)
        splitter.addWidget(center)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.video = VideoContextPanel(clock, repo_root)
        self.transport.scrubbed.connect(self.video.scrub_to)
        from PySide6.QtWidgets import QGroupBox

        from .processing_estimators import TrajectoryMultiSelect

        view_group = QGroupBox("View")
        view_group.setStyleSheet(SETUP_GROUP_STYLE)
        self.parameter_panel.groups["View"] = view_group
        self.parameter_panel.groups_layout.insertWidget(1, view_group)
        form = QFormLayout(view_group)
        form.setContentsMargins(10, 4, 10, 10)
        self.trajectories = TrajectoryMultiSelect()
        from .processing_video_overlay import ProcessingVideoOverlay

        self.video_overlay = ProcessingVideoOverlay(self)
        self.trajectories.selectionChanged.connect(self._comparison_changed)
        form.addRow("Trajectories", self.trajectories)
        self.show_sensor_names = QCheckBox("Show sensor names")
        self.show_sensor_names.setToolTip(
            "Label sensors on the first visible trajectory, using the RUN's node order."
        )
        self.show_sensor_names.toggled.connect(lambda _: self._update_frame(self.clock.time))
        form.addRow(self.show_sensor_names)
        # Keep metric updates available internally, but do not display these cards.
        self.metric_peak = MetricCard("Peak external angle", "—", "selected trial")
        self.metric_repeatability = MetricCard("Repeatability RMS", "—", "not accuracy")
        self.metric_constraint = MetricCard("Constraint RMS", "—", "fit and constraint separated")
        self.metric_status = MetricCard("Solver", "—", "convergence required")
        for card in (self.metric_peak, self.metric_repeatability, self.metric_constraint, self.metric_status):
            card.setParent(self)
            card.hide()
        self.warning_text = muted_label("No committed result yet.")
        self.parameter_panel.presentation_notes.addWidget(self.warning_text)
        self.axis_quality = muted_label("Functional axes: Automatic—from each trial. Quality pending.")
        self.parameter_panel.presentation_notes.addWidget(self.axis_quality)
        self.processing_errors = QLabel()
        self.processing_errors.setObjectName("processingErrors")
        self.processing_errors.setWordWrap(True)
        self.processing_errors.setTextFormat(Qt.TextFormat.PlainText)
        self.processing_errors.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.processing_errors.setStyleSheet("color: #B42318;")
        self.processing_errors.hide()
        self.parameter_panel.presentation_notes.addWidget(self.processing_errors)
        right_layout.addWidget(self.video, 1)
        right.setMinimumWidth(310)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        layout.addWidget(splitter, 1)
        clock.timeChanged.connect(self._update_frame)
        if trials:
            self.video.set_trial(trials[0].trial_id)

        from .processing_setup import install
        install(self)

    def parameter_values(self) -> dict[str, float | int | bool | str]:
        values = self.parameter_panel.values()
        if "orientation_method" in values:
            from cervical_imu_lab.services.estimator_branches import BRANCH_METHODS

            values["orientation_method"] = BRANCH_METHODS[self.estimator_controls.primary.currentData()]
        if "run_smoothing_sweep" in values:
            values["run_smoothing_sweep"] = False
        if "static_window_s" in values:
            values["static_window_s"] = 0.5  # Global Data default; explicit per-trial windows override it.
        return values

    def migrate_control_state(self, state: Mapping) -> dict:
        """Translate old A/B presentation choices; never merge or rewrite saved RUNs."""
        state = dict(state)
        removed = ("run_a", "run_b", "show_estimator_overlays")
        legacy = {key: state.pop(key) for key in removed if key in state}
        if legacy and "trajectories" not in state:
            from cervical_imu_lab.services.estimator_branches import primary_branch_id

            primary = primary_branch_id(self.result) if self.result is not None else "causal_vqf"
            choices = set()
            if legacy.get("show_estimator_overlays", {}).get("value", True):
                choices.update(f"branch:{key}:robust" for key in (
                    "causal_vqf", "offline_vqf", "complementary", "gyro_only"))
            for key, default in (("run_a", "__current__"), ("run_b", "__baseline__")):
                selection = legacy.get(key, {}).get("data", default)
                if selection in ("__current__", "__baseline__"):
                    reconstruction = "discrete" if selection == "__baseline__" else "robust"
                    choices.add(f"branch:{primary}:{reconstruction}")
                elif isinstance(selection, str) and selection.startswith("branch:"):
                    choices.add(selection)
                # Historical cross-RUN choices are not trajectories of this RUN.
            state["trajectories"] = {"kind": "combo", "checked": [
                {"text": self.trajectories.itemText(row), "data": self.trajectories.itemData(row),
                 "checked": self.trajectories.itemData(row) in choices}
                for row in range(self.trajectories.count())
            ]}
        return state

    def active_trial_id(self) -> str:
        return str(self.active_trial.currentData())

    def set_calibration_context(self, context: dict) -> None:
        self._data_calibration_context = context
        self._refresh_calibration_source()

    def _refresh_calibration_source(self) -> None:
        trial = self.active_trial_id()
        context = getattr(self, "_data_calibration_context", {})
        mode = context.get("request", "not_requested")
        if mode == "reviewed_window":
            window = context.get("window_s", ())
            window_text = f"{window[0]:g}–{window[1]:g} s" if len(window) == 2 else "invalid bounds"
            basis = "native time" if context.get("time_basis") == "synchronized_native" else "trial time"
            pending = f"Data reviewed window · {window_text} ({basis})"
        elif mode in {"invalid", "rejected"}:
            pending = f"Data calibration {mode} · review in Data before processing"
        else:
            pending = "Data default · automatic 0.5 s window"
        text = f"Next processing: {trial} · {pending}."
        if self.result is not None and self._trial_curve(self.result) is not None:
            evidence = self.result.context.get("trial_processing_evidence", {}).get(trial, {})
            diagnostics = evidence.get("calibration_diagnostics", {})
            window = evidence.get("calibration_window_s", ())
            selection = diagnostics.get("selection_mode", "unknown")
            basis = "trial time"
            if len(window) != 2:
                summary = self.result.diagnostics.get("per_trial_summary", {}).get(trial, {})
                window = summary.get("calibration_window_s", ())
                selection = summary.get("calibration_selection", "unknown")
                basis = "native time"
            if len(window) == 2 and np.isfinite(window).all():
                selection = str(selection).replace("_", " ")
                text += (f"\nDisplayed result: {selection} · {window[0]:.3f}–{window[1]:.3f} s "
                         f"({basis}).")
            else:
                text += "\nDisplayed result: per-trial calibration source not recorded in this older RUN."
            self.calibration_source.setToolTip(
                f"RUN: {self.result.run_id}\nTrial: {trial}\n"
                f"Source SHA-256: {self.result.source_hashes.get(trial, 'not recorded')}"
            )
        else:
            self.calibration_source.setToolTip("")
        self.calibration_source.setText(text)

    def _trial_changed(self, _index: int) -> None:
        trial_id = self.active_trial_id()
        self._refresh_trial_display()
        self.activeTrialChanged.emit(trial_id)
        self.video.set_trial(trial_id)

    def set_active_trial(self, trial_id: str) -> None:
        index = self.active_trial.findData(trial_id)
        if index >= 0:
            self.active_trial.setCurrentIndex(index)

    def set_runs(self, runs: tuple[RunResult, ...]) -> None:
        self._runs = runs
        if self.result is not None:
            self._refresh_trial_display(reset_time=False)

    def set_result(self, result: RunResult) -> None:
        self.video_overlay.reset_result()
        self.result = result
        self.clock.pause()
        from cervical_imu_lab.services.estimator_branches import iter_estimator_branches

        self.trajectories.set_available(iter_estimator_branches(result))
        self._refresh_trial_display()
        self.metric_peak.set_metric(f"{float(result.metrics.get('peak_external_angle_deg', np.nan)):.2f}°")
        self.metric_repeatability.set_metric(
            f"{float(result.metrics.get('repeatability_rms_deg', np.nan)):.2f}°"
        )
        self.metric_constraint.set_metric(f"{float(result.metrics.get('constraint_rms_deg', np.nan)):.3f}°")
        self.metric_status.set_metric(str(result.metrics.get("converged", "unknown")))
        # Presentation-only suppression: retain the original warning in the RUN.
        hidden_warning = (
            "No independent synchronized metric ground truth exists; differences are "
            "within-session repeatability."
        )
        from cervical_imu_lab.services.estimator_branches import BRANCH_LABELS

        failures = result.diagnostics.get("estimator_branches", {}).get("failures", {})
        errors = [f"{BRANCH_LABELS.get(key, key)} failed: {value}" for key, value in failures.items()]
        warnings = [warning for warning in result.warnings
                    if warning != hidden_warning and warning not in errors]
        from cervical_imu_lab.video.draft_predictions import is_draft_run, LABEL

        draft_label = LABEL if is_draft_run(result) else ""
        if draft_label:
            warnings.insert(0, draft_label)
            for trial, geometry in result.context.get("processing_geometry_by_trial", {}).items():
                if geometry.get("metadata", {}).get("yellow_geometry_at_initialization"):
                    warnings.append(f"{trial}: yellow-derived geometry at trial initialization.")
        self.chain_plot.set_titles(title=draft_label)
        self.signal_plot.set_titles(title=draft_label)
        self.warning_text.setText("\n".join(f"• {warning}" for warning in warnings) or "No warnings")
        self.set_processing_error("\n".join(errors))
        quality = result.metrics.get("minimum_functional_axis_explained_variance")
        self.axis_quality.setText(
            "Functional axes: Automatic—from each trial; shared across estimators. "
            + (f"Minimum dominant-axis fraction: {float(quality):.3f}. " if quality is not None else "")
        )

    def set_processing_error(self, message: str, details: str = "") -> None:
        self.processing_errors.setText(message)
        self.processing_errors.setToolTip(details)
        self.processing_errors.setVisible(bool(message))

    def _update_frame(self, time_s: float) -> None:
        if self.result is None:
            self.chain_plot.set_chains([])
            self.trial_availability.setText("Calculate this trial with Preview or Commit full run.")
            self.trial_availability.show()
            return
        phase = (time_s - self.clock.minimum) / max(self.clock.maximum - self.clock.minimum, 1e-9)
        chains = []
        missing = []
        from cervical_imu_lab.services.estimator_overlays import BRANCH_COLORS

        for selection in self.trajectories.checked_data():
            points, description = self._selected_chain(selection, phase)
            if selection == "video:shared:tracked":
                if points is not None and np.isfinite(points).all(axis=1).any():
                    names = (self.video_overlay.sensor_ids
                             if self.show_sensor_names.isChecked() and not chains else ())
                    chains.append(ChainSeries(points, description, "#a34ac5", sensor_names=names))
                else:
                    missing.append(f"{description} — not available at this time")
                continue
            _, key, reconstruction = selection.split(":")
            color = BRANCH_COLORS.get(key, COLORS["teal"])
            style = "dash" if reconstruction == "discrete" else "solid"
            if points is not None and np.all(np.isfinite(points)):
                source, _, _ = self._chain_source(selection)
                sensor_ids = source.diagnostics.get("per_trial_sensor_ids", {}).get(self.active_trial_id())
                if sensor_ids is None:
                    sensor_ids = source.diagnostics.get("sensor_ids", ())
                names = tuple(sensor_ids) if self.show_sensor_names.isChecked() and not chains else ()
                chains.append(ChainSeries(points, description, color, style=style, sensor_names=names))
            else:
                missing.append(f"{description} — not available")
        self.chain_plot.set_chains(chains)
        self.signal_plot.set_cursor(time_s if chains else None)
        self.trial_availability.setText(
            f"{self.active_trial_id()}: " + "; ".join(missing)
            + (". Calculate this trial with Preview or Commit full run." if not chains else "")
        )
        self.trial_availability.setVisible(bool(missing))

    def _trial_curve(
        self, result: RunResult, *, discrete: bool = False,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Read this trial only; never substitute the RUN's original active trial."""
        trial = self.active_trial_id()
        key = "trial_native_baseline_positions_mm" if discrete else "trial_native_positions_mm"
        values = result.arrays.get(f"{key}::{trial}")
        time = result.arrays.get(f"trial_native_time::{trial}")
        if values is None or time is None:
            if str(result.diagnostics.get("active_trial", "")) != trial:
                return None
            values = result.arrays.get("baseline_positions_mm") if discrete else result.positions
            time = result.time_s
        if values is None:
            return None
        time = np.asarray(time, dtype=float)
        values = np.asarray(values, dtype=float)
        if (
            time.ndim != 1 or time.size == 0 or values.ndim != 3 or values.shape[-1] < 2
            or len(values) != time.size or not np.all(np.isfinite(time))
            or np.any(np.diff(time) <= 0)
        ):
            return None
        return time, self._base_anchored_positions(result, values)

    @staticmethod
    def _curve_frame(curve: tuple[np.ndarray, np.ndarray], phase: float) -> np.ndarray:
        time, values = curve
        target = time[0] + np.clip(phase, 0.0, 1.0) * (time[-1] - time[0])
        index = min(int(np.searchsorted(time, target, side="left")), len(time) - 1)
        return values[index]

    def _refresh_trial_display(self, *, reset_time: bool = True) -> bool:
        """Switch the view without recomputing or modifying immutable results."""
        self.clock.pause()
        self.video_overlay.refresh()
        self.geometry_controls.set_result(self.result)
        curve = self._trial_curve(self.result) if self.result is not None else None
        if curve is None and self.result is not None:
            from cervical_imu_lab.services.estimator_branches import iter_estimator_branches

            for branch in iter_estimator_branches(self.result).values():
                curve = self._trial_curve(branch)
                if curve is not None:
                    break
        available = curve is not None
        self.mode_badge.setText(
            "NOT AVAILABLE" if not available else
            "PREVIEW" if self.result.mode is RunMode.PREVIEW else "COMMITTED RUN"
        )
        self.mode_badge.setObjectName(
            "committedBadge" if available and self.result.mode is RunMode.COMMITTED else "previewBadge"
        )
        self.mode_badge.show()
        self.mode_badge.style().unpolish(self.mode_badge)
        self.mode_badge.style().polish(self.mode_badge)
        self._refresh_calibration_source()
        if curve is not None:
            self.clock.set_range(float(curve[0][0]), float(curve[0][-1]))
        else:
            self.clock.set_range(0, 0)
        if reset_time:
            self.clock.seek(self.clock.minimum)
        traces = []
        result = self.result
        trial = self.active_trial_id()
        prefix = f"trial_native_signal::{trial}::"
        saved_signals = {key[len(prefix):]: value for key, value in result.arrays.items()
                         if key.startswith(prefix)} if result is not None else {}
        if saved_signals:
            time = result.arrays.get(f"trial_native_time::{trial}")
            traces = [PlotSeries(time, values, name, PLOT_COLORS[index % len(PLOT_COLORS)])
                      for index, (name, values) in enumerate(saved_signals.items())
                      if time is not None and len(time) == len(values)]
        elif result is not None and str(result.diagnostics.get("active_trial", "")) == trial:
            traces = [
                PlotSeries(result.time_s, np.asarray(values), name, PLOT_COLORS[index % len(PLOT_COLORS)])
                for index, (name, values) in enumerate(result.signal_series.items())
            ]
        elif result is not None:
            time = result.arrays.get(f"trial_native_time::{trial}")
            angle = result.arrays.get(f"trial_native_external_angle::{trial}")
            if time is not None and angle is not None and len(time) == len(angle):
                traces.append(PlotSeries(time, angle, f"{trial} external angle (deg)", COLORS["blue"]))
        self.signal_plot.set_series(traces)
        self.signal_plot.set_cursor(None)
        self._refresh_chain_view_range()
        self._update_frame(self.clock.time)
        return curve is not None

    def _selected_chain(self, selection: str, phase: float) -> tuple[np.ndarray | None, str]:
        if selection == "video:shared:tracked":
            return self.video_overlay.frame(self.clock.time), "Video mapped trajectory"
        source, discrete, description = self._chain_source(selection)
        curve = self._trial_curve(source, discrete=discrete) if source is not None else None
        return (self._curve_frame(curve, phase) if curve is not None else None), description

    def _selected_chain_sequence(self, selection: str) -> tuple[np.ndarray | None, str]:
        if selection == "video:shared:tracked":
            curve = self.video_overlay.curve
            return (None if curve is None else curve[1]), "Video mapped trajectory"
        source, discrete, description = self._chain_source(selection)
        curve = self._trial_curve(source, discrete=discrete) if source is not None else None
        return (curve[1] if curve is not None else None), description

    def _chain_source(self, selection: str) -> tuple[RunResult | None, bool, str]:
        if self.result is None:
            return None, False, "no result"
        if selection.startswith("branch:"):
            from cervical_imu_lab.services.estimator_branches import BRANCH_LABELS, branch_result

            _, key, reconstruction = selection.split(":")
            try:
                branch = branch_result(self.result, key)
            except ValueError:
                return None, False, "estimator branch"
            name = "Discrete baseline" if reconstruction == "discrete" else "Robust spatial"
            return branch, reconstruction == "discrete", f"{BRANCH_LABELS.get(key, key)} · {name}"
        return None, False, "unavailable trajectory"

    def _refresh_chain_view_range(self) -> None:
        sequences = []
        for selection in self.trajectories.checked_data():
            values, _description = self._selected_chain_sequence(selection)
            if values is not None:
                sequences.append(np.asarray(values, dtype=float))
        if not sequences:
            self.chain_plot.clear_chain_view_range()
            return
        coordinates = np.concatenate([values[..., :2].reshape(-1, 2) for values in sequences], axis=0)
        coordinates = coordinates[np.all(np.isfinite(coordinates), axis=1)]
        if coordinates.size == 0:
            self.chain_plot.clear_chain_view_range()
            return
        lower = np.minimum(np.min(coordinates, axis=0), 0.0)
        upper = np.maximum(np.max(coordinates, axis=0), 0.0)
        largest_span = max(float(np.max(upper - lower)), 1.0)
        margin = max(2.0, 0.06 * largest_span)
        self.chain_plot.set_chain_view_range(
            (float(lower[0] - margin), float(upper[0] + margin)),
            (float(lower[1] - margin), float(upper[1] + margin)),
        )

    @staticmethod
    def _base_anchored_positions(result: RunResult, values: np.ndarray) -> np.ndarray:
        positions = np.asarray(values, dtype=float)
        if positions.ndim != 3 or positions.shape[2] < 2:
            raise ValueError("chain positions must have shape (time, sensor, coordinate)")
        origin = result.diagnostics.get("playback_origin")
        base_index = 0
        if isinstance(origin, Mapping) and "sensor_index" in origin:
            base_index = int(origin["sensor_index"])
        else:
            sensor_ids = result.diagnostics.get("sensor_ids")
            if isinstance(sensor_ids, (tuple, list)) and "S8" in sensor_ids:
                base_index = sensor_ids.index("S8")
        if not 0 <= base_index < positions.shape[1]:
            raise IndexError("playback origin sensor index is outside the chain")
        anchored = positions - positions[:, base_index : base_index + 1]
        valid = np.all(np.isfinite(positions), axis=(1, 2))
        anchored[valid, base_index] = 0.0
        return anchored

    @staticmethod
    def _phase_index(result: RunResult, phase: float) -> int:
        return min(max(round(phase * (result.time_s.size - 1)), 0), result.time_s.size - 1)

    def _comparison_changed(self, _index: int = 0) -> None:
        self._refresh_trial_display(reset_time=False)


class OverlayTab(QWidget):
    def __init__(self, trials: tuple[TrialRecord, ...], clock: PlaybackClock, parent=None) -> None:
        super().__init__(parent)
        self.clock = clock
        self._trials = {trial.trial_id: trial for trial in trials}
        self.result: RunResult | None = None
        self._analysis_cohort_ids: tuple[str, ...] | None = None
        self._visible_trial_ids: tuple[str, ...] | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        controls, controls_layout = make_card()
        heading = QHBoxLayout()
        heading.addWidget(section_label("All-experiment overlay"))
        heading.addStretch(1)
        heading.addWidget(badge("INDIVIDUAL TRIALS REMAIN VISIBLE", "frameBadge"))
        controls_layout.addLayout(heading)
        row = QHBoxLayout()
        row.addWidget(QLabel("Series"))
        self.series_filter = QComboBox()
        self.series_filter.addItems(("All", "E1", "E2", "E3"))
        self.series_filter.currentTextChanged.connect(self._replot)
        row.addWidget(self.series_filter)
        row.addWidget(QLabel("Direction"))
        self.direction_filter = QComboBox()
        self.direction_filter.addItems(("All", "E-to-F", "F-to-E"))
        self.direction_filter.currentTextChanged.connect(self._replot)
        row.addWidget(self.direction_filter)
        row.addWidget(QLabel("Alignment"))
        self.alignment = QComboBox()
        self.alignment.addItems(
            ("Absolute time", "Event-locked linear phase", "DTW / time-warped (exploratory)")
        )
        if isinstance(self.alignment.model(), QStandardItemModel):
            self.alignment.model().item(2).setEnabled(False)
            self.alignment.model().item(2).setToolTip("No DTW adapter is implemented")
        self.alignment.setCurrentText("Event-locked linear phase")
        self.alignment.currentTextChanged.connect(self._alignment_changed)
        row.addWidget(self.alignment)
        self.show_median = QCheckBox("Robust median")
        self.show_median.setChecked(True)
        self.show_median.toggled.connect(self._replot)
        row.addWidget(self.show_median)
        self.show_individual = QCheckBox("Individual traces")
        self.show_individual.setChecked(True)
        self.show_individual.toggled.connect(self._replot)
        row.addWidget(self.show_individual)
        row.addStretch(1)
        controls_layout.addLayout(row)
        self.alignment_note = muted_label(
            "Direction-aware linear phase preserves event order. "
            "DTW is unavailable; no alignment adapter exists."
        )
        controls_layout.addWidget(self.alignment_note)
        layout.addWidget(controls)

        body = QSplitter(Qt.Orientation.Horizontal)
        plot_card, plot_layout = make_card()
        self.plot = ScientificPlotWidget(
            title="External-angle overlay · no result",
            x_label="Normalized phase (%)",
            y_label="Signed external-angle change (deg; CCW +)",
        )
        plot_layout.addWidget(self.plot, 1)
        plot_layout.addWidget(PlaybackControls(clock))
        body.addWidget(plot_card)
        side, side_layout = make_card()
        side_layout.addWidget(section_label("Overlay interpretation"))
        self.n_card = MetricCard("Visible trials", "0", "after filters")
        self.dispersion_card = MetricCard("Median dispersion", "—", "descriptive only")
        self.direction_card = MetricCard("Direction split", "—", "never merged silently")
        side_layout.addWidget(self.n_card)
        side_layout.addWidget(self.dispersion_card)
        side_layout.addWidget(self.direction_card)
        side_layout.addWidget(
            muted_label(
                "Trial order may reveal learning, fatigue, attachment creep, or sensor drift. "
                "Those mechanisms are not interchangeable and require protocol metadata."
            )
        )
        side_layout.addStretch(1)
        side.setMaximumWidth(310)
        body.addWidget(side)
        body.setStretchFactor(0, 1)
        content = QSplitter(Qt.Orientation.Vertical)
        content.addWidget(body)

        distributions, distributions_layout = make_card()
        self.distributions_panel = distributions
        distributions_heading = QHBoxLayout()
        distributions_heading.addWidget(section_label("Trial endpoint distributions"))
        distributions_heading.addStretch(1)
        distributions_heading.addWidget(badge("ONE DOT = ONE TRIAL", "frameBadge"))
        distributions_layout.addLayout(distributions_heading)

        self.distribution_tabs = QTabWidget()
        angle_page = QWidget()
        angle_layout = QVBoxLayout(angle_page)
        angle_layout.setContentsMargins(0, 4, 0, 0)
        self.endpoint_boxplots = EndpointBoxPlotWidget(minimum_height=245)
        angle_layout.addWidget(self.endpoint_boxplots, 1)
        self.endpoint_boxplot_note = muted_label(
            "No result. Boxes use the direction-normalized endpoint angle; trace filters above "
            "do not alter these all-result distributions."
        )
        angle_layout.addWidget(self.endpoint_boxplot_note)
        self.distribution_tabs.addTab(angle_page, "External angle")

        displacement_page = QWidget()
        displacement_layout = QVBoxLayout(displacement_page)
        displacement_layout.setContentsMargins(0, 4, 0, 0)
        self.sensor_displacement_boxplots = SensorDisplacementBoxPlotWidget(minimum_height=245)
        displacement_layout.addWidget(self.sensor_displacement_boxplots, 1)
        self.sensor_displacement_boxplot_note = muted_label(
            "No result. Each box will contain one endpoint-to-endpoint resultant displacement "
            "per trial for the labelled sensor."
        )
        displacement_layout.addWidget(self.sensor_displacement_boxplot_note)
        self.distribution_tabs.addTab(displacement_page, "Sensor displacement")

        distributions_layout.addWidget(self.distribution_tabs, 1)
        distributions.setMinimumHeight(325)
        content.addWidget(distributions)
        content.setStretchFactor(0, 3)
        content.setStretchFactor(1, 2)
        content.setSizes((430, 320))
        layout.addWidget(content, 1)

    def set_result(self, result: RunResult) -> None:
        self.result = result
        self.set_distribution_result(result)
        self._replot()

    def set_analysis_selection(self, cohort_ids, visible_ids) -> None:
        self._analysis_cohort_ids = tuple(cohort_ids)
        self._visible_trial_ids = tuple(visible_ids)
        self._replot()

    def set_distribution_result(self, result: RunResult) -> None:
        """Bind the explicit distribution scope without changing trace source."""
        observations = endpoint_observations(result, self._trials)
        self.endpoint_boxplots.set_observations(observations)
        flexion_count = sum(observation.movement == "flexion" for observation in observations)
        extension_count = sum(observation.movement == "extension" for observation in observations)
        fallback_count = sum(observation.value_source != "per_trial_summary" for observation in observations)
        source_note = (
            f" · {fallback_count} endpoint(s) recovered from normalized traces" if fallback_count else ""
        )
        self.endpoint_boxplot_note.setText(
            f"Current result: {len(observations)} trial observations "
            f"({flexion_count} flexion, {extension_count} extension){source_note}. "
            "Box = IQR, centre line = median, whiskers = 1.5×IQR; every trial is overlaid. "
            "Trace filters above do not alter these panels."
        )
        displacement_observations = sensor_displacement_observations(result, self._trials)
        self.sensor_displacement_boxplots.set_observations(displacement_observations)
        displacement_flexion_trials = {
            observation.trial_id
            for observation in displacement_observations
            if observation.movement == "flexion"
        }
        displacement_extension_trials = {
            observation.trial_id
            for observation in displacement_observations
            if observation.movement == "extension"
        }
        if displacement_observations:
            self.sensor_displacement_boxplot_note.setText(
                "Resultant 2D displacement = ‖sensor centre at last synchronized sample − first "
                f"sample‖: {len(displacement_flexion_trials)} flexion trials and "
                f"{len(displacement_extension_trials)} extension trials. S8/C7 is exactly 0 mm "
                "because it defines the body-relative origin; this is not measured world immobility."
            )
        else:
            self.sensor_displacement_boxplot_note.setText(
                "This result does not contain per-trial sensor displacement diagnostics. "
                "Recompute it with the current algorithm version."
            )

    def _alignment_changed(self, text: str) -> None:
        if text.startswith("DTW"):
            self.alignment_note.setText(
                "DTW unavailable: no alignment adapter is implemented. No substitute curve is drawn."
            )
            self.alignment_note.setStyleSheet(f"color:{COLORS['orange']};")
        elif text == "Absolute time":
            self.alignment_note.setText(
                "Each trace uses its own trial-relative IMU time. Starts are not hardware "
                "event-synchronized; "
                "the median is pointwise only where a trial has data."
            )
            self.alignment_note.setStyleSheet("")
        else:
            self.alignment_note.setText(
                "Direction-aware linear phase maps every trace from extension to flexion "
                "without nonlinear warping."
            )
            self.alignment_note.setStyleSheet("")
        self._replot()

    def _selected_items(self) -> list[tuple[str, np.ndarray]]:
        if self.result is None:
            return []
        output: list[tuple[str, np.ndarray]] = []
        for trial_id, values in self.result.trial_series.items():
            trial = self._trials.get(trial_id)
            if trial is None:
                continue
            if self._analysis_cohort_ids is not None:
                if trial_id in self._analysis_cohort_ids:
                    output.append((trial_id, np.asarray(values)))
                continue
            if self.series_filter.currentText() != "All" and trial.series != self.series_filter.currentText():
                continue
            if (
                self.direction_filter.currentText() != "All"
                and trial.direction != self.direction_filter.currentText()
            ):
                continue
            output.append((trial_id, np.asarray(values)))
        return output

    def _replot(self, *_args) -> None:
        items = self._selected_items()
        if self.result is None or not items:
            self.plot.clear()
            self.n_card.set_metric("0")
            return
        if self.alignment.currentText().startswith("DTW"):
            self.plot.clear()
            return
        visible_items = [
            (name, values)
            for name, values in items
            if (self._visible_trial_ids is None or name in self._visible_trial_ids)
            and (
                self.series_filter.currentText() == "All"
                or self._trials[name].series == self.series_filter.currentText()
            )
            and (
                self.direction_filter.currentText() == "All"
                or self._trials[name].direction == self.direction_filter.currentText()
            )
        ]
        use_time = self.alignment.currentText() == "Absolute time"
        if use_time and any(
            self.result.arrays.get(f"trial_native_time::{name}") is None
            or self.result.arrays.get(f"trial_native_external_angle::{name}") is None
            for name, _values in items
        ):
            self.plot.clear()
            self.alignment_note.setText(
                "Native trial-relative time unavailable for this cohort; no phase-as-seconds fallback."
            )
            return
        phase_x = 100.0 * np.asarray(
            self.result.arrays.get(
                "phase_fraction",
                np.linspace(0.0, 1.0, self.result.time_s.size),
            )
        )
        series: list[PlotSeries] = []
        if self.show_individual.isChecked():
            for name, values in visible_items:
                trial = self._trials[name]
                result_summary = self.result.diagnostics.get("per_trial_summary", {})
                trial_summary = result_summary.get(name, {}) if isinstance(result_summary, Mapping) else {}
                inconsistent = trial_summary.get("gross_direction_sign_consistent") is False
                color = (
                    COLORS["red"]
                    if inconsistent
                    else {"E1": COLORS["blue"], "E2": COLORS["orange"], "E3": COLORS["purple"]}.get(
                        trial.series, COLORS["muted"]
                    )
                )
                native_time = self.result.arrays.get(f"trial_native_time::{name}")
                native_values = self.result.arrays.get(f"trial_native_external_angle::{name}")
                if use_time and native_time is not None and native_values is not None:
                    x_values = np.asarray(native_time)
                    y_values = np.asarray(native_values)
                else:
                    x_values = phase_x
                    y_values = values
                series.append(
                    PlotSeries(
                        x_values,
                        y_values,
                        name,
                        color,
                        width=1.35 if inconsistent else 0.9,
                        alpha=0.8 if inconsistent else 0.3,
                        style="dash" if trial.direction == "F-to-E" else "solid",
                    )
                )
        stack = np.stack([values for _name, values in items], axis=0)
        if self.show_median.isChecked():
            if use_time:
                native = [
                    (
                        self.result.arrays.get(f"trial_native_time::{name}"),
                        self.result.arrays.get(f"trial_native_external_angle::{name}"),
                    )
                    for name, _values in items
                ]
                if all(time is not None and values is not None for time, values in native):
                    stop = max(float(np.asarray(time)[-1]) for time, _values in native)
                    common_time = np.linspace(0.0, stop, self.result.time_s.size)
                    aligned = np.stack(
                        [
                            np.interp(
                                common_time,
                                np.asarray(time),
                                np.asarray(values),
                                left=np.nan,
                                right=np.nan,
                            )
                            for time, values in native
                        ]
                    )
                    with np.errstate(invalid="ignore"):
                        median_values = np.nanmedian(aligned, axis=0)
                    series.append(
                        PlotSeries(
                            common_time,
                            median_values,
                            "pointwise median where observed",
                            COLORS["teal"],
                            width=2.7,
                        )
                    )
            else:
                series.append(
                    PlotSeries(
                        phase_x,
                        np.median(stack, axis=0),
                        "robust median",
                        COLORS["teal"],
                        width=2.7,
                    )
                )
        self.plot.set_titles(
            title=(
                f"External-angle overlay · cohort n={len(items)} · visible n={len(visible_items)} · "
                f"{self.alignment.currentText()}"
            ),
            x_label="Time (s)" if use_time else "Normalized phase (%)",
            y_label=f"Signed external-angle change ({self.result.angle_unit}; CCW +)",
        )
        self.plot.set_series(series, legend=len(series) <= 12)
        self.n_card.set_metric(str(len(visible_items)), f"cohort n={len(items)} · visible filters only")
        dispersion = float(np.median(np.std(stack, axis=0, ddof=1))) if stack.shape[0] > 1 else 0.0
        self.dispersion_card.set_metric(
            f"{dispersion:.2f}°", "pooled descriptive SD; use Repeatability for strata"
        )
        n_e = sum(self._trials[name].direction == "E-to-F" for name, _values in items)
        self.direction_card.set_metric(f"{n_e} / {len(items) - n_e}", "E-to-F / F-to-E")


class DifferencesTab(QWidget):
    def __init__(self, trials: tuple[TrialRecord, ...], parent=None) -> None:
        super().__init__(parent)
        self.result: RunResult | None = None
        self._visible_trial_ids: tuple[str, ...] | None = None
        self._trials = {trial.trial_id: trial for trial in trials}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        header, header_layout = make_card()
        title = QHBoxLayout()
        title.addWidget(section_label("Differences, repeatability, and validation"))
        title.addStretch(1)
        self.boundary = badge("NO GROUND TRUTH · NOT ACCURACY", "evidenceBadge")
        title.addWidget(self.boundary)
        header_layout.addLayout(title)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Analysis mode"))
        self.mode = QComboBox()
        self.mode.addItems(("Within-session repeatability", "Reference accuracy"))
        model = self.mode.model()
        if isinstance(model, QStandardItemModel):
            model.item(1).setEnabled(False)
            model.item(1).setToolTip("Requires synchronized calibrated reference data")
        controls.addWidget(self.mode)
        controls.addWidget(QLabel("Metric"))
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(
            ("Leave-one-out signed difference", "RMS difference by trial", "Pairwise RMS profiles")
        )
        self.metric_combo.currentTextChanged.connect(self._replot)
        controls.addWidget(self.metric_combo)
        self.pairwise_policy = QComboBox()
        self.pairwise_policy.addItem("Within-series/direction pairs", "within_stratum")
        self.pairwise_policy.addItem("Cross-group diagnostic pairs (legacy)", "cross_group")
        self.pairwise_policy.currentIndexChanged.connect(self._replot)
        controls.addWidget(self.pairwise_policy)
        controls.addWidget(QLabel("Series"))
        self.series_filter = QComboBox()
        self.series_filter.addItems(("All", "E1", "E2", "E3"))
        self.series_filter.currentTextChanged.connect(self._replot)
        controls.addWidget(self.series_filter)
        controls.addWidget(QLabel("Direction"))
        self.direction_filter = QComboBox()
        self.direction_filter.addItems(("All", "E-to-F", "F-to-E"))
        self.direction_filter.currentTextChanged.connect(self._replot)
        controls.addWidget(self.direction_filter)
        controls.addStretch(1)
        header_layout.addLayout(controls)
        header_layout.addWidget(
            muted_label(
                "Trial-to-trial variation combines measurement, attachment, algorithm, "
                "synchronization, and real motor variability. "
                "It becomes accuracy only when paired reference truth is available."
            )
        )
        layout.addWidget(header)

        summaries = QHBoxLayout()
        self.rms = MetricCard("LOO RMS", "—", "leave-one-trial-out template")
        self.max_diff = MetricCard("95th percentile |Δ|", "—", "descriptive distribution")
        self.n_trials = MetricCard("Trials", "0", "resampling unit = trial")
        self.inference = MetricCard("Population inference", "Disabled", "one participant / session")
        for card in (self.rms, self.max_diff, self.n_trials, self.inference):
            summaries.addWidget(card, 1)
        layout.addLayout(summaries)
        plot_card, plot_layout = make_card()
        self.plot = ScientificPlotWidget(
            title="Repeatability differences · no result",
            x_label="Normalized phase (%)",
            y_label="Signed external-angle difference (deg; CCW +)",
        )
        plot_layout.addWidget(self.plot, 1)
        self.pairwise_table = QTableWidget()
        self.pairwise_table.setObjectName("analysisPairwiseMatrix")
        self.pairwise_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.pairwise_table.setMinimumHeight(140)
        self.pairwise_table.hide()
        plot_layout.addWidget(self.pairwise_table, 1)
        footer = QLabel(
            "Legacy UI v1: within-series/direction median peers; nonfinite samples propagate, "
            "not finite-pair deletion. Population ICC/accuracy are unavailable. The separate "
            "scientific catalogue retains assumption-limited spatial-profile ICC. "
            "Correlation describes shape, not agreement."
        )
        footer.setWordWrap(True)
        footer.setStyleSheet(f"background:{COLORS['soft_blue']};color:#1E3A8A;padding:8px;border-radius:5px;")
        plot_layout.addWidget(footer)
        layout.addWidget(plot_card, 1)

    def set_result(self, result: RunResult) -> None:
        self.result = result
        model = self.mode.model()
        if isinstance(model, QStandardItemModel):
            model.item(1).setEnabled(False)
            model.item(1).setToolTip("No reference-accuracy calculation adapter is implemented")
        self._replot()

    def set_visible_trials(self, trial_ids) -> None:
        """Visibility affects trace artists only; LOO peers remain the cohort."""
        self._visible_trial_ids = tuple(trial_ids)
        self._replot()

    def _loo_differences(self) -> tuple[tuple[str, ...], np.ndarray]:
        if self.result is None or not self.result.trial_series:
            return (), np.empty((0, 0))
        selected_names = tuple(
            name
            for name in self.result.trial_series
            if name in self._trials
            and (
                self.series_filter.currentText() == "All"
                or self._trials[name].series == self.series_filter.currentText()
            )
            and (
                self.direction_filter.currentText() == "All"
                or self._trials[name].direction == self.direction_filter.currentText()
            )
        )
        if not selected_names:
            return (), np.empty((0, 0))
        groups: dict[tuple[str, str], list[str]] = {}
        for name in selected_names:
            trial = self._trials[name]
            groups.setdefault((trial.series, trial.direction), []).append(name)
        names = tuple(
            name
            for name in selected_names
            if len(groups[(self._trials[name].series, self._trials[name].direction)]) >= 2
        )
        if not names:
            return (), np.empty((0, 0))
        values = np.stack([self.result.trial_series[name] for name in names], axis=0)
        differences = np.empty_like(values, dtype=float)
        for index, name in enumerate(names):
            trial = self._trials[name]
            peers = [
                self.result.trial_series[peer]
                for peer in groups[(trial.series, trial.direction)]
                if peer != name
            ]
            differences[index] = values[index] - np.median(peers, axis=0)
        return names, differences

    def _replot(self, *_args) -> None:
        names, differences = self._loo_differences()
        self.pairwise_table.setVisible(self.metric_combo.currentText() == "Pairwise RMS profiles")
        self.pairwise_table.clear()
        self.pairwise_table.setRowCount(0)
        self.pairwise_table.setColumnCount(0)
        if self.result is None or differences.size == 0:
            self.plot.clear()
            self.rms.set_metric("—")
            self.max_diff.set_metric("—")
            self.n_trials.set_metric("0", "no eligible replicated strata")
            return
        phase = np.linspace(0.0, 100.0, differences.shape[1])
        metric = self.metric_combo.currentText()
        series: list[PlotSeries] = []
        if metric == "Leave-one-out signed difference":
            for index, name in enumerate(names):
                if self._visible_trial_ids is not None and name not in self._visible_trial_ids:
                    continue
                series.append(
                    PlotSeries(
                        phase,
                        differences[index],
                        name,
                        PLOT_COLORS[index % len(PLOT_COLORS)],
                        width=0.9,
                        alpha=0.45,
                    )
                )
            series.append(
                PlotSeries(
                    phase, np.median(differences, axis=0), "median signed Δ", COLORS["teal"], width=2.5
                )
            )
            self.plot.set_titles(
                title="Within-series/direction leave-one-trial-out signed differences",
                x_label="Normalized phase (%)",
                y_label="Δ signed external angle (deg; CCW +)",
            )
        elif metric == "RMS difference by trial":
            rms = np.sqrt(np.mean(differences**2, axis=1))
            if self._visible_trial_ids is not None:
                rms = np.where([name in self._visible_trial_ids for name in names], rms, np.nan)
            x = np.arange(1, len(names) + 1)
            series.append(PlotSeries(x, rms, "trial RMS", COLORS["blue"], width=1.5, symbol="o"))
            self.plot.set_titles(
                title="RMS difference by trial", x_label="Trial index", y_label="RMS Δ (deg)"
            )
        else:
            values = np.stack([self.result.trial_series[name] for name in names], axis=0)
            pairwise = np.sqrt(np.mean((values[:, None, :] - values[None, :, :]) ** 2, axis=2))
            if self.pairwise_policy.currentData() == "within_stratum":
                for row, first in enumerate(names):
                    for column, second in enumerate(names):
                        a, b = self._trials[first], self._trials[second]
                        if (a.series, a.direction) != (b.series, b.direction):
                            pairwise[row, column] = np.nan
            self.pairwise_table.setRowCount(len(names))
            self.pairwise_table.setColumnCount(len(names))
            self.pairwise_table.setHorizontalHeaderLabels(names)
            self.pairwise_table.setVerticalHeaderLabels(names)
            for row in range(len(names)):
                self.pairwise_table.setRowHidden(
                    row,
                    self._visible_trial_ids is not None and names[row] not in self._visible_trial_ids,
                )
                for column in range(len(names)):
                    value = pairwise[row, column]
                    self.pairwise_table.setItem(
                        row,
                        column,
                        QTableWidgetItem(
                            f"{value:.4f}°" if np.isfinite(value) else "N/A",
                        ),
                    )
            x = np.arange(1, len(names) + 1)
            for index, name in enumerate(names):
                if self._visible_trial_ids is not None and name not in self._visible_trial_ids:
                    continue
                series.append(
                    PlotSeries(x, pairwise[index], name, PLOT_COLORS[index % len(PLOT_COLORS)], width=0.8)
                )
            self.plot.set_titles(
                title=f"Pairwise RMS profiles · {self.pairwise_policy.currentText()}",
                x_label="Comparison trial index",
                y_label="Pairwise RMS (deg)",
            )
        self.plot.set_series(series, legend=len(series) <= 12)
        flat_abs = np.abs(differences).ravel()
        self.rms.set_metric(f"{np.sqrt(np.mean(differences**2)):.2f}°")
        self.max_diff.set_metric(f"{np.percentile(flat_abs, 95):.2f}°")
        self.n_trials.set_metric(str(len(names)), "same participant/session")


class RunsTab(QWidget):
    exportRequested = Signal(str)
    comparisonChanged = Signal(str, str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.run_model = RunTableModel(self)
        self._runs: tuple[RunResult, ...] = ()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left, left_layout = make_card()
        head = QHBoxLayout()
        head.addWidget(section_label("Immutable committed runs"))
        head.addStretch(1)
        left_layout.addLayout(head)
        self.table = QTableView()
        self.table.setModel(self.run_model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.selectionModel().currentRowChanged.connect(self._selected_run_changed)
        left_layout.addWidget(self.table, 1)
        self.comparison_panel = QWidget()
        compare = QHBoxLayout(self.comparison_panel)
        compare.addWidget(QLabel("Run A"))
        self.run_a = RunSelector()
        self.run_a.currentIndexChanged.connect(self._emit_compare)
        compare.addWidget(self.run_a)
        compare.addWidget(QLabel("Run B"))
        self.run_b = RunSelector()
        self.run_b.currentIndexChanged.connect(self._emit_compare)
        compare.addWidget(self.run_b)
        left_layout.addWidget(self.comparison_panel)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        sensitivity, sensitivity_layout = make_card()
        self.sensitivity_panel = sensitivity
        sensitivity_layout.addWidget(section_label("Sensitivity and adjustment evidence"))
        self.sensitivity_source = RunSelector()
        self.sensitivity_source.setObjectName("smoothingSensitivitySource")
        self.sensitivity_source.addItem("Historical saved runs · potentially confounded", "__historical__")
        self.sensitivity_source.currentIndexChanged.connect(self._plot_sensitivity)
        sensitivity_layout.addWidget(self.sensitivity_source)
        self.sensitivity_plot = ScientificPlotWidget(
            title="Committed-run sensitivity · no runs",
            x_label="Spatial smoothness",
            y_label="Repeatability / constraint RMS",
        )
        sensitivity_layout.addWidget(self.sensitivity_plot, 1)
        sensitivity_layout.addWidget(
            muted_label(
                "Candidate promotion remains a human decision. Holdout data are never used for "
                "continued tuning."
            )
        )
        right_layout.addWidget(sensitivity, 1)
        provenance, provenance_layout = make_card()
        provenance_layout.addWidget(section_label("Run provenance"))
        self.provenance = QPlainTextEdit()
        self.provenance.setReadOnly(True)
        self.provenance.setPlaceholderText(
            "Select a committed run to inspect hashes, parameters, frames, units, and warnings."
        )
        provenance_layout.addWidget(self.provenance, 1)
        self.load_history_button = QPushButton("Load selected RUN details")
        self.load_history_button.clicked.connect(self._load_selected_details)
        provenance_layout.addWidget(self.load_history_button)
        self.open_analysis_button = QPushButton("Open selected run in Analysis")
        self.open_analysis_button.clicked.connect(lambda: self.exportRequested.emit("analysis"))
        provenance_layout.addWidget(self.open_analysis_button)
        export_row = QHBoxLayout()
        for label, kind in (
            ("Data tables + provenance…", "csv"),
            ("Reproducibility bundle…", "bundle"),
        ):
            button = QPushButton(label)
            if kind == "bundle":
                button.setProperty("primary", True)
            button.clicked.connect(lambda _checked=False, value=kind: self.exportRequested.emit(value))
            export_row.addWidget(button)
        provenance_layout.addLayout(export_row)
        right_layout.addWidget(provenance, 1)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

    def set_runs(self, runs: tuple[RunResult, ...]) -> None:
        from .session_history_ui import history_entries

        runs = history_entries(self.window(), runs)
        previous = self.selected_result(resolve=False)
        previous_id = previous.run_id if previous is not None else None
        self._runs = runs
        self.run_model.set_runs(runs)
        selected_sweep = self.sensitivity_source.currentData()
        with QSignalBlocker(self.sensitivity_source):
            self.sensitivity_source.clear()
            self.sensitivity_source.addItem(
                "Historical saved runs · potentially confounded", "__historical__"
            )
            for result in runs:
                if isinstance(result, RunResult) and "sweep_spatial_smoothness" in result.arrays:
                    self.sensitivity_source.addItem(f"Stored bounded sweep · {result.run_id}", result.run_id)
            self.sensitivity_source.setCurrentIndex(max(0, self.sensitivity_source.findData(selected_sweep)))
        for combo in (self.run_a, self.run_b):
            selected = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("—", "")
            for result in reversed(runs):
                combo.addItem(result.run_id, result.run_id)
            index = combo.findData(selected)
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)
        if runs:
            selected_row = next(
                (
                    index
                    for index in range(self.run_model.rowCount())
                    if self.run_model.result_at(index).run_id == previous_id
                ),
                0,
            )
            self.table.selectRow(selected_row)
        self._plot_sensitivity()

    def selected_result(self, *, resolve=True) -> RunResult | None:
        current = self.table.currentIndex()
        value = (
            self.run_model.result_at(current.row())
            if current.isValid()
            else (self._runs[-1] if self._runs else None)
        )
        if resolve:
            from .session_history_ui import resolve_entry
            return resolve_entry(self, value)
        return value

    def _load_selected_details(self):
        try:
            result = self.selected_result()
        except Exception as exc:
            self.provenance.setPlainText(f"Historical RUN unavailable; no substitute selected.\n{exc}")
            return
        if result is not None:
            self._show_run_details(result)

    def _selected_run_changed(self, current, _previous) -> None:
        result = self.run_model.result_at(current.row())
        if result is None:
            return
        self._show_run_details(result)

    def _show_run_details(self, result):
        from cervical_imu_lab.persistence.session_history import RunHistoryDescriptor

        unloaded = isinstance(result, RunHistoryDescriptor)
        self.load_history_button.setVisible(unloaded)
        lines = [
            f"run_id: {result.run_id}",
            f"completed_at: {result.completed_at.isoformat()}",
            f"algorithm: {result.algorithm_name} @ {result.algorithm_version}",
            f"evidence_tier: {result.evidence_tier.value}",
            f"frame: {result.frame}",
            f"units: time=s, position={result.position_unit}, angle={result.angle_unit}",
            "",
            "parameters:",
        ]
        if unloaded:
            lines[-1] = "Retained on disk · not loaded or scientifically verified in this view."
            lines.append("Load selected RUN details to verify and inspect its numerical content.")
            self.provenance.setPlainText("\n".join(lines))
            return
        lines.extend(f"  {key}: {value}" for key, value in sorted(result.parameters.items()))
        lines.append("\nmetrics:")
        lines.extend(f"  {key}: {value}" for key, value in sorted(result.metrics.items()))
        lines.append("\nsource_hashes:")
        lines.extend(f"  {key}: {value}" for key, value in sorted(result.source_hashes.items()))
        if result.warnings:
            lines.append("\nwarnings:")
            lines.extend(f"  - {warning}" for warning in result.warnings)
        self.provenance.setPlainText("\n".join(lines))

    def _plot_sensitivity(self) -> None:
        latest = next(
            (result for result in self._runs if result.run_id == self.sensitivity_source.currentData()), None
        )
        if isinstance(latest, RunResult) and "sweep_spatial_smoothness" in latest.arrays:
            x = np.asarray(latest.arrays["sweep_spatial_smoothness"])
            repeatability = np.asarray(latest.arrays["sweep_repeatability_rms_deg"])
            baseline = np.asarray(latest.arrays["sweep_baseline_difference_deg"])
            self.sensitivity_plot.set_titles(
                title=f"Stored bounded smoothing sweep · {latest.run_id} · no automatic promotion",
                x_label="Spatial tangent smoothing",
                y_label="Angle difference (deg)",
            )
            self.sensitivity_plot.set_series(
                (
                    PlotSeries(x, repeatability, "repeatability RMS", COLORS["blue"], symbol="o"),
                    PlotSeries(x, baseline, "baseline–robust RMS", COLORS["orange"], symbol="o"),
                )
            )
            return
        if any(not isinstance(result, RunResult) for result in self._runs):
            self.sensitivity_plot.clear()
            self.sensitivity_plot.set_titles(
                title="Historical sensitivity unavailable until its full RUN cohort is loaded",
                x_label="Spatial tangent smoothing", y_label="Angle difference (deg)")
            return
        usable = [result for result in self._runs if "spatial_smoothness" in result.parameters]
        if not usable:
            self.sensitivity_plot.clear()
            return
        x = np.asarray([float(result.parameters["spatial_smoothness"]) for result in usable])
        order = np.argsort(x)
        repeatability = np.asarray(
            [float(result.metrics.get("repeatability_rms_deg", np.nan)) for result in usable]
        )[order]
        constraint = np.asarray(
            [float(result.metrics.get("constraint_rms_deg", np.nan)) for result in usable]
        )[order]
        x = x[order]
        self.sensitivity_plot.set_titles(
            title="Historical runs · potentially confounded comparison, not a controlled sweep",
            x_label="Spatial tangent smoothing",
            y_label="Angle difference (deg)",
        )
        self.sensitivity_plot.set_series(
            (
                PlotSeries(x, repeatability, "repeatability RMS", COLORS["blue"], symbol="o"),
                PlotSeries(x, constraint, "constraint RMS", COLORS["orange"], symbol="o"),
            )
        )

    def _emit_compare(self, _index: int) -> None:
        self.comparisonChanged.emit(str(self.run_a.currentData() or ""), str(self.run_b.currentData() or ""))
