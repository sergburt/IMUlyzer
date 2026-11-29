"""Consolidated input inspection; no computation is launched by viewing a trial."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.calibration_thresholds import CalibrationThresholds
from cervical_imu_lab.services.calibration_review import (
    CalibrationReview,
    CalibrationReviewStore,
    CalibrationScope,
    bind_core_acceptance,
    calibration_evidence_for_trial,
    configuration_sha256,
    core_context,
    edit_review,
    native_window,
    reject_review,
)

from .plotting import PlotSeries, ScientificPlotWidget
from .style import COLORS, CollapsibleCard, badge, muted_label
from .tabs import CalibrationTab


class CalibrationReviewPanel(CalibrationTab):
    """Compatibility surface for existing bindings, with exact-key review state.

    ``run_context`` is a fail-closed, read-only snapshot suitable for session facts.
    ``context_for_run`` raises on an unconvertible reviewed request and is the
    explicit dispatch boundary. Neither method runs the numerical engine.
    """

    previewRequested = Signal()
    reviewChanged = Signal()
    sourceChanged = Signal(str)

    def __init__(self, adapter, parent=None) -> None:
        # The old CalibrationTab layout mixed acceleration/rate units and held
        # global trial state. Preserve its public interface, not that layout.
        QWidget.__init__(self, parent)
        self.adapter = adapter
        self._reviews = CalibrationReviewStore()
        self._evidence_results: dict[str, Any] = {}
        self._pristine_scopes: set[CalibrationScope] = set()
        self._scope: CalibrationScope | None = None
        self._raw: dict[str, Any] | None = None
        self._raw_error = "Select an exact trial/source to review calibration."
        self._request_mode = "not_requested"
        self._loading = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        heading = QHBoxLayout()
        heading.addStretch(1)
        self.status = badge("NOT REVIEWED", "previewBadge")
        heading.addWidget(self.status)
        layout.addLayout(heading)
        self.scope_label = muted_label(self._raw_error)
        self.scope_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.scope_label)
        self.scope_label.hide()  # Exact identity stays in review state, not a redundant text row.
        self.time_basis_label = muted_label("Window bounds use trial-relative seconds, matching the plots.")
        layout.addWidget(self.time_basis_label)
        self.time_basis_label.hide()

        controls = QHBoxLayout()
        form = QFormLayout()
        self.start_s = QDoubleSpinBox()
        self.end_s = QDoubleSpinBox()
        for control in (self.start_s, self.end_s):
            control.setRange(0, 600)
            control.setDecimals(6)
            control.setSingleStep(0.01)
            control.setSuffix(" s")
        self.end_s.setValue(0.5)
        form.addRow("Window start (trial-relative)", self.start_s)
        form.addRow("Window end (trial-relative)", self.end_s)
        controls.addLayout(form, 1)
        gates = QFormLayout()
        self.accel_range = QWidget()
        acceleration = QHBoxLayout(self.accel_range)
        acceleration.setContentsMargins(0, 0, 0, 0)
        self.accel_min = QDoubleSpinBox()
        self.accel_max = QDoubleSpinBox()
        self.gyro_gate = QDoubleSpinBox()
        for control in (self.accel_min, self.accel_max, self.gyro_gate):
            control.setDecimals(3)
            control.setRange(0.001, 10000)
            control.setSingleStep(0.05 if control is not self.gyro_gate else 0.5)
            control.setSuffix(" g" if control is not self.gyro_gate else " °/s")
        self.accel_min.setValue(0.75)
        self.accel_max.setValue(1.25)
        self.gyro_gate.setValue(5)
        acceleration.addWidget(self.accel_min)
        acceleration.addWidget(QLabel("to"))
        acceleration.addWidget(self.accel_max)
        self.accel_range.setToolTip("Acceptance interval for each sensor's median acceleration norm.")
        self.gyro_gate.setToolTip("Maximum per-sensor RMS after subtracting gyro bias; not the raw norm.")
        gates.addRow("Gravity min / max", self.accel_range)
        gates.addRow("Angular rate max", self.gyro_gate)
        controls.addLayout(gates, 2)
        layout.addLayout(controls)

        actions = QHBoxLayout()
        self.find_candidates_button = QPushButton("Find candidates · unavailable")
        self.find_candidates_button.setEnabled(False)
        self.find_candidates_button.setToolTip(
            "Immediate candidate search is not implemented. Automatic quiet-window selection "
            "remains part of an explicitly requested Processing run."
        )
        actions.addWidget(self.find_candidates_button)
        self.use_window_button = QPushButton("Use reviewed window")
        self.use_window_button.setProperty("primary", True)
        self.use_window_button.clicked.connect(lambda: self._emit_window("reviewed_window"))
        actions.addWidget(self.use_window_button)
        self.preview_button = QPushButton("Validate in Processing")
        self.preview_button.setToolTip(
            "Explicitly run the existing preview; reviewing alone is not acceptance."
        )
        self.preview_button.clicked.connect(self._validate_preview)
        actions.addWidget(self.preview_button)
        self.reject_button = QPushButton("Reject calibration")
        self.reject_button.setProperty("danger", True)
        self.reject_button.clicked.connect(self._reject_window)
        actions.addWidget(self.reject_button)
        layout.addLayout(actions)

        sensor_row = QHBoxLayout()
        sensor_row.addWidget(QLabel("Recorded sensor"))
        self.sensor_selector = QComboBox()
        sensor_row.addWidget(self.sensor_selector)
        self.sensor_selector.setToolTip(
            "Uncalibrated raw norms; invalid aligned samples remain gaps. "
            "Sensor-to-geometry assignment is a separate processing setting."
        )
        sensor_row.addStretch(1)
        layout.addLayout(sensor_row)
        self.quiet_plot = ScientificPlotWidget(
            title="Raw acceleration norm",
            x_label="Trial-relative time (s)",
            y_label="Acceleration norm (g)",
            minimum_height=135,
        )
        self.gyro_plot = ScientificPlotWidget(
            title="Raw angular-rate norm",
            x_label="Trial-relative time (s)",
            y_label="Angular rate (deg/s)",
            minimum_height=135,
        )
        plots = QSplitter(Qt.Orientation.Vertical)
        self.raw_plots = plots
        plots.addWidget(self.quiet_plot)
        plots.addWidget(self.gyro_plot)
        layout.addWidget(plots, 1)
        self.raw_qc_label = muted_label(
            "Signal validity: unavailable. Calibration: not reviewed. "
            "Mounting and geometry provenance: separate, not established here."
        )
        layout.addWidget(self.raw_qc_label)

        self.diagnostics_card = CollapsibleCard("Per-node core calibration diagnostics")
        self.sensor_table = QTableWidget(0, 6)
        self.sensor_table.setHorizontalHeaderLabels(
            (
                "Geometry node",
                "Placement",
                "Bias norm (deg/s)",
                "Gyro residual RMS (deg/s)",
                "Mount origin",
                "Core status",
            )
        )
        self.sensor_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.sensor_table.horizontalHeader().setStretchLastSection(True)
        self.sensor_table.verticalHeader().setVisible(False)
        self.sensor_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.diagnostics_card.content_layout.addWidget(self.sensor_table, 1)
        self.diagnostic_origin = muted_label(
            "No matching core result. No bias, mount or noise values inferred."
        )
        self.diagnostics_card.content_layout.addWidget(self.diagnostic_origin)
        self.diagnostics_card.set_collapsed(True)
        layout.addWidget(self.diagnostics_card)
        self.diagnostics_card.collapsedChanged.connect(self._diagnostics_visibility)
        self.start_s.valueChanged.connect(self._window_edited)
        self.end_s.valueChanged.connect(self._window_edited)
        self.sensor_selector.currentIndexChanged.connect(self._plot_raw)
        for control in (self.accel_min, self.accel_max, self.gyro_gate):
            control.valueChanged.connect(self._thresholds_edited)
        self._threshold_ranges()
        self._update_controls()

    def _diagnostics_visibility(self, collapsed):
        # Diagnostics are a temporary review surface, not another fixed-height
        # row competing with both plots. Hiding retains the plots and their view.
        self.raw_plots.setVisible(collapsed)
        self.raw_qc_label.setVisible(collapsed)
        self.layout().setStretchFactor(self.diagnostics_card, 0 if collapsed else 1)

    @property
    def current_review(self) -> CalibrationReview | None:
        return self._reviews.get(self._scope) if self._scope is not None else None

    def set_scope(self, session_id: str, trial_id: str, sourcehash: str, config_hash: str) -> None:
        scope = CalibrationScope(str(session_id), str(trial_id), str(sourcehash))
        changed_source = scope != self._scope
        self._scope = scope
        if changed_source:
            self._raw = None
            try:
                accessor = getattr(self.adapter, "inspect_calibration_input", None)
                if not callable(accessor):
                    raise ValueError("The selected adapter provides no raw calibration inspection interface.")
                from .session_load_io import load_data

                # Only raw source I/O/alignment is dispatched during session
                # loading. Review state, controls and plots remain GUI-owned.
                raw = load_data("Inspect saved calibration source", accessor, trial_id)
                if self._scope != scope:
                    return  # A nested event loop selected another exact source.
                if str(raw["source_sha256"]) != sourcehash or str(raw["trial_id"]) != trial_id:
                    raise ValueError("Inspected data do not match the selected trial/source hash.")
                time = np.asarray(raw["native_time_s"], dtype=float)
                if time.size < 2 or not np.isfinite(time).all() or not np.all(np.diff(time) > 0):
                    raise ValueError("Synchronized source timestamps are missing or invalid.")
                self._raw = raw
                self._raw_error = ""
            except (OSError, KeyError, TypeError, ValueError) as error:
                if self._scope != scope:
                    return
                self._raw_error = str(error)
        review = self._reviews.get(scope)
        if review is None:
            duration = self._duration()
            review = CalibrationReview(
                scope,
                window_s=(0.0, min(0.5, duration) if duration else 0.5),
                config_sha256=config_hash,
                native_time_origin_s=self._origin(),
            )
            self._pristine_scopes.add(scope)
        elif review.config_sha256 != config_hash:
            review = edit_review(review, config_sha256=config_hash)
        # Legacy requests remain native-time-bound; convert the displayed fields
        # without changing their recorded request meaning or creating acceptance.
        self._reviews.set(review)
        self._restore_current_controls()
        self.scope_label.setText(f"Trial {trial_id} · session {session_id}\nSource SHA-256: {sourcehash}")
        self.sourceChanged.emit(self.scope_label.text())

    def _origin(self) -> float | None:
        return float(self._raw["native_time_s"][0]) if self._raw is not None else None

    def _duration(self) -> float | None:
        return float(self._raw["native_time_s"][-1] - self._raw["native_time_s"][0]) if self._raw else None

    def _bounds(self) -> tuple[float, float] | None:
        if self._raw is None:
            return None
        return float(self._raw["native_time_s"][0]), float(self._raw["native_time_s"][-1])

    def _restore_current_controls(self) -> None:
        review = self.current_review
        self._loading = True
        try:
            window = review.window_s if review else (0.0, 0.5)
            if review and review.time_basis == "synchronized_native" and self._origin() is not None:
                window = tuple(value - self._origin() for value in window)
            # Keep stale/out-of-range drafts visible. A range clamp must not silently
            # change their meaning; the boundary validator supplies the error.
            for control, value in zip((self.start_s, self.end_s), window, strict=True):
                with QSignalBlocker(control):
                    control.setRange(min(0.0, value), max(600.0, value))
                    control.setValue(value)
            self._request_mode = review.request if review else "not_requested"
            limits = review.thresholds if review and review.thresholds else CalibrationThresholds()
            self.accel_min.setRange(0.001, max(10000, limits.minimum_acc_norm_g))
            self.accel_max.setRange(0.001, max(10000, limits.maximum_acc_norm_g))
            self.gyro_gate.setMaximum(max(10000, limits.maximum_corrected_gyro_rms_deg_s))
            self.accel_min.setValue(limits.minimum_acc_norm_g)
            self.accel_max.setValue(limits.maximum_acc_norm_g)
            self.gyro_gate.setValue(limits.maximum_corrected_gyro_rms_deg_s)
            self._threshold_ranges()
            previous = self.sensor_selector.currentText()
            with QSignalBlocker(self.sensor_selector):
                self.sensor_selector.clear()
                if self._raw:
                    self.sensor_selector.addItems(list(self._raw["sensor_ids"]))
                    if previous in self._raw["sensor_ids"]:
                        self.sensor_selector.setCurrentText(previous)
        finally:
            self._loading = False
        self.sensor_table.setRowCount(0)
        self.diagnostic_origin.setText(
            "Open the matching stored core result to inspect its per-node diagnostics."
        )
        self._update_status()
        self._update_controls()
        self._plot_raw()
        self._restore_matching_diagnostics()

    def _update_controls(self) -> None:
        available = self._scope is not None and self._raw is not None
        for control in (self.start_s, self.end_s, self.use_window_button, self.preview_button,
                        self.accel_min, self.accel_max, self.gyro_gate):
            control.setEnabled(available)
        self.reject_button.setEnabled(self._scope is not None)

    def _update_status(self) -> None:
        review = self.current_review
        if self._raw is None:
            self.status.setText("SOURCE UNAVAILABLE")
            self.time_basis_label.setText(self._raw_error)
            return
        self.time_basis_label.setText(
            f"Trial-relative seconds, matching plots · 0 s = native {self._origin():.6f} s · "
            f"available duration {self._duration():.6f} s. Numerical checks run only on explicit Preview."
        )
        if review and review.acceptance:
            self.status.setText(review.acceptance.core_status.replace("_", " ").upper())
            self.status.setToolTip(review.acceptance.core_status)
        else:
            self.status.setText(
                {
                    "not_requested": "NOT REVIEWED",
                    "reviewed_window": "WINDOW PENDING CORE REVIEW",
                    "invalid": "INVALID WINDOW",
                    "rejected": "REJECTED BY USER",
                    "find_candidates": "LEGACY CANDIDATE REQUEST · NOT EXECUTED",
                }.get(review.request if review else "not_requested", "NOT REVIEWED")
            )

    def _window_edited(self, *_args) -> None:
        if self._loading or self.current_review is None:
            return
        review = self.current_review
        # User input is always plot-relative, including the first edit of a legacy
        # native-time draft. An edit requires renewed explicit review of that window.
        edited = replace(
            review,
            time_basis="trial_relative",
            native_time_origin_s=self._origin(),
            window_s=(self.start_s.value(), self.end_s.value()),
            acceptance=None,
        )
        edited = edit_review(edited, request="not_requested")
        self._reviews.set(edited)
        self._pristine_scopes.discard(edited.scope)
        self._request_mode = edited.request
        self.sensor_table.setRowCount(0)
        self._update_status()
        self._plot_raw()
        self.reviewChanged.emit()

    def _threshold_ranges(self):
        self.accel_min.setMaximum(self.accel_max.value() - 0.001)
        self.accel_max.setMinimum(self.accel_min.value() + 0.001)

    def _thresholds_edited(self, *_args):
        if self._loading:
            return
        self._threshold_ranges()
        review = self.current_review
        if review is None:
            return
        limits = CalibrationThresholds(self.accel_min.value(), self.accel_max.value(), self.gyro_gate.value())
        edited = replace(review, acceptance=None, thresholds=limits, request="not_requested")
        self._reviews.set(edited)
        self._pristine_scopes.discard(edited.scope)
        self._request_mode = edited.request
        self.sensor_table.setRowCount(0)
        self._update_status()
        self.reviewChanged.emit()

    def _emit_window(self, request_mode: str) -> None:
        review = self.current_review
        if review is None:
            return
        if request_mode == "find_candidates":
            self.status.setText("IMMEDIATE CANDIDATE SEARCH UNAVAILABLE")
            return
        edited = replace(
            review,
            time_basis="trial_relative",
            native_time_origin_s=self._origin(),
            window_s=(self.start_s.value(), self.end_s.value()),
            acceptance=None,
        )
        edited = edit_review(edited, request=request_mode)
        error = ""
        if edited.request == "reviewed_window":
            try:
                native_window(edited, native_bounds_s=self._bounds() or ())
            except ValueError as invalid:
                edited = edit_review(edited, request="invalid")
                error = str(invalid)
        self._reviews.set(edited)
        self._pristine_scopes.discard(edited.scope)
        self._request_mode = edited.request
        self._update_status()
        if error:
            self.time_basis_label.setText(error)
        self.calibrationWindowChanged.emit(self.start_s.value(), self.end_s.value())
        self.reviewChanged.emit()

    def _reject_window(self) -> None:
        if self.current_review is not None:
            review = reject_review(self.current_review)
            self._reviews.set(review)
            self._pristine_scopes.discard(review.scope)
            self._request_mode = review.request
            self.sensor_table.setRowCount(0)
            self._update_status()
            self.reviewChanged.emit()

    def _validate_preview(self) -> None:
        self._emit_window("reviewed_window")
        if self.current_review is not None and self.current_review.request == "reviewed_window":
            self.previewRequested.emit()

    def context_for_run(self, trial_id: str, current_config: Mapping[str, Any] | str) -> dict[str, Any]:
        review = self.current_review
        if self._scope is None or trial_id != self._scope.trial_id:
            return {"request": "not_requested"}
        config_hash = (
            configuration_sha256(current_config)
            if isinstance(current_config, Mapping)
            else str(current_config)
        )
        if review is not None and review.config_sha256 != config_hash:
            review = edit_review(review, config_sha256=config_hash)
            self._reviews.set(review)
            self._update_status()
        return core_context(review, active_scope=self._scope, native_bounds_s=self._bounds())

    def contexts_for_trials(self, trial_sources: Mapping[str, str], current_config) -> dict[str, dict]:
        """Freeze each trial's own Data request without changing the inspected row."""
        if self._scope is None:
            raise ValueError("Calibration session scope is unavailable")
        contexts = {}
        config_hash = configuration_sha256(current_config)
        for trial_id, source_hash in trial_sources.items():
            scope = CalibrationScope(self._scope.session_id, trial_id, source_hash)
            review = self._reviews.get(scope)
            native_bounds = None
            if review is not None:
                if review.config_sha256 != config_hash:
                    review = edit_review(review, config_sha256=config_hash)
                    self._reviews.set(review)
                if review.request in {"invalid", "rejected"}:
                    raise ValueError(f"{trial_id}: calibration is {review.request}; review it in Data")
                if review.request == "reviewed_window":
                    inspect = getattr(self.adapter, "inspect_calibration_input", None)
                    if not callable(inspect):
                        raise ValueError(f"{trial_id}: raw calibration inspection is unavailable")
                    raw = self._raw if scope == self._scope else inspect(trial_id)
                    if (raw is None or raw["trial_id"] != trial_id
                            or raw["source_sha256"] != source_hash):
                        raise ValueError(f"{trial_id}: calibration source cannot be verified")
                    times = np.asarray(raw["native_time_s"], dtype=float)
                    if times.size < 2 or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
                        raise ValueError(f"{trial_id}: invalid calibration source timestamps")
                    native_bounds = (float(times[0]), float(times[-1]))
            contexts[trial_id] = core_context(review, active_scope=scope, native_bounds_s=native_bounds)
        return contexts

    def run_context(self) -> dict[str, Any]:
        if self._scope is None:
            return {"request": "not_requested"}
        try:
            context = core_context(
                self.current_review, active_scope=self._scope, native_bounds_s=self._bounds()
            )
        except ValueError as error:
            context = {
                "request": "invalid",
                "window_s": [self.start_s.value(), self.end_s.value()],
                "unavailable_reason": str(error),
            }
        context["gravity_gate_display"] = f"{self.accel_min.value():g}–{self.accel_max.value():g} g"
        context["gyro_gate_display"] = f"≤ {self.gyro_gate.value():g} deg/s post-bias RMS"
        return context

    def capture_reviews(self) -> dict[str, Any]:
        return self._reviews.to_dict()

    def restore_reviews(self, payload: Mapping[str, Any]) -> None:
        self._reviews = CalibrationReviewStore.from_dict(payload)
        self._pristine_scopes.clear()
        self._restore_current_controls()

    def adopt_unsaved_drafts(self, session_id: str) -> None:
        """Copy only unsaved requests to a newly named session; retain old evidence.

        Acceptance is bound to its original request/session and is never rewritten.
        """
        payload = self.capture_reviews()
        for item in payload.get("reviews", []):
            review = CalibrationReview.from_dict(item)
            if review.scope.session_id == "unsaved-experiment":
                scope = replace(review.scope, session_id=session_id)
                if self._reviews.get(scope) is None:
                    self._reviews.set(replace(review, scope=scope, acceptance=None))

    def migrate_legacy(self, context, *, proven_scope=None, config_sha256=None):
        # set_scope may already have installed a pristine draft before bindings
        # restore. Retain genuine edits; a pristine default is not historical work.
        current = self._reviews.get(proven_scope) if proven_scope is not None else None
        if current is not None and proven_scope in self._pristine_scopes:
            temporary = CalibrationReviewStore()
            review = temporary.migrate_legacy(context, proven_scope=proven_scope, config_sha256=config_sha256)
            if review is not None:
                self._reviews.set(review)
                self._pristine_scopes.discard(proven_scope)
            self._reviews.legacy_unbound.extend(temporary.legacy_unbound)
        else:
            review = self._reviews.migrate_legacy(
                context, proven_scope=proven_scope, config_sha256=config_sha256
            )
        self._restore_current_controls()
        return review

    def set_result(self, result) -> None:
        review = self.current_review
        if review is None:
            return
        from cervical_imu_lab.services.models import RunMode
        from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256

        trials = (review.scope.trial_id,)
        if getattr(result, "mode", None) == RunMode.COMMITTED:
            trials = tuple(result.source_hashes)
        bindings = []
        digest = None
        for trial_id in trials:
            context, status, _ = calibration_evidence_for_trial(result, trial_id)
            try:
                result_scope = CalibrationScope(**dict(context.get("scope", {})))
                candidate = self._reviews.get(result_scope)
                if (
                    candidate is None
                    or result_scope.session_id != review.scope.session_id
                    or result_scope.trial_id != trial_id
                    or result.source_hashes.get(trial_id) != result_scope.source_sha256
                    or candidate.config_sha256 != context.get("config_sha256")
                    or candidate.request_sha256() != context.get("review_request_sha256")
                    or not status.startswith("accepted_")
                ):
                    continue
                # A committed result can cover many trials: hash its immutable
                # numerical content once, not once per acceptance.
                if digest is None:
                    digest = run_result_semantic_sha256(result)
                bindings.append(bind_core_acceptance(
                    candidate,
                    result_scope=result_scope,
                    result_id=str(result.run_id),
                    result_sha256=digest,
                    config_sha256=str(context.get("config_sha256", "")),
                    request_sha256=str(context.get("review_request_sha256", "")),
                    core_status=status,
                ))
            except (TypeError, ValueError):
                continue
        if not bindings:
            return
        self.register_evidence_results({str(result.run_id): result})
        for bound in bindings:
            self._reviews.set(bound)
            self._pristine_scopes.discard(bound.scope)
        self._update_status()
        self._restore_matching_diagnostics()
        self.reviewChanged.emit()

    def register_evidence_results(self, runs: Mapping[str, Any]) -> None:
        """Retain immutable evidence without accepting drafts or launching jobs.

        Preview evidence remains preview evidence; registration never modifies a
        run ledger or changes a review's acceptance. Restoration displays only the
        exact result already referenced by the current accepted review.
        """
        from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256

        incoming = dict(runs)
        for identity, result in incoming.items():
            if str(result.run_id) != identity:
                raise ValueError("Calibration evidence ID does not match its immutable result")
            old = self._evidence_results.get(identity)
            if old is not None and old is not result and (
                run_result_semantic_sha256(old) != run_result_semantic_sha256(result)
            ):
                raise ValueError("Calibration evidence run ID has different numerical content")
        self._evidence_results.update(incoming)
        self._restore_matching_diagnostics()

    def _restore_matching_diagnostics(self) -> None:
        review = self.current_review
        if review is None or review.acceptance is None:
            return
        result = self._evidence_results.get(review.acceptance.result_id)
        if result is None:
            return
        from cervical_imu_lab.services.calibration_review import acceptance_matches_result

        try:
            if not acceptance_matches_result(review, result):
                return
        except (AttributeError, TypeError, ValueError):
            return
        self._populate_diagnostics(result, review)

    def _populate_diagnostics(self, result, bound: CalibrationReview) -> None:
        """Render already-bound evidence without changing acceptance or signals."""
        _, _, diagnostics = calibration_evidence_for_trial(result, bound.scope.trial_id)
        origin = (
            "Legacy core origin; exact source/native-request equivalence reverified locally. "
            "The original core did not record a scoped request hash.\n"
            if bound.acceptance.binding_origin == "legacy_exact_source_request_v1" else ""
        )
        residual = diagnostics.get("corrected_gyro_rms_deg_s", ())
        assignments = result.diagnostics.get("sensor_assignment", ())
        sensor_ids = tuple(diagnostics.get("sensor_ids", ()))
        if not sensor_ids:
            self.sensor_table.setRowCount(0)
            self.diagnostic_origin.setText(
                origin + f"Core result {result.run_id}: calibration accepted, but per-node diagnostic "
                "sensor order is not exported by this legacy result. No mapping is inferred from curve order."
            )
            return
        self.sensor_table.setRowCount(len(sensor_ids))
        placement = {
            item.get("geometry_sensor_id"): item.get("placement", "not supplied")
            for item in assignments
            if isinstance(item, Mapping)
        }
        for row, sensor in enumerate(sensor_ids):
            rms = (
                f"{float(residual[row]):.4g}"
                if row < len(residual) and np.isfinite(residual[row])
                else "unavailable"
            )
            entries = (
                sensor,
                str(placement.get(sensor, "not supplied")),
                "not exported by core",
                rms,
                "not supplied",
                bound.acceptance.core_status.replace("_", " ").capitalize(),
            )
            for column, text in enumerate(entries):
                self.sensor_table.setItem(row, column, QTableWidgetItem(text))
        self.diagnostic_origin.setText(
            origin + f"Core result {result.run_id} · SHA-256 {bound.acceptance.result_sha256}\n"
            "Residual RMS is from core calibration diagnostics; "
            "it is not an exported bias or noise estimate. "
            "Mounting alignment and anatomical validity are not established by this table."
        )

    def _plot_raw(self, *_args) -> None:
        if self._loading:
            return
        raw = self._raw
        if raw is None or self.sensor_selector.currentIndex() < 0:
            self.quiet_plot.set_series([])
            self.gyro_plot.set_series([])
            self.raw_qc_label.setText(self._raw_error)
            return
        index = self.sensor_selector.currentIndex()
        sensor = self.sensor_selector.currentText()
        time = np.asarray(raw["native_time_s"]) - self._origin()
        valid = np.asarray(raw["valid_mask"], dtype=bool)[:, index]
        acceleration = np.linalg.norm(np.asarray(raw["acceleration_g"])[:, index], axis=1)
        gyro = np.linalg.norm(np.asarray(raw["angular_velocity_deg_s"])[:, index], axis=1)
        acceleration = np.where(valid & np.isfinite(acceleration), acceleration, np.nan)
        gyro = np.where(valid & np.isfinite(gyro), gyro, np.nan)
        self.quiet_plot.set_series(
            [PlotSeries(time, acceleration, f"{sensor} acceleration norm", COLORS["blue"])]
        )
        self.gyro_plot.set_series(
            [PlotSeries(time, gyro, f"{sensor} raw angular-rate norm", COLORS["orange"])]
        )
        for plot in (self.quiet_plot, self.gyro_plot):
            self._shade_window(plot)
        padding = raw.get("diagnostics", {}).get("padding_by_sensor", {}).get(sensor, {})
        self.raw_qc_label.setText(
            f"{sensor}: {int(valid.sum())}/{len(valid)} aligned samples valid · "
            f"leading/trailing padding excluded: {padding.get('leading_samples', 'unavailable')}/"
            f"{padding.get('trailing_samples', 'unavailable')} samples · "
            f"internal invalid rows: {padding.get('internal_zero_samples', 'unavailable')}. "
            "Signal validity is not calibration, mounting, geometry, or formal-validation acceptance."
        )

    def _shade_window(self, plot: ScientificPlotWidget) -> None:
        start, stop = self.start_s.value(), self.end_s.value()
        if stop <= start:
            return
        if plot.backend_name == "pyqtgraph":
            import pyqtgraph as pg

            region = pg.LinearRegionItem(
                (start, stop), movable=False, brush=pg.mkBrush(15, 118, 110, 30), pen=pg.mkPen("#0F766E")
            )
            region.setZValue(-1)
            plot._plot.addItem(region)
        elif plot.backend_name == "matplotlib":
            plot._axes.axvspan(start, stop, color="#0F766E", alpha=0.12)
            plot._canvas.draw_idle()


class DataQCWorkspace(QWidget):
    """Shared original manifest with two inspection views and stable view IDs."""

    def __init__(self, project_tab, calibration_panel, adapter, trials, parent=None) -> None:
        super().__init__(parent)
        self.project_tab = project_tab
        self.calibration_panel = calibration_panel
        self.adapter = adapter
        self.trials = trials
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        original = project_tab.findChild(QSplitter)
        if original is None or original.count() != 2:
            raise ValueError("Project QC manifest layout cannot be safely consolidated")
        manifest, qc_content = original.widget(0), original.widget(1)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setObjectName("dataQCSharedManifestSplitter")
        self.splitter.addWidget(manifest)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.source_label = muted_label("Select a trial to inspect its exact source.")
        self.source_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        right_layout.addWidget(self.source_label)
        self.source_label.hide()
        self.views = QTabWidget()
        self.views.setObjectName("dataQCViews")
        qc = QWidget()
        qc_layout = QVBoxLayout(qc)
        qc_layout.setContentsMargins(0, 0, 0, 0)
        qc_layout.addWidget(qc_content, 1)
        review_button = QPushButton("Review calibration for this trial")
        review_button.clicked.connect(lambda: self.open_view("calibration"))
        qc_layout.addWidget(review_button)
        self.views.addTab(qc, "Signal QC")
        self.views.addTab(calibration_panel, "Calibration")
        self.views.widget(0).setProperty("view_id", "qc")
        self.views.widget(1).setProperty("view_id", "calibration")
        right_layout.addWidget(self.views, 1)
        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([460, 850])
        layout.addWidget(self.splitter, 1)
        calibration_panel.sourceChanged.connect(self.source_label.setText)
        calibration_panel.sourceChanged.connect(self.refresh_raw_qc)
        project_tab._consolidated_raw_qc = self.refresh_raw_qc

    def refresh_raw_qc(self, *_args):
        panel = self.calibration_panel
        raw = panel._raw
        self.project_tab.qc_plot.set_titles(
            x_label="Trial-relative time (s)", y_label="Raw acceleration norm (g)"
        )
        if raw is None:
            self.project_tab.qc_plot.set_series([])
            self.project_tab.contract_badge.setText("RAW QC UNAVAILABLE · " + panel._raw_error)
            return
        time = np.asarray(raw["native_time_s"]) - float(raw["native_time_s"][0])
        norm = np.linalg.norm(np.asarray(raw["acceleration_g"]), axis=2)
        valid = np.asarray(raw["valid_mask"], dtype=bool)
        norm = np.where(valid & np.isfinite(norm), norm, np.nan)
        from .style import PLOT_COLORS

        self.project_tab.qc_plot.set_series(
            [
                PlotSeries(time, norm[:, index], str(sensor), PLOT_COLORS[index % len(PLOT_COLORS)])
                for index, sensor in enumerate(raw["sensor_ids"])
            ]
        )
        self.project_tab.contract_badge.setText(
            f"RAW SOURCE {raw['trial_id']} · {int(valid.sum())}/{valid.size} valid sensor-samples · "
            "checks require review"
        )

    def open_view(self, view_id: str) -> None:
        if view_id not in {"qc", "signal_qc", "calibration"}:
            raise ValueError(f"Unknown Data QC view: {view_id}")
        self.views.setCurrentIndex(1 if view_id == "calibration" else 0)
