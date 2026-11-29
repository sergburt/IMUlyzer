"""Synchronized inspection of an exact tracking/3D sidecar revision.

The decoder is shared with Video, but not its annotation canvas, playhead writer,
tracking-mode selector or scientific calculation controls. Reviewed edits share
Video's explicit draft store and never mutate the inspected revision.
"""

from collections.abc import Mapping

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.video.model3d import assert_tracking_revision_binding

from .model3d_alignment_controller import ModelAlignmentController
from .model3d_alignment_panel import Model3DAlignmentPanel
from .model3d_overlap_panel import Model3DOverlapPanel
from .model3d_review import ModelReviewController, editable_observations
from .model3d_sources import local_tracking_sources, source_mode, source_revision_id
from .style import CollapsibleCard
from .video_canvas import VideoAnnotationCanvas


class Model3DWorkspace(QWidget):
    stateChanged = Signal()
    exportCompleted = Signal(object)

    def __init__(self, video, parent=None):
        super().__init__(parent)
        self.video = video
        self.viewer = video.paired_review.model_viewer
        self._sources = {}
        self._tracking_selection_failure = None
        self._refreshing_saved_selection = False
        self._selected_hash = None
        self._selected_revision = None
        self._automatic_revision = True
        self._video_hash = None
        self._frame_index = 0
        self._report = None
        self._figure_bundle = None
        self._figure_source = None
        self._closed = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._advance)
        self._playing = False
        self.setProperty("sessionTransient", True)  # Explicit domain persistence only.
        self._build_ui()
        video._dedicated_model3d_workspace = self
        self.alignment_controller = ModelAlignmentController(self)
        self.review_controller = ModelReviewController(self)
        self._source_refresh_timer = QTimer(self)
        self._source_refresh_timer.setSingleShot(True)
        self._source_refresh_timer.timeout.connect(self.refresh_sources)
        self.video.trackingCompleted.connect(self._schedule_source_refresh)
        self.video.mappingAvailabilityChanged.connect(self._schedule_source_refresh)
        self.refresh_sources()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        header = QHBoxLayout()
        header.addWidget(QLabel("Tracking results"))
        self.revision_combo = QComboBox()
        self.revision_combo.setMinimumWidth(220)
        self.revision_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.revision_combo.currentIndexChanged.connect(self._select_revision)
        header.addWidget(self.revision_combo, 1)
        root.addLayout(header)
        self.source_status = QLabel("Open a source video in Video to inspect its tracking revisions.")
        self.source_status.setWordWrap(True)
        root.addWidget(self.source_status)
        self.source_status.hide()
        self.sidecar_status = QLabel("Sidecar: not built or loaded for this revision.")
        self.sidecar_status.setWordWrap(True)
        self.sidecar_status.hide()

        self.setup = CollapsibleCard("Setup", margins=6)
        actions = QHBoxLayout()
        load_cad = QPushButton("Add holder CAD…")
        load_cad.setToolTip("Add a STEP model to the library; previously loaded models remain available")
        load_cad.clicked.connect(self._load_alignment_cad)
        actions.addWidget(load_cad)
        actions.addWidget(self.video.load_model3d_sidecar_button)
        for control in (self.video.prepare_model3d_button, self.video.build_model3d_sidecar_button):
            control.setParent(self.setup)
            control.hide()
        actions.addStretch(1)
        self.setup.content_layout.addLayout(actions)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(310)
        self.alignment_panel = Model3DAlignmentPanel()
        scroll.setWidget(self.alignment_panel)
        self.viewer.registration_controls.hide()
        self.viewer.pose_controls.hide()
        self.setup.content_layout.addWidget(scroll)
        progress = QHBoxLayout()
        progress.addWidget(self.video.model3d_progress, 1)
        progress.addWidget(self.video.cancel_model3d_button)
        self.setup.content_layout.addLayout(progress)
        self.setup.set_collapsed(True)
        root.addWidget(self.setup)

        self.vertical_splitter = QSplitter(Qt.Orientation.Vertical)
        self.vertical_splitter.setChildrenCollapsible(False)
        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        self.view_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.view_splitter.setChildrenCollapsible(False)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.video_stack = QStackedWidget()
        self.empty_video = QLabel("No source frame available.")
        self.empty_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_video.setWordWrap(True)
        self.canvas = VideoAnnotationCanvas()
        self.canvas.set_editable(False)
        self.canvas.set_mapping_enabled(False)
        self.canvas.set_roi_drawing_enabled(False)
        self.video_stack.addWidget(self.empty_video)
        self.video_stack.addWidget(self.canvas)
        left_layout.addWidget(self.video_stack, 1)
        self.view_splitter.addWidget(left)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        self.viewer.dedicated_analysis_panel = True
        self.viewer.controls_scroll.hide()
        self.viewer.overlap_tabs.hide()
        self.viewer.frame_status.hide()
        self.viewer.overlap_status.hide()
        right_layout.addWidget(self.viewer, 1)
        self.viewer.show()  # Reparenting out of QStackedWidget retains its explicit hidden flag.
        self.camera = CollapsibleCard("View options", margins=5)
        camera_scroll = QScrollArea()
        camera_scroll.setWidgetResizable(True)
        camera_scroll.setMaximumHeight(250)
        camera_scroll.setWidget(self.viewer.display_controls)
        self.camera.content_layout.addWidget(camera_scroll)
        self.camera.set_collapsed(True)
        right_layout.addWidget(self.camera)
        self.view_splitter.addWidget(right)
        self.view_splitter.setSizes([600, 600])
        top_layout.addWidget(self.view_splitter, 1)
        bar = QHBoxLayout()
        self.add_keyframe_button = QPushButton("Add/update reviewed keyframe")
        bar.addWidget(self.add_keyframe_button)
        self.previous_correction_button = QPushButton("Previous correction")
        self.next_correction_button = QPushButton("Next correction")
        for button, direction in ((self.previous_correction_button, -1), (self.next_correction_button, 1)):
            button.setEnabled(False)
            button.clicked.connect(
                lambda _checked=False, step=direction: self.review_controller.seek_correction(step)
            )
            bar.addWidget(button)
        self.play_button = QPushButton("Play")
        self.play_button.clicked.connect(self._toggle_playback)
        bar.addWidget(self.play_button)
        for text, delta in (("−1 frame", -1), ("+1 frame", 1)):
            button = QPushButton(text)
            button.clicked.connect(
                lambda _checked=False, step=delta: self.show_frame(self._frame_index + step)
            )
            bar.addWidget(button)
        self.timeline = QSlider(Qt.Orientation.Horizontal)
        self.timeline.valueChanged.connect(self.show_frame)
        bar.addWidget(self.timeline, 1)
        bar.addWidget(QLabel("Frame"))
        self.frame_selector = QSpinBox()
        self.frame_selector.setKeyboardTracking(False)
        self.frame_selector.valueChanged.connect(self.show_frame)
        bar.addWidget(self.frame_selector)
        self.time_label = QLabel("No frame")
        bar.addWidget(self.time_label)
        self.speed_combo = QComboBox()
        for speed in (0.25, 0.5, 1.0, 2.0, 4.0):
            self.speed_combo.addItem(f"{speed:g}×", speed)
        self.speed_combo.setCurrentIndex(2)
        bar.addWidget(self.speed_combo)
        top_layout.addLayout(bar)
        self.review_status = QLabel()
        self.review_status.setWordWrap(True)
        self.review_status.hide()
        top_layout.addWidget(self.review_status)
        self.vertical_splitter.addWidget(top)
        self.analysis = CollapsibleCard("Interferences analysis", margins=6)
        self.analysis_panel = Model3DOverlapPanel(defer_hidden_rendering=True)
        self.alignment_panel.interference_scale_button.clicked.connect(self._edit_interference_scale)
        self.viewer.displaySettingsChanged.connect(self._sync_interference_scale)
        self.analysis_panel.frameSeekRequested.connect(self._event_seek)
        self.analysis.content_layout.addWidget(self.analysis_panel)
        self.export_figure_button = QPushButton("Export selected 3D figure…")
        self.export_figure_button.setEnabled(False)
        self.export_figure_button.clicked.connect(lambda: self.export_figure())
        self.analysis.content_layout.addWidget(self.export_figure_button)
        self.vertical_splitter.addWidget(self.analysis)
        self.analysis.bind_splitter(self.vertical_splitter, section_index=1, expansion_index=0)
        self.vertical_splitter.setSizes([650, 260])
        root.addWidget(self.vertical_splitter, 1)
        for card in (self.setup, self.camera, self.analysis):
            card.collapsedChanged.connect(self.stateChanged)
        self.view_splitter.splitterMoved.connect(self.stateChanged)
        self.vertical_splitter.splitterMoved.connect(self.stateChanged)
        self.viewer.displaySettingsChanged.connect(self.stateChanged)
        self.viewer.poseAssumptionsChanged.connect(self.stateChanged)

        # The old Video sidecar switch is no longer a second owner of this viewer.
        self.video.model3d_review_checkbox.setChecked(False)
        self.video.model3d_review_checkbox.hide()
        self.video.paired_review.external_model_playback = True
        combo = self.video.paired_review.b_view_mode_combo
        combo.setCurrentIndex(0)
        index = combo.findData("model3d")
        if index >= 0:
            combo.removeItem(index)
        combo.hide()

    def _schedule_source_refresh(self, *_args):
        # Coalesce completion and source notifications; no playback polling.
        if not self._closed:
            self._source_refresh_timer.start(0)

    def _edit_interference_scale(self):
        from .model3d_interference_scale import InterferenceScaleDialog
        dialog = InterferenceScaleDialog(self.viewer.interference_scale, self)
        if dialog.exec() == dialog.DialogCode.Accepted:
            self.viewer.set_interference_scale(dialog.scale())

    def _sync_interference_scale(self, *_args):
        self.analysis_panel.set_interference_scale(self.viewer.interference_scale)
        if hasattr(self, "review_controller"):
            self.review_controller._refresh_navigation()

    def refresh_sources(self):
        previous = self._refreshing_saved_selection
        self._refreshing_saved_selection = True
        try:
            return self._refresh_sources()
        finally:
            self._refreshing_saved_selection = previous

    def _refresh_sources(self):
        current_video = self.video._video_sha256
        if current_video != self._video_hash:
            self.pause()
            # A restored explicit choice is retained even if unavailable, never substituted.
            if self._video_hash is not None:
                self._selected_hash = None
                self._selected_revision = None
                self._automatic_revision = True
            self._video_hash = current_video
            self._frame_index = int(getattr(self.video, "_frame_index", 0))
        rows = local_tracking_sources(self.video)
        self._sources = {
            (key, source_revision_id(result)): result for key, _label, result in rows
        }
        if rows and (self._selected_hash is None or
                     (self._automatic_revision and self.video._active_model3d_worker is None)):
            self._selected_hash = rows[0][0]
            self._selected_revision = source_revision_id(rows[0][2])
        elif self._selected_revision is None:
            matches = [key for key in self._sources if key[0] == self._selected_hash]
            if len(matches) == 1:
                self._selected_revision = matches[0][1]
        selection = (self._selected_hash, self._selected_revision)
        self.revision_combo.blockSignals(True)
        self.revision_combo.clear()
        if not rows or selection not in self._sources:
            self.revision_combo.addItem(
                "Selected revision unavailable or ambiguous" if self._selected_hash else "Not processed",
                selection,
            )
        for key, label, result in rows:
            self.revision_combo.addItem(label, (key, source_revision_id(result)))
            self.revision_combo.setItemData(
                self.revision_combo.count() - 1,
                f"{label}\nRevision: {source_revision_id(result) or 'Legacy'}\nTracking: {key}",
                Qt.ItemDataRole.ToolTipRole,
            )
        self.revision_combo.setCurrentIndex(self._revision_index(selection))
        self.revision_combo.blockSignals(False)
        self.revision_combo.setEnabled(self.video._active_model3d_worker is None)
        times = self.video._timestamps
        maximum = max(0, len(times) - 1)
        for control in (self.timeline, self.frame_selector):
            control.blockSignals(True)
            control.setRange(0, maximum)
            control.blockSignals(False)
        self.play_button.setEnabled(bool(len(times) and self.video._reader is not None))
        self.video._refresh_model3d_build_action()
        self.refresh_sidecar()

    def selected_tracking_result(self):
        from concurrent.futures import CancelledError

        if self._video_hash != self.video._video_sha256:
            return None
        from cervical_imu_lab.persistence.video_history import TrackingHistoryDescriptor

        key = (self._selected_hash, self._selected_revision)
        failure = self._tracking_selection_failure
        if failure and failure[0] == key and self._refreshing_saved_selection:
            return None  # A routine refresh must not retry/downgrade a specific failure.
        result = self._sources.get(key)
        if isinstance(result, TrackingHistoryDescriptor):
            from .video_history_loading import resolve_tracking

            # Only this exact selection is decoded; catalogue enumeration remains lazy.
            # Retain one active selection between automatic catalogue refreshes.
            if (getattr(self, "_resolving_history", False) or
                    (getattr(self, "_resolved_history_descriptor", None) == result
                     and getattr(self, "_resolved_history_result", None) is not None)):
                return getattr(self, "_resolved_history_result", None)
            self._resolved_history_descriptor = result
            self._resolved_history_result = None
            self._resolving_history = True
            try:
                self._resolved_history_result = resolve_tracking(self.video, result)
                self._tracking_selection_failure = None
                self.source_status.hide()
            except CancelledError:
                from .session_load_io import _current

                if _current.get() is not None:
                    raise
                self._set_tracking_selection_failure(key, "Loading cancelled; no substitute used")
            except Exception as exc:
                detached = getattr(self.video, "_session_detached_tracking", {})
                catalogue = (getattr(self.video, "_session_tracking_catalogue", None)
                             or detached.get("_history_catalogue"))
                state = (catalogue.state(result.identity)
                         if catalogue is not None and result.identity in catalogue.descriptors else "missing")
                category = {"missing": "Missing input", "invalid": "Corrupt input",
                            "cancelled": "Loading cancelled"}.get(state, "Incompatible input")
                self._set_tracking_selection_failure(key, f"{category}: {exc}; no substitute used")
            finally:
                self._resolving_history = False
            return self._resolved_history_result
        self._resolved_history_descriptor = None
        self._resolved_history_result = None
        if result is not None:
            self._tracking_selection_failure = None
            self.source_status.hide()
        elif self._selected_hash and (not failure or failure[0] != key):
            self._set_tracking_selection_failure(
                key, "Revision unavailable for this video; no substitute used")
        return result

    def _set_tracking_selection_failure(self, key, detail):
        self._tracking_selection_failure = (key, detail)
        self.source_status.setText(f"Tracking revision {key[1] or key[0]} — {detail}")
        self.source_status.show()

    def selected_revision_id(self):
        return self._selected_revision

    def selected_revision_mode(self):
        result = self.selected_tracking_result()
        return source_mode(result) if result is not None else None

    def _revision_index(self, selection):
        # Qt's QVariant lookup can compare Python tuple payloads by identity.
        # Restored hashes/UUIDs are equal values, not the original objects.
        # Never show the newest entry as a fallback for a different selection.
        for index in range(self.revision_combo.count()):
            data = self.revision_combo.itemData(index)
            if isinstance(data, (tuple, list)) and tuple(data) == tuple(selection):
                return index
        return -1

    def _select_revision(self, _index):
        key = self.revision_combo.currentData()
        if not key or tuple(key) == (self._selected_hash, self._selected_revision):
            return
        if self.video._active_model3d_worker is not None:
            self.revision_combo.blockSignals(True)
            self.revision_combo.setCurrentIndex(
                self._revision_index((self._selected_hash, self._selected_revision))
            )
            self.revision_combo.blockSignals(False)
            return
        self.pause()
        self._selected_hash, self._selected_revision = key
        self._tracking_selection_failure = None
        self._automatic_revision = False
        self.video._invalidate_model3d_result("Tracking revision changed: build or load its exact sidecar.")
        self.video._refresh_model3d_build_action()
        self.refresh_sidecar()
        self.show_frame(self._frame_index)
        self.stateChanged.emit()

    def refresh_sidecar(self):
        previous = self._refreshing_saved_selection
        self._refreshing_saved_selection = True
        try:
            return self._refresh_sidecar()
        finally:
            self._refreshing_saved_selection = previous

    def _refresh_sidecar(self):
        if hasattr(self, "alignment_controller"):
            self.alignment_controller.refresh()
        self.revision_combo.setEnabled(self.video._active_model3d_worker is None)
        result = self.selected_tracking_result()
        failure = self._tracking_selection_failure
        if failure and failure[0] == (self._selected_hash, self._selected_revision):
            self._set_tracking_selection_failure(*failure)
        else:
            self.source_status.hide()
        self.source_status.setToolTip(
            f"Video SHA-256: {self._video_hash}\nTracking SHA-256: {self._selected_hash}"
        )
        bundle = self.video._model3d_bundle
        if self._sidecar_matches():
            report = bundle.overlap
            bundle_digest = bundle.bundle_sha256
            metadata = bundle.poses.metadata
            exact = metadata.get("tracking_revision_id")
            binding = (
                f"Sidecar uses revision {exact} · {metadata.get('tracking_revision_mode', '')}"
                if exact
                else "Legacy sidecar · numerical match only; revision identity unrecorded"
            )
            self.sidecar_status.setText(
                f"{binding} · {bundle_digest[:16]} · assumed depth remains diagnostic"
            )
            self.sidecar_status.setToolTip(
                f"Tracking SHA-256: {bundle.poses.tracking_result_sha256}\n"
                f"Sidecar SHA-256: {bundle_digest}"
            )
        else:
            report = None
            self.sidecar_status.setText("Sidecar: not built or loaded for this exact revision.")
            self.sidecar_status.setToolTip("")
        if report is not self._report:
            self._report = report
            self.analysis_panel.set_report(report)
        self.export_figure_button.setEnabled(report is not None)
        if report is not None and bundle is not self._figure_bundle:
            from cervical_imu_lab.services.model3d_figures import capture_source

            self._figure_source = capture_source(bundle, result)
            self._figure_bundle = bundle
        self.viewer.overlap_tabs.hide()
        if hasattr(self, "review_controller"):
            self.review_controller.refresh()

    def figure_source(self):
        """Exact frozen source, available only while its sidecar remains compatible."""
        from copy import deepcopy

        if not self._sidecar_matches(verify_content=True) or self._figure_source is None:
            return None
        return deepcopy(self._figure_source)

    def export_figure(self, *, directory=None):
        source = self.figure_source()
        if source is None:
            return None
        if directory is None:
            directory = QFileDialog.getExistingDirectory(self, "Export frozen 3D figure and provenance")
        if not directory:
            return None
        from types import SimpleNamespace

        from cervical_imu_lab.services.model3d_figures import FIGURES

        from .model3d_figure_export import Model3DFigureExportPanel

        panel = Model3DFigureExportPanel(source)
        try:
            panel.preview.set_interference_scale(self.viewer.interference_scale)
            panel.set_figure(tuple(FIGURES)[self.analysis_panel.tabs.currentIndex()])
            panel.preview.metric_selector.setCurrentIndex(self.analysis_panel.metric_selector.currentIndex())
            target = panel.export_to_directory(directory)
            self.exportCompleted.emit(SimpleNamespace(directory=target, figure_id=panel.figure_id,
                                                      source_sha256=source["source_sha256"],
                                                      files=tuple(target.iterdir())))
            return target
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Cannot export 3D figure", str(exc))
            return None
        finally:
            panel.deleteLater()

    def _sidecar_matches(self, *, verify_content=False):
        bundle = self.video._model3d_bundle
        result = self.selected_tracking_result()
        if bundle is None or result is None:
            return False
        if (
            bundle.source_video_sha256 != self.video._video_sha256
            or bundle.poses.tracking_result_sha256 != self._selected_hash
        ):
            return False
        if verify_content:
            from cervical_imu_lab.video.model3d import tracking_result_sha256

            if tracking_result_sha256(result) != self._selected_hash:
                return False
        try:
            assert_tracking_revision_binding(bundle.poses, result)
        except ValueError:
            return False
        return True

    def show_frame(self, index, *, fit=False):
        self.canvas.set_model_contours({})
        times = self.video._timestamps
        if self.video._reader is None or not len(times):
            self.pause()
            self.video_stack.setCurrentWidget(self.empty_video)
            self.viewer.clear_frame("Source video unavailable; no substituted frame.")
            self.analysis_panel.set_frame(None)
            self.time_label.setText("No source frame")
            return
        index = max(0, min(int(index), len(times) - 1))
        try:
            frame = self.video._reader.frame(index)
        except Exception as exc:
            self.pause()
            self.empty_video.setText(f"Frame {index} unavailable: {exc}")
            self.video_stack.setCurrentWidget(self.empty_video)
            self.viewer.clear_frame("Source frame unavailable; no stale pose retained.")
            self.analysis_panel.set_frame(None)
            self.time_label.setText(f"Frame {index} unavailable")
            return
        self._frame_index = index
        self.canvas.set_frame(np.asarray(frame.image_rgb), fit=fit)
        self.canvas.clear_annotations(emit=False)
        self._show_observations(index)
        self.video_stack.setCurrentWidget(self.canvas)
        timestamp = float(frame.timestamp_s)
        if self.video._model3d_bundle is not None and not self._sidecar_matches():
            self.viewer.clear_frame("Sidecar does not match the selected revision; no substituted pose.")
        else:
            self.viewer.show_synchronized_frame(frame_index=index, pts=int(frame.pts), timestamp_s=timestamp)
        self.analysis_panel.set_frame(index, timestamp_s=timestamp)
        for control in (self.timeline, self.frame_selector):
            control.blockSignals(True)
            control.setValue(index)
            control.blockSignals(False)
        self.time_label.setText(f"{timestamp:.3f} s")
        if hasattr(self, "alignment_controller"):
            self.alignment_controller.draw_contours(index)
        if hasattr(self, "review_controller"):
            self.review_controller.refresh()

    def _load_alignment_cad(self):
        self.viewer._browse_cad_source()
        self.video.prepare_model3d_viewer()

    def _show_observations(self, index):
        result = self.selected_tracking_result()
        edges, centers, visibility, confidence, observed, sources = {}, {}, {}, {}, {}, {}
        review_status = {}
        if result is not None:
            matches = np.flatnonzero(np.asarray(result.frame_indices) == index)
            if len(matches):
                row = int(matches[0])
                if self.canvas.image_rgb is not None:
                    from .video_prediction_review import frame_review

                    review_status = frame_review(self, result, row)
                for column, sensor in enumerate(result.sensor_ids):
                    valid = bool(result.valid[row, column])
                    visibility[sensor] = valid
                    if valid and np.isfinite(result.endpoints_xy[row, column]).all():
                        edges[sensor] = result.endpoints_xy[row, column]
                    if valid and np.isfinite(result.centers_xy[row, column]).all():
                        centers[sensor] = result.centers_xy[row, column]
                    confidence[sensor] = float(result.confidence[row, column])
                    if result.endpoint_observed is not None:
                        observed[sensor] = result.endpoint_observed[row, column]
                    if result.observation_source is not None:
                        sources[sensor] = result.observation_source[row, column]
        for sensor, (edge, center) in editable_observations(self, index).items():
            edges[sensor], centers[sensor] = edge, center
            visibility[sensor] = True
            observed[sensor] = (True, True)
            sources[sensor] = self.video._corrections[index][sensor]["source"]
            review_status[sensor] = {
                "points": edge,
                "status": ["blue" if sources[sensor] == "investigator_reviewed_keyframe" else "yellow"] * 2,
                "tooltip": f"{sensor} · frame {index} · {sources[sensor]}; retrack to update calculations.",
                "disagreement": False,
            }
        self.canvas.set_tracking_overlay(
            edges,
            centers=centers,
            visibility=visibility,
            confidence=confidence,
            endpoint_observed=observed,
            observation_source=sources,
            review_status=review_status,
        )

    def _event_seek(self, index):
        self.pause()
        self.show_frame(index)

    def _toggle_playback(self):
        if self._playing:
            self.pause()
        elif self.video._reader is not None and len(self.video._timestamps):
            self.video.pause_playback()
            self._playing = True
            self.review_controller.refresh()
            self.play_button.setText("Pause")
            self._schedule_next()

    def _schedule_next(self):
        times = self.video._timestamps
        if self._frame_index + 1 >= len(times):
            self.pause()
            return
        delay = float(times[self._frame_index + 1]) - float(times[self._frame_index])
        self._timer.start(max(1, round(1000 * delay / float(self.speed_combo.currentData()))))

    def _advance(self):
        if self._playing:
            self.show_frame(self._frame_index + 1)
            if self._playing:
                self._schedule_next()

    def pause(self):
        self._timer.stop()
        self._playing = False
        self.play_button.setText("Play")
        if hasattr(self, "review_controller"):
            self.review_controller.refresh()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        self.video.pause_playback()
        self.refresh_sources()
        self.refresh_current_frame()

    def refresh_current_frame(self):
        self.show_frame(self._frame_index, fit=True)

    def restore_display_settings(self, settings):
        self.viewer.set_display_settings(settings)
        # Session loading blocks Qt signals while installing the saved view.
        self.analysis_panel.set_interference_scale(self.viewer.interference_scale)

    def hideEvent(self, event):  # noqa: N802
        self.pause()
        super().hideEvent(event)

    def session_state(self):
        return {
            "tracking_sha256": self._selected_hash,
            "tracking_revision_id": self._selected_revision,
            "tracking_mode": self.selected_revision_mode(),
            "video_sha256": self._video_hash,
            "frame_index": self._frame_index,
            "view_sizes": self.view_splitter.sizes(),
            "panel_sizes": self.vertical_splitter.sizes(),
            "setup_collapsed": self.setup.is_collapsed,
            "camera_collapsed": self.camera.is_collapsed,
            "analysis_collapsed": self.analysis.is_collapsed,
            "display_settings": self.viewer.display_settings(),
            "model_alignment": self.alignment_controller.session_state(),
        }

    def restore_state(self, state):
        if not isinstance(state, Mapping):
            return
        self.pause()
        self._selected_hash = state.get("tracking_sha256")
        self._automatic_revision = self._selected_hash is None
        self._selected_revision = state.get("tracking_revision_id")
        self._video_hash = self.video._video_sha256
        self.refresh_sources()
        if state.get("video_sha256") not in (None, self.video._video_sha256):
            self._sources = {}  # Retain requested identity, but never bind to a different movie.
        self._frame_index = max(0, int(state.get("frame_index", 0)))
        for splitter, name in ((self.view_splitter, "view_sizes"), (self.vertical_splitter, "panel_sizes")):
            sizes = state.get(name)
            if (
                isinstance(sizes, (list, tuple))
                and len(sizes) == 2
                and all(isinstance(n, int) and n >= 0 for n in sizes)
            ):
                splitter.setSizes(list(sizes))
        for card, name in (
            (self.setup, "setup_collapsed"),
            (self.camera, "camera_collapsed"),
            (self.analysis, "analysis_collapsed"),
        ):
            card.set_collapsed(bool(state.get(name, card.is_collapsed)))
        self.restore_display_settings(state.get("display_settings", {}))
        self.alignment_controller.restore_state(state.get("model_alignment", {}))
        self.refresh_sidecar()

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self.pause()
        self.review_controller.shutdown()
        self._source_refresh_timer.stop()
        for signal in (self.video.trackingCompleted, self.video.mappingAvailabilityChanged):
            try:
                signal.disconnect(self._schedule_source_refresh)
            except (RuntimeError, TypeError):
                pass  # Shutdown can be called again during window teardown.
