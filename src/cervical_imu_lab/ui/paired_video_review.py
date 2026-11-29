"""Reusable side-by-side scientific review of paired video-processing branches."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QMouseEvent, QTransform, QWheelEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.ui.style import COLORS
from cervical_imu_lab.ui.video_canvas import VideoAnnotationCanvas

from .model3d_viewer import Model3DPoseProvider, Model3DViewer

BranchId = Literal["A", "B"]


class _SynchronizedAnnotationCanvas(VideoAnnotationCanvas):
    """Annotation canvas that reports user zoom/pan intent to its pair."""

    viewIntentChanged = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_fit_scale = 1.0

    def _normalized_view_center(self) -> tuple[float, float] | None:
        if self.image_rgb is None:
            return None
        height, width = self.image_rgb.shape[:2]
        center = self.mapToScene(self.viewport().rect().center())
        return (
            float(np.clip(float(center.x()) / float(width), 0.0, 1.0)),
            float(np.clip(float(center.y()) / float(height), 0.0, 1.0)),
        )

    @property
    def fit_relative_zoom(self) -> float:
        scale = abs(float(self.transform().m11()))
        return scale / max(self._last_fit_scale, np.finfo(float).eps)

    def _emit_view_intent(self) -> None:
        self.viewIntentChanged.emit(
            {
                "fit_relative_zoom": self.fit_relative_zoom,
                "normalized_center": self._normalized_view_center(),
                # Retained for diagnostics only.  Raw scrollbar values are not
                # transferred because they depend on viewport dimensions.
                "horizontal": self.horizontalScrollBar().value(),
                "vertical": self.verticalScrollBar().value(),
            }
        )

    def fit_frame(self) -> None:
        if self.image_rgb is not None:
            height, width = self.image_rgb.shape[:2]
            self.scene().setSceneRect(QRectF(0.0, 0.0, float(width), float(height)))
        super().fit_frame()
        self._last_fit_scale = abs(float(self.transform().m11()))
        self._emit_view_intent()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt API
        super().wheelEvent(event)
        self._emit_view_intent()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt API
        before = (self.horizontalScrollBar().value(), self.verticalScrollBar().value())
        super().mouseMoveEvent(event)
        after = (self.horizontalScrollBar().value(), self.verticalScrollBar().value())
        if after != before:
            self._emit_view_intent()


class _BranchPane(QFrame):
    def __init__(self, branch_id: BranchId, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        self.branch_id = branch_id
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self.profile_label = QLabel(f"{branch_id} · profile not selected")
        self.profile_label.setObjectName(f"pairedVideoProfile{branch_id}")
        self.profile_label.setStyleSheet(
            f"font-weight: 650; color: {COLORS['navy']}; padding: 3px 5px;"
        )
        header.addWidget(self.profile_label, 1)
        self.view_mode_combo: QComboBox | None = None
        if branch_id == "B":
            self.view_mode_combo = QComboBox()
            self.view_mode_combo.setObjectName("pairedReviewBViewMode")
            self.view_mode_combo.addItem("Video B", "video")
            self.view_mode_combo.addItem("3-D model", "model3d")
            self.view_mode_combo.setToolTip(
                "Switch only the B display. The source PTS timeline remains shared; "
                "viewer camera controls never affect scientific overlap calculations."
            )
            header.addWidget(self.view_mode_combo)
        layout.addLayout(header)

        self.content_stack = QStackedWidget()
        self.stack = QStackedWidget()
        self.canvas = _SynchronizedAnnotationCanvas()
        self.canvas.setObjectName(f"pairedVideoCanvas{branch_id}")
        self.canvas.set_editable(False)
        self.canvas.set_mapping_enabled(False)
        self.empty_label = QLabel(f"Branch {branch_id}: no frame observation")
        self.empty_label.setObjectName(f"pairedVideoGap{branch_id}")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.empty_label.setStyleSheet(
            f"color: {COLORS['muted']}; background: #F2F6FA; padding: 18px;"
        )
        self.stack.addWidget(self.canvas)
        self.stack.addWidget(self.empty_label)
        self.stack.setCurrentWidget(self.empty_label)
        self.content_stack.addWidget(self.stack)
        self.model_viewer: Model3DViewer | None = None
        if branch_id == "B":
            self.model_viewer = Model3DViewer()
            self.content_stack.addWidget(self.model_viewer)
            assert self.view_mode_combo is not None
            self.view_mode_combo.currentIndexChanged.connect(self._view_mode_changed)
        layout.addWidget(self.content_stack, 1)

    def _view_mode_changed(self, _index: int) -> None:
        if self.view_mode_combo is None or self.model_viewer is None:
            return
        model_mode = str(self.view_mode_combo.currentData()) == "model3d"
        self.content_stack.setCurrentWidget(self.model_viewer if model_mode else self.stack)

    @property
    def view_mode(self) -> str:
        if self.view_mode_combo is None:
            return "video"
        return str(self.view_mode_combo.currentData() or "video")

    def set_view_mode(self, mode: str) -> None:
        normalized = str(mode).strip().lower()
        if normalized not in {"video", "model3d"}:
            raise ValueError("B view mode must be 'video' or 'model3d'")
        if self.view_mode_combo is None:
            if normalized != "video":
                raise ValueError("only branch B supports the 3-D model view")
            return
        index = self.view_mode_combo.findData(normalized)
        self.view_mode_combo.setCurrentIndex(index)

    @property
    def has_frame(self) -> bool:
        return self.stack.currentWidget() is self.canvas

    def set_frame(self, image_rgb: np.ndarray | None, *, fit: bool = False) -> None:
        # A missing branch stays visibly missing.  Never borrow the paired
        # branch image or retain an overlay from an earlier source frame.
        self.canvas.clear_annotations(emit=False)
        if image_rgb is None:
            self.stack.setCurrentWidget(self.empty_label)
            return
        self.canvas.set_frame(image_rgb, fit=fit)
        self.stack.setCurrentWidget(self.canvas)


class PairedVideoReviewWidget(QWidget):
    """Two independent annotation canvases under one parent-owned timeline.

    The widget intentionally contains no timer, slider or interpolation logic.
    A parent controller supplies matching source observations with
    :meth:`set_branch_frames` and can connect external controls through the
    ``shared*Requested`` signals.  Branch overlays are always replaced as a
    complete frame-local observation, so gaps cannot inherit stale geometry.
    """

    branchAnnotationChanged = Signal(str)
    branchEdgeChanged = Signal(str, str, object, object)
    branchImagePointClicked = Signal(str, object)
    sharedSeekRequested = Signal(int)
    sharedStepRequested = Signal(int)
    sharedPlaybackRequested = Signal(bool)
    viewIntentChanged = Signal(str, object)
    bViewModeChanged = Signal(str)
    cadSourceSelected = Signal(str)
    cadRegistrationChanged = Signal(object)
    cadPickRequested = Signal(str)
    cadRegistrationSaveRequested = Signal(object)
    cadRegistrationReviewRequested = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pairedVideoReview")
        self._synchronizing_view = False
        self._frame_index: int | None = None
        self._pts: int | None = None
        self._timestamp_s: float | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.synchronized_position_label = QLabel()
        self.synchronized_position_label.setObjectName("pairedVideoSynchronizedPosition")
        self.synchronized_position_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.synchronized_position_label.setStyleSheet(
            f"color: {COLORS['muted']}; font-weight: 600; padding: 2px;"
        )
        self.synchronized_position_label.hide()
        root.addWidget(self.synchronized_position_label)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setObjectName("pairedVideoSplitter")
        self._pane_a = _BranchPane("A")
        self._pane_b = _BranchPane("B")
        self.splitter.addWidget(self._pane_a)
        self.splitter.addWidget(self._pane_b)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes((600, 600))
        root.addWidget(self.splitter, 1)

        self.canvas_a = self._pane_a.canvas
        self.canvas_b = self._pane_b.canvas
        self.profile_label_a = self._pane_a.profile_label
        self.profile_label_b = self._pane_b.profile_label
        self.b_view_mode_combo = self._pane_b.view_mode_combo
        self.model_viewer = self._pane_b.model_viewer
        assert self.b_view_mode_combo is not None and self.model_viewer is not None
        self.b_view_mode_combo.currentIndexChanged.connect(
            lambda _index: self.bViewModeChanged.emit(self.b_view_mode())
        )
        self.model_viewer.cadSourceSelected.connect(self.cadSourceSelected)
        self.model_viewer.cadRegistrationChanged.connect(self.cadRegistrationChanged)
        self.model_viewer.cadPickRequested.connect(self.cadPickRequested)
        self.model_viewer.cadRegistrationSaveRequested.connect(
            self.cadRegistrationSaveRequested
        )
        self.model_viewer.cadRegistrationReviewRequested.connect(
            self.cadRegistrationReviewRequested
        )
        self._connect_branch("A", self.canvas_a)
        self._connect_branch("B", self.canvas_b)

    def _connect_branch(self, branch: BranchId, canvas: _SynchronizedAnnotationCanvas) -> None:
        canvas.annotationChanged.connect(lambda branch=branch: self.branchAnnotationChanged.emit(branch))
        canvas.edgeChanged.connect(
            lambda sensor, lower, upper, branch=branch: self.branchEdgeChanged.emit(
                branch, sensor, lower, upper
            )
        )
        canvas.imagePointClicked.connect(
            lambda point, branch=branch: self.branchImagePointClicked.emit(branch, point)
        )
        canvas.viewIntentChanged.connect(
            lambda intent, branch=branch: self._apply_paired_view_intent(branch, intent)
        )
        canvas.horizontalScrollBar().valueChanged.connect(
            lambda _value, canvas=canvas: canvas._emit_view_intent()
        )
        canvas.verticalScrollBar().valueChanged.connect(
            lambda _value, canvas=canvas: canvas._emit_view_intent()
        )

    def _pane(self, branch: BranchId | str) -> _BranchPane:
        normalized = str(branch).strip().upper()
        if normalized == "A":
            return self._pane_a
        if normalized == "B":
            return self._pane_b
        raise ValueError("paired video branch must be 'A' or 'B'")

    def set_profile_labels(self, profile_a: str, profile_b: str) -> None:
        self.profile_label_a.setText(f"A · {str(profile_a).strip() or 'unnamed profile'}")
        self.profile_label_b.setText(f"B · {str(profile_b).strip() or 'unnamed profile'}")

    def b_view_mode(self) -> str:
        return self._pane_b.view_mode

    def set_b_view_mode(self, mode: str) -> None:
        self._pane_b.set_view_mode(mode)

    def set_model_pose_provider(self, provider: Model3DPoseProvider | object | None) -> None:
        assert self.model_viewer is not None
        self.model_viewer.set_pose_provider(provider)

    def set_model_meshes(self, meshes: Mapping[str, object] | None) -> None:
        assert self.model_viewer is not None
        self.model_viewer.set_meshes(meshes)

    def set_model_pose_assumptions_summary(self, summary: str) -> None:
        assert self.model_viewer is not None
        self.model_viewer.set_pose_assumptions_summary(summary)

    def clear_model_context(self) -> None:
        assert self.model_viewer is not None
        self.model_viewer.set_pose_provider(None)
        self.model_viewer.set_meshes(None)
        self.model_viewer.set_overlap_report(None)
        self.set_b_view_mode("video")

    def set_synchronized_position(
        self,
        *,
        frame_index: int | None = None,
        pts: int | None = None,
        timestamp_s: float | None = None,
    ) -> None:
        if frame_index is not None and frame_index < 0:
            raise ValueError("shared frame index cannot be negative")
        if timestamp_s is not None and not np.isfinite(timestamp_s):
            raise ValueError("shared presentation timestamp must be finite")
        self._frame_index = None if frame_index is None else int(frame_index)
        self._pts = None if pts is None else int(pts)
        self._timestamp_s = None if timestamp_s is None else float(timestamp_s)
        fields: list[str] = []
        if self._frame_index is not None:
            fields.append(f"frame {self._frame_index}")
        if self._pts is not None:
            fields.append(f"PTS {self._pts}")
        if self._timestamp_s is not None:
            fields.append(f"{self._timestamp_s:.6f} s")
        self.synchronized_position_label.setText(" · ".join(fields))
        self.synchronized_position_label.setVisible(bool(fields))
        assert self.model_viewer is not None
        if not getattr(self, "external_model_playback", False):
            self.model_viewer.show_synchronized_frame(
                frame_index=self._frame_index,
                pts=self._pts,
                timestamp_s=self._timestamp_s,
            )

    def synchronized_position(self) -> tuple[int | None, int | None, float | None]:
        return self._frame_index, self._pts, self._timestamp_s

    def set_branch_frame(
        self,
        branch: BranchId | str,
        image_rgb: np.ndarray | None,
        *,
        fit: bool = False,
    ) -> None:
        self._pane(branch).set_frame(image_rgb, fit=fit)

    def branch_has_frame(self, branch: BranchId | str) -> bool:
        return self._pane(branch).has_frame

    def set_branch_frames(
        self,
        frame_a_rgb: np.ndarray | None,
        frame_b_rgb: np.ndarray | None,
        *,
        fit: bool = False,
        frame_index: int | None = None,
        pts: int | None = None,
        timestamp_s: float | None = None,
    ) -> None:
        self._synchronizing_view = True
        try:
            self._pane_a.set_frame(frame_a_rgb, fit=fit)
            self._pane_b.set_frame(frame_b_rgb, fit=fit)
        finally:
            self._synchronizing_view = False
        self.set_synchronized_position(
            frame_index=frame_index,
            pts=pts,
            timestamp_s=timestamp_s,
        )
        if fit:
            self.fit_both()

    def set_branch_observations(
        self,
        branch: BranchId | str,
        edges: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None,
        *,
        centers: Mapping[str, Sequence[float]] | None = None,
        visibility: Mapping[str, bool] | None = None,
        confidence: Mapping[str, float] | None = None,
        endpoint_observed: Mapping[str, Sequence[bool]] | None = None,
        observation_source: Mapping[str, str] | None = None,
    ) -> None:
        pane = self._pane(branch)
        # set_tracking_overlay is incremental in the base editor.  Clear first
        # so absent holders remain absent instead of inheriting a prior frame.
        pane.canvas.clear_annotations(emit=False)
        pane.canvas.set_tracking_overlay(
            dict(edges or {}),
            centers=centers,
            visibility=visibility,
            confidence=confidence,
            endpoint_observed=endpoint_observed,
            observation_source=observation_source,
        )

    def clear_branch_observations(self, branch: BranchId | str) -> None:
        self._pane(branch).canvas.clear_annotations(emit=False)

    def branch_observation_snapshot(self, branch: BranchId | str) -> dict[str, Any]:
        canvas = self._pane(branch).canvas
        return {
            "edges": canvas.annotation_edges(),
            "centers": {key: value.copy() for key, value in canvas._centers.items()},
            "visibility": dict(canvas._visibility),
            "confidence": dict(canvas._confidence),
            "endpoint_observed": dict(canvas._endpoint_observed),
            "observation_source": dict(canvas._observation_source),
        }

    def set_editable(self, branch: BranchId | str, editable: bool) -> None:
        self._pane(branch).canvas.set_editable(editable)

    def set_overlay_visibility(
        self,
        *,
        edges: bool | None = None,
        centers: bool | None = None,
        chain: bool | None = None,
        labels: bool | None = None,
    ) -> None:
        for canvas in (self.canvas_a, self.canvas_b):
            canvas.set_overlay_visibility(
                edges=edges,
                centers=centers,
                chain=chain,
                labels=labels,
            )

    def fit_both(self) -> None:
        if not self._pane_a.has_frame and not self._pane_b.has_frame:
            return
        self._synchronizing_view = True
        try:
            # Each pane obtains its own fit scale.  This is required when the
            # splitter panes or prepared images have unequal dimensions.
            panes = (self._pane_a,) if self.b_view_mode() == "model3d" else (
                self._pane_a,
                self._pane_b,
            )
            for pane in panes:
                if pane.has_frame:
                    pane.canvas.fit_frame()
        finally:
            self._synchronizing_view = False

    def synchronize_view_from(self, branch: BranchId | str) -> None:
        pane = self._pane(branch)
        pane.canvas._emit_view_intent()

    def _apply_paired_view_intent(self, source_branch: str, intent: object) -> None:
        if self._synchronizing_view:
            return
        payload = dict(intent)  # type: ignore[arg-type]
        source = self._pane(source_branch).canvas
        target_branch = "B" if source_branch == "A" else "A"
        if self.b_view_mode() == "model3d" and (
            source_branch == "B" or target_branch == "B"
        ):
            # Orbiting the model and panning the video are deliberately
            # independent view-only operations. Scientific overlap always
            # remains in the fixed acquisition-camera projection.
            self.viewIntentChanged.emit(source_branch, {"source": source, **payload})
            return
        target = self._pane(target_branch).canvas
        self._synchronizing_view = True
        try:
            zoom = float(payload.get("fit_relative_zoom", 1.0))
            if not np.isfinite(zoom) or zoom <= 0.0:
                raise ValueError("paired view zoom intent must be positive and finite")
            desired_scale = target._last_fit_scale * zoom
            target.setTransform(QTransform().scale(desired_scale, desired_scale))
            normalized_center = payload.get("normalized_center")
            if normalized_center is not None and target.image_rgb is not None:
                normalized_x, normalized_y = (float(value) for value in normalized_center)
                height, width = target.image_rgb.shape[:2]
                # QGraphicsView otherwise clamps centreOn according to raw
                # scrollbar extent.  Add view-only margins so unequal panes
                # can share an exact normalized centre without changing the
                # image, observations, or prepared-coordinate system.
                half_view_width = target.viewport().width() / (2.0 * desired_scale)
                half_view_height = target.viewport().height() / (2.0 * desired_scale)
                target.scene().setSceneRect(
                    QRectF(
                        -half_view_width,
                        -half_view_height,
                        float(width) + 2.0 * half_view_width,
                        float(height) + 2.0 * half_view_height,
                    )
                )
                target.centerOn(normalized_x * width, normalized_y * height)
        finally:
            self._synchronizing_view = False
        self.viewIntentChanged.emit(source_branch, {"source": source, **payload})

    def request_shared_seek(self, frame_index: int) -> None:
        if frame_index < 0:
            raise ValueError("requested shared frame cannot be negative")
        self.sharedSeekRequested.emit(int(frame_index))

    def request_shared_step(self, frame_delta: int) -> None:
        if frame_delta == 0:
            raise ValueError("shared playback step cannot be zero")
        self.sharedStepRequested.emit(int(frame_delta))

    def request_shared_playback(self, playing: bool) -> None:
        self.sharedPlaybackRequested.emit(bool(playing))

    def shutdown(self) -> None:
        if self.model_viewer is not None:
            self.model_viewer.shutdown()


__all__ = ["PairedVideoReviewWidget"]
