"""Optional synchronized 3-D holder-model viewer.

This module is deliberately a *read-only diagnostic sidecar*.  It consumes a
frame-local pose provider and STEP-derived render meshes, but it never writes
back to video observations, tracking results, synchronization or IMU data.
The narrow protocol keeps the UI independent from the scientific 2.5-D/3-D
implementation and makes the no-stale-carry-forward rule testable without a
VTK runtime.
"""

from __future__ import annotations

import os
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.ui.style import COLORS

_EVIDENCE_STATES = frozenset({"observed", "tracker_derived", "model_only", "missing"})
_SUSCEPTIBILITY_STATES = frozenset(
    {
        "clear",
        "near_overlap",
        "projected_overlap",
        "order_ambiguous",
        "high_susceptibility",
        "indeterminate",
        "model_inconsistent",
    }
)


@dataclass(frozen=True)
class HolderModelPose:
    """One frame-local holder transform supplied by the scientific sidecar.

    ``transform`` maps the holder-local STEP coordinate system into the viewer
    scene.  A model-only transform may be rendered as a translucent wireframe,
    but is never relabelled as an observation.  Missing poses must not contain a
    transform and are hidden rather than carried forward.
    """

    holder_id: str
    transform: np.ndarray | None
    evidence_state: str
    susceptibility: str = "indeterminate"
    confidence: float | None = None
    overlaps_with: tuple[str, ...] = ()
    diagnostic: str = ""
    sensor_center_xyz: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        holder_id = str(self.holder_id).strip()
        evidence = str(self.evidence_state).strip().lower()
        susceptibility = str(self.susceptibility).strip().lower()
        if not holder_id:
            raise ValueError("holder model pose requires a non-empty holder id")
        if evidence not in _EVIDENCE_STATES:
            raise ValueError(f"unsupported 3-D evidence state: {self.evidence_state!r}")
        if susceptibility not in _SUSCEPTIBILITY_STATES:
            raise ValueError(f"unsupported 3-D susceptibility state: {self.susceptibility!r}")
        if evidence == "missing" and self.transform is not None:
            raise ValueError("missing holder poses cannot retain a stale transform")
        if self.transform is not None:
            transform = np.asarray(self.transform, dtype=np.float64)
            if transform.shape != (4, 4) or not np.isfinite(transform).all():
                raise ValueError("holder transform must be a finite 4x4 matrix")
            object.__setattr__(self, "transform", transform.copy())
        if self.confidence is not None:
            confidence = float(self.confidence)
            if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
                raise ValueError("holder model confidence must be within [0, 1]")
            object.__setattr__(self, "confidence", confidence)
        if self.sensor_center_xyz is not None:
            centre = np.asarray(self.sensor_center_xyz, dtype=float)
            if centre.shape != (3,) or not np.isfinite(centre).all():
                raise ValueError("model sensor centre must be a finite XYZ point")
            object.__setattr__(self, "sensor_center_xyz", tuple(float(v) for v in centre))
        object.__setattr__(self, "holder_id", holder_id)
        object.__setattr__(self, "evidence_state", evidence)
        object.__setattr__(self, "susceptibility", susceptibility)
        object.__setattr__(
            self,
            "overlaps_with",
            tuple(str(value).strip() for value in self.overlaps_with if str(value).strip()),
        )


@dataclass(frozen=True)
class Model3DFrame:
    """Complete replacement state for one synchronized source frame."""

    frame_index: int
    pts: int | None
    timestamp_s: float | None
    holders: Mapping[str, HolderModelPose] = field(default_factory=dict)
    overlap_events: tuple[str, ...] = ()
    status: str = ""
    pose_mode: str = "planar_2_5d"
    component_status: Mapping[str, str] = field(default_factory=dict)
    pose_assumptions_summary: str = ""
    mm_per_scene_unit: float | None = None

    def __post_init__(self) -> None:
        if self.mm_per_scene_unit is not None and (
            not np.isfinite(self.mm_per_scene_unit) or self.mm_per_scene_unit <= 0
        ):
            raise ValueError("display metric scale must be finite and positive")
        if int(self.frame_index) < 0:
            raise ValueError("3-D model frame index cannot be negative")
        if self.timestamp_s is not None and not np.isfinite(float(self.timestamp_s)):
            raise ValueError("3-D model frame timestamp must be finite")
        pose_mode = str(self.pose_mode).strip().lower()
        if pose_mode not in {"planar_2_5d", "calibrated_3d"}:
            raise ValueError("pose mode must be 'planar_2_5d' or 'calibrated_3d'")
        normalized: dict[str, HolderModelPose] = {}
        for key, value in dict(self.holders).items():
            pose = _coerce_holder_pose(str(key), value)
            normalized[pose.holder_id] = pose
        object.__setattr__(self, "frame_index", int(self.frame_index))
        object.__setattr__(self, "pts", None if self.pts is None else int(self.pts))
        object.__setattr__(
            self,
            "timestamp_s",
            None if self.timestamp_s is None else float(self.timestamp_s),
        )
        object.__setattr__(self, "holders", normalized)
        object.__setattr__(self, "pose_mode", pose_mode)
        object.__setattr__(
            self,
            "component_status",
            {str(key): str(value) for key, value in dict(self.component_status).items()},
        )
        object.__setattr__(
            self,
            "overlap_events",
            tuple(str(value).strip() for value in self.overlap_events if str(value).strip()),
        )


@runtime_checkable
class Model3DPoseProvider(Protocol):
    """Minimal bridge from the scientific model sidecar into the UI."""

    def frame_for(
        self,
        *,
        frame_index: int | None,
        pts: int | None,
        timestamp_s: float | None,
    ) -> Model3DFrame | Mapping[str, Any] | None:
        """Return a complete state for exactly this source position, or ``None``."""


class Model3DSeriesPoseProvider:
    """Structural adapter for the core pose-series and overlap-report sidecars.

    The adapter intentionally reads only immutable arrays. It has no reference
    to a ``TrackingResult`` or IMU object and therefore cannot feed model
    diagnostics back into either primary result.
    """

    def __init__(
        self, pose_series: object, overlap_report: object | None = None, *, cad_asset: object | None = None
    ) -> None:
        required = (
            "sensor_ids",
            "frame_indices",
            "presentation_pts",
            "timestamps_s",
            "model_matrices",
            "pose_available",
            "evidence",
            "configuration",
            "component_provenance",
        )
        missing = [name for name in required if not hasattr(pose_series, name)]
        if missing:
            raise TypeError(f"model pose series is missing: {', '.join(missing)}")
        if overlap_report is not None:
            pose_hash = getattr(pose_series, "pose_series_sha256", None)
            report_pose_hash = getattr(overlap_report, "pose_series_sha256", None)
            if (pose_hash is not None or report_pose_hash is not None) and (
                pose_hash is None or report_pose_hash is None or str(pose_hash) != str(report_pose_hash)
            ):
                raise ValueError("overlap report is bound to another model-pose series")
            pose_frames = np.asarray(pose_series.frame_indices, dtype=np.int64)
            report_frames = np.asarray(overlap_report.frame_indices, dtype=np.int64)
            if not np.array_equal(pose_frames, report_frames):
                raise ValueError("overlap report frame identity does not match the pose series")
            if hasattr(overlap_report, "timestamps_s"):
                pose_times = np.asarray(pose_series.timestamps_s, dtype=float)
                report_times = np.asarray(overlap_report.timestamps_s, dtype=float)
                if not np.array_equal(pose_times, report_times):
                    raise ValueError("overlap report PTS timeline does not match the pose series")
            sensor_ids = {str(value) for value in pose_series.sensor_ids}
            if any(
                str(sensor_a) not in sensor_ids or str(sensor_b) not in sensor_ids
                for sensor_a, sensor_b in overlap_report.sensor_pairs
            ):
                raise ValueError("overlap report contains a holder outside the pose series")
        self.pose_series = pose_series
        self._mm_per_scene_unit = None
        # Simplified alignment uses the frozen common-reference scale for every
        # holder/frame. Never derive a ruler from an individual mapped edge.
        if getattr(pose_series.configuration, "projection_plane", None) is not None:
            scales = np.asarray(getattr(pose_series, "apparent_scale_px_per_mm", []), dtype=float)
            available = np.asarray(pose_series.pose_available, dtype=bool)
            if scales.shape == available.shape:
                values = scales[available]
                if (
                    values.size and np.isfinite(values).all() and np.all(values > 0)
                    and np.allclose(values, values[0], rtol=1e-10, atol=0)
                ):
                    self._mm_per_scene_unit = 1.0 / float(values[0])
        self._sensor_center_local = None
        self._sensor_centres = json.loads(getattr(pose_series, "metadata", {}).get("sensor_centres_mm", "{}"))
        landmark = getattr(getattr(pose_series, "registration", None), "sensor_center_landmark", None)
        if cad_asset is not None and landmark:
            if str(cad_asset.asset_sha256) != str(pose_series.cad_asset_sha256):
                raise ValueError("sensor-centre CAD asset does not match the pose series")
            self._sensor_center_local = np.asarray(cad_asset.landmark(landmark).point_mm, dtype=float)
        self.overlap_report = overlap_report
        self._frame_to_row = {
            int(frame): row for row, frame in enumerate(np.asarray(pose_series.frame_indices, dtype=np.int64))
        }

    @staticmethod
    def _holder_susceptibility(statuses: Sequence[str]) -> str:
        values = {str(value) for value in statuses}
        if "high_susceptibility_order_unknown" in values:
            return "high_susceptibility"
        if "projected_overlap_order_unknown" in values:
            return "projected_overlap"
        if values & {"model_only_indeterminate", "raster_limit_indeterminate", "missing"}:
            return "indeterminate"
        return "clear" if values <= {"clear", "near_overlap"} else "indeterminate"

    def _overlap_for_row(
        self, frame_index: int
    ) -> tuple[dict[str, str], dict[str, tuple[str, ...]], tuple[str, ...], str]:
        report = self.overlap_report
        if report is None:
            return {}, {}, (), "Overlap sidecar not supplied"
        rows = np.flatnonzero(np.asarray(report.frame_indices, dtype=np.int64) == frame_index)
        if not rows.size:
            return {}, {}, (), "Overlap sidecar has no matching frame"
        row = int(rows[0])
        statuses_by_holder: dict[str, list[str]] = {}
        partners: dict[str, list[str]] = {}
        messages: list[str] = []
        statuses = np.asarray(report.status)
        measured = np.asarray(report.measured_pair, dtype=bool)
        model_only = np.asarray(report.model_only_pair, dtype=bool)
        covered_a = np.asarray(report.covered_edge_fraction_a, dtype=float)
        covered_b = np.asarray(report.covered_edge_fraction_b, dtype=float)
        for column, pair in enumerate(report.sensor_pairs):
            sensor_a, sensor_b = (str(value) for value in pair)
            status = str(statuses[row, column])
            statuses_by_holder.setdefault(sensor_a, []).append(status)
            statuses_by_holder.setdefault(sensor_b, []).append(status)
            if status not in {"clear", "near_overlap", "missing"}:
                partners.setdefault(sensor_a, []).append(sensor_b)
                partners.setdefault(sensor_b, []).append(sensor_a)
                evidence = (
                    "measured"
                    if measured[row, column]
                    else "model-only"
                    if model_only[row, column]
                    else "indeterminate"
                )
                fractions = (covered_a[row, column], covered_b[row, column])
                maximum = float(np.nanmax(fractions)) if np.isfinite(fractions).any() else float("nan")
                fraction_text = f" · covered edge {maximum:.1%}" if np.isfinite(maximum) else ""
                messages.append(f"{sensor_a}/{sensor_b}: {status} ({evidence}{fraction_text})")
        susceptibility = {
            holder: self._holder_susceptibility(holder_statuses)
            for holder, holder_statuses in statuses_by_holder.items()
        }
        validation_state = str(getattr(report.thresholds, "validation_state", "unknown"))
        return (
            susceptibility,
            {key: tuple(values) for key, values in partners.items()},
            tuple(messages),
            f"overlap thresholds={validation_state}",
        )

    def frame_for(
        self,
        *,
        frame_index: int | None,
        pts: int | None,
        timestamp_s: float | None,
    ) -> Model3DFrame | None:
        if frame_index is None or int(frame_index) not in self._frame_to_row:
            return None
        frame_index = int(frame_index)
        row = self._frame_to_row[frame_index]
        series = self.pose_series
        series_pts = int(np.asarray(series.presentation_pts, dtype=np.int64)[row])
        series_timestamp = float(np.asarray(series.timestamps_s, dtype=float)[row])
        if pts is not None and int(pts) != series_pts:
            raise ValueError("model pose PTS does not match the synchronized source-video PTS")
        if timestamp_s is not None and not np.isclose(
            float(timestamp_s), series_timestamp, rtol=0.0, atol=1e-6
        ):
            raise ValueError("model pose timestamp does not match the synchronized source-video PTS")
        susceptibility, partners, events, overlap_status = self._overlap_for_row(frame_index)
        holders: dict[str, HolderModelPose] = {}
        matrices = np.asarray(series.model_matrices, dtype=float)
        available = np.asarray(series.pose_available, dtype=bool)
        evidence = np.asarray(series.evidence)
        for column, holder_id in enumerate(series.sensor_ids):
            holder = str(holder_id)
            has_pose = bool(available[row, column])
            centre = self._sensor_centres.get(holder, self._sensor_center_local)
            holders[holder] = HolderModelPose(
                holder_id=holder,
                transform=matrices[row, column] if has_pose else None,
                evidence_state=str(evidence[row, column]),
                susceptibility=susceptibility.get(holder, "indeterminate"),
                overlaps_with=partners.get(holder, ()),
                sensor_center_xyz=(
                    tuple((matrices[row, column] @ np.append(centre, 1.0))[:3])
                    if has_pose and centre is not None else None
                ),
            )
        configuration = series.configuration
        assumptions = (
            f"pose={getattr(configuration, 'mode', 'planar_2_5d')} · "
            f"fixed pitch={np.rad2deg(float(configuration.fixed_pitch_rad)):.3f}° · "
            f"fixed yaw={np.rad2deg(float(configuration.fixed_yaw_rad)):.3f}° · "
            f"depth={float(configuration.default_depth_px):.3f} px (assumed)"
        )
        return Model3DFrame(
            frame_index=frame_index,
            pts=series_pts,
            timestamp_s=series_timestamp,
            holders=holders,
            overlap_events=events,
            status=overlap_status,
            pose_mode=str(getattr(configuration, "mode", "planar_2_5d")),
            component_status=dict(series.component_provenance),
            pose_assumptions_summary=assumptions,
            mm_per_scene_unit=self._mm_per_scene_unit,
        )


def _mapping_or_attributes(value: object) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    fields = (
        "holder_id",
        "transform",
        "evidence_state",
        "susceptibility",
        "confidence",
        "overlaps_with",
        "diagnostic",
        "sensor_center_xyz",
    )
    return {name: getattr(value, name) for name in fields if hasattr(value, name)}


def _coerce_holder_pose(holder_id: str, value: object) -> HolderModelPose:
    if isinstance(value, HolderModelPose):
        return value
    payload = dict(_mapping_or_attributes(value))
    return HolderModelPose(
        holder_id=str(payload.get("holder_id", holder_id)),
        transform=payload.get("transform"),
        evidence_state=str(payload.get("evidence_state", "missing")),
        susceptibility=str(payload.get("susceptibility", "indeterminate")),
        confidence=payload.get("confidence"),
        overlaps_with=tuple(payload.get("overlaps_with", ())),
        diagnostic=str(payload.get("diagnostic", "")),
        sensor_center_xyz=payload.get("sensor_center_xyz"),
    )


def _coerce_model_frame(
    value: Model3DFrame | Mapping[str, Any] | object,
    *,
    fallback_frame_index: int,
    fallback_pts: int | None,
    fallback_timestamp_s: float | None,
) -> Model3DFrame:
    if isinstance(value, Model3DFrame):
        return value
    payload = (
        dict(value)
        if isinstance(value, Mapping)
        else {
            name: getattr(value, name)
            for name in (
                "frame_index",
                "pts",
                "timestamp_s",
                "holders",
                "overlap_events",
                "status",
                "pose_mode",
                "component_status",
                "pose_assumptions_summary",
                "mm_per_scene_unit",
            )
            if hasattr(value, name)
        }
    )
    return Model3DFrame(
        frame_index=int(payload.get("frame_index", fallback_frame_index)),
        pts=payload.get("pts", fallback_pts),
        timestamp_s=payload.get("timestamp_s", fallback_timestamp_s),
        holders=dict(payload.get("holders", {})),
        overlap_events=tuple(payload.get("overlap_events", ())),
        status=str(payload.get("status", "")),
        pose_mode=str(payload.get("pose_mode", "planar_2_5d")),
        component_status=dict(payload.get("component_status", {})),
        pose_assumptions_summary=str(payload.get("pose_assumptions_summary", "")),
        mm_per_scene_unit=payload.get("mm_per_scene_unit"),
    )


def _runtime_reason() -> tuple[bool, str]:
    if os.environ.get("CERVICAL_IMU_DISABLE_MODEL3D_RUNTIME", "").strip() == "1":
        return False, "optional 3-D renderer disabled by environment"
    # Qt's offscreen platform is used by deterministic UI tests and normally
    # has no valid OpenGL surface.  The state/adapter path remains fully live.
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        return False, "optional OpenGL renderer unavailable on the offscreen Qt platform"
    try:
        import pyvista  # noqa: F401
        from pyvistaqt import QtInteractor  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on optional runtime
        return False, f"optional PyVistaQt/VTK runtime unavailable: {exc}"
    return True, "PyVistaQt/VTK available"


class Model3DViewer(QWidget):
    """Read-only STEP-mesh playback synchronized to the source-video timeline."""

    displaySettingsChanged = Signal(object)
    cadSourceSelected = Signal(str)
    cadRegistrationChanged = Signal(object)
    cadPickRequested = Signal(str)
    cadRegistrationSaveRequested = Signal(object)
    cadRegistrationReviewRequested = Signal(object)
    poseAssumptionsChanged = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("model3DViewer")
        self._provider: Model3DPoseProvider | object | None = None
        self._meshes: dict[str, object] = {}
        self._actors: dict[str, object] = {}
        self._current_frame: Model3DFrame | None = None
        self._current_snapshot: dict[str, dict[str, object]] = {}
        self._overlap_report: object | None = None
        self._runtime_available, self._runtime_message = _runtime_reason()
        self._plotter: object | None = None
        self._cad_source_path: Path | None = None
        self._cad_source_sha256: str | None = None
        self._cad_review_state = "unreviewed"
        self._cad_active_units = "unknown"
        self._setting_cad_source = False
        self._registration_preview_active = False
        self._camera_fitted_to_dynamic = False
        self._last_camera_values = {"azimuth": 0.0, "elevation": 0.0, "roll": 0.0, "zoom": 1.0}
        self._camera_plane = "iso"
        self._camera_flipped = False
        self._camera_needs_alignment = True
        self._grid_visible = False
        self._plane_actors: dict[str, object] = {}
        self._display_origin = np.zeros(3)
        self._display_mm_per_unit: float | None = None
        self._display_units = "mm"  # Static CAD previews are native millimetres.
        self._fix_s8_active = False
        self._build_ui()

    @property
    def renderer_available(self) -> bool:
        return bool(self._runtime_available and self._plotter is not None)

    @property
    def current_frame(self) -> Model3DFrame | None:
        return self._current_frame

    def current_render_snapshot(self) -> dict[str, dict[str, object]]:
        """Return the replacement frame state, independent of optional VTK."""

        return {holder: dict(values) for holder, values in self._current_snapshot.items()}

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(5)

        self.render_stack = QStackedWidget()
        self.render_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.runtime_fallback = QLabel()
        self.runtime_fallback.setObjectName("model3DRuntimeFallback")
        self.runtime_fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.runtime_fallback.setWordWrap(True)
        self.runtime_fallback.setStyleSheet(f"color: {COLORS['muted']}; background: white; padding: 20px;")
        self.render_stack.addWidget(self.runtime_fallback)
        self._build_optional_renderer()
        viewport = QWidget()
        viewport_layout = QGridLayout(viewport)
        viewport_layout.setContentsMargins(0, 0, 0, 0)
        viewport_layout.addWidget(self.render_stack, 0, 0)
        self.view_navigation = self._build_view_navigation()
        viewport_layout.addWidget(
            self.view_navigation, 0, 0, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        )
        root.addWidget(viewport, 1)

        self.frame_status = QLabel("No synchronized model-pose sidecar is connected.")
        self.frame_status.setObjectName("model3DFrameStatus")
        self.frame_status.setWordWrap(True)
        self.frame_status.setStyleSheet(f"color: {COLORS['muted']}; padding: 2px 4px;")
        root.addWidget(self.frame_status)

        self.overlap_status = QLabel("Overlap/susceptibility: not evaluated")
        self.overlap_status.setObjectName("model3DOverlapStatus")
        self.overlap_status.setWordWrap(True)
        self.overlap_status.setStyleSheet(
            "color: #7C2D12; background: #FFF7ED; border-radius: 4px; padding: 4px 6px;"
        )
        root.addWidget(self.overlap_status)

        self.overlap_tabs = QTabWidget()
        self.overlap_tabs.setObjectName("model3DOverlapEvidenceTabs")
        self.overlap_tabs.setMaximumHeight(185)
        self.overlap_tabs.hide()
        self.overlap_event_table = QTableWidget(0, 6)
        self.overlap_event_table.setHorizontalHeaderLabels(
            ("Holder pair", "Start", "End", "Duration", "Max edge", "Evidence")
        )
        self.overlap_event_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.overlap_event_table.horizontalHeader().setStretchLastSection(True)
        self.overlap_summary_table = QTableWidget(0, 7)
        self.overlap_summary_table.setHorizontalHeaderLabels(
            (
                "Holder pair",
                "Classification",
                "Measured coverage",
                "Overlap frames",
                "Overlap duration",
                "Longest event",
                "Susceptible fraction",
            )
        )
        self.overlap_summary_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.overlap_summary_table.horizontalHeader().setStretchLastSection(True)
        self.overlap_detail_table = QTableWidget(0, 6)
        self.overlap_detail_table.setHorizontalHeaderLabels(
            (
                "Holder pair",
                "Sensitivity class",
                "Deterministic edge interval",
                "AABB candidates",
                "Model-only frames",
                "Missing frames",
            )
        )
        self.overlap_detail_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.overlap_detail_table.horizontalHeader().setStretchLastSection(True)
        self.overlap_detail_table.setToolTip(
            "Deterministic perturbation sensitivity, not probability. AABB intersection is only "
            "a broad-phase model-consistency warning and never proves physical intersection."
        )
        self.overlap_tabs.addTab(self.overlap_event_table, "Overlap events")
        self.overlap_tabs.addTab(self.overlap_summary_table, "Current trial statistics")
        self.overlap_tabs.addTab(self.overlap_detail_table, "Sensitivity / model detail")
        root.addWidget(self.overlap_tabs)

        controls_scroll = QScrollArea()
        controls_scroll.setWidgetResizable(True)
        controls_scroll.setFrameShape(QFrame.Shape.NoFrame)
        controls_scroll.setMaximumHeight(230)
        controls_page = QWidget()
        controls_layout = QHBoxLayout(controls_page)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(7)
        self.display_controls = self._build_display_controls()
        self.pose_controls = self._build_pose_assumption_panel()
        self.registration_controls = self._build_cad_registration_panel()
        self.controls_scroll = controls_scroll
        controls_layout.addWidget(self.display_controls, 1)
        controls_layout.addWidget(self.pose_controls, 1)
        controls_layout.addWidget(self.registration_controls, 2)
        controls_scroll.setWidget(controls_page)
        root.addWidget(controls_scroll)

    def _build_optional_renderer(self) -> None:
        if not self._runtime_available:
            self.runtime_fallback.setText(
                "3-D rendering is unavailable, but synchronized model evidence remains inspectable.\n"
                f"{self._runtime_message}\n"
                "Install/enable the optional PyVistaQt + VTK runtime; no 2-D trajectory is substituted."
            )
            self.render_stack.setCurrentWidget(self.runtime_fallback)
            return
        try:  # pragma: no cover - optional OpenGL runtime exercised by smoke test
            from pyvistaqt import QtInteractor

            renderer_host = QFrame()
            renderer_layout = QVBoxLayout(renderer_host)
            renderer_layout.setContentsMargins(0, 0, 0, 0)
            self._plotter = QtInteractor(renderer_host)
            self._plotter.set_background("white")
            renderer_layout.addWidget(self._plotter.interactor)
            self.render_stack.addWidget(renderer_host)
            self.render_stack.setCurrentWidget(renderer_host)
            self.renderer_host = renderer_host
        except Exception as exc:
            self._runtime_available = False
            self._runtime_message = f"optional 3-D renderer initialization failed: {exc}"
            self._plotter = None
            self.runtime_fallback.setText(
                f"{self._runtime_message}\nNo replacement pose or stale geometry is displayed."
            )
            self.render_stack.setCurrentWidget(self.runtime_fallback)

    def _build_display_controls(self) -> QGroupBox:
        group = QGroupBox()
        form = QFormLayout(group)
        form.setContentsMargins(7, 8, 7, 6)
        self.azimuth_spin = self._angle_spin()
        self.elevation_spin = self._angle_spin(minimum=-89.0, maximum=89.0)
        self.roll_spin = self._angle_spin()
        self.zoom_spin = QDoubleSpinBox()
        self.zoom_spin.setRange(0.1, 10.0)
        self.zoom_spin.setSingleStep(0.1)
        self.zoom_spin.setValue(1.0)
        self.zoom_spin.setSuffix("×")
        self.projection_combo = QComboBox()
        self.projection_combo.addItem("Perspective", "perspective")
        self.projection_combo.addItem("Orthographic", "orthographic")
        self.opacity_spin = QDoubleSpinBox()
        self.opacity_spin.setRange(0.05, 1.0)
        self.opacity_spin.setSingleStep(0.05)
        self.opacity_spin.setValue(0.9)
        self.axes_checkbox = QCheckBox("Axes")
        self.axes_checkbox.setChecked(True)
        self.grid_checkbox = QCheckBox("Grid")
        self.wireframe_checkbox = QCheckBox("Wireframe")
        self.planes_checkbox = QCheckBox("Planes")
        self.planes_checkbox.setToolTip("Show display-only XY, XZ and YZ planes through the scene origin.")
        self.fix_s8_checkbox = QCheckBox("Fix S8")
        self.fix_s8_checkbox.setToolTip(
            "Translate the displayed scene to S8's sensor centre each frame; orientation is unchanged. "
            "Tracking and overlap calculations are unchanged. Missing S8 hides the anchored scene."
        )
        flags = QHBoxLayout()
        flags.addWidget(self.axes_checkbox)
        flags.addWidget(self.grid_checkbox)
        flags.addWidget(self.wireframe_checkbox)
        flags.addWidget(self.planes_checkbox)
        flags.addWidget(self.fix_s8_checkbox)
        reset = QPushButton("Reset view")
        reset.clicked.connect(self.reset_camera)
        form.addRow("Azimuth", self.azimuth_spin)
        form.addRow("Elevation", self.elevation_spin)
        form.addRow("Roll", self.roll_spin)
        form.addRow("Zoom", self.zoom_spin)
        form.addRow("Projection", self.projection_combo)
        form.addRow("Model opacity", self.opacity_spin)
        form.addRow("Overlays", flags)
        form.addRow(reset)
        self.fix_s8_status = QLabel()
        self.fix_s8_status.setWordWrap(True)
        self.fix_s8_status.hide()
        form.addRow(self.fix_s8_status)
        self.units_status = QLabel()
        self.units_status.setWordWrap(True)
        self.units_status.hide()
        form.addRow(self.units_status)
        self.display_error_label = QLabel()
        self.display_error_label.setWordWrap(True)
        self.display_error_label.hide()
        form.addRow(self.display_error_label)
        for control in (
            self.azimuth_spin,
            self.elevation_spin,
            self.roll_spin,
            self.zoom_spin,
            self.opacity_spin,
        ):
            control.valueChanged.connect(self._display_settings_changed)
        self.projection_combo.currentIndexChanged.connect(self._display_settings_changed)
        self.axes_checkbox.toggled.connect(self._display_settings_changed)
        self.grid_checkbox.toggled.connect(self._display_settings_changed)
        self.wireframe_checkbox.toggled.connect(self._display_settings_changed)
        self.planes_checkbox.toggled.connect(self._display_settings_changed)
        self.fix_s8_checkbox.toggled.connect(self._display_settings_changed)
        return group

    def _build_view_navigation(self) -> QFrame:
        """Small viewport overlay; scene planes never change calculation projection."""
        panel = QFrame()
        panel.setObjectName("modelViewNavigation")
        panel.setStyleSheet(
            "QFrame#modelViewNavigation {background: rgba(245,248,252,225); border-radius: 4px;}"
            "QPushButton {padding: 3px 7px; min-width: 24px;}"
        )
        layout = QGridLayout(panel)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(3)
        self.plane_buttons = {}
        for column, (plane, normal) in enumerate((("xy", "+Z"), ("xz", "−Y"), ("yz", "+X"))):
            button = QPushButton(plane.upper())
            button.setToolTip(
                "Video-aligned XY: +X right, +Y up, viewed from +Z. Display only."
                if plane == "xy" else f"View scene {plane.upper()} plane from {normal}. Display only."
            )
            button.clicked.connect(lambda _checked=False, value=plane: self.align_view(value))
            self.plane_buttons[plane] = button
            layout.addWidget(button, 0, column)
        self.iso_view_button = QPushButton("Iso")
        self.iso_view_button.setToolTip("Isometric view")
        self.iso_view_button.clicked.connect(lambda: self.align_view("iso"))
        self.flip_view_button = QPushButton("Flip")
        self.flip_view_button.setToolTip("View the selected plane from the opposite side")
        self.flip_view_button.clicked.connect(
            lambda: self.align_view(self._camera_plane, flipped=not self._camera_flipped)
        )
        self.fit_view_button = QPushButton("Fit")
        self.fit_view_button.setToolTip("Fit visible holders without changing the view direction")
        self.fit_view_button.clicked.connect(self.fit_camera)
        for column, button in enumerate((self.iso_view_button, self.flip_view_button, self.fit_view_button)):
            layout.addWidget(button, 1, column)
        return panel

    def align_view(self, plane: str, *, flipped: bool = False) -> None:
        if plane not in {"xy", "xz", "yz", "iso"}:
            raise ValueError("Unsupported display plane")
        self._camera_plane = plane
        self._camera_flipped = bool(flipped)
        self._camera_needs_alignment = True
        self._reset_camera_controls()
        if plane != "iso":
            self.projection_combo.blockSignals(True)
            self.projection_combo.setCurrentIndex(self.projection_combo.findData("orthographic"))
            self.projection_combo.blockSignals(False)
        self._display_settings_changed()

    def _reset_camera_controls(self) -> None:
        for control, value in (
            (self.azimuth_spin, 0.0), (self.elevation_spin, 0.0),
            (self.roll_spin, 0.0), (self.zoom_spin, 1.0),
        ):
            control.blockSignals(True)
            control.setValue(value)
            control.blockSignals(False)

    def _align_renderer_camera(self) -> None:
        method = "view_isometric" if self._camera_plane == "iso" else f"view_{self._camera_plane}"
        self._plotter.camera.SetViewAngle(30.0)
        # Display transforms already convert image Y-down to a right-handed Y-up
        # coordinate system. Standard XY now matches the video without mirroring.
        getattr(self._plotter, method)(negative=self._camera_flipped, render=False)
        self._last_camera_values = {"azimuth": 0.0, "elevation": 0.0, "roll": 0.0, "zoom": 1.0}
        self._camera_needs_alignment = False

    def fit_camera(self) -> None:
        if self._plotter is not None:
            try:
                self._plotter.camera.SetViewAngle(30.0)
                self._plotter.reset_camera(render=False)
                self._plotter.render()
                self.display_error_label.hide()
            except Exception as exc:
                self.display_error_label.setText(f"View update failed: {exc}")
                self.display_error_label.show()
                return
        self.zoom_spin.blockSignals(True)
        self.zoom_spin.setValue(1.0)
        self.zoom_spin.blockSignals(False)
        self._last_camera_values["zoom"] = 1.0
        self.displaySettingsChanged.emit(self.display_settings())

    @staticmethod
    def _angle_spin(*, minimum: float = -180.0, maximum: float = 180.0) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(5.0)
        spin.setSuffix("°")
        return spin

    def _build_pose_assumption_panel(self) -> QGroupBox:
        group = QGroupBox("Scientific pose assumptions · saved with sidecar, not camera controls")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(7, 8, 7, 6)
        self.pose_assumptions_label = QLabel(
            "No pose-assumption bundle is connected. Full metric depth/pitch/yaw are not inferred "
            "by this viewer."
        )
        self.pose_assumptions_label.setObjectName("model3DPoseAssumptions")
        self.pose_assumptions_label.setWordWrap(True)
        self.pose_assumptions_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.pose_assumptions_label)
        form = QFormLayout()
        self.fixed_pitch_spin = self._angle_spin(minimum=-89.0, maximum=89.0)
        self.fixed_yaw_spin = self._angle_spin(minimum=-89.0, maximum=89.0)
        self.fixed_depth_spin = QDoubleSpinBox()
        self.fixed_depth_spin.setRange(-100000.0, 100000.0)
        self.fixed_depth_spin.setDecimals(3)
        self.fixed_depth_spin.setSuffix(" px")
        self.fixed_depth_spin.setToolTip(
            "Unobserved planar 2.5-D depth hypothesis. It is saved and reported, never measured."
        )
        form.addRow("Fixed pitch hypothesis", self.fixed_pitch_spin)
        form.addRow("Fixed yaw hypothesis", self.fixed_yaw_spin)
        form.addRow("Fixed depth hypothesis", self.fixed_depth_spin)
        layout.addLayout(form)
        for control in (self.fixed_pitch_spin, self.fixed_yaw_spin, self.fixed_depth_spin):
            control.valueChanged.connect(self._pose_assumptions_changed)
        evidence = QLabel(
            "Evidence states: observed · tracker-derived · model-only · missing. "
            "Model-only poses are translucent wireframes; missing holders are hidden."
        )
        evidence.setWordWrap(True)
        evidence.setStyleSheet(f"color: {COLORS['muted']};")
        layout.addWidget(evidence)
        layout.addStretch(1)
        return group

    def pose_configuration_payload(self) -> dict[str, object]:
        return {
            "mode": "planar_2_5d",
            "fixed_pitch_deg": float(self.fixed_pitch_spin.value()),
            "fixed_yaw_deg": float(self.fixed_yaw_spin.value()),
            "default_depth_px": float(self.fixed_depth_spin.value()),
            "image_y_down": True,
            "components_are_measured_3d": False,
        }

    def set_pose_configuration(self, payload: Mapping[str, object]) -> None:
        values = dict(payload)
        if str(values.get("mode", "planar_2_5d")) != "planar_2_5d":
            raise ValueError("two-point viewer configuration must remain planar_2_5d")
        for control, key in (
            (self.fixed_pitch_spin, "fixed_pitch_deg"),
            (self.fixed_yaw_spin, "fixed_yaw_deg"),
            (self.fixed_depth_spin, "default_depth_px"),
        ):
            value = float(values.get(key, 0.0))
            if not np.isfinite(value):
                raise ValueError(f"{key} must be finite")
            control.setValue(value)

    def _pose_assumptions_changed(self, *_args: object) -> None:
        self.poseAssumptionsChanged.emit(self.pose_configuration_payload())

    def _build_cad_registration_panel(self) -> QGroupBox:
        group = QGroupBox("Investigator-reviewed CAD registration")
        layout = QVBoxLayout(group)
        layout.setContentsMargins(7, 8, 7, 6)
        layout.setSpacing(4)

        source_row = QHBoxLayout()
        self.cad_path_edit = QLineEdit()
        self.cad_path_edit.setObjectName("model3DCadPath")
        self.cad_path_edit.setReadOnly(True)
        self.cad_path_edit.setPlaceholderText("Holder.STEP not discovered")
        browse = QPushButton("Load STEP…")
        browse.clicked.connect(self._browse_cad_source)
        source_row.addWidget(self.cad_path_edit, 1)
        source_row.addWidget(browse)
        layout.addLayout(source_row)

        identity_row = QHBoxLayout()
        self.cad_hash_label = QLabel("SHA-256 —")
        self.cad_hash_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.cad_units_combo = QComboBox()
        for label, value in (
            ("units unknown", "unknown"),
            ("millimetres", "mm"),
            ("metres", "m"),
            ("inches", "inch"),
        ):
            self.cad_units_combo.addItem(label, value)
        self.cad_review_label = QLabel("UNREVIEWED")
        self.cad_review_label.setObjectName("model3DCadReviewState")
        self._style_cad_review_state()
        identity_row.addWidget(self.cad_hash_label, 1)
        identity_row.addWidget(self.cad_units_combo)
        identity_row.addWidget(self.cad_review_label)
        layout.addLayout(identity_row)

        form = QFormLayout()
        self.cad_point_spins: dict[str, tuple[QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox]] = {}
        for name, title in (
            ("rear_edge_lower_xyz", "Rear edge lower XYZ"),
            ("rear_edge_upper_xyz", "Rear edge upper XYZ"),
            ("sensing_centre_xyz", "Sensing centre XYZ"),
        ):
            row = QHBoxLayout()
            spins: list[QDoubleSpinBox] = []
            for axis in "XYZ":
                spin = QDoubleSpinBox()
                spin.setRange(-10000.0, 10000.0)
                spin.setDecimals(4)
                spin.setSuffix(f" {axis}")
                spin.valueChanged.connect(self._cad_registration_edited)
                row.addWidget(spin)
                spins.append(spin)
            self.cad_point_spins[name] = (spins[0], spins[1], spins[2])
            pick = QPushButton("Pick")
            pick.setToolTip(
                "Pick this landmark on the rendered STEP mesh. The result remains UNREVIEWED "
                "until explicitly marked reviewed."
            )
            pick.clicked.connect(lambda _checked=False, key=name: self._request_mesh_pick(key))
            row.addWidget(pick)
            form.addRow(title, row)

        self.cad_facing_combo = QComboBox()
        self.cad_facing_combo.addItem("Facing unknown", "unknown")
        self.cad_facing_combo.addItem("Model front faces camera", "front_to_camera")
        self.cad_facing_combo.addItem("Model back faces camera", "back_to_camera")
        self.cad_facing_combo.currentIndexChanged.connect(self._cad_registration_edited)
        form.addRow("Facing side", self.cad_facing_combo)
        axis_row = QHBoxLayout()
        self.cad_anterior_axis_combo = self._axis_combo("Anterior")
        self.cad_cranial_axis_combo = self._axis_combo("Cranial")
        self.cad_anterior_axis_combo.currentIndexChanged.connect(self._cad_registration_edited)
        self.cad_cranial_axis_combo.currentIndexChanged.connect(self._cad_registration_edited)
        axis_row.addWidget(self.cad_anterior_axis_combo)
        axis_row.addWidget(self.cad_cranial_axis_combo)
        form.addRow("Model axes", axis_row)
        layout.addLayout(form)

        action_row = QHBoxLayout()
        auto_bbox = QPushButton("Auto-bbox preset")
        auto_bbox.setToolTip(
            "Propose landmarks from the mesh bounding box. This is an UNREVIEWED starting "
            "hypothesis and cannot make overlap/statistics final."
        )
        auto_bbox.clicked.connect(lambda: self._request_mesh_pick("auto_bbox_preset"))
        save = QPushButton("Save draft")
        save.clicked.connect(self._save_cad_registration)
        review = QPushButton("Mark reviewed")
        review.setProperty("primary", True)
        review.clicked.connect(self._review_cad_registration)
        action_row.addWidget(auto_bbox)
        action_row.addWidget(save)
        action_row.addWidget(review)
        layout.addLayout(action_row)

        self.cad_provisional_label = QLabel(
            "Overlap/statistics are PROVISIONAL until the STEP identity, units, rear edge, "
            "sensing centre, facing side and axes are investigator reviewed."
        )
        self.cad_provisional_label.setWordWrap(True)
        self.cad_provisional_label.setStyleSheet("color: #9A3412; font-weight: 600;")
        layout.addWidget(self.cad_provisional_label)
        self.cad_units_combo.currentIndexChanged.connect(self._cad_units_changed)
        return group

    @staticmethod
    def _axis_combo(role: str) -> QComboBox:
        combo = QComboBox()
        combo.setToolTip(f"STEP local axis corresponding to physiological {role.lower()}.")
        combo.addItem(f"{role} axis unknown", "unknown")
        for axis in ("+X", "-X", "+Y", "-Y", "+Z", "-Z"):
            combo.addItem(f"{role} {axis}", axis)
        return combo

    def discover_cad_source(self, repo_root: str | Path) -> Path | None:
        root = Path(repo_root).expanduser().resolve()
        self._cad_repo_root = root
        folder = root / "measurments" / "3D models"
        candidates = tuple(
            candidate
            for pattern in ("Holder.step", "Holder.STEP", "Holder.stp", "Holder.STP")
            for candidate in (folder / pattern,)
            if candidate.is_file()
        )
        if not candidates:
            return None
        self.set_cad_source(candidates[0], units="unknown", review_state="unreviewed")
        return candidates[0]

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def set_cad_source(
        self,
        path: str | Path,
        *,
        units: str = "unknown",
        review_state: str = "unreviewed",
        source_sha256: str | None = None,
    ) -> None:
        source = Path(path).expanduser().resolve()
        if source.suffix.lower() not in {".step", ".stp"}:
            raise ValueError("CAD source must be a STEP (.step/.stp) file")
        if not source.is_file():
            raise FileNotFoundError(source)
        actual_digest = self._file_sha256(source)
        digest = str(source_sha256 or actual_digest).strip().lower()
        if len(digest) != 64:
            raise ValueError("CAD source requires a full SHA-256")
        if digest != actual_digest:
            raise ValueError("CAD source SHA-256 does not match the current STEP bytes")
        source_changed = self._cad_source_sha256 is not None and self._cad_source_sha256 != digest
        if source_changed:
            self._clear_cad_mapping_fields()
        self._cad_source_path = source
        self._cad_source_sha256 = digest
        self.cad_path_edit.setText(str(source))
        self.cad_hash_label.setText(f"SHA-256 {digest[:12]}…")
        units_index = self.cad_units_combo.findData(str(units))
        self._setting_cad_source = True
        try:
            self.cad_units_combo.setCurrentIndex(max(0, units_index))
        finally:
            self._setting_cad_source = False
        self._cad_active_units = str(self.cad_units_combo.currentData() or "unknown")
        self._update_cad_point_suffixes()
        self._cad_review_state = (
            "reviewed" if str(review_state).strip().lower() == "reviewed" else "unreviewed"
        )
        self._style_cad_review_state()
        self.cadSourceSelected.emit(str(source))
        self._cad_registration_edited()

    def _clear_cad_mapping_fields(self) -> None:
        for spins in self.cad_point_spins.values():
            for spin in spins:
                previous = spin.blockSignals(True)
                spin.setValue(0.0)
                spin.blockSignals(previous)
        for combo in (
            self.cad_facing_combo,
            self.cad_anterior_axis_combo,
            self.cad_cranial_axis_combo,
        ):
            previous = combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(previous)
        self._cad_review_state = "unreviewed"
        self._style_cad_review_state()

    def _update_cad_point_suffixes(self) -> None:
        units = str(self.cad_units_combo.currentData() or "unknown")
        suffix_units = "" if units == "unknown" else f" {units}"
        for spins in self.cad_point_spins.values():
            for axis, spin in zip("XYZ", spins, strict=True):
                spin.setSuffix(f" {axis}{suffix_units}")

    def _cad_units_changed(self, _index: int) -> None:
        selected = str(self.cad_units_combo.currentData() or "unknown")
        if not self._setting_cad_source and selected != self._cad_active_units:
            self._clear_cad_mapping_fields()
            self.frame_status.setText(
                "CAD units changed; landmark coordinates were cleared to prevent a scale "
                "reinterpretation. Re-pick and review the STEP registration."
            )
        self._cad_active_units = selected
        self._update_cad_point_suffixes()
        self._cad_registration_edited()

    def _browse_cad_source(self) -> None:
        start = str(self._cad_source_path.parent) if self._cad_source_path is not None else str(Path.cwd())
        filename, _filter = QFileDialog.getOpenFileName(
            self,
            "Choose holder STEP model",
            start,
            "STEP model (*.step *.stp);;All files (*)",
        )
        if filename:
            self.set_cad_source(filename, units="unknown", review_state="unreviewed")

    def cad_registration_payload(self) -> dict[str, object]:
        return {
            "step_path": None if self._cad_source_path is None else str(self._cad_source_path),
            "step_sha256": self._cad_source_sha256,
            "units": str(self.cad_units_combo.currentData() or "unknown"),
            **{
                key: tuple(float(spin.value()) for spin in spins)
                for key, spins in self.cad_point_spins.items()
            },
            "facing_side": str(self.cad_facing_combo.currentData() or "unknown"),
            "anterior_axis": str(self.cad_anterior_axis_combo.currentData() or "unknown"),
            "cranial_axis": str(self.cad_cranial_axis_combo.currentData() or "unknown"),
            "review_state": self._cad_review_state,
            "auto_bbox_is_measurement": False,
            "statistics_provisional": self._cad_review_state != "reviewed",
        }

    def set_cad_registration(self, payload: Mapping[str, object], *, embedded_mesh=False) -> None:
        values = dict(payload)
        path = values.get("step_path")
        if path and values.get("step_sha256"):
            from cervical_imu_lab.video.model3d.assets import resolve_saved_step

            resolved = resolve_saved_step(path, values["step_sha256"], getattr(self, "_cad_repo_root", None))
            if resolved is None and embedded_mesh:
                self._cad_source_path = None
                self._cad_source_sha256 = str(values["step_sha256"])
                self.cad_path_edit.setText("Saved mesh · original STEP unavailable")
                self.cad_hash_label.setText(f"SHA-256 {self._cad_source_sha256[:12]}…")
                path = None
            elif resolved is not None:
                path = resolved
        if path:
            self.set_cad_source(
                str(path),
                units=str(values.get("units", "unknown")),
                review_state="unreviewed",
                source_sha256=(None if values.get("step_sha256") is None else str(values.get("step_sha256"))),
            )
        for key, spins in self.cad_point_spins.items():
            point = values.get(key)
            if point is None:
                continue
            xyz = tuple(float(value) for value in point)  # type: ignore[arg-type]
            if len(xyz) != 3 or not np.isfinite(xyz).all():
                raise ValueError(f"{key} must contain three finite coordinates")
            for spin, value in zip(spins, xyz, strict=True):
                spin.setValue(value)
        for combo, key in (
            (self.cad_facing_combo, "facing_side"),
            (self.cad_anterior_axis_combo, "anterior_axis"),
            (self.cad_cranial_axis_combo, "cranial_axis"),
        ):
            index = combo.findData(str(values.get(key, "unknown")))
            combo.setCurrentIndex(max(0, index))
        requested_reviewed = str(values.get("review_state", "unreviewed")).lower() == "reviewed"
        errors = self._cad_review_errors(self.cad_registration_payload())
        self._cad_review_state = "reviewed" if requested_reviewed and not errors else "unreviewed"
        self._style_cad_review_state()
        if requested_reviewed and errors:
            self.frame_status.setText("CAD registration review rejected: " + "; ".join(errors))

    def _cad_registration_edited(self, *_args: object) -> None:
        if self._cad_review_state == "reviewed":
            self._cad_review_state = "unreviewed"
            self._style_cad_review_state()
        if hasattr(self, "cad_point_spins"):
            self.cadRegistrationChanged.emit(self.cad_registration_payload())

    def _style_cad_review_state(self) -> None:
        reviewed = self._cad_review_state == "reviewed"
        self.cad_review_label.setText("REVIEWED" if reviewed else "UNREVIEWED")
        self.cad_review_label.setStyleSheet(
            "color: #115E59; background: #CCFBF1; border: 1px solid #5EEAD4; "
            "border-radius: 5px; padding: 3px 6px; font-weight: 700;"
            if reviewed
            else "color: #9A3412; background: #FFEDD5; border: 1px solid #FDBA74; "
            "border-radius: 5px; padding: 3px 6px; font-weight: 700;"
        )
        if hasattr(self, "cad_provisional_label"):
            self.cad_provisional_label.setVisible(not reviewed)

    def _request_mesh_pick(self, target: str) -> None:
        self._cad_review_state = "unreviewed"
        self._style_cad_review_state()
        self.cadPickRequested.emit(str(target))
        if target == "auto_bbox_preset":
            return
        if self._plotter is None:
            self.frame_status.setText(
                f"Mesh picking for {target} requires the optional PyVistaQt/VTK renderer."
            )
            return
        try:  # pragma: no cover - optional interactive renderer

            def _picked(point: object) -> None:
                xyz = np.asarray(point, dtype=float).reshape(-1)
                if xyz.size < 3 or not np.isfinite(xyz[:3]).all():
                    return
                units = str(self.cad_units_combo.currentData() or "unknown")
                divisor = 1000.0 if units == "m" else 1.0
                spins = self.cad_point_spins[target]
                for spin, value in zip(spins, xyz[:3], strict=True):
                    spin.setValue(float(value) / divisor)
                self.cadRegistrationChanged.emit(self.cad_registration_payload())

            self._plotter.enable_point_picking(
                callback=_picked,
                show_message=f"Pick {target.replace('_', ' ')} on the STEP mesh",
                use_picker=True,
                pickable_window=False,
            )
        except Exception as exc:
            self.frame_status.setText(f"Mesh picking could not start: {exc}")

    def _save_cad_registration(self) -> None:
        self.cadRegistrationSaveRequested.emit(self.cad_registration_payload())

    def _review_cad_registration(self) -> None:
        payload = self.cad_registration_payload()
        errors = self._cad_review_errors(payload)
        if errors:
            self.frame_status.setText("CAD registration cannot be marked reviewed: " + "; ".join(errors))
            return
        self._cad_review_state = "reviewed"
        self._style_cad_review_state()
        reviewed = self.cad_registration_payload()
        self.frame_status.setText(
            "CAD registration reviewed and saved. Build or rebuild the model sidecar to "
            "evaluate overlap/susceptibility."
        )
        self.cadRegistrationChanged.emit(reviewed)
        self.cadRegistrationReviewRequested.emit(reviewed)
        self.cadRegistrationSaveRequested.emit(reviewed)

    @staticmethod
    def _axis_vector(axis: str) -> np.ndarray | None:
        values = {
            "+X": (1.0, 0.0, 0.0),
            "-X": (-1.0, 0.0, 0.0),
            "+Y": (0.0, 1.0, 0.0),
            "-Y": (0.0, -1.0, 0.0),
            "+Z": (0.0, 0.0, 1.0),
            "-Z": (0.0, 0.0, -1.0),
        }
        value = values.get(str(axis))
        return None if value is None else np.asarray(value, dtype=float)

    def _cad_review_errors(self, payload: Mapping[str, object]) -> list[str]:
        errors: list[str] = []
        if payload.get("step_path") is None or payload.get("step_sha256") is None:
            errors.append("STEP identity is missing")
        elif self._cad_source_path is None or not self._cad_source_path.is_file():
            errors.append("STEP source is unavailable")
        elif self._file_sha256(self._cad_source_path) != str(payload["step_sha256"]):
            errors.append("STEP source hash changed")
        if payload.get("units") not in {"mm", "m"}:
            errors.append("units must be explicitly mm or m")
        if payload.get("facing_side") not in {"front_to_camera", "back_to_camera"}:
            errors.append("facing side is unknown")
        lower = np.asarray(payload.get("rear_edge_lower_xyz"), dtype=float)
        upper = np.asarray(payload.get("rear_edge_upper_xyz"), dtype=float)
        if (
            lower.shape != (3,)
            or upper.shape != (3,)
            or not (np.isfinite(lower).all() and np.isfinite(upper).all())
        ):
            errors.append("rear-edge landmarks must be finite XYZ points")
        elif np.linalg.norm(upper - lower) <= 1e-9:
            errors.append("rear-edge endpoints are coincident")
        anterior = self._axis_vector(str(payload.get("anterior_axis", "unknown")))
        cranial = self._axis_vector(str(payload.get("cranial_axis", "unknown")))
        if anterior is None or cranial is None:
            errors.append("anterior and cranial model axes must be explicit")
        elif abs(float(np.dot(anterior, cranial))) >= 1.0 - 1e-12:
            errors.append("anterior and cranial axes cannot be parallel")
        return errors

    def set_pose_provider(self, provider: Model3DPoseProvider | object | None) -> None:
        if provider is not None and not callable(getattr(provider, "frame_for", None)):
            raise TypeError("3-D pose provider must implement frame_for(...)")
        self._provider = provider
        self._camera_fitted_to_dynamic = False
        if provider is not None:
            self._registration_preview_active = False
        self.clear_frame(
            "No synchronized model-pose sidecar is connected."
            if provider is None
            else "Model-pose sidecar connected; select or seek a source frame."
        )

    def set_pose_assumptions_summary(self, summary: str) -> None:
        text = str(summary).strip()
        self.pose_assumptions_label.setText(
            text
            or "No pose-assumption bundle is connected. Full metric depth/pitch/yaw are not "
            "inferred by this viewer."
        )

    @staticmethod
    def _table_item(value: object) -> QTableWidgetItem:
        item = QTableWidgetItem(str(value))
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        return item

    def set_overlap_report(self, report: object | None) -> None:
        """Expose event and trial summaries without treating frames as subjects."""

        self._overlap_report = report
        if getattr(self, "dedicated_analysis_panel", False):
            self.overlap_tabs.hide()
            return
        self.overlap_event_table.setRowCount(0)
        self.overlap_summary_table.setRowCount(0)
        self.overlap_detail_table.setRowCount(0)
        if report is None:
            self.overlap_tabs.hide()
            return
        events = tuple(getattr(report, "events", ()))
        summaries = tuple(getattr(report, "trial_summaries", ()))
        self.overlap_event_table.setRowCount(len(events))
        for row, event in enumerate(events):
            values = (
                f"{event.sensor_a}/{event.sensor_b}",
                f"{float(event.start_pts_s):.3f} s",
                f"{float(event.end_pts_s):.3f} s",
                f"{float(event.duration_s):.3f} s",
                f"{float(event.maximum_covered_edge_fraction):.1%}",
                str(event.evidence_class),
            )
            for column, value in enumerate(values):
                self.overlap_event_table.setItem(row, column, self._table_item(value))
        self.overlap_summary_table.setRowCount(len(summaries))
        for row, summary in enumerate(summaries):
            susceptible = summary.susceptible_fraction_of_measured
            values = (
                f"{summary.sensor_a}/{summary.sensor_b}",
                str(summary.classification),
                f"{float(summary.measured_pair_coverage_fraction):.1%}",
                str(int(summary.projected_overlap_frames)),
                f"{float(summary.overlap_duration_s):.3f} s",
                f"{float(summary.longest_event_duration_s):.3f} s",
                "—" if susceptible is None else f"{float(susceptible):.1%}",
            )
            for column, value in enumerate(values):
                self.overlap_summary_table.setItem(row, column, self._table_item(value))
        pairs = tuple(getattr(report, "sensor_pairs", ()))
        sensitivity = np.asarray(getattr(report, "sensitivity_classification", ()))
        sensitivity_low = np.asarray(getattr(report, "sensitivity_covered_edge_low", ()))
        sensitivity_high = np.asarray(getattr(report, "sensitivity_covered_edge_high", ()))
        consistency = np.asarray(getattr(report, "model_consistency_state", ()))
        model_only = np.asarray(getattr(report, "model_only_pair", ()), dtype=bool)
        available = np.asarray(getattr(report, "pair_available", ()), dtype=bool)
        if pairs and sensitivity.ndim == 2:
            self.overlap_detail_table.setRowCount(len(pairs))
            for column_index, (sensor_a, sensor_b) in enumerate(pairs):
                classes = sorted(
                    {str(value) for value in sensitivity[:, column_index] if str(value) != "not_requested"}
                )
                low_values = sensitivity_low[:, column_index]
                high_values = sensitivity_high[:, column_index]
                finite_low = low_values[np.isfinite(low_values)]
                finite_high = high_values[np.isfinite(high_values)]
                interval = (
                    "not requested"
                    if not finite_low.size or not finite_high.size
                    else f"{float(np.min(finite_low)):.1%}–{float(np.max(finite_high)):.1%}"
                )
                values = (
                    f"{sensor_a}/{sensor_b}",
                    ", ".join(classes) if classes else "not requested",
                    interval,
                    str(
                        int(np.count_nonzero(consistency[:, column_index] == "aabb_candidate_not_confirmed"))
                    ),
                    str(int(np.count_nonzero(model_only[:, column_index]))),
                    str(int(np.count_nonzero(~available[:, column_index]))),
                )
                for table_column, value in enumerate(values):
                    self.overlap_detail_table.setItem(
                        column_index,
                        table_column,
                        self._table_item(value),
                    )
        validation_state = str(getattr(getattr(report, "thresholds", None), "validation_state", "unknown"))
        susceptible_pairs = sum(
            str(summary.classification) == "susceptible_visual_overlap" for summary in summaries
        )
        self.overlap_tabs.setToolTip(
            f"Thresholds: {validation_state}. Susceptible pairs: {susceptible_pairs}. "
            "Frames are repeated observations, not independent participants."
        )
        self.overlap_tabs.show()

    def set_meshes(self, meshes: Mapping[str, object] | None) -> None:
        """Install STEP-derived render meshes supplied by the core CAD boundary.

        Values may be PyVista-compatible datasets or paths readable by PyVista.
        STEP parsing/tessellation intentionally remains outside this UI module.
        """

        self._registration_preview_active = False
        self._camera_fitted_to_dynamic = False
        self._meshes = {str(key): value for key, value in dict(meshes or {}).items()}
        self._rebuild_actors()
        if not self._meshes:
            self.runtime_fallback.setText(
                "No STEP-derived render mesh is loaded.\n"
                "The pose/evidence sidecar remains read-only and no proxy geometry is invented."
            )

    def set_registration_mesh(self, mesh: object) -> None:
        """Show one static STEP mesh solely for investigator landmark picking."""

        self.set_meshes({"Holder.STEP registration preview": mesh})
        self._display_units = "mm"
        self._display_mm_per_unit = None
        self.units_status.hide()
        self._registration_preview_active = True
        actor = self._actors.get("Holder.STEP registration preview")
        if actor is not None:  # pragma: no cover - optional renderer
            try:
                actor.SetVisibility(True)
                actor.GetProperty().SetColor(0.58, 0.64, 0.72)
                actor.GetProperty().SetOpacity(0.88)
                if self._plotter is not None:
                    self._camera_needs_alignment = True
                    self._display_settings_changed()
            except Exception:
                pass
        self.frame_status.setText(
            "Static hash-bound Holder.STEP preview · pick/review landmarks before building "
            "video-driven poses · no motion or overlap result yet"
        )

    def _rebuild_actors(self) -> None:
        self._actors.clear()
        if self._plotter is None:
            return
        try:  # pragma: no cover - optional renderer
            import pyvista as pv

            self._plotter.clear_actors()
            self._grid_visible = False
            self._plane_actors.clear()
            for holder_id, mesh_value in self._meshes.items():
                if hasattr(mesh_value, "vertices_mm") and hasattr(mesh_value, "faces"):
                    vertices = np.asarray(mesh_value.vertices_mm, dtype=float)
                    triangles = np.asarray(mesh_value.faces, dtype=np.int64)
                    faces = np.column_stack((np.full(len(triangles), 3, dtype=np.int64), triangles)).ravel()
                    mesh = pv.PolyData(vertices, faces)
                elif isinstance(mesh_value, (str, os.PathLike)):
                    mesh = pv.read(str(mesh_value))
                else:
                    mesh = mesh_value
                actor = self._plotter.add_mesh(
                    mesh,
                    name=f"holder::{holder_id}",
                    color="#14B8A6",
                    opacity=float(self.opacity_spin.value()),
                    show_edges=False,
                )
                actor.SetVisibility(False)
                self._actors[holder_id] = actor
            self._plotter.render()
        except Exception as exc:
            self._runtime_message = f"STEP-derived mesh could not be rendered: {exc}"
            self.frame_status.setText(self._runtime_message)
            self._actors.clear()

    def show_synchronized_frame(
        self,
        *,
        frame_index: int | None,
        pts: int | None,
        timestamp_s: float | None,
    ) -> None:
        if frame_index is None:
            self.clear_frame("No synchronized source frame is selected.")
            return
        if self._provider is None:
            self.clear_frame(
                f"Frame {int(frame_index)}: no model-pose sidecar connected; video/IMU data are unchanged."
            )
            return
        try:
            raw = self._provider.frame_for(
                frame_index=int(frame_index),
                pts=None if pts is None else int(pts),
                timestamp_s=None if timestamp_s is None else float(timestamp_s),
            )
            if raw is None:
                self.clear_frame(
                    f"Frame {int(frame_index)}: no model pose observation; no stale pose retained."
                )
                return
            frame = _coerce_model_frame(
                raw,
                fallback_frame_index=int(frame_index),
                fallback_pts=pts,
                fallback_timestamp_s=timestamp_s,
            )
            if frame.frame_index != int(frame_index):
                raise ValueError(
                    f"model sidecar returned frame {frame.frame_index} for requested frame {frame_index}"
                )
        except Exception as exc:
            self.clear_frame(
                f"Frame {int(frame_index)}: model sidecar error ({exc}); no stale pose retained."
            )
            return
        self._replace_frame(frame)

    def _replace_frame(self, frame: Model3DFrame) -> None:
        # Hide every existing actor before applying the complete frame-local
        # state.  This is the key no-stale-carry-forward invariant.
        self._hide_all_actors()
        from cervical_imu_lab.video.model3d.grading import holder_color
        report = getattr(self._provider, "overlap_report", None)
        self._graded_colors = {} if report is None else {
            holder: holder_color(report, frame.frame_index, holder, self.interference_scale)
            for holder in frame.holders
        }
        if self._display_mm_per_unit != frame.mm_per_scene_unit:
            self._camera_fitted_to_dynamic = False
        self._display_mm_per_unit = frame.mm_per_scene_unit
        self._display_units = "mm" if frame.mm_per_scene_unit is not None else "px"
        self.units_status.setText("Common reference scale unavailable — viewer axes remain in px.")
        self.units_status.setVisible(frame.mm_per_scene_unit is None)
        anchor = frame.holders.get("S8")
        anchored = not self.fix_s8_checkbox.isChecked() or (
            anchor is not None and anchor.transform is not None
            and anchor.evidence_state in {"observed", "tracker_derived"}
            and anchor.sensor_center_xyz is not None
        )
        self._display_origin = (
            np.asarray(anchor.sensor_center_xyz, dtype=float)
            if self.fix_s8_checkbox.isChecked() and anchored else np.zeros(3)
        )
        self.fix_s8_status.setText(
            "" if anchored else "Fix S8 unavailable at this frame — S8 sensor centre is missing."
        )
        self.fix_s8_status.setVisible(not anchored)
        snapshot: dict[str, dict[str, object]] = {}
        for holder_id, pose in frame.holders.items():
            renderable = anchored and pose.transform is not None and pose.evidence_state != "missing"
            snapshot[holder_id] = {
                "transform": None if pose.transform is None else pose.transform.copy(),
                "evidence_state": pose.evidence_state,
                "susceptibility": pose.susceptibility,
                "interference_color": self._graded_colors.get(holder_id),
                "confidence": pose.confidence,
                "overlaps_with": tuple(pose.overlaps_with),
                "visible": bool(renderable),
                "display_transform": self._display_transform(pose.transform) if renderable else None,
            }
            if renderable:
                self._update_actor(holder_id, pose)
        self._current_frame = frame
        self._current_snapshot = snapshot
        if frame.pose_assumptions_summary:
            self.set_pose_assumptions_summary(frame.pose_assumptions_summary)
        component_status = " · ".join(f"{name}={state}" for name, state in frame.component_status.items())
        if component_status:
            self.pose_assumptions_label.setText(
                (frame.pose_assumptions_summary.strip() + "\n" if frame.pose_assumptions_summary else "")
                + f"Pose mode: {frame.pose_mode} · {component_status}"
            )
        observed = sum(
            pose.evidence_state in {"observed", "tracker_derived"} and pose.transform is not None
            for pose in frame.holders.values()
        )
        model_only = sum(
            pose.evidence_state == "model_only" and pose.transform is not None
            for pose in frame.holders.values()
        )
        missing = sum(
            pose.evidence_state == "missing" or pose.transform is None for pose in frame.holders.values()
        )
        position = [f"frame {frame.frame_index}"]
        if frame.pts is not None:
            position.append(f"PTS {frame.pts}")
        if frame.timestamp_s is not None:
            position.append(f"{frame.timestamp_s:.6f} s")
        detail = frame.status.strip() or (
            f"{observed} observed/tracker-derived · {model_only} model-only · {missing} missing"
        )
        mesh_status = "STEP mesh loaded" if self._meshes else "STEP mesh not loaded"
        self.frame_status.setText(
            " · ".join(position) + f" · pose={frame.pose_mode} · {mesh_status} · {detail}"
        )
        if frame.overlap_events:
            self.overlap_status.setText(
                "Overlap/susceptibility (diagnostic only): " + " | ".join(frame.overlap_events)
            )
        else:
            self.overlap_status.setText("Overlap/susceptibility: no active event reported for this frame")
        if self._plotter is not None:  # pragma: no cover - optional renderer
            try:
                self._update_planes()
                self._update_grid()
                if any(bool(values.get("visible")) for values in snapshot.values()) and not (
                    self._camera_fitted_to_dynamic
                ):
                    self._camera_needs_alignment = True
                    self._display_settings_changed()
                    self._camera_fitted_to_dynamic = True
                self._plotter.render()
            except Exception:
                pass

    def clear_frame(self, reason: str = "No synchronized model pose.") -> None:
        self._hide_all_actors(preserve_registration_preview=True)
        self._current_frame = None
        self._current_snapshot = {}
        self._display_origin = np.zeros(3)
        self.fix_s8_status.setText("Fix S8 unavailable — no current S8 sensor centre.")
        self.fix_s8_status.setVisible(self.fix_s8_checkbox.isChecked())
        self.frame_status.setText(str(reason))
        self.overlap_status.setText("Overlap/susceptibility: not evaluated")
        if self._plotter is not None:
            try:
                self._update_planes()
                self._plotter.render()
            except Exception as exc:
                self.display_error_label.setText(f"View update failed: {exc}")
                self.display_error_label.show()

    def _hide_all_actors(self, *, preserve_registration_preview: bool = False) -> None:
        for holder_id, actor in self._actors.items():
            if (
                preserve_registration_preview
                and self._registration_preview_active
                and holder_id == "Holder.STEP registration preview"
            ):
                continue
            try:  # pragma: no cover - optional renderer
                actor.SetVisibility(False)
            except Exception:
                pass

    def _display_transform(self, transform: np.ndarray) -> np.ndarray:
        result = transform.copy()
        result[:3, 3] -= self._display_origin
        # A proper 180-degree basis rotation, not a reflection: +X right, +Y up,
        # +Z toward the XY viewer. Apply common px->mm scale to the whole scene.
        scale = self._display_mm_per_unit if self._display_mm_per_unit is not None else 1.0
        result[:3, :] *= (scale * np.array([1.0, -1.0, -1.0]))[:, None]
        return result

    def _update_grid(self) -> None:
        if self._plotter is None:
            return
        if self.grid_checkbox.isChecked() != self._grid_visible:
            if self.grid_checkbox.isChecked():
                self._plotter.show_grid(color="#64748b")
            else:
                self._plotter.remove_bounds_axes()
            self._grid_visible = self.grid_checkbox.isChecked()
        if self._grid_visible:
            axes = self._plotter.renderer.cube_axes_actor
            axes.SetBounds(*self._plotter.bounds)
            axes.SetXTitle(f"X ({self._display_units})")
            axes.SetYTitle(f"Y ({self._display_units})")
            axes.SetZTitle(f"Z ({self._display_units})")

    def _update_planes(self) -> None:
        if self._plotter is None:
            return
        if self.planes_checkbox.isChecked():
            import pyvista as pv

            for name, normal, color in (
                ("XY", (0, 0, 1), "#6a9bd1"), ("XZ", (0, 1, 0), "#79b794"),
                ("YZ", (1, 0, 0), "#d6a177"),
            ):
                if name not in self._plane_actors:
                    actor = self._plotter.add_mesh(
                        pv.Plane(center=(0, 0, 0), direction=normal, i_size=2, j_size=2,
                                 i_resolution=1, j_resolution=1),
                        name=f"display-plane::{name}", color=color, opacity=0.15,
                        show_edges=True, edge_color=color, pickable=False, reset_camera=False, render=False,
                    )
                    actor.SetUseBounds(False)
                    self._plane_actors[name] = actor
            bounds = [actor.GetBounds() for actor in self._actors.values() if actor.GetVisibility()]
            extent = max(1.0, float(np.max(np.abs(bounds))) * 1.1) if bounds else 1.0
            for actor in self._plane_actors.values():
                actor.SetScale(extent, extent, extent)
        for actor in self._plane_actors.values():
            actor.SetVisibility(self.planes_checkbox.isChecked())

    def _update_actor(self, holder_id: str, pose: HolderModelPose) -> None:
        actor = self._actors.get(holder_id)
        if actor is None or pose.transform is None:
            return
        try:  # pragma: no cover - optional renderer
            import vtk

            matrix = vtk.vtkMatrix4x4()
            display_transform = self._display_transform(pose.transform)
            for row in range(4):
                for column in range(4):
                    matrix.SetElement(row, column, float(display_transform[row, column]))
            actor.SetUserMatrix(matrix)
            actor.SetVisibility(True)
            prop = actor.GetProperty()
            color = self._pose_color(pose)
            graded_color = getattr(self, "_graded_colors", {}).get(holder_id)
            if graded_color is not None:
                color = tuple(int(graded_color[i:i + 2], 16) for i in (1, 3, 5))
            prop.SetColor(*(value / 255.0 for value in color))
            base_opacity = float(self.opacity_spin.value())
            prop.SetOpacity(base_opacity * (0.28 if pose.evidence_state == "model_only" else 1.0))
            if pose.evidence_state == "model_only" or self.wireframe_checkbox.isChecked():
                prop.SetRepresentationToWireframe()
            else:
                prop.SetRepresentationToSurface()
        except Exception as exc:
            self.frame_status.setText(f"Holder {holder_id} render update failed: {exc}")

    @staticmethod
    def _pose_color(pose: HolderModelPose) -> tuple[int, int, int]:
        if pose.susceptibility in {"high_susceptibility", "model_inconsistent"}:
            return (220, 38, 38)
        if pose.susceptibility in {"projected_overlap", "order_ambiguous"}:
            return (234, 88, 12)
        if pose.evidence_state in {"model_only", "missing"} or pose.susceptibility == "indeterminate":
            return (148, 163, 184)
        # Both reviewed and tracker-derived clear poses are green; legacy near-overlap
        # sidecars use the same display rule without rewriting their evidence.
        return (13, 148, 136)

    @property
    def interference_scale(self):
        from cervical_imu_lab.video.model3d.grading import DEFAULT_SCALE
        return getattr(self, "_interference_scale", DEFAULT_SCALE)

    def set_interference_scale(self, scale):
        from cervical_imu_lab.video.model3d.grading import normalize_scale
        self._interference_scale = normalize_scale(scale)
        if self._current_frame is not None:
            self._replace_frame(self._current_frame)
        self.displaySettingsChanged.emit(self.display_settings())

    def display_settings(self) -> dict[str, object]:
        return {
            "view_plane": self._camera_plane,
            "view_flipped": self._camera_flipped,
            "azimuth_deg": float(self.azimuth_spin.value()),
            "elevation_deg": float(self.elevation_spin.value()),
            "roll_deg": float(self.roll_spin.value()),
            "zoom": float(self.zoom_spin.value()),
            "projection": str(self.projection_combo.currentData()),
            "opacity": float(self.opacity_spin.value()),
            "axes": bool(self.axes_checkbox.isChecked()),
            "grid": bool(self.grid_checkbox.isChecked()),
            "wireframe": bool(self.wireframe_checkbox.isChecked()),
            "planes": bool(self.planes_checkbox.isChecked()),
            "fix_s8": bool(self.fix_s8_checkbox.isChecked()),
            "scientific_overlap_camera_affected": False,
            "interference_scale": [list(row) for row in self.interference_scale],
        }

    def set_display_settings(self, settings: Mapping[str, object]) -> None:
        """Restore view-only settings without changing scientific pose evidence."""

        payload = dict(settings)
        from cervical_imu_lab.video.model3d.grading import DEFAULT_SCALE, normalize_scale
        self._interference_scale = normalize_scale(payload.get("interference_scale", DEFAULT_SCALE))
        plane = str(payload.get("view_plane", "iso"))
        if plane not in {"xy", "xz", "yz", "iso"}:
            raise ValueError("saved model-view plane is unsupported")
        self._camera_plane = plane
        self._camera_flipped = bool(payload.get("view_flipped", False))
        self._camera_needs_alignment = True
        controls = (
            self.azimuth_spin,
            self.elevation_spin,
            self.roll_spin,
            self.zoom_spin,
            self.opacity_spin,
            self.projection_combo,
            self.axes_checkbox,
            self.grid_checkbox,
            self.wireframe_checkbox,
            self.planes_checkbox,
            self.fix_s8_checkbox,
        )
        for control in controls:
            control.blockSignals(True)
        try:
            for control, key in (
                (self.azimuth_spin, "azimuth_deg"),
                (self.elevation_spin, "elevation_deg"),
                (self.roll_spin, "roll_deg"),
                (self.zoom_spin, "zoom"),
                (self.opacity_spin, "opacity"),
            ):
                if key in payload:
                    control.setValue(float(payload[key]))
            if "projection" in payload:
                index = self.projection_combo.findData(str(payload["projection"]))
                if index < 0:
                    raise ValueError("saved model-view projection is unsupported")
                self.projection_combo.setCurrentIndex(index)
            for control, key in (
                (self.axes_checkbox, "axes"),
                (self.grid_checkbox, "grid"),
                (self.wireframe_checkbox, "wireframe"),
                (self.planes_checkbox, "planes"),
                (self.fix_s8_checkbox, "fix_s8"),
            ):
                if key in payload:
                    control.setChecked(bool(payload[key]))
                elif key in {"planes", "fix_s8"}:
                    control.setChecked(False)
        finally:
            for control in controls:
                control.blockSignals(False)
        if self._current_frame is not None:
            self._replace_frame(self._current_frame)
        self._display_settings_changed()

    def _display_settings_changed(self, *_args: object) -> None:
        settings = self.display_settings()
        if self._fix_s8_active != self.fix_s8_checkbox.isChecked():
            self._fix_s8_active = self.fix_s8_checkbox.isChecked()
            self._camera_fitted_to_dynamic = False
            if self._current_frame is not None:
                self._replace_frame(self._current_frame)
            else:
                self.fix_s8_status.setText("Fix S8 unavailable — no current S8 sensor centre.")
                self.fix_s8_status.setVisible(self._fix_s8_active)
        if self._plotter is not None:  # pragma: no cover - optional renderer
            try:
                camera = self._plotter.camera
                parallel = str(self.projection_combo.currentData()) == "orthographic"
                if bool(camera.GetParallelProjection()) != parallel:
                    if parallel:
                        self._plotter.enable_parallel_projection()
                    else:
                        self._plotter.disable_parallel_projection()
                if self._camera_needs_alignment:
                    self._align_renderer_camera()
                for name, control in (
                    ("azimuth", self.azimuth_spin),
                    ("elevation", self.elevation_spin),
                    ("roll", self.roll_spin),
                ):
                    value = float(control.value())
                    delta = value - self._last_camera_values[name]
                    if delta:
                        getattr(camera, name.capitalize())(delta)
                    self._last_camera_values[name] = value
                zoom = float(self.zoom_spin.value())
                ratio = zoom / max(self._last_camera_values["zoom"], np.finfo(float).eps)
                if ratio != 1.0:
                    camera.zoom(ratio)
                self._last_camera_values["zoom"] = zoom
                camera.OrthogonalizeViewUp()
                self._plotter.renderer.reset_camera_clipping_range()
                if self.axes_checkbox.isChecked():
                    self._plotter.show_axes()
                else:
                    self._plotter.hide_axes()
                self._update_grid()
                for holder_id, actor in self._actors.items():
                    pose_payload = self._current_snapshot.get(holder_id, {})
                    prop = actor.GetProperty()
                    evidence = str(pose_payload.get("evidence_state", "missing"))
                    prop.SetOpacity(
                        float(self.opacity_spin.value()) * (0.28 if evidence == "model_only" else 1.0)
                    )
                    if self.wireframe_checkbox.isChecked() or evidence == "model_only":
                        prop.SetRepresentationToWireframe()
                    else:
                        prop.SetRepresentationToSurface()
                self._update_planes()
                self._plotter.render()
                self.display_error_label.hide()
            except Exception as exc:
                self.display_error_label.setText(f"View update failed: {exc}")
                self.display_error_label.show()
        self.displaySettingsChanged.emit(settings)

    def reset_camera(self) -> None:
        self.align_view("iso")

    def shutdown(self) -> None:
        if self._plotter is not None:  # pragma: no cover - optional renderer
            try:
                self._plotter.close()
            except Exception:
                pass
            self._plotter = None


__all__ = [
    "HolderModelPose",
    "Model3DFrame",
    "Model3DPoseProvider",
    "Model3DSeriesPoseProvider",
    "Model3DViewer",
]
