"""3D edits share Video's correction drafts, never frozen tracking arrays."""

from bisect import bisect_left, bisect_right

import numpy as np

from cervical_imu_lab.video.model3d.grading import grade_values, measured_depths, normalize_scale
from cervical_imu_lab.video.pending_review import pending_review, review_context

from .model3d_sources import source_metadata


def same_editable_revision(workspace):
    video = workspace.video
    selected = workspace.selected_tracking_result()
    active = video._analysis_tracking_result()
    if selected is None or active is None or workspace._video_hash != video._video_sha256:
        return False
    a, b = source_metadata(selected), source_metadata(active)
    return (a["tracking_sha256"], a["revision_id"]) == (b["tracking_sha256"], b["revision_id"])


def editable_observations(workspace, frame):
    if not same_editable_revision(workspace):
        return {}
    from cervical_imu_lab.video.models import HolderEdge
    from cervical_imu_lab.video.rigid_holder import edge_to_pose

    tracking = workspace.selected_tracking_result()
    observations = {}
    for sensor, row in workspace.video._corrections.get(frame, {}).items():
        if sensor not in tracking.sensor_ids or not row.get("visible", False):
            continue
        if row.get("source") not in {"investigator_manual_keyframe_draft", "investigator_reviewed_keyframe"}:
            continue
        try:
            edge = HolderEdge(sensor, row["lower_xy"], row["upper_xy"], frame_index=frame)
            observations[sensor] = (
                edge.endpoints_xy, np.asarray(edge_to_pose(edge, tracking.profile).center_xy),
            )
        except (ValueError, KeyError, TypeError):
            continue
    return observations


class ModelReviewController:
    def __init__(self, workspace):
        self.workspace = workspace
        self.video = workspace.video
        self._pending_key = None
        self._pending = None
        self._review_epoch = 0
        self._navigation_report = None
        self._navigation_key = None
        self._navigation_frames = []
        workspace.canvas.edgeChanged.connect(self.edit)
        workspace.add_keyframe_button.clicked.connect(self.store)
        self.video.annotationSessionChanged.connect(self.changed)
        self.video.trackingCompleted.connect(self.changed)

    def reason(self):
        w, v = self.workspace, self.video
        if v._active_worker is not None or v._active_model3d_worker is not None:
            return "Wait for tracking/model build to finish before editing."
        if w._playing:
            return "Pause playback to edit reviewed points."
        if not same_editable_revision(w):
            return "Select the same tracking revision in Video to edit shared keyframes."
        if (not v._reviewed_keyframes_selected() or v._tapnext_baseline_selected()
                or v._validation_annotation_mode):
            return "Select a correction-capable backend and corrected result in Video."
        if v._annotation_frame_index is None or w._frame_index <= v._annotation_frame_index:
            return "Edit the initial mapping in Video; later frames can be reviewed here."
        return ""

    def refresh(self):
        w = self.workspace
        reason = self.reason()
        w.canvas.set_editable(not reason)
        w.canvas.set_mapping_enabled(False)
        w.add_keyframe_button.setEnabled(not reason)
        w.add_keyframe_button.setToolTip(
            reason or "Drag observed endpoints, then confirm the edited holders."
        )
        result = w.selected_tracking_result()
        key = (id(result), self._review_epoch, self.video._video_sha256)
        if key != self._pending_key:
            self._pending_key = key
            self._pending = pending_review(result.metadata, review_context(self.video)) if result else None
        pending = self._pending if same_editable_revision(w) else None
        message = pending["message"] if pending and pending["status"] == "pending" else ""
        if message:
            message += " Tracking and interference results still use the saved revision."
        w.review_status.setText(message)
        w.review_status.setVisible(bool(message))
        self._refresh_navigation()

    def correction_frames(self):
        """Non-clear sampled frames, graded exactly like the current timeline.

        The workspace exposes a report only for its selected compatible sidecar.
        Manual drafts do not remove targets: they do not change saved evidence.
        Grade zero is the clear (normally green) band, regardless of its RGB tint.
        """
        w, v = self.workspace, self.video
        report = w._report
        if report is None or w.selected_tracking_result() is None or v._reader is None:
            self._navigation_report = None
            self._navigation_key = None
            self._navigation_frames = []
            return []
        scale = normalize_scale(w.viewer.interference_scale)
        key = (scale, len(v._timestamps))
        if report is not self._navigation_report or key != self._navigation_key:
            # Reports are immutable. Cache grading across playback ticks, but
            # invalidate immediately for a new sidecar/revision or display scale.
            grades = grade_values(measured_depths(report), scale)
            frames = report.frame_indices[np.any(grades != 0, axis=1)]
            self._navigation_frames = sorted({int(f) for f in frames if 0 <= f < len(v._timestamps)})
            self._navigation_report, self._navigation_key = report, key
        return self._navigation_frames

    def _refresh_navigation(self):
        w = self.workspace
        frames = self.correction_frames()
        for button, available in (
            (w.previous_correction_button, bisect_left(frames, w._frame_index) > 0),
            (w.next_correction_button, bisect_right(frames, w._frame_index) < len(frames)),
        ):
            button.setEnabled(available)
            button.setToolTip(
                "Pause and jump to the nearest frame with any pair above the clear/green band "
                "or grey/unavailable, using the current interference scale. Review candidate only; "
                "no points are changed."
                if available else (
                    "Build or load a compatible 3D sidecar for the selected revision to find review frames."
                    if w._report is None else
                    "No further non-clear sampled frame in this direction at the current interference scale."
                )
            )

    def seek_correction(self, direction):
        w = self.workspace
        frames = self.correction_frames()
        index = (bisect_left(frames, w._frame_index) - 1 if direction < 0
                 else bisect_right(frames, w._frame_index))
        if 0 <= index < len(frames):
            w.pause()
            w.show_frame(frames[index])

    def edit(self, sensor, lower, upper):
        if self.reason():
            return
        points = np.asarray((lower, upper), float)
        image = self.workspace.canvas.image_rgb
        if (image is None or points.shape != (2, 2) or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points >= [image.shape[1], image.shape[0]])
                or np.linalg.norm(points[1] - points[0]) < 1e-9):
            self.workspace._show_observations(self.workspace._frame_index)
            return
        self.video.record_review_edge(self.workspace._frame_index, sensor, lower, upper)

    def store(self):
        if not self.reason():
            drafts = self.video._corrections.get(self.workspace._frame_index, {})
            if not any(row.get("source") == "investigator_manual_keyframe_draft" for row in drafts.values()):
                self.workspace.review_status.setText(
                    "Drag the observed endpoints first; no manual draft to add."
                )
                self.workspace.review_status.show()
                return
            self.video.store_reviewed_keyframe_at(self.workspace._frame_index)
            self.changed()

    def changed(self, *_args):
        w = self.workspace
        if w._closed:
            return
        self._review_epoch += 1
        w._show_observations(w._frame_index)
        w.alignment_controller.draw_contours(w._frame_index)
        w.alignment_controller.draw_video_contours(self.video._frame_index)
        self.refresh()

    def shutdown(self):
        self.video.annotationSessionChanged.disconnect(self.changed)
        self.video.trackingCompleted.disconnect(self.changed)
