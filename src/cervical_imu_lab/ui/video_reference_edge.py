"""One independently mapped image-space edge calibrates every holder."""

from copy import deepcopy

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget


def install(tab, form):
    tab._reference_edge_calibration = None
    tab._reference_edge_clicks = None
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    tab.reference_edge_button = QPushButton("Draw common reference edge")
    tab.reference_edge_button.clicked.connect(lambda: begin(tab))
    layout.addWidget(tab.reference_edge_button)
    form.addRow(row)
    tab.reference_edge_note = QLabel("No separate reference line: legacy edge-length geometry.")
    tab.reference_edge_note.setWordWrap(True)
    form.addRow(tab.reference_edge_note)


def begin(tab):
    if tab._reference_edge_clicks is not None:
        tab._reference_edge_clicks = None
        tab.canvas._reference_edge_drawing = False
        tab.reference_edge_button.setText("Draw common reference edge")
        refresh(tab)
        tab._update_action_state()
        return
    if tab._reader is None or tab._annotation_frame_index is None:
        tab.reference_edge_note.setText("Select the first mapping frame before drawing the reference edge.")
        return
    if tab._active_worker is not None or tab._active_model3d_worker is not None:
        return
    tab.pause_playback()
    tab.show_frame(tab._annotation_frame_index)
    tab._reference_edge_clicks = []
    tab.canvas.set_roi_drawing_enabled(False)
    tab.canvas.set_mapping_target(None)
    tab.canvas._reference_edge_drawing = True
    tab.reference_edge_button.setText("Cancel reference edge")
    tab.reference_edge_note.setText("Click the two ends of ONE full reference edge, shared by S1–S8.")
    tab._update_action_state()


def clicked(tab, point):
    if tab._reference_edge_clicks is None:
        return
    if tab._frame_index != tab._annotation_frame_index:
        begin(tab)  # Cancel, without touching the previous calibration.
        tab.reference_edge_note.setText("Reference drawing cancelled: return to the first mapping frame.")
        return
    image = tab.canvas.image_rgb
    point = np.asarray(point, float)
    if (image is None or point.shape != (2,) or not np.isfinite(point).all()
            or not (0 <= point[0] < image.shape[1] and 0 <= point[1] < image.shape[0])):
        tab.reference_edge_note.setText("Both reference endpoints must lie inside the video image.")
        return
    tab._reference_edge_clicks.append(np.asarray(point, float).tolist())
    if len(tab._reference_edge_clicks) != 2:
        tab.canvas._reference_scale_line = [point.tolist(), point.tolist()]
        tab.canvas._redraw_overlays()
        tab.reference_edge_note.setText("First endpoint set. Click the other end of the full reference edge.")
        return
    points = np.asarray(tab._reference_edge_clicks, float)
    if np.linalg.norm(points[1] - points[0]) <= 1e-9:
        tab._reference_edge_clicks = []
        tab.reference_edge_note.setText("Reference endpoints must be distinct; click both ends again.")
        return
    tab._reference_edge_calibration = {
        "endpoints_xy": points.tolist(), "frame_index": tab._frame_index,
        "timestamp_s": float(tab._timestamps[tab._frame_index]),
        "video_sha256": tab._video_sha256,
        "role": "single_common_reference_edge_for_all_sensors",
    }
    tab._reference_edge_clicks = None
    tab.canvas._reference_edge_drawing = False
    tab.reference_edge_button.setText("Draw common reference edge")
    refresh(tab)
    tab._profile_changed()
    tab.annotationSessionChanged.emit()


def length(tab):
    record = getattr(tab, "_reference_edge_calibration", None)
    if record is None:
        return None
    return validate(record, tab._video_sha256, tab._annotation_frame_index, tab._timestamps,
                    tab.canvas.image_rgb.shape[:2] if tab.canvas.image_rgb is not None else None)


def validate(record, video_sha256, frame_index, timestamps, image_shape=None):
    if not isinstance(record, dict):
        raise ValueError("Common reference edge must contain its frame and source identity")
    if record.get("video_sha256") != video_sha256:
        raise ValueError("Common reference edge belongs to another video; redraw it")
    if (not isinstance(frame_index, int) or record.get("frame_index") != frame_index
            or not 0 <= frame_index < len(timestamps)):
        raise ValueError("Common reference edge must be drawn at the first mapping frame; redraw it")
    timestamp = record.get("timestamp_s")
    if (not isinstance(timestamp, (int, float))
            or not np.isclose(timestamp, timestamps[frame_index], rtol=0, atol=1e-9)):
        raise ValueError("Common reference edge timestamp does not match the video mapping frame")
    points = np.asarray(record.get("endpoints_xy"), float)
    if points.shape != (2, 2) or not np.isfinite(points).all():
        raise ValueError("Common reference edge has invalid endpoints")
    if image_shape is not None and (np.any(points < 0)
                                   or np.any(points >= np.asarray(image_shape[::-1]))):
        raise ValueError("Common reference edge endpoints lie outside the video image")
    value = float(np.linalg.norm(points[1] - points[0]))
    if value <= 1e-9:
        raise ValueError("Common reference edge must have positive length")
    return value


def restore(tab, value):
    if value is not None:
        validate(value, tab._video_sha256, tab._annotation_frame_index, tab._timestamps,
                 tab.canvas.image_rgb.shape[:2] if tab.canvas.image_rgb is not None else None)
    tab._reference_edge_calibration = deepcopy(value)
    tab._reference_edge_clicks = None
    tab.canvas._reference_edge_drawing = False
    length(tab)
    refresh(tab)
    tab._refresh_centers()


def refresh(tab):
    record = getattr(tab, "_reference_edge_calibration", None)
    line = (record["endpoints_xy"] if record and
        record["video_sha256"] == tab._video_sha256 and record["frame_index"] == tab._frame_index else None)
    if line != getattr(tab.canvas, "_reference_scale_line", None):
        tab.canvas._reference_scale_line = line
        tab.canvas._redraw_overlays()
    if tab._reference_edge_clicks is not None:
        return
    if record:
        value = float(np.linalg.norm(np.diff(np.asarray(record["endpoints_xy"], float), axis=0)))
        tab.reference_edge_note.setText(
            f"Common edge: {value:.3f} px · frame {record['frame_index']} · "
            "shared by S1–S8. Sensor-edge midpoints/directions remain frame-specific. "
            "Changed calibration requires retracking and a new Preview/RUN."
        )
    else:
        tab.reference_edge_note.setText("No separate reference line: legacy edge-length geometry.")
