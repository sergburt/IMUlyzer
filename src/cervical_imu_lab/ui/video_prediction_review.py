"""UI projection of immutable strict and raw tracking evidence."""

import numpy as np

from cervical_imu_lab.video.draft_predictions import WARNING, review_evidence


def evidence(tab, result):
    shape = tab.canvas.image_rgb.shape
    key = (id(result), shape[1], shape[0])
    if (
        getattr(tab, "_prediction_review_result", None) is not result
        or getattr(tab, "_prediction_review_key", None) != key
    ):
        tab._prediction_review_cache = review_evidence(result, (shape[1], shape[0]))
        tab._prediction_review_key = key
        tab._prediction_review_result = result
    return tab._prediction_review_cache


def frame_review(tab, result, row):
    review = evidence(tab, result)
    output = {}
    for column, sensor in enumerate(result.sensor_ids):
        points = review["selected_endpoints_xy"][row, column]
        reason = str(review["reason"][row, column])
        selected = review["selection"][row, column]
        tooltip = (
            f"{sensor} · frame {int(result.frame_indices[row])}\n{reason}\n"
            f"Draft policy: {selected[0]} (lower); {selected[1]} (upper).\n"
            f"Draft eligible: {bool(review['draft_inclusion_mask'][row, column])}. "
            "Yellow predictions are not manually reviewed observations."
        )
        tooltip += (
            f"\nVisibility F/B: {review['model_visibility'][:, row, column].tolist()}"
            f"\nConfidence F/B: {review['model_confidence'][:, row, column].tolist()}"
            f"\nF/B distance (source px): {review['disagreement_px'][row, column].tolist()}"
        )
        if review["disagreement_threshold_px"] is not None:
            tooltip += (
                f"\nGate distance (prepared px): {review['gate_disagreement_px'][row, column].tolist()}"
                f"; threshold {review['disagreement_threshold_px']}"
            )
        for attr in ("forward_backward_error_px", "support_point_count", "edge_length_ratio"):
            values = getattr(result, attr, None)
            if values is not None:
                tooltip += f"\n{attr}: {values[row, column]}"
        output[sensor] = {
            "points": points,
            "status": review["status"][row, column].tolist(),
            "tooltip": tooltip,
            "disagreement": bool(review["disagreement"][row, column]),
            "directions": review["direction_predictions_xy"][:, row, column],
            "direction_visible": review["model_visibility"][:, row, column],
            "direction_usable": review["direction_usable"][:, row, column],
        }
    return output


def navigate(tab, direction):
    result = tab._analysis_tracking_result()
    if result is None or tab.canvas.image_rgb is None:
        tab.statusMessage.emit("No tracking result to review.")
        return
    review = evidence(tab, result)
    frames = np.asarray(result.frame_indices)[review["needs_review"]]
    candidates = frames[frames > tab._frame_index] if direction > 0 else frames[frames < tab._frame_index]
    if not len(candidates):
        tab.statusMessage.emit(
            "No later frame needs review." if direction > 0 else "No earlier frame needs review."
        )
        return
    tab.pause_playback()
    tab.show_frame(int(candidates[0] if direction > 0 else candidates[-1]))


def draft_changed(tab):
    enabled = tab.allow_yellow_predictions.isChecked()
    tab.yellow_prediction_warning.setText(WARNING if enabled else "")
    tab.yellow_prediction_warning.setVisible(enabled)
    tab._refresh_comparison()
    tab.annotationSessionChanged.emit()
    tab.draftCalculationsChanged.emit()
