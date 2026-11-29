"""Experiment trial selection and explicit, display-marked tracking range overrides."""

import numpy as np
from PySide6.QtCore import QSignalBlocker

from cervical_imu_lab.video.trial_alignment import timeline_identity, validate_alignment


def populate_scope(tab, trials):
    selector = tab.tracking_trial_selector
    previous = set(selector.checked_data())
    series = tab.source_combo.currentText()
    same = getattr(tab, "_tracking_scope_series", None) == series
    with QSignalBlocker(selector):
        selector.clear()
        for trial in trials:
            selector.add_check_item(f"{trial.trial_id} · {trial.direction}", trial.trial_id,
                                    checked=trial.trial_id in previous if same else True)
    tab._tracking_scope_series = series
    tab._tracking_manual_bounds = set()


def refresh_scope(tab, *, reset=False):
    if not hasattr(tab, "tracking_trial_selector") or tab._active_worker is not None:
        return
    if reset:
        tab._tracking_manual_bounds = set()
    selected = tab.tracking_trial_selector.checked_data()
    # Standalone annotation use remains possible without a Processing timing provider.
    provider = getattr(tab, "shared_alignment_provider", None)
    records, errors = {}, []
    if tab._reader is not None and tab._timestamps.size and (provider or tab._imu_run is not None):
        video = {"path": str(tab._video_path), "sha256": tab._video_sha256,
                 "timeline": timeline_identity(tab._timestamps)}
        for trial in selected:
            try:
                record = (provider(trial, video) if provider else
                          tab._imu_run.context.get("trial_video_alignments", {}).get(trial))
                records[trial] = validate_alignment(record, trial_id=trial, video_sha256=tab._video_sha256)
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f"{trial}: {exc}")
        if not selected:
            errors.append("Select at least one trial for tracking.")
    expected = None
    if records and not errors:
        first = min(item["segment_start_s"] for item in records.values())
        last = max(item["segment_end_s"] for item in records.values())
        expected = (max(0, int(np.searchsorted(tab._timestamps, first, side="right")) - 1),
                    min(len(tab._timestamps) - 1, int(np.searchsorted(tab._timestamps, last, side="left"))))
    tab._tracking_expected_bounds = expected
    tab._tracking_scope_records = records
    tab._tracking_scope_error = " · ".join(errors)
    if expected:
        manual = getattr(tab, "_tracking_manual_bounds", set())
        for name, spin, value in zip(("start", "end"), (tab.start_frame_spin, tab.stop_frame_spin),
                                     expected, strict=True):
            if name not in manual:
                with QSignalBlocker(spin):
                    spin.setValue(value)
    update_range_style(tab)


def range_edited(tab, name):
    tab._tracking_manual_bounds = {*getattr(tab, "_tracking_manual_bounds", set()), name}
    update_range_style(tab)
    tab._update_action_state()
    tab.annotationSessionChanged.emit()


def update_range_style(tab):
    expected = getattr(tab, "_tracking_expected_bounds", None)
    for index, spin in enumerate((tab.start_frame_spin, tab.stop_frame_spin)):
        mismatch = expected is not None and spin.value() != expected[index]
        spin.setProperty("processingRangeMismatch", mismatch)
        spin.setStyleSheet("QSpinBox { color: #c62828; border: 1px solid #c62828; }" if mismatch else "")
        spin.setToolTip((f"Processing expects frame {expected[index]}. " if expected else
                         "Processing frame range unavailable. ") +
                        "Manual tracking bounds do not edit trial alignment or saved RUNs.")
    note = getattr(tab, "_tracking_scope_error", "")
    if not note and expected:
        note = f"Processing range: frames {expected[0]}–{expected[1]} (inclusive)."
    if tab._annotation_frame_index is not None:
        reference = tab._annotation_frame_index
        note += f" Tracking runs forward from mapping frame {reference} to {tab.stop_frame_spin.value()}."
        if tab.start_frame_spin.value() < reference:
            note += (f" Frames {tab.start_frame_spin.value()}–{reference - 1} remain uncovered; "
                     "trials starting there cannot use video geometry. Map an earlier frame to cover them.")
    tab.tracking_scope_note.setText(note)


def capture_scope(tab):
    return {"trials": list(tab.tracking_trial_selector.checked_data()),
            "start_frame": tab.start_frame_spin.value(), "end_frame": tab.stop_frame_spin.value(),
            "tracking_initialization_frame": tab._annotation_frame_index,
            "uncovered_prefix_frames": (
                [tab.start_frame_spin.value(), tab._annotation_frame_index - 1]
                if tab._annotation_frame_index is not None
                and tab.start_frame_spin.value() < tab._annotation_frame_index else None),
            "manual_bounds": sorted(getattr(tab, "_tracking_manual_bounds", set())),
            "alignment_identities": {trial: record["alignment_sha256"] for trial, record in
                                     getattr(tab, "_tracking_scope_records", {}).items()}}


def restore_scope(tab, payload):
    from PySide6.QtCore import Qt

    if not isinstance(payload, dict):
        return
    selected = payload.get("trials", [])
    if not isinstance(selected, list) or not all(isinstance(trial, str) for trial in selected):
        raise ValueError("Invalid Video tracking trial selection")
    selector = tab.tracking_trial_selector
    for row in range(selector.count()):
        item = selector.model().item(row)
        item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) in selected
                           else Qt.CheckState.Unchecked)
    selector._update_summary()
    refresh_scope(tab, reset=True)
    actual = {trial: record["alignment_sha256"] for trial, record in tab._tracking_scope_records.items()}
    if not actual or actual != payload.get("alignment_identities"):
        return  # Keep Processing defaults; do not import stale timing overrides.
    for name, spin, key in (("start", tab.start_frame_spin, "start_frame"),
                            ("end", tab.stop_frame_spin, "end_frame")):
        value = payload.get(key)
        if name in payload.get("manual_bounds", []):
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < len(tab._timestamps):
                raise ValueError("Loaded Video tracking frame range is outside the current source")
            with QSignalBlocker(spin):
                spin.setValue(value)
            tab._tracking_manual_bounds.add(name)
    update_range_style(tab)
