"""Explicit recovery of exact library evidence into the Video history selector.

No inference, editor-mapping replacement, registry publication or RUN rebinding.
Library I/O runs through the cancellable session loader, not on the GUI thread.
"""

from concurrent.futures import CancelledError
from types import SimpleNamespace
from zipfile import BadZipFile

import numpy as np
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QInputDialog, QMessageBox

from cervical_imu_lab.video.measurement_dataset import tracking_from_dataset
from cervical_imu_lab.video.trial_alignment import timeline_identity

from . import video_tracking_history as history
from .video_history_loading import _resolve_in_worker


def matching_rows(library, source, times):
    rows, errors = library.list()
    timeline = timeline_identity(times)
    return [row for row in rows if row["backend"] == "tapnext"
            and row["video_identity"]["sha256"] == source
            and row["video_identity"].get("timeline") == timeline], errors


def load_result(library, key, source, times):
    """Verify full source timeline and exact frame support before any UI mutation."""
    try:
        dataset = library.load(key, source)
    except (BadZipFile, EOFError) as exc:
        raise ValueError("Saved tracking archive is corrupt or incomplete") from exc
    if dataset["video_identity"].get("timeline") != timeline_identity(times):
        raise ValueError("Saved tracking has a different video timeline")
    result = tracking_from_dataset(dataset, strict=True)
    indices = result.frame_indices
    if (not len(indices) or np.any(indices < 0) or np.any(indices >= len(times))
            or not np.array_equal(result.timestamps_s, times[indices])):
        raise ValueError("Saved tracking timestamps differ from the open source video")
    mode = history.mode_of(result)
    history.validate({mode: [result]}, {})
    return result


def adopt(tab, result):
    """Append once and display; an existing revision is never overwritten."""
    if tab._active_worker is not None or getattr(tab, "_active_model3d_worker", None) is not None:
        raise ValueError("Wait for the active Video operation to finish")
    mode = history.mode_of(result)
    history.validate({mode: [result]}, {})
    key = result.metadata[history.FIELD]["id"]
    backend_index = next((i for i in range(tab.backend_combo.count())
                          if (tab.backend_combo.itemData(i) or {}).get("id") == "tapnext"), -1)
    mode_index = tab.correction_mode_combo.findData(mode)
    if backend_index < 0 or mode_index < 0:
        raise ValueError("Saved tracking backend or mode is unavailable in this view")
    history.migrate(tab)
    existing = next((row for rows in tab._tapnext_mode_history.values() for row in rows
                     if row.metadata[history.FIELD]["id"] == key), None)
    if existing is not None and history.mode_of(existing) != mode:
        raise ValueError("Existing tracking revision has a conflicting processing mode")
    if existing is None:
        history.append(tab, result)
    else:
        # Preserve the session's own evidence even if another archive reuses its ID.
        tab._tapnext_selected_revisions[mode] = key
    with QSignalBlocker(tab.backend_combo), QSignalBlocker(tab.correction_mode_combo):
        tab.backend_combo.setCurrentIndex(backend_index)
        tab.correction_mode_combo.setCurrentIndex(mode_index)
    history.activate(tab)
    tab.annotationSessionChanged.emit()
    return existing is None


def choose(tab):
    """Offer only this movie's saved TAPNext revisions, including recovered results."""
    if tab._active_worker is not None or getattr(tab, "_active_model3d_worker", None) is not None:
        return
    manager = getattr(tab, "tracking_library_publisher", None)
    source = str(getattr(tab, "_video_sha256", "") or "").lower()
    times = np.array(getattr(tab, "_timestamps", ()), dtype=float, copy=True)
    if manager is None or not source or not len(times):
        QMessageBox.information(tab, "Tracking Library", "Open the matching source video first.")
        return
    times.setflags(write=False)
    try:
        rows, errors = _resolve_in_worker(tab, SimpleNamespace(identity="library catalogue"),
                                         lambda: matching_rows(manager.library, source, times))
        if not rows:
            detail = "\nSome library entries could not be read: " + "; ".join(errors[:3]) if errors else ""
            QMessageBox.information(tab, "Tracking Library",
                                    "No saved TAPNext results match this exact source video and timeline." + detail)
            return
        labels = [f"{row['created_utc']} · {row['mode'].replace('_', '-')} · "
                  f"{row['start_s']:.2f}–{row['end_s']:.2f} s · {row['revision_id']}"
                  for row in rows]
        label, accepted = QInputDialog.getItem(
            tab, "Load from Tracking Library", "Saved result for this video:", labels, 0, False)
        if not accepted:
            return
        row = rows[labels.index(label)]
        result = _resolve_in_worker(tab, SimpleNamespace(identity=row["revision_id"]),
                                    lambda: load_result(manager.library, row["dataset_sha256"], source, times))
        if (str(getattr(tab, "_video_sha256", "") or "").lower() != source
                or not np.array_equal(times, tab._timestamps)):
            raise ValueError("The active source video changed during loading; result not imported")
        added = adopt(tab, result)
        QMessageBox.information(tab, "Tracking Library",
            ("Saved tracking added to Video history." if added else "Revision already exists; selected existing evidence.")
            + "\nSave the session to retain this selection. No retracking or RUN changes were performed."
            + "\nAn 'inputs changed' label means the current editor settings differ from the saved result.")
    except CancelledError:
        return
    except (OSError, ValueError, KeyError, TypeError) as exc:
        QMessageBox.warning(tab, "Tracking Library", f"Could not load saved tracking: {exc}")
