"""Capture/restore all-series Data settings without exporting core evidence."""

from PySide6.QtCore import QModelIndex, QSignalBlocker, Qt

from cervical_imu_lab.services.calibration_review import CalibrationScope, configuration_sha256
from cervical_imu_lab.services.data_setup import DRAFT_FIELDS, review_from_draft
from .calibration_status import trial_source_hash


def session_id(window):
    active = getattr(window.sessions, "record", None)
    return active["session_id"] if active else "unsaved-experiment"


def capture_data_setup(window):
    panel = window.calibration_tab
    model = window.project_tab.trial_model
    trials = {}
    for record in window.adapter.trial_records():
        digest = trial_source_hash(window.adapter, record)
        scope = CalibrationScope(session_id(window), record.trial_id, digest)
        review = panel._reviews.get(scope)
        serialized = review.to_dict() if review is not None else {}
        trials[record.trial_id] = {
            "source_sha256": digest,
            "calibration": ({key: serialized.get(key) for key in sorted(DRAFT_FIELDS)}
                            if review is not None else None),
        }
    active = model.trial_at(window.project_tab.table.currentIndex().row())
    return {"schema": 1, "trials": trials,
            "selected_trials": list(model.included_trial_ids()),
            "active_trial": active.trial_id if active else None,
            "view_index": window.data_qc_workspace.views.currentIndex(),
            "sensor": panel.sensor_selector.currentText()}


def restore_data_setup(window, data):
    panel = window.calibration_tab
    model = window.project_tab.trial_model
    target_session = session_id(window)
    config = configuration_sha256(window.algorithm_tab.parameter_values())
    # Only replace exact destination-session/source drafts. Other sessions and
    # historical source revisions remain untouched in the full-session store.
    scopes = {CalibrationScope(target_session, trial, row["source_sha256"])
              for trial, row in data["trials"].items()}
    payload = panel.capture_reviews()
    payload["reviews"] = [r for r in payload["reviews"]
                          if CalibrationScope(**r["scope"]) not in scopes]
    for trial, row in data["trials"].items():
        review = review_from_draft(trial, row, target_session, config)
        if review is not None:
            payload["reviews"].append(review.to_dict())
    with QSignalBlocker(panel), QSignalBlocker(window.project_tab), \
            QSignalBlocker(window.project_tab.table.selectionModel()):
        panel.restore_reviews(payload)
        model._included = set(data["selected_trials"])
        window._selected_trials = model.included_trial_ids()
        if model.rowCount():
            model.dataChanged.emit(model.index(0, 0), model.index(model.rowCount() - 1, 0),
                                   [Qt.ItemDataRole.CheckStateRole])
        table = window.project_tab.table
        if data["active_trial"] is None:
            table.clearSelection()
            table.setCurrentIndex(QModelIndex())
        else:
            for row in range(model.rowCount()):
                if model.trial_at(row).trial_id == data["active_trial"]:
                    table.selectRow(row)
                    break
        window._sync_calibration_scope(restoring=True)
        window.data_qc_workspace.views.setCurrentIndex(data["view_index"])
        index = panel.sensor_selector.findText(data["sensor"])
        if index >= 0:
            panel.sensor_selector.setCurrentIndex(index)
    window.data_qc_workspace.source_label.setText(panel.scope_label.text())
    window.data_qc_workspace.refresh_raw_qc()
    window._refresh_calibration_status()
