"""Explicit configuration and append-only checks for existing TAPNext results."""
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QLabel, QMessageBox,
)

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.video.measurement_dataset import json_safe
from cervical_imu_lab.video.plausibility import (
    FIELD, POLICY, PlausibilityConfig, apply_plausibility, config_from_payload,
)


def configuration(tab):
    return config_from_payload(getattr(tab, "_plausibility_configuration", None)).payload()


def settings(tab):
    if tab._active_worker is not None:
        tab.statusMessage.emit("Wait for tracking to finish before changing plausibility settings.")
        return
    dialog = QDialog(tab)
    dialog.setWindowTitle("Neural prediction plausibility checks")
    layout = QFormLayout(dialog)
    note = QLabel(
        "Application-side checks, not neural-model settings.\n"
        "Flagged predictions remain available for review but are excluded from calculations,\n"
        "including the yellow-prediction draft option. Manual keyframes are preserved.\n"
        "Motion limits are per 1/30 second, scaled using native video timestamps.\n"
        "Coherent motion of at least three other holders is removed from the motion check.\n"
        "These are engineering review thresholds, not validated accuracy limits.\n"
        "Changes affect future runs. Use Check saved predictions to create a checked revision."
    )
    note.setWordWrap(True)
    layout.addRow(note)
    fields = {}
    specs = (
        ("minimum_length_ratio", "Minimum edge length / reviewed length", .01, .99),
        ("maximum_length_ratio", "Maximum edge length / reviewed length", 1.01, 100),
        ("maximum_endpoint_step_px", "Maximum endpoint step (source px at 30 fps)", .1, 1000),
        ("maximum_relative_step_px", "Maximum step relative to chain (px at 30 fps)", .1, 1000),
        ("maximum_rotation_deg", "Maximum relative rotation (degrees at 30 fps)", 1, 179),
    )
    current = configuration(tab)
    for name, label, low, high in specs:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(2)
        spin.setValue(current[name])
        layout.addRow(label, spin)
        fields[name] = spin
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
                               | QDialogButtonBox.StandardButton.RestoreDefaults)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(
        lambda: [spin.setValue(PlausibilityConfig().payload()[key]) for key, spin in fields.items()])
    layout.addRow(buttons)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        tab._plausibility_configuration = PlausibilityConfig(**{key: spin.value() for key, spin in fields.items()}).payload()
        tab.annotationSessionChanged.emit()
        tab._update_action_state()


def checked_revision(original, config):
    """Derive a new identity without pretending today's editor inputs were run."""
    result = apply_plausibility(original, config)
    if result is original:
        return original
    prior = dict(original.metadata.get("tracking_revision", {}))
    if not prior.get("id"):
        raise ValueError("Select a saved tracking revision before applying this check")
    snapshot = json_safe(prior.get("inputs"))
    if snapshot is not None:
        snapshot["plausibility_configuration"] = dict(config)
        snapshot["plausibility_policy"] = POLICY
    record = {
        **prior, "id": str(uuid4()), "created_utc": datetime.now(UTC).isoformat(),
        "inputs": snapshot, "inputs_sha256": hash_object(snapshot) if snapshot is not None else None,
        "parent_revision_id": prior["id"], "derived_operation": "application_plausibility_check_no_inference",
    }
    return replace(result, metadata={**result.metadata, "tracking_revision": record})


def check_saved(tab):
    if tab._active_worker is not None or getattr(tab, "_active_model3d_worker", None) is not None:
        tab.statusMessage.emit("Wait for active processing to finish before checking saved predictions.")
        return
    original = tab._tracking_result
    if original is None or original.backend_id != "tapnext" or tab._tapnext_baseline_selected():
        QMessageBox.information(tab, "Plausibility check", "Select a saved corrected TAPNext++ result first.")
        return
    try:
        result = checked_revision(original, configuration(tab))
        if result is original:
            tab.statusMessage.emit("This revision already has these plausibility checks.")
            return
        from . import video_tracking_history as history

        history.migrate(tab)
        history.append(tab, result)
        tab._tracking_result = result
        tab._tracking_results_by_backend["tapnext"] = result
        tab._tapnext_result_revisions.append(result)
        # Activate through the normal history path: exact historical RUN bindings
        # are not changed. New calculations can explicitly select this revision.
        history.activate(tab)
        count = result.metadata[FIELD]["rejected_count"]
        tab.tracking_status.setText(
            f"Plausibility check: {count:,} holder-frame predictions need review. "
            "New checked revision; original retained. No retracking. Save the session to retain it."
        )
        tab.annotationSessionChanged.emit()
    except (ValueError, TypeError, KeyError) as exc:
        QMessageBox.warning(tab, "Plausibility check", str(exc))
