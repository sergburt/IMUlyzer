"""Append-only TAPNext evidence; mode/revision selection never runs inference.

Only small input descriptors are hashed on UI changes, never trajectory arrays.
Full numerical histories are persisted by the experiment-session bundle adapter.
"""

from concurrent.futures import CancelledError
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.persistence.video_history import TrackingHistoryDescriptor
from cervical_imu_lab.services.tracking_chronology import revision_date_label
from cervical_imu_lab.video.measurement_dataset import json_safe

MODES = ("forward_backward", "forward_only")
FIELD = "tracking_revision"


def mode_of(result):
    if isinstance(result, TrackingHistoryDescriptor):
        return result.facts["mode"]
    metadata = result.metadata
    mode = metadata.get(FIELD, {}).get("mode", metadata.get("tapnext_corrections", {}).get(
        "correction_mode", metadata.get("offline_workbench_run", {}).get(
            "tapnext_correction_mode", "forward_backward"))) or "forward_backward"
    if mode not in MODES:
        raise ValueError(f"Unknown tracking correction mode: {mode}")
    return mode


def inputs(tab):
    """Freeze execution inputs, excluding playhead, graph visibility and A/B UI."""
    from cervical_imu_lab.video.backends.neural_protocol import (
        load_runtime_manifest,
        with_model_input_resolution,
    )
    from cervical_imu_lab.video.backends.tapnext_corrections import CORRECTION_VERSION, FORWARD_VERSION
    from cervical_imu_lab.video.trial_alignment import timeline_identity
    from .video_plausibility import configuration
    from cervical_imu_lab.video.plausibility import POLICY as PLAUSIBILITY_POLICY

    runtime = load_runtime_manifest("tapnext")
    if runtime is not None:
        runtime = with_model_input_resolution(runtime, tab.model_input_resolution_combo.currentData())
    model = None
    if runtime is not None:
        from cervical_imu_lab.video.backends.neural_protocol import tracking_compatibility_identity

        model = tracking_compatibility_identity(runtime)
    return json_safe({
        "schema": "tapnext_tracking_inputs.v2",
        "mode": tab.correction_mode_combo.currentData(),
        "execution_version": (FORWARD_VERSION if tab.correction_mode_combo.currentData() == "forward_only"
                              else CORRECTION_VERSION),
        "video_sha256": tab._video_sha256,
        "video_timeline": timeline_identity(tab._timestamps),
        "reference_frame": tab._annotation_frame_index,
        "initial_edges": tab._reference_holder_edges(),
        "manual_references": tab._corrections,
        "stop_frame": tab.stop_frame_spin.value(),
        "profile": tab._profile_payload(),
        "sensor_center_offset_applied": tab.geometry_assistance_checkbox.isChecked(),
        "camera_anterior_sign": tab.camera_anterior_sign.currentData(),
        "preprocessing": tab._preprocessing_config().canonical_payload(),
        "tracking_config": tab._tracking_config_for_prepared_input(),
        "model": model,
        "reset_policy": "independent_holder_manual_endpoints_fresh_state_v1",
        "plausibility_configuration": configuration(tab),
        "plausibility_policy": PLAUSIBILITY_POLICY,
    })


def stamp(result, snapshot):
    mode = snapshot["mode"]
    if mode not in MODES:
        raise ValueError("Invalid correction mode for result revision")
    actual = result.metadata.get("tapnext_corrections", {}).get("correction_mode")
    if actual is not None and actual != mode:
        raise ValueError("Tracking execution mode differs from requested revision mode")
    record = {"id": str(uuid4()), "mode": mode,
              "created_utc": datetime.now(UTC).isoformat(),
              "inputs": snapshot, "inputs_sha256": hash_object(snapshot)}
    return replace(result, metadata={**result.metadata, FIELD: record})


def migrate(tab):
    """Retain legacy evidence, but never assert compatibility with today's edits."""
    history = tab._tapnext_mode_history
    candidates = [*tab._tapnext_result_revisions,
                  tab._tracking_results_by_backend.get("tapnext"), tab._tracking_result]
    known = {id(result) for rows in history.values() for result in rows}
    known_ids = {result.metadata.get(FIELD, {}).get("id")
                 for rows in history.values() for result in rows}
    for result in candidates:
        if isinstance(result, TrackingHistoryDescriptor) and not result.metadata[FIELD].get("id"):
            continue  # Never invent a modern revision for unlabelled legacy arrays.
        if result is None or result.backend_id != "tapnext" or id(result) in known:
            continue
        revision = result.metadata.get(FIELD, {}).get("id")
        if revision and revision in known_ids:
            continue
        known.add(id(result))
        mode = mode_of(result)
        if not revision:
            # Only add a revision label, never new measurements or input claims.
            revision = str(uuid4())
            wrapped = replace(result, metadata={**result.metadata, FIELD: {
                "id": revision, "mode": mode, "inputs": None, "inputs_sha256": None,
                "legacy_unverified_inputs": True}})
            if tab._tracking_result is result:
                tab._tracking_result = wrapped
            if tab._tracking_results_by_backend.get("tapnext") is result:
                tab._tracking_results_by_backend["tapnext"] = wrapped
            tab._tapnext_result_revisions = [
                wrapped if item is result else item for item in tab._tapnext_result_revisions]
            result = wrapped
        rows = history.setdefault(mode, [])
        if result.metadata[FIELD].get("legacy_unverified_inputs"):
            index = next((i for i, row in enumerate(rows)
                          if not row.metadata[FIELD].get("legacy_unverified_inputs")), len(rows))
            rows.insert(index, result)
        else:
            rows.append(result)
        known.add(id(result))
        known_ids.add(revision)
        tab._tapnext_selected_revisions.setdefault(mode, revision)


def append(tab, result):
    mode = mode_of(result)
    tab._tapnext_mode_history.setdefault(mode, []).append(result)
    tab._tapnext_selected_revisions[mode] = result.metadata[FIELD]["id"]


def validate(history, selections):
    """Fail closed before restoring corrupted/mislabelled numerical histories."""
    if not isinstance(history, dict) or not isinstance(selections, dict):
        raise ValueError("Invalid tracking mode history")
    if set(history) - set(MODES) or set(selections) - set(MODES):
        raise ValueError("Unknown tracking history mode")
    ids = set()
    for mode, rows in history.items():
        mode_ids = set()
        if not isinstance(rows, (list, tuple)):
            raise ValueError("Invalid tracking revision list")
        for result in rows:
            record = result.metadata.get(FIELD, {})
            key = record.get("id")
            if result.backend_id != "tapnext" or mode_of(result) != mode or not key or key in ids:
                raise ValueError("Invalid or duplicate tracking revision identity")
            snapshot = record.get("inputs")
            if snapshot is not None and (snapshot.get("mode") != mode or
                    hash_object(json_safe(snapshot)) != record.get("inputs_sha256")):
                raise ValueError("Tracking revision input identity mismatch")
            ids.add(key)
            mode_ids.add(key)
        if selections.get(mode) is not None and selections[mode] not in mode_ids:
            raise ValueError("Selected tracking revision does not exist in its mode")
    if set(selections) - set(history):
        raise ValueError("Selected tracking mode has no history")


def revision_matches(record, current):
    if current is None:
        return False
    if record.get("inputs_sha256") == hash_object(current):
        return True
    saved = record.get("inputs")
    if not saved or saved.get("schema") != "tapnext_tracking_inputs.v1":
        return False
    previous = dict(saved)
    modern = dict(current)
    previous["schema"] = modern["schema"]
    if previous.get("model") and modern.get("model"):
        omitted = {"python_executable", "repository_root", "worker_script", "checkpoint_path",
                   "validated", "checkpoint_file_stamp"}
        previous["model"] = {k: v for k, v in previous["model"].items() if k not in omitted}
        modern["model"] = {k: v for k, v in modern["model"].items() if k != "worker_sha256"}
    return hash_object(previous) == hash_object(modern)


def _current_inputs(tab):
    try:
        return inputs(tab)
    except (ValueError, TypeError, OSError, AttributeError):
        return None


def selected(tab, *, latest=False):
    mode = tab.correction_mode_combo.currentData()
    rows = tab._tapnext_mode_history.get(mode, [])
    if latest:
        current = _current_inputs(tab)
        matches = [r for r in rows if revision_matches(r.metadata[FIELD], current)]
        result = (matches or rows)[-1] if rows else None
    else:
        key = tab._tapnext_selected_revisions.get(mode)
        result = next((r for r in rows if r.metadata[FIELD]["id"] == key), None)
        if result is None and key is None:
            result = rows[-1] if rows else None
    if result is not None:
        tab._tapnext_selected_revisions[mode] = result.metadata[FIELD]["id"]
    return result


def is_current(tab, result=None):
    result = result if result is not None else tab._tracking_result
    if result is None:
        return False
    if result.backend_id != "tapnext":
        return True
    saved = result.metadata.get(FIELD, {}).get("inputs_sha256")
    # Legacy objects not yet adopted retain the pre-history workflow until migration.
    if FIELD not in result.metadata:
        return True
    return bool(saved and revision_matches(result.metadata[FIELD], _current_inputs(tab))
                and mode_of(result) == tab.correction_mode_combo.currentData())


def _revision_status(tab, result, current):
    """Display-only state; never use this label as a scientific verification gate."""
    record = result.metadata[FIELD]
    active = getattr(tab, "_tracking_result", None)
    if (isinstance(result, TrackingHistoryDescriptor) and active is not None
            and not isinstance(active, TrackingHistoryDescriptor)
            and active.metadata.get(FIELD, {}).get("id") == record.get("id")):
        record = active.metadata[FIELD]
    compatibility = (
        "Inputs unverified" if current is None or not record.get("inputs_sha256") else
        "Current" if revision_matches(record, current) else "Inputs changed"
    )
    if not isinstance(result, TrackingHistoryDescriptor):
        return "Current" if compatibility == "Current" else "Outdated — inputs changed or unverified"
    attempt = getattr(tab, "_tracking_revision_load_status", None)
    if attempt and attempt[0] == result.identity:
        state = attempt[1]
        if state == "loaded":
            active = getattr(tab, "_tracking_result", None)
            if (active is not None and not isinstance(active, TrackingHistoryDescriptor)
                    and active.metadata.get(FIELD, {}).get("id") == record["id"]):
                return f"Loaded / verified · {compatibility}"
        elif state in {"loading", "unavailable", "cancelled"}:
            return {"loading": "Loading…", "unavailable": "Unavailable — load failed",
                    "cancelled": "Load cancelled"}[state]
    catalogue = (getattr(tab, "_session_tracking_catalogue", None)
                 or getattr(tab, "_session_detached_tracking", {}).get("_history_catalogue"))
    state = (catalogue.state(result.identity)
             if catalogue is not None and result.identity in catalogue.descriptors else "unloaded")
    return {
        "loading": "Loading…", "missing": "Missing saved file", "invalid": "Verification failed",
        "cancelled": "Load cancelled", "verified_evicted": "Integrity checked · not loaded",
    }.get(state, "Not loaded")


def refresh_status(tab):
    if not hasattr(tab, "tracking_revision_combo"):
        return
    mode = tab.correction_mode_combo.currentData()
    rows = tab._tapnext_mode_history.get(mode, [])
    key = tab._tapnext_selected_revisions.get(mode)
    current = _current_inputs(tab) if rows else None
    fingerprint = hash_object(current) if current is not None else None
    combo = tab.tracking_revision_combo
    labels = [_revision_status(tab, result, current) for result in rows]
    presentation = (mode, tuple((r.metadata[FIELD]["id"], revision_date_label(r.metadata[FIELD]), label)
                               for r, label in zip(rows, labels, strict=True)), key, fingerprint)
    combo.setEnabled(bool(rows) and tab._active_worker is None)
    if getattr(tab, "_tracking_revision_presentation", None) == presentation:
        return
    tab._tracking_revision_presentation = presentation
    combo.blockSignals(True)
    combo.clear()
    if not rows:
        combo.addItem("Not processed.", None)
    for number, (result, label) in enumerate(zip(rows, labels, strict=True), 1):
        record = result.metadata[FIELD]
        combo.addItem(f"Revision {number} · {revision_date_label(record)} · {label}", record["id"])
    index = combo.findData(key)
    combo.setCurrentIndex(max(0, index))
    combo.blockSignals(False)


def activate(tab, *, latest=False):
    """Display exact saved arrays; never call result completion or RUN rebinding."""
    if not hasattr(tab, "track_button") or tab._active_worker is not None:
        return
    if (tab.backend_combo.currentData() or {}).get("id") != "tapnext":
        return
    migrate(tab)
    from .video_history_loading import resolve_tracking

    failure = None
    value = selected(tab, latest=latest)
    identity = value.identity if isinstance(value, TrackingHistoryDescriptor) else None
    tab._tracking_revision_load_status = (identity, "loading")
    refresh_status(tab)
    try:
        tab._tracking_result = resolve_tracking(tab, value)
        tab._tracking_revision_load_status = (identity, "loaded")
    except CancelledError:
        from .session_load_io import _current

        tab._tracking_revision_load_status = (identity, "cancelled")
        if _current.get() is not None:
            raise
        tab._tracking_result = None
        failure = "Tracking revision loading cancelled; no substitute used"
    except (OSError, ValueError, KeyError) as exc:
        tab._tracking_revision_load_status = (identity, "unavailable")
        tab._tracking_result = None
        failure = f"Selected tracking revision unavailable: {exc}; no substitute used"
    tab._offline_multipass_result = None
    tab._geometry_assisted_tracking = None
    tab.tapnext_representation_combo.blockSignals(True)
    tab.tapnext_representation_combo.setCurrentIndex(0)
    tab.tapnext_representation_combo.blockSignals(False)
    refresh_status(tab)
    tab.tracking_status.setText(failure or tab.tracking_revision_combo.currentText())
    previous = getattr(tab, "_tracking_history_display_only", False)
    tab._tracking_history_display_only = True
    try:
        tab._refresh_quality_plot()
        tab.show_frame(tab._frame_index)
        tab._refresh_comparison()
    finally:
        tab._tracking_history_display_only = previous
    tab._update_action_state()


def mode_changed(tab):
    activate(tab, latest=True)
    tab._preprocessing_changed()


def revision_changed(tab):
    key = tab.tracking_revision_combo.currentData()
    if key:
        tab._tapnext_selected_revisions[tab.correction_mode_combo.currentData()] = key
        activate(tab)
        tab.annotationSessionChanged.emit()
