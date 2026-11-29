"""One setup-only JSON for every configured Video source and its CAD setup."""

import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path

from cervical_imu_lab.persistence.hashing import hash_file
from cervical_imu_lab.services.shared_video_registry import identity
from cervical_imu_lab.video.measurement_dataset import json_safe

from .video_setup import SETUP_FIELDS, capture_video_setup, load_video_setup, video_setup_path

COLLECTION_SCHEMA = "cervical_imu_lab.video_setup_collection.v2"
MODEL_FIELDS = ("model_alignment", "display_settings", "setup_collapsed", "camera_collapsed",
                "analysis_collapsed", "view_sizes", "panel_sizes")


def capture_views(tab):
    return {
        **{key: getattr(tab, f"show_{key}").isChecked()
           for key in ("edges", "centers", "chain", "holder_contours", "labels")},
        "loop": tab.loop_checkbox.isChecked(), "speed": tab.speed_combo.currentData(),
        "quick_view": tab.shared_plots.tabs.currentIndex() if hasattr(tab, "shared_plots") else 0,
    }


def _model_setup(descriptor, library=None):
    state = json_safe({k: v for k, v in (descriptor.get("workspace_state") or {}).items()
                       if k in MODEL_FIELDS})
    # Configuration is reusable, but an old result's confirmation is not.
    state.get("model_alignment", {}).pop("confirmed_sha256", None)
    return {"state": state, "library": json_safe(library)}


def _sanitize_entry(entry):
    entry = json_safe(entry)
    entry.pop("setup_sha256", None)
    entry["state"] = {k: v for k, v in entry["state"].items() if k in SETUP_FIELDS}
    entry["state"].get("video_selection", {}).pop("temporal", None)
    # Keep the backend choice, not the runtime/provenance of a calculated result.
    entry["state"].get("tracking_backend_identity", {}).pop("saved_result_runtime", None)
    return entry


def _retained_entry(payload, directory):
    from .session_video import _relative_file
    from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle

    envelope = json.loads(_relative_file(Path(directory), payload["annotation"]).read_text(encoding="utf-8"))
    state = envelope.get("ui_state", envelope.get("annotation", envelope))
    descriptor = state.get("model3d_diagnostic", {})
    catalogue = descriptor.get("model_catalogue_artifact")
    library = None
    if catalogue:
        path = _relative_file(Path(directory), catalogue["path"])
        if hash_file(path) != catalogue["sha256"]:
            raise ValueError("Retained CAD setup checksum mismatch")
        library = load_tracking_bundle(path)
    sync = state.get("synchronization", {})
    return _sanitize_entry({
        "state": state, "trial_id": state.get("trial_id"),
        "video_identity": {"sha256": state["source_video_sha256"]},
        "alignment": sync.get("diagnostics", {}).get("alignment"),
        "view_settings": payload.get("setup_view_settings", {}),
        "model3d_setup": _model_setup(descriptor, library),
    })


def save_collection(tab, path):
    if tab._active_worker is not None or tab._active_model3d_worker is not None:
        raise ValueError("Wait for Video/3D processing to finish before saving setup")
    entries = {}
    for digest, (payload, directory) in getattr(tab, "_video_source_sessions", {}).items():
        if digest != tab._video_sha256:
            entries[digest] = _retained_entry(payload, directory)
    # Imported setups not visited yet must survive a subsequent save too.
    entries.update(deepcopy(getattr(tab, "_pending_video_setups", {})))
    active = capture_video_setup(tab)
    active["view_settings"] = capture_views(tab)
    workspace = getattr(tab, "_dedicated_model3d_workspace", None)
    if workspace is not None:
        active["model3d_setup"] = _model_setup(
            {"workspace_state": workspace.session_state()},
            workspace.alignment_controller.library_payload(),
        )
    entries[tab._video_sha256] = _sanitize_entry(active)
    payload = {
        "schema": COLLECTION_SCHEMA, "active_video_sha256": tab._video_sha256,
        "sources": entries,
        "scope": "Video/3D setup and manual annotations only; no tracking, 3D chains, interference results or RUNs",
    }
    payload["setup_sha256"] = identity(payload)
    destination = video_setup_path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, staging = tempfile.mkstemp(prefix=destination.name + ".", suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
        os.replace(staging, destination)
    finally:
        Path(staging).unlink(missing_ok=True)
    tab.statusMessage.emit(f"Saved Video + 3D setups for {len(entries)} sources (no results): {destination}")
    return destination


def _validate(payload):
    if identity({k: v for k, v in payload.items() if k != "setup_sha256"}) != payload.get("setup_sha256"):
        raise ValueError("Video setup collection identity mismatch")
    sources = payload["sources"]
    if not sources or payload["active_video_sha256"] not in sources:
        raise ValueError("Video setup collection has no active source")
    for digest, entry in sources.items():
        if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
                or entry["video_identity"].get("sha256") != digest
                or entry["state"].get("source_video_sha256") != digest):
            raise ValueError("Video setup collection source identity mismatch")
        if set(entry["state"]) - set(SETUP_FIELDS):
            raise ValueError("Setup file contains unsupported state or calculated results")
        model = entry.get("model3d_setup", {})
        if set(model.get("state", {})) - set(MODEL_FIELDS):
            raise ValueError("3D setup contains unsupported result state")
        library = model.get("library")
        if library is not None:
            from cervical_imu_lab.video.model3d.multi_model import unpack_model

            for key, item in library["models"].items():
                asset, _mesh = unpack_model(item)
                if key != asset.source_sha256:
                    raise ValueError("CAD model identity mismatch")
            if (set(library["assignments"].values()) - set(library["models"])
                    or library["selected_model"] not in [None, *library["models"]]):
                raise ValueError("CAD model assignment is unavailable")


def apply_entry(tab, entry, path):
    from PySide6.QtCore import QSignalBlocker

    previous_trial = tab.trial_combo.currentIndex()
    saved_trial = tab.trial_combo.findData(entry.get("trial_id"))
    matching_source = tab._reader is not None and tab._video_sha256 == entry["video_identity"]["sha256"]
    if matching_source and saved_trial >= 0:
        # Pending source setups retain their own trial selection. Validate their
        # alignment against that trial, not the source selector's default trial.
        with QSignalBlocker(tab.trial_combo):
            tab.trial_combo.setCurrentIndex(saved_trial)
    try:
        outcome = load_video_setup(tab, path, setup=entry)
    except Exception:
        with QSignalBlocker(tab.trial_combo):
            tab.trial_combo.setCurrentIndex(previous_trial)
        raise
    views = entry.get("view_settings", {})
    if "holder_contours" in views:
        tab.show_holder_contours.setChecked(bool(views["holder_contours"]))
    workspace = getattr(tab, "_dedicated_model3d_workspace", None)
    model = entry.get("model3d_setup")
    if workspace is not None and model:
        workspace.pause()
        controller = workspace.alignment_controller
        # Existing numerical results stay owned by their original inputs.
        # Do not let their first-display setup overwrite this imported setup.
        controller._loaded_bundle = tab._model3d_bundle
        with QSignalBlocker(workspace):
            if model.get("library") is not None:
                controller.restore_library(model["library"])
            elif tab._model3d_bundle is None:
                # An explicitly unconfigured source must not inherit another
                # video's CAD mesh/centre when opening a pending setup. Frozen
                # result-owned CAD remains untouched when a bundle is present.
                controller.restore_library({"models": {}, "assignments": {}, "selected_model": None})
                controller._clear_asset_context()
            state = deepcopy(model["state"])
            controller.restore_state(state.get("model_alignment", {}))
            if controller._mesh is None:
                controller.panel.restore_state(state.get("model_alignment", {}).get("controls", {}))
            workspace.viewer.set_display_settings(state.get("display_settings", {}))
            for card, key in ((workspace.setup, "setup_collapsed"), (workspace.camera, "camera_collapsed"),
                              (workspace.analysis, "analysis_collapsed")):
                if key in state:
                    card.set_collapsed(bool(state[key]))
            for splitter, key in ((workspace.view_splitter, "view_sizes"),
                                  (workspace.vertical_splitter, "panel_sizes")):
                if key in state:
                    splitter.setSizes(state[key])
        controller._confirmed = None
    return outcome


def load_collection(tab, path, payload):
    _validate(payload)
    entries = deepcopy(payload["sources"])
    digest = tab._video_sha256 if tab._reader is not None else payload["active_video_sha256"]
    if digest not in entries:
        raise ValueError("Open one of this setup file's matching videos before loading")
    outcome = apply_entry(tab, entries[digest], path)
    entries.pop(digest)
    tab._pending_video_setups = entries
    # Offer all saved series, even in a fresh session with no registered corpus.
    from PySide6.QtCore import QSignalBlocker

    with QSignalBlocker(tab.source_combo):
        for entry in entries.values():
            source = entry["state"]["source_video"]
            if tab.source_combo.findData(source) < 0:
                tab.source_combo.addItem(Path(source).stem, source)
    tab.statusMessage.emit(
        f"Loaded Video + 3D setup for {len(payload['sources'])} sources; "
        "other sources restore when opened. No results imported."
    )
    return {**outcome, "source_count": len(payload["sources"])}
