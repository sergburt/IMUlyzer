"""Reusable Video preparation files, distinct from complete experiment sessions."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from cervical_imu_lab.services.shared_video_registry import identity
from cervical_imu_lab.video.measurement_dataset import json_safe
from cervical_imu_lab.video.trial_alignment import synchronization, timeline_identity, validate_alignment

SCHEMA = "cervical_imu_lab.video_setup.v1"
SETUP_FIELDS = (
    "schema_version", "source_video", "source_video_sha256", "reference_frame_index",
    "reference_timestamp_s", "display_frame_index", "holder_profile", "holder_edges",
    "manual_corrections", "source_video_metadata", "video_selection", "preprocessing",
    "tracking_backend", "tracking_backend_identity", "use_temporal_smoothing",
    "offline_multipass_representation", "trial_id", "geometry_reference_trial_id", "tracking_scope",
)


def video_setup_path(path):
    """Use the dedicated suffix even when a user enters a legacy JSON name."""
    destination = Path(path).expanduser()
    name = destination.name
    if name.lower().endswith(".videosetup.json"):
        return destination
    if name.lower().endswith(".videosetup"):
        return destination.with_name(name + ".json")
    if name.lower().endswith(".json"):
        name = name[:-5]
    return destination.with_name(name + ".videosetup.json")


def capture_video_setup(tab):
    if tab._reader is None:
        raise ValueError("Open the source video before saving a Video setup")
    state = tab.session_payload()
    # Tracking provenance contains nested read-only MappingProxyType values.
    # deepcopy tries to pickle those and fails. Walk into a detached JSON tree
    # instead, preserving their values without thawing or mutating the result.
    state = json_safe({key: state[key] for key in SETUP_FIELDS if key in state})
    state.get("video_selection", {}).pop("temporal", None)
    try:
        alignment = (tab._draft_trial_alignment() if getattr(tab, "shared_alignment_provider", None)
                     else tab._shared_trial_alignment() if tab._imu_run is not None else None)
    except ValueError:
        alignment = None
    payload = json_safe({
        "schema": SCHEMA, "file_kind": "Video setup; not a full experiment session",
        "state": state, "trial_id": tab.trial_combo.currentData(),
        "video_identity": {"sha256": tab._video_sha256,
                           "timeline": timeline_identity(tab._timestamps)},
        "alignment": alignment,
        "view_settings": {
            **{key: getattr(tab, f"show_{key}").isChecked()
               for key in ("edges", "centers", "chain", "labels")},
            "loop": tab.loop_checkbox.isChecked(), "speed": tab.speed_combo.currentData(),
            "quick_view": tab.shared_plots.tabs.currentIndex() if hasattr(tab, "shared_plots") else 0,
        },
        "scope": "Preparation and annotations only; no Processing RUNs or tracked-result substitution",
    })
    return payload


def save_video_setup(tab, path):
    payload = capture_video_setup(tab)
    payload["setup_sha256"] = identity(payload)
    destination = video_setup_path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tab.statusMessage.emit(f"Saved reusable Video setup (not a full experiment session): {destination}")
    return destination


def _read_setup(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Video setup must be a JSON object")
    if payload.get("schema") == SCHEMA:
        content = {key: value for key, value in payload.items() if key != "setup_sha256"}
        if identity(content) != payload.get("setup_sha256"):
            raise ValueError("Video setup identity mismatch")
        return payload
    # Historical annotation files remain readable, but are not full experiment snapshots.
    if "annotation" not in payload or payload.get("schema_version") != "1.0.0":
        raise ValueError("Choose a Video setup/annotation file, not a full experiment-session file")
    state = deepcopy(payload.get("ui_state", payload["annotation"]))
    sync = state.get("synchronization", {})
    return {"state": state, "trial_id": state.get("trial_id"),
            "video_identity": {"sha256": state.get("source_video_sha256")},
            "alignment": sync.get("diagnostics", {}).get("alignment")}


def load_video_setup(tab, path, *, setup=None):
    if tab._active_worker is not None or tab._active_model3d_worker is not None:
        raise ValueError("Wait for Video processing to finish before loading setup")
    if setup is None:
        from .video_setup_collection import COLLECTION_SCHEMA, load_collection

        candidate = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(candidate, dict) and candidate.get("schema") == COLLECTION_SCHEMA:
            return load_collection(tab, path, candidate)
    payload = _read_setup(path) if setup is None else setup
    state = deepcopy(payload["state"])
    views = payload.get("view_settings", {})
    if views and (tab.speed_combo.findData(views.get("speed")) < 0
                  or views.get("quick_view") not in range(4)
                  or any(not isinstance(views.get(key), bool)
                         for key in ("edges", "centers", "chain", "labels", "loop"))):
        raise ValueError("Video setup contains unsupported view settings")
    video = payload["video_identity"]
    digest = video.get("sha256", "")
    if (not isinstance(digest, str) or len(digest) != 64
            or state.get("source_video_sha256") != digest):
        raise ValueError("Video setup has no consistent source-video identity")
    if tab._reader is not None and tab._video_sha256 != digest:
        raise ValueError("Video setup belongs to a different video; open its matching source before loading")
    if tab._reader is not None:
        if video.get("timeline") and timeline_identity(tab._timestamps) != video["timeline"]:
            raise ValueError("Video setup timestamp identity differs from the current video")
        state["source_video"] = str(tab.video_path)  # Relocated but hash-identical source is allowed.
    else:
        from cervical_imu_lab.video.trial_alignment import inspect_video

        inspected = inspect_video(state["source_video"])
        if inspected.get("sha256") != digest or (video.get("timeline")
                                                and inspected.get("timeline") != video["timeline"]):
            raise ValueError("Video setup source identity/timestamps could not be verified")
    ids = {f"S{i}" for i in range(1, 9)}
    for sensor, edge in state.get("holder_edges", {}).items():
        points = np.asarray([edge.get("lower_xy"), edge.get("upper_xy")], dtype=float)
        if sensor not in ids or points.shape != (2, 2) or not np.isfinite(points).all():
            raise ValueError("Video setup contains invalid holder identities or coordinates")
        if np.linalg.norm(points[1] - points[0]) <= 0:
            raise ValueError("Video setup contains a zero-length holder edge")
    frame_count = len(tab._timestamps) if tab._reader is not None else inspected["timeline"]["sample_count"]
    for frame, entries in state.get("manual_corrections", {}).items():
        if not 0 <= int(frame) < frame_count:
            raise ValueError("Video setup correction frame lies outside the source video")
        for sensor, edge in entries.items():
            if sensor not in ids:
                raise ValueError("Video setup correction has an invalid holder identity")
            if edge.get("visible"):
                points = np.asarray([edge.get("lower_xy"), edge.get("upper_xy")], dtype=float)
                if points.shape != (2, 2) or not np.isfinite(points).all():
                    raise ValueError("Video setup correction has invalid visible endpoints")
    profile = state.get("holder_profile", {})
    reference_edge = profile.get("common_reference_edge")
    if reference_edge is not None and tab._reader is not None:
        from .video_reference_edge import validate

        validate(reference_edge, digest, state.get("reference_frame_index"), tab._timestamps,
                 tab.canvas.image_rgb.shape[:2] if tab.canvas.image_rgb is not None else None)
    for key, control in (("edge_height_mm", tab.edge_height_mm),
                         ("center_offset_parallel_mm", tab.offset_parallel_mm),
                         ("center_offset_normal_mm", tab.offset_normal_mm)):
        value = profile.get(key, 0.)
        if (not isinstance(value, (int, float)) or not np.isfinite(value)
                or not control.minimum() <= value <= control.maximum()):
            raise ValueError(f"Video setup {key} is outside the supported measured range")
    if profile.get("dimensions_verified") and (
        not isinstance(profile.get("edge_height_mm"), (int, float))
        or not np.isfinite(profile["edge_height_mm"]) or profile["edge_height_mm"] <= 0
    ):
        raise ValueError("Video setup metric scale is invalid")
    if profile.get("camera_anterior_x_sign", 1) not in (-1, 1):
        raise ValueError("Video setup camera convention is invalid")

    alignment = payload.get("alignment")
    reason = "Loaded setup timing requires alignment review."
    accepted = False
    try:
        if payload.get("trial_id") != tab.trial_combo.currentData():
            raise ValueError("Loaded setup belongs to another trial; timing was not imported.")
        validate_alignment(alignment, trial_id=tab.trial_combo.currentData(), video_sha256=digest)
        current = (tab._draft_trial_alignment() if getattr(tab, "shared_alignment_provider", None)
                   else tab._shared_trial_alignment() if tab._imu_run is not None else None)
        if current is None or (alignment["imu_source_sha256"], alignment["imu_timeline"]) != (
            current["imu_source_sha256"], current["imu_timeline"]
        ):
            raise ValueError("Loaded setup IMU identity/timeline differs; timing was not imported.")
        accepted = True
        reason = ""
    except (KeyError, TypeError, ValueError) as exc:
        reason = str(exc)

    # Never import old local cropping, comparison bindings, or fitted clock models.
    state = {key: value for key, value in state.items() if key in SETUP_FIELDS}
    state.get("video_selection", {}).pop("temporal", None)
    state["synchronization"] = {
        "scale": 1., "offset_s": 0., "confidence": 0.,
        "method": "video_setup_alignment_review_required", "diagnostics": {"reason": reason},
    }
    if accepted:
        model = synchronization(alignment)
        state["synchronization"].update(offset_s=model.offset_s, method=model.method,
                                         diagnostics=model.diagnostics)
    tab.pause_playback()
    tab.load_session(path, setup_payload={"annotation": state})
    if accepted:
        restorer = getattr(tab, "shared_alignment_restorer", None)
        if restorer is not None:
            # Source path can relocate; the provenance identity and timestamps were checked above.
            alignment = deepcopy(alignment)
            alignment["video_source"]["path"] = str(tab.video_path)
            from cervical_imu_lab.persistence.hashing import hash_object

            alignment["alignment_sha256"] = hash_object(
                {key: value for key, value in alignment.items() if key != "alignment_sha256"})
            try:
                restorer(alignment)
            except ValueError as exc:
                accepted, reason = False, f"Timing not imported: {exc}"
        elif getattr(tab, "shared_alignment_provider", None) is not None:
            accepted, reason = False, "Processing timing is read-only here; review alignment."
    tab._setup_alignment_review = "" if accepted else reason
    if views:
        for key in ("edges", "centers", "chain", "labels"):
            getattr(tab, f"show_{key}").setChecked(views[key])
        tab.loop_checkbox.setChecked(views["loop"])
        tab.speed_combo.setCurrentIndex(tab.speed_combo.findData(views["speed"]))
        if hasattr(tab, "shared_plots"):
            tab.shared_plots.tabs.setCurrentIndex(views["quick_view"])
    tab._alignment_for_display()
    if "tracking_scope" in state:
        from .video_tracking_scope import restore_scope

        restore_scope(tab, state["tracking_scope"])
    if hasattr(tab, "_publish_video_mapping") and hasattr(tab, "shared_video_registry"):
        tab._publish_video_mapping()
    timing_note = ("Matching trial timing restored." if accepted
                   else reason + " Review Processing, then Align.")
    message = "Video setup loaded; Processing geometry selection and saved RUNs are unchanged. " + timing_note
    tab.mapping_status.setText(message)
    tab.statusMessage.emit(message)
    return {"timing_restored": accepted, "reason": reason}
