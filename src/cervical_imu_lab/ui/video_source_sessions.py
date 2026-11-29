"""Source-bound editable Video workspaces; never reuse coordinates across movies."""

import json
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4


def retain_current(tab):
    from .session_video import capture_video

    if tab._reader is None or not tab._video_sha256:
        return
    if not hasattr(tab, "_video_workspace_temporary"):
        tab._video_workspace_temporary = tempfile.TemporaryDirectory(prefix="imu-video-workspaces-")
    destination = Path(tab._video_workspace_temporary.name) / uuid4().hex
    payload = capture_video(tab, destination, include_workspace=False)
    from .video_setup_collection import capture_views

    payload["setup_view_settings"] = capture_views(tab)
    payload["selected_trial"] = tab.trial_combo.currentData()
    records = dict(getattr(tab, "_video_source_sessions", {}))
    records[tab._video_sha256] = (payload, destination)
    tab._video_source_sessions = records


def restore_current(tab):
    from PySide6.QtCore import QSignalBlocker

    from .session_video import restore_video

    record = getattr(tab, "_video_source_sessions", {}).get(tab._video_sha256)
    if record is not None:
        payload, directory = record
        index = tab.trial_combo.findData(payload.get("selected_trial"))
        if index >= 0:
            with QSignalBlocker(tab.trial_combo):
                tab.trial_combo.setCurrentIndex(index)
        warnings = restore_video(tab, payload, directory, include_workspace=False)
        if warnings:
            tab.statusMessage.emit("Video workspace restoration: " + " · ".join(warnings))
    pending = getattr(tab, "_pending_video_setups", {})
    if tab._video_sha256 in pending:
        from .video_setup_collection import apply_entry

        apply_entry(tab, pending[tab._video_sha256], Path("imported.videosetup.json"))
        pending.pop(tab._video_sha256)


def export_retained(tab, directory):
    """Copy inactive workspaces, including annotation and tracking sidecars."""
    from .session_save_io import save_io

    records = {}
    for digest, (payload, source) in getattr(tab, "_video_source_sessions", {}).items():
        if digest == getattr(tab, "_video_sha256", None):
            continue  # The ordinary session serializer captures the live active video.
        relative = Path("v") / f"{len(records):04d}"
        save_io("Saving retained Video workspace", shutil.copytree, source, directory / relative)
        records[digest] = {"directory": relative.as_posix(), "payload": payload}
    return records


def read_retained(records, directory):
    from .session_video import _relative_file, load_video_results

    restored = {}
    for digest, record in records.items():
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid retained video identity")
        relative = Path(record["directory"])
        if relative.is_absolute() or relative.drive or ".." in relative.parts:
            raise ValueError("Retained video workspace must remain inside the session")
        source = (directory / relative).resolve()
        if not source.is_relative_to(directory.resolve()):
            raise ValueError("Retained video workspace is outside the session")
        payload = record["payload"]
        if payload.get("source_video_sha256") != digest:
            raise ValueError("Retained video workspace identity mismatch")
        annotation = json.loads(_relative_file(source, payload["annotation"]).read_text(encoding="utf-8"))
        state = annotation.get("ui_state", annotation.get("annotation", annotation))
        if state.get("source_video_sha256") != digest:
            raise ValueError("Retained annotation identity mismatch")
        load_video_results(payload, source)
        restored[digest] = (payload, source)
    return restored


def import_retained(tab, records, directory):
    tab._video_source_sessions = read_retained(records, directory)
