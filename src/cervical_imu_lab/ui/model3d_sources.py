"""Read-only local tracking catalog for an exact-revision 3D sidecar."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from cervical_imu_lab.persistence.video_history import TrackingHistoryDescriptor
from cervical_imu_lab.services.tracking_chronology import revision_time
from cervical_imu_lab.services.tracking_labels import tracking_result_label
from cervical_imu_lab.video.model3d import tracking_result_sha256
from cervical_imu_lab.video.models import TrackingResult

_MODE_LABELS = {
    "forward_backward": "Forward/backward corrections",
    "forward_only": "Forward-only corrections",
}


def _digest(result: TrackingResult) -> str:
    if isinstance(result, TrackingHistoryDescriptor):
        return result.tracking_sha256  # Declared catalogue identity, not numerical verification.
    # Read-only NumPy flags are reversible for these owned arrays; identity
    # cannot prove unchanged content. Catalogue refresh is not playback.
    return tracking_result_sha256(result)


def source_revision_id(result) -> str:
    return str((result.metadata.get("tracking_revision") or {}).get("id") or "")


def source_mode(result) -> str:
    if isinstance(result, TrackingHistoryDescriptor):
        return result.facts["mode"]
    metadata = result.metadata
    return str((metadata.get("tracking_revision") or {}).get("mode")
               or (metadata.get("tapnext_corrections") or {}).get("correction_mode")
               or (metadata.get("offline_workbench_run") or {}).get(
                   "tapnext_correction_mode", "forward_backward" if result.backend_id == "tapnext" else ""))


def source_metadata(result: TrackingResult) -> dict:
    """Small identity fields, without mutating or copying trajectory arrays."""
    if isinstance(result, TrackingHistoryDescriptor):
        facts = result.facts
        revision = facts["revision"]
        claims = facts["source_video_claims"]
        return {
            "tracking_sha256": facts["tracking_sha256"],
            "revision_id": str(revision.get("id") or ""),
            "created_utc": str(revision.get("created_utc") or ""),
            "mode": facts["mode"], "mode_label": _MODE_LABELS.get(facts["mode"], "Backend tracking"),
            "backend_id": facts["backend_id"],
            "source_video_sha256": claims[0] if len(claims) == 1 else None,
            "source_video_claims": tuple(claims),
            "legacy_unverified_inputs": facts["legacy_unverified_inputs"],
        }
    metadata = result.metadata
    revision = metadata.get("tracking_revision") or {}
    inputs = revision.get("inputs") or {}
    offline = metadata.get("offline_workbench_run") or {}
    corrections = metadata.get("tapnext_corrections") or {}
    mode = (
        revision.get("mode")
        or corrections.get("correction_mode")
        or offline.get(
            "tapnext_correction_mode", "forward_backward" if result.backend_id == "tapnext" else ""
        )
    )
    sources = set()
    for container in (
        metadata,
        inputs,
        offline,
        metadata.get("preprocessing") or {},
        metadata.get("tracker_input_preprocessing") or {},
        metadata.get("source_identity") or {},
    ):
        if isinstance(container, Mapping):
            for field in ("source_video_sha256", "video_sha256", "source_sha256"):
                if container.get(field):
                    sources.add(str(container[field]).strip().lower())
    return {
        "tracking_sha256": _digest(result),
        "revision_id": str(revision.get("id") or ""),
        "created_utc": str(revision.get("created_utc") or ""),
        "mode": str(mode),
        "mode_label": _MODE_LABELS.get(str(mode), str(mode) or "Backend tracking"),
        "backend_id": result.backend_id,
        "source_video_sha256": next(iter(sources)) if len(sources) == 1 else None,
        "source_video_claims": tuple(sorted(sources)),
        "legacy_unverified_inputs": bool(revision.get("legacy_unverified_inputs") or not inputs),
    }


def _graph_results(graph):
    """Only known tracking fields; never descend into arbitrary saved metadata."""
    if not isinstance(graph, Mapping):
        return
    yield graph.get("current")
    history = graph.get("tapnext_mode_history") or {}
    if isinstance(history, Mapping):
        for rows in history.values():
            yield from reversed(rows or ())
    yield from reversed(graph.get("tapnext_revisions") or ())
    backend = graph.get("by_backend") or {}
    if isinstance(backend, Mapping):
        yield from reversed(tuple(backend.values()))


def _source_series_label(video_tab):
    """Label the loaded movie, not a possibly changed/unopened series selector."""
    loaded = getattr(video_tab, "_video_path", None)
    if loaded is None:
        return ""
    loaded = Path(loaded).resolve()
    for series, registered in getattr(video_tab, "_corpus_sources", {}).items():
        if Path(registered.path).resolve() == loaded:
            return str(series)
    return loaded.stem


def local_tracking_sources(video_tab) -> list[tuple[str, str, TrackingResult]]:
    """List compatible current/history/detached revisions, newest first.

    This does not migrate or activate histories, change correction mode, run a
    tracker, or substitute a different source. Every recorded source-video hash
    must agree, and every frame's original PTS must match the loaded timeline.
    Legacy local results without a stored video hash are identified as such.
    Numerical hashes intentionally do not distinguish identical-data revisions;
    callers should retain ``revision_id`` as well when persisting that choice.
    """
    video_sha = str(getattr(video_tab, "_video_sha256", "") or "").lower()
    timestamps = np.asarray(getattr(video_tab, "_timestamps", ()), dtype=float)
    if not video_sha or timestamps.ndim != 1 or not timestamps.size:
        return []
    series = _source_series_label(video_tab)
    live = {
        "current": getattr(video_tab, "_tracking_result", None),
        "by_backend": getattr(video_tab, "_tracking_results_by_backend", {}),
        "tapnext_revisions": getattr(video_tab, "_tapnext_result_revisions", ()),
        "tapnext_mode_history": getattr(video_tab, "_tapnext_mode_history", {}),
    }
    detached = getattr(video_tab, "_session_detached_tracking", {})
    recovery = getattr(video_tab, "_session_video_recovery", None)
    detached_sha = ""
    if recovery and isinstance(recovery[0], Mapping):
        detached_sha = str(recovery[0].get("source_video_sha256") or "").lower()
    candidates = [(result, "") for result in _graph_results(live)]
    if not detached_sha or detached_sha == video_sha:
        candidates.extend((result, detached_sha) for result in _graph_results(detached))
    seen = set()
    rows = []
    for result, inherited_sha in candidates:
        if not isinstance(result, (TrackingResult, TrackingHistoryDescriptor)) or id(result) in seen:
            continue
        seen.add(id(result))
        if isinstance(result, TrackingHistoryDescriptor):
            if result.facts["last_frame"] >= len(timestamps):
                continue
        else:
            indices = result.frame_indices
            if indices[-1] >= len(timestamps) or not np.array_equal(result.timestamps_s, timestamps[indices]):
                continue
        info = source_metadata(result)
        claims = info["source_video_claims"]
        if any(claim != video_sha for claim in claims) or (inherited_sha and inherited_sha != video_sha):
            continue
        warning = " · legacy input identity unverified" if info["legacy_unverified_inputs"] else ""
        if isinstance(result, TrackingHistoryDescriptor):
            catalogue = (getattr(video_tab, "_session_tracking_catalogue", None)
                         or detached.get("_history_catalogue"))
            state = (catalogue.state(result.identity)
                     if catalogue is not None and result.identity in catalogue.descriptors else "unloaded")
            warning += " · " + {
                "missing": "missing input", "invalid": "corrupt input", "cancelled": "loading cancelled",
                "loading": "loading", "verified_evicted": "verified on load",
            }.get(state, "unloaded / unverified")
        if not claims and not inherited_sha:
            warning += " · video hash not recorded"
        label = tracking_result_label(result.backend_id, info["mode"], info, series=series) + warning
        rows.append((info["created_utc"], info["tracking_sha256"], label, result, info["revision_id"]))
    rows.sort(key=lambda row: revision_time(row[0]), reverse=True)
    # Detached and installed bundles may deserialize the same revision separately.
    output = []
    identities = set()
    for _, key, label, result, revision_id in rows:
        identity = (key, revision_id)
        if identity not in identities:
            identities.add(identity)
            output.append((key, label, result))
    return output
