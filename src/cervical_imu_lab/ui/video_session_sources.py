"""Use session-owned Processing video links without changing the corpus manifest."""

from pathlib import Path

from PySide6.QtCore import QSignalBlocker

from cervical_imu_lab.video.io import CorpusVideoSource
from cervical_imu_lab.video.trial_alignment import resolve_segment_paths


def saved_processing_segments(window):
    """Read exact unvisited-owner settings, never hidden widget defaults."""
    deferred = getattr(window, "_deferred_workspace", None)
    if deferred is not None and not deferred.ready("processing"):
        saved = deferred.payload.get("settings", {}).get("_processing_video_segments")
        if saved is not None:
            return resolve_segment_paths(saved, window.algorithm_tab.video.repo_root)
    return None


def processing_sources(window):
    saved = saved_processing_segments(window)
    return dict(saved.get("sources", {})) if saved is not None else dict(
        window.algorithm_tab.video._video_sources)


def processing_alignment(window, trial, video):
    return window.algorithm_tab.video.alignment_for_trial(
        trial, video, segments=saved_processing_segments(window))


def sync_session_sources(tab):
    provider = getattr(tab, "session_video_sources_provider", None)
    if provider is None:
        return
    sources = provider()
    with QSignalBlocker(tab.source_combo):
        for series, raw_path in sources.items():
            if not raw_path:
                continue
            path = Path(raw_path).expanduser().resolve()
            registered = tab._corpus_sources.get(series)
            if registered is None or Path(registered.path).resolve() != path:
                # A different recording must not inherit manifest identity or
                # reviewed source evidence. The reader verifies its own hash.
                tab._corpus_sources[series] = CorpusVideoSource(
                    video_id=series, path=path, source_kind="session_link", identity=None)
                tab._indexed_source_ids.discard(series)
            index = tab.source_combo.findText(series)
            if index < 0:
                tab.source_combo.addItem(series, str(path))
            else:
                tab.source_combo.setItemData(index, str(path))
                # Video annotations can load before Processing's session links.
                # Collapse the temporary same-series entry created on that path.
                for other in range(tab.source_combo.count() - 1, index, -1):
                    if (tab.source_combo.itemText(other) == series
                            and tab.source_combo.itemData(other) == str(path)):
                        selected = tab.source_combo.currentIndex() == other
                        tab.source_combo.removeItem(other)
                        if selected:
                            tab.source_combo.setCurrentIndex(index)
