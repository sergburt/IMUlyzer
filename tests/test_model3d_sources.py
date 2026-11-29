"""Exact source choices never change tracking histories or accept another movie."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.ui import model3d_sources as sources
from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult


def result(revision="revision-1", mode="forward_backward", created="2026-09-18T01:00:00Z", sha="a" * 64):
    endpoints = np.array([[[[1.0, 1.0], [1.0, 2.0]]], [[[2.0, 1.0], [2.0, 2.0]]]])
    return TrackingResult(
        backend_id="tapnext",
        sensor_ids=("S1",),
        frame_indices=np.array([1, 2]),
        timestamps_s=np.array([0.1, 0.2]),
        endpoints_xy=endpoints,
        centers_xy=endpoints.mean(axis=2),
        orientation_rad=np.full((2, 1), np.pi / 2),
        confidence=np.ones((2, 1)),
        valid=np.ones((2, 1), dtype=bool),
        profile=HolderGeometryProfile(name="test", edge_height_mm=12.0, sensor_ids=("S1",)),
        metadata={
            "tracking_revision": {
                "id": revision,
                "mode": mode,
                "created_utc": created,
                "inputs": {"video_sha256": sha} if sha else {},
            }
        },
    )


def tab(**kwargs):
    return SimpleNamespace(_video_sha256="a" * 64, _timestamps=np.array([0.0, 0.1, 0.2, 0.3]), **kwargs)


def test_both_histories_newest_first_and_no_mutation():
    older = result()
    newer = result("revision-2", "forward_only", "2026-09-18T02:00:00Z")
    history = {"forward_backward": [older], "forward_only": [newer]}
    widget = tab(
        _tapnext_mode_history=history, _tracking_result=older, _tracking_results_by_backend={"tapnext": older}
    )
    rows = sources.local_tracking_sources(widget)
    assert [row[2] for row in rows] == [newer, older]
    assert rows[0][1].startswith("TAPNext++ · Forward-only · 2026-09-18 02:00:00 UTC")
    assert rows[1][1].startswith("TAPNext++ · Forward/backward · 2026-09-18 01:00:00 UTC")
    assert rows[0][0] == rows[1][0]  # Equal data does not erase distinct revisions.
    assert widget._tracking_result is older
    assert history == {"forward_backward": [older], "forward_only": [newer]}


def test_wrong_video_pts_or_indices_are_rejected_without_substitution():
    wrong_source = result(sha="b" * 64)
    wrong_pts = replace(result(), timestamps_s=np.array([0.1, 0.25]))
    wrong_range = replace(result(), frame_indices=np.array([1, 4]))
    widget = tab(_tapnext_result_revisions=[wrong_source, wrong_pts, wrong_range])
    assert sources.local_tracking_sources(widget) == []
    conflicting = replace(result(), metadata={**result().metadata, "source_video_sha256": "b" * 64})
    widget._tracking_result = conflicting
    assert sources.local_tracking_sources(widget) == []


def test_detached_graph_resolves_before_live_histories_installed():
    saved = result()
    widget = tab(_session_detached_tracking={"tapnext_mode_history": {"forward_backward": [saved]}})
    assert sources.local_tracking_sources(widget)[0][2] is saved
    widget._session_video_recovery = ({"source_video_sha256": "b" * 64}, ".")
    assert sources.local_tracking_sources(widget) == []


def test_source_refresh_hashes_once_then_detects_mutable_content(monkeypatch):
    saved = result()
    original = sources.tracking_result_sha256
    calls = []
    monkeypatch.setattr(
        sources, "tracking_result_sha256", lambda value: (calls.append(value), original(value))[1]
    )
    widget = tab(_tracking_result=saved)
    first = sources.local_tracking_sources(widget)[0][0]
    saved.confidence.setflags(write=True)
    saved.confidence[0, 0] = .125
    second = sources.local_tracking_sources(widget)[0][0]
    assert first != second
    assert len(calls) == 2 and all(item is saved for item in calls)


def test_source_digest_detects_mutable_array_header():
    saved = result()
    before = sources._digest(saved)
    saved.confidence.shape = (1, 2)
    assert sources._digest(saved) != before


def test_revision_and_mode_labels_do_not_hash_numeric_arrays(monkeypatch):
    saved = result()
    monkeypatch.setattr(sources, "tracking_result_sha256",
                        lambda *_: (_ for _ in ()).throw(AssertionError("metadata-only label hashed")))
    assert sources.source_revision_id(saved) == "revision-1"
    assert sources.source_mode(saved) == "forward_backward"


def test_legacy_labels_and_no_loaded_video():
    legacy = replace(result(sha=None), metadata={})
    widget = tab(_tracking_result=legacy)
    label = sources.local_tracking_sources(widget)[0][1]
    assert "legacy" in label and "video hash not recorded" in label
    widget._video_sha256 = None
    assert sources.local_tracking_sources(widget) == []


@pytest.mark.parametrize("series", ["E1", "E2", "E3"])
@pytest.mark.parametrize("mode, direction", [
    ("forward_only", "Forward-only"), ("forward_backward", "Forward/backward"),
])
def test_3d_labels_include_loaded_series_after_direction(series, mode, direction):
    saved = result(mode=mode)
    widget = tab(_tracking_result=saved, _video_path=Path(f"{series}.MOV"))
    label = sources.local_tracking_sources(widget)[0][1]
    assert label == f"TAPNext++ · {direction} · {series} · 2026-09-18 01:00:00 UTC"


def test_registered_series_label_uses_loaded_path_not_unopened_selector():
    movie = Path("renamed-recording.mov")
    widget = tab(
        _tracking_result=result(mode="forward_only"), _video_path=movie,
        _corpus_sources={"E2": SimpleNamespace(path=movie)},
        source_combo=SimpleNamespace(currentText=lambda: "E3"),
    )
    label = sources.local_tracking_sources(widget)[0][1]
    assert " · Forward-only · E2 · " in label
    assert "E3" not in label
