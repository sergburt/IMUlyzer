"""Editable mappings and corrections survive video switching and global sessions."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_video_processing_handoff import mapped_tab as _mapped_tab
from test_video_workbench import _configure_profile, _GeometryRecordingAdapter, _map_edges, _synthetic_video

from cervical_imu_lab.ui.session_video import capture_video, restore_video
from cervical_imu_lab.ui.video_setup import load_video_setup, save_video_setup
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench

mapped_tab = _mapped_tab


def preserve_deferred_video(source, target, *, ready):
    from cervical_imu_lab.ui.deferred_workspace import DeferredWorkspace

    deferred = SimpleNamespace(
        root=source, prepared=SimpleNamespace(snapshot_lease=None),
        ready=lambda group: group == "video" and ready,
    )
    DeferredWorkspace.preserve_artifacts(deferred, target)


@pytest.mark.parametrize("video_ready", [False, True])
def test_deferred_save_retained_video_has_one_owner(mapped_tab, tmp_path, qtbot, video_ready):
    """Fast-open carry-forward must not collide with a loaded Video capture."""
    tab = mapped_tab
    e1 = tab.video_path
    digest = tab._video_sha256
    entry = add_correction(tab)
    e2 = tmp_path / "E2.mp4"
    edges = _synthetic_video(e2, frames=19)
    assert tab.open_video(e2)
    _configure_profile(tab)
    _map_edges(tab, edges)
    snapshot = tmp_path / "original"
    payload = capture_video(tab, snapshot)
    old_sidecar = snapshot / payload["retained_video_sources"][digest]["directory"] / "obsolete-sidecar.bin"
    old_sidecar.write_bytes(b"Old unreferenced sidecar; not part of the edited workspace")
    original_bytes = {p.relative_to(snapshot): p.read_bytes()
                      for p in snapshot.rglob("*") if p.is_file()}
    restored = VideoTrackingWorkbench(tmp_path, _GeometryRecordingAdapter())
    qtbot.addWidget(restored)
    try:
        assert restore_video(restored, payload, snapshot) == []
        if video_ready:
            # Update an inactive recording through the live editor, not its saved copy.
            assert restored.open_video(e1)
            entry = {**entry, "visible": False}
            restored._corrections[4]["S1"] = entry
            assert restored.open_video(e2)
        target = tmp_path / "resaved"
        preserve_deferred_video(snapshot, target, ready=video_ready)
        if video_ready:
            saved = capture_video(restored, target)
        else:
            saved = deepcopy(payload)
        assert digest in saved["retained_video_sources"]
        assert (target / old_sidecar.relative_to(snapshot)).exists() is (not video_ready)
        assert restore_video(restored, saved, target) == []
        assert restored.open_video(e1)
        assert restored._corrections[4]["S1"] == entry
        assert original_bytes == {p.relative_to(snapshot): p.read_bytes()
                                  for p in snapshot.rglob("*") if p.is_file()}
    finally:
        restored.shutdown()


def add_correction(tab):
    lower, upper = tab._reference_holder_edges()["S1"]
    entry = {"lower_xy": (lower + 3).tolist(), "upper_xy": (upper + 3).tolist(),
             "visible": True, "source": "investigator_reviewed_keyframe", "reviewed_keyframe": True}
    tab._corrections[4] = {"S1": entry}
    return deepcopy(entry)


def test_switch_restores_source_bound_mapping_and_corrections(mapped_tab, tmp_path):
    tab = mapped_tab
    e1 = tab.video_path
    entry = add_correction(tab)
    e1_state = deepcopy(tab.session_payload())
    e2 = tmp_path / "E2.mp4"
    edges = _synthetic_video(e2, frames=19)
    assert tab.open_video(e2)
    assert tab._annotation_frame_index is None and tab._corrections == {}
    _configure_profile(tab)
    _map_edges(tab, {s: (lo + 6, hi + 6) for s, (lo, hi) in edges.items()})
    e2_state = deepcopy(tab.session_payload())
    assert tab.open_video(e1)
    assert tab.session_payload()["holder_edges"] == e1_state["holder_edges"]
    assert tab._corrections[4]["S1"] == entry
    tab.show_frame(4)
    np.testing.assert_array_equal(tab.canvas.annotation_edges()["S1"][0], entry["lower_xy"])
    tab.show_frame(5)
    np.testing.assert_array_equal(tab.canvas.annotation_edges()["S1"][0],
                                  e1_state["holder_edges"]["S1"]["lower_xy"])
    assert "Reference-map preview" in tab.mapping_status.text()
    assert tab.open_video(e2)
    assert tab.session_payload()["holder_edges"] == e2_state["holder_edges"]


def test_global_session_preserves_inactive_video_and_resaves(mapped_tab, tmp_path, qtbot):
    tab = mapped_tab
    e1 = tab.video_path
    entry = add_correction(tab)
    e2 = tmp_path / "E2.mp4"
    edges = _synthetic_video(e2, frames=19)
    assert tab.open_video(e2)
    _configure_profile(tab)
    _map_edges(tab, edges)
    snapshot = tmp_path / "snapshot"
    payload = capture_video(tab, snapshot)
    assert len(payload["retained_video_sources"]) == 1
    restored = VideoTrackingWorkbench(tmp_path, _GeometryRecordingAdapter())
    qtbot.addWidget(restored)
    try:
        assert restore_video(restored, payload, snapshot) == []
        assert restored.video_path == e2
        assert restored.open_video(e1)
        assert restored._corrections[4]["S1"] == entry
        second = capture_video(restored, tmp_path / "snapshot2")
        assert len(second["retained_video_sources"]) == 1
        assert restored.open_video(e2)
        assert len(restored._reference_holder_edges()) == 8
    finally:
        restored.shutdown()


def test_setup_import_display_and_failed_open_preserve_records(mapped_tab, tmp_path):
    tab = mapped_tab
    entry = add_correction(tab)
    saved = save_video_setup(tab, tmp_path / "E1.videosetup.json")
    tab._corrections = {}
    load_video_setup(tab, saved)
    tab.show_frame(4)
    assert tab._tracking_result is None
    np.testing.assert_array_equal(tab.canvas.annotation_edges()["S1"][0], entry["lower_xy"])
    previous = deepcopy(tab._corrections)
    original = tab.video_path
    assert not tab.open_video(tmp_path / "missing.mov")
    assert tab.video_path == original and tab._reader is not None
    assert tab._corrections == previous


def test_failed_retention_blocks_switch(mapped_tab, tmp_path, monkeypatch):
    tab = mapped_tab
    previous = tab.video_path
    entry = add_correction(tab)
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr("cervical_imu_lab.ui.session_video.capture_video", fail)
    assert not tab.open_video(tmp_path / "E2.mp4")
    assert tab.video_path == previous and tab._corrections[4]["S1"] == entry


def test_series_selector_and_separate_setup_imports_survive_global_save(mapped_tab, tmp_path, qtbot):
    tab = mapped_tab
    e1 = tab.video_path
    e1_entry = add_correction(tab)
    e1_setup = save_video_setup(tab, tmp_path / "e1-setup")
    e2 = tmp_path / "E2.mp4"
    e2_edges = _synthetic_video(e2, frames=20)
    tab.source_combo.addItem("E2", str(e2))
    tab.source_combo.setCurrentIndex(tab.source_combo.findData(str(e2)))
    assert tab.video_path == e2
    _configure_profile(tab)
    _map_edges(tab, e2_edges)
    tab._corrections[4] = {"S1": {**e1_entry, "visible": False}}
    e2_setup = save_video_setup(tab, tmp_path / "e2-setup")
    other = VideoTrackingWorkbench(tmp_path, _GeometryRecordingAdapter())
    qtbot.addWidget(other)
    try:
        assert other.open_video(e1)
        load_video_setup(other, e1_setup)
        assert other.open_video(e2)
        load_video_setup(other, e2_setup)
        other.source_combo.setCurrentIndex(other.source_combo.findData(str(e1)))
        assert other.video_path == e1
        assert other.source_combo.currentText() == "E1"
        assert other._corrections[4]["S1"] == e1_entry
        other.source_combo.setCurrentIndex(other.source_combo.findData(str(e2)))
        other.show_frame(4)
        assert "S1" not in other.canvas.annotation_edges()
        assert not other._corrections[4]["S1"]["visible"]
        payload = capture_video(other, tmp_path / "combined")
        assert len(payload["retained_video_sources"]) == 1
    finally:
        other.shutdown()


def test_retained_path_escape_rejected(mapped_tab, tmp_path):
    from cervical_imu_lab.ui.video_source_sessions import import_retained

    with pytest.raises(ValueError, match="inside"):
        import_retained(mapped_tab, {"a" * 64: {"directory": "../escape"}}, tmp_path)


def test_tracking_arrays_and_reference_edge_survive_switch_and_snapshot(qtbot, tmp_path):
    from test_video_workbench import _matched_tracking_tab

    tab, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    e1 = tab.video_path
    expected = np.array(tab._tracking_result.endpoints_xy)
    correction = add_correction(tab)
    tab._reference_edge_calibration = {
        "endpoints_xy": [[50., 50.], [50., 70.]], "frame_index": 0,
        "timestamp_s": float(tab._timestamps[0]), "video_sha256": tab._video_sha256,
        "role": "single_common_reference_edge_for_all_sensors",
    }
    reference = deepcopy(tab._reference_edge_calibration)
    e2 = tmp_path / "E2.mp4"
    _synthetic_video(e2, frames=20)
    try:
        assert tab.open_video(e2)
        assert tab._tracking_result is None and tab._reference_edge_calibration is None
        snapshot = tmp_path / "with-tracking"
        payload = capture_video(tab, snapshot)
        assert tab.open_video(e1)
        np.testing.assert_array_equal(tab._tracking_result.endpoints_xy, expected)
        assert tab._corrections[4]["S1"] == correction
        assert tab._reference_edge_calibration == reference
        other = VideoTrackingWorkbench(tmp_path, _GeometryRecordingAdapter())
        qtbot.addWidget(other)
        try:
            assert restore_video(other, payload, snapshot) == []
            assert other.open_video(e1)
            np.testing.assert_array_equal(other._tracking_result.endpoints_xy, expected)
            assert other._corrections[4]["S1"] == correction
            assert other._reference_edge_calibration == reference
        finally:
            other.shutdown()
    finally:
        tab.shutdown()
