from types import SimpleNamespace

import numpy as np
import pytest
from test_tracking_bundle import tracking_result

from cervical_imu_lab.ui.session_video import capture_video, load_video_results, relocate_video, restore_video


class VideoTab:
    def __init__(self, missing=False):
        self._video_path = "clip.mov"
        self._video_sha256 = "a" * 64
        self._tracking_result = tracking_result()
        self._tracking_results_by_backend = {"tapnext": self._tracking_result}
        self._tapnext_result_revisions = [tracking_result("tapir")]
        self._posture_confirmation_frame = 0
        self._annotation_frame_index = 0
        self._frame_index = 1
        self._timestamps = np.array([0., .1])
        self.missing = missing
        self.loaded = False
        self.shown = None
        self.stopped = False
        self._play_timer = SimpleNamespace(stop=self.stop)

    def stop(self):
        self.stopped = True

    def save_session(self, path):
        path.write_text("{}")

    def load_session(self, path):
        if self.missing:
            raise ValueError("source video is missing")
        self.loaded = True

    def show_frame(self, frame):
        self.shown = frame


def test_video_capture_and_restore_current_backend_and_revisions_without_worker(tmp_path):
    source = VideoTab()
    payload = capture_video(source, tmp_path)
    target = VideoTab()
    target._tracking_result = None
    warnings = restore_video(target, payload, tmp_path)
    assert warnings == []
    assert target.loaded and target.stopped and target.shown == 1
    np.testing.assert_array_equal(target._tracking_result.endpoints_xy, source._tracking_result.endpoints_xy)
    assert target._tapnext_result_revisions[0].backend_id == "tapir"
    assert target._session_detached_tracking == {}


def test_missing_video_keeps_results_detached_not_overlaid(tmp_path):
    payload = capture_video(VideoTab(), tmp_path)
    target = VideoTab(missing=True)
    target._tracking_result = None
    warnings = restore_video(target, payload, tmp_path)
    assert warnings and "detached" in warnings[0]
    assert target._tracking_result is None
    assert target._session_detached_tracking["current"].backend_id == "tapnext"
    assert target.shown is None
    assert load_video_results(payload, tmp_path)["current"].backend_id == "tapnext"


def test_timestamp_mismatch_never_installs_saved_trajectory(tmp_path):
    payload = capture_video(VideoTab(), tmp_path)
    target = VideoTab()
    target._timestamps = np.array([0., .2])
    target._tracking_result = None
    warnings = restore_video(target, payload, tmp_path)
    assert "timestamp" in warnings[0]
    assert target._tracking_result is None
    assert target._session_detached_tracking["current"].backend_id == "tapnext"


def test_snapshot_path_escape_rejected(tmp_path):
    payload = capture_video(VideoTab(), tmp_path)
    payload["tracking_bundle"] = "../other.zip"
    with pytest.raises(ValueError, match="inside"):
        load_video_results(payload, tmp_path)


def test_detached_resave_preserves_original_movie_binding_and_annotations(tmp_path):
    original = tmp_path / "original"
    payload = capture_video(VideoTab(), original)
    target = VideoTab(missing=True)
    target._tracking_result = None
    target._tracking_results_by_backend = {}
    restore_video(target, payload, original)
    target._video_path = "different_autodiscovered.mov"
    output = capture_video(target, tmp_path / "resaved")
    assert output["source_video"] == "clip.mov"
    assert (tmp_path / "resaved" / output["annotation"]).is_file()
    assert load_video_results(output, tmp_path / "resaved")["current"].backend_id == "tapnext"


def test_annotation_save_failure_does_not_claim_success(tmp_path):
    tab = VideoTab()
    def fail(path):
        raise OSError("disk full")
    tab.save_session = fail
    with pytest.raises(OSError, match="disk full"):
        capture_video(tab, tmp_path)


def test_real_qt_tracking_snapshot_reopens_exact_arrays_without_inference(qtbot, tmp_path, monkeypatch):
    from test_video_workbench import _matched_tracking_tab

    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench

    source, _edges, trial = _matched_tracking_tab(qtbot, tmp_path)
    destination = tmp_path / "snapshot"
    payload = capture_video(source, destination)
    target = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter(), (trial,))
    qtbot.addWidget(target)
    def no_run(*args, **kwargs):
        raise AssertionError("session restore must not start inference")
    monkeypatch.setattr(target, "start_tracking", no_run)
    try:
        warnings = restore_video(target, payload, destination)
        assert warnings == []
        for name in ("endpoints_xy", "centers_xy", "valid", "frame_indices", "timestamps_s"):
            np.testing.assert_array_equal(getattr(target.tracking_result, name),
                                          getattr(source.tracking_result, name))
        assert target._active_worker is None
        assert not target._play_timer.isActive()
    finally:
        source.shutdown()
        target.shutdown()


def test_relocation_checks_hash_before_changing_current_tab(tmp_path):
    tab = VideoTab()
    payload = capture_video(tab, tmp_path / "snapshot")
    replacement = tmp_path / "wrong.mov"
    replacement.write_bytes(b"a different video")
    before = dict(vars(tab))
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        relocate_video(tab, payload, tmp_path / "snapshot", replacement)
    assert vars(tab) == before


def test_real_qt_relocation_preserves_saved_revision_and_recovers_exact_result(qtbot, tmp_path):
    import shutil

    from test_video_workbench import _matched_tracking_tab

    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench

    source, _edges, trial = _matched_tracking_tab(qtbot, tmp_path)
    snapshot = tmp_path / "snapshot"
    payload = capture_video(source, snapshot)
    original_manifest = (snapshot / "video_annotation.json").read_bytes()
    replacement = tmp_path / "relocated.mp4"
    shutil.copy2(source.video_path, replacement)
    target = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter(), (trial,))
    qtbot.addWidget(target)
    try:
        assert relocate_video(target, payload, snapshot, replacement) == []
        assert target.video_path == replacement.resolve()
        assert (snapshot / "video_annotation.json").read_bytes() == original_manifest
        np.testing.assert_array_equal(target.tracking_result.endpoints_xy,
                                      source.tracking_result.endpoints_xy)
        assert target._active_worker is None
        assert not target._play_timer.isActive()
    finally:
        source.shutdown()
        target.shutdown()
