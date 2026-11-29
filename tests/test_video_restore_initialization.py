"""Restore-time media deferral and exceptional-only exact-source status."""

from concurrent.futures import CancelledError
from types import SimpleNamespace

import numpy as np
import pytest
from test_video_history import graph

from cervical_imu_lab.persistence.video_history import load_video_history, save_video_history
from cervical_imu_lab.ui.model3d_workspace import Model3DWorkspace
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench


def test_pending_restore_populates_sources_without_opening_default(qtbot, tmp_path, monkeypatch):
    from test_video_workbench import _synthetic_video

    folder = tmp_path / "measurments" / "video"
    folder.mkdir(parents=True)
    _synthetic_video(folder / "E1.mp4")
    calls = []
    actual = VideoTrackingWorkbench.open_video
    def open_video(tab, path):
        calls.append(path)
        return actual(tab, path)
    monkeypatch.setattr(VideoTrackingWorkbench, "open_video", open_video)
    tab = VideoTrackingWorkbench(tmp_path, open_default_source=False)
    qtbot.addWidget(tab)
    try:
        assert tab.source_combo.currentData()
        assert calls == [] and tab.video_path is None
        assert all(value.identity is None for value in tab._corpus_sources.values())
        tab.finish_pending_source_discovery(restored=False)
        assert len(calls) == 1 and tab.video_path is not None
        tab.finish_pending_source_discovery(restored=False)
        assert len(calls) == 1
    finally:
        tab.shutdown()


def test_only_required_review_source_identity_is_verified(tmp_path, monkeypatch):
    from cervical_imu_lab.persistence.hashing import hash_file
    from cervical_imu_lab.ui import session_load_io
    from cervical_imu_lab.video.io import CorpusVideoSource

    first, second = tmp_path / "E1.mov", tmp_path / "E2.mov"
    first.write_bytes(b"first recording")
    second.write_bytes(b"second recording")
    tab = SimpleNamespace(_corpus_sources={
        "E1": CorpusVideoSource("E1", first, "directory_discovery", None),
        "E2": CorpusVideoSource("E2", second, "directory_discovery", None),
    })
    labels = []
    def dispatch(label, function, *args):
        labels.append(label)
        return function(*args)
    monkeypatch.setattr(session_load_io, "load_data", dispatch)
    VideoTrackingWorkbench._verify_registered_review_sources(tab, {"E2"})
    assert labels == ["Verify reviewed video source identities"]
    assert tab._corpus_sources["E1"].identity is None
    assert tab._corpus_sources["E2"].identity.sha256 == hash_file(second)


def test_blinded_review_roundtrip_with_default_media_discovery_deferred(qtbot, tmp_path, monkeypatch):
    from test_video_workbench import test_blinded_mov_validation_reviews_never_become_tracking_keyframes

    actual = VideoTrackingWorkbench.__init__
    def initialize(tab, *args, **kwargs):
        kwargs["open_default_source"] = False
        actual(tab, *args, **kwargs)
    monkeypatch.setattr(VideoTrackingWorkbench, "__init__", initialize)
    test_blinded_mov_validation_reviews_never_become_tracking_keyframes(qtbot, tmp_path)


def test_restored_empty_video_does_not_auto_attach_another_movie(qtbot, tmp_path, monkeypatch):
    calls = []
    tab = VideoTrackingWorkbench(tmp_path, open_default_source=False)
    qtbot.addWidget(tab)
    tab.source_combo.addItem("Other video", "other.mov")
    tab.source_combo.blockSignals(True)
    tab.source_combo.setCurrentIndex(tab.source_combo.count() - 1)
    tab.source_combo.blockSignals(False)
    monkeypatch.setattr(tab, "_source_changed", lambda index: calls.append(index))
    try:
        tab.finish_pending_source_discovery(restored=True)
        assert calls == [] and tab.video_path is None
    finally:
        tab.shutdown()


def test_open_video_before_trial_population_then_refresh_alignment(qtbot, tmp_path):
    from test_video_workbench import _synthetic_video

    from cervical_imu_lab.video.trial_alignment import capture_alignment

    source = tmp_path / "E1.mp4"
    _synthetic_video(source)
    tab = VideoTrackingWorkbench(tmp_path, open_default_source=False)
    qtbot.addWidget(tab)
    calls = []

    def provider(trial, video):
        # Reproduce the real Processing provider's trial-id requirement.
        assert trial is not None, "No trial must remain unavailable, not reach the provider"
        calls.append(trial)
        return capture_alignment(trial, [0., .1], "a" * 64, 0., video)

    tab.shared_alignment_provider = provider
    try:
        assert tab.open_video(source, restore_saved=False)
        assert tab.trial_combo.currentData() is None
        assert tab._alignment_for_display() is None
        assert calls == []
        assert tab.alignment_badge.text() == "Not Aligned"
        assert "trial" in tab.alignment_badge.toolTip().lower()
        # Normal population must recover without reopening or inventing a trial.
        tab._trials = [SimpleNamespace(trial_id="E1_1", series="E1", direction="E-to-F")]
        tab._populate_trials()
        assert tab.trial_combo.currentData() == "E1_1"
        assert tab._alignment_for_display()["trial_id"] == "E1_1"
        assert calls and set(calls) == {"E1_1"}
        assert tab.alignment_badge.text() == "Aligned"
    finally:
        tab.shutdown()


def test_annotation_restore_with_processing_provider_and_no_selected_trial(qtbot, tmp_path):
    from test_video_workbench import _synthetic_video

    source = tmp_path / "E1.mp4"
    _synthetic_video(source)
    original = VideoTrackingWorkbench(tmp_path, open_default_source=False)
    restored = VideoTrackingWorkbench(tmp_path, open_default_source=False)
    qtbot.addWidget(original)
    qtbot.addWidget(restored)
    restored.shared_alignment_provider = lambda *args: pytest.fail("No trial selected during restore")
    restored._restoring_shared_evidence = True
    restored._defer_comparison_refresh = True
    try:
        assert original.open_video(source, restore_saved=False)
        payload = original.session_payload()
        restored.load_session(tmp_path / "annotation.json", setup_payload=payload)
        assert restored.video_path == source.resolve()
        assert restored.trial_combo.currentData() is None
        assert restored._video_sha256 == original._video_sha256
        np.testing.assert_array_equal(restored._timestamps, original._timestamps)
        assert restored._tracking_result is None  # Restoration cannot fabricate observations.
    finally:
        restored.shutdown()
        original.shutdown()


def test_cad_catalogue_decode_dispatched_but_widget_assignment_stays_on_caller(tmp_path, monkeypatch):
    from cervical_imu_lab.persistence.hashing import hash_file
    from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle
    from cervical_imu_lab.ui import session_load_io

    path = save_tracking_bundle({"models": {}}, tmp_path / "models.zip")
    events = []
    workspace = SimpleNamespace(
        refresh_sources=lambda: None,
        alignment_controller=SimpleNamespace(restore_library=lambda value: events.append(("assign", value))),
    )
    tab = SimpleNamespace(_dedicated_model3d_workspace=workspace, _source_sha256=hash_file)
    def dispatch(label, function, *args, **kwargs):
        events.append(("dispatch", label))
        return function(*args, **kwargs)
    monkeypatch.setattr(session_load_io, "load_data", dispatch)
    VideoTrackingWorkbench._restore_model3d_artifact(tab, {
        "model3d_diagnostic": {"model_catalogue_artifact": {"path": path.name, "sha256": hash_file(path)}}
    }, session_path=tmp_path / "annotation.json")
    assert events == [("dispatch", "Decode saved CAD model catalogue"), ("assign", {"models": {}})]


@pytest.mark.parametrize("kind", ["missing", "corrupt", "incompatible", "cancelled"])
def test_exact_source_failure_visible_and_preserved_across_routine_refresh(
    qtbot, tmp_path, monkeypatch, kind,
):
    loaded = load_video_history(save_video_history(graph(), tmp_path / "index.json"))
    tab = VideoTrackingWorkbench(tmp_path, open_default_source=False)
    qtbot.addWidget(tab)
    tab._video_sha256 = "a" * 64
    tab._timestamps = np.array([0., .1])
    tab._tapnext_mode_history = loaded["tapnext_mode_history"]
    tab._session_tracking_catalogue = loaded["_history_catalogue"]
    panel = Model3DWorkspace(tab)
    qtbot.addWidget(panel)
    catalogue = tab._session_tracking_catalogue
    target = loaded["tapnext_mode_history"]["forward_only"][-1]
    path = tmp_path / target.receipt["artifact"]
    original = path.read_bytes()
    panel._resolved_history_result = None
    actual = catalogue.resolve
    if kind == "missing":
        path.unlink()
    elif kind == "corrupt":
        path.write_bytes(original[:-1])
    elif kind == "incompatible":
        tab._timestamps = np.array([0., .2])
    else:
        def cancel(value):
            raise CancelledError("cancelled")
        monkeypatch.setattr(catalogue, "resolve", cancel)
    try:
        assert panel.selected_tracking_result() is None
        text = panel.source_status.text()
        assert not panel.source_status.isHidden()
        assert kind.lower() in text.lower()
        panel.refresh_sources()
        panel.refresh_sidecar()
        assert panel.source_status.text() == text
        assert not panel.source_status.isHidden()
        path.write_bytes(original)
        tab._timestamps = np.array([0., .1])
        monkeypatch.setattr(catalogue, "resolve", actual)
        assert panel.selected_tracking_result() is not None
        panel.refresh_sidecar()
        assert panel.source_status.isHidden()
    finally:
        panel.shutdown()
        tab.shutdown()
