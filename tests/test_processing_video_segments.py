"""Per-trial video bounds and legends are presentation state, not estimator inputs."""

import numpy as np
import pytest
from PySide6.QtCore import QSignalBlocker

from cervical_imu_lab.services import PlaybackClock
from cervical_imu_lab.ui.plotting import ChainSeries, PlotSeries, ScientificPlotWidget
from cervical_imu_lab.ui.tabs import VideoContextPanel


@pytest.fixture
def video(qtbot, tmp_path):
    panel = VideoContextPanel(PlaybackClock(), tmp_path)
    qtbot.addWidget(panel)
    panel.set_trial("E1_1")
    panel.bind_trial_timing(trial_timing)
    return panel


def trial_timing(trial):
    return {"native_time_s": np.array([2.25, 7.25 if trial == "E1_1" else 14.25]),
            "source_sha256": "a" * 64}


def bounds(video, start, end):
    video.segment_end.setValue(end)
    video.segment_start.setValue(start)


def test_trials_on_same_video_keep_independent_segments(video, tmp_path):
    path = tmp_path / "E1.MOV"
    video.load_video(path)
    bounds(video, 5, 20)
    video.set_trial("E1_2")
    assert video.segment_start.value() == 0 and video.segment_end.value() == 12
    bounds(video, 30, 42)
    video.set_trial("E1_1")
    assert video.segment_start.value() == 5 and video.segment_end.value() == 10
    assert video._mapped_time(3) == 8
    assert video._mapped_time(100) == 105  # No scientific clock clamping.
    assert video.segment_end.isHidden()
    video.set_trial("E1_2")
    assert video.segment_start.value() == 30 and video.segment_end.value() == 42
    assert video.offset.isHidden() and video.offset.value() == 0
    assert video.source.text().startswith("Video source:")
    assert video.toggle_button.isHidden()
    video.set_collapsed(True)
    assert not video.is_collapsed


def test_bounds_restore_on_cold_panel_including_missing_movie(video, tmp_path, qtbot):
    video.load_video(tmp_path / "missing.MOV")
    bounds(video, 2, 9)
    video.set_trial("E1_2")
    bounds(video, 40, 51)
    state = video.capture_segments()
    cold = VideoContextPanel(PlaybackClock(), tmp_path)
    qtbot.addWidget(cold)
    cold.bind_trial_timing(trial_timing)
    cold.restore_segments(state, "E1_2")
    assert cold.segment_start.value() == 40 and cold.segment_end.value() == 52
    cold.set_trial("E1_1")
    assert cold.segment_start.value() == 2 and cold.segment_end.value() == 7
    assert cold.capture_segments() == state


def test_video_first_uses_saved_processing_links_without_hydrating_widgets(video, tmp_path, monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace
    from cervical_imu_lab.ui.video_session_sources import processing_alignment, processing_sources
    from cervical_imu_lab.video.trial_alignment import timeline_identity

    old, new = tmp_path / "E1.mp4", tmp_path / "Public" / "E1.MOV"
    video.load_video(old)
    saved = {"schema": 2, "sources": {"E1": str(new)}, "segments": {
        f"E1_{i}": {str(new.resolve()).casefold(): {"start_s": 10.0 * i}}
        for i in range(1, 8)}}
    baseline = deepcopy(saved)
    ready = False
    window = SimpleNamespace(algorithm_tab=SimpleNamespace(video=video), _deferred_workspace=SimpleNamespace(
        ready=lambda group: ready, payload={"settings": {"_processing_video_segments": saved}}))
    source = {"path": str(new), "sha256": "b" * 64,
              "timeline": timeline_identity(np.arange(0., 130., .1))}
    # This is exactly the pre-fix mismatch despite valid saved links.
    with pytest.raises(ValueError, match="Video source differs"):
        video.alignment_for_trial("E1_1", source)
    original_capture = video.capture_segments
    monkeypatch.setattr(video, "capture_segments", lambda: pytest.fail("read hidden Processing controls"))
    assert processing_sources(window) == {"E1": str(new)}
    for i in range(1, 8):
        record = processing_alignment(window, f"E1_{i}", source)
        assert record["segment_start_s"] == 10.0 * i
        assert record["video_source"]["sha256"] == "b" * 64
    assert saved == baseline and video._video_sources["E1"] == str(old)
    # Hydrated Processing becomes authoritative; stale saved settings cannot
    # override a subsequent explicit source or timing edit.
    monkeypatch.setattr(video, "capture_segments", original_capture)
    ready = True
    assert processing_sources(window) == {"E1": str(old)}
    with pytest.raises(ValueError, match="Video source differs"):
        processing_alignment(window, "E1_1", source)


def test_different_movies_on_one_trial_do_not_overwrite_bounds(video, tmp_path):
    first, second = tmp_path / "first.MOV", tmp_path / "second.MOV"
    video.load_video(first)
    bounds(video, 2, 12)
    video.load_video(second)
    bounds(video, 50, 60)
    video.load_video(first)
    assert video.segment_start.value() == 2 and video.segment_end.value() == 7


def test_restore_rejected_source_keeps_bounds_without_loading_media(video, tmp_path, monkeypatch):
    video.load_video(tmp_path / "rejected.MOV")
    bounds(video, 4, 18)
    state = video.capture_segments()

    def unexpected_load(_series):
        pytest.fail("A rejected session source must not be loaded during restore")

    monkeypatch.setattr(video, "set_series", unexpected_load)
    video.restore_segments(state, "E1_1", load_source=False)
    assert video.segment_start.value() == 4 and video.segment_end.value() == 9
    assert "unavailable" in video.source.text()
    if video._player is not None:
        assert video._player.source().isEmpty()


def test_legacy_offset_is_folded_once_and_only_into_saved_trial(video, tmp_path):
    video.load_video(tmp_path / "E1.MOV")
    with QSignalBlocker(video.segment_start), QSignalBlocker(video.segment_end):
        video.segment_start.setValue(0)
        video.segment_end.setValue(20)
    video.offset.setValue(5)
    video.restore_segments(None, "E1_1")
    assert video.segment_start.value() == 5 and video.segment_end.value() == 10
    assert video.offset.value() == 0 and video._mapped_time(3) == 8
    state = video.capture_segments()
    video.restore_segments(state, "E1_1")
    assert video.segment_start.value() == 5
    video.set_trial("E1_2")
    assert video.segment_start.value() == 0 and video.segment_end.value() == 12


def test_segment_end_is_derived_and_invalid_legacy_state_is_rejected(video):
    video.segment_start.setValue(40)
    assert video.segment_end.value() == 45
    video.segment_end.setValue(20)
    assert video.segment_start.value() == 40  # Hidden legacy field cannot edit Segment start.
    with pytest.raises(ValueError):
        video.restore_segments({"schema": 1, "segments": {"E1_1": {"": {"start_s": 8, "end_s": 2}}}}, "E1_1")


def test_recovery_draft_restores_all_trial_segments(qtbot, tmp_path, monkeypatch):
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui import WorkbenchWindow

    window = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path,
                             session_root=tmp_path / "isolated-library", restore_session=False)
    qtbot.addWidget(window)
    monkeypatch.setattr(window.sessions, "can_close", lambda: True)
    assert window.sessions.new("Video segment recovery", "imu")
    window.sessions.recovery_timer.stop()
    panel = window.algorithm_tab.video
    panel.bind_trial_timing(trial_timing)
    panel.load_video(tmp_path / "shared.MOV")
    bounds(panel, 3, 12)
    window.algorithm_tab.set_active_trial("E1_2")
    bounds(panel, 32, 45)
    window.sessions.dirty = True
    window.sessions.save_recovery()
    bounds(panel, 100, 110)
    window.algorithm_tab.set_active_trial("E1_1")
    bounds(panel, 200, 210)
    window.sessions.restore_draft()
    assert window.algorithm_tab.active_trial_id() == "E1_2"
    assert panel.segment_start.value() == 32 and panel.segment_end.value() == 44
    window.algorithm_tab.set_active_trial("E1_1")
    assert panel.segment_start.value() == 3 and panel.segment_end.value() == 8
    window.close()


@pytest.mark.parametrize("backend", ["pyqtgraph", "matplotlib"])
def test_top_legends_do_not_cover_data_and_clear_without_stale_entries(qtbot, monkeypatch, backend):
    import cervical_imu_lab.ui.plotting as plotting

    if backend == "matplotlib":
        monkeypatch.setattr(plotting, "_PG_AVAILABLE", False)
    plot = ScientificPlotWidget(legend_above=True)
    qtbot.addWidget(plot)
    time = np.array([0., 1.])
    plot.set_series([PlotSeries(time, time, "signal <one>", "#2563EB")])
    assert "signal&nbsp;&lt;one&gt;" in plot.top_legend.text()
    assert not plot.top_legend.isHidden()
    if backend == "pyqtgraph":
        assert plot._plot.getPlotItem().legend is None
        assert not plot._plot.getPlotItem().titleLabel.isVisible()
    else:
        assert plot._axes.get_legend() is None
    plot.set_chains([ChainSeries(np.zeros((2, 2)), "curve", "#0F766E")])
    assert "curve" in plot.top_legend.text() and "signal" not in plot.top_legend.text()
    plot.set_chains([])
    assert plot.top_legend.isHidden() and plot.top_legend.text() == ""
