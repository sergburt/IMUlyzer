"""Headless progress lifecycle regression tests; no neural models or GPU access."""

from __future__ import annotations

import os
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui import video_workbench as workbench
from cervical_imu_lab.video.backends.cotracker import CoTracker3Tracker
from cervical_imu_lab.video.backends.neural_protocol import PointTrackingPrediction
from cervical_imu_lab.video.backends.tapir import TAPIRTracker
from cervical_imu_lab.video.backends.tapnext import TAPNextTracker
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile


@pytest.fixture
def progress_tab(qtbot, tmp_path, monkeypatch):
    tab = workbench.VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    monkeypatch.setattr(tab, "_update_action_state", lambda: None)
    yield tab
    tab.shutdown()


@pytest.mark.parametrize("terminal", ("failure", "cancelled", "stale"))
def test_tracking_progress_terminal_states_stop_busy_without_replacing_result(
    progress_tab, terminal,
) -> None:
    tab = progress_tab
    previous = object()
    tab._tracking_result = previous
    tab._tracking_progress_changed(-1, "Running inference")
    assert (tab.tracking_progress.minimum(), tab.tracking_progress.maximum()) == (0, 0)

    if terminal == "failure":
        tab._tracking_failed("synthetic worker error", "test diagnostic")
    elif terminal == "cancelled":
        tab._cancel_event.set()
    else:
        tab._tracking_completed(SimpleNamespace(profile=None))
    tab._tracking_finished()

    assert tab.tracking_result is previous
    assert tab.tracking_progress.maximum() > tab.tracking_progress.minimum()
    assert tab.tracking_progress.value() < 100
    expected = {"failure": "failed", "cancelled": "cancelled", "stale": "stale"}[terminal]
    assert expected in tab.tracking_status.text().lower()


def _holder_inputs():
    profile = HolderGeometryProfile(
        name="progress fixture", edge_height_mm=18.0,
        center_offset_parallel_mm=0.0, center_offset_normal_mm=2.0,
    )
    edges = tuple(
        HolderEdge(f"S{index + 1}", (10.0 + index * 10.0, 65.0),
                   (10.0 + index * 10.0, 45.0), frame_index=0)
        for index in range(8)
    )
    frames = [np.zeros((96, 128, 3), dtype=np.uint8) for _ in range(3)]
    return profile, edges, frames


@pytest.mark.parametrize("outcome", ("success", "display_failure", "cancelled"))
def test_tracking_progress_completes_only_after_result_and_video_refresh(
    progress_tab, tmp_path, monkeypatch, outcome,
) -> None:
    tab = progress_tab
    profile, edges, frames = _holder_inputs()

    def predict(request, **_):
        tracks = np.repeat(request.query_points_xy[None], len(frames), axis=0)
        return PointTrackingPrediction(tracks, np.ones(tracks.shape[:2], bool),
                                       np.ones(tracks.shape[:2]))

    result = TAPIRTracker(predictor=predict).track(frames, edges, profile)
    previous = replace(result)
    tab._tracking_result = previous
    tab._tracking_results_by_backend[result.backend_id] = previous
    tab._video_path = tmp_path / "fake.mp4"
    tab._annotation_frame_index = 0
    tab._active_worker = SimpleNamespace(
        path=tab._video_path, start_frame=0, profile=profile,
        backend_id=result.backend_id,
        geometry_assisted_tracking=None, offline_multipass_result=None,
    )
    for name in ("_invalidate_model3d_result", "_refresh_quality_plot", "_refresh_comparison"):
        monkeypatch.setattr(tab, name, lambda *_args, **_kw: None)
    monkeypatch.setattr(tab, "_stage_k_tracking_candidate", lambda _result: None)
    refreshed = []

    def show_frame(_index):
        assert tab.tracking_progress.value() < 100
        if outcome == "display_failure" and tab.tracking_result is result:
            raise RuntimeError("synthetic result rendering failure")
        refreshed.append(True)

    monkeypatch.setattr(tab, "show_frame", show_frame)
    tab._tracking_progress_changed(-1, "Finalizing tracking results")
    if outcome == "cancelled":
        tab._cancel_event.set()
    tab._tracking_completed(result)
    tab._tracking_finished()
    if outcome == "success":
        assert refreshed == [True]
        assert tab.tracking_result is result
        assert tab.tracking_progress.maximum() == tab.tracking_progress.value() == 100
    else:
        assert tab.tracking_result is previous
        assert tab._tracking_results_by_backend[result.backend_id] is previous
        assert tab.tracking_progress.maximum() > 0
        assert tab.tracking_progress.value() < 100
        expected = "failed" if outcome == "display_failure" else "cancelled"
        assert expected in tab.tracking_status.text().lower()
        if outcome == "cancelled":
            assert not refreshed


def test_ab_tracking_preserves_busy_phases_and_reserves_completion_for_gui(qtbot, tmp_path, monkeypatch):
    result = SimpleNamespace(metadata={})

    class FakeWorker:
        path = tmp_path / "fake.mp4"
        start_frame = 0
        stop_frame = 2
        profile = None
        geometry_assisted_tracking = None
        offline_multipass_result = None

        def __init__(self):
            self.signals = workbench._TrackingWorkerSignals()
            self.cancel_event = Event()

        def run(self):
            self.signals.progress.emit(99, "Preparing video frames: 3 / 3")
            self.signals.progress.emit(-1, "TAPIR inference running")
            self.signals.progress.emit(-1, "Finalizing tracking results")
            self.signals.result.emit(result)
            self.signals.finished.emit()

    monkeypatch.setattr(workbench, "_paired_tracking_metrics", lambda *_args: {})
    worker = workbench._ABTrackingWorker(FakeWorker(), FakeWorker(), run_id="progress", descriptor={})
    events, results, failures = [], [], []
    worker.signals.progress.connect(lambda value, message: events.append((value, message)))
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda message, _detail: failures.append(message))
    worker.run()
    assert not failures
    assert len(results) == 1
    for branch in ("A", "B"):
        assert any(value == -1 and message.startswith(branch) and "inference" in message
                   for value, message in events)
    assert all(value < 100 for value, _message in events)


def test_ab_finalization_failure_restores_previous_review_and_stops_busy(progress_tab, monkeypatch):
    tab = progress_tab
    previous = workbench._PairedABResult(None, None, "A", "B", {}, "a" * 64, {})
    main_trajectory = object()
    tab._tracking_result = main_trajectory
    tab._ab_results = {previous.run_id: previous}
    monkeypatch.setattr(tab, "_refresh_ab_plot", lambda *_args: None)
    monkeypatch.setattr(tab, "show_frame", lambda *_args, **_kw: None)

    def set_review_choice(label, key, enabled, checked):
        combo_blocked = tab.ab_result_combo.blockSignals(True)
        review_blocked = tab.ab_review_checkbox.blockSignals(True)
        try:
            tab.ab_result_combo.clear()
            tab.ab_result_combo.addItem(label, key)
            tab.ab_result_combo.setEnabled(enabled)
            tab.ab_review_checkbox.setEnabled(enabled)
            tab.ab_review_checkbox.setChecked(checked)
        finally:
            tab.ab_result_combo.blockSignals(combo_blocked)
            tab.ab_review_checkbox.blockSignals(review_blocked)

    set_review_choice("Previous review", previous.run_id, True, True)

    def broken_install(_paired):
        tab._ab_results["b" * 64] = object()
        set_review_choice("Unfinished review", "b" * 64, False, False)
        raise RuntimeError("synthetic paired rendering failure")

    monkeypatch.setattr(tab, "_install_ab_tracking_result", broken_install)
    tab._ab_tracking_completed(object())
    tab._tracking_finished()

    assert tab.tracking_result is main_trajectory
    assert tab._ab_results == {previous.run_id: previous}
    assert tab.ab_result_combo.count() == 1
    assert tab.ab_result_combo.currentText() == "Previous review"
    assert tab.ab_result_combo.currentData() == previous.run_id
    assert tab.ab_result_combo.isEnabled()
    assert tab.ab_review_checkbox.isEnabled() and tab.ab_review_checkbox.isChecked()
    assert tab.tracking_progress.maximum() > 0
    assert tab.tracking_progress.value() < 100
    assert "failed" in tab.tracking_status.text().lower()


@pytest.mark.parametrize("rejected", ("unsupported", "stale"))
def test_ab_rejection_has_terminal_shared_progress_status(progress_tab, rejected):
    tab = progress_tab
    pair = (object() if rejected == "unsupported" else
            workbench._PairedABResult(None, None, "A", "B", {}, "a" * 64, {}))
    tab._ab_tracking_completed(pair)
    tab._tracking_finished()
    assert rejected in tab.tracking_status.text().lower()
    assert "finalizing" not in tab.tracking_status.text().lower()
    assert tab.tracking_progress.maximum() > 0
    assert tab.tracking_progress.value() < 100


@pytest.mark.parametrize("display_fails", (False, True))
def test_ab_already_checked_review_displays_synchronously_before_completion(
    progress_tab, tmp_path, monkeypatch, display_fails,
):
    from cervical_imu_lab.video import ab_review

    tab = progress_tab
    previous = workbench._PairedABResult(None, None, "A", "B", {}, "a" * 64, {})
    run_id = "b" * 64
    descriptor = {"run_id": run_id}
    tab._video_path = tmp_path / "fake.mp4"
    tab._annotation_frame_index = 0
    tab._video_sha256 = "c" * 64
    pair = workbench._PairedABResult(
        None, None, "A", "B", {"source_sha256": tab._video_sha256}, run_id, descriptor,
    )
    child = SimpleNamespace(
        path=tab._video_path, start_frame=0, stop_frame=tab.stop_frame_spin.value(), profile=None,
    )
    tab._active_worker = workbench._ABTrackingWorker(child, child, run_id=run_id, descriptor=descriptor)
    monkeypatch.setattr(ab_review, "build_paired_ab_review", lambda *_args, **_kw: object())
    monkeypatch.setattr(tab, "_temporal_selection", lambda: None)
    monkeypatch.setattr(tab, "_refresh_ab_plot", lambda *_args: None)
    displayed = []

    def show_frame(_index, **_):
        selected = tab._selected_ab_result()
        assert selected is not None
        assert tab.tracking_progress.value() < 100
        displayed.append(selected.run_id)
        if display_fails and selected.run_id == run_id:
            raise RuntimeError("synthetic synchronous A/B display failure")

    monkeypatch.setattr(tab, "show_frame", show_frame)
    tab._register_ab_result(previous)
    tab.ab_review_checkbox.blockSignals(True)
    tab.ab_review_checkbox.setChecked(True)
    tab.ab_review_checkbox.blockSignals(False)
    tab.video_view_stack.setCurrentWidget(tab.paired_review)
    tab._ab_tracking_completed(pair)
    tab._tracking_finished()

    assert displayed[0] == run_id
    if display_fails:
        assert tab._ab_results == {previous.run_id: previous}
        assert tab._selected_ab_result() is previous
        assert tab.ab_review_checkbox.isChecked()
        assert tab.video_view_stack.currentWidget() is tab.paired_review
        assert displayed[-1] == previous.run_id
        assert tab.tracking_progress.value() < 100
        assert "failed" in tab.tracking_status.text().lower()
    else:
        assert tab._selected_ab_result().run_id == run_id
        assert tab.tracking_progress.value() == tab.tracking_progress.maximum() == 100


def _fake_reader_seams(monkeypatch, frames):
    from cervical_imu_lab.video import io, prepared_tracking

    class Reader:
        metadata = SimpleNamespace(backend="synthetic_pts", source_sha256="synthetic")

        def __init__(self, _path):
            pass

        def close(self):
            pass

        def assert_source_unchanged(self, **_):
            pass

        def iter_frames(self, **_):
            return iter(frames)

    monkeypatch.setattr(io, "VideoReader", Reader)
    monkeypatch.setattr(prepared_tracking, "PreparedTrackingReader", lambda reader, *_args, **_kw: reader)
    monkeypatch.setattr(prepared_tracking, "map_edges_to_prepared", lambda edges, _reader: tuple(edges))
    monkeypatch.setattr(
        prepared_tracking, "map_tracking_result_to_upright", lambda result, *_args, **_kw: result,
    )
    monkeypatch.setattr(
        workbench, "_RuntimeResourceSampler",
        lambda: SimpleNamespace(start=lambda: None, finish=lambda: {}),
    )


@pytest.mark.parametrize("tracker_type", (TAPIRTracker, TAPNextTracker, CoTracker3Tracker))
def test_neural_worker_progress_never_completes_before_gui_acceptance(
    qtbot, tmp_path, monkeypatch, tracker_type,
) -> None:
    from cervical_imu_lab.video.backends import registry

    profile, edges, frames = _holder_inputs()
    _fake_reader_seams(monkeypatch, frames)
    events = []

    def predict(request, **_):
        assert events[-1][0] == -1
        assert "inference" in events[-1][1].lower()
        assert all(value < 100 for value, _message in events)
        tracks = np.repeat(request.query_points_xy[None], request.frame_shape[0], axis=0)
        return PointTrackingPrediction(tracks, np.ones(tracks.shape[:2], bool),
                                       np.ones(tracks.shape[:2]))

    tracker = tracker_type(predictor=predict)
    monkeypatch.setattr(registry, "get_backend", lambda *_args, **_kw: tracker)
    worker = workbench._TrackingWorker(
        path=tmp_path / "fake.mp4", edges=edges, profile=profile,
        backend_id=tracker.backend_id, start_frame=0, stop_frame=2,
        cancel_event=Event(), use_prepared_cache=False,
    )
    results, failures, finished = [], [], []
    worker.signals.progress.connect(lambda value, message: events.append((value, message)))
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda message, _detail: failures.append(message))
    worker.signals.finished.connect(lambda: finished.append(True))
    worker.run()

    assert not failures
    assert len(results) == len(finished) == 1
    assert any("prepar" in message.lower() for _value, message in events)
    assert any("finaliz" in message.lower() for _value, message in events)
    assert all(value < 100 for value, _message in events)


@pytest.mark.parametrize("tracker_type", (TAPIRTracker, TAPNextTracker, CoTracker3Tracker))
@pytest.mark.parametrize("terminal", ("failure", "cancelled"))
def test_neural_worker_failure_or_cancellation_never_emits_result_or_completion(
    qtbot, tmp_path, monkeypatch, tracker_type, terminal,
) -> None:
    from cervical_imu_lab.video.backends import registry
    from cervical_imu_lab.video.backends.neural import NeuralTrackingCancelled

    profile, edges, frames = _holder_inputs()
    _fake_reader_seams(monkeypatch, frames)
    cancel_event = Event()

    def predict(_request, **_):
        if terminal == "cancelled":
            cancel_event.set()
            raise NeuralTrackingCancelled("synthetic cancellation")
        raise RuntimeError("synthetic inference failure")

    tracker = tracker_type(predictor=predict)
    monkeypatch.setattr(registry, "get_backend", lambda *_args, **_kw: tracker)
    worker = workbench._TrackingWorker(
        path=tmp_path / "fake.mp4", edges=edges, profile=profile,
        backend_id=tracker.backend_id, start_frame=0, stop_frame=2,
        cancel_event=cancel_event, use_prepared_cache=False,
    )
    events, results, failures, finished = [], [], [], []
    worker.signals.progress.connect(lambda value, message: events.append((value, message)))
    worker.signals.result.connect(results.append)
    worker.signals.failed.connect(lambda message, _detail: failures.append(message))
    worker.signals.finished.connect(lambda: finished.append(True))
    worker.run()

    assert not results
    assert finished == [True]
    assert failures == (["synthetic inference failure"] if terminal == "failure" else [])
    assert any(value == -1 and "inference" in message.lower() for value, message in events)
    assert all(value < 100 for value, _message in events)
