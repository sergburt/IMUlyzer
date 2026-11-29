"""Indexed movie preparation stays off Qt, retaining exact source/PTS identity."""

from concurrent.futures import CancelledError
from threading import get_ident
from time import sleep
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QTimer

from cervical_imu_lab.persistence.hashing import hash_file
from cervical_imu_lab.ui import video_source_preparation as preparation
from cervical_imu_lab.ui.session_load_io import SessionLoadIO
from cervical_imu_lab.ui.session_widget_state import restore_controls
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench, _OpenCVReader


def test_exact_video_index_is_prepared_off_ui_and_attached_on_ui(qtbot, tmp_path, monkeypatch):
    from test_video_workbench import _synthetic_video

    from cervical_imu_lab.video import io

    source = tmp_path / "movie.mp4"
    _synthetic_video(source)
    expected = io.VideoReader(source)
    timestamps = expected.timestamps().copy()
    expected.close()
    ui_thread = get_ident()
    constructed = []
    actual = io.VideoReader

    def prepare(path):
        constructed.append(get_ident())
        sleep(0.15)  # Deliberately long native preparation, with a GUI heartbeat.
        return actual(path)

    monkeypatch.setattr(io, "VideoReader", prepare)
    tab = VideoTrackingWorkbench(tmp_path, open_default_source=False)
    qtbot.addWidget(tab)
    attached = []
    original_show = tab.show_frame

    def show(index, **kwargs):
        attached.append(get_ident())
        # Preparation closed every native handle before ownership transfer.
        assert tab._reader._cursor_container is None
        return original_show(index, **kwargs)

    monkeypatch.setattr(tab, "show_frame", show)
    ticks = []
    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(get_ident()))
    timer.start()
    try:
        with SessionLoadIO(tab):
            assert tab.open_video(source)
        assert constructed and all(thread != ui_thread for thread in constructed)
        assert attached == [ui_thread]
        assert len(ticks) >= 2 and set(ticks) == {ui_thread}
        assert tab._video_sha256 == hash_file(source)
        np.testing.assert_array_equal(tab._timestamps, timestamps)
        assert tab._reader.frame(1).index == 1
    finally:
        timer.stop()
        tab.shutdown()


@pytest.mark.parametrize("failure", ["invalid_pts", "wrong_hash", "cancelled"])
def test_prepared_reader_closes_on_invalid_or_cancelled_source(tmp_path, monkeypatch, failure):
    source = tmp_path / "movie.mov"
    source.write_bytes(b"fixture bytes")
    reader = SimpleNamespace(metadata=SimpleNamespace(
        source_sha256="wrong" if failure == "wrong_hash" else hash_file(source)))
    closed = []
    reader.close = lambda: closed.append(True)
    reader.timestamps = lambda: np.array([0.0, 0.0] if failure == "invalid_pts" else [0.0, 0.1])
    checks = []

    def checkpoint():
        checks.append(True)
        if failure == "cancelled" and len(checks) == 2:
            raise CancelledError("cancelled")

    monkeypatch.setattr(preparation, "load_checkpoint", checkpoint)
    with pytest.raises(CancelledError if failure == "cancelled" else ValueError):
        preparation.prepare_video_source(source, lambda _: reader)
    assert closed == [True]


def test_display_fallback_reopens_closed_cursor_after_preparation(tmp_path):
    from test_video_workbench import _synthetic_video

    source = tmp_path / "movie.mp4"
    _synthetic_video(source)
    reader, timestamps, digest = preparation.prepare_video_source(source, _OpenCVReader)
    try:
        assert reader._capture is None
        assert reader.frame(0).index == 0
        assert reader.frame(1).timestamp_s == timestamps[1]
        assert digest == hash_file(source)
    finally:
        reader.close()


def test_legacy_stage_e_cursor_only_migration_is_specific(qtbot, tmp_path):
    tab = VideoTrackingWorkbench(tmp_path, open_default_source=False)
    qtbot.addWidget(tab)
    key = "_validation_panel.sources_table"
    cursor = {"kind": "table", "cells": [], "row": -1, "column": -1}
    try:
        assert tab._validation_panel is None
        assert restore_controls(tab, {key: cursor}) == []
        # Do not fabricate readiness or suppress actual unexpected evidence.
        assert tab._validation_panel is None
        assert restore_controls(tab, {key: {**cursor, "cells": [[0, 0, "text", 0]]}}) == [
            f"Saved control is unavailable: {key}"]
        assert restore_controls(tab, {"removed_control": cursor}) == [
            "Saved control is unavailable: removed_control"]
    finally:
        tab.shutdown()
