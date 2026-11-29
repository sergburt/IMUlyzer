"""History labels track loading without changing or decoding saved evidence on refresh."""

from concurrent.futures import CancelledError
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QComboBox, QLabel
from test_video_history import graph

from cervical_imu_lab.persistence.video_history import load_video_history, save_video_history
from cervical_imu_lab.ui import video_history_loading
from cervical_imu_lab.ui import video_tracking_history as ui


@pytest.fixture
def tab(qtbot, tmp_path, monkeypatch):
    saved = load_video_history(save_video_history(graph(), tmp_path / "index.json"))

    def combo(value):
        widget = QComboBox()
        qtbot.addWidget(widget)
        widget.addItem("choice", value)
        return widget

    label = QLabel()
    qtbot.addWidget(label)
    tab = SimpleNamespace(
        correction_mode_combo=combo("forward_only"), backend_combo=combo({"id": "tapnext"}),
        tracking_revision_combo=combo(None), tapnext_representation_combo=combo(None),
        tracking_status=label, track_button=object(), _active_worker=None,
        _tapnext_mode_history=saved["tapnext_mode_history"],
        _tapnext_selected_revisions={"forward_only": "r1"},
        _tapnext_result_revisions=[], _tracking_results_by_backend={}, _tracking_result=None,
        _session_tracking_catalogue=saved["_history_catalogue"],
        _video_sha256="a" * 64, _timestamps=np.array([0., .1]), _frame_index=0,
        _refresh_quality_plot=lambda: None, show_frame=lambda frame: None,
        _refresh_comparison=lambda: None, _update_action_state=lambda: None,
    )
    monkeypatch.setattr(ui, "_current_inputs", lambda tab: {"mode": "forward_only", "video_sha256": "a" * 64})
    monkeypatch.setattr(video_history_loading, "_resolve_in_worker", lambda tab, value, resolve: resolve())
    return tab


def test_label_refreshes_after_load_without_changing_revision_or_reloading(tab, monkeypatch):
    catalogue = tab._session_tracking_catalogue
    rows = list(tab._tapnext_mode_history["forward_only"])
    calls = []
    resolve = catalogue.resolve

    def loading(value):
        calls.append(value.identity)
        assert "Loading" in tab.tracking_revision_combo.currentText()
        return resolve(value)

    monkeypatch.setattr(catalogue, "resolve", loading)
    ui.refresh_status(tab)
    assert "Not loaded" in tab.tracking_revision_combo.currentText()
    assert calls == []
    ui.activate(tab)
    assert "Loaded / verified · Current" in tab.tracking_revision_combo.currentText()
    assert tab.tracking_revision_combo.currentData() == "r1"
    assert tab._tapnext_mode_history["forward_only"] == rows
    assert calls == ["revision:r1"]
    ui.refresh_status(tab)
    assert calls == ["revision:r1"]  # Labels never rehash/reload numerical history.
    monkeypatch.setattr(ui, "_current_inputs", lambda tab: {"mode": "forward_backward"})
    ui.refresh_status(tab)
    assert "Loaded / verified · Inputs changed" in tab.tracking_revision_combo.currentText()
    assert "Not loaded" in tab.tracking_revision_combo.itemText(1)
    tab._tracking_result = None
    ui.refresh_status(tab)
    assert "Integrity checked · not loaded" in tab.tracking_revision_combo.currentText()


@pytest.mark.parametrize("failure", ["source", "cancelled", "missing", "corrupt"])
def test_load_failure_never_shows_verified_and_retry_updates_same_selection(tab, monkeypatch, failure):
    descriptor = tab._tapnext_mode_history["forward_only"][0]
    path = tab._session_tracking_catalogue.root / descriptor.receipt["artifact"]
    original = path.read_bytes()
    resolve = video_history_loading.resolve_tracking
    if failure == "source":
        tab._video_sha256 = "b" * 64
    elif failure == "missing":
        path.unlink()
    elif failure == "corrupt":
        path.write_bytes(original[:-1])
    else:
        def cancel(*args):
            raise CancelledError()
        monkeypatch.setattr(video_history_loading, "resolve_tracking", cancel)
    ui.activate(tab)
    text = tab.tracking_revision_combo.currentText()
    assert ("Load cancelled" if failure == "cancelled" else "Unavailable") in text
    assert "verified" not in text
    assert tab._tracking_result is None
    ui.refresh_status(tab)
    assert tab.tracking_revision_combo.currentText() == text
    path.write_bytes(original)
    tab._video_sha256 = "a" * 64
    monkeypatch.setattr(video_history_loading, "resolve_tracking", resolve)
    ui.activate(tab)
    assert "Loaded / verified" in tab.tracking_revision_combo.currentText()


def test_integrity_only_check_is_not_mislabeled_as_loaded(tab):
    ui.refresh_status(tab)
    tab._session_tracking_catalogue.resolve(tab._tapnext_mode_history["forward_only"][0])
    ui.refresh_status(tab)
    assert "Integrity checked · not loaded" in tab.tracking_revision_combo.currentText()
    assert tab._tracking_result is None
