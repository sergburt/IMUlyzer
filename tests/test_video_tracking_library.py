"""Recover library evidence without inference, editor replacement, or RUN mutation."""

from concurrent.futures import CancelledError
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QComboBox, QLabel
from test_tracking_library import revision

from cervical_imu_lab.persistence.video_history import load_video_history, save_video_history
from cervical_imu_lab.services.tracking_library import TrackingLibrary
from cervical_imu_lab.ui import video_tracking_history as history
from cervical_imu_lab.ui import video_tracking_library as ui


@pytest.fixture
def setup(qtbot, tmp_path, monkeypatch):
    library = TrackingLibrary(tmp_path / "library")
    source = revision(2, mode="forward_only")
    library.add(source)

    def combo(items):
        widget = QComboBox()
        qtbot.addWidget(widget)
        for name, value in items:
            widget.addItem(name, value)
        return widget

    status = QLabel()
    qtbot.addWidget(status)
    changes = []
    tab = SimpleNamespace(
        _active_worker=None, _active_model3d_worker=None,
        _video_sha256=source["video_identity"]["sha256"],
        _timestamps=np.array(source["tracking"]["timestamps_s"]),
        tracking_library_publisher=SimpleNamespace(library=library),
        backend_combo=combo([("KLT", {"id": "klt"}), ("TAPNext", {"id": "tapnext"})]),
        correction_mode_combo=combo([("Both", "forward_backward"), ("Forward", "forward_only")]),
        tracking_revision_combo=combo([]), tapnext_representation_combo=combo([("Primary", None)]),
        _tapnext_mode_history={}, _tapnext_selected_revisions={}, _tapnext_result_revisions=[],
        _tracking_results_by_backend={}, _tracking_result=None, _frame_index=0,
        tracking_status=status, track_button=object(),
        _refresh_quality_plot=lambda: None, show_frame=lambda frame: None,
        _refresh_comparison=lambda: None, _update_action_state=lambda: None,
        annotationSessionChanged=SimpleNamespace(emit=lambda: changes.append(True)),
        _corrections={123: {"original": "untouched"}},
    )
    monkeypatch.setattr(history, "_current_inputs", lambda tab: {"mode": "current-editor"})
    monkeypatch.setattr(ui, "_resolve_in_worker", lambda tab, value, resolve: resolve())
    return tab, source, library, changes


def test_recover_select_preserve_and_cold_reopen(setup, tmp_path):
    tab, source, library, changes = setup
    before = deepcopy(source)
    result = ui.load_result(library, source["dataset_sha256"], tab._video_sha256, tab._timestamps)
    assert ui.adopt(tab, result)
    assert tab.tracking_revision_combo.currentData() == "revision-2"
    assert tab.correction_mode_combo.currentData() == "forward_only"
    assert tab.backend_combo.currentData()["id"] == "tapnext"
    assert tab._tracking_result is result
    assert "Outdated" in tab.tracking_revision_combo.currentText()
    assert tab._corrections == {123: {"original": "untouched"}}
    assert source == before
    assert changes == [True]
    graph = {"current": result, "by_backend": {}, "tapnext_revisions": [],
             "tapnext_mode_history": tab._tapnext_mode_history,
             "tapnext_selected_revisions": tab._tapnext_selected_revisions}
    saved = load_video_history(save_video_history(graph, tmp_path / "session" / "index.json"))
    assert saved["tapnext_selected_revisions"] == {"forward_only": "revision-2"}
    restored = saved["_history_catalogue"].resolve(saved["tapnext_mode_history"]["forward_only"][0])
    np.testing.assert_array_equal(restored.endpoints_xy, result.endpoints_xy)
    assert restored.metadata == result.metadata


def test_repeat_import_preserves_existing_revision_and_other_mode(setup):
    tab, source, library, _ = setup
    older = revision(1)
    library.add(older)
    old = ui.load_result(library, older["dataset_sha256"], tab._video_sha256, tab._timestamps)
    ui.adopt(tab, old)
    first = ui.load_result(library, source["dataset_sha256"], tab._video_sha256, tab._timestamps)
    assert ui.adopt(tab, first)
    second = ui.load_result(library, source["dataset_sha256"], tab._video_sha256, tab._timestamps)
    assert not ui.adopt(tab, second)
    assert tab._tracking_result is first
    assert tab._tapnext_mode_history == {"forward_backward": [old], "forward_only": [first]}


@pytest.mark.parametrize("problem", ["source", "timeline", "corrupt"])
def test_invalid_import_does_not_change_tab(setup, problem):
    tab, source, library, changes = setup
    sha, times = tab._video_sha256, tab._timestamps
    if problem == "source":
        sha = "c" * 64
    elif problem == "timeline":
        times = times + .01
    else:
        path = library.root / (source["dataset_sha256"] + ".zip")
        path.write_bytes(b"broken archive")
    with pytest.raises((ValueError, OSError)):
        ui.load_result(library, source["dataset_sha256"], sha, times)
    assert tab._tracking_result is None
    assert tab._tapnext_mode_history == {}
    assert not changes


def test_matching_catalogue_is_source_specific(setup):
    tab, source, library, _ = setup
    library.add(revision(3, video="c" * 64))
    rows, errors = ui.matching_rows(library, tab._video_sha256, tab._timestamps)
    assert not errors
    assert [row["revision_id"] for row in rows] == ["revision-2"]
    assert ui.matching_rows(library, tab._video_sha256, tab._timestamps + .01)[0] == []


def test_dialog_selects_result_and_cancellation_is_nonmutating(setup, monkeypatch):
    tab, _, _, changes = setup
    messages = []
    monkeypatch.setattr(ui.QMessageBox, "information", lambda *args: messages.append(args[-1]))
    monkeypatch.setattr(ui.QInputDialog, "getItem", lambda *args: (args[3][0], False))
    ui.choose(tab)
    assert not changes
    monkeypatch.setattr(ui.QInputDialog, "getItem", lambda *args: (args[3][0], True))
    ui.choose(tab)
    assert changes == [True]
    assert "Save the session" in messages[-1]


def test_cancelled_worker_and_changed_source_are_not_adopted(setup, monkeypatch):
    tab, _, _, changes = setup
    def cancel(*args):
        raise CancelledError()
    monkeypatch.setattr(ui, "_resolve_in_worker", cancel)
    ui.choose(tab)
    assert not changes
    monkeypatch.setattr(ui.QInputDialog, "getItem", lambda *args: (args[3][0], True))
    def dispatch(tab, value, resolve):
        result = resolve()
        if value.identity != "library catalogue":
            tab._video_sha256 = "c" * 64
        return result
    errors = []
    monkeypatch.setattr(ui, "_resolve_in_worker", dispatch)
    monkeypatch.setattr(ui.QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    ui.choose(tab)
    assert not changes
    assert "changed during loading" in errors[0]


def test_busy_video_cannot_adopt(setup):
    tab, source, library, changes = setup
    result = ui.load_result(library, source["dataset_sha256"], tab._video_sha256, tab._timestamps)
    tab._active_worker = object()
    with pytest.raises(ValueError, match="active Video"):
        ui.adopt(tab, result)
    assert not changes
