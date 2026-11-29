"""Real Qt mouse/keyboard input complements direct-method loading tests."""

from threading import Event

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QPushButton
from test_video_history import graph
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.persistence.video_history import load_video_history, save_video_history
from cervical_imu_lab.ui.model3d_workspace import Model3DWorkspace
from cervical_imu_lab.ui.session_load_io import _current
from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench


def test_mouse_cancel_loading_retains_exact_live_workspace(window, qtbot, monkeypatch):  # noqa: F811
    sessions = window.sessions
    root, record = window.centralWidget(), sessions.record
    window.show()
    released = Event()
    clicked = []

    def worker(*_args):
        assert released.wait(3)
        _current.get().checkpoint()

    def click_cancel():
        dialog = _current.get().dialog
        button = next(item for item in dialog.findChildren(QPushButton) if item.text() == "Cancel")
        assert button.isVisible() and button.isEnabled()
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
        clicked.append(_current.get().cancel.is_set())
        released.set()

    monkeypatch.setattr(sessions, "_prepare_open", worker)
    QTimer.singleShot(20, click_cancel)
    assert not sessions.open(record["session_id"])
    assert clicked == [True]
    assert window.centralWidget() is root and sessions.record is record
    assert not sessions._loading and not window._session_restoring
    assert window.algorithm_tab.isEnabled()


def test_keyboard_revision_selection_resolves_exact_model_source_not_video(qtbot, tmp_path):
    saved = graph(3)
    loaded = load_video_history(save_video_history(saved, tmp_path / "index.json"))
    tab = VideoTrackingWorkbench(tmp_path, open_default_source=False)
    qtbot.addWidget(tab)
    tab._video_sha256 = "a" * 64
    tab._timestamps = np.array([0., .1])
    tab._tracking_result = saved["current"]
    tab._tapnext_mode_history = loaded["tapnext_mode_history"]
    tab._session_tracking_catalogue = loaded["_history_catalogue"]
    panel = Model3DWorkspace(tab)
    qtbot.addWidget(panel)
    panel.resize(900, 650)
    panel.show()
    try:
        video_result = tab._tracking_result
        assert panel.selected_revision_id() == "r3"
        combo = panel.revision_combo
        combo.setFocus()
        qtbot.mouseClick(combo, Qt.MouseButton.LeftButton)
        qtbot.keyClick(combo, Qt.Key.Key_End)
        qtbot.keyClick(combo, Qt.Key.Key_Return)
        assert panel.selected_revision_id() == "r1"
        assert panel.selected_tracking_result().metadata["tracking_revision"]["id"] == "r1"
        assert tab._tracking_result is video_result
        assert tab._tracking_result.metadata["tracking_revision"]["id"] == "r3"
        assert panel.source_status.isHidden()
        assert not panel._automatic_revision
    finally:
        panel.shutdown()
        tab.shutdown()
