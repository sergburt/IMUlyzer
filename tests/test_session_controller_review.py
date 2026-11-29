"""Independent regression checks for destructive transitions and hidden state."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.session_controller import SessionController
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture(autouse=True)
def discard_test_window_close_prompt(monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Discard)


@pytest.fixture
def review_window(qtbot, tmp_path, monkeypatch):
    window = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path,
                             session_root=tmp_path / "sessions", restore_session=False)
    qtbot.addWidget(window)
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    yield window
    monkeypatch.setattr(window.sessions, "can_leave", lambda: True)
    monkeypatch.setattr(window.sessions, "can_close", lambda: True)
    window.close()


def test_annotation_change_marks_dirty_without_waiting_for_poll(review_window):
    window = review_window
    assert window.sessions.new("Annotation review", "video")
    assert not window.sessions.dirty
    window.video_tracking_tab.annotationSessionChanged.emit()
    assert window.sessions.dirty


def test_repeated_workspace_resets_keep_one_result_signal_listener(qtbot, tmp_path, monkeypatch):
    calls = []
    original = SessionController.result_available

    def counted(self, *args):
        calls.append(self)
        return original(self, *args)

    monkeypatch.setattr(SessionController, "result_available", counted)
    window = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path,
                             session_root=tmp_path / "sessions", restore_session=False)
    qtbot.addWidget(window)
    monkeypatch.setattr(window.sessions, "can_leave", lambda: True)
    monkeypatch.setattr(window.sessions, "can_close", lambda: True)
    try:
        for index in range(3):
            assert window.sessions.new(f"session{index}")
        window.resultDisplayed.emit(None)
        assert len(calls) == 1
        QApplication.processEvents()
    finally:
        window.close()


def test_queued_old_result_save_cannot_write_into_new_session(review_window, monkeypatch):
    controller = review_window.sessions
    assert controller.new("Old session")
    controller.result_available(None)  # Queued, not yet delivered.
    monkeypatch.setattr(controller, "can_leave", lambda: True)
    assert controller.new("New session")
    revision = controller.record["revision"]
    QApplication.processEvents()
    assert controller.record["revision"] == revision


def test_old_revision_restore_creates_new_head_and_keeps_history(review_window):
    controller = review_window.sessions
    assert controller.new("Revision history")
    session_id = controller.record["session_id"]
    first = controller.record["revision"]
    review_window.calibration_tab.start_s.setValue(0.4)
    assert controller.save()
    head = controller.record["revision"]
    assert controller.restore_revision(session_id, first)
    assert controller.record["revision"] > head
    assert len(controller.store.history(session_id)) == 3


def test_failed_domain_preflight_preserves_active_workspace(review_window):
    import json
    import shutil
    import zipfile

    controller = review_window.sessions
    assert controller.new("Preserve me")
    original_id = controller.record["session_id"]
    original_tab = review_window.video_tracking_tab
    other = controller.store.create_session("Malformed imported domain")
    payload, directory, _ = controller.store.load_snapshot(original_id)

    def malformed_artifact(target):
        for source in directory.iterdir():
            if source.name not in {"manifest.json", "payload.json"}:
                if source.is_dir():
                    shutil.copytree(source, target / source.name)
                else:
                    shutil.copy2(source, target / source.name)
        manifest = {"schema": "cervical_imu_lab.session_result_graph.v1", "arrays": {},
                    "root": {"kind": "model", "type": "subprocess.Popen", "fields": {}}}
        with zipfile.ZipFile(target / payload["result_graph"], "w") as archive:
            archive.writestr("manifest.json", json.dumps(manifest))

    controller.store.save_snapshot(other["session_id"], payload, malformed_artifact)
    with pytest.raises(ValueError, match="allowlisted"):
        controller.open(other["session_id"])
    assert controller.record["session_id"] == original_id
    assert review_window.video_tracking_tab is original_tab
