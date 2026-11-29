from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QFileDialog, QMessageBox

from cervical_imu_lab.persistence.session_store import SessionStore
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.session_preferences import LIBRARY_ROOT_KEY, selected_session_root
from cervical_imu_lab.ui.workbench import WorkbenchWindow


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.delenv("CERVICAL_IMU_SESSION_ROOT", raising=False)
    settings = QSettings(str(tmp_path / "library-preference.ini"), QSettings.Format.IniFormat)
    settings.setValue(LIBRARY_ROOT_KEY, str(tmp_path / "old"))
    w = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path, interface_settings=settings,
                        restore_session=False)
    qtbot.addWidget(w)
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Discard)
    yield w
    w.sessions.dirty = False
    w.sessions._baseline = w.sessions.signature()
    w.close()


def test_select_library_preserves_old_sessions_and_remembers_on_startup(window, qtbot, tmp_path, monkeypatch):
    s = window.sessions
    assert s.new("Original", "imu")
    original = s.store
    session_id = s.record["session_id"]
    before = {str(p.relative_to(original.root)): p.read_bytes()
              for p in original.root.rglob("*") if p.is_file()}
    target = SessionStore(tmp_path / "other")
    target_record = target.create_session("Other library", "video")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(target.root))
    s.library_button.click()
    assert s.store.root == target.root
    assert s.record is None
    assert s.page.session_list.count() == 1
    assert s.page.session_list.item(0).data(256) == target_record["session_id"]
    assert str(target.root) in s.library_label.text()
    assert s.store.root == Path(selected_session_root(settings=window.interface_scale.settings))
    assert before == {str(p.relative_to(original.root)): p.read_bytes()
                      for p in original.root.rglob("*") if p.is_file()}
    cold_settings = QSettings(window.interface_scale.settings.fileName(), QSettings.Format.IniFormat)
    cold = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path, interface_settings=cold_settings,
                          restore_session=False)
    qtbot.addWidget(cold)
    assert cold.sessions.store.root == target.root
    cold.close()
    assert s.change_library(original.root)
    assert s.open(session_id)
    assert s.record["name"] == "Original"


def test_cancel_or_busy_keeps_active_library_and_settings(window, tmp_path, monkeypatch):
    s = window.sessions
    s.new("Keep", "imu")
    original = s.store
    record = dict(s.record)
    s.dirty = True
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Cancel)
    assert not s.change_library(tmp_path / "cancelled")
    assert s.store is original and s.record == record and s.dirty
    assert Path(selected_session_root(settings=window.interface_scale.settings)) == original.root
    monkeypatch.setattr(s, "busy", lambda: True)
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: None)
    assert not s.change_library(tmp_path / "busy")
    assert not (tmp_path / "busy").exists()
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Discard)


def test_invalid_destination_preserves_workspace(window, tmp_path):
    s = window.sessions
    s.new("Keep", "imu")
    original = s.store
    page = s.page
    bad = tmp_path / "not-a-folder"
    bad.write_text("untouched")
    with pytest.raises(OSError):
        s.change_library(bad)
    assert s.store is original and s.page is page
    assert bad.read_text() == "untouched"


def test_root_override_precedence(tmp_path, monkeypatch):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue(LIBRARY_ROOT_KEY, "preferred")
    monkeypatch.setenv("CERVICAL_IMU_SESSION_ROOT", "environment")
    assert selected_session_root("explicit", settings) == "explicit"
    assert selected_session_root(settings=settings) == "environment"
    monkeypatch.delenv("CERVICAL_IMU_SESSION_ROOT")
    assert selected_session_root(settings=settings) == "preferred"


def test_unsaved_unnamed_experiment_and_save_failure_block_switch(window, tmp_path, monkeypatch):
    s = window.sessions
    original = s.store
    s.dirty = True
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Cancel)
    assert not s.change_library(tmp_path / "cancel-unnamed")
    assert s.record is None and s.store is original and s.dirty
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(s, "save", lambda: False)
    assert not s.change_library(tmp_path / "failed-save")
    assert s.store is original and s.dirty


def test_cancel_folder_picker_has_no_side_effects(window, monkeypatch):
    original = window.sessions.store
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: "")
    assert not window.sessions.choose_library()
    assert window.sessions.store is original


def test_save_errors_deduplicate_and_success_clears_only_obsolete_notices(window, monkeypatch):
    s = window.sessions
    s.new("Save retry", "imu")
    revision = s.record["revision"]
    original_save = s.store.save_snapshot

    def failing(*_a, **_k):
        raise TypeError("enum not allowlisted: example.Type")

    monkeypatch.setattr(s.store, "save_snapshot", failing)
    s._save_completed()
    s._save_completed()
    assert len(s.warnings) == 1
    assert s.record["revision"] == revision and s.dirty
    s.warnings.append("Missing source video")
    monkeypatch.setattr(s.store, "save_snapshot", original_save)
    assert s.save()
    assert s.warnings == ["Missing source video"]
