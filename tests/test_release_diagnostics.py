import json
import os

import pytest

from cervical_imu_lab import release_diagnostics
from cervical_imu_lab.__main__ import main


def test_cli_dispatches_before_opening_an_adapter(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(release_diagnostics, "run", lambda path: seen.append(path) or 7)
    destination = tmp_path / "new-diagnostic"
    assert main(["--validate-release", str(destination)]) == 7
    assert seen == [destination]


def test_existing_evidence_is_preserved(tmp_path):
    with pytest.raises(ValueError, match="new output"):
        release_diagnostics.run(tmp_path)


def test_diagnostic_uses_explicit_roots_and_restores_environment(qapp, monkeypatch, tmp_path):
    from PySide6.QtWidgets import QApplication

    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    existing_windows = {id(w) for w in QApplication.topLevelWidgets() if isinstance(w, WorkbenchWindow)}
    previous = os.environ.get("CERVICAL_IMU_SESSION_ROOT")
    # DLL enumeration is exercised by the separate real-process validation.
    monkeypatch.setattr(
        release_diagnostics, "_loaded_modules", lambda: {"status": "test fixture", "files": []}
    )
    output = tmp_path / "diagnostic"
    assert release_diagnostics.run(output) == 0
    report = json.loads((output / "result.json").read_text())
    assert "NOT established" in report["status"]
    assert report["session_root"] == str(output / "sessions")
    assert report["settings_file"].replace("\\", "/") == (output / "appearance.ini").as_posix()
    assert report["qt_svg_rgba_sha256"] == "1f45e3d94e6547395368c434ef3ec40acc6cb35428204794811b266df7499171"
    assert (output / "workbench.png").is_file()
    assert (output / "matplotlib.png").is_file()
    assert os.environ.get("CERVICAL_IMU_SESSION_ROOT") == previous
    remaining = {id(w) for w in QApplication.topLevelWidgets() if isinstance(w, WorkbenchWindow)}
    assert remaining <= existing_windows


def test_help_check_accounts_for_startup_before_delayed_session_poll(qapp, monkeypatch, tmp_path):
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    original = WorkbenchWindow._show_about_licenses
    observed = []

    def open_and_poll(window):
        original(window)
        # A large recipient notice tree may allow this timer to become due.
        # Run it deterministically instead of depending on filesystem timing.
        before = window.sessions.dirty
        window.sessions.poll()
        observed.append((before, window.sessions.dirty))

    monkeypatch.setattr(WorkbenchWindow, '_show_about_licenses', open_and_poll)
    monkeypatch.setattr(
        release_diagnostics, '_loaded_modules', lambda: {'status': 'test fixture', 'files': []}
    )
    output = tmp_path / 'delayed-poll'
    assert release_diagnostics.run(output) == 0
    assert observed and all(before == after for before, after in observed)
    report = json.loads((output / 'result.json').read_text())
    assert report['session_unchanged_by_help']


def test_help_check_still_rejects_actual_session_change(qapp, monkeypatch, tmp_path):
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    original = WorkbenchWindow._show_about_licenses

    def open_and_mutate(window):
        original(window)
        window.hide_top_bar_action.toggle()

    monkeypatch.setattr(WorkbenchWindow, '_show_about_licenses', open_and_mutate)
    output = tmp_path / 'changed-session'
    with pytest.raises(RuntimeError, match='Opening licenses changed'):
        release_diagnostics.run(output)
    assert (output / 'failure.json').is_file()
    assert not (output / 'result.json').exists()
