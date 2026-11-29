"""Keep the release identity consistent across code, packaging and Help."""

import tomllib
from pathlib import Path

import pytest

from cervical_imu_lab import __version__
from cervical_imu_lab.__main__ import main
from cervical_imu_lab.ui.about_licenses import AboutLicensesDialog


def test_project_metadata_matches_application_version():
    project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
    metadata = tomllib.loads(project_file.read_text(encoding="utf-8"))
    assert __version__ == "1.0.0"
    assert metadata["project"]["version"] == __version__


def test_version_command_exits_before_starting_application(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.strip() == __version__


def test_help_about_displays_application_version(qtbot, tmp_path):
    dialog = AboutLicensesDialog(root=tmp_path)
    qtbot.addWidget(dialog)
    assert dialog.tabs.widget(0).text().splitlines()[0] == f"IMUlyzer {__version__}"
