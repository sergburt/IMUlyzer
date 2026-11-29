"""Keep session persistence in each test's disposable workspace."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def isolated_session_library(tmp_path, monkeypatch):
    monkeypatch.setenv("CERVICAL_IMU_SESSION_ROOT", str(tmp_path / "session-library"))
    monkeypatch.setenv("CERVICAL_IMU_PROCESSING_LOG_ROOT", str(tmp_path / "processing-logs"))
    monkeypatch.setenv("CERVICAL_IMU_TAPNEXT_CACHE_ROOT", str(tmp_path / "tapnext-pass-cache"))
    from PySide6.QtCore import QSettings

    from cervical_imu_lab.ui import workbench

    # UI tests must not inherit or modify the investigator's actual density.
    monkeypatch.setattr(workbench, "QSettings", lambda *args, **kwargs:
                        QSettings(str(tmp_path / "appearance.ini"), QSettings.Format.IniFormat))
