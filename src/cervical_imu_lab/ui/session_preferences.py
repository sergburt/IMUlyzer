"""Machine-local library preference shared by normal and recovery startup."""

import os

from PySide6.QtCore import QSettings

LIBRARY_ROOT_KEY = "sessions/library_root"


def selected_session_root(explicit=None, settings=None):
    override = explicit or os.environ.get("CERVICAL_IMU_SESSION_ROOT")
    if override:
        return override
    if settings is None:
        settings = QSettings("Cervical IMU Research", "Cervical IMU Lab")
    return settings.value(LIBRARY_ROOT_KEY, "", type=str) or None
