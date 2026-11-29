"""Packaging-only isolation for the light portable; not loaded by the source app."""
import os
import sys
from pathlib import Path

from PySide6.QtCore import QSettings

root = Path(sys.executable).resolve().parent.parent
# Both the launcher and direct app executable must stay away from the host corpus,
# session library, registry preferences and independently installed neural runtimes.
os.chdir(root)
os.environ['CERVICAL_IMU_SESSION_ROOT'] = str(root / 'Sessions Library')
os.environ['CERVICAL_IMU_NEURAL_RUNTIME_ROOT'] = str(root / 'no-neural-runtime')
os.environ['CERVICAL_IMU_PROCESSING_LOG_ROOT'] = str(root / 'user-data' / 'processing-logs')
os.environ.pop('CERVICAL_IMU_PROCESSING_LOG_DIR', None)
os.environ['CERVICAL_IMU_TAPNEXT_CACHE_ROOT'] = str(root / 'user-data' / 'unused-neural-cache')
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
    QSettings.setPath(QSettings.Format.IniFormat, scope, str(root / 'user-data' / 'settings'))
