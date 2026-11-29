"""IMUlyzer Apache build: retain QtGui dependencies except the unused GPL keyboard.

Copyright 2026 Sergejs Burtovojs. SPDX-License-Identifier: Apache-2.0
This is build configuration, not a modification of the shipped Qt libraries.
"""
from pathlib import Path

from PyInstaller.utils.hooks.qt import add_qt6_dependencies

hiddenimports, binaries, datas = add_qt6_dependencies(__file__)
binaries = [item for item in binaries if Path(item[0]).name.lower() != "qtvirtualkeyboardplugin.dll"]
