"""Read-only diagnostic: test the optional QtDataVisualization import boundary.

Run with the isolated non-neural build Python, once normally and once with
--block-dataviz. This simulates Python module absence, not native plugin removal,
and does not prove the complete GUI works without these components.
"""

from __future__ import annotations

import argparse
import importlib.abc
import json
import os
import sys


class BlockDataVisualization(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"qtpy.QtDataVisualization", "PySide6.QtDataVisualization"}:
            raise ModuleNotFoundError(f"Audit simulates absent optional module: {fullname}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-dataviz", action="store_true")
    args = parser.parse_args()
    os.environ["QT_API"] = "pyside6"
    if args.block_dataviz:
        sys.meta_path.insert(0, BlockDataVisualization())
    import pyvistaqt
    from PySide6 import QtCore, QtGui, QtWidgets

    print(
        json.dumps(
            {
                "simulated_dataviz_absence": args.block_dataviz,
                "pyvistaqt_version": pyvistaqt.__version__,
                "QtInteractor_available": hasattr(pyvistaqt, "QtInteractor"),
                "qt_core_gui_widgets_available": all((QtCore, QtGui, QtWidgets)),
                "dataviz_loaded": "PySide6.QtDataVisualization" in sys.modules,
                "qtpy_dataviz_loaded": "qtpy.QtDataVisualization" in sys.modules,
                "scope": "Import-only diagnostic, not rendered 3D, native plugin removal "
                "or release qualification",
            }
        )
    )


if __name__ == "__main__":
    main()
