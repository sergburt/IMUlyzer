"""Isolated synthetic rendering checks for the Apache Qt exclusion build.

Copyright 2026 Sergejs Burtovojs. SPDX-License-Identifier: Apache-2.0
"""
from __future__ import annotations

import io
import sys


def run(output):
    import av
    import numpy as np
    import pyvista as pv
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLineEdit, QVBoxLayout, QWidget
    from pyvistaqt import QtInteractor

    forbidden = [name for name in sys.modules if "qtdatavisualization" in name.lower()]
    if forbidden:
        raise RuntimeError(f"Excluded Qt module imported: {forbidden}")
    parent = QWidget()
    parent.resize(480, 400)
    layout = QVBoxLayout(parent)
    entry = QLineEdit(parent)
    layout.addWidget(entry)
    plotter = QtInteractor(parent)
    layout.addWidget(plotter)
    try:
        parent.show()
        plotter.set_background("white")
        plotter.add_mesh(pv.Sphere(), color="teal")
        plotter.reset_camera()
        for _ in range(8):
            QApplication.processEvents()
        plotter.render()
        pixels = plotter.screenshot(str(output / "apache-3d.png"), return_img=True)
        if np.ptp(pixels.astype(np.int16)) < 10:
            raise RuntimeError("3D render appears blank")
        entry.setFocus()
        QTest.keyClicks(entry, "IMUlyzer 123")
        if entry.text() != "IMUlyzer 123":
            raise RuntimeError("Physical-keyboard text input failed")
        # The reviewed FFmpeg build is intentionally decode-only. A raw RGB
        # fixture exercises demux/decode/conversion without adding an encoder.
        video = io.BytesIO(b"".join(bytes([index * 60]) * (32 * 32 * 3) for index in range(3)))
        with av.open(video, format="rawvideo", options={
            "video_size": "32x32", "pixel_format": "rgb24", "framerate": "25",
        }) as container:
            decoded = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
        if len(decoded) != 3 or any(not np.all(frame == i * 60) for i, frame in enumerate(decoded)):
            raise RuntimeError("Synthetic raw video decode failed")
        return {"vtk_qt_render": "PASS", "keyboard": "PASS", "video_decode": "PASS",
                "excluded_python_modules_loaded": forbidden,
                "scope": "Synthetic fixtures; not saved-session or article reproduction"}
    finally:
        plotter.close()
        parent.close()
        parent.deleteLater()
        QApplication.processEvents()
