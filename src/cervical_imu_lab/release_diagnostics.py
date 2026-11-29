"""Opt-in isolated release diagnostics; never opens investigator data or settings.

Functional smoke evidence is not legal clearance, clean-machine qualification,
or scientific reproduction. No neural backend is run by this diagnostic.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _loaded_modules():
    if sys.platform != "win32":
        return {"status": "not Windows", "files": []}
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.EnumProcessModules.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    capacity = 1024
    while True:
        modules = (ctypes.c_void_p * capacity)()
        needed = ctypes.c_ulong()
        if not psapi.EnumProcessModules(
            kernel.GetCurrentProcess(), modules, ctypes.sizeof(modules), ctypes.byref(needed)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        if needed.value <= ctypes.sizeof(modules):
            break
        capacity = needed.value // ctypes.sizeof(ctypes.c_void_p) + 64
    files = []
    for module in modules[: needed.value // ctypes.sizeof(ctypes.c_void_p)]:
        buffer = ctypes.create_unicode_buffer(32768)
        if not kernel.GetModuleFileNameW(module, buffer, len(buffer)):
            raise ctypes.WinError(ctypes.get_last_error())
        path = Path(buffer.value).resolve()
        files.append({"path": str(path), "sha256": _hash(path)})
    return {"status": "enumerated", "files": files}


def run(output):
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("Release validation requires a new output directory")
    output.mkdir(parents=True)
    # Explicit per-process application roots; no HOME/USERPROFILE redirection.
    previous = {}
    for name, folder in (
        ("CERVICAL_IMU_SESSION_ROOT", "sessions"),
        ("CERVICAL_IMU_PROCESSING_LOG_ROOT", "processing-logs"),
        ("CERVICAL_IMU_TAPNEXT_CACHE_ROOT", "unused-neural-cache"),
        ("MPLCONFIGDIR", "matplotlib-cache"),
    ):
        previous[name] = os.environ.get(name)
        os.environ[name] = str(output / folder)
    window = None
    try:
        import cv2
        import numpy as np
        from matplotlib import font_manager
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from PySide6.QtCore import QByteArray, QCoreApplication, QEvent, QSettings, qVersion
        from PySide6.QtGui import QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer
        from PySide6.QtWidgets import QApplication

        from cervical_imu_lab.services import DemoWorkbenchAdapter
        from cervical_imu_lab.ui.workbench import WorkbenchWindow

        app = QApplication.instance() or QApplication(["IMUlyzer-release-validation"])
        settings = QSettings(str(output / "appearance.ini"), QSettings.Format.IniFormat)
        window = WorkbenchWindow(
            adapter=DemoWorkbenchAdapter(),
            repo_root=output / "demo-repository",
            interface_settings=settings,
            session_root=output / "sessions",
            restore_session=False,
        )
        window.show_for_startup()
        for _ in range(16):
            app.processEvents()
        if not window.is_initialized:
            raise RuntimeError("Workbench did not initialize")
        # Account for startup layout/calibration changes before measuring Help.
        # Otherwise the 1.5 s session poll can first run while a large notice
        # tree opens, incorrectly attributing existing startup dirtiness to Help.
        # Do not reset the session baseline or suppress its normal dirty tracking.
        window.sessions.poll()
        app.processEvents()
        signature = window.sessions.signature()
        dirty = window.sessions.dirty
        window._show_about_licenses()
        app.processEvents()
        about = window._about_licenses_dialog
        if not about.isVisible():
            raise RuntimeError("Licenses dialog did not open")
        notice_count = len(about.paths)
        about.close()
        if window.sessions.signature() != signature or window.sessions.dirty != dirty:
            raise RuntimeError("Opening licenses changed the validation session")
        if not window.grab().save(str(output / "workbench.png")):
            raise RuntimeError("Could not save workbench rendering")

        svg = QSvgRenderer(
            QByteArray(
                b'<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">'
                b'<rect width="32" height="32" fill="#147d92"/></svg>'
            )
        )
        if not svg.isValid():
            raise RuntimeError("QtSvg failed to parse the probe")
        canvas = QImage(32, 32, QImage.Format.Format_RGBA8888)
        canvas.fill(0)
        painter = QPainter(canvas)
        svg.render(painter)
        painter.end()
        svg_hash = hashlib.sha256(bytes(canvas.constBits())).hexdigest()
        if canvas.pixelColor(16, 16).name() != "#147d92":
            raise RuntimeError("QtSvg rendering mismatch")
        marker = None
        if sys.platform == "win32":
            library = ctypes.CDLL("Qt6Svg.dll")
            if hasattr(library, "imulyzer_license_replacement_probe"):
                function = library.imulyzer_license_replacement_probe
                function.restype = ctypes.c_char_p
                marker = function().decode()

        figure = Figure(figsize=(3, 2), dpi=100)
        plot = figure.subplots()
        plot.plot([0, 1, 2], [0, 1, 0])
        plot.set_title("Package validation fixture")
        FigureCanvasAgg(figure).print_png(str(output / "matplotlib.png"))
        # Exercise both PDF libraries and the native rasterizer inside the executable.
        from importlib.metadata import version
        from pypdf import PdfReader, PdfWriter
        from pypdfium2 import PdfDocument

        pdf = output / "matplotlib.pdf"
        figure.savefig(pdf)
        vector = output / "matplotlib.svg"
        figure.savefig(vector)
        if not QSvgRenderer(str(vector)).isValid():
            raise RuntimeError("Could not reopen the Matplotlib SVG")
        with PdfWriter() as writer:
            writer.append(PdfReader(pdf))
            writer.write(output / "roundtrip.pdf")
        with PdfDocument(output / "roundtrip.pdf") as doc:
            if len(doc) != 1:
                raise RuntimeError("Expected one PDF diagnostic page")
            page = doc[0]
            bitmap = page.render(scale=1)
            rendered = bitmap.to_pil().convert("L")
            if rendered.size != (216, 144) or rendered.getextrema()[0] >= 128:
                raise RuntimeError("PDF round trip failed to render the plotted page")
            bitmap.close()
            page.close()
        font = Path(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans")))
        pixels = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
        resized = cv2.resize(pixels, (8, 8), interpolation=cv2.INTER_AREA)
        apache_smoke = None
        if getattr(sys, "frozen", False) or "__compiled__" in globals():
            from cervical_imu_lab.apache_release_smoke import run as apache_checks

            apache_smoke = apache_checks(output)
        modules = _loaded_modules()
        if apache_smoke is not None and any(
            token in Path(item["path"]).name.lower()
            for item in modules["files"]
            for token in (
                "qtdatavisualization", "qt6datavisualization", "qtvirtualkeyboard", "qt6virtualkeyboard",
            )
        ):
            raise RuntimeError("Excluded GPL-only Qt library loaded during diagnostic")
        report = {
            "status": "functional smoke PASS; release clearance NOT established",
            "scope": "isolated demo startup, Help notices, SVG/Matplotlib rendering and OpenCV resize",
            "not_tested": ["article reproduction", "clean machine", "neural runtimes", "all app operations"],
            "frozen": bool(getattr(sys, "frozen", False) or "__compiled__" in globals()),
            "python": sys.version,
            "qt": qVersion(),
            "opencv": cv2.__version__,
            "pdf_probe": {"pypdf": version("pypdf"), "pypdfium2": version("pypdfium2"),
                          "rendered_pixels": list(rendered.size)},
            "ipp_enabled": cv2.ipp.useIPP(),
            "ipp_version": cv2.ipp.getIppVersion(),
            "settings_file": settings.fileName(),
            "session_root": str(output / "sessions"),
            "license_files_indexed": notice_count,
            "session_unchanged_by_help": True,
            "session_dirty_before_help": dirty,
            "qt_svg_rgba_sha256": svg_hash,
            "qt_svg_replacement_marker": marker,
            "matplotlib_font": {"path": str(font), "sha256": _hash(font)},
            "opencv_resize_sha256": hashlib.sha256(resized.tobytes()).hexdigest(),
            "loaded_modules": modules,
            "apache_build_smoke": apache_smoke,
        }
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(report["status"])
        return 0
    except Exception as exc:
        (output / "failure.json").write_text(
            json.dumps({"error": type(exc).__name__, "message": str(exc)}, indent=2), encoding="utf-8"
        )
        raise
    finally:
        if window is not None:
            window.close()
            # close() hides the window but leaves application-wide event filters
            # alive. Destroy the isolated workbench before returning to a caller.
            window.deleteLater()
            QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
