"""Test rebuilt QtSvg with copied release bindings, without opening any session.

This is a binding/DLL-level test, not a frozen-app or clean-machine test. The
copy receives matching pure-Python package loaders from the build environment;
every original DLL/PYD comes from the audited executable's directory.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def child(root, output):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    os.environ["QT_PLUGIN_PATH"] = str(root / "PySide6/plugins")
    sys.path.insert(0, str(root))
    handles = [os.add_dll_directory(str(root / name)) for name in ("PySide6", "shiboken6")]
    from PySide6.QtCore import QByteArray, qVersion
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    app = QGuiApplication(["IMUlyzer-license-replacement-test", "-platform", "offscreen"])
    svg = QSvgRenderer(
        QByteArray(
            b'<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">'
            b'<rect width="32" height="32" fill="#147d92"/></svg>'
        )
    )
    if not svg.isValid():
        raise RuntimeError("SVG not valid")
    canvas = QImage(32, 32, QImage.Format.Format_RGBA8888)
    canvas.fill(0)
    painter = QPainter(canvas)
    svg.render(painter)
    painter.end()
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    module = kernel.GetModuleHandleW("Qt6Svg.dll")
    path_buffer = ctypes.create_unicode_buffer(32768)
    if not module or not kernel.GetModuleFileNameW(module, path_buffer, len(path_buffer)):
        raise RuntimeError("Cannot identify loaded QtSvg")
    loaded = Path(path_buffer.value).resolve()
    expected = (root / "PySide6/Qt6Svg.dll").resolve()
    if loaded != expected:
        raise RuntimeError(f"Wrong QtSvg loaded: {loaded}")
    library = ctypes.CDLL(str(loaded))
    try:
        marker = library.imulyzer_license_replacement_probe
    except AttributeError:
        value = None
    else:
        marker.restype = ctypes.c_char_p
        value = marker().decode("ascii")
    report = {
        "qt_version": qVersion(),
        "loaded_dll": str(loaded),
        "loaded_sha256": checksum(loaded),
        "replacement_marker": value,
        "rendered_rgba_sha256": hashlib.sha256(bytes(canvas.constBits())).hexdigest(),
        "center_color": canvas.pixelColor(16, 16).name(),
        "scope": (
            "copied release native DLLs/PYDs with matching Python package loaders; "
            "not a frozen-app test"
        ),
    }
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    app.quit()
    del handles


def run(bundle, packages, replacement, output):
    if output.exists():
        raise ValueError("Use a new output directory")
    output.mkdir(parents=True)
    reports = []
    for variant in ("original", "modified"):
        root = output / variant
        for name in ("PySide6", "shiboken6"):
            shutil.copytree(bundle / name, root / name)
            for source in (packages / name).rglob("*.py"):
                target = root / name / source.relative_to(packages / name)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
        if variant == "modified":
            shutil.copy2(replacement, root / "PySide6/Qt6Svg.dll")
        destination = output / (variant + ".json")
        subprocess.run(
            [
                sys.executable,
                "-I",
                __file__,
                "--child",
                str(root.resolve()),
                "--output",
                str(destination.resolve()),
            ],
            check=True,
            timeout=60,
        )
        reports.append(json.loads(destination.read_text()))
    original, modified = reports
    if (
        original["replacement_marker"] is not None
        or modified["replacement_marker"] != "IMUlyzer modified QtSvg 6.11.0 replacement test"
    ):
        raise ValueError("Replacement marker did not distinguish the libraries")
    if original["loaded_sha256"] == modified["loaded_sha256"]:
        raise ValueError("Expected a changed library")
    if original["rendered_rgba_sha256"] != modified["rendered_rgba_sha256"]:
        raise ValueError("Rendering changed")
    result = {"status": "PASS", "scope": modified["scope"], "original": original, "modified": modified}
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--packages", type=Path)
    parser.add_argument("--replacement", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.child:
        child(args.child, args.output)
    else:
        if not all((args.bundle, args.packages, args.replacement)):
            parser.error("--bundle, --packages and --replacement are required")
        run(args.bundle, args.packages, args.replacement, args.output)
