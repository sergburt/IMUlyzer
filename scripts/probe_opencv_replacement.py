"""Compare original and relinked video plugins in isolated copies of release cv2.

This exercises decoding, not encoding, the frozen application, or neural tracking.
NumPy and the Python package loader come from the audited build environment.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

PLUGIN = "opencv_videoio_ffmpeg4140_64.dll"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def child(root, videos, output):
    sys.path.insert(0, str(root))
    handles = [os.add_dll_directory(str(root / "cv2"))]
    os.environ["OPENCV_VIDEOIO_PLUGIN_PATH"] = str(root / "cv2")
    import cv2

    results = []
    for video in sorted(videos.glob("*.MOV")):
        capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
        if not capture.isOpened() or capture.getBackendName() != "FFMPEG":
            raise RuntimeError(f"FFmpeg could not open {video.name}")
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = {round(i * (count - 1) / 6) for i in range(7)}
        samples = []
        decoded = 0
        pixels = hashlib.sha256()
        timestamps = hashlib.sha256()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame_bytes = frame.tobytes()
            time_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            pixels.update(struct.pack("<4I", decoded, *frame.shape))
            pixels.update(frame_bytes)
            timestamps.update(struct.pack("<Id", decoded, time_ms))
            if decoded in indices:
                samples.append(
                    {
                        "frame": decoded,
                        "shape": list(frame.shape),
                        "bgr_sha256": hashlib.sha256(frame_bytes).hexdigest(),
                        "time_ms": time_ms,
                    }
                )
            decoded += 1
        capture.release()
        if decoded != count or len(samples) != len(indices):
            raise RuntimeError(f"Incomplete decode: {video.name}: {decoded}/{count}")
        results.append(
            {
                "file": video.name,
                "source_sha256": digest(video),
                "decoded_frames": decoded,
                "all_frames_bgr_sha256": pixels.hexdigest(),
                "all_timestamps_sha256": timestamps.hexdigest(),
                "samples": samples,
            }
        )
    if not results:
        raise ValueError("No MOV recordings found")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
    module = kernel.GetModuleHandleW(PLUGIN)
    buffer = ctypes.create_unicode_buffer(32768)
    if not module or not kernel.GetModuleFileNameW(module, buffer, len(buffer)):
        raise RuntimeError("Cannot identify the loaded FFmpeg plugin")
    loaded = Path(buffer.value).resolve()
    if loaded != (root / "cv2" / PLUGIN).resolve():
        raise RuntimeError(f"Unexpected plugin loaded: {loaded}")
    cv_module = kernel.GetModuleHandleW("cv2.pyd")
    if not cv_module or not kernel.GetModuleFileNameW(cv_module, buffer, len(buffer)):
        raise RuntimeError("Cannot identify loaded cv2 native module")
    loaded_cv2 = Path(buffer.value).resolve()
    if loaded_cv2 != (root / "cv2/cv2.pyd").resolve():
        raise RuntimeError(f"Unexpected cv2 native module loaded: {loaded_cv2}")
    output.write_text(
        json.dumps(
            {
                "loaded_plugin": str(loaded),
                "sha256": digest(loaded),
                "cv2_version": cv2.__version__,
                "cv2_pyd_sha256": digest(root / "cv2/cv2.pyd"),
                "loaded_cv2": str(loaded_cv2),
                "ipp_version": cv2.ipp.getIppVersion(),
                "ipp_enabled": cv2.ipp.useIPP(),
                "videos": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    del handles


def run(bundle, packages, replacement, dependencies, videos, output, replacement_cv2=None):
    if output.exists():
        raise ValueError("Use a new output directory")
    output.mkdir(parents=True)
    reports = []
    for variant in ("original", "relinked"):
        root = output / variant
        shutil.copytree(packages / "cv2", root / "cv2")
        # Assert that the environment's cv2 and plugin match the actual release.
        for name in ("cv2.pyd", PLUGIN):
            if digest(root / "cv2" / name) != digest(bundle / "cv2" / name):
                raise ValueError(f"Build environment/release mismatch: {name}")
        if variant == "relinked":
            shutil.copy2(replacement, root / "cv2" / PLUGIN)
            if replacement_cv2:
                shutil.copy2(replacement_cv2, root / "cv2/cv2.pyd")
            for dependency in dependencies:
                shutil.copy2(dependency, root / "cv2" / dependency.name)
        destination = output / (variant + ".json")
        subprocess.run(
            [
                sys.executable,
                "-I",
                __file__,
                "--child",
                str(root.resolve()),
                "--videos",
                str(videos.resolve()),
                "--output",
                str(destination.resolve()),
            ],
            check=True,
            timeout=900,
        )
        reports.append(json.loads(destination.read_text()))
    original, relinked = reports
    if (original["sha256"] == relinked["sha256"]
            and original["cv2_pyd_sha256"] == relinked["cv2_pyd_sha256"]):
        raise ValueError("Neither native module was replaced")
    identical = original["videos"] == relinked["videos"]
    result = {
        "replacement_load_status": "PASS",
        "full_decode_identical": identical,
        "scope": (
            "copied package with recorded cv2/plugin identities; "
            "all decoded BGR bytes and timestamps hashed; "
            "not frozen-app/encoding/tracker qualification"
        ),
        "dependency_hashes": {path.name: digest(path) for path in dependencies},
        "original": original,
        "relinked": relinked,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {key: result[key] for key in ("replacement_load_status", "full_decode_identical", "scope")},
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--packages", type=Path)
    parser.add_argument("--replacement", type=Path)
    parser.add_argument("--replacement-cv2", type=Path)
    parser.add_argument("--dependency", type=Path, action="append", default=[])
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.child:
        child(args.child, args.videos, args.output)
    elif all((args.bundle, args.packages, args.replacement)):
        run(
            args.bundle,
            args.packages,
            args.replacement,
            args.dependency,
            args.videos,
            args.output,
            args.replacement_cv2,
        )
    else:
        parser.error("--bundle, --packages and --replacement are required")
