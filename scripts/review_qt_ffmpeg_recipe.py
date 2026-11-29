"""Verify Qt's published FFmpeg source identity and configuration against DLLs.

This checks the vendor recipe and runtime declarations, not a bit-identical build
or modified-library replacement. The provisioning scripts are retained, not run.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shlex
import tarfile
from pathlib import Path

from collect_third_party import digest
from review_non_neural_release import checked_path


def run(previous, sources, output):
    if output.exists():
        raise ValueError("Output must be new")
    manifest = json.loads((previous / "sources/source-manifest.json").read_text())
    name = "qt5-v6.11.0-build-scripts.tar.gz"
    archive_path = checked_path(previous / "sources", name, manifest[name]["sha256"])
    prefix = "qt5-6.11.0/coin/provisioning/common/"
    retained = {}
    with tarfile.open(archive_path) as archive:
        for relative in (
            "windows/install-ffmpeg.ps1",
            "windows/helpers.ps1",
            "windows/zlib-helpers.ps1",
            "shared/ffmpeg_config_options.txt",
        ):
            retained[relative] = archive.extractfile(prefix + relative).read()
    recipe = retained["windows/install-ffmpeg.ps1"].decode()
    version = re.search(r'\$version="([^"]+)"', recipe)[1]
    expected_sha1 = re.search(r'\$sha1="([0-9a-f]+)"', recipe)[1]
    source = sources / "ffmpeg-qt-n7.1.3.tar.gz"
    with source.open("rb") as stream:
        actual_sha1 = hashlib.file_digest(stream, "sha1").hexdigest()
    if actual_sha1 != expected_sha1:
        raise ValueError("Source archive differs from Qt's published checksum")
    default = shlex.split(retained["shared/ffmpeg_config_options.txt"].decode())
    expected = [
        "--prefix=/c/FFmpeg-n7.1.3/build/msvc/installed",
        *default,
        "--enable-zlib",
        "--extra-cflags=-IC:/zlib-1.3.1/build/amd64",
        "--extra-ldflags=-LIBPATH:C:/zlib-1.3.1/build/amd64",
        "--toolchain=msvc",
        "--enable-shared",
        "--disable-static",
    ]
    baseline = json.loads((previous / "qt-ffmpeg-probe.json").read_text())
    root = previous / "bundle-final/dist/CervicalIMULab/PySide6"
    handle = os.add_dll_directory(str(root.resolve()))
    results = []
    for item in baseline:
        path = checked_path(root, item["file"], item["sha256"])
        library = ctypes.CDLL(str(path))
        name = item["file"].split("-")[0]
        configuration = getattr(library, name + "_configuration")
        configuration.restype = ctypes.c_char_p
        license_text = getattr(library, name + "_license")
        license_text.restype = ctypes.c_char_p
        actual = configuration().decode()
        if shlex.split(actual) != expected:
            raise ValueError(f"Vendor build options mismatch for {path.name}")
        if license_text().decode() != "LGPL version 2.1 or later":
            raise ValueError(f"Unexpected runtime license for {path.name}")
        results.append(
            {
                "file": path.name,
                "sha256": digest(path),
                "configuration": actual,
                "license": license_text().decode(),
                "recipe_options_match": True,
            }
        )
    output.mkdir(parents=True)
    records = []
    for name, data in retained.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        records.append(
            {"path": name, "source_member": prefix + name, "sha256": hashlib.sha256(data).hexdigest()}
        )
    report = {
        "status": "published source identity and declared build configuration verified",
        "scope": "vendor-recipe correspondence; not bit-identical rebuild or final-app qualification",
        "version": version,
        "qt_published_sha1": expected_sha1,
        "source_sha256": digest(source),
        "recipe_archive_sha256": digest(archive_path),
        "recipes": records,
        "libraries": results,
        "zlib_source_archive": "zlib-1.3.1.tar.gz",
        "zlib_source_sha256": manifest["zlib-1.3.1.tar.gz"]["sha256"],
    }
    checked_path(previous / "sources", "zlib-1.3.1.tar.gz", report["zlib_source_sha256"])
    (output / "review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({"status": report["status"], "libraries": len(results), "source_sha256": digest(source)})
    )
    del handle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.sources, args.output)
