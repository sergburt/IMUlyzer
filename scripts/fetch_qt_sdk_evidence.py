"""Retrieve official SDK build evidence, without installing or replacing any Qt DLL."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

from collect_third_party import digest
from release_source_cache import download

BASE = "https://download.qt.io/online/qtsdkrepository/windows_x86/desktop/qt6_6110/qt6_6110_msvc2022_64/"
PDF = "https://download.qt.io/online/qtsdkrepository/windows_x86/extensions/qtpdf/6110/msvc2022_64/"


def fetch(cache, output, payload):
    if output.exists():
        raise ValueError("Use a new extraction output")
    inventory = json.loads(payload.read_text())
    wanted = {
        PurePosixPath(r["path"]).name for r in inventory["native_files"] if r["path"].startswith("PySide6/")
    }
    targets = [
        ("qtbase", BASE + "qt.qt6.6110.win64_msvc2022_64/"),
        ("qtsvg", BASE + "qt.qt6.6110.win64_msvc2022_64/"),
        ("qtdeclarative", BASE + "qt.qt6.6110.win64_msvc2022_64/"),
        *[
            (n, BASE + f"qt.qt6.6110.addons.{n}.win64_msvc2022_64/")
            for n in ("qtmultimedia", "qtimageformats", "qtdatavis3d", "qtvirtualkeyboard")
        ],
        ("qtpdf", PDF + "extensions.qtpdf.6110.win64_msvc2022_64/"),
    ]
    report = {"status": "SDK evidence only; not application dependencies", "archives": []}
    output.mkdir(parents=True)
    for module, directory in targets:
        with urlopen(directory, timeout=30) as response:
            listing = response.read().decode("utf-8")
        names = [n for n in re.findall(r'href="([^"/]+\.7z)"', listing) if module + "-Windows-" in n]
        if len(names) != 1:
            raise ValueError(f"Ambiguous SDK archive: {module}: {names}")
        archive = download(
            cache, names[0], directory + names[0], role="official Qt SDK binary/build evidence"
        )
        listing = subprocess.run(["tar", "-tf", str(archive)], capture_output=True, text=True, check=True)
        selected = []
        for member in listing.stdout.splitlines():
            p = PurePosixPath(member)
            if p.is_absolute() or ".." in p.parts or ":" in member or "\\" in member:
                raise ValueError("Unsafe SDK archive member")
            if member.endswith("/"):
                continue
            if p.name in wanted or member.startswith("sbom/") or p.name.startswith("config_"):
                selected.append(member)
        target = output / module
        target.mkdir()
        subprocess.run(["tar", "-xf", str(archive), "-C", str(target), "--", *selected], check=True)
        files = []
        for name in selected:
            path = target / name
            if path.is_symlink() or not path.resolve().is_relative_to(target.resolve()) or not path.is_file():
                raise ValueError("SDK evidence is not a contained regular file")
            files.append({"path": path.relative_to(output).as_posix(), "sha256": digest(path)})
        report["archives"].append(
            {"module": module, "url": directory + names[0], "sha256": digest(archive), "files": files}
        )
        (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Retained {module}: {len(files)} selected SDK files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "output", "payload"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    fetch(args.cache, args.output, args.payload)
