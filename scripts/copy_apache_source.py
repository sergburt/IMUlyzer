"""Copy an allowlisted application source tree, never research data or runtimes."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

TOP = (
    "LICENSE",
    "NOTICE",
    "LICENSE_SCOPE.md",
    "README.md",
    "pyproject.toml",
    ".gitignore",
    "requirements-lock.txt",
    "CervicalIMULab.py",
    "build_windows.ps1",
    "build_windows_bundle.ps1",
    "install.ps1",
    "run_app.cmd",
    "run_app.ps1",
    "run_tests.ps1",
)
FOLDERS = {
    "src": {".py", ".svg"},
    "tests": {".py"},
    "scripts": {".py", ".ps1", ".sh", ".patch", ".cmake"},
    "tools": {".py"},
    "config": {".json"},
}
DOCS = (
    "USER_GUIDE.md",
    "THIRD_PARTY_SOURCES.md",
    "LGPL_LIBRARY_REPLACEMENT.md",
    "OPTIONAL_TRACKERS_RELEASE_TODO.md",
    "CLEAN_WINDOWS_QUALIFICATION.md",
    "GPU_RUNTIME_TERMS.md",
    "APACHE_RELEASE_FINALIZATION_2026-09-30.md",
    "APACHE_FEASIBILITY_REVIEW_2026-09-30.md",
    "APACHE_COMPONENT_MATRIX_2026-09-30.md",
    "APACHE_FEASIBILITY_EVIDENCE_2026-09-30.json",
    "NON_NEURAL_LICENSE_REVIEW_2026-09-30.md",
    "NEURAL_LICENSE_REVIEW_2026-09-30.md",
    "PACKAGE_LICENSE_AUDIT_2026-09-29.md",
    "QT_SDK_CORRESPONDENCE_2026-09-30.md",
    "QT_PDF_NOTICE_REVIEW_2026-09-30.md",
    "VTK_EMBEDDED_LICENSE_REVIEW_2026-09-30.md",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if (destination.exists() and (not destination.is_dir() or any(destination.iterdir()))) or (
        destination.is_relative_to(source) or source.is_relative_to(destination)
    ):
        raise ValueError("Use a new, separate destination; never overwrite a checkout")
    paths = [source / name for name in TOP] + [source / "docs" / name for name in DOCS]
    for folder, extensions in FOLDERS.items():
        paths.extend(
            p
            for p in (source / folder).rglob("*")
            if p.is_file() and p.suffix.lower() in extensions and "__pycache__" not in p.parts
        )
    paths.extend(p for p in (source / "docs/third_party_evidence").rglob("*") if p.is_file())
    for path in paths:
        if not path.is_file() or not path.resolve().is_relative_to(source) or path.is_symlink():
            raise ValueError(f"Missing or unsafe allowlisted source: {path}")
    if shutil.disk_usage(destination.parent).free < sum(p.stat().st_size for p in paths) + 1_000_000_000:
        raise ValueError("Insufficient space while preserving a 1 GB reserve")
    destination.mkdir(exist_ok=True)
    records = []
    for path in sorted(paths):
        relative = path.relative_to(source)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = sha(path)
        shutil.copy2(path, target)
        if sha(target) != before or sha(path) != before:
            raise ValueError(f"Source changed while copying: {relative}")
        records.append({"path": relative.as_posix(), "sha256": before, "size": target.stat().st_size})
    manifest = {
        "status": "Source snapshot only; not a ready-to-run or cleared public release",
        "application_license": "Apache-2.0",
        "release_cleared": False,
        "excluded": [
            "research datasets",
            "sessions",
            "tracking results",
            "runtime binaries",
            "model weights",
            "source archives",
            "git history",
            "private artifacts",
        ],
        "note": "config/trials.json contains the existing corpus manifest, not its datasets",
        "files": records,
    }
    (destination / "SOURCE_COPY_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "destination": str(destination),
                "copied_files": len(records),
                "bytes": sum(r["size"] for r in records),
                "release_cleared": False,
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    copy(args.source, args.destination)
