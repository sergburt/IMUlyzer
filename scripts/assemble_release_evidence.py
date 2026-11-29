"""Attach a verified, explicitly NOT-CLEARED evidence pack to a local audit build."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
import shutil
from pathlib import Path

from collect_third_party import APP_ROOT, NATIVE_SUFFIXES, digest, isolated_environment


def assemble(audit_root, bundle_root, evidence_root=None):
    audit_root, bundle_root = Path(audit_root).resolve(), Path(bundle_root).resolve()
    evidence_root = Path(evidence_root).resolve() if evidence_root else audit_root
    licensing = bundle_root / "licensing"
    if not (licensing / "dependency-inventory.json").is_file():
        raise ValueError("Bundle must already have its initial licensing inventory")
    target = licensing / "release-review"
    if target.exists():
        raise ValueError("Release-review output must be new; preserve existing evidence")
    source_root = evidence_root / "sources"
    sources = json.loads((source_root / "source-manifest.json").read_text(encoding="utf-8"))
    for filename, record in sources.items():
        if Path(filename).name != filename or digest(source_root / filename) != record["sha256"]:
            raise ValueError("Source name/hash validation failed")
    modules = audit_root / "final-build-module-audit"
    module_record = json.loads((modules / "build-module-inventory.json").read_text(encoding="utf-8"))
    source_review = evidence_root / "final-source-review"
    reviewed = json.loads((source_review / "source-review.json").read_text(encoding="utf-8"))
    if {row["archive"] for row in reviewed["archives"]} != set(sources):
        raise ValueError("Source-review archive set is stale")
    for root, records in (
        (modules, [item for component in module_record["components"] for item in component["license_files"]]),
        (source_review, [item for archive in reviewed["archives"] for item in archive["notices"]]),
    ):
        for item in records:
            path = (root / item["path"]).resolve()
            if not path.is_relative_to(root.resolve()) or digest(path) != item["sha256"]:
                raise ValueError("Notice path/hash validation failed")
    target.mkdir()
    (target / "sources").mkdir()
    for filename in ["source-manifest.json", *sources]:
        shutil.copy2(source_root / filename, target / "sources" / filename)
    shutil.copytree(modules, target / "components")
    shutil.copytree(source_review, target / "source-review")
    shutil.copytree(evidence_root / "legal-reference-cache", target / "legal-reference-cache")
    if (evidence_root / "non-neural-review").is_dir():
        shutil.copytree(evidence_root / "non-neural-review", target / "non-neural-review")
    for filename in (
        "THIRD_PARTY_SOURCES.md",
        "PACKAGE_LICENSE_AUDIT_2026-09-29.md",
        "OPTIONAL_TRACKERS_RELEASE_TODO.md",
        "LGPL_LIBRARY_REPLACEMENT.md",
        "NON_NEURAL_LICENSE_REVIEW_2026-09-30.md",
        "VTK_EMBEDDED_LICENSE_REVIEW_2026-09-30.md",
        "QT_PDF_NOTICE_REVIEW_2026-09-30.md",
        "QT_SDK_CORRESPONDENCE_2026-09-30.md",
        "GPU_RUNTIME_TERMS.md",
        "APACHE_FEASIBILITY_REVIEW_2026-09-30.md",
    ):
        shutil.copy2(APP_ROOT / "docs" / filename, target / filename)
    for filename in (
        "build_ffmpeg_lgpl.sh", "probe_release_video.py", "collect_third_party.py",
        "build_modified_qtsvg.ps1", "build_opencv_ipp_free_wheel.ps1",
        "build_opencv_relink_probe.ps1", "probe_qt_replacement.py", "probe_opencv_replacement.py",
        "cmake/FindFFMPEG.cmake", "cmake/qtsvg-replacement-marker.patch",
        "cmake/opencv-ipp-free-wheel-version.patch",
        "check_apache_payload.py", "pyinstaller_hooks/hook-PySide6.QtGui.py",
    ):
        destination = target / "build-recipes" / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(APP_ROOT / "scripts" / filename, destination)
    for filename, record in sources.items():
        if digest(target / "sources" / filename) != record["sha256"]:
            raise ValueError("Copied source archive failed checksum verification")
    lines = [
        "# Release review evidence — NOT CLEARED FOR PUBLIC DISTRIBUTION",
        "",
        "Application/worker code: Apache-2.0, Copyright 2026 Sergejs Burtovojs.",
        "Earlier GPL-choice discussions below are historical; third-party licences remain unchanged.",
        "This local audit pack is not a public release or a legal permission grant.",
        "Sources and notices are supplied for review; binary/source correspondence,",
        "modified-library tests and remaining redistribution decisions still need sign-off.",
        "",
        "- [Audit findings and remaining gates](PACKAGE_LICENSE_AUDIT_2026-09-29.md)",
        "- [Latest non-neural findings and remaining gates](NON_NEURAL_LICENSE_REVIEW_2026-09-30.md)",
        "- [Optional trackers: retained integrations and TODO](OPTIONAL_TRACKERS_RELEASE_TODO.md)",
        "- [Library replacement/relink instructions](LGPL_LIBRARY_REPLACEMENT.md)",
        "- [Source archive URL/hash manifest](sources/source-manifest.json)",
        "",
        "Certifi's exact unmodified covered source is in `sources/certifi-2026.2.25.tar.gz`.",
        "Full Qt/FFmpeg sources are in `sources/`; notices/attribution records are in `source-review/`.",
        "The source set is broader than the compiled feature set; do not imply every archive is linked.",
        "This software is based in part on the work of the FreeType Team.",
        "This software is based in part on the work of the Independent JPEG Group.",
        "",
        "## Actual build distributions",
        "",
    ]
    for component in module_record["components"]:
        lines.extend([f"### {component['name']} {component['version']}", ""])
        for item in component["license_files"]:
            lines.append(f"- [{Path(item['path']).name}](components/{item['path']})")
        if not component["license_files"]:
            lines.append("See versioned upstream evidence in the parent license pack (VQF).")
        lines.append("")
    (target / "README.md").write_text("\n".join(lines), encoding="utf-8")
    (target / "ASSEMBLY.json").write_text(
        json.dumps(
            {
                "release_status": "BLOCKED - evidence assembled, not cleared",
                "source_archives": len(sources),
                "build_distributions": len(module_record["components"]),
                "source_notices": sum(len(a["notices"]) for a in reviewed["archives"]),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    index = licensing / "THIRD_PARTY_NOTICES.md"
    index.write_text(
        index.read_text(encoding="utf-8") + "\n## Extended local release review\n\n"
        "[Exact sources, actual-build notices and remaining gates](release-review/README.md)\n",
        encoding="utf-8",
    )
    environment = {
        "scope": "build environment, not shipment",
        "isolated": isolated_environment(),
        "distributions": sorted(
            ({"name": dist.metadata["Name"], "version": dist.version} for dist in metadata.distributions()),
            key=lambda row: row["name"].lower(),
        ),
    }
    (audit_root / "build-environment.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )
    payload = [
        {
            "path": path.relative_to(bundle_root).as_posix(),
            "sha256": digest(path),
            "size": path.stat().st_size,
        }
        for path in sorted(bundle_root.rglob("*"))
        if path.is_file()
    ]
    (audit_root / "assembled-delivery-manifest.json").write_text(
        json.dumps(
            {
                "release_status": "BLOCKED - evidence assembled, not cleared",
                "files": payload,
                "native_file_count": sum(
                    Path(row["path"]).suffix.lower() in NATIVE_SUFFIXES for row in payload
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Assembled {len(sources)} verified source archives; public release remains BLOCKED.")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", required=True, type=Path)
    parser.add_argument("--bundle-root", required=True, type=Path)
    args = parser.parse_args()
    assemble(args.audit_root, args.bundle_root)
