"""Preserve embedded-component evidence; marker searches are not legal clearance."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath

from collect_third_party import digest
from inspect_source_packages import archive_members
from verify_assembled_release import checked


def normalized_comments(text):
    return re.sub(r"\s+", " ", re.sub(r"(?m)^\s*(?://|\*)\s?", "", text))


def markers(text):
    head = normalized_comments(text[:6000])
    return [
        name
        for name, needle in (
            ("MPL-2.0 wording", "Mozilla Public License"),
            ("BSD-family wording", "Redistribution and use"),
            ("Apache-2.0 wording", "Apache License, Version 2.0"),
        )
        if needle in head
    ]


def preserve(output, group, member, data):
    checksum = hashlib.sha256(data).hexdigest()
    path = Path(group) / (checksum[:16] + "-" + PurePosixPath(member).name)
    target = output / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"archive_member": member, "path": path.as_posix(), "sha256": checksum}


def run(previous, current, delivery, output):
    previous, current, delivery, output = map(Path, (previous, current, delivery, output))
    if output.exists():
        raise ValueError("Preserve existing evidence; use a new output directory")
    vtk_name = "vtk-v9.6.1.tar.gz"
    xr_name = "OpenXR-SDK-release-1.1.45.tar.gz"
    sources = {}
    for root, name in ((previous, vtk_name), (current, xr_name)):
        manifest = json.loads((root / "sources/source-manifest.json").read_text())
        record = manifest[name]
        sources[name] = (checked(root / "sources", {"path": name, "sha256": record["sha256"]}), record)
    review_root = delivery / "final-source-review"
    review_path = review_root / "source-review.json"
    source_review = json.loads(review_path.read_text())
    output.mkdir(parents=True)
    report = {
        "status": "source and notice evidence; no release clearance or compiled-feature assertion",
        "input_source_review_sha256": digest(review_path),
        "eigen_files": [],
        "eigen_notices": [],
        "openxr_notices": [],
        "qt_pdf_notices": [],
    }
    for member, read in archive_members(sources[vtk_name][0]):
        if "/ThirdParty/eigen/vtkeigen/" not in member:
            continue
        data = read()
        text = data.decode("utf-8", errors="replace")
        row = {
            "archive_member": member,
            "sha256": hashlib.sha256(data).hexdigest(),
            "header_markers": markers(text),
            "lgpl_mentions": [
                line.strip()
                for line in text.splitlines()
                if re.search(r"LGPL|Lesser General Public|Library General Public", line, re.I)
            ],
        }
        report["eigen_files"].append(row)
        if PurePosixPath(member).name.startswith("COPYING") or member.endswith(
            ("BFloat16.h", "IncompleteLUT.h")
        ):
            report["eigen_notices"].append(preserve(output, "eigen", member, data))
    for member, read in archive_members(sources[xr_name][0]):
        path = PurePosixPath(member)
        if path.name in {"LICENSE", "COPYING.adoc"} or "LICENSES" in path.parts:
            report["openxr_notices"].append(preserve(output, "openxr", member, read()))
    qt = next(
        a for a in source_review["archives"] if a["archive"] == "qtwebengine-everywhere-src-6.11.0.tar.xz"
    )
    report["qt_source_archive_sha256"] = qt["sha256"]
    # A conservative source notice superset, not a list of proven compiled features.
    for item in qt["notices"]:
        if "/third_party/pdfium/" in item["archive_member"]:
            path = checked(review_root, item)
            report["qt_pdf_notices"].append(
                preserve(output, "qt-pdf", item["archive_member"], path.read_bytes())
            )
    report["eigen_marker_counts"] = dict(
        Counter(m for r in report["eigen_files"] for m in r["header_markers"])
    )
    report["eigen_without_header_marker"] = [
        r["archive_member"] for r in report["eigen_files"] if not r["header_markers"]
    ]
    report["sources"] = {name: record for name, (_, record) in sources.items()}
    (output / "sources").mkdir()
    # Existing delivery already contains the full VTK source; newly found OpenXR is additive.
    shutil.copy2(sources[xr_name][0], output / "sources" / xr_name)
    checked(output / "sources", {"path": xr_name, "sha256": sources[xr_name][1]["sha256"]})
    (output / "sources/source-manifest.json").write_text(
        json.dumps({xr_name: sources[xr_name][1]}, indent=2) + "\n", encoding="utf-8"
    )
    (output / "review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    files = [
        {"path": p.relative_to(output).as_posix(), "sha256": digest(p)}
        for p in sorted(output.rglob("*"))
        if p.is_file()
    ]
    (output / "manifest.json").write_text(json.dumps({"files": files}, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "eigen_files": len(report["eigen_files"]),
                "header_markers": report["eigen_marker_counts"],
                "without_marker": len(report["eigen_without_header_marker"]),
                "openxr_notices": len(report["openxr_notices"]),
                "qt_pdf_notices": len(report["qt_pdf_notices"]),
                "preserved_files": len(files),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "current", "delivery", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    run(args.previous, args.current, args.delivery, args.output)
