"""Preserve Qt source notices and verify Certifi covered files against exact source.

Source archives remain in a separate, hash-manifested cache. Extracted evidence
is not a substitute for delivering the full source archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

from collect_third_party import digest, license_file


def archive_members(archive):
    """Read regular members in TAR or ZIP, without extracting archive paths."""
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as contents:
            for member in contents.infolist():
                if not member.is_dir():
                    yield member.filename, lambda m=member: contents.read(m)
    else:
        with tarfile.open(archive) as contents:
            for member in contents:
                if member.isfile():
                    yield member.name, lambda m=member: contents.extractfile(m).read()


def inspect(sources, output, certifi_package, reuse_review=None):
    sources, output = Path(sources), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be new/empty")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((sources / "source-manifest.json").read_text(encoding="utf-8"))
    report = {
        "status": "evidence only; binary/source correspondence requires separate verification",
        "archives": [],
        "certifi_files": [],
    }
    cached = {}
    if reuse_review is not None:
        reuse_review = Path(reuse_review).resolve()
        cache_record = json.loads((reuse_review / "source-review.json").read_text(encoding="utf-8"))
        cached = {entry["archive"]: entry for entry in cache_record["archives"]}
    for filename, expected in sorted(manifest.items()):
        archive = sources / filename
        if not archive.is_file() or digest(archive) != expected["sha256"]:
            raise ValueError(f"Source archive missing or altered: {filename}")
        entry = {"archive": filename, "sha256": expected["sha256"], "notices": []}
        # Certifi is always re-read, so installed-file comparisons cannot become stale.
        previous = cached.get(filename)
        if previous and previous["sha256"] == expected["sha256"] and not filename.startswith("certifi-"):
            for item in previous["notices"]:
                relative = Path(item["path"])
                source = (reuse_review / relative).resolve()
                target = (output / relative).resolve()
                if (
                    not source.is_relative_to(reuse_review)
                    or not target.is_relative_to(output.resolve())
                    or not source.is_file()
                    or digest(source) != item["sha256"]
                ):
                    raise ValueError("Reused notice path/hash validation failed")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                if digest(target) != item["sha256"]:
                    raise ValueError("Copied notice hash mismatch")
            report["archives"].append(previous)
            continue
        for member_name, read_member in archive_members(archive):
            path = PurePosixPath(member_name)
            if filename.startswith("certifi-") and len(path.parts) == 3 and path.parts[1] == "certifi":
                installed = Path(certifi_package) / path.name
                data = read_member()
                report["certifi_files"].append(
                    {
                        "file": path.name,
                        "source_sha256": hashlib.sha256(data).hexdigest(),
                        "installed_sha256": digest(installed) if installed.is_file() else None,
                        "identical": installed.is_file() and installed.read_bytes() == data,
                    }
                )
            is_notice = (
                "LICENSES" in path.parts
                or license_file(Path(path.name))
                or path.name == "qt_attribution.json"
            )
            if is_notice:
                data = read_member()
                checksum = hashlib.sha256(data).hexdigest()
                # Use only a basename, never trust archive paths for extraction.
                target = output / "source-notices" / filename / (checksum[:16] + "-" + path.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                entry["notices"].append(
                    {
                        "archive_member": member_name,
                        "path": target.relative_to(output).as_posix(),
                        "sha256": checksum,
                    }
                )
        report["archives"].append(entry)
    (output / "source-review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Inspected {len(report['archives'])} archives; Certifi comparisons: {report['certifi_files']}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--certifi-package", required=True, type=Path)
    parser.add_argument(
        "--reuse-review", type=Path, help="Reuse notices only for identical hash-checked archives"
    )
    args = parser.parse_args()
    inspect(args.sources, args.output, args.certifi_package, args.reuse_review)
