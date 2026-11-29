"""Verify assembled evidence byte-for-byte, without declaring legal clearance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from collect_third_party import digest


def checked(root, item):
    path = (root / item["path"]).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing or escaped delivery file: {item['path']}")
    if digest(path) != item["sha256"]:
        raise ValueError(f"Delivery hash changed: {item['path']}")
    return path


def verify(bundle, assembly, payload, output):
    bundle, assembly, payload, output = map(Path, (bundle, assembly, payload, output))
    if output.exists():
        raise ValueError("Use a new verification output")
    manifest = json.loads(assembly.read_text())
    expected = {item["path"] for item in manifest["files"]}
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    if expected != actual:
        raise ValueError(f"Delivery set differs: missing={expected - actual}; added={actual - expected}")
    for item in manifest["files"]:
        checked(bundle, item)
    native = json.loads(payload.read_text())["native_files"]
    for item in native:
        checked(bundle, item)
    review = bundle / "licensing/release-review"
    sources = json.loads((review / "sources/source-manifest.json").read_text())
    for filename, record in sources.items():
        checked(review / "sources", {"path": filename, "sha256": record["sha256"]})
    source_review = json.loads((review / "source-review/source-review.json").read_text())
    if {a["archive"] for a in source_review["archives"]} != set(sources):
        raise ValueError("Source review set differs from delivered sources")
    for archive in source_review["archives"]:
        if archive["sha256"] != sources[archive["archive"]]["sha256"]:
            raise ValueError("Source review refers to a different archive")
        for notice in archive["notices"]:
            checked(review / "source-review", notice)
    if not source_review["certifi_files"] or not all(x["identical"] for x in source_review["certifi_files"]):
        raise ValueError("Certifi covered-source correspondence not verified")
    modules = json.loads((review / "components/build-module-inventory.json").read_text())
    if modules["unresolved_entries"]:
        raise ValueError("Unresolved build module ownership")
    for component in modules["components"]:
        for notice in component["license_files"]:
            checked(review / "components", notice)
    result = {
        "status": "PASS - assembled file integrity and recorded source/notice coverage only",
        "release_clearance": "NOT ESTABLISHED",
        "files": len(actual),
        "native_files_unchanged": len(native),
        "source_archives": len(sources),
        "actual_build_components": len(modules["components"]),
        "source_notice_records": sum(len(a["notices"]) for a in source_review["archives"]),
        "component_notice_records": sum(len(c["license_files"]) for c in modules["components"]),
        "certifi_covered_files_identical": len(source_review["certifi_files"]),
        "assembly_manifest_sha256": digest(assembly),
        "payload_inventory_sha256": digest(payload),
        "limitations": [
            "Not a license compatibility opinion or redistribution entitlement",
            "Not exact compiled-feature proof or clean-machine qualification",
            "Neural tracking remains deferred",
        ],
    }
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "assembly", "payload", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    verify(args.bundle, args.assembly, args.payload, args.output)
