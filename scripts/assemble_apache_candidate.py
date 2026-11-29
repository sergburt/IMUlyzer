"""Assemble new Apache candidate evidence only after comparing native identities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from assemble_release_evidence import assemble
from audit_pyinstaller_modules import audit
from check_apache_payload import check, forbidden
from collect_third_party import NATIVE_SUFFIXES, digest


def run(previous, build):
    previous, build = Path(previous).resolve(), Path(build).resolve()
    bundle = build / "dist/CervicalIMULab"
    analysis = build / "build/CervicalIMULab/Analysis-00.toc"
    check(bundle, analysis)
    baseline = json.loads((previous / "assembled-delivery-manifest.json").read_text())
    native = {r["path"]: r for r in baseline["files"] if Path(r["path"]).suffix.lower() in NATIVE_SUFFIXES}
    current = {
        p.relative_to(bundle).as_posix(): p
        for p in bundle.rglob("*")
        if p.is_file() and p.suffix.lower() in NATIVE_SUFFIXES
    }
    removed = sorted(set(native) - set(current))
    added = sorted(set(current) - set(native))
    changed = sorted(
        name for name in set(native) & set(current) if digest(current[name]) != native[name]["sha256"]
    )
    # These LGPL modules were pulled in only by the removed GUI plugin/module.
    # Verify no retained third-party native binary imports one of the removed DLLs.
    transitive = {
        f"PySide6/Qt6{name}.dll"
        for name in (
            "Qml",
            "QmlMeta",
            "QmlModels",
            "QmlWorkerScript",
            "Quick",
        )
    }
    if (
        added
        or changed != ["CervicalIMULab.exe"]
        or any(not forbidden(n) and n not in transitive for n in removed)
    ):
        raise ValueError(
            f"Review unexpected native changes: added={added}, removed={removed}, changed={changed}"
        )
    removed_names = {Path(name).name.lower() for name in removed}
    previous_payload = json.loads((previous / "final-executable-audit/payload-inventory.json").read_text())
    remaining_imports = [
        (record["path"], name)
        for record in previous_payload["native_files"]
        if record["path"] in current and record["path"] != "CervicalIMULab.exe"
        for name in record["imports"] + record.get("delay_imports", [])
        if name.lower() in removed_names
    ]
    if remaining_imports:
        raise ValueError(f"Retained native binaries import removed components: {remaining_imports}")
    modules = audit(analysis, build / "final-build-module-audit")
    if modules["unresolved_entries"]:
        raise ValueError("Unresolved module ownership")
    old = json.loads((previous / "final-build-module-audit/build-module-inventory.json").read_text())

    def identities(report):
        return {(r["name"], r["version"]) for r in report["components"]}

    if identities(modules) != identities(old):
        raise ValueError("Distribution versions changed; corresponding source review required")
    comparison = {
        "application_license": "Apache-2.0",
        "release_cleared": False,
        "baseline_manifest_sha256": digest(previous / "assembled-delivery-manifest.json"),
        "removed_native_files": removed,
        "added_native_files": added,
        "changed_native_files": changed,
        "unchanged_native_files": len(current) - len(changed),
        "retained_native_imports_of_removed_components": remaining_imports,
        "inherited_source_evidence": "Exact-hash unchanged libraries only; source hashes revalidated",
    }
    (build / "apache-rebuild-comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    assemble(build, bundle, evidence_root=previous)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.build)
