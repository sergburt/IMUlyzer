"""Read-only native/import and external-runtime inventory. Never grants clearance.

Run from an isolated audit interpreter with pefile installed. --site-packages can
point at an external tracker environment without executing that environment.
"""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
from pathlib import Path

import pefile
from collect_third_party import NATIVE_SUFFIXES, collect_distribution, copy_evidence, digest
from packaging.utils import canonicalize_name


def pe_details(path):
    result = {"imports": [], "delay_imports": [], "version": {}}
    try:
        with pefile.PE(str(path), fast_load=True) as pe:
            pe.parse_data_directories(
                directories=[
                    pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
                    pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"],
                    pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_RESOURCE"],
                ]
            )
            for field, directory in (
                ("imports", "DIRECTORY_ENTRY_IMPORT"),
                ("delay_imports", "DIRECTORY_ENTRY_DELAY_IMPORT"),
            ):
                result[field] = sorted(
                    {entry.dll.decode("utf-8", "replace") for entry in getattr(pe, directory, [])}
                )
            for group in getattr(pe, "FileInfo", []):
                for info in group:
                    for table in getattr(info, "StringTable", []):
                        for key, value in table.entries.items():
                            if key in {
                                b"CompanyName",
                                b"FileVersion",
                                b"ProductVersion",
                                b"ProductName",
                                b"LegalCopyright",
                                b"OriginalFilename",
                            }:
                                result["version"][key.decode()] = value.decode("utf-8", "replace")
            result["machine"] = hex(pe.FILE_HEADER.Machine)
    except (pefile.PEFormatError, OSError) as exc:
        result["error"] = type(exc).__name__
    return result


def inspect_payload(root, output, sites, python_root=None, owner_inventories=()):
    root, output = Path(root).resolve(), Path(output).resolve()
    if not root.is_dir():
        raise ValueError("Payload root does not exist")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Audit output must be new/empty")
    output.mkdir(parents=True, exist_ok=True)
    components = []
    for site in sites:
        for dist in sorted(
            metadata.distributions(path=[str(site)]), key=lambda item: item.metadata["Name"].lower()
        ):
            name = canonicalize_name(dist.metadata["Name"])
            components.append(collect_distribution(name, dist, output))
    owners = {}
    owner_components = list(components)
    for inventory in owner_inventories:
        owner_components.extend(json.loads(Path(inventory).read_text(encoding="utf-8"))["components"])
    for component in owner_components:
        for entry in component["native_files"] + component["fonts"]:
            owners.setdefault(entry["sha256"], set()).add(component["name"])
    if python_root:
        python_root = Path(python_root)
        # CPython installation provenance, not an automatic redistribution grant.
        for entry in python_root.iterdir():
            if entry.is_file() and entry.suffix.lower() in NATIVE_SUFFIXES:
                owners.setdefault(digest(entry), set()).add("python-installation")
        for entry in (python_root / "DLLs").glob("*"):
            if entry.is_file() and entry.suffix.lower() in NATIVE_SUFFIXES:
                owners.setdefault(digest(entry), set()).add("python-installation")
        if (python_root / "LICENSE.txt").is_file():
            copy_evidence(python_root / "LICENSE.txt", output, "python")
    files, native = [], []
    for file in sorted(root.rglob("*")):
        if not file.is_file() or file.is_relative_to(output):
            continue
        record = {
            "path": file.relative_to(root).as_posix(),
            "size": file.stat().st_size,
            "sha256": digest(file),
        }
        files.append(record)
        if file.suffix.lower() in NATIVE_SUFFIXES:
            native.append(
                {
                    **record,
                    "owners_by_exact_hash": sorted(owners.get(record["sha256"], [])),
                    **pe_details(file),
                }
            )
    present = {Path(entry["path"]).name.lower() for entry in native}
    external = sorted(
        {
            name.lower()
            for entry in native
            for name in entry["imports"] + entry["delay_imports"]
            if name.lower() not in present
        }
    )
    inventory = {
        "schema_version": 1,
        "release_status": "BLOCKED - technical evidence only",
        "scope": "Actual files under explicitly selected payload root; not a publication approval",
        "components": components,
        "files": files,
        "native_files": native,
        "imports_not_in_payload": external,
        "unmatched_native_files": [item["path"] for item in native if not item["owners_by_exact_hash"]],
        "limitations": [
            "Imports include optional delay loads; OS DLLs need not be bundled.",
            "Dynamic loading, static libraries, source patches and legal compatibility require review.",
            "An exact installed-file hash match establishes provenance, not redistribution permission.",
        ],
    }
    (output / "payload-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    print(
        f"Inventoried {len(files)} files, {len(native)} native files, "
        f"{len(components)} installed distributions."
    )
    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--site-packages", action="append", default=[], type=Path)
    parser.add_argument("--owner-inventory", action="append", default=[], type=Path)
    parser.add_argument("--python-root", type=Path)
    args = parser.parse_args()
    inspect_payload(args.root, args.output, args.site_packages, args.python_root, args.owner_inventory)
