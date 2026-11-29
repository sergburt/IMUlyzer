"""Compare vendor SDK DLLs with shipped wheel DLLs, accounting only for import-name repair."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import re
import struct
import tempfile
import zipfile
from pathlib import Path

import pefile
from collect_third_party import digest


def reproduce_repair(original, shipped, available):
    """Reproduce the packager's added-section case in a private temporary DLL."""
    from delvewheel._dll_utils import replace_needed

    mapping = {}
    with pefile.PE(data=original, fast_load=True) as a, pefile.PE(data=shipped, fast_load=True) as b:
        for pe in (a, b):
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
        ai, bi = getattr(a, "DIRECTORY_ENTRY_IMPORT", []), getattr(b, "DIRECTORY_ENTRY_IMPORT", [])
        if len(ai) != len(bi):
            return None
        for old, new in zip(ai, bi, strict=True):
            if old.dll == new.dll:
                continue
            renamed = new.dll.decode().lower()
            match = re.fullmatch(r"(.+)-([0-9a-f]{32})\.dll", renamed)
            if not match or match[1] + ".dll" != old.dll.decode().lower():
                return None
            if not available.get(renamed, "").startswith(match[2]):
                return None
            mapping[old.dll.decode()] = new.dll.decode()
    if not mapping:
        return None
    with tempfile.TemporaryDirectory(prefix="imulyzer-sdk-repair-") as temporary:
        candidate = Path(temporary) / "probe.dll"
        candidate.write_bytes(original)
        replace_needed(str(candidate), list(mapping), mapping, strip=False, direct=False)
        repaired = candidate.read_bytes()
    if repaired != shipped:
        return None
    return {
        "status": "byte-identical after reproduced vendor-tool repair",
        "repairs": mapping,
        "tool": "delvewheel " + importlib.metadata.version("delvewheel"),
        "repaired_sha256": hashlib.sha256(repaired).hexdigest(),
    }


def compare(original, shipped, available):
    if original == shipped:
        return {"status": "byte-identical", "repairs": []}
    if len(original) != len(shipped):
        return {"status": "unexplained", "reason": "file length differs"}
    patched = bytearray(original)
    repairs, additions = [], []
    with pefile.PE(data=original, fast_load=True) as a, pefile.PE(data=shipped, fast_load=True) as b:
        for pe in (a, b):
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
        ai, bi = getattr(a, "DIRECTORY_ENTRY_IMPORT", []), getattr(b, "DIRECTORY_ENTRY_IMPORT", [])
        if len(ai) != len(bi):
            return {"status": "unexplained", "reason": "import count differs"}
        for old, new in zip(ai, bi, strict=True):
            if old.dll == new.dll:
                continue
            renamed = new.dll.decode().lower()
            match = re.fullmatch(r"(.+)-([0-9a-f]{32})\.dll", renamed)
            if not match or match[1] + ".dll" != old.dll.decode().lower():
                return {"status": "unexplained", "reason": "unexpected import rename"}
            if not available.get(renamed, "").startswith(match[2]):
                return {"status": "unexplained", "reason": "renamed dependency hash does not match"}
            start = b.get_offset_from_rva(new.struct.Name)
            data = new.dll + b"\0"
            if any(original[start : start + len(data)]):
                return {"status": "unexplained", "reason": "new import name overwrites nonzero bytes"}
            patched[start : start + len(data)] = data
            field = old.struct.get_field_absolute_offset("Name")
            patched[field : field + 4] = struct.pack("<I", new.struct.Name)
            additions.append((new.struct.Name, len(data)))
            repairs.append({"from": old.dll.decode(), "to": new.dll.decode(), "name_rva": new.struct.Name})
        if len(a.sections) != len(b.sections):
            return {"status": "unexplained", "reason": "section count differs"}
        for old, new in zip(a.sections, b.sections, strict=True):
            if old.Misc_VirtualSize == new.Misc_VirtualSize:
                continue
            ends = [
                rva + size - old.VirtualAddress
                for rva, size in additions
                if old.VirtualAddress <= rva < old.VirtualAddress + old.SizeOfRawData
            ]
            expected = max([old.Misc_VirtualSize, *ends])
            if expected != new.Misc_VirtualSize:
                return {"status": "unexplained", "reason": "virtual section size not explained by names"}
            field = old.get_field_absolute_offset("Misc_VirtualSize")
            patched[field : field + 4] = struct.pack("<I", expected)
        equal = bytes(patched) == shipped
        return {
            "status": "exact after verified import-name repair" if equal else "unexplained",
            "repairs": repairs,
            "remaining_different_bytes": sum(x != y for x, y in zip(patched, shipped, strict=True)),
        }


def run(sdk, bundle, inventory, output):
    sdk, bundle, inventory, output = map(Path, (sdk, bundle, inventory, output))
    if output.exists():
        raise ValueError("Use a new output")
    payload = json.loads(inventory.read_text())
    available = {Path(r["path"]).name.lower(): r["sha256"] for r in payload["native_files"]}
    rows, evidence = [], []
    output.mkdir(parents=True)
    with zipfile.ZipFile(sdk) as archive:
        dlls = {Path(n).name: n for n in archive.namelist() if n.endswith(".dll")}
        for row in payload["native_files"]:
            if not row["path"].startswith("vtk.libs/"):
                continue
            file = bundle / row["path"]
            if digest(file) != row["sha256"]:
                raise ValueError("Shipped DLL changed")
            name = Path(row["path"]).name
            if name not in dlls:
                rows.append({"path": row["path"], "status": "not in SDK", "sha256": row["sha256"]})
                continue
            data = archive.read(dlls[name])
            comparison = compare(data, file.read_bytes(), available)
            if comparison["status"] == "unexplained":
                reproduced = reproduce_repair(data, file.read_bytes(), available)
                if reproduced:
                    comparison = reproduced
            rows.append(
                {
                    "path": row["path"],
                    "sdk_member": dlls[name],
                    "sdk_sha256": hashlib.sha256(data).hexdigest(),
                    "sha256": row["sha256"],
                    **comparison,
                }
            )
        for name in archive.namelist():
            if name.endswith("VTK-vtk-module-properties.cmake") or "/share/licenses/VTK/" in name:
                if name.endswith("/"):
                    continue
                data = archive.read(name)
                checksum = hashlib.sha256(data).hexdigest()
                target = output / "sdk-evidence" / (checksum[:16] + "-" + Path(name).name)
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(data)
                evidence.append(
                    {"sdk_member": name, "path": target.relative_to(output).as_posix(), "sha256": checksum}
                )
    report = {
        "scope": "SDK-to-wheel binary correspondence; only accounted import-name changes accepted",
        "sdk_sha256": digest(sdk),
        "binaries": rows,
        "sdk_evidence": evidence,
        "counts": {
            status: sum(r["status"] == status for r in rows) for status in sorted({r["status"] for r in rows})
        },
        "legal_clearance": "not established by binary comparison",
    }
    (output / "review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["counts"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "bundle", "inventory", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.sdk, args.bundle, args.inventory, args.output)
