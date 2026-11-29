"""Bind shipped Qt DLLs to official SDK SBOMs using exact unsigned-image identity.

Only the PE checksum, certificate-directory fields and structurally validated
trailing WIN_CERTIFICATE data are removed. No code, resources, timestamps or
other image bytes are ignored. This does not validate a signer's legal rights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import subprocess
from collections import Counter
from pathlib import Path, PurePosixPath

import pefile
from collect_third_party import digest
from verify_assembled_release import checked


def unsigned_image(raw):
    image = bytearray(raw)
    pe = pefile.PE(data=raw, fast_load=True)
    try:
        cert = pe.OPTIONAL_HEADER.DATA_DIRECTORY[4]
        if cert.Size or cert.VirtualAddress:
            end_of_sections = max(s.PointerToRawData + s.SizeOfRawData for s in pe.sections)
            if (
                not cert.Size
                or cert.VirtualAddress < end_of_sections
                or cert.VirtualAddress % 8
                or cert.VirtualAddress + cert.Size != len(raw)
            ):
                raise ValueError("Certificate table is not a contained trailing table")
            offset = cert.VirtualAddress
            while offset < len(raw):
                if offset + 8 > len(raw):
                    raise ValueError("Truncated certificate header")
                length, revision, kind = struct.unpack_from("<IHH", raw, offset)
                if length < 8 or revision != 0x200 or kind != 2 or offset + length > len(raw):
                    raise ValueError("Unexpected WIN_CERTIFICATE structure")
                next_offset = (offset + length + 7) & ~7
                if next_offset > len(raw) or any(raw[offset + length : next_offset]):
                    raise ValueError("Invalid certificate alignment padding")
                offset = next_offset
            image = image[: cert.VirtualAddress]
        off = pe.OPTIONAL_HEADER.get_field_absolute_offset("CheckSum")
        image[off : off + 4] = bytes(4)
        off = cert.get_file_offset()
        image[off : off + 8] = bytes(8)
        return bytes(image)
    finally:
        pe.close()


def review(sdk, bundle, payload, output, companion_archive=None):
    if output.exists():
        raise ValueError("Use a new output directory")
    inputs = json.loads((sdk / "manifest.json").read_text())
    inventory = json.loads(payload.read_text())
    candidates, sboms = {}, {}
    for archive in inputs["archives"]:
        for item in archive["files"]:
            path = checked(sdk, item)
            if path.suffix.lower() == ".dll":
                candidates.setdefault(path.name, []).append((archive["module"], path))
            if path.name.endswith(".spdx.json"):
                sboms[archive["module"]] = (path, json.loads(path.read_text()))
    output.mkdir(parents=True)
    report = {"scope": __doc__, "sdk_manifest": inputs, "binaries": [], "sboms": [], "build_metadata": []}
    selected_packages = {}
    for item in inventory["native_files"]:
        name = PurePosixPath(item["path"]).name
        if not item["path"].startswith("PySide6/") or not (
            name.startswith("Qt6") or "/plugins/" in item["path"]
        ):
            continue
        actual = checked(bundle, item)
        row = {"path": item["path"], "sha256": item["sha256"], "status": "SDK correspondence not established"}
        for module, candidate in candidates.get(name, []):
            reference_image = unsigned_image(candidate.read_bytes())
            actual_image = unsigned_image(actual.read_bytes())
            if actual_image != reference_image:
                continue
            sbom_path, bom = sboms[module]
            relative = candidate.relative_to(sdk / module).as_posix()
            file_records = [f for f in bom.get("files", []) if f["fileName"].removeprefix("./") == relative]
            if len(file_records) != 1:
                raise ValueError(f"SBOM file identity is ambiguous: {relative}")
            record = file_records[0]
            sha1 = hashlib.sha1(reference_image).hexdigest()
            checksums = {x["algorithm"]: x["checksumValue"] for x in record["checksums"]}
            if checksums.get("SHA1") != sha1:
                raise ValueError(f"Unsigned SDK image does not match vendor SBOM: {relative}")
            roots = {
                r["spdxElementId"]
                for r in bom["relationships"]
                if r["relatedSpdxElement"] == record["SPDXID"] and r["relationshipType"] == "CONTAINS"
            }
            selected_packages.setdefault(module, set()).update(roots)
            row.update(
                {
                    "status": "exact unsigned image and vendor SBOM checksum match",
                    "sdk_module": module,
                    "sdk_path": relative,
                    "sdk_sha256": digest(candidate),
                    "unsigned_sha1": sha1,
                    "unsigned_sha256": hashlib.sha256(reference_image).hexdigest(),
                    "sbom_file": record,
                    "sbom_package_roots": sorted(roots),
                }
            )
            break
        report["binaries"].append(row)
    for module, roots in selected_packages.items():
        source, bom = sboms[module]
        included = set(roots)
        while True:
            new = {
                r["relatedSpdxElement"]
                for r in bom["relationships"]
                if r["spdxElementId"] in included
                and r["relationshipType"] in {"DEPENDS_ON", "CONTAINS"}
                and r["relatedSpdxElement"].startswith("SPDXRef-Package-")
            }
            if new <= included:
                break
            included |= new
        record = {
            "module": module,
            "path": "sbom/" + source.name,
            "sha256": digest(source),
            "selected_packages": [p for p in bom["packages"] if p["SPDXID"] in included],
        }
        destination = output / record["path"]
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(source, destination)
        report["sboms"].append(record)
    for archive in inputs["archives"]:
        for item in archive["files"]:
            path = Path(item["path"])
            if not (path.name.startswith("config_") or "sbom" in path.parts):
                continue
            source = checked(sdk, item)
            target = output / "sdk-build-metadata" / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            report["build_metadata"].append(
                {"path": target.relative_to(output).as_posix(), "sha256": digest(target)}
            )
    if companion_archive is not None:
        cache_manifest = json.loads((companion_archive.parent / "source-manifest.json").read_text())
        acquisition = cache_manifest[companion_archive.name]
        checked(companion_archive.parent, {"path": companion_archive.name, "sha256": acquisition["sha256"]})
        bom = sboms["qtpdf"][1]
        reference = next(
            r
            for r in bom["externalDocumentRefs"]
            if r["externalDocumentId"] == "DocumentRef-qtwebengine-chromium-pdf"
        )
        extra = {"acquisition": acquisition, "reference": reference, "files": []}
        for suffix in ("spdx", "spdx.json"):
            member = "sbom/qtwebengine-chromium-pdf-6.11.0." + suffix
            data = subprocess.check_output(["tar", "-xOf", str(companion_archive), member])
            if suffix == "spdx" and hashlib.sha1(data).hexdigest() != reference["checksum"]["checksumValue"]:
                raise ValueError("External Chromium PDF SBOM does not match vendor reference")
            target = output / "external-sbom" / PurePosixPath(member).name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
            extra["files"].append({"path": target.relative_to(output).as_posix(), "sha256": digest(target)})
        report["chromium_pdf_sbom"] = extra
    report["summary"] = dict(Counter(r["status"] for r in report["binaries"]))
    (output / "review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "bundle", "payload", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--companion-archive", type=Path)
    args = parser.parse_args()
    review(args.sdk, args.bundle, args.payload, args.output, args.companion_archive)
