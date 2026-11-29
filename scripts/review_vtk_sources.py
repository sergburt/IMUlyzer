"""Map actual VTK DLLs and mandatory source dependencies to retained notices.

Source dependency declarations are not a compiler/link map. Optional dependencies
and dynamically acquired drivers are recorded separately, never silently cleared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

from collect_third_party import digest, license_file
from review_non_neural_release import checked_path


def fields(text):
    result = {}
    current = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if re.fullmatch(r"[A-Z][A-Z_0-9]*", line):
            current = line
            result[current] = []
        elif current:
            result[current].append(line.strip())
    return result


def notice_member(name):
    path = PurePosixPath(name)
    return (
        license_file(Path(path.name))
        or path.name.lower()
        in {
            "ftl.txt",
            "gplv2.txt",
            "gplv3.txt",
            "readme.ijg",
            "readme.freetype",
        }
        or (
            "/ThirdParty/freetype/" in name
            and path.name == "README"
            and ("/src/bdf/" in name or "/src/pcf/" in name)
        )
    )


def run(previous, output):
    if output.exists():
        raise ValueError("Preserve previous evidence; choose a new output")
    manifest = json.loads((previous / "sources/source-manifest.json").read_text())
    source = checked_path(previous / "sources", "vtk-v9.6.1.tar.gz", manifest["vtk-v9.6.1.tar.gz"]["sha256"])
    payload = json.loads((previous / "final-executable-audit/payload-inventory.json").read_text())
    modules, notices = {}, {}
    with tarfile.open(source) as archive:
        for member in archive:
            if not member.isfile():
                continue
            if member.name.endswith("/vtk.module"):
                data = archive.extractfile(member).read()
                parsed = fields(data.decode("utf-8"))
                if "NAME" in parsed:
                    name = parsed["NAME"][0]
                    modules[name] = {
                        "directory": str(PurePosixPath(member.name).parent),
                        "declaration_sha256": hashlib.sha256(data).hexdigest(),
                        "declaration": parsed,
                    }
            elif notice_member(member.name):
                notices[member.name] = archive.extractfile(member).read()
            elif member.name.endswith("/ThirdParty/sqlite/vtksqlite/sqlite3.c"):
                # SQLite's public-domain dedication is embedded in the source.
                data = archive.extractfile(member).read()
                notices[member.name + ".header.txt"] = data[: data.index(b"*/") + 2] + b"\n"
    aliases = {}
    for name, row in modules.items():
        short = name.split("::")[-1]
        library = row["declaration"].get(
            "LIBRARY_NAME", [short if short.startswith("vtk") else "vtk" + short]
        )[0]
        aliases[library] = name
    aliases["vtkhdf5_hl"] = "VTK::hdf5"
    aliases["vtkWrappingPythonCore3.12"] = "VTK::WrappingPythonCore"
    binaries, missing = [], []
    selected = set()
    for row in payload["native_files"]:
        match = re.fullmatch(r"vtk\.libs/(vtk.+)-9\.6\.1\.dll", row["path"])
        if not match:
            continue
        checked_path(previous / "bundle-final/dist/CervicalIMULab", row["path"], row["sha256"])
        module = aliases.get(match[1])
        binaries.append({"path": row["path"], "sha256": row["sha256"], "source_module": module})
        if module:
            selected.add(module)
        else:
            missing.append(row["path"])
    pending = list(selected)
    external = set()
    while pending:
        name = pending.pop()
        definition = modules[name]["declaration"]
        for dependency in definition.get("DEPENDS", []) + definition.get("PRIVATE_DEPENDS", []):
            if dependency not in modules:
                external.add(dependency)
            elif dependency not in selected:
                selected.add(dependency)
                pending.append(dependency)
    output.mkdir(parents=True)
    retained = {}
    for name in sorted(selected):
        row = modules[name]
        row["notices"] = []
        for member, data in notices.items():
            if member == "VTK-9.6.1/Copyright.txt" or member.startswith(row["directory"] + "/"):
                checksum = hashlib.sha256(data).hexdigest()
                path = "notices/" + checksum[:16] + "-" + PurePosixPath(member).name
                target = output / path
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(data)
                row["notices"].append({"source_member": member, "path": path, "sha256": checksum})
        row["scope"] = "source module and mandatory dependencies; optional build selection unproven"
        retained[name] = row
    report = {
        "status": "source/notice mapping; not complete build correspondence or legal clearance",
        "source_archive_sha256": digest(source),
        "binaries": binaries,
        "unmapped_binaries": missing,
        "unmapped_dependencies": sorted(external),
        "modules": retained,
        "optional_dependencies": sorted(
            {
                dependency
                for name in selected
                for dependency in modules[name]["declaration"].get("OPTIONAL_DEPENDS", [])
            }
        ),
    }
    (output / "review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "binaries": len(binaries),
                "modules": len(retained),
                "unmapped_binaries": missing,
                "unmapped_dependencies": sorted(external),
                "notice_files": len(list((output / "notices").iterdir())),
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.output)
