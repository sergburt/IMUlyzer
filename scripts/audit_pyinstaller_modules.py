"""Reconcile PyInstaller's build analysis with installed distribution RECORDs.

Includes pure Python modules hidden in the executable, not just visible DLLs.
Run using the build interpreter, against its own Analysis-00.toc. Never eval code.
"""

from __future__ import annotations

import argparse
import ast
import importlib.metadata as metadata
import json
import sys
from pathlib import Path

from collect_third_party import APP_ROOT, collect_distribution, digest
from packaging.utils import canonicalize_name

KINDS = {"PYMODULE", "PYMODULE-1", "PYMODULE-2", "PYSOURCE", "EXTENSION", "BINARY", "DATA"}


def entries(value):
    if isinstance(value, (list, tuple)):
        if len(value) == 3 and all(isinstance(item, str) for item in value) and value[2] in KINDS:
            yield value
        else:
            for child in value:
                yield from entries(child)


def audit(analysis, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be new/empty")
    output.mkdir(parents=True, exist_ok=True)
    # A separate packaging-tools directory can contain the same distribution as
    # the venv. Do not let its later metadata entry hide files actually used from
    # the earlier directory. Resolve ownership against every installation.
    distributions = {}
    owners = {}
    namespace_owners = metadata.packages_distributions()
    for dist in metadata.distributions():
        name = canonicalize_name(dist.metadata["Name"])
        distributions.setdefault(name, dist)
        for item in dist.files or []:
            owners.setdefault(Path(dist.locate_file(item)).resolve(), {})[name] = dist
    used_installations = {}
    records, selected, seen = [], set(), set()
    for name, source, kind in entries(ast.literal_eval(Path(analysis).read_text(encoding="utf-8"))):
        if (name, source, kind) in seen:
            continue
        seen.add((name, source, kind))
        path = Path(source).resolve()
        matched = owners.get(path, {})
        for owner, installation in matched.items():
            previous = used_installations.setdefault(owner, installation)
            if Path(previous.locate_file("")).resolve() != Path(installation.locate_file("")).resolve():
                raise ValueError(f"Build mixes installations of {owner}; review both explicitly")
            distributions[owner] = installation
        selected.update(matched)
        if matched:
            origin = sorted(matched)
        elif source in {"", "-"} and kind.startswith("PYMODULE"):
            origin = sorted(
                canonicalize_name(owner) for owner in namespace_owners.get(name.split(".")[0], [])
            )
            selected.update(origin)
        elif (path.is_relative_to(APP_ROOT / "src") or path == APP_ROOT / "CervicalIMULab.py"
              or path == APP_ROOT / "scripts/pyinstaller_hooks/runtime_light_portable.py"):
            origin = ["imulyzer"]
        elif path.is_relative_to(Path(sys.base_prefix).resolve()):
            origin = ["python-installation"]
        elif path.is_relative_to(APP_ROOT / "config") or path.is_relative_to(APP_ROOT / "docs"):
            origin = ["imulyzer-data"]
        elif path.parent == APP_ROOT and path.name in {"LICENSE", "NOTICE", "LICENSE_SCOPE.md"}:
            origin = ["imulyzer-licensing"]
        elif name == "base_library.zip" and path.parent == Path(analysis).resolve().parent:
            origin = ["pyinstaller-generated-python-stdlib"]
        else:
            origin = []
        records.append(
            {
                "name": name.replace("\\", "/"),
                "kind": kind,
                "owners": origin,
                "source_sha256": digest(path) if path.is_file() else None,
            }
        )
    selected.add("pyinstaller")  # Bootloader embedded in the generated executable.
    restricted = {"cotracker", "co-tracker", "spatracker", "spatracker-v2", "spatialtrackerv2"}
    if selected & restricted or any(
        canonicalize_name(row["name"].replace("/", ".").split(".")[0]) in restricted
        for row in records
    ):
        raise ValueError(
            "Restricted tracker entered public build; keep it user-installed outside the release"
        )
    result = {
        "status": "reconciliation only; not clearance",
        "analysis_sha256": digest(Path(analysis)),
        "entries": records,
        "components": [collect_distribution(name, distributions[name], output) for name in sorted(selected)],
        "unresolved_entries": [row for row in records if not row["owners"]],
    }
    (output / "build-module-inventory.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"Reconciled {len(records)} entries with {len(selected)} distributions; "
        f"{len(result['unresolved_entries'])} unresolved."
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    audit(args.analysis, args.output)
