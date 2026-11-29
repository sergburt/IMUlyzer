"""Inventory evidence for an Apache feasibility review, never legal clearance.

Reads preserved candidate inventories and hashes actual native files. Writes only
new assessment files under an explicitly supplied existing output directory.
Does not rebuild, remove dependencies, change licences, or run the application.
Licence routes below are reviewer classifications, not inferred from metadata.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
MAIN = Path("artifacts/license-release-audit-20260930-diagnostic-v5")
NEURAL = Path("artifacts/neural-release-candidate-20260930")
ROUTES = {
    "MIT": "attrs charset-normalizer einops et-xmlfile filelock openpyxl platformdirs "
    "pyparsing pyqtgraph pyvista pyvistaqt scooby setuptools six urllib3 vqf opt-einsum tabulate",
    "BSD-3-Clause": "colorama contourpy cycler fsspec idna jinja2 kiwisolver "
    "markupsafe networkx pandas pooch toolz",
    "BSD-family; preserve exact upstream text": "mpmath sympy",
    "Apache-2.0": "absl-py chex dm-haiku dm-tree einshape jax jmp optax requests tzdata",
    "BSD-2-Clause": "wrapt",
    "PSF-2.0": "typing-extensions",
    "Apache-2.0 OR BSD-2-Clause": "packaging",
    "Apache-2.0 OR BSD-3-Clause": "python-dateutil",
    "MPL-2.0; covered source and notices remain required": "certifi",
    "MIT AND MPL-2.0; covered source and notices remain required": "tqdm",
    "BSD-family plus bundled native notices/exceptions": "numpy scipy",
    "Matplotlib licence plus separate font/colour-map terms": "matplotlib",
    "MIT-CMU plus bundled codec/font/compression terms": "pillow",
    "BSD-3-Clause wrapper; separately reviewed LGPL FFmpeg": "av",
    "Apache-2.0 wrapper; separately reviewed LGPL FFmpeg plugin; IPP-free candidate": "opencv-python",
    "MIT wrapper; optional eager GPL Qt import must be excluded": "qtpy",
    "LGPL-3.0 route for bindings; Qt modules require separate decisions": "pyside6 pyside6-addons "
    "pyside6-essentials shiboken6",
    "BSD-family plus MPL Eigen, GL2PS alternative/LGPL and embedded notices": "vtk",
    "BSD-family plus NVIDIA/Intel and embedded native terms": "torch torchvision",
    "Apache-2.0 plus XLA/Eigen/LLVM and embedded notices": "jaxlib ml-dtypes",
    "GPL with bootloader exception; runtime hooks Apache-2.0": "pyinstaller",
    "Build hooks GPL; shipped runtime hooks Apache-2.0": "pyinstaller-hooks-contrib",
}


def normalize(name: str) -> str:
    return name.lower().replace("_", "-")


def route(name: str) -> str:
    routes = {name: label for label, names in ROUTES.items() for name in names.split()}
    return routes.get(normalize(name), "UNREVIEWED — do not infer compatibility")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def native_check(root: Path, records: list[dict]) -> dict:
    missing, changed = [], []
    for record in records:
        path = root / record["path"]
        if not path.is_file():
            missing.append(record["path"])
        elif sha(path) != record["sha256"]:
            changed.append(record["path"])
    return {"checked": len(records), "missing": missing, "changed": changed}


def qt_imports(source: Path) -> list[dict]:
    rows = []
    for path in sorted(source.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                names = (
                    [f"{module}.{item.name}" for item in node.names]
                    if module in {"PySide6", "qtpy"}
                    else [module]
                )
            for name in names:
                if name.startswith(("PySide6.", "qtpy.")):
                    rows.append(
                        {"path": path.relative_to(source).as_posix(), "line": node.lineno, "module": name}
                    )
    return rows


def assess(app: Path) -> dict:
    build_path = app / MAIN / "final-build-module-audit/build-module-inventory.json"
    payload_path = app / MAIN / "final-executable-audit/payload-inventory.json"
    neural_path = app / NEURAL / "licensing/dependency-inventory.json"
    build, payload, neural = read(build_path), read(payload_path), read(neural_path)
    rows = []
    for profile, components in [("application-build", build["components"])] + [
        (f"neural-{p['profile']}", p["components"]) for p in neural
    ]:
        for component in sorted(components, key=lambda c: c["name"]):
            rows.append(
                {
                    "profile": profile,
                    "name": component["name"],
                    "version": component["version"],
                    "reviewed_route": route(component["name"]),
                    "notice_record_count": len(component.get("license_files", component.get("notices", []))),
                }
            )
    checks = {"application": native_check(app / MAIN / "dist/CervicalIMULab", payload["native_files"])}
    for profile in neural:
        checks[profile["profile"]] = native_check(
            app / NEURAL / "profiles" / profile["profile"] / "python/Lib/site-packages",
            profile["native_files"],
        )
    qt = qt_imports(app / "src")
    qt_files = [r for r in payload["native_files"] if "PySide6/Qt6" in r["path"]]
    gpl_names = {"qt6datavisualization.dll", "qt6virtualkeyboard.dll"}
    reverse_imports = [
        {"path": r["path"], "gpl_qt_imports": imports}
        for r in payload["native_files"]
        if (imports := [s for s in r["imports"] + r.get("delay_imports", []) if s.lower() in gpl_names])
    ]
    return {
        "scope": "Known diagnostic-v5 and neural candidate; not a future final build or legal opinion",
        "application_license_changed": False,
        "release_cleared": False,
        "classification_method": "Explicit review map plus dated embedded-component reports; "
        "not SPDX auto-clearance",
        "component_rows": rows,
        "component_record_count": len(rows),
        "unique_package_names": len({normalize(row["name"]) for row in rows}),
        "unclassified": [r for r in rows if r["reviewed_route"].startswith("UNREVIEWED")],
        "input_sha256": {
            p.relative_to(app).as_posix(): sha(p) for p in (build_path, payload_path, neural_path)
        },
        "native_integrity": checks,
        "build_unresolved_entries": build["unresolved_entries"],
        "shipped_qt_modules": [{"path": r["path"], "sha256": r["sha256"]} for r in qt_files],
        "gpl_qt_reverse_imports": reverse_imports,
        "application_qt_imports": qt,
        "direct_gpl_qt_application_imports": [
            r
            for r in qt
            if any(
                word in r["module"]
                for word in ("DataVisualization", "VirtualKeyboard", "Charts", "Graphs", "Quick3D")
            )
        ],
        "restricted_native_name_hits": [
            r["path"]
            for r in payload["native_files"]
            if any(s in r["path"].lower() for s in ("x264", "x265", "pymupdf", "pyqt"))
        ],
        "limits": [
            "Native hashes bind reused evidence; they do not grant permissions",
            "Source scans omit dynamic imports; QtPy eagerly imports DataVisualization indirectly",
            "No changed package, licence or clean-Windows test is produced",
            "Embedded libraries/assets and tool exceptions need the companion narrative review",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-root", type=Path, default=APP)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    outputs = [
        args.output_directory / f"APACHE_{name}_2026-09-30.{suffix}"
        for name, suffix in (("FEASIBILITY_EVIDENCE", "json"), ("COMPONENT_MATRIX", "md"))
    ]
    if any(p.exists() for p in outputs):
        raise FileExistsError("Preserve existing assessment files; choose a new output directory")
    result = assess(args.app_root.resolve())
    with outputs[0].open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    lines = [
        "# Apache feasibility component matrix",
        "",
        "Review routes, not licence changes or public-release approval. "
        "See the companion feasibility report.",
        "Application rows identify distributions contributing build entries, not entire wheels shipped.",
        "Embedded libraries, fonts, model weights and tool exceptions are assessed separately in the report.",
        "",
        "| Scope | Component | Version | Reviewed route / remaining conditions |",
        "| --- | --- | --- | --- |",
    ]
    lines += [
        f"| {r['profile']} | {r['name']} | {r['version']} | {r['reviewed_route']} |"
        for r in result["component_rows"]
    ]
    with outputs[1].open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "component_records": len(result["component_rows"]),
                "unique_packages": result["unique_package_names"],
                "native_checks": result["native_integrity"],
                "unclassified": result["unclassified"],
                "release_cleared": False,
            }
        )
    )
    return int(
        bool(result["unclassified"])
        or any(item["missing"] or item["changed"] for item in result["native_integrity"].values())
    )


if __name__ == "__main__":
    raise SystemExit(main())
