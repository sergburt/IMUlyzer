"""Record source-boundary evidence without loading trackers or granting clearance.

Static explicit imports are not a complete dependency graph or a legal test.
The optional candidate comparison reads only its small worker-source trees.
No candidate, registration, licence, model, or session is modified.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import tomllib
from pathlib import Path

PROTOCOL = "cervical_imu_lab/video/backends/neural_protocol.py"
CONTEXT_FILES = (
    "src/cervical_imu_lab/video/backends/neural.py",
    "scripts/stage_tap_runtime.py",
    "scripts/assemble_neural_candidate.py",
    "build_windows.ps1",
    "build_windows_bundle.ps1",
    "pyproject.toml",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker_files(protocol: Path) -> tuple[str, ...]:
    tree = ast.parse(protocol.read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "WORKER_SOURCE_FILES"
            for target in node.targets
        ):
            names = ast.literal_eval(node.value)
            if not isinstance(names, tuple) or not names or len(set(names)) != len(names):
                raise ValueError("Expected a nonempty unique worker-source tuple")
            for name in names:
                if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("Unsafe worker-source path")
            return names
    raise ValueError("Missing literal WORKER_SOURCE_FILES")


def inspect_python(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    imports = []
    symbols = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend({"module": alias.name, "line": node.lineno} for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append({"module": "." * node.level + (node.module or ""), "line": node.lineno})
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append({"name": node.name, "line": node.lineno, "end_line": node.end_lineno})
    return {"sha256": digest(path), "explicit_imports": sorted(imports, key=lambda row: row["line"]),
            "symbols": sorted(symbols, key=lambda row: row["line"])}


def audit(app_root: Path, candidate: Path | None = None) -> dict:
    source = app_root / "src"
    names = worker_files(source / PROTOCOL)
    records = {name: inspect_python(source / name) for name in names}
    comparisons = []
    if candidate is not None:
        for profile in ("torch", "jax"):
            directory = candidate / "profiles" / profile / "worker_source"
            for name in names:
                path = directory / name
                actual = digest(path) if path.is_file() else None
                comparisons.append({"profile": profile, "path": name, "sha256": actual,
                                    "matches_current_source": actual == records[name]["sha256"]})
    qt_imports = [
        {"path": name, **item} for name, record in records.items()
        for item in record["explicit_imports"]
        if item["module"].split(".")[0] in {"PySide6", "PyQt6", "PyQt5", "PySide2"}
    ]
    return {
        "schema": "imulyzer.neural-boundary-evidence.v1",
        "release_cleared": False,
        "legal_compatibility": "not determined by this static report",
        "scope": "explicit Python imports, symbols, hashes, and optional worker-copy comparison only",
        "limitations": ["Dynamic imports and native links are not resolved",
                        "No inference or clean-Windows test is run",
                        "Matching copies do not establish copyright ownership or licence permission",
                        "Separate processes do not establish independent works"],
        "declared_project_license": tomllib.loads(
            (app_root / "pyproject.toml").read_text(encoding="utf-8")
        )["project"]["license"],
        "worker_source_count": len(names),
        "worker_sources": records,
        "context_sha256": {name: digest(app_root / name) for name in CONTEXT_FILES},
        "explicit_qt_imports_in_worker_sources": qt_imports,
        "candidate_comparison_performed": candidate is not None,
        "candidate_worker_comparisons": comparisons,
        "candidate_worker_copies_match": all(row["matches_current_source"] for row in comparisons)
        if candidate is not None else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--candidate", type=Path)
    parser.add_argument(
        "--output", type=Path, help="New evidence file only; existing files are never overwritten"
    )
    args = parser.parse_args()
    result = audit(args.app_root.resolve(), args.candidate.resolve() if args.candidate else None)
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(encoded)
        print(json.dumps({"evidence": str(args.output), "worker_source_count": result["worker_source_count"],
                          "candidate_worker_copies_match": result["candidate_worker_copies_match"],
                          "release_cleared": False}))
    else:
        print(encoded, end="")
    return int(result["candidate_worker_copies_match"] is False)


if __name__ == "__main__":
    raise SystemExit(main())
