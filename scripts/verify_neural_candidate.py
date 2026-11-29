"""Verify the final internal TAP payload; never upgrade its legal/release status."""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from collect_neural_source_evidence import sha
from stage_tap_runtime import OPTIONAL_CUDA_EXCLUSIONS


def verify(root, evidence, output):
    if output.exists():
        raise FileExistsError("Preserve previous verification")
    manifest = json.loads((root / "files-final.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(root).as_posix(): p for p in root.rglob("*")
              if p.is_file() and "__pycache__" not in p.parts and p.name != "files-final.json"}
    missing = sorted(set(manifest) - set(actual))
    extra = sorted(set(actual) - set(manifest))
    changed = [name for name in sorted(set(manifest) & set(actual)) if sha(actual[name]) != manifest[name]]
    forbidden = [name for name in OPTIONAL_CUDA_EXCLUSIONS
                 if (root / "profiles/torch/python/Lib/site-packages" / name).exists()]
    inventory = json.loads((root / "licensing/dependency-inventory.json").read_text(encoding="utf-8"))
    restricted = [c["name"] for p in inventory for c in p["components"] if c["restricted"]]
    mismatches = [n["path"] for p in inventory for n in p["native_files"] if n["record_matches"] is False]
    comparison = json.loads((evidence / "optional-cuda-comparison-v2.json").read_text(encoding="utf-8"))
    native_fallbacks = []
    forbidden_names = {Path(p).name.casefold() for p in OPTIONAL_CUDA_EXCLUSIONS}
    reports = list((evidence / "optional-cuda-probe-v2").glob("*-256.json"))
    reports += list((evidence / "optional-cuda-probe-v2").glob("*-512.json"))
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        native_fallbacks.extend(p for p in report["native_modules_after_inference"]
                                if Path(p).name.casefold() in forbidden_names)
    xml = ET.parse(evidence / "regression-source-final.xml").getroot()
    suites = xml.findall("testsuite") if xml.tag != "testsuite" else [xml]
    tests = sum(int(s.get("tests", "0")) for s in suites)
    failures = sum(int(s.get("failures", "0")) + int(s.get("errors", "0")) for s in suites)
    result = {
        "release_cleared": False, "scope": "internal package technical verification, not legal approval",
        "static_files": len(manifest), "manifest_sha256": sha(root / "files-final.json"),
        "missing": missing, "unexpected_non_cache": extra, "hash_mismatches": changed,
        "excluded_dlls_present": forbidden, "restricted_distributions": restricted,
        "native_record_mismatches": mismatches, "excluded_dll_host_fallbacks": native_fallbacks,
        "regression_tests": tests, "regression_failures": failures,
        "inference_cases": len(reports), "identical_predictions": comparison["all_identical"],
        "generated_bytecode_files_excluded": len(list(root.rglob("*.pyc"))),
        "clean_windows": "deferred by user", "article_reproduction": "not a synthetic-smoke claim",
        "public_release_gate": (
            "rightsholder/distributor licence arrangement and final copied-package qualification"),
    }
    result["technical_checks_passed"] = not any((
        missing, extra, changed, forbidden, restricted, mismatches, native_fallbacks, failures,
        tests == 0, len(reports) != 8, not comparison["all_identical"],
    ))
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
    if not result["technical_checks_passed"]:
        raise SystemExit("Candidate verification failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "evidence", "output"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    verify(args.root.resolve(), args.evidence.resolve(), args.output.resolve())
