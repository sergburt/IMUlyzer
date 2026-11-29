"""Prepare a scoped terms overlay without changing the preserved neural candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

APP = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(candidate, output):
    candidate, output = candidate.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(candidate):
        raise ValueError("Use a new overlay outside the preserved runtime candidate")
    license_dir = candidate / "licensing"
    inventory = json.loads((license_dir / "dependency-inventory.json").read_text())
    origins = json.loads((license_dir / "native-origins.json").read_text())
    matched = {}
    for archive in origins["archives"]:
        for dll in archive["dlls"]:
            matched.setdefault(dll["sha256"], []).append(
                {
                    "component": archive["component"],
                    "version": archive["version"],
                    "archive_sha256": archive["sha256"],
                    "archive_url": archive["url"],
                }
            )
    files = []
    for profile in inventory:
        for record in profile["native_files"]:
            path = candidate / "profiles" / profile["profile"] / "python/Lib/site-packages" / record["path"]
            if sha(path) != record["sha256"]:
                raise ValueError(f"Changed runtime: {path}")
            if record["sha256"] in matched or Path(record["path"]).name.lower() == "torch_cpu.dll":
                files.append(
                    {
                        "profile": profile["profile"],
                        "path": record["path"],
                        "sha256": record["sha256"],
                        "matched_vendor_archives": matched.get(record["sha256"], []),
                        "static_portions": "Includes separately reviewed MKL/oneDNN/MAGMA; see neural review"
                        if Path(record["path"]).name.lower() == "torch_cpu.dll"
                        else None,
                    }
                )
    output.mkdir(parents=True)
    for folder in (
        "native-notices", "source-supplement/native-notices", "source-supplement/embedded-notices",
    ):
        shutil.copytree(license_dir / folder, output / folder)
    for source, name in (
        (APP / "LICENSE", "APPLICATION_LICENSE.txt"),
        (APP / "NOTICE", "APPLICATION_NOTICE.txt"),
        (APP / "LICENSE_SCOPE.md", "LICENSE_SCOPE.md"),
        (APP / "docs/GPU_RUNTIME_TERMS.md", "GPU_RUNTIME_TERMS.md"),
        (APP / "docs/NEURAL_LICENSE_REVIEW_2026-09-30.md", "NEURAL_LICENSE_REVIEW_2026-09-30.md"),
        (license_dir / "native-origins.json", "native-origins.json"),
    ):
        shutil.copy2(source, output / name)
    (output / "GPU_COMPONENT_TERMS_MAP.json").write_text(
        json.dumps(
            {
                "application_license": "Apache-2.0",
                "release_cleared": False,
                "candidate_inventory_sha256": sha(license_dir / "dependency-inventory.json"),
                "native_records_verified": sum(len(p["native_files"]) for p in inventory),
                "vendor_files_and_static_host": files,
                "delivery_limits": [
                    "Terms overlay only; no runtime DLLs, checkpoints or covered-source archives copied",
                    "Preserve complete neural licence/source pack when assembling the final runtime",
                    "Recipient terms and final copied-package qualification remain release gates",
                ],
            },
            indent=2,
        )
        + "\n"
    )
    records = [
        {"path": p.relative_to(output).as_posix(), "sha256": sha(p), "size": p.stat().st_size}
        for p in sorted(output.rglob("*"))
        if p.is_file()
    ]
    (output / "TERMS_MANIFEST.json").write_text(json.dumps(records, indent=2) + "\n")
    print(
        json.dumps({"terms_files": len(records), "vendor_file_records": len(files), "release_cleared": False})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.candidate, args.output)
