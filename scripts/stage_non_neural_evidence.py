"""Stage checked evidence for the non-neural candidate without changing prior audits."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from collect_third_party import digest


def stage(previous, current, output):
    previous, current, output = map(Path, (previous, current, output))
    if output.exists():
        raise ValueError("Use a new staging directory")
    selected, excluded = {}, []
    for audit in (previous, current):
        source = audit / "sources"
        manifest = json.loads((source / "source-manifest.json").read_text())
        for name, record in manifest.items():
            if Path(name).name != name:
                raise ValueError("Unsafe source filename")
            if name.startswith("tapnet-") or name.startswith("ippicv_"):
                excluded.append(
                    {
                        "archive": name,
                        "reason": "neural scope deferred"
                        if name.startswith("tapnet-")
                        else "IPP not present in candidate",
                    }
                )
                continue
            path = source / name
            if digest(path) != record["sha256"]:
                raise ValueError(f"Changed source: {path}")
            if name in selected and selected[name][1]["sha256"] != record["sha256"]:
                raise ValueError(f"Conflicting source versions: {name}")
            selected[name] = (path, record)
    (output / "sources").mkdir(parents=True)
    for name, (path, record) in selected.items():
        target = output / "sources" / name
        shutil.copy2(path, target)
        if digest(target) != record["sha256"]:
            raise ValueError("Copied source hash mismatch")
    (output / "sources/source-manifest.json").write_text(
        json.dumps({name: value[1] for name, value in selected.items()}, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copytree(current / "final-build-module-audit-v2", output / "final-build-module-audit")
    shutil.copytree(previous / "legal-reference-cache", output / "legal-reference-cache")
    supplement = output / "non-neural-review"
    for name in (
        "vtk-source-map",
        "vtk-sdk-review-v2",
        "qt-sdk-review-v2",
        "embedded-notice-supplement",
        "qt-ffmpeg-recipe",
        "python-openssl-review",
        "replacement-tests",
        "candidate-build-inputs",
    ):
        shutil.copytree(current / name, supplement / name)
    for name in ("opencv-wheel-build-requirements.txt", "ffmpeg-n7.1-runtime.json"):
        shutil.copy2(current / name, supplement / name)
    (output / "STAGING.json").write_text(
        json.dumps(
            {
                "status": "evidence staged; no clearance granted",
                "sources": len(selected),
                "excluded_from_delivery": excluded,
                "scope": "source set includes historical candidate recipes, not all linked components",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Staged {len(selected)} hash-verified source archives and non-neural evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("previous", "current", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    stage(args.previous, args.current, args.output)
