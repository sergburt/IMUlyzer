"""Attach final inventories/notices/source evidence to a non-release neural pack."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def finish(root, evidence, native, non_neural):
    target = root / "licensing"
    if target.exists():
        raise FileExistsError("Preserve existing final evidence")
    target.mkdir()
    for registration in (root / "runtimes").rglob("manifest*.json"):
        payload = json.loads(registration.read_text(encoding="utf-8"))
        versions = payload.setdefault("runtime_versions", {})
        versions.pop("opencv-python-headless", None)
        versions["opencv-python"] = "4.14.0.94+imulyzer.ippfree1"
        versions["opencv"] = "4.14.0"
        registration.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    inventory = []
    for profile in ("torch", "jax"):
        source = evidence / f"final-{profile}"
        env = json.loads((source / "environment.json").read_text(encoding="utf-8"))
        if any(c["restricted"] for c in env["components"]):
            raise ValueError("Restricted upstream package in candidate")
        if any(n["record_matches"] is False for n in env["native_files"]):
            raise ValueError("Candidate binary/RECORD mismatch")
        shutil.copytree(source, target / profile)
        inventory.append({"profile": profile, "components": env["components"],
                          "native_files": env["native_files"]})
    shutil.copytree(native / "licenses", target / "native-notices")
    shutil.copy2(native / "matches.json", target / "native-origins.json")
    comparisons = target / "synthetic-comparison"
    comparisons.mkdir()
    for name in ("opencv-comparison.json",):
        shutil.copy2(evidence / name, comparisons / name)
    shutil.copytree(evidence / "opencv-ippfree", comparisons / "ippfree-inference")
    source_records = json.loads((non_neural / "sources/source-manifest.json").read_text(encoding="utf-8"))
    selected = {
        name: record for name, record in source_records.items()
        if name.startswith(("opencv-4.", "opencv_python-4.", "opencv-ffmpeg-build-bd941",
                            "opencv-wrapper-6b640", "opencv-ffmpeg-complete-", "ffmpeg-n7.1.",
                            "openh264-", "libvpx-", "aom-", "mingw-w64-", "tapnet-", "ade-"))
    }
    if not any(n.startswith("ffmpeg-n7.1.") for n in selected):
        raise ValueError("Missing reviewed OpenCV FFmpeg source set")
    sources = target / "sources"
    sources.mkdir()
    for name, record in selected.items():
        source = non_neural / "sources" / name
        if Path(name).name != name or sha(source) != record["sha256"]:
            raise ValueError("Source archive name/hash mismatch")
        shutil.copy2(source, sources / name)
        if sha(sources / name) != record["sha256"]:
            raise ValueError("Source copy mismatch")
    (sources / "source-manifest.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    app = Path(__file__).resolve().parents[1]
    for name in ("build_opencv_ipp_free_wheel.ps1", "build_opencv_relink_probe.ps1",
                 "cmake/opencv-ipp-free-wheel-version.patch", "cmake/FindFFMPEG.cmake"):
        destination = target / "build-recipes" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(app / "scripts" / name, destination)
    for name in ("NEURAL_LICENSE_REVIEW_2026-09-30.md", "OPTIONAL_TRACKERS_RELEASE_TODO.md",
                 "LGPL_LIBRARY_REPLACEMENT.md", "NON_NEURAL_LICENSE_REVIEW_2026-09-30.md"):
        shutil.copy2(app / "docs" / name, target / name)
    (target / "dependency-inventory.json").write_text(json.dumps(inventory, indent=2) + "\n",
                                                       encoding="utf-8")
    lines = ["# Neural candidate notices", "", "NOT CLEARED FOR PUBLIC DISTRIBUTION.", "",
             "Final inventories supersede the profiles' initial OpenCV 5 staging records.", "",
             "- [Release findings and remaining gates](NEURAL_LICENSE_REVIEW_2026-09-30.md)",
             "- [Native vendor archive correspondence](native-origins.json)",
             "- [Verified matching OpenCV/FFmpeg source archives](sources/source-manifest.json)", "",
             "TAPNet code and model notices are in each profile's tapnet/LICENSE and README.md.",
             "Python's full licence is in each profile's python/LICENSE.txt.", ""]
    for profile in inventory:
        lines += [f"## {profile['profile']} profile", ""]
        for component in profile["components"]:
            lines += [f"### {component['name']} {component['version']}", ""]
            for item in component["notices"]:
                # The probe stores copied notice paths relative to its evidence root.
                notice = item.get("path") or item.get("file")
                if notice:
                    lines.append(f"- [{Path(notice).name}]({profile['profile']}/{notice})")
            lines += [f"Upstream metadata: https://pypi.org/project/{component['name']}/", ""]
    (target / "THIRD_PARTY_NOTICES.md").write_text("\n".join(lines), encoding="utf-8")
    (root / "README.md").write_text(
        "# Internal TAP candidate - not a public release\n\n"
        "Contains isolated Torch/CUDA and JAX/CPU profiles, eight checkpoint configurations, "
        "and relative runtime registrations. CoTracker3/SpatialTrackerV2 upstream code, "
        "weights and runtimes are not included.\n\n"
        "The final runtime OpenCV is 4.14.0.94+imulyzer.ippfree1. Its eight synthetic "
        "prediction comparisons are exact; this is not a full article reproduction or "
        "clean-Windows qualification. Original profile staging inventories are historical; "
        "licensing/dependency-inventory.json and files-final.json describe this candidate.\n\n"
        "Do not publish while the gates in licensing/NEURAL_LICENSE_REVIEW_2026-09-30.md remain open. "
        "For explicit local testing only, set CERVICAL_IMU_NEURAL_RUNTIME_ROOT to this pack's "
        "runtimes directory for the child app process; never replace the research registrations. "
        "Final public-pack installation must be qualified after the repository/session copy.\n",
        encoding="utf-8",
    )
    files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and p.name != "files-final.json"}
    (root / "files-final.json").write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
    summary = {"files": len(files), "source_archives": len(selected), "release_cleared": False,
               "final_manifest_sha256": sha(root / "files-final.json")}
    (evidence / "candidate-finalization.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                         encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "evidence", "native", "non-neural"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    finish(args.root.resolve(), args.evidence.resolve(), args.native.resolve(), args.non_neural.resolve())
