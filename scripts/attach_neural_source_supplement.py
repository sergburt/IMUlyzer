"""Attach verified source/notices to the internal TAP candidate, never approve it."""
from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path

from collect_neural_source_evidence import sha


def check_sources(source: Path):
    manifest = json.loads((source / "source-manifest.json").read_text(encoding="utf-8"))
    embedded = json.loads((source / "embedded-manifest.json").read_text(encoding="utf-8"))
    copies = {}
    for item in manifest["components"]:
        if item.get("error") or item["status"] == "incomplete":
            raise ValueError(f"Incomplete source: {item['name']}")
        if "archive" in item:
            copies[item["archive"]] = item["sha256"]
    for item in embedded["archives"]:
        # Proprietary SDK/static-library wheels are audit inputs, NOT sources to
        # redistribute. Only notices/metadata from those archives enter the pack.
        if item["filename"].endswith(".tar.gz"):
            copies[item["filename"]] = item["sha256"]
    for name, expected in copies.items():
        if Path(name).name != name or sha(source / "sources" / name) != expected:
            raise ValueError(f"Source archive name/hash mismatch: {name}")
    return manifest, embedded, copies


def verify_tqdm(root, source, manifest):
    item = next(c for c in manifest["components"] if c["name"] == "tqdm")
    with tarfile.open(source / "sources" / item["archive"]) as archive:
        upstream = {m.name.split("/", 1)[1]: archive.extractfile(m).read() for m in archive
                    if m.isfile() and m.name.endswith(".py")}
    site = root / "profiles/torch/python/Lib/site-packages"
    files = list((site / "tqdm").rglob("*.py"))
    if not files:
        raise ValueError("No installed tqdm source files to compare")
    for path in files:
        if upstream.get(path.relative_to(site).as_posix()) != path.read_bytes():
            raise ValueError(f"Installed tqdm differs from source archive: {path.name}")
    return {"component": "tqdm", "version": item["version"], "matched_python_files": len(files),
            "source_archive": item["archive"], "all_identical": True}


def attach(root, source, evidence, native, torch_environment):
    target = root / "licensing/source-supplement"
    if target.exists():
        raise FileExistsError("Preserve previous source supplement")
    manifest, embedded, copies = check_sources(source)
    coverage = verify_tqdm(root, source, manifest)
    required = sum((source / "sources" / n).stat().st_size for n in copies)
    if shutil.disk_usage(root).free < required + 3_000_000_000:
        raise ValueError("Preserve 3 GB disk reserve")
    env = json.loads((torch_environment / "environment.json").read_text(encoding="utf-8"))
    if any(c["restricted"] for c in env["components"]):
        raise ValueError("Restricted upstream package in candidate")
    if any(n["record_matches"] is False for n in env["native_files"]):
        raise ValueError("Native file differs from package RECORD")
    target.mkdir()
    (target / "sources").mkdir()
    for name, expected in copies.items():
        shutil.copy2(source / "sources" / name, target / "sources" / name)
        if sha(target / "sources" / name) != expected:
            raise ValueError(f"Source copy mismatch: {name}")
    for directory in ("notices", "embedded-notices"):
        shutil.copytree(source / directory, target / directory)
    for name in ("source-manifest.json", "embedded-manifest.json"):
        shutil.copy2(source / name, target / name)
    # Archive manifests retain provenance for audit-only binaries, explicitly
    # distinguished from the source files actually delivered in this directory.
    (target / "delivered-sources.json").write_text(json.dumps(copies, indent=2) + "\n", encoding="utf-8")
    (target / "mpl-source-verification.json").write_text(
        json.dumps(coverage, indent=2) + "\n", encoding="utf-8")
    shutil.copytree(torch_environment, target / "torch-inference-inventory")
    shutil.copytree(native / "licenses", target / "native-notices")
    for name in ("optional-cuda-exclusions-v2.json", "optional-cuda-comparison-v2.json"):
        shutil.copy2(evidence / name, target / name)
    package_inventory = root / "licensing/dependency-inventory.json"
    prior_inventory = json.loads(package_inventory.read_text(encoding="utf-8"))
    for profile in prior_inventory:
        if profile["profile"] == "torch":
            profile["components"] = env["components"]
            profile["native_files"] = env["native_files"]
    package_inventory.write_text(json.dumps(prior_inventory, indent=2) + "\n", encoding="utf-8")
    lines = ["# Neural runtime source availability and supplemental notices", "",
             "Internal candidate; not public-release approval.", "",
             "The `sources/` directory supplies the following version-pinned source archives. "
             "They are available in this package without a separate request. "
             "Retain this directory alongside any permitted binary distribution.", "",
             "MPL-2.0-covered Eigen source is included at the exact XLA build pin; "
             "tqdm's installed Python sources match its source archive (31 files). "
             "Recipients retain the rights granted by those licences, independently of "
             "restrictions on separately licensed NVIDIA/Intel binaries.", "",
             "Source archives include upstream development and optional components; their "
             "presence does not imply those components are compiled into this runtime.", "",
             "| Component | Version | Source |", "| --- | --- | --- |"]
    for item in manifest["components"]:
        archive = item.get("archive")
        link = (f"[{archive}](sources/{archive})" if archive else
                "Reviewed OpenCV/FFmpeg source pack in ../sources/")
        lines.append(f"| {item['name']} | {item['version']} | {link} |")
    lines += ["", "## Embedded components", ""]
    for item in embedded["archives"]:
        lines += [f"### {item['component']} — {item['version']}", "", item["evidence"], ""]
        if item["filename"] in copies:
            lines += [f"[Source archive](sources/{item['filename']})", ""]
        else:
            lines += ["Vendor binary archive is audit-only and is not copied into this source pack.", ""]
        for notice in item["notices"]:
            lines.append(f"- [{Path(notice['file']).name}]({notice['file']})")
        lines.append("")
    lines += ["## Verification boundaries", "",
              "- Exact file hashes: delivered-sources.json.",
              "- Eigen pin: JAX 2d666224 -> XLA dcf304bc -> Eigen ea13a98d; no Eigen patch declared.",
              "- MAGMA's upstream Windows build recipe does not pin the fork commit. "
              "Its retained BSD notice/source snapshot is not a claim of bit-reproducible compilation.",
              "- Intel OpenMP DLLs match the Intel NuGet redistributable, whose licence is "
              "Intel Simplified Software License (October 2022), not the PyPI wheel's developer-tools EULA.",
              "- oneTBB 2023.0 notices supplement Intel's nested-notice reference; "
              "they do not establish an exact embedded OpenMP oneTBB source revision.",
              "- Legacy NVTX, nvperf_host and cusolverMg DLLs are omitted from this inference package.",
              "- Clean Windows/article reproduction and rightsholder approval remain separate gates.", ""]
    (target / "README.md").write_text("\n".join(lines), encoding="utf-8")
    app = Path(__file__).resolve().parents[1]
    shutil.copy2(app / "docs/NEURAL_LICENSE_REVIEW_2026-09-30.md",
                 root / "licensing/NEURAL_LICENSE_REVIEW_2026-09-30.md")
    notices = root / "licensing/THIRD_PARTY_NOTICES.md"
    notices.write_text(notices.read_text(encoding="utf-8") +
                       "\n## Source and native-library supplement\n\n"
                       "[Exact sources, Intel redistribution notices and final inference inventory]"
                       "(source-supplement/README.md). This supplements the original records.\n",
                       encoding="utf-8")
    before = root / "files-final.json"
    shutil.copy2(before, evidence / "files-before-source-supplement.json")
    files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and p.name != "files-final.json"}
    before.write_text(json.dumps(files, indent=2) + "\n", encoding="utf-8")
    result = {"release_cleared": False, "source_archives_delivered": len(copies),
              "static_files": len(files), "manifest_sha256": sha(before), "tqdm_source": coverage,
              "torch_native_files": len(env["native_files"])}
    (evidence / "source-supplement-finalization.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "evidence", "native", "torch-environment"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    attach(args.root.resolve(), args.source.resolve(), args.evidence.resolve(),
           args.native.resolve(), args.torch_environment.resolve())
