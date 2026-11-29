"""Collect build-pinned embedded-library evidence without installing anything.

This is an evidence collector, not a redistribution approval. In particular,
the PyTorch NVTX mirror is build provenance, not an NVIDIA licence grant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

from audit_neural_native_origins import fetch
from collect_neural_source_evidence import is_notice

XLA_COMMIT = "dcf304bc5dca1932b99f740b911dbd73631a1a69"
XLA_SHA256 = "4c89ecfff5a662a6edfb4e2d403fedf55be40a3a0079e3c2f8ba47b37c16eaab"


def collect(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    downloads = output / "sources"
    downloads.mkdir(exist_ok=True)
    records = []
    jobs = [
        {"component": "xla", "version": XLA_COMMIT,
         "url": f"https://codeload.github.com/openxla/xla/tar.gz/{XLA_COMMIT}",
         "filename": f"xla-{XLA_COMMIT}.tar.gz", "published_sha256": XLA_SHA256,
         "evidence": "JAX exact source third_party/xla/revision.bzl"},
        {"component": "legacy-nvtx", "version": "unversioned PyTorch build mirror",
         "url": "https://ossci-windows.s3.us-east-1.amazonaws.com/builder/NvToolsExt.7z",
         "filename": "NvToolsExt.7z", "published_sha256": None,
         "evidence": "PyTorch exact source .ci/pytorch/windows/internal/cuda_install.bat"},
        {"component": "intel-openmp-redist", "version": "2026.0.0.944",
         "url": "https://api.nuget.org/v3-flatcontainer/intelopenmp.redist.win/2026.0.0.944/intelopenmp.redist.win.2026.0.0.944.nupkg",
         "filename": "intelopenmp.redist.win.2026.0.0.944.nupkg", "published_sha256": None,
         "evidence": "Intel publisher NuGet redistributable package; must compare DLLs to candidate"},
        {"component": "magma-windows", "version": "03c96c558111279c2cadff87e2d797b4e6804a5f",
         "url": "https://codeload.github.com/ptrblck/magma_win/tar.gz/03c96c558111279c2cadff87e2d797b4e6804a5f",
         "filename": "magma-windows-03c96c558111279c2cadff87e2d797b4e6804a5f.tar.gz",
         "published_sha256": None,
         "evidence": ("Torch Windows recipe names this MAGMA 2.5.4 fork without pinning; "
                      "retained snapshot is notice evidence, not a proven binary build commit")},
        {"component": "torch-onednn", "version": "03c022d3ffdcee958cfacbe720048e725fdf644c",
         "url": "https://codeload.github.com/oneapi-src/oneDNN/tar.gz/03c022d3ffdcee958cfacbe720048e725fdf644c",
         "filename": "onednn-03c022d3ffdcee958cfacbe720048e725fdf644c.tar.gz", "published_sha256": None,
         "evidence": "Exact oneDNN commit reported by candidate torch.__config__.show()"},
    ]
    for name, version in (("mkl-static", "2026.0.0"), ("mkl-include", "2026.0.0"),
                          ("tbb", "2023.0.0")):
        url = f"https://pypi.org/pypi/{name}/{version}/json"
        with urlopen(url, timeout=90) as response:
            metadata = json.load(response)
        (output / f"{name}-{version}.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        wheel = next(w for w in metadata["urls"] if "win_amd64" in w["filename"])
        jobs.append({"component": name, "version": version, "url": wheel["url"],
                     "filename": wheel["filename"], "published_sha256": wheel["digests"]["sha256"],
                     "metadata_url": url,
                     "evidence": (("Supplementary nested notices: MKL 2026.0.0 requires tbb-devel 2023.*; "
                                   "not a binary match to embedded OpenMP code")
                                  if name == "tbb" else
                                  ("Torch runtime reports MKL 2026.0 build 20260401; "
                                   "Windows recipe installs unpinned MKL wheels"))})
    for job in jobs:
        if shutil.disk_usage(output).free < 3_000_000_000:
            raise ValueError("Preserve 3 GB free disk reserve")
        path = downloads / job["filename"]
        print(f"Collecting {job['component']}", flush=True)
        record = {**job, "sha256": fetch(job["url"], path, job["published_sha256"]),
                  "bytes": path.stat().st_size, "notices": []}
        members = []
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                members = [(m.filename, archive.read(m)) for m in archive.infolist()
                           if not m.is_dir() and m.file_size < 4_000_000
                           and (is_notice(m.filename) or "redist" in Path(m.filename).name.lower())]
                if job["component"] == "intel-openmp-redist":
                    record["dlls"] = [
                        {"member": m.filename, "sha256": hashlib.sha256(archive.read(m)).hexdigest()}
                        for m in archive.infolist() if m.filename.lower().endswith(".dll")]
                    members.extend((m.filename, archive.read(m)) for m in archive.infolist()
                                   if m.filename.lower().endswith((".nuspec", ".md")))
        elif path.name.endswith(".tar.gz"):
            with tarfile.open(path) as archive:
                members = [(m.name, archive.extractfile(m).read()) for m in archive
                           if m.isfile() and m.size < 4_000_000 and is_notice(m.name)]
                if job["component"] == "xla":
                    member = f"xla-{XLA_COMMIT}/third_party/eigen3/workspace.bzl"
                    workspace = archive.extractfile(member).read()
                    commit = re.search(rb'EIGEN_COMMIT = "([a-f0-9]{40})"', workspace)[1].decode()
                    expected = re.search(rb'EIGEN_SHA256 = "([a-f0-9]{64})"', workspace)[1].decode()
                    # The build's verified mirror avoids dependence on GitLab availability.
                    url = f"https://storage.googleapis.com/mirror.tensorflow.org/gitlab.com/libeigen/eigen/-/archive/{commit}/eigen-{commit}.tar.gz"
                    jobs.append({"component": "eigen", "version": commit, "url": url,
                                 "filename": f"eigen-{commit}.tar.gz", "published_sha256": expected,
                                 "evidence": f"XLA {XLA_COMMIT} eigen3/workspace.bzl; no patches declared"})
                    members.append(("eigen-workspace.bzl", workspace))
        elif path.name.endswith(".7z"):
            # Read individual members through Windows bsdtar; never extract to disk.
            dll = subprocess.check_output(["tar", "-xOf", str(path), "bin/x64/nvToolsExt64_1.dll"])
            record["dll_sha256"] = hashlib.sha256(dll).hexdigest()
            header = subprocess.check_output(["tar", "-xOf", str(path), "include/nvToolsExt.h"])
            members.append(("nvToolsExt-header-notice.txt", header.split(b"*/", 1)[0] + b"*/\n"))
            record["permission_status"] = (
                "Header refers to a separate NVIDIA agreement; archive has no full EULA")
        for member, data in members:
            sha = hashlib.sha256(data).hexdigest()
            target = output / "embedded-notices" / job["component"] / f"{sha[:16]}-{Path(member).name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(data)
            record["notices"].append({"member": member, "sha256": sha,
                                      "file": target.relative_to(output).as_posix()})
        records.append(record)
        (output / "embedded-manifest.json").write_text(json.dumps({
            "release_cleared": False, "scope": "embedded provenance, not redistribution permission",
            "archives": records,
        }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    collect(parser.parse_args().output.resolve())
