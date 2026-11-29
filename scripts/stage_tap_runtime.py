"""Create an isolated internal TAP runtime candidate, never a cleared release.

Run with the source runtime Python. Copy an explicit distribution allowlist using
RECORD ownership, not the shared environment. No pip installs, restricted models,
registration changes, licence acceptance, or publication. Portable interpreter
is downloaded from python.org; matching sources/notices still require review.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as metadata
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path
from urllib.request import urlopen

TORCH = (
    "torch", "torchvision", "numpy", "pillow", "einops", "einshape", "dm-tree",
    "absl-py", "attrs", "wrapt", "filelock", "fsspec", "jinja2", "markupsafe",
    "mpmath", "networkx", "sympy", "typing-extensions", "tqdm", "colorama",
    "opencv-python-headless",
)
JAX = ("jax", "jaxlib", "dm-haiku", "numpy", "scipy", "ml-dtypes", "opt-einsum",
       "absl-py", "jmp", "tabulate", "einops", "chex", "optax", "toolz",
       "typing-extensions", "opencv-python")

# Inference-only package, not a general-purpose Torch/profiling SDK. These exact
# optional binaries were excluded in an eight-configuration real inference test
# with identical outputs and no host DLL fallback. Do not extend this by name.
OPTIONAL_CUDA_EXCLUSIONS = {
    "torch/lib/nvperf_host.dll": "2e27b0e4444b8fc3737668c8965a042d47912a4287540bf31705de58fa84b081",
    "torch/lib/cusolverMg64_11.dll": "e4131f30f911e19ab4afc3a65cc6aba52d0be16e1a52d0ff4e10432d70e30114",
    "torch/lib/nvToolsExt64_1.dll": "0fe54f1b80ad3e44da2a3d9f0956e7c3903029d6319689ce1c4068f7a20932f3",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(profile, output, repository, app_root, opencv_site=None):
    if output.exists():
        raise FileExistsError("Candidate must be a new path")
    distributions = [metadata.distribution(n) for n in (TORCH if profile == "torch" else JAX)]
    if opencv_site:
        replacement = [d for d in metadata.distributions(path=[str(opencv_site)])
                       if d.metadata["Name"].lower().replace("_", "-") == "opencv-python"]
        if len(replacement) != 1 or replacement[0].version != "4.14.0.94+imulyzer.ippfree1":
            raise ValueError("Expected the reviewed IPP-free OpenCV distribution")
        distributions = [d for d in distributions if not d.metadata["Name"].startswith("opencv-")]
        distributions += replacement
    planned = {}
    excluded = []
    for dist in distributions:
        site = Path(dist.locate_file("")).resolve()
        for item in dist.files or []:
            source = Path(dist.locate_file(item)).resolve()
            if not source.is_relative_to(site) or not source.is_file() or "__pycache__" in source.parts:
                continue  # Do not transplant environment-specific launcher scripts/bytecode.
            target = source.relative_to(site)
            if target.as_posix() in OPTIONAL_CUDA_EXCLUSIONS:
                expected = OPTIONAL_CUDA_EXCLUSIONS[target.as_posix()]
                if sha(source) != expected:
                    raise ValueError(f"Optional CUDA binary changed; review again: {target}")
                excluded.append({"path": target.as_posix(), "sha256": expected})
                continue
            if source.suffix == ".pth":
                raise ValueError(f"Executable path hook requires explicit review: {source.name}")
            if target in planned and planned[target][0] != source:
                raise ValueError(f"Conflicting file owners: {target}")
            planned[target] = (source, dist.metadata["Name"])
    required = sum(p.stat().st_size for p, _ in planned.values()) + 300_000_000
    if shutil.disk_usage(output.parent).free < required + 3_000_000_000:
        raise ValueError("Insufficient disk space with 3 GB safety reserve")
    if subprocess.check_output(["git", "-C", str(repository), "status", "--porcelain", "-uno"], text=True):
        raise ValueError("Model repository has tracked modifications")
    output.mkdir()
    version = sys.version.split()[0]
    url = f"https://www.python.org/ftp/python/{version}/python-{version}-embed-amd64.zip"
    archive = output / "python-embed.zip"
    with urlopen(url, timeout=90) as response, archive.open("xb") as stream:
        shutil.copyfileobj(response, stream)
    python_root = output / "python"
    python_root.mkdir()
    with zipfile.ZipFile(archive) as package:
        for name in package.namelist():
            if not (python_root / name).resolve().is_relative_to(python_root.resolve()):
                raise ValueError("Unsafe interpreter archive path")
        package.extractall(python_root)
    files = []
    for relative, (source, owner) in sorted(planned.items()):
        target = python_root / "Lib" / "site-packages" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        digest = sha(target)
        if digest != sha(source):
            raise ValueError(f"Copy mismatch: {relative}")
        files.append({"path": target.relative_to(output).as_posix(), "sha256": digest, "owner": owner})
    # Export only tracked TAP Python package and licence/readme, no .git,
    # benchmarks, example videos, untracked checkpoints or local modifications.
    with tempfile.TemporaryDirectory(prefix="imulyzer-tap-source-") as temporary:
        tar_path = Path(temporary) / "tapnet.tar"
        subprocess.run(["git", "-C", str(repository), "archive", "--format=tar", "-o", str(tar_path),
                        "HEAD", "tapnet", "LICENSE", "README.md", "pyproject.toml"], check=True)
        with tarfile.open(tar_path) as package:
            package.extractall(output / "tapnet", filter="data")
    # Parse the existing worker-source list without importing the GUI/dependencies.
    import ast
    protocol = app_root / "src/cervical_imu_lab/video/backends/neural_protocol.py"
    tree = ast.parse(protocol.read_text(encoding="utf-8"))
    worker_files = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "WORKER_SOURCE_FILES" for t in n.targets))
    for name in worker_files:
        target = output / "worker_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(app_root / "src" / name, target)
    pth = next(python_root.glob("python*._pth"))
    standard = f"python{sys.version_info.major}{sys.version_info.minor}.zip"
    pth.write_text(f"{standard}\n.\nLib/site-packages\n../worker_source\n../tapnet\nimport site\n",
                   encoding="utf-8")
    report = {
        "status": "internal candidate; NOT cleared for distribution", "profile": profile,
        "python_url": url, "python_archive_sha256": sha(archive),
        "repository_commit": subprocess.check_output(["git", "-C", str(repository), "rev-parse", "HEAD"],
                                                     text=True).strip(),
        "components": [{"name": d.metadata["Name"], "version": d.version} for d in distributions],
        "owned_files": files,
        "omitted_optional_cuda_files": excluded,
        "restricted_tracker_packages_included": False,
        "open_gates": ["native licence/source review", "package relocation/inference",
                       "final clean Windows test deferred", "distributor/rightsholder approval"],
    }
    (output / "candidate.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    manifest = {p.relative_to(output).as_posix(): sha(p) for p in sorted(output.rglob("*")) if p.is_file()}
    (output / "files.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"candidate": str(output), "files": len(manifest), "components": len(distributions)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("torch", "jax"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--app-root", type=Path, required=True)
    parser.add_argument("--opencv-site", type=Path, help="Use the reviewed IPP-free OpenCV installation")
    args = parser.parse_args()
    stage(args.profile, args.output.resolve(), args.repository.resolve(), args.app_root.resolve(),
          args.opencv_site.resolve() if args.opencv_site else None)
