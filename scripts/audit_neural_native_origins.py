"""Match installed neural DLLs to official vendor archives; evidence, not clearance.

Downloads read-only vendor redistribution archives, verifies their published
SHA-256, and compares DLL bytes. Extracts licence texts only; does not install,
register, publish, or accept a click-through agreement. Existing downloads may
be reused only after their published digest is checked again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, target, expected=None):
    if not target.exists():
        with urlopen(url, timeout=120) as response, target.open("xb") as stream:
            shutil.copyfileobj(response, stream)
    with target.open("rb") as stream:
        sha = digest(stream)
    if expected and sha != expected:
        raise ValueError(f"Archive digest mismatch: {target}")
    return sha


def audit(environment, output):
    output.mkdir(parents=True, exist_ok=True)
    downloads = output / "downloads"
    downloads.mkdir(exist_ok=True)
    natives = json.loads(environment.read_text(encoding="utf-8"))["native_files"]
    hashes = {}
    for native in natives:
        hashes.setdefault(native["sha256"], []).append(native["path"])
    names = {Path(n["path"]).name.lower() for n in natives}
    archives = []
    base = "https://developer.download.nvidia.com/compute/"
    for family, version, components in (
        ("cuda", "12.6.3", ("cuda_cudart", "cuda_cupti", "cuda_nvrtc", "cuda_nvtx", "libcublas",
                              "libcufft", "libcurand", "libcusolver", "libcusparse", "libnvjitlink")),
        ("cudnn", "9.10.2", ("cudnn",)),
    ):
        url = f"{base}{family}/redist/redistrib_{version}.json"
        path = output / f"{family}-{version}.json"
        fetch(url, path)
        meta = json.loads(path.read_text(encoding="utf-8"))
        for component in components:
            entry = meta[component]
            binary = entry["windows-x86_64"]
            if "cuda12" in binary:
                binary = binary["cuda12"]
            archives.append({"component": component, "version": entry["version"],
                             "url": f"{base}{family}/redist/{binary['relative_path']}",
                             "sha256": binary["sha256"], "metadata_url": url})
    intel_url = "https://pypi.org/pypi/intel-openmp/2026.0.0/json"
    intel_path = output / "intel-openmp-2026.0.0.json"
    fetch(intel_url, intel_path)
    intel = json.loads(intel_path.read_text(encoding="utf-8"))
    wheel = next(w for w in intel["urls"] if "win_amd64" in w["filename"])
    archives.append({"component": "intel-openmp", "version": "2026.0.0",
                     "url": wheel["url"], "sha256": wheel["digests"]["sha256"],
                     "metadata_url": intel_url})
    results = []
    for archive in archives:
        path = downloads / archive["url"].split("/")[-1]
        print(f"Checking {archive['component']} {archive['version']}", flush=True)
        if shutil.disk_usage(downloads).free < 3_000_000_000:
            raise ValueError("Disk reserve reached")
        fetch(archive["url"], path, archive["sha256"])
        record = {**archive, "dlls": [], "notices": []}
        with zipfile.ZipFile(path) as package:
            for item in package.infolist():
                if item.is_dir():
                    continue
                name = Path(item.filename).name
                if name.lower() in names or name.lower().endswith(".dll"):
                    with package.open(item) as stream:
                        sha = digest(stream)
                    record["dlls"].append({"member": item.filename, "sha256": sha,
                                           "matching_installed_paths": hashes.get(sha, [])})
                if re.search(r"license|licence|copying|notice|eula|third.party|redist.*\.txt", name, re.I):
                    data = package.read(item)
                    sha = hashlib.sha256(data).hexdigest()
                    target = output / "licenses" / archive["component"] / (sha[:16] + "-" + name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        target.write_bytes(data)
                    record["notices"].append({"member": item.filename, "sha256": sha,
                                              "file": target.relative_to(output).as_posix()})
        results.append(record)
        (output / "matches.json").write_text(json.dumps({
            "status": "archive correspondence only; not a redistribution grant",
            "archives": results,
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Matched {sum(bool(n['matching_installed_paths']) for n in record['dlls'])} DLLs; "
              f"{len(record['notices'])} notice files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.environment, args.output)
