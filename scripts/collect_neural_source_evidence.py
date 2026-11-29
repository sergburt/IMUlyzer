"""Collect version-pinned source/notice evidence for the staged TAP profiles.

Never installs packages or declares clearance. Reuses only hash-checked archives.
The Torch/JAX git exports do not contain submodules; embedded-library source
correspondence remains a separately recorded review gate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

GIT_SOURCES = {
    "torch": ("pytorch/pytorch", "7269437d655783a26cba32aa88195b741ff496aa"),
    "torchvision": ("pytorch/vision", "df56172e4d5a8d0cd51384273bc6c5747f5ab931"),
    "jaxlib": ("jax-ml/jax", "2d66622450e2c8633cda2307688ef7aa294bd6eb"),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(name, version, output):
    record = {"name": name, "version": version, "status": "incomplete"}
    try:
        if name == "opencv-python":
            return {**record, "status": "reuse reviewed source package",
                    "source": "candidate/licensing/sources/source-manifest.json"}
        if name in GIT_SOURCES:
            repository, commit = GIT_SOURCES[name]
            url = f"https://codeload.github.com/{repository}/tar.gz/{commit}"
            filename, expected = f"{name}-{commit}.tar.gz", None
            record.update(repository_commit=commit, submodules_included=False)
        else:
            metadata_url = f"https://pypi.org/pypi/{quote(name)}/{quote(version)}/json"
            with urlopen(metadata_url, timeout=90) as response:
                metadata = json.load(response)
            (output / "metadata" / f"{name}-{version}.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            source = next(item for item in metadata["urls"] if item["packagetype"] == "sdist")
            url, filename, expected = source["url"], source["filename"], source["digests"]["sha256"]
            record["metadata_url"] = metadata_url
        if Path(filename).name != filename:
            raise ValueError("Unsafe upstream archive name")
        archive = output / "sources" / filename
        if shutil.disk_usage(output).free < 3_000_000_000:
            raise ValueError("Preserve 3 GB free disk reserve")
        if not archive.exists():
            with urlopen(url, timeout=120) as response, archive.open("xb") as stream:
                shutil.copyfileobj(response, stream)
        digest = sha(archive)
        if expected is not None and digest != expected:
            raise ValueError("Published archive SHA-256 mismatch")
        record.update(status="source collected; embedded review separate", url=url,
                      archive=filename, sha256=digest, published_sha256=expected,
                      bytes=archive.stat().st_size, notices=[])
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as package:
                items = [(i.filename, package.read(i)) for i in package.infolist()
                         if not i.is_dir() and is_notice(i.filename) and i.file_size <= 4_000_000]
        else:
            with tarfile.open(archive) as package:
                items = [(i.name, package.extractfile(i).read()) for i in package
                         if i.isfile() and is_notice(i.name) and i.size <= 4_000_000]
        for member, data in items:
            notice_sha = hashlib.sha256(data).hexdigest()
            target = output / "notices" / f"{name}-{version}" / f"{notice_sha[:16]}-{Path(member).name}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(data)
            record["notices"].append({"member": member, "sha256": notice_sha,
                                      "file": target.relative_to(output).as_posix()})
    except Exception as exc:
        record["status"] = "incomplete"
        record["error"] = f"{type(exc).__name__}: {exc}"
    print(f"{name} {version}: {record['status']}; {record.get('error', '')}", flush=True)
    return record


def is_notice(name):
    return re.match(r"^(licen[cs]e|copying|copyright|notice|authors|third.party)([._-]|$)",
                    Path(name).name, re.I) is not None


def collect(candidate, output):
    output.mkdir(parents=True, exist_ok=True)
    for name in ("metadata", "sources", "notices"):
        (output / name).mkdir(exist_ok=True)
    inventory = json.loads((candidate / "licensing/dependency-inventory.json").read_text(encoding="utf-8"))
    versions = sorted({(c["name"].lower(), c["version"]) for p in inventory for c in p["components"]})
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for record in pool.map(lambda item: acquire(*item, output), versions):
            results.append(record)
            (output / "source-manifest.json").write_text(json.dumps({
                "release_cleared": False, "components": results,
                "scope": "exact distribution sources; embedded third-party review is separate",
            }, indent=2) + "\n", encoding="utf-8")
    if any(record.get("error") for record in results):
        raise RuntimeError("Source collection incomplete; inspect source-manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.candidate.resolve(), args.output.resolve())
