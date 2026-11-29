"""Download and hash source artifacts into a resumable, non-destructive audit cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from urllib.request import Request, urlopen


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(root, name, url, expected=None, *, role="upstream source candidate"):
    root = Path(root).resolve()
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("Artifact name must be a basename")
    root.mkdir(parents=True, exist_ok=True)
    target = root / name
    index = root / "source-manifest.json"
    records = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
    if target.exists():
        actual = sha256(target)
        previous = records.get(name, {})
        if actual != (expected or previous.get("sha256")) or previous.get("url", url) != url:
            raise ValueError(f"Existing artifact does not match requested evidence: {name}")
    else:
        temporary = root / (name + ".partial")
        with urlopen(Request(url, headers={"User-Agent": "IMUlyzer-source-audit"}), timeout=60) as response:
            with temporary.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
        actual = sha256(temporary)
        if expected and actual != expected:
            raise ValueError(f"Upstream checksum mismatch: {name}; partial retained for inspection")
        temporary.rename(target)
    records[name] = {
        "url": url,
        "sha256": actual,
        "size": target.stat().st_size,
        "publisher_sha256": expected,
        "role": role,
        "correspondence": "requires verification against shipped binary",
    }
    index.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {name}: {actual}", flush=True)
    return target


def pypi_source(root, project, version):
    with urlopen(f"https://pypi.org/pypi/{project}/{version}/json", timeout=30) as response:
        package = json.load(response)
    candidates = [item for item in package["urls"] if item["packagetype"] == "sdist"]
    if len(candidates) != 1:
        raise ValueError(f"Expected one source distribution for {project} {version}")
    item = candidates[0]
    return download(root, item["filename"], item["url"], item["digests"]["sha256"])


def extract(archive, destination):
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Extraction destination must not exist")
    destination.mkdir(parents=True)
    with tarfile.open(archive) as source:
        source.extractall(destination, filter="data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pypi", nargs=2, metavar=("PROJECT", "VERSION"))
    parser.add_argument("--url")
    parser.add_argument("--name")
    parser.add_argument("--sha256")
    parser.add_argument("--extract", type=Path)
    args = parser.parse_args()
    if args.pypi:
        archive = pypi_source(args.root, *args.pypi)
    else:
        if not args.url or not args.name:
            parser.error("--pypi or both --url and --name are required")
        archive = download(args.root, args.name, args.url, args.sha256)
    if args.extract:
        extract(archive, args.extract)
