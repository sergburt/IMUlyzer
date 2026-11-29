"""Fetch explicitly requested official tracker assets without replacing existing models.

Downloads are verified against the storage server's content length and MD5,
then given a local SHA-256 identity. This does not qualify a runtime: a separate
inference smoke test is required before registration.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ASSETS = {
    "tapir_checkpoint_panning.pt": "https://storage.googleapis.com/dm-tapnet/tapir_checkpoint_panning.pt",
    "causal_tapir_checkpoint.npy": "https://storage.googleapis.com/dm-tapnet/causal_tapir_checkpoint.npy",
    "causal_bootstapir_checkpoint.pt": "https://storage.googleapis.com/dm-tapnet/bootstap/causal_bootstapir_checkpoint.pt",
    "tapnextpp_512.ckpt": "https://storage.googleapis.com/gresearch/tapnextpp/tapnextpp_512.ckpt",
    "tapnext_ckpt.npz": "https://storage.googleapis.com/dm-tapnet/tapnext/tapnext_ckpt.npz",
    "bootstapnext_ckpt.npz": "https://storage.googleapis.com/dm-tapnet/tapnext/bootstapnext_ckpt.npz",
}


def download(root: Path, name: str, url: str) -> dict:
    target = root / name
    partial = target.with_suffix(target.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"Refusing to overwrite partial download: {partial}")
    digest = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    size = 0
    with urlopen(url, timeout=90) as response:
        expected_length = int(response.headers["Content-Length"])
        hashes = ",".join(response.headers.get_all("x-goog-hash", []))
        expected_md5 = next(
            (item.strip()[4:] for item in hashes.split(",") if item.strip().startswith("md5=")), None
        )
        if expected_md5 is None:
            raise RuntimeError("Official storage did not provide an MD5 transfer integrity check")
        if target.exists():
            source = target.open("rb")
            destination = None
        else:
            source = response
            destination = partial.open("xb")
        try:
            while block := source.read(8 * 1024 * 1024):
                digest.update(block)
                md5.update(block)
                size += len(block)
                if destination:
                    destination.write(block)
        finally:
            if destination:
                destination.close()
            if source is not response:
                source.close()
    if size != expected_length or base64.b64encode(md5.digest()).decode() != expected_md5:
        raise RuntimeError(f"Download integrity mismatch for {name}; partial retained")
    if not target.exists():
        partial.rename(target)
    record = {
        "filename": name,
        "url": url,
        "path": str(target),
        "bytes": size,
        "sha256": digest.hexdigest(),
        "storage_md5_verified": True,
    }
    print(json.dumps(record), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--assets", nargs="+", choices=tuple(ASSETS), default=list(ASSETS)[:4])
    args = parser.parse_args()
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        selected = ((name, ASSETS[name]) for name in args.assets)
        records = list(pool.map(lambda item: download(root, *item), selected))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
