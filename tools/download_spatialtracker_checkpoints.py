"""Download two pinned public SpatialTracker checkpoints with bounded HTTP ranges.

Run in the isolated runtime (requires requests). Existing complete files are
verified, never overwritten. Partial files remain resumable on failure. This
downloads data only and never loads models or uploads local material.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

MODELS = {
    "front": {
        "repository": "Yuxihenry/SpatialTrackerV2_Front",
        "revision": "2e7164a93770cb934861d7de579bb81f58ad0b03",
        "files": {
            "config.json": (62, "a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855"),
            "model.safetensors": (
                4631919664, "28c4377fd8bedfa1f43d4e486dfdce84813b8ce3af57ecce27a93f8a5f22b788",
            ),
        },
    },
    "offline": {
        "repository": "Yuxihenry/SpatialTrackerV2-Offline",
        "revision": "76e275b00f9c57dab71d46544df5255d4538106d",
        "files": {
            "config.json": (529, "028d8e6295f6b360c824e375ec82beff58e57395b99b67fff7ccbe1a771aee9a"),
            "model.safetensors": (
                275903760, "f1236958b274867ca9a743303eb2cf48a9d217a7d005e163b45a9ab87ed2e723",
            ),
        },
    },
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_file(session, url, destination, size, expected, deadline):
    if destination.exists():
        if destination.stat().st_size != size or digest(destination) != expected:
            raise ValueError(f"existing file differs from pinned content: {destination}")
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > size:
        raise ValueError(f"partial file exceeds pinned size: {partial}")
    with partial.open("ab") as stream:
        while offset < size:
            if time.monotonic() >= deadline:
                raise TimeoutError("bounded download deadline reached; partial files retained")
            end = min(size - 1, offset + 16 * 1024 * 1024 - 1)
            # Query string separates CDN range cache entries; pinned revision
            # and whole-file digest still establish content identity.
            ranged_url = f"{url}?download=true&range_start={offset}"
            with session.get(
                ranged_url, headers={"Range": f"bytes={offset}-{end}"},
                stream=True, timeout=(15, 30),
            ) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if response.headers.get("Content-Range") != f"bytes {offset}-{end}/{size}":
                        raise ValueError("server returned a different byte range")
                elif response.status_code != 200 or offset != 0 or size > 16 * 1024 * 1024:
                    raise ValueError("server did not honor the bounded range request")
                expected_bytes = end - offset + 1
                received = 0
                for chunk in response.iter_content(1024 * 1024):
                    if time.monotonic() >= deadline:
                        raise TimeoutError("bounded download deadline reached; partial file retained")
                    if received + len(chunk) > expected_bytes:
                        raise ValueError("server sent more bytes than the requested range")
                    stream.write(chunk)
                    received += len(chunk)
                stream.flush()
                if received != expected_bytes:
                    raise OSError("incomplete HTTP range; partial file retained for resume")
                offset += received
            if offset == size or offset % (128 * 1024 * 1024) == 0:
                print(f"{destination.parent.name}/{destination.name}: {offset:,}/{size:,} bytes", flush=True)
    if digest(partial) != expected:
        raise ValueError(f"download SHA-256 mismatch; untrusted partial retained at {partial}")
    # Another process must not have published a different file while downloading.
    if destination.exists():
        raise FileExistsError(f"destination appeared during download: {destination}")
    partial.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=1200)
    args = parser.parse_args()
    if not 0 < args.timeout <= 3600:
        parser.error("timeout must be greater than zero and at most 3600 seconds")
    deadline = time.monotonic() + args.timeout
    evidence = {}
    with requests.Session() as session:
        for key, model in MODELS.items():
            directory = args.directory.resolve() / key
            directory.mkdir(parents=True, exist_ok=True)
            for name, (size, expected) in model["files"].items():
                url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{name}"
                download_file(session, url, directory / name, size, expected, deadline)
            evidence[key] = {"directory": str(directory), **model}
    print(json.dumps({"status": "verified", "models": evidence}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
