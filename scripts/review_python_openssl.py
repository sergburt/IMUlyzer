"""Retain exact OpenSSL attribution and bind it to the audited Python DLLs."""

from __future__ import annotations

import argparse
import ctypes
import json
import tarfile
from pathlib import Path

from collect_third_party import digest


def review(sources, payload_root, payload_inventory, output):
    sources, payload_root, output = map(Path, (sources, payload_root, output))
    if output.exists():
        raise ValueError("Use a new output directory")
    filename = "openssl-3.0.16.tar.gz"
    manifest = json.loads((sources / "source-manifest.json").read_text())
    expected = manifest[filename]
    if digest(sources / filename) != expected["sha256"]:
        raise ValueError("OpenSSL source hash mismatch")
    inventory = json.loads(Path(payload_inventory).read_text())
    records = {row["path"]: row for row in inventory["native_files"]}
    binaries = []
    for name in ("libcrypto-3.dll", "libssl-3.dll"):
        checksum = digest(payload_root / name)
        if checksum != records[name]["sha256"]:
            raise ValueError(f"Audited binary changed: {name}")
        binaries.append({"path": name, "sha256": checksum})
    # Absolute DLL path and an explicit dependency directory; no PATH search.
    import os

    with os.add_dll_directory(str(payload_root.resolve())):
        crypto = ctypes.CDLL(str((payload_root / binaries[0]["path"]).resolve()))
        crypto.OpenSSL_version.argtypes = [ctypes.c_int]
        crypto.OpenSSL_version.restype = ctypes.c_char_p
        version = crypto.OpenSSL_version(0).decode()
    if not version.startswith("OpenSSL 3.0.16 "):
        raise ValueError(f"Unexpected runtime version: {version}")
    output.mkdir(parents=True)
    notices = []
    with tarfile.open(sources / filename) as archive:
        for name in ("LICENSE.txt", "README.md", "AUTHORS.md", "ACKNOWLEDGEMENTS.md"):
            member = "openssl-openssl-3.0.16/" + name
            target = output / name
            target.write_bytes(archive.extractfile(member).read())
            notices.append({"member": member, "path": name, "sha256": digest(target)})
        separate_notices = [m.name for m in archive if m.isfile() and Path(m.name).name.startswith("NOTICE")]
    report = {
        "scope": "exact source attribution and audited runtime version; not bit-identical build proof",
        "runtime_version": version,
        "source": {"archive": filename, **expected},
        "binaries": binaries,
        "retained_notices": notices,
        "separate_notice_files_in_source": separate_notices,
        "python_build_reference": "https://github.com/python/cpython/blob/v3.12.10/PCbuild/python.props",
    }
    (output / "review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(version, "— attribution retained; no separate NOTICE file in exact source")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "payload-root", "payload-inventory", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    review(args.sources, args.payload_root, args.payload_inventory, args.output)
