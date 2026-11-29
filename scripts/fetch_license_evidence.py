"""Explicit maintenance command: fetch versioned upstream legal/build evidence.

Never called by a build. Review and commit generated files; normal collection
validates their hashes offline. These files are not complete corresponding source.
"""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

RAW = "https://raw.githubusercontent.com/"
PYAV_BUILD = "PyAV-Org/pyav-ffmpeg/a71bf9279f7a4659154b68ba6783e89be460bcd5/"
EVIDENCE = [
    (
        "pyside6",
        "6.11.0",
        "LGPL-3.0-only.txt",
        "license text",
        "pyside/pyside-setup/v6.11.0/LICENSES/LGPL-3.0-only.txt",
    ),
    (
        "pyside6",
        "6.11.0",
        "GPL-3.0-only.txt",
        "license text",
        "pyside/pyside-setup/v6.11.0/LICENSES/GPL-3.0-only.txt",
    ),
    ("vqf", "2.1.2", "MIT.txt", "license text", "dlaidig/vqf/v2.1.2/LICENSES/MIT.txt"),
    ("vqf", "2.1.2", "vqf.pyx.txt", "source copyright evidence", "dlaidig/vqf/v2.1.2/vqf/vqf.pyx"),
    (
        "av",
        "18.1.0",
        "vendor-selection.json",
        "source build provenance",
        "PyAV-Org/PyAV/v18.1.0/scripts/ffmpeg-latest.json",
    ),
    ("av", "18.1.0", "ffmpeg.patch.txt", "source build provenance", PYAV_BUILD + "patches/ffmpeg.patch"),
    ("av", "18.1.0", "pkg.py.txt", "source build provenance", PYAV_BUILD + "scripts/pkg.py"),
    (
        "av",
        "18.1.0",
        "build-ffmpeg.py.txt",
        "source build provenance",
        PYAV_BUILD + "scripts/build-ffmpeg.py",
    ),
]


def fetch(output: Path):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Evidence output must be new/empty")
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for component, version, filename, role, url in EVIDENCE:
        url = RAW + url
        with urlopen(url, timeout=30) as response:
            content = response.read(2_000_001)
            if len(content) > 2_000_000:
                raise ValueError("Unexpectedly large upstream evidence file")
        destination = output / component / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
        manifest.append(
            {
                "component": component,
                "version": version,
                "role": role,
                "path": destination.relative_to(output).as_posix(),
                "source_url": url,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Fetched {len(manifest)} upstream evidence files. Review before release.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    fetch(parser.parse_args().output)
