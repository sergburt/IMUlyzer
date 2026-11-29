"""Read-only installed TAP inventory and exact checkpoint-origin verification.

Creates evidence only in a new output folder. Never registers a runtime, accepts
licence terms, alters the research environment, or declares legal clearance.
The environment probe intentionally uses only Python's standard library.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata as metadata
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen

TAP_MANIFESTS = (
    "tapir_offline/manifest.json", "bootstapir/manifest.json",
    "tapir_online/manifest.json", "bootstapir_online/manifest.json",
    "tapnext_base/manifest.json", "bootstapnext/manifest.json",
    "tapnext/manifest.json", "tapnext/manifest-512.json",
)
ORIGINS = {
    "tapir_checkpoint_panning.pt": "https://storage.googleapis.com/dm-tapnet/tapir_checkpoint_panning.pt",
    "bootstapir_checkpoint_v2.pt": "https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt",
    "causal_tapir_checkpoint.npy": "https://storage.googleapis.com/dm-tapnet/causal_tapir_checkpoint.npy",
    "causal_bootstapir_checkpoint.pt": (
        "https://storage.googleapis.com/dm-tapnet/bootstap/causal_bootstapir_checkpoint.pt"
    ),
    "tapnext_ckpt.npz": "https://storage.googleapis.com/dm-tapnet/tapnext/tapnext_ckpt.npz",
    "bootstapnext_ckpt.npz": "https://storage.googleapis.com/dm-tapnet/tapnext/bootstapnext_ckpt.npz",
    "tapnextpp_ckpt.pt": "https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt",
    "tapnextpp_512.ckpt": "https://storage.googleapis.com/gresearch/tapnextpp/tapnextpp_512.ckpt",
}
RESTRICTED = {"cotracker", "co-tracker", "spatracker", "spatracker-v2", "spatialtrackerv2"}


def digest(path):
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            sha.update(block)
            md5.update(block)
    return sha.hexdigest(), base64.b64encode(md5.digest()).decode()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def environment(output):
    components = []
    natives = []
    for dist in sorted(metadata.distributions(), key=lambda d: d.metadata.get("Name", "")):
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"].lower())
        component = {
            "name": name, "version": dist.version, "requires": dist.requires or [],
            "licence_declaration": dist.metadata.get("License-Expression") or dist.metadata.get("License"),
            "restricted": name in RESTRICTED, "notices": [], "installed_bytes": 0,
        }
        for item in dist.files or []:
            source = Path(dist.locate_file(item)).resolve()
            if not source.is_file():
                continue
            component["installed_bytes"] += source.stat().st_size
            if re.search(r"license|licence|copying|notice|third.party", source.name, re.I):
                sha, _ = digest(source)
                target = output / "licenses" / name / (sha[:16] + "-" + source.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(source.read_bytes())
                component["notices"].append({"path": target.relative_to(output).as_posix(), "sha256": sha})
            if source.suffix.lower() in {".dll", ".pyd", ".exe"}:
                sha, _ = digest(source)
                record_hash = getattr(item, "hash", None)
                expected = None
                if record_hash and record_hash.mode == "sha256":
                    expected = base64.urlsafe_b64decode(record_hash.value + "==").hex()
                natives.append({
                    "component": name, "path": str(item).replace("\\", "/"),
                    "sha256": sha, "bytes": source.stat().st_size,
                    "record_sha256": expected, "record_matches": sha == expected if expected else None,
                })
        components.append(component)
    save(output / "environment.json", {
        "python": sys.version, "executable": sys.executable,
        "prefix": sys.prefix, "base_prefix": sys.base_prefix,
        "components": components, "native_files": natives,
        "scope": "Installed inputs, not a shipped payload or licence clearance",
    })


def audit(root, output):
    report = {"models": [], "environments": [], "repositories": [], "release_cleared": False}
    interpreters = {}
    repositories = {}
    for relative in TAP_MANIFESTS:
        path = root / relative
        row = {"manifest": relative}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            model = Path(data["checkpoint_path"])
            sha, md5 = digest(model)
            row.update({
                "backend": data["backend_id"], "variant": data["model_variant"],
                "device": data["device"], "options": data.get("model_options", {}),
                "checkpoint": model.name, "bytes": model.stat().st_size, "sha256": sha,
                "manifest_matches": sha == data["checkpoint_sha256"],
                "manifest_sha256": digest(path)[0], "validated_flag": data.get("validated"),
                "repository_commit": data["repository_commit"],
            })
            executable = data["python_executable"]
            tag = interpreters.setdefault(executable, "environment-" + str(len(interpreters) + 1))
            row["environment"] = tag
            repositories[data["repository_root"]] = data["repository_commit"]
            smoke = data.get("model_options", {}).get("installation_smoke_report")
            if smoke and Path(smoke).is_file():
                proof = json.loads(Path(smoke).read_text(encoding="utf-8"))
                row["retained_smoke"] = {
                    "sha256": digest(smoke)[0], "checkpoint_matches": proof.get("checkpoint_sha256") == sha,
                    "cases": [{k: c[k] for k in ("resolution", "seconds") if k in c}
                              for c in proof.get("cases", [])],
                    "scope": "Retained synthetic host inference; not new release qualification",
                }
            url = ORIGINS[model.name]
            row["origin"] = url
            with urlopen(Request(url, method="HEAD"), timeout=60) as response:
                remote_hashes = ",".join(response.headers.get_all("x-goog-hash", []))
                remote_md5 = next((s.strip()[4:] for s in remote_hashes.split(",")
                                   if s.strip().startswith("md5=")), None)
                row["official_object_matches"] = (
                    remote_md5 == md5 and int(response.headers["Content-Length"]) == model.stat().st_size
                )
                row["origin_verification"] = "Local SHA-256 plus official HTTPS object size/MD5"
        except Exception as exc:
            row["error"] = str(exc)
        report["models"].append(row)
        save(output / "audit.json", report)
        print(relative, row.get("manifest_matches"), row.get("official_object_matches"), row.get("error", ""),
              flush=True)
    for repository, expected in repositories.items():
        row = {"registered_path": repository, "expected": expected}
        try:
            head = subprocess.check_output(["git", "-C", repository, "rev-parse", "HEAD"],
                                           text=True, stderr=subprocess.PIPE).strip()
            tracked = subprocess.check_output(["git", "-C", repository, "status", "--porcelain", "-uno"],
                                              text=True, stderr=subprocess.PIPE)
            row.update(actual=head, matches=head == expected, tracked_changes=tracked)
        except subprocess.CalledProcessError as exc:
            row["error"] = exc.stderr.strip()
            row["matches"] = False
        report["repositories"].append(row)
    for executable, tag in interpreters.items():
        destination = output / tag
        destination.mkdir()
        subprocess.run([executable, "-I", str(Path(__file__).resolve()), "--environment", "--output",
                        str(destination)], check=True, timeout=600)
        env = json.loads((destination / "environment.json").read_text(encoding="utf-8"))
        report["environments"].append({
            "id": tag, "components": len(env["components"]), "native_files": len(env["native_files"]),
            "restricted_components": [c["name"] for c in env["components"] if c["restricted"]],
            "native_record_mismatches": [r["path"] for r in env["native_files"]
                                         if r["record_matches"] is False],
        })
        save(output / "audit.json", report)
        print(tag, report["environments"][-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Evidence output must be new/empty")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.environment:
        environment(args.output)
    else:
        root = args.root or Path(os.environ["LOCALAPPDATA"]) / "CervicalIMULab" / "runtimes"
        audit(root, args.output)


if __name__ == "__main__":
    main()
