"""Collect redistribution evidence, not legal clearance. No network or pip installs.

Run with the interpreter used to build the application. Output must be a new
directory. Installed dependencies are candidates, not proof of binary inclusion.
Use --bundle-root after building to separately inventory actual native files.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata as metadata
import json
import re
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

APP_ROOT = Path(__file__).resolve().parents[1]
NATIVE_SUFFIXES = {".dll", ".pyd", ".so", ".dylib", ".exe"}
FONT_SUFFIXES = {".ttf", ".otf", ".woff", ".woff2"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def license_file(path: Path) -> bool:
    name = path.name.lower()
    return path.suffix.lower() not in {".pyc", ".pyo", ".py", ".xml", ".sha256", ".sha512"} and (
        re.match(r"^(licen[cs]e(?:ref)?|copying|copyright|notice|authors)([._-]|$)", name) is not None
        or name in {"ftl.txt", "gplv2.txt", "gplv3.txt", "readme.ijg", "readme.freetype"}
    )


def public_url(value: str) -> str | None:
    """Do not publish local paths, embedded credentials, or URL query tokens."""
    try:
        parsed = urlsplit(value.strip())
        if parsed.scheme not in {"https", "http"} or not parsed.hostname:
            return None
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            return None
        return parsed.geturl()
    except ValueError:
        return None


def isolated_environment() -> bool:
    config = Path(sys.prefix) / "pyvenv.cfg"
    if sys.prefix == sys.base_prefix or not config.is_file():
        return False
    return bool(
        re.search(
            r"^include-system-site-packages\s*=\s*false\s*$",
            config.read_text(encoding="utf-8"),
            re.I | re.M,
        )
    )


def dependency_closure(requirements, lookup=metadata.distribution):
    """Respect version constraints and markers, including transitive extras."""
    pending = [Requirement(item) for item in requirements]
    found, extras_seen, issues = {}, {}, []
    while pending:
        req = pending.pop(0)
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        name = canonicalize_name(req.name)
        try:
            dist = lookup(req.name)
        except metadata.PackageNotFoundError:
            issues.append(f"Missing dependency: {name}")
            continue
        if req.specifier and not req.specifier.contains(dist.version, prereleases=True):
            issues.append(f"Version mismatch: {name} {dist.version}, needs {req.specifier}")
        requested_extras = set(req.extras) | {""}
        old_extras = extras_seen.get(name, set())
        if requested_extras <= old_extras:
            continue
        extras_seen[name] = old_extras | requested_extras
        found[name] = dist
        for dependency in dist.requires or []:
            child = Requirement(dependency)
            if child.marker is None or any(
                child.marker.evaluate({"extra": extra}) for extra in extras_seen[name]
            ):
                child.marker = None  # Already evaluated in the parent's extra context.
                pending.append(child)
    return found, sorted(set(issues))


def copy_evidence(source: Path, output: Path, component: str) -> dict:
    content_hash = digest(source)
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", source.name)
    relative = Path("licenses") / component / f"{content_hash[:16]}-{name}"
    destination = output / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(source.read_bytes())
    return {"path": relative.as_posix(), "sha256": content_hash}


def collect_distribution(name, dist, output):
    meta = dist.metadata
    declared = meta.get("License-Expression") or meta.get("License") or "NOT DECLARED"
    urls = [meta.get("Home-page", "")]
    urls.extend(item.split(",", 1)[-1].strip() for item in meta.get_all("Project-URL", []))
    component = {
        "name": name,
        "version": dist.version,
        "declared_license": declared,
        "project_urls": sorted({url for item in urls if (url := public_url(item))}),
        "license_files": [],
        "native_files": [],
        "fonts": [],
        "scope": "installed dependency candidate; not proof of shipment",
        "review": "unreviewed; declarations do not cover every embedded library",
    }
    base = Path(dist.locate_file("")).resolve()
    declared_notices = set(meta.get_all("License-File", []))
    for record in dist.files or []:
        source = Path(dist.locate_file(record)).resolve()
        # Wheel RECORDs sometimes point outside site-packages (entry-point scripts).
        # Do not copy arbitrary files or disclose absolute paths from RECORD.
        if not source.is_relative_to(base) or not source.is_file():
            continue
        relative = source.relative_to(base).as_posix()
        parts = Path(relative).parts
        wheel_notice = (len(parts) > 2 and parts[0].endswith(".dist-info") and parts[1] == "licenses"
                        and "/".join(parts[2:]) in declared_notices)
        if wheel_notice or license_file(source):
            component["license_files"].append(
                {
                    "installed_record": relative,
                    **copy_evidence(source, output, name),
                }
            )
        if source.suffix.lower() in NATIVE_SUFFIXES | FONT_SUFFIXES:
            key = "fonts" if source.suffix.lower() in FONT_SUFFIXES else "native_files"
            component[key].append({"path": relative, "sha256": digest(source), "size": source.stat().st_size})
    return component


def collect_models(root: Path, output: Path):
    """Inventory optional external runtimes; copy notices, never weights/code."""
    models = []
    for manifest in sorted(root.glob("*/manifest.json")):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        backend = str(data.get("backend_id", "unknown"))
        entry = {
            key: data.get(key)
            for key in (
                "backend_id",
                "model_variant",
                "repository_commit",
                "checkpoint_sha256",
                "runtime_versions",
                "license_notice",
            )
        }
        entry["repository_url"] = public_url(str(data.get("repository_url", "")))
        entry["scope"] = "external runtime; NOT included by the application build scripts"
        checkpoint = Path(data.get("checkpoint_path", ""))
        actual = digest(checkpoint) if checkpoint.is_file() else None
        entry["checkpoint_actual_sha256"] = actual
        entry["checkpoint_matches"] = bool(actual and actual == entry["checkpoint_sha256"])
        entry["review"] = "runtime dependency licenses and checkpoint origin require review"
        entry["license_files"] = []
        repository = Path(data.get("repository_root", ""))
        if repository.is_dir() and data.get("repository_root"):
            safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", backend)
            for file in sorted(repository.iterdir()):
                if file.is_file() and license_file(file):
                    entry["license_files"].append(copy_evidence(file, output, f"model-{safe_id}"))
        models.append(entry)
    return models


def upstream_evidence(root, output, components):
    index = root / "manifest.json"
    if not index.is_file():
        return []
    versions = {item["name"]: item["version"] for item in components}
    evidence = []
    for item in json.loads(index.read_text(encoding="utf-8")):
        if versions.get(item["component"]) != item["version"]:
            continue  # Never silently apply notices for another version.
        source = (root / item["path"]).resolve()
        if not source.is_relative_to(root.resolve()) or digest(source) != item["sha256"]:
            raise ValueError("Upstream evidence path/hash validation failed")
        evidence.append(
            {
                **item,
                **copy_evidence(source, output, "upstream-" + item["component"]),
                "scope": "upstream text/build evidence; NOT complete corresponding source",
            }
        )
    return evidence


def video_evidence():
    import av

    result = {"library_versions": av.library_versions}
    libraries = sorted((Path(av.__file__).parent.parent / "av.libs").glob("avcodec*.dll"))
    if libraries:
        library = ctypes.CDLL(str(libraries[0]))
        for name in ("license", "configuration"):
            function = getattr(library, "avcodec_" + name)
            function.restype = ctypes.c_char_p
            result[name] = function().decode("utf-8", errors="replace")
    return result


def check_video_configuration(evidence):
    """Reject known unsafe release configurations; passing is not clearance."""
    configuration = str(evidence.get("configuration", ""))
    license_text = str(evidence.get("license", ""))
    if not configuration or not license_text:
        raise ValueError("Cannot establish the PyAV FFmpeg configuration/license; inspect before packaging.")
    flags = set(configuration.split())
    if "--enable-nonfree" in flags:
        raise ValueError("FFmpeg enables nonfree components; redistribution requires separate resolution.")
    gpl_codec = bool(flags & {"--enable-libx264", "--enable-libx265"})
    if gpl_codec and "--enable-gpl" not in flags:
        raise ValueError("FFmpeg enables x264/x265 without GPL configuration; use the audited replacement.")
    if "--enable-gpl" in flags and "LGPL" in license_text.upper():
        raise ValueError("FFmpeg's GPL configuration and LGPL runtime declaration conflict.")


def collect(output: Path, bundle_root=None, runtime_root=None, probe_video=False):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be empty/new; use a new audit directory to preserve evidence.")
    output.mkdir(parents=True, exist_ok=True)
    project = tomllib.loads((APP_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirements = list(project["dependencies"])
    for extra in ("orientation", "model3d"):
        requirements.extend(project["optional-dependencies"][extra])
    distributions, issues = dependency_closure(requirements)
    inventory = {
        "schema_version": 1,
        "release_status": "BLOCKED - technical evidence only",
        "application_license_declared": project["license"],
        "python_version": sys.version.split()[0],
        "isolated_environment": isolated_environment(),
        "scope": "installed application dependency closure plus optional final bundle scan",
        "components": [
            collect_distribution(name, dist, output) for name, dist in sorted(distributions.items())
        ],
        "issues": issues,
        "external_models": [],
        "bundle_native_files": [],
        "bundle_scanned": bundle_root is not None,
        "limitations": [
            "Not an SPDX/CycloneDX SBOM or legal clearance; all entries require review.",
            "Static native dependencies and unrecorded vendored assets are not discovered reliably.",
            "Build tools, compiler runtime provenance and exact source archives require separate review.",
            "Metadata source URLs are discovery links, not corresponding-source delivery.",
        ],
    }
    inventory["upstream_evidence"] = upstream_evidence(
        APP_ROOT / "docs" / "third_party_evidence", output, inventory["components"]
    )
    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if python_license.is_file():
        inventory["python_license"] = copy_evidence(python_license, output, "python")
    else:
        issues.append("Python runtime license file was not found.")
    for component in inventory["components"]:
        if not component["license_files"] and not any(
            item["component"] == component["name"] and item["role"] == "license text"
            for item in inventory["upstream_evidence"]
        ):
            issues.append(f"No installed license text found: {component['name']}")
        if component["name"].startswith(("pyside6", "shiboken6")):
            issues.append(f"Review Qt open-source license texts and module notices: {component['name']}")
    if not inventory["isolated_environment"]:
        issues.append("Build environment is not an isolated virtual environment.")
    if runtime_root:
        inventory["external_models"] = collect_models(runtime_root, output)
    if probe_video:
        inventory["pyav_ffmpeg"] = video_evidence()
    if bundle_root:
        bundle_root = bundle_root.resolve()
        if not bundle_root.is_dir():
            raise ValueError("Bundle root does not exist")
        owners = {}
        for component in inventory["components"]:
            for file in component["native_files"]:
                owners.setdefault(file["sha256"], []).append(component["name"])
        for file in sorted(bundle_root.rglob("*")):
            if (
                file.is_file()
                and not file.is_relative_to(output.resolve())
                and file.suffix.lower() in NATIVE_SUFFIXES
            ):
                checksum = digest(file)
                inventory["bundle_native_files"].append(
                    {
                        "path": file.relative_to(bundle_root).as_posix(),
                        "sha256": checksum,
                        "size": file.stat().st_size,
                        "exact_installed_hash_matches": owners.get(checksum, []),
                        "review": "unreviewed; hash match is not license clearance",
                    }
                )
    inventory["issues"] = sorted(set(issues))
    (output / "dependency-inventory.json").write_text(
        json.dumps(inventory, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Third-party notices — evidence package",
        "",
        "**NOT CLEARED FOR RELEASE.** Generated from installed dependency metadata.",
        "This is not a substitute for exact-source delivery or legal review.",
        "Copyright and complete license statements are preserved verbatim in the linked files.",
        "The application license and dataset license are separate; this package grants neither.",
        "",
        "See THIRD_PARTY_SOURCES.md for unresolved obligations and release gates.",
        "",
    ]
    for component in inventory["components"]:
        lines.extend(
            [
                f"## {component['name']} {component['version']}",
                "",
                "Installed dependency candidate; shipment must be verified.",
                "",
                "Metadata declaration (not a compatibility determination):",
                "",
                "```text",
                component["declared_license"],
                "```",
                "",
            ]
        )
        lines.extend(f"- [{item['installed_record']}]({item['path']})" for item in component["license_files"])
        lines.extend(["", *component["project_urls"], ""])
    if inventory.get("python_license"):
        lines.extend(["## Python", "", f"[Python license]({inventory['python_license']['path']})", ""])
    if inventory["upstream_evidence"]:
        lines.extend(
            [
                "## Versioned upstream license and build evidence",
                "",
                "Not complete corresponding source; build scripts/patches are provenance evidence.",
                "",
            ]
        )
        for item in inventory["upstream_evidence"]:
            lines.append(f"- [{item['component']} {item['version']}: {item['role']}]({item['path']})")
            lines.append(f"  Upstream: {item['source_url']}")
        lines.append("")
    for model in inventory["external_models"]:
        lines.extend(
            [
                f"## External model: {model['backend_id']} / {model['model_variant']}",
                "",
                model["scope"],
                "",
                str(model.get("license_notice", "")),
                "",
            ]
        )
        lines.extend(f"- [Upstream notice]({item['path']})" for item in model["license_files"])
        lines.append("")
    (output / "THIRD_PARTY_NOTICES.md").write_text("\n".join(lines), encoding="utf-8")
    policy = APP_ROOT / "docs" / "THIRD_PARTY_SOURCES.md"
    (output / policy.name).write_bytes(policy.read_bytes())
    for source, name in (
        (APP_ROOT / "LICENSE", "APPLICATION_LICENSE.txt"),
        (APP_ROOT / "NOTICE", "APPLICATION_NOTICE.txt"),
        (APP_ROOT / "LICENSE_SCOPE.md", "LICENSE_SCOPE.md"),
        (APP_ROOT / "docs/GPU_RUNTIME_TERMS.md", "GPU_RUNTIME_TERMS.md"),
    ):
        (output / name).write_bytes(source.read_bytes())
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundle-root", type=Path)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--probe-video", action="store_true")
    parser.add_argument("--check-environment", action="store_true")
    parser.add_argument("--check-video-runtime", action="store_true")
    args = parser.parse_args()
    if args.check_environment:
        if not isolated_environment():
            parser.exit(2, "Release builds require a venv with include-system-site-packages=false.\n")
        return
    if args.check_video_runtime:
        try:
            check_video_configuration(video_evidence())
        except (ValueError, OSError) as exc:
            parser.exit(2, str(exc) + "\n")
        print("No known FFmpeg configuration conflict; source/notice review is still required.")
        return
    if args.output is None:
        parser.error("--output is required")
    try:
        result = collect(args.output, args.bundle_root, args.runtime_root, args.probe_video)
    except (ValueError, OSError) as exc:
        parser.exit(2, str(exc) + "\n")
    print(f"Collected {len(result['components'])} dependency candidates; release remains BLOCKED.")


if __name__ == "__main__":
    main()
