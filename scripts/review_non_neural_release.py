"""Reconcile non-neural release notices with the *actual* audited payload.

No package is declared legally cleared. Inputs are hash-checked; previous builds
and evidence are never edited. Neural environments/checkpoints are not accessed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import lzma
import re
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from collect_third_party import digest

QT_SOURCE = {
    "Core": ("qtbase", "src/corelib/"),
    "Gui": ("qtbase", "src/gui/"),
    "Widgets": ("qtbase", "src/widgets/"),
    "Network": ("qtbase", "src/network/"),
    "OpenGL": ("qtbase", "src/opengl/"),
    "OpenGLWidgets": ("qtbase", "src/openglwidgets/"),
    "Test": ("qtbase", "src/testlib/"),
    "Multimedia": ("qtmultimedia", "src/multimedia/"),
    "MultimediaWidgets": ("qtmultimedia", "src/multimediawidgets/"),
    "Svg": ("qtsvg", "src/svg/"),
    "Qml": ("qtdeclarative", "src/qml/"),
    "QmlMeta": ("qtdeclarative", "src/qmlmeta/"),
    "QmlModels": ("qtdeclarative", "src/qmlmodels/"),
    "QmlWorkerScript": ("qtdeclarative", "src/qmlworkerscript/"),
    "Quick": ("qtdeclarative", "src/quick/"),
    "DataVisualization": ("qtdatavis3d", "src/datavisualization/"),
    "Pdf": ("qtwebengine", "src/pdf/"),
    "VirtualKeyboard": ("qtvirtualkeyboard", "src/virtualkeyboard/"),
    "PySide6": ("pyside-setup", "sources/pyside6/libpyside/"),
    "Shiboken6": ("pyside-setup", "sources/shiboken6/libshiboken/"),
}


def checked_path(root, relative, checksum):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or digest(path) != checksum:
        raise ValueError(f"Missing, escaped or altered evidence: {relative}")
    return path


def copy_notice(root, record, destination):
    source = checked_path(root, record["path"], record["sha256"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def archive_files(data):
    """Hash regular members without extracting paths or treating links as files."""
    # Upstream's failed OpenH264 git archive is a valid empty XZ stream, not a TAR.
    if data.startswith(b"\xfd7zXZ\x00") and lzma.decompress(data) == b"":
        return {}
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        result = {}
        for member in archive:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError("Unsafe archive member")
            result[member.name] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
        return result


def review_opencv(source, source_hash, payload):
    if digest(source) != source_hash:
        raise ValueError("Altered OpenCV source archive")
    report = {"archive_sha256": source_hash, "embedded_archives": [], "binary_matches": []}
    with tarfile.open(source) as archive:
        for member in archive:
            if not member.isfile():
                continue
            if "/sources/" in member.name and member.name.endswith(".tar.xz"):
                data = archive.extractfile(member).read()
                files = archive_files(data)
                report["embedded_archives"].append(
                    {
                        "member": member.name,
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "regular_files": len(files),
                        "files": files,
                    }
                )
            elif member.name.endswith("/ffmpeg/opencv_videoio_ffmpeg_64.dll"):
                checksum = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
                report["binary_matches"] = [
                    {"path": item["path"], "sha256": checksum}
                    for item in payload["native_files"]
                    if item["sha256"] == checksum
                ]
    report["empty_nested_archives"] = [
        row["member"] for row in report["embedded_archives"] if row["regular_files"] == 0
    ]
    report["status"] = "vendor source/binary identity verified; rebuild not performed"
    if not report["binary_matches"]:
        raise ValueError("Vendor source package does not contain our plugin binary")
    return report


def qt_headers(sources, manifest, modules):
    output = {}
    for repository in sorted({QT_SOURCE[name][0] for name in modules}):
        archives = [name for name in manifest if name.startswith(repository + "-")]
        if len(archives) != 1:
            raise ValueError(f"Expected one exact source archive for {repository}")
        filename = archives[0]
        source = checked_path(sources, filename, manifest[filename]["sha256"])
        required = [name for name in modules if QT_SOURCE[name][0] == repository]
        with tarfile.open(source) as archive:
            for member in archive:
                if not member.isfile() or not member.name.endswith((".h", ".cpp")):
                    continue
                relative = member.name.split("/", 1)[-1]
                for name in required:
                    if name in output or not relative.startswith(QT_SOURCE[name][1]):
                        continue
                    # Use original Qt headers, not an embedded third-party subtree.
                    if "/3rdparty/" in relative:
                        continue
                    data = archive.extractfile(member).read()
                    header = data[:2048].decode("utf-8", "replace")
                    match = re.search(r"SPDX-License-Identifier:\s*([^\r\n]+)", header)
                    if not match:
                        continue
                    expression = match[1].strip()
                    if not ("LGPL-3.0" in expression or "GPL-3.0" in expression):
                        continue
                    output[name] = {
                        "archive": filename,
                        "archive_sha256": manifest[filename]["sha256"],
                        "representative_member": member.name,
                        "member_sha256": hashlib.sha256(data).hexdigest(),
                        "source_license_expression": expression,
                        "open_source_route": "LGPL-3.0-only"
                        if "LGPL-3.0-only" in expression
                        else "GPL-3.0-only",
                        "scope": "Qt-owned representative source; embedded components retain their licenses",
                    }
                if all(name in output for name in required):
                    break
    return output


def run(previous, supplement, output):
    previous, supplement, output = map(Path, (previous, supplement, output))
    if output.exists():
        raise ValueError("Output must be new; preserve previous evidence")
    payload_path = previous / "final-executable-audit/payload-inventory.json"
    payload = json.loads(payload_path.read_text())
    modules_path = previous / "final-build-module-audit/build-module-inventory.json"
    modules = json.loads(modules_path.read_text())
    bundle = previous / "bundle-final/dist/CervicalIMULab"
    # Make a stale inventory a hard failure, not a successful review of other bits.
    delivery_path = previous / "assembled-delivery-manifest.json"
    delivery = json.loads(delivery_path.read_text())
    for row in delivery["files"]:
        checked_path(bundle, row["path"], row["sha256"])
    for row in payload["native_files"]:
        checked_path(bundle, row["path"], row["sha256"])
    output.mkdir(parents=True)
    report = {
        "release_status": "BLOCKED - tracked gates remain, not a legal approval",
        "neural_trackers": "DEFERRED by user; not inspected or changed in this review",
        "payload_inventory_sha256": digest(payload_path),
        "module_inventory_sha256": digest(modules_path),
        "delivery_manifest_sha256": digest(delivery_path),
        "components": [],
        "fonts": [],
    }
    component_root = previous / "final-build-module-audit"
    for component in modules["components"]:
        item = {key: component[key] for key in ("name", "version", "declared_license")}
        item["notices"] = []
        for notice in component["license_files"]:
            relative = Path("components") / notice["path"]
            copy_notice(component_root, notice, output / relative)
            item["notices"].append({"path": relative.as_posix(), "sha256": notice["sha256"]})
        item["status"] = "exact installed notices retained; native/embedded review separate"
        report["components"].append(item)
    original = json.loads((bundle / "licensing/dependency-inventory.json").read_text())
    python_license = original["python_license"]
    copy_notice(bundle / "licensing", python_license, output / "licenses/Python.txt")
    # Full VQF grant is upstream evidence because its wheel omits a license file.
    for source in (bundle / "licensing/licenses/upstream-vqf").glob("*"):
        target = output / "licenses/vqf" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    source_review = json.loads((previous / "final-source-review/source-review.json").read_text())
    report["source_license_texts"] = []
    for archive in source_review["archives"]:
        for notice in archive["notices"]:
            member = notice["archive_member"]
            if "/LICENSES/" in member or (
                "mingw-w64-libraries/winpthreads/" in member and member.endswith("COPYING")
            ):
                relative = Path("source-notices") / archive["archive"] / Path(notice["path"]).name
                copy_notice(previous / "final-source-review", notice, output / relative)
                report["source_license_texts"].append(
                    {
                        "archive_member": member,
                        "path": relative.as_posix(),
                        "sha256": notice["sha256"],
                    }
                )
    selected = []
    for row in payload["native_files"]:
        match = re.fullmatch(r"PySide6/Qt6(\w+)\.dll", row["path"])
        if match:
            selected.append(match[1])
    unknown = set(selected) - QT_SOURCE.keys()
    if unknown:
        raise ValueError(f"Unmapped Qt modules: {unknown}")
    manifest = json.loads((previous / "sources/source-manifest.json").read_text())
    report["qt_modules"] = qt_headers(previous / "sources", manifest, [*selected, "PySide6", "Shiboken6"])
    report["qt_missing_source_headers"] = sorted(
        set([*selected, "PySide6", "Shiboken6"]) - report["qt_modules"].keys()
    )
    report["qt_gpl_only_modules"] = [
        name for name, row in report["qt_modules"].items() if row["open_source_route"] == "GPL-3.0-only"
    ]
    supplemental = json.loads((supplement / "source-manifest.json").read_text())
    name = "opencv-ffmpeg-complete-33d5aa904ed04725cedd042394227520e49db453.tar.gz"
    report["opencv"] = review_opencv(supplement / name, supplemental[name]["sha256"], payload)
    # Supply the full upstream OpenH264 source already cached, not its empty nested archive.
    header_archive = previous / "sources/openh264-v2.5.0.tar.gz"
    checked_path(previous / "sources", header_archive.name, manifest[header_archive.name]["sha256"])
    with tarfile.open(header_archive) as archive:
        report["opencv"]["openh264_header_repair"] = [
            {"member": member.name, "sha256": hashlib.sha256(archive.extractfile(member).read()).hexdigest()}
            for member in archive
            if member.isfile() and "/codec/api/svc/" in member.name and member.name.endswith(".h")
        ]
    report["microsoft_runtimes"] = [
        {key: row[key] for key in ("path", "sha256", "version")}
        for row in payload["native_files"]
        if row.get("version", {}).get("CompanyName") == "Microsoft Corporation"
    ]
    report["ucrt_dlls_shipped"] = [
        row["path"]
        for row in payload["native_files"]
        if PurePosixPath(row["path"]).name.lower().startswith(("ucrtbase", "api-ms-win-crt-"))
    ]
    for row in payload["files"]:
        if Path(row["path"]).suffix.lower() in {".ttf", ".otf", ".afm"}:
            name = Path(row["path"]).name
            family = (
                "DejaVu"
                if name.startswith("DejaVu")
                else "STIX"
                if name.startswith("STIX")
                else "Computer Modern"
                if name.startswith("cm")
                else "AFM metrics"
            )
            report["fonts"].append(
                {
                    **row,
                    "family": family,
                    "notice_component": "matplotlib"
                    if row["path"].startswith("matplotlib/")
                    else "UNRESOLVED",
                }
            )
    pillow = next(row for row in report["components"] if row["name"] == "pillow")
    pillow_text = (output / pillow["notices"][0]["path"]).read_text(encoding="utf-8")
    report["pillow_vendor_notice_sections"] = re.findall(r"^===== ([^=\r\n]+) =====", pillow_text, re.M)
    report["remaining_gates"] = [
        "Approve project GPLv3 release and Qt GPL-only module choice; no project license is changed here.",
        "Qt vendor build/embedded-feature correspondence and final modified-library qualification.",
        "OpenCV plugin rebuild/relink test with full wrapper source and repaired OpenH264 headers.",
        "Confirm Microsoft redistribution entitlement/terms; signed DLLs alone are not permission.",
        "Finish compiled-feature correspondence for Qt PDF/VTK and all native vendor notices.",
        "Deliver validated sources/notices and test the final portable release on a clean machine.",
    ]
    (output / "review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "qt_modules": len(report["qt_modules"]),
                "qt_missing": report["qt_missing_source_headers"],
                "qt_gpl_only": report["qt_gpl_only_modules"],
                "components": len(report["components"]),
                "fonts": len(report["fonts"]),
                "microsoft_files": len(report["microsoft_runtimes"]),
                "opencv_empty_archives": report["opencv"]["empty_nested_archives"],
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.supplement, args.output)
