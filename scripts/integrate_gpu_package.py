"""Connect copied candidates, recipient terms and the existing offline licence viewer."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import subprocess
import os
from pathlib import Path

APP = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def integrate(root):
    terms = root / "terms"
    if terms.exists():
        raise FileExistsError("Preserve existing integration")
    terms.mkdir()
    (terms / "vendor").mkdir()
    docs = []
    for title, source, relative in [
        ("Overview", APP / "docs/GPU_RECIPIENT_TERMS.md", "terms/GPU_RECIPIENT_TERMS.md"),
        ("NVIDIA CUDA", root / "neural/licensing/native-notices/cuda_cudart/e2c71babfd18a8e6-LICENSE", "terms/vendor/CUDA.txt"),
        ("NVIDIA cuDNN", root / "neural/licensing/native-notices/cudnn/295a1b7118d3417f-LICENSE", "terms/vendor/cuDNN.txt"),
        ("Intel", root / "neural/licensing/native-notices/intel-openmp/febfb69a5b058f55-LICENSE.txt", "terms/vendor/Intel.txt"),
        ("Open-source rights", APP / "docs/GPU_LIBRARY_REPLACEMENT.md", "terms/LIBRARY_REPLACEMENT.md"),
    ]:
        destination = root / relative
        shutil.copy2(source, destination)
        docs.append({"title": title, "path": relative, "sha256": sha(destination)})
    (terms / "recipient-terms.json").write_text(json.dumps({"schema": 1, "documents": docs}, indent=2), encoding="utf-8")
    for source, destination in [
        (APP / "release-compliance/gpu-runtime-final/GPU_COMPONENT_TERMS_MAP.json", terms / "GPU_COMPONENT_TERMS_MAP.json"),
        (APP / "docs/GPU_RUNTIME_TERMS.md", terms / "GPU_RUNTIME_TERMS.md"),
        (APP / "scripts/gpu_package_launcher.ps1", root / "IMUlyzer.ps1"),
        (APP / "LICENSE", root / "LICENSE"), (APP / "NOTICE", root / "NOTICE"),
        (APP / "LICENSE_SCOPE.md", root / "LICENSE_SCOPE.md"),
    ]:
        shutil.copy2(source, destination)
    component_map = terms / "GPU_COMPONENT_TERMS_MAP.json"
    mapping = json.loads(component_map.read_text())
    mapping["delivery_limits"] = [
        "Combined portable package includes runtime DLLs, checkpoints and full licence/source packs",
        "Original vendor terms are presented by the package launcher; open-source rights remain separate",
        "Clean-Windows qualification and study migration/reproduction are deferred; no public-release clearance",
    ]
    component_map.write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    # Current main binary already indexes licenses/**. No executable rebuild is
    # needed for the extra notices. Sources remain complete in neural/licensing.
    mirror = root / "app/licensing/licenses/neural-runtime"
    texts = 0
    for source in (root / "neural/licensing").rglob("*"):
        if source.is_file() and source.suffix.lower() in {"", ".md", ".txt", ".json", ".rst"} and source.stat().st_size <= 2 * 1024**2:
            destination = mirror / source.relative_to(root / "neural/licensing")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            texts += 1
    for source in terms.rglob("*"):
        if source.is_file():
            destination = mirror / "recipient" / source.relative_to(terms)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    shutil.copy2(APP / "docs/GPU_RUNTIME_TERMS.md", root / "app/licensing/GPU_RUNTIME_TERMS.md")
    # A new package-level manifest records these additions without rewriting the
    # preserved source-candidate manifest embedded in neural/files-final.json.
    (root / "launcher-source").mkdir()
    shutil.copy2(APP / "scripts/GpuPackageLauncher.cs", root / "launcher-source/GpuPackageLauncher.cs")
    compiler = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    subprocess.run([str(compiler), "/nologo", "/target:winexe", "/platform:anycpu",
                    "/reference:System.Windows.Forms.dll", "/reference:System.Drawing.dll",
                    "/reference:System.Web.Extensions.dll", "/out:" + str(root / "IMUlyzer.exe"),
                    str(root / "launcher-source/GpuPackageLauncher.cs")], check=True)
    (root / "README.md").write_text("""# IMUlyzer GPU-enabled internal release candidate

Run `IMUlyzer.exe` on Windows. Keep `app`, `neural` and `terms` together.
The launcher presents the original NVIDIA/Intel component terms before enabling
the bundled neural runtime. Decline to open the app without it. Reopen terms with
`IMUlyzer.exe --review-terms`; use `--without-neural` for the base application.
Acceptance is recorded locally for this exact terms fingerprint; no telemetry.
The launcher uses Windows .NET Framework 4.x and does not change execution policy
or require PowerShell script execution. Its Apache-licensed source is included.
The optional PowerShell equivalent is for administrators/developers; the EXE is
the normal entry point. Neither launcher is code-signed yet; Windows reputation
or organization policies may require administrator review. Do not disable Windows
security protections. The base app is `app/CervicalIMULab.exe`.

This is a PyInstaller folder-based portable, not a Nuitka build. Python
interpreters, application code and dependencies are bundled: recipients do not
need to install Python, pip packages or a separate CUDA toolkit. Windows x64,
.NET Framework 4.x and a compatible installed NVIDIA driver remain host
prerequisites. It is a multi-file package, not a single-file executable.

Open Help -> User's Guide (F1) for the current offline workflow instructions.
When assembled, the `source/` folder contains a versioned editable application-source
ZIP, tests, build instructions and SHA-256 checksum. Its RELEASE_SNAPSHOT.json
identifies the matching binaries. Extract it elsewhere to develop or rebuild;
editing source does not change the executable. The full development/audit workspace
is separate; required third-party source archives remain in their licensing packs.

Requires Windows x64 and a compatible NVIDIA GPU/installed driver for the seven
CUDA configurations. The TAPIR Online profile uses JAX on CPU. Neither a driver
installer nor a system CUDA toolkit installer is bundled. Models work offline.
TAPNext++ 256 and 512 use different checkpoints; both are included. CoTracker3
and SpatialTrackerV2 code/weights are not included (local installation only).

The main process never imports Torch/JAX; it launches the packaged isolated
worker. Runtime registrations are relative to the package; no original-checkout
path is needed. Cache files and terms receipts go to LocalAppData, not here.
This package is a portable application payload, not a standalone vendor SDK.

About -> Licenses includes the neural text notices. Full source archives and
dependency/native inventories remain in `app/licensing` and `neural/licensing`.
See `terms/GPU_RECIPIENT_TERMS.md` and `terms/LIBRARY_REPLACEMENT.md`. Vendor
restrictions do not replace rights granted for Apache/LGPL/MPL/other components.

The original neural README/reports/manifests are retained as historical baseline
evidence. Their older uncompleted-copy/licence-decision remarks do not describe
this integration. Use the repository's RELEASE_AUDIT.md and final integration
report for current status. Historical tests are not new integration test passes.

Clean-Windows qualification, study session/results migration and full article
reproduction are deferred. No participant videos, measurement corpus, scientific
session or saved RUN is included. Existing user-profile app settings can point
to a previous session library: do not treat opening those as a migration test.
This candidate is not yet qualified for public release.
""", encoding="utf-8")
    print(json.dumps({"neural_text_notices_indexed": texts, "terms_documents": len(docs), "root": str(root)}))


def inventory(root, evidence):
    files = [{"path": p.relative_to(root).as_posix(), "sha256": sha(p), "size": p.stat().st_size}
             for p in sorted(root.rglob("*")) if p.is_file()]
    (evidence / "combined-package-manifest.json").write_text(json.dumps({"release_cleared": False, "files": files}, indent=2), encoding="utf-8")
    app_files = [{**r, "path": r["path"][4:]} for r in files if r["path"].startswith("app/")]
    (evidence / "integrated-app-manifest.json").write_text(json.dumps({"files": app_files}, indent=2), encoding="utf-8")
    print(json.dumps({"combined_files": len(files), "bytes": sum(r["size"] for r in files), "app_files": len(app_files)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    if args.inventory:
        inventory(args.root.resolve(), args.inventory.resolve())
    else:
        integrate(args.root.resolve())
