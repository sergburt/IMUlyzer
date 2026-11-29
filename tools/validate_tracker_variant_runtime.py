"""Bounded real-inference installation smoke; synthetic data, not tracking accuracy.

Only creates a new runtime manifest after all requested resolutions pass. Does
not replace existing manifests/checkpoints or touch manual videos/projects.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np


def loaded_native_modules():
    """Snapshot this process's DLL paths; only a bounded smoke observation."""
    if os.name != "nt":
        return []
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.EnumProcessModulesEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE),
                                         wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
    psapi.EnumProcessModulesEx.restype = wintypes.BOOL
    psapi.GetModuleFileNameExW.argtypes = [wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD]
    psapi.GetModuleFileNameExW.restype = wintypes.DWORD
    process = kernel.GetCurrentProcess()
    capacity = 512
    while True:
        modules = (wintypes.HMODULE * capacity)()
        needed = wintypes.DWORD()
        if not psapi.EnumProcessModulesEx(process, modules, ctypes.sizeof(modules), ctypes.byref(needed), 3):
            raise ctypes.WinError(ctypes.get_last_error())
        if needed.value <= ctypes.sizeof(modules):
            break
        capacity = needed.value // ctypes.sizeof(wintypes.HMODULE) + 32
    paths = []
    for module in modules[:needed.value // ctypes.sizeof(wintypes.HMODULE)]:
        buffer = ctypes.create_unicode_buffer(32768)
        if not psapi.GetModuleFileNameExW(process, module, buffer, len(buffer)):
            raise ctypes.WinError(ctypes.get_last_error())
        paths.append(buffer.value)
    return sorted(set(paths), key=str.casefold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=(
            "tapir", "bootstapir", "tapir_online", "bootstapir_online", "tapnext",
            "tapnext_base", "bootstapnext",
        ),
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--predictions", type=Path,
                        help="Optional new NPZ for dependency replacement comparison")
    parser.add_argument("--register-manifest", type=Path)
    parser.add_argument("--forbid-native-modules", nargs="*", default=[],
                        help="Fail if these DLL basenames are loaded during the smoke snapshot")
    parser.add_argument(
        "--isolated-runtime", type=Path,
        help="Use only the staged runtime's existing import paths; never insert the checkout",
    )
    parser.add_argument(
        "--reuse-report",
        action="store_true",
        help="Reuse accepted same-checkpoint cases after a registration-only failure",
    )
    args = parser.parse_args()
    if args.predictions and (args.predictions.exists() or len(args.resolutions) != 1):
        raise ValueError("Predictions require a new file and exactly one resolution")
    if args.register_manifest and args.register_manifest.exists():
        raise FileExistsError("Refusing to replace an existing runtime manifest")
    if args.isolated_runtime:
        root = args.isolated_runtime.resolve()
        if args.register_manifest:
            raise ValueError("Isolated candidate testing must not register a research runtime")
        if not Path(sys.executable).resolve().is_relative_to(root):
            raise ValueError("Run this test with the candidate interpreter")
        if any(not Path(path).resolve().is_relative_to(root) for path in sys.path):
            raise ValueError("Candidate imports include a path outside its own root")
    else:
        sys.path.insert(0, str(args.repository.resolve()))
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cervical_imu_lab.video.backends.neural_worker import _run_tapir, _run_tapnext, _run_tapnext_original
    from cervical_imu_lab.video.backends.tapir_online import run_jax_tapir_online
    if args.isolated_runtime:
        from cervical_imu_lab.video.backends import neural_worker
        if not Path(neural_worker.__file__).resolve().is_relative_to(root):
            raise ValueError("Worker source was imported from outside the candidate")

    seed_frame = np.random.default_rng(8026).integers(0, 256, (192, 256, 3), dtype=np.uint8)
    frames = np.stack([np.roll(seed_frame, i, axis=1) for i in range(3)])
    queries = np.array(
        [(88 + 12 * side, 24 + 20 * holder) for holder in range(8) for side in range(2)], dtype=np.float64
    )
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    run = (
        run_jax_tapir_online
        if args.backend == "tapir_online"
        else (
            _run_tapnext_original if args.backend in {"tapnext_base", "bootstapnext"}
            else (_run_tapnext if args.backend == "tapnext" else _run_tapir)
        )
    )
    results = []
    if args.reuse_report:
        prior = json.loads(args.report.read_text(encoding="utf-8"))
        if prior.get("backend") != args.backend or prior.get("checkpoint_sha256") != digest.hexdigest():
            raise ValueError("Previous smoke report does not match this backend and checkpoint")
        results = prior["cases"]
    options = dict(
        visibility_threshold=0.5,
        resolution=256,
        timeout_s=3600.0,
        roi_enabled=True,
        roi_margin_px=128,
        roi_min_size_px=256,
    )
    if args.backend in {"tapnext", "tapnext_base", "bootstapnext"}:
        options.update(
            half_precision=False, autocast=args.backend == "tapnext",
            tapnext_support_points_xy=[], tapnext_support_grid_size=0,
        )
    for resolution in args.resolutions:
        if any(case["resolution"] == resolution for case in results):
            print(f"Preserving accepted {args.backend} {resolution} smoke case", flush=True)
            continue
        manifest = SimpleNamespace(
            backend_id=args.backend,
            model_variant={"tapnext": "tapnextpp", "tapnext_base": "tapnext"}.get(args.backend, args.backend),
            checkpoint_path=args.checkpoint.resolve(),
            checkpoint_sha256=digest.hexdigest(),
            device=args.device,
            model_options={**options, "resolution": resolution},
        )
        print(f"Starting {args.backend} {resolution} real inference on {args.device}", flush=True)
        started = perf_counter()
        tracks, visible, confidence, metadata = run(frames, queries, manifest)
        assert tracks.shape == (3, 16, 2), tracks.shape
        assert visible.shape == confidence.shape == (3, 16)
        assert np.isfinite(tracks).all() and np.isfinite(confidence).all()
        assert ((0 <= confidence) & (confidence <= 1)).all()
        assert list(metadata["input_resolution"]) == [resolution, resolution]
        if args.predictions:
            args.predictions.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.predictions, tracks=tracks, visible=visible, confidence=confidence)
        record = dict(
            resolution=resolution,
            seconds=perf_counter() - started,
            visible_samples=int(visible.sum()),
            metadata=metadata,
        )
        if args.backend.endswith("_online") or args.backend in {"tapnext_base", "bootstapnext"}:
            changed_future = frames.copy()
            changed_future[-1] = 255 - changed_future[-1]
            changed_tracks, changed_visible, changed_confidence, _ = run(changed_future, queries, manifest)
            np.testing.assert_allclose(tracks[:2], changed_tracks[:2], rtol=0, atol=1e-5)
            np.testing.assert_array_equal(visible[:2], changed_visible[:2])
            np.testing.assert_allclose(confidence[:2], changed_confidence[:2], rtol=0, atol=1e-6)
            record["future_perturbation_prefix_max_delta_px"] = float(
                np.max(abs(tracks[:2] - changed_tracks[:2]))
            )
        results.append(record)
        native_modules = loaded_native_modules()
        forbidden = {name.casefold() for name in args.forbid_native_modules}
        unexpected = [p for p in native_modules if Path(p).name.casefold() in forbidden]
        if unexpected:
            raise ValueError(f"Excluded DLLs loaded from the host: {unexpected}")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(
                {
                    "backend": args.backend,
                    "checkpoint_sha256": digest.hexdigest(),
                    "synthetic_inference_not_accuracy": True,
                    "isolated_runtime": (str(args.isolated_runtime.resolve())
                                         if args.isolated_runtime else None),
                    "interpreter": sys.executable,
                    "import_paths": list(sys.path),
                    "native_modules_after_inference": native_modules,
                    "forbidden_native_modules": args.forbid_native_modules,
                    "cases": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(json.dumps(record), flush=True)
    versions = {"python": sys.version.split()[0]}
    for name in ("torch", "torchvision", "jax", "jaxlib", "dm-haiku", "numpy", "opencv-python"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    if args.register_manifest:
        commit = subprocess.check_output(
            ["git", "-C", str(args.repository), "rev-parse", "HEAD"], text=True
        ).strip()
        selected_resolution = 256 if 256 in args.resolutions else args.resolutions[0]
        payload = dict(
            protocol_version=1,
            backend_id=args.backend,
            model_variant={"tapnext": "tapnextpp", "tapnext_base": "tapnext"}.get(args.backend, args.backend),
            python_executable=str(Path(sys.executable).resolve()),
            worker_script=str(
                Path(__file__).resolve().parents[1] / "src/cervical_imu_lab/video/backends/neural_worker.py"
            ),
            repository_root=str(args.repository.resolve()),
            repository_url="https://github.com/google-deepmind/tapnet",
            repository_commit=commit,
            checkpoint_path=str(args.checkpoint.resolve()),
            checkpoint_sha256=digest.hexdigest(),
            device=args.device,
            validated=True,
            license_notice="TAPNet software and released checkpoint: Apache-2.0; retain upstream notices.",
            runtime_versions=versions,
            model_options={
                **options,
                "resolution": selected_resolution,
                "installation_smoke_report": str(args.report.resolve()),
                "installation_smoke_resolutions": args.resolutions,
            },
        )
        args.register_manifest.parent.mkdir(parents=True, exist_ok=True)
        with args.register_manifest.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
        print(f"Registered after inference smoke: {args.register_manifest}", flush=True)


if __name__ == "__main__":
    main()
