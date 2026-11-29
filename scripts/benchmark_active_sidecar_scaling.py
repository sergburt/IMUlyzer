"""Bounded synthetic active-sidecar restore scaling; never accesses user sessions.

Run with PYTHONPATH=src;tests. Four fixtures are generated in temporary folders;
each is read by a fresh subprocess, then read once more in that process. Neither
pass is OS-cache cold. Geometry is explicitly analytical, never STEP-derived.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from time import perf_counter

import numpy as np
from test_video_model3d_sidecar import _asset, _registration, _tracking

from cervical_imu_lab.ui.model3d_viewer import Model3DSeriesPoseProvider
from cervical_imu_lab.video.model3d import (
    AnalyticalHolderSpec,
    OverlapSensitivityConfiguration,
    OverlapThresholds,
    build_analytical_holder_mesh,
    build_model_overlap_report,
    build_video_driven_pose_series,
    save_model3d_bundle_zip,
    workflow,
)
from cervical_imu_lab.video.model3d.assets import holder_mesh_content_sha256


def exact_tree(value):
    """All stored fields, dtype/shape/raw bytes and metadata—not a reduced scientific hash."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays unsupported by benchmark fingerprint")
        return {"dtype": value.dtype.str, "shape": list(value.shape),
                "bytes_sha256": hashlib.sha256(value.tobytes()).hexdigest()}
    if isinstance(value, np.generic):
        return exact_tree(value.item())
    if isinstance(value, Enum):
        return [type(value).__name__, exact_tree(value.value)]
    if is_dataclass(value):
        return {field.name: exact_tree(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): exact_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [exact_tree(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite": repr(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(type(value).__name__)


def fingerprint(value):
    encoded = json.dumps(exact_tree(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def subdivide(mesh, levels):
    vertices, faces = mesh.vertices_mm, mesh.faces
    for _ in range(levels):
        triangles = vertices[faces]
        a, b, c = (triangles[:, index] for index in range(3))
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        triangles = np.concatenate((np.stack((a, ab, ca), 1), np.stack((ab, b, bc), 1),
                                    np.stack((ca, bc, c), 1), np.stack((ab, bc, ca), 1)))
        vertices, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
        faces = inverse.reshape(-1, 3)
    return replace(mesh, vertices_mm=vertices, faces=faces,
                   mesh_sha256=holder_mesh_content_sha256(vertices, faces),
                   metadata={**mesh.metadata, "synthetic_subdivision_levels": levels})


def sample_provider(bundle):
    provider = Model3DSeriesPoseProvider(bundle.poses, bundle.overlap, cad_asset=bundle.cad_asset)
    samples = []
    for index in sorted({0, 2, len(bundle.poses.frame_indices) - 1}):
        samples.append(provider.frame_for(frame_index=index, pts=index, timestamp_s=index / 10))
    return samples


def create_fixture(root, frames, levels):
    base = _tracking()
    updates = {field.name: np.take(getattr(base, field.name), np.arange(frames) % 3, axis=0)
               for field in fields(base) if isinstance(getattr(base, field.name), np.ndarray)}
    updates.update(frame_indices=np.arange(frames), timestamps_s=np.arange(frames) / 10,
                   metadata={"benchmark": "synthetic active-sidecar storage", "not_experimental": True})
    tracking = replace(base, **updates)
    asset = _asset(root)
    mesh = subdivide(build_analytical_holder_mesh(
        AnalyticalHolderSpec(width_mm=10, height_mm=20, depth_mm=2), asset_sha256=asset.asset_sha256), levels)
    poses = build_video_driven_pose_series(
        tracking, asset, _registration(), source_video_sha256="a" * 64,
        presentation_pts=tuple(range(frames)), presentation_time_base_s=.1, presentation_start_pts=0)
    thresholds = OverlapThresholds()
    sensitivity = OverlapSensitivityConfiguration(enabled=False)
    report = build_model_overlap_report(poses, mesh, thresholds=thresholds,
                                        sensitivity_configuration=sensitivity,
                                        acquisition_image_size_px=(100, 100))
    bundle = workflow.Model3DDiagnosticBundle(
        "b" * 64, "a" * 64, (100, 100), asset, mesh, poses, report)
    path = save_model3d_bundle_zip(bundle, root / "sidecar.zip")
    expected = {"bundle_fingerprint": fingerprint(bundle),
                "provider_fingerprint": fingerprint(sample_provider(bundle)),
                "bundle_sha256": bundle.bundle_sha256,
                "missing_observations": int((~poses.measurement_valid).sum()),
                "unavailable_pairs": int((~report.pair_available).sum()),
                "frames": frames, "triangles": len(mesh.faces), "vertices": len(mesh.vertices_mm),
                "artifact_bytes": path.stat().st_size,
                "expanded_array_bytes": sum(getattr(value, field.name).nbytes
                    for value in (mesh, poses, report) for field in fields(value)
                    if isinstance(getattr(value, field.name), np.ndarray))}
    (root / "expected.json").write_text(json.dumps(expected), encoding="utf-8")
    return expected


def memory():
    """OS process high-water mark includes imports; never called an isolated allocation peak."""
    if os.name != "nt":
        import resource
        return {"rss_bytes": None,
                "process_peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                    *[(name, ctypes.c_size_t) for name in (
                        "peak_working", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged",
                        "pagefile", "peak_pagefile", "private")]]
    process = ctypes.windll.kernel32.GetCurrentProcess
    process.restype = wintypes.HANDLE
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not query(process(), ctypes.byref(counters), counters.cb):
        raise OSError("Could not query process memory")
    return {"rss_bytes": int(counters.working), "process_peak_bytes": int(counters.peak_working)}


def read_fixture(root):
    expected = json.loads((root / "expected.json").read_text(encoding="utf-8"))
    names = ("HolderMesh", "holder_mesh_content_sha256", "load_video_driven_pose_series_npz",
             "load_model_overlap_report_npz", "verify_model_overlap_csv_bundle")
    originals = {name: getattr(workflow, name) for name in names}
    stages, passes = {}, []
    def timed(name):
        def invoke(*args, **kwargs):
            start = perf_counter()
            try:
                return originals[name](*args, **kwargs)
            finally:
                stages[name] = stages.get(name, 0.) + perf_counter() - start
        return invoke
    try:
        for name in names:
            setattr(workflow, name, timed(name))
        for label in ("fresh_process_first_read_after_write", "same_process_warm_repeat"):
            stages.clear()
            before = memory()
            start = perf_counter()
            restored = workflow.load_model3d_bundle_zip(
                root / "sidecar.zip", expected_source_video_sha256="a" * 64, require_real_step_mesh=False)
            loaded_s = perf_counter() - start
            start = perf_counter()
            frames = sample_provider(restored)
            provider_s = perf_counter() - start
            after = memory()
            assert fingerprint(restored) == expected["bundle_fingerprint"]
            assert fingerprint(frames) == expected["provider_fingerprint"]
            assert restored.bundle_sha256 == expected["bundle_sha256"]
            assert int((~restored.poses.measurement_valid).sum()) == expected["missing_observations"]
            assert int((~restored.overlap.pair_available).sum()) == expected["unavailable_pairs"]
            passes.append({"label": label, "load_s": loaded_s, "provider_three_frames_s": provider_s,
                           "load_plus_provider_s": loaded_s + provider_s, "components_s": dict(stages),
                           "archive_mesh_io_manifest_finalization_s": loaded_s - sum(stages.values()),
                           "memory_before": before, "memory_after": after,
                           "all_values_missingness_settings_provenance_equal": True})
            del frames, restored
    finally:
        for name, original in originals.items():
            setattr(workflow, name, original)
    return {**expected, "passes": passes, "os_cold_cache_measured": False,
            "qt_canvas_restore_measured": False, "mesh_origin": "analytical_fallback_not_step_geometry"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--read", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.read:
        print(json.dumps(read_fixture(args.read), sort_keys=True))
        return
    cases = ((12, 1),) if args.smoke else ((128, 0), (128, 4), (2048, 0), (2048, 4))
    for frames, levels in cases:
        with tempfile.TemporaryDirectory(prefix="cervical-sidecar-scaling-") as temporary:
            root = Path(temporary)
            start = perf_counter()
            create_fixture(root, frames, levels)
            prepared_s = perf_counter() - start
            run = subprocess.run([sys.executable, __file__, "--read", str(root)],
                                 check=True, capture_output=True, text=True, timeout=120)
            record = json.loads(run.stdout)
            record["fixture_generation_and_save_s"] = prepared_s
            print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
