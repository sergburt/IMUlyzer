"""Bounded real-runtime cache smoke test; synthetic data, never user annotations.

Run explicitly with the app Python. Requires an already validated TAPNext++
runtime; never downloads/installs models or runs the experiment video.
"""

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from cervical_imu_lab.video.backends.neural_protocol import load_runtime_manifest
from cervical_imu_lab.video.backends.tapnext import TAPNextTracker
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile
from cervical_imu_lab.video.processing_log import CURRENT, ProcessingLog


def main():
    runtime = load_runtime_manifest("tapnext")
    if runtime is None:
        raise RuntimeError("A validated TAPNext++ runtime is required")
    root = Path(tempfile.mkdtemp(prefix="cervical-tapnext-cache-verification-"))
    os.environ["CERVICAL_IMU_TAPNEXT_CACHE_ROOT"] = str(root / "cache")
    texture = np.random.default_rng(42).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    frames = np.stack([np.roll(texture, i, axis=1) for i in range(8)])
    initial = [HolderEdge(f"S{i + 1}", (10. + i * 10, 60.), (10. + i * 10, 40.), frame_index=0)
               for i in range(8)]
    profile = HolderGeometryProfile(name="synthetic verification", edge_height_mm=20.,
                                   center_offset_parallel_mm=1., center_offset_normal_mm=3.)
    reviewed = {2: [replace(initial[0], frame_index=2)], 4: [replace(initial[0], frame_index=4)]}
    context = {"source_sha256": sha256(frames.tobytes()).hexdigest(),
               "preprocessing": {"kind": "synthetic_cache_verification"},
               "sensor_ids": [e.sensor_id for e in initial]}
    timings, results = {}, {}
    for name, reuse in (("cold", True), ("warm", True), ("edited", True), ("edited_fresh", False)):
        if name == "edited":
            reviewed[2] = [replace(reviewed[2][0], lower_xy=(11., 60.), upper_xy=(11., 40.))]
        token = CURRENT.set(ProcessingLog(root / name, "application"))
        started = perf_counter()
        try:
            results[name] = TAPNextTracker(runtime=runtime).track(
                frames, initial, profile, frame_indices=np.arange(8), timestamps_s=np.arange(8) * .1,
                reviewed_keyframes=reviewed, cache_context=context, reuse_pass_cache=reuse)
        finally:
            CURRENT.reset(token)
        timings[name] = perf_counter() - started
    fields = ("endpoints_xy", "centers_xy", "orientation_rad", "confidence", "valid", "endpoint_observed",
              "observation_source")
    for left, right in (("cold", "warm"), ("edited", "edited_fresh")):
        for field in fields:
            np.testing.assert_array_equal(getattr(results[left], field), getattr(results[right], field))
        for field in ("raw_model_tracks_xy", "model_point_visibility", "model_point_confidence"):
            np.testing.assert_array_equal(results[left].metadata[field], results[right].metadata[field])
        for a, b in zip(results[left].metadata["tapnext_correction_passes"],
                        results[right].metadata["tapnext_correction_passes"], strict=True):
            for field in ("raw_model_tracks_xy", "model_point_visibility", "model_point_confidence"):
                np.testing.assert_array_equal(a[field], b[field])
    audit = {name: dict(result.metadata["worker_metadata"]["pass_cache"]) for name, result in results.items()}
    assert audit["warm"]["computed_passes"] == 0
    assert 0 < audit["edited"]["computed_passes"] < audit["cold"]["computed_passes"]
    print(json.dumps({"status": "passed", "exact_array_equality": True, "diagnostics": str(root),
                      "wall_seconds": timings,
                      "passes": {name: {k: row[k] for k in ("reused_passes", "computed_passes", "loaded_model_count")}
                                 for name, row in audit.items()}}, indent=2))


if __name__ == "__main__":
    main()
