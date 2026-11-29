"""Bounded installed-GPU smoke with held-out synthetic motion, not clinical accuracy.

Writes only a fresh temporary directory. Does not touch videos, sessions, runtime
manifests or checkpoints. Requires an already installed TAPNext++ runtime.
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
from cervical_imu_lab.video.backends.tapnext import TAPNextTracker, tapnext_baseline_view
from cervical_imu_lab.video.backends.tapnext_corrections import BASELINE_FIELDS
from cervical_imu_lab.video.manual_validation import compare_tracking_to_reviewed_edges
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile
from cervical_imu_lab.video.processing_log import CURRENT, ProcessingLog


def main():
    runtime = load_runtime_manifest("tapnext")
    if runtime is None:
        raise RuntimeError("A validated TAPNext++ runtime is required")
    root = Path(tempfile.mkdtemp(prefix="cervical-tapnext-forward-verification-"))
    os.environ["CERVICAL_IMU_TAPNEXT_CACHE_ROOT"] = str(root / "cache")
    texture = np.random.default_rng(42).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    frames = np.stack([np.roll(texture, i, axis=1) for i in range(8)])
    initial = [HolderEdge(f"S{i + 1}", (10. + i * 10, 60.), (10. + i * 10, 40.), frame_index=0)
               for i in range(8)]

    def truth(frame, holder):
        edge = initial[holder]
        return replace(edge, frame_index=frame,
                       lower_xy=(edge.lower_xy[0] + frame, edge.lower_xy[1]),
                       upper_xy=(edge.upper_xy[0] + frame, edge.upper_xy[1]))

    reviewed = {2: [truth(2, 0)], 4: [truth(4, 0)], 3: [truth(3, 1)]}
    anchors = {(frame, e.sensor_id) for frame, edges in reviewed.items() for e in edges}
    holdout = {frame: {initial[h].sensor_id: truth(frame, h) for h in range(8)
                       if (frame, initial[h].sensor_id) not in anchors}
               for frame in (1, 3, 5, 6)}
    profile = HolderGeometryProfile(name="synthetic verification", edge_height_mm=20.,
                                   center_offset_parallel_mm=1., center_offset_normal_mm=3.)
    context = {"source_sha256": sha256(frames.tobytes()).hexdigest(),
               "preprocessing": {"kind": "synthetic_forward_verification"},
               "sensor_ids": [e.sensor_id for e in initial]}
    results, measurements = {}, {}
    for name, mode, reuse in (
            ("bidirectional", "forward_backward", True),
            ("forward_cold", "forward_only", True),
            ("forward_warm", "forward_only", True),
            ("forward_edited", "forward_only", True),
            ("forward_edited_fresh", "forward_only", False)):
        if name == "forward_edited":
            edge = reviewed[2][0]
            reviewed[2] = [replace(edge, lower_xy=(edge.lower_xy[0] + 1, 60.),
                                   upper_xy=(edge.upper_xy[0] + 1, 40.))]
        token = CURRENT.set(ProcessingLog(root / name, "application"))
        started = perf_counter()
        try:
            result = TAPNextTracker(runtime=runtime).track(
                frames, initial, profile, frame_indices=np.arange(8), timestamps_s=np.arange(8) * .1,
                reviewed_keyframes=reviewed, correction_mode=mode,
                cache_context=context, reuse_pass_cache=reuse)
        finally:
            CURRENT.reset(token)
        elapsed = perf_counter() - started
        results[name] = result
        report = compare_tracking_to_reviewed_edges(
            result, holdout, comparison_role="held_out_analytic_synthetic_motion_not_human_review")
        audit = result.metadata["worker_metadata"]["pass_cache"]
        measurements[name] = {
            "wall_seconds": elapsed,
            "cache": {key: audit[key] for key in ("computed_passes", "reused_passes", "loaded_model_count")},
            "held_out_synthetic_error": dict(report.summary),
        }
        print(json.dumps({"completed": name, **measurements[name]}), flush=True)
    for left, right in (("forward_cold", "forward_warm"), ("forward_edited", "forward_edited_fresh")):
        for field in BASELINE_FIELDS:
            np.testing.assert_array_equal(getattr(results[left], field), getattr(results[right], field))
        for a, b in zip(results[left].metadata["tapnext_correction_passes"],
                        results[right].metadata["tapnext_correction_passes"], strict=True):
            for field in ("raw_model_tracks_xy", "model_point_visibility", "model_point_confidence"):
                np.testing.assert_array_equal(a[field], b[field])
    for field in BASELINE_FIELDS:
        np.testing.assert_array_equal(getattr(tapnext_baseline_view(results["bidirectional"]), field),
                                      getattr(tapnext_baseline_view(results["forward_cold"]), field))
    assert measurements["forward_warm"]["cache"]["computed_passes"] == 0
    assert measurements["forward_edited"]["cache"]["computed_passes"] == 1
    summary = {"status": "passed", "exact_cached_fresh_equality": True, "diagnostics": str(root),
               "measurements": measurements,
               "limitations": "Eight synthetic frames. Human independent-review validation still required; "
                               "these are not real-video accuracy or hour-long runtime estimates."}
    (root / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
