"""Real installed TAPNext++ correction execution smoke, never accuracy validation.

This diagnostic creates only its explicitly requested new output directory. It
never changes recordings, runtime manifests, checkpoints or annotation sessions.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from time import perf_counter


def _exercise(output: Path) -> dict:
    from dataclasses import replace

    import numpy as np

    from cervical_imu_lab.video.backends.neural_protocol import isolated_worker_command
    from cervical_imu_lab.video.backends.registry import get_backend
    from cervical_imu_lab.video.backends.tapnext import tapnext_baseline_view
    from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile
    from cervical_imu_lab.video.persistence import _jsonable, export_tracking_results

    def assert_equal(actual, expected, label):
        if not np.array_equal(actual, expected, equal_nan=True):
            raise AssertionError(f"TAPNext diagnostic array mismatch: {label}")

    texture = np.random.default_rng(420).integers(0, 256, (320, 320, 3), dtype=np.uint8)
    frames = [np.roll(texture, row, axis=1) for row in range(9)]
    indices = np.arange(100, 109, dtype=np.int64)
    timestamps = indices.astype(float) / 30.0
    edges = tuple(
        HolderEdge(
            f"S{i + 1}",
            (35.0 + i * 32, 180.0),
            (35.0 + i * 32, 150.0),
            frame_index=100,
            visible=True,
            confidence=1.0,
        )
        for i in range(8)
    )
    profile = HolderGeometryProfile(
        name="Synthetic smoke only",
        edge_height_mm=10.0,
        center_offset_parallel_mm=0.0,
        center_offset_normal_mm=0.0,
        sensor_ids=tuple(edge.sensor_id for edge in edges),
    )
    anchor = replace(edges[2], lower_xy=(103.0, 180.0), upper_xy=(103.0, 150.0), frame_index=104)
    started = perf_counter()
    tracker = get_backend("tapnext")
    result = tracker.track(
        frames,
        edges,
        profile,
        frame_indices=indices,
        timestamps_s=timestamps,
        reviewed_keyframes={104: (anchor,)},
    )
    elapsed = perf_counter() - started
    baseline = tapnext_baseline_view(result)
    assert_equal(result.frame_indices, indices, "frame indices")
    assert_equal(result.timestamps_s, timestamps, "timestamps")
    assert_equal(result.endpoints_xy[4, 2], anchor.endpoints_xy, "reviewed anchor")
    untouched = [0, 1, 3, 4, 5, 6, 7]
    assert_equal(
        result.endpoints_xy[:, untouched], baseline.endpoints_xy[:, untouched], "uncorrected endpoints"
    )
    assert_equal(result.valid[:, untouched], baseline.valid[:, untouched], "uncorrected validity")
    if not np.all(result.endpoint_observed[4, 2]) or baseline.endpoint_observed[4, 2].any():
        raise AssertionError("reviewed anchor observation provenance was not preserved")
    passes = result.metadata["tapnext_correction_passes"]
    if len(passes) != 3 or not all(tuple(item["point_indices"]) == (4, 5) for item in passes):
        raise AssertionError("correction passes lost directional count or endpoint identity")
    paths = export_tracking_results(output / "export", result, include_figures=False)
    with np.load(paths["tapnext_original_arrays"], allow_pickle=False) as saved:
        assert_equal(saved["endpoints_xy_px"], baseline.endpoints_xy, "baseline export roundtrip")
    runtime = tracker.runtime
    return _jsonable(
        {
            "status": "PASS",
            "elapsed_s": elapsed,
            "frame_count": len(indices),
            "reviewed_frame": 104,
            "reviewed_holder": "S3",
            "directional_pass_count": len(passes),
            "unreviewed_holders_preserved": True,
            "anchor_exact": True,
            "baseline_export_roundtrip": True,
            "runtime": dict(result.metadata["runtime"]),
            "worker_metadata": dict(result.metadata["worker_metadata"]),
            "runtime_execution": {
                "python_executable": str(runtime.python_executable),
                "registered_worker_script": str(runtime.worker_script),
                "worker_command_template": isolated_worker_command(runtime, Path("{request_json}")),
            },
            "exports": {name: str(path) for name, path in paths.items()},
        }
    )


def run(output: Path | str) -> int:
    """Execute the installed model and export PASS/FAIL evidence; return CLI status."""
    output = Path(output).expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"Cannot create new TAPNext diagnostic directory: {exc}", file=sys.stderr)
        return 2
    report = {
        "status": "FAIL",
        "scope": "real installed TAPNext++ synthetic execution smoke; not accuracy validation",
        "frozen": bool(getattr(sys, "frozen", False)),
        "executable": str(Path(sys.executable).resolve()),
        "worker_source_root": None,
    }
    try:
        from cervical_imu_lab.video.backends.neural_protocol import isolated_worker_source_root

        report["worker_source_root"] = str(isolated_worker_source_root())
        report.update(_exercise(output))
    except Exception as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    try:
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"Cannot save TAPNext diagnostic report: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in {"runtime", "worker_metadata", "runtime_execution", "exports", "traceback"}
            }
        )
    )
    return 0 if report["status"] == "PASS" else 1


__all__ = ["run"]
