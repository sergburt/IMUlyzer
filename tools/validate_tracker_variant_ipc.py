"""Synthetic end-to-end worker/adapter smoke for selected tracker identities.

Checks subprocess dispatch, requested resolution, returned checkpoint identity,
point mapping and holder output. Does not estimate accuracy or use user videos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from cervical_imu_lab.video.backends.neural_protocol import load_runtime_manifest, with_model_input_resolution
from cervical_imu_lab.video.backends.registry import get_backend
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backends",
        nargs="+",
        default=[
            "tapir",
            "bootstapir",
            "tapir_online",
            "bootstapir_online",
            "tapnext",
        ],
    )
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    seed = np.random.default_rng(9036).integers(0, 256, (192, 256, 3), dtype=np.uint8)
    frames = [np.roll(seed, index, axis=1) for index in range(3)]
    profile = HolderGeometryProfile(
        name="synthetic deployment smoke geometry",
        edge_height_mm=18,
        center_offset_parallel_mm=1.25,
        center_offset_normal_mm=3.5,
        facing_sign=-1,
    )
    edges = tuple(
        HolderEdge(sensor_id, (90.0, 28 + 20.0 * i), (100.0, 24 + 20.0 * i), frame_index=0)
        for i, sensor_id in enumerate(profile.sensor_ids)
    )
    reports = []
    for backend_id in args.backends:
        runtime = load_runtime_manifest(backend_id)
        assert runtime is not None
        expected = with_model_input_resolution(runtime, args.resolution)
        started = perf_counter()
        print(f"IPC smoke {backend_id} {args.resolution}", flush=True)
        result = get_backend(backend_id).track(
            frames,
            edges,
            profile,
            frame_indices=[0, 1, 2],
            timestamps_s=[0, 0.04, 0.08],
            model_input_resolution=args.resolution,
        )
        actual_runtime = result.metadata["runtime"]
        worker = result.metadata["worker_metadata"]
        assert actual_runtime["backend_id"] == backend_id
        assert actual_runtime["checkpoint_sha256"] == expected.checkpoint_sha256
        assert tuple(worker["input_resolution"]) == (args.resolution, args.resolution)
        assert worker["runtime_attestation_status"] == "bound_manifest_and_checkpoint_verified"
        assert result.endpoints_xy.shape == (3, 8, 2, 2)
        assert tuple(result.sensor_ids) == tuple(profile.sensor_ids)
        np.testing.assert_allclose(result.endpoints_xy[0], np.stack([edge.endpoints_xy for edge in edges]))
        record = dict(
            backend_id=backend_id,
            model_variant=actual_runtime["model_variant"],
            resolution=args.resolution,
            checkpoint_sha256=actual_runtime["checkpoint_sha256"],
            seconds=perf_counter() - started,
            holder_valid_samples=int(result.valid.sum()),
            device=actual_runtime["device"],
            worker_runtime_attestation=worker["runtime_attestation_status"],
            raw_model_sample_count=int(np.size(result.metadata["raw_model_tracks_xy"])),
        )
        reports.append(record)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps({"synthetic_deployment_smoke_not_accuracy": True, "cases": reports}, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
