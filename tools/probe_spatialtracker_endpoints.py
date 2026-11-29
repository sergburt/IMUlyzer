"""Prepare a hash-bound short clip and run one isolated, headless SpatialTracker smoke.

This tool does not register or enable a backend. No UI, model downloads, or
upstream-code modifications are performed. The parent needs NumPy and PyAV and
can use the application's Python or the isolated Python 3.11 environment. The
explicitly supplied Python 3.11 environment owns model inference.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT / "src"))

from cervical_imu_lab.video.backends._spatialtracker_attention import ATTENTION_POLICY_ID  # noqa: E402
from cervical_imu_lab.video.backends._spatialtracker_endpoint_probe import (  # noqa: E402
    validate_inputs,
    validate_query_provenance,
)
from cervical_imu_lab.video.backends._spatialtracker_identity import POLICY_ID  # noqa: E402
from cervical_imu_lab.video.io import VideoReader  # noqa: E402


def prepare_request(args: argparse.Namespace) -> Path:
    if not 3 <= args.frames <= 16:
        raise ValueError("tracking smoke requires 3-16 real frames")
    annotation_bytes = args.annotation.read_bytes()
    annotation = json.loads(annotation_bytes)["annotation"]
    sensors = tuple(f"S{index}" for index in range(1, 9))
    edges = annotation["holder_edges"]
    if set(edges) != set(sensors) or any(not edges[sensor].get("visible", False) for sensor in sensors):
        raise ValueError("the smoke requires eight visible, explicitly identified holders")
    queries = np.asarray([
        edges[sensor][endpoint] for sensor in sensors for endpoint in ("lower_xy", "upper_xy")
    ], dtype=np.float64)
    start = int(annotation["reference_frame_index"])
    with VideoReader(args.video) as reader:
        if "opencv" in str(reader.metadata.backend).lower():
            raise ValueError(
                "endpoint smoke requires decoded source PTS, not a frame-rate timestamp fallback"
            )
        if reader.metadata.source_sha256 != annotation["source_video_sha256"]:
            raise ValueError("video hash does not match the saved annotation; do not transfer stale pixels")
        frames = list(reader.iter_frames(start=start, stop=start + args.frames))
        if len(frames) != args.frames:
            raise ValueError("video does not contain the requested complete short interval")
        if not np.isclose(
            frames[0].timestamp_s, float(annotation["reference_timestamp_s"]), atol=1e-6, rtol=0.0,
        ):
            raise ValueError("annotation reference timestamp does not match decoded source PTS")
        reader.assert_source_unchanged()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frames_path = output / "input_frames.npz"
    np.savez_compressed(
        frames_path,
        frames_rgb=np.stack([frame.image_rgb for frame in frames]),
        query_points_xy=queries,
        frame_indices=np.asarray([frame.index for frame in frames], dtype=np.int64),
        timestamps_s=np.asarray([frame.timestamp_s for frame in frames], dtype=np.float64),
    )
    request = {
        "request_id": str(uuid4()),
        "repository_root": str(args.repository.resolve()),
        "front_checkpoint_directory": str(args.front_checkpoint.resolve()),
        "offline_checkpoint_directory": str(args.offline_checkpoint.resolve()),
        "frames_path": str(frames_path),
        "output_directory": str(output),
        "source_video": str(args.video.resolve()),
        "source_video_sha256": annotation["source_video_sha256"],
        "annotation_sha256": sha256(annotation_bytes).hexdigest(),
        "input_frames_sha256": sha256(frames_path.read_bytes()).hexdigest(),
        "sensor_ids": sensors,
        "endpoint_order": ["lower", "upper"],
        "initial_mapping_sources": {sensor: edges[sensor].get("source", "unspecified") for sensor in sensors},
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "scientific_role": "short_endpoint_execution_smoke_not_accuracy_or_measured_depth",
        "identity_policy": POLICY_ID,
        "attention_policy": ATTENTION_POLICY_ID,
    }
    path = output / "request.json"
    path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    return path


def run_request(request_path: Path, python: Path, timeout_s: float) -> int:
    request = json.loads(request_path.read_text(encoding="utf-8"))
    output = Path(request["output_directory"])
    frames_path = Path(request["frames_path"])
    if sha256(frames_path.read_bytes()).hexdigest() != request["input_frames_sha256"]:
        raise ValueError("prepared frame bundle changed after annotation binding")
    with np.load(frames_path, allow_pickle=False) as archive:
        inputs = validate_inputs(*(archive[key] for key in (
            "frames_rgb", "query_points_xy", "frame_indices", "timestamps_s",
        )), active_endpoint_mask=(archive["active_endpoint_mask"]
                                 if "active_endpoint_mask" in archive.files else None))
    validate_query_provenance(request, inputs["active_endpoint_mask"])
    if request.get("attention_policy") != ATTENTION_POLICY_ID:
        raise ValueError("request must explicitly select the fail-closed attention policy")
    if (output / "response.json").exists() or (output / "worker.log").exists():
        raise ValueError("this request was already attempted; prepare a new evidence directory for a new run")
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=10,
    )
    free_mib = int(smi.stdout.strip().splitlines()[0])
    # Admission threshold, not a claim about actual peak usage. Front F32
    # parameters alone occupy about 4.31 GiB; leave room for activations.
    if free_mib < 6144:
        raise RuntimeError(
            f"resource admission deferred: {free_mib} MiB free; require 6144 MiB for this smoke"
        )
    worker = APP_ROOT / "src/cervical_imu_lab/video/backends/_spatialtracker_endpoint_probe.py"
    environment = dict(os.environ)
    environment.update({
        "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "MPLBACKEND": "Agg",
        "PYTHONNOUSERSITE": "1", "PYTHONUTF8": "1",
    })
    started = monotonic()
    timed_out = False
    with (output / "worker.log").open("x", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(python.resolve()), str(worker), "--request", str(request_path.resolve())],
            stdout=log, stderr=subprocess.STDOUT, env=environment,
            cwd=request["repository_root"], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        print(f"Isolated endpoint smoke started; PID {process.pid}; log {output / 'worker.log'}", flush=True)
        try:
            while process.poll() is None:
                if monotonic() - started >= timeout_s:
                    timed_out = True
                    break
                sleep(0.2)
        finally:
            if process.poll() is None:
                # Windows venv launchers can own another interpreter process;
                # terminate only this still-live, owned worker tree on timeout.
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        capture_output=True, check=False, timeout=10,
                    )
                else:
                    process.kill()
                process.wait(timeout=10)
    receipt = {
        "request_id": request["request_id"], "exit_code": process.returncode,
        "timed_out": timed_out, "timeout_s": timeout_s, "elapsed_s": monotonic() - started,
        "admission_free_gpu_mib": free_mib, "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    (output / "execution.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)
    response_path = output / "response.json"
    if timed_out or process.returncode != 0 or not response_path.is_file():
        return 2
    response = json.loads(response_path.read_text(encoding="utf-8"))
    print(json.dumps(response, indent=2), flush=True)
    return 0 if response.get("status") == "ok" and response.get("request_id") == request["request_id"] else 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--run-request", type=Path, help="run one previously prepared, unattempted request")
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--front-checkpoint", type=Path)
    parser.add_argument("--offline-checkpoint", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--annotation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frames", type=int, choices=range(3, 17), default=3)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=240.0)
    args = parser.parse_args()
    if not args.python.is_file() or not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("an existing Python executable and a positive finite timeout are required")
    if args.run_request is not None:
        if args.prepare_only:
            parser.error("--prepare-only cannot accompany --run-request")
        request_path = args.run_request
    else:
        for name in ("repository", "front_checkpoint", "offline_checkpoint", "video", "annotation", "output"):
            if getattr(args, name) is None:
                parser.error(f"--{name.replace('_', '-')} is required when preparing a request")
        request_path = prepare_request(args)
    print(f"Hash-bound request: {request_path}", flush=True)
    return 0 if args.prepare_only else run_request(request_path, args.python, args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
