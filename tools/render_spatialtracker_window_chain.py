"""Render hash-verified 2D window-chain evidence, never fabricate missing tracks.

This is an offline experimental evidence renderer, not a production backend.
Only the supplied decoded crop is shown. Model displacement and seam disagreement
are descriptive diagnostics and cannot establish physical motion or accuracy.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def load_verified(root: Path) -> tuple[dict, dict, dict, dict]:
    """Read only finalized root evidence; refuse mismatched hashes or timelines."""
    request = json.loads((root / "request.json").read_text(encoding="utf-8"))
    response = json.loads((root / "response.json").read_text(encoding="utf-8"))
    bundle = Path(request["frames_path"])
    output = root / "arrays.npz"
    if (response["request_id"] != request["request_id"]
            or response["input_sha256"] != request["input_frames_sha256"]
            or digest(bundle) != request["input_frames_sha256"]
            or digest(output) != response["output_sha256"]
            or response["status"] not in {"complete", "complete_all_missing_tail", "partial_error"}):
        raise ValueError("root request/response identity, status, or evidence hash mismatch")
    with np.load(bundle, allow_pickle=False) as archive:
        inputs = {key: archive[key].copy() for key in archive.files}
    with np.load(output, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    count = response["frame_count_completed"]
    frames = inputs["frames_rgb"]
    valid, xy = arrays["valid"], arrays["tracks_xy"]
    if (not isinstance(count, int) or not 1 <= count <= len(frames)
            or frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8
            or xy.shape != (count, 16, 2) or xy.dtype.kind != "f"
            or valid.shape != (count, 16) or valid.dtype != np.bool_
            or not np.isfinite(xy[valid]).all() or not np.isnan(xy[~valid]).all()
            or np.any(xy[valid] < 0) or np.any(xy[..., 0][valid] > frames.shape[2] - 1)
            or np.any(xy[..., 1][valid] > frames.shape[1] - 1)
            or not np.array_equal(arrays["endpoint_indices"], np.arange(16))
            or not np.array_equal(arrays["frame_indices"], inputs["frame_indices"][:count])
            or not np.array_equal(arrays["timestamps_s"], inputs["timestamps_s"][:count])
            or not np.isfinite(arrays["timestamps_s"]).all()
            or np.any(np.diff(arrays["timestamps_s"]) <= 0)
            or not np.all(np.diff(arrays["frame_indices"]) == 1)
            or int(valid.sum()) != response["valid_observations"]):
        raise ValueError("root arrays violate coordinate, identity, coverage, or decoded timeline contract")
    owners = arrays["source_window_index"]
    if (owners.shape != (count,) or owners.dtype.kind not in "iu"
            or np.any(owners < 0) or np.any(np.diff(owners) < 0)
            or np.any(owners >= len(response["windows"]))):
        raise ValueError("invalid source-window provenance")
    return request, response, inputs, arrays


def metrics(arrays: dict, response: dict) -> dict:
    xy, valid = arrays["tracks_xy"], arrays["valid"]
    owners = arrays["source_window_index"]
    seam_step = owners[1:] != owners[:-1]
    labels = [f"S{i // 2 + 1}.{'lower' if i % 2 == 0 else 'upper'}" for i in range(16)]
    endpoints = []
    for endpoint, label in enumerate(labels):
        rows = np.flatnonzero(valid[:, endpoint])
        joint = valid[:-1, endpoint] & valid[1:, endpoint]
        steps = np.linalg.norm(xy[1:, endpoint] - xy[:-1, endpoint], axis=1)

        def maximum(mask, steps=steps):
            return float(steps[mask].max()) if mask.any() else None

        endpoints.append({
            "endpoint": label, "valid_count": int(len(rows)),
            "max_adjacent_valid_step_px": maximum(joint),
            "max_stitched_boundary_step_px": maximum(joint & seam_step),
            "max_nonboundary_step_px": maximum(joint & ~seam_step),
            "first_to_last_valid_displacement_px": (
                float(np.linalg.norm(xy[rows[-1], endpoint] - xy[rows[0], endpoint]))
                if len(rows) >= 2 else None),
            "first_valid_frame_index": int(arrays["frame_indices"][rows[0]]) if len(rows) else None,
            "last_valid_frame_index": int(arrays["frame_indices"][rows[-1]]) if len(rows) else None,
        })
    return {
        "interpretation": "Model-predicted 2D displacement only; not accuracy or measured physical motion.",
        "missing_policy": "Missing observations omitted; no static references, interpolation or recovery.",
        "step_policy": "Only consecutive frames with both observations valid; never bridge missing gaps.",
        "overlap_interpretation": "Repeat predictions in overlap; disagreement is not ground-truth error.",
        "endpoints": endpoints,
        "per_frame": [{"frame_index": int(frame), "timestamp_s": float(timestamp),
                       "valid_endpoints": int(valid[row].sum()), "source_window": int(owners[row])}
                      for row, (frame, timestamp) in enumerate(zip(
                          arrays["frame_indices"], arrays["timestamps_s"], strict=True))],
        "overlap_disagreement": response["overlap_disagreement"],
        "human_visual_review_completed": False,
    }


def annotated_frame(inputs: dict, arrays: dict, row: int) -> Image.Image:
    """Draw only valid observations at this exact source frame, without trails."""
    source = Image.fromarray(inputs["frames_rgb"][row])
    scale = 2
    width, height = source.width * scale, source.height * scale
    banner = 88
    canvas = Image.new("RGB", (width, height + banner), (20, 24, 30))
    canvas.paste(source.resize((width, height), Image.Resampling.NEAREST), (0, banner))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    valid, points = arrays["valid"][row], arrays["tracks_xy"][row]
    draw.text((10, 7), f"Frame {int(arrays['frame_indices'][row])} | "
              f"PTS {arrays['timestamps_s'][row]:.6f} s | "
              f"source window {int(arrays['source_window_index'][row])}", font=font, fill="white")
    draw.text((10, 33), f"Valid {int(valid.sum())}/16 | Green: model predictions | L/U: lower/upper",
              font=small, fill=(115, 255, 150))
    draw.text((10, 57), "Missing points omitted. No ground truth or accuracy claim.",
              font=small, fill=(240, 210, 150))
    for endpoint in np.flatnonzero(valid):
        x, y = points[endpoint] * scale
        y += banner
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(30, 255, 90), outline="black", width=1)
        label = f"S{endpoint // 2 + 1}{'L' if endpoint % 2 == 0 else 'U'}"
        # Alternate sides of each measured edge to reduce label collisions.
        text_width = draw.textbbox((0, 0), label, font=small)[2]
        tx = x - text_width - 7 if endpoint % 2 == 0 else x + 7
        tx = max(0, min(width - text_width - 1, tx))
        draw.text((tx, y - 8), label, font=small, fill=(100, 255, 130),
                  stroke_width=2, stroke_fill="black")
    return canvas


def render(root: Path, output: Path | None = None) -> dict:
    root = root.resolve()
    request, response, inputs, arrays = load_verified(root)
    destination = output.resolve() if output else root / "rendered_evidence"
    destination.mkdir(parents=True, exist_ok=False)
    count = len(arrays["frame_indices"])
    selected = np.unique(np.linspace(0, count - 1, min(6, count), dtype=int))
    images = [annotated_frame(inputs, arrays, row) for row in range(count)]
    cell_width, cell_height = images[0].size
    columns = min(3, len(selected))
    rows = (len(selected) + columns - 1) // columns
    contact = Image.new("RGB", (cell_width * columns, cell_height * rows), (40, 40, 40))
    for slot, row in enumerate(selected):
        contact.paste(images[row], ((slot % columns) * cell_width, (slot // columns) * cell_height))
    contact_path = destination / "contact_sheet.png"
    contact.save(contact_path)
    times = arrays["timestamps_s"]
    interval = float(np.median(np.diff(times))) if count > 1 else 1 / 30
    fps = 1 / interval
    movie_path = destination / "overlay.mp4"
    movie_format = "mp4"
    fallback_reason = None
    try:
        import cv2

        writer = cv2.VideoWriter(str(movie_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, images[0].size)
        if not writer.isOpened():
            raise RuntimeError("OpenCV MP4 encoder unavailable")
        try:
            for picture in images:
                writer.write(cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        capture = cv2.VideoCapture(str(movie_path))
        decoded_count = 0
        try:
            while True:
                ok, decoded = capture.read()
                if not ok:
                    break
                if decoded.shape[:2] != (cell_height, cell_width):
                    raise ValueError("encoded overlay dimensions changed")
                decoded_count += 1
        finally:
            capture.release()
        if decoded_count != count:
            raise ValueError("encoded overlay frame count differs from verified prefix")
    except (ImportError, RuntimeError, ValueError) as exc:
        fallback_reason = str(exc)
        movie_format = "gif"
        movie_path = destination / "overlay.gif"
        images[0].save(movie_path, save_all=True, append_images=images[1:],
                       duration=max(10, round(interval * 1000)), loop=0)
    report = metrics(arrays, response)
    report.update({
        "request_id": request["request_id"], "chain_status": response["status"],
        "verified_input_sha256": request["input_frames_sha256"],
        "verified_output_sha256": response["output_sha256"],
        "rendered_frame_count": count, "requested_frame_count": response["frame_count_requested"],
        "contact_sheet_frame_indices": arrays["frame_indices"][selected].tolist(),
        "rendered_source": "Hash-bound decoded RGB crop; 2x nearest-neighbor enlargement.",
        "playback_fps": fps,
        "playback_timing_policy": "Constant median decoded-PTS interval; exact PTS shown.",
        "source_interval_duration_s": float(times[-1] - times[0]),
        "movie_format": movie_format, "fallback_reason": fallback_reason,
        "assets": {"contact_sheet": str(contact_path), "overlay": str(movie_path)},
        "asset_sha256": {contact_path.name: digest(contact_path), movie_path.name: digest(movie_path)},
    })
    with (destination / "review_metrics.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chain_root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = render(args.chain_root, args.output)
    summary = {key: report[key] for key in ("chain_status", "rendered_frame_count", "assets")}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
