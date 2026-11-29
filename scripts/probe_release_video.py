"""Decode-only compatibility probe; does not modify videos, sessions or results."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

import av
import cv2
from collect_third_party import digest


def probe_ffmpeg_directory(root):
    results = []
    with os.add_dll_directory(str(Path(root).resolve())):
        for path in sorted(Path(root).glob("*.dll")):
            prefix = path.name.split("-", 1)[0]
            if prefix not in {
                "avcodec",
                "avformat",
                "avdevice",
                "avfilter",
                "avutil",
                "swscale",
                "swresample",
            }:
                continue
            library = ctypes.CDLL(str(path.resolve()))
            item = {"file": path.name, "sha256": digest(path)}
            for key in ("license", "configuration"):
                function = getattr(library, prefix + "_" + key)
                function.restype = ctypes.c_char_p
                item[key] = function().decode("utf-8", "replace")
            if prefix == "avutil":
                library.av_version_info.restype = ctypes.c_char_p
                item["release_version"] = library.av_version_info().decode()
            results.append(item)
    return results


def probe(paths):
    result = {
        "av_version": av.__version__,
        "library_versions": av.library_versions,
        "ffmpeg_libraries": [],
        "opencv_version": cv2.__version__,
        "opencv_build": cv2.getBuildInformation(),
        "videos": [],
    }
    library_root = Path(av.__file__).parent.parent / "av.libs"
    for path in sorted(library_root.glob("*.dll")):
        item = {"file": path.name, "sha256": digest(path)}
        prefix = path.name.split("-", 1)[0]
        if prefix in {"avcodec", "avformat", "avdevice", "avfilter", "avutil", "swscale", "swresample"}:
            library = ctypes.CDLL(str(path))
            for key in ("license", "configuration"):
                function = getattr(library, prefix + "_" + key)
                function.restype = ctypes.c_char_p
                item[key] = function().decode("utf-8", "replace")
        result["ffmpeg_libraries"].append(item)
    for path in paths:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            stream.codec_context.thread_count = 2
            entry = {
                "video": path.name,
                "file_sha256": digest(path),
                "codec": stream.codec_context.name,
                "time_base": str(stream.time_base),
                "dimensions": [stream.width, stream.height],
                "sampled_rgb24": [],
            }
            points = {0, 100, 500, 1000, 2000, 3000}
            times = hashlib.sha256()
            last = None
            count = 0
            for index, frame in enumerate(container.decode(stream)):
                times.update(f"{index}:{frame.pts}:{frame.time_base}\n".encode())
                if index in points:
                    entry["sampled_rgb24"].append(
                        {
                            "index": index,
                            "pts": frame.pts,
                            "sha256": hashlib.sha256(frame.to_ndarray(format="rgb24").tobytes()).hexdigest(),
                        }
                    )
                last, count = frame, index + 1
            if last is not None and count - 1 not in points:
                entry["sampled_rgb24"].append(
                    {
                        "index": count - 1,
                        "pts": last.pts,
                        "sha256": hashlib.sha256(last.to_ndarray(format="rgb24").tobytes()).hexdigest(),
                    }
                )
            entry.update(frame_count=count, pts_sequence_sha256=times.hexdigest())
            result["videos"].append(entry)
            print(
                f"Decoded {path.name}: {count} frames, {len(entry['sampled_rgb24'])} RGB samples", flush=True
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("videos", nargs="*", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be new")
    result = probe(args.videos)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
