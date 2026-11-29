"""Timestamp-preserving, orientation-aware scientific video decoding.

Video presentation timestamps are observations.  A guessed frame rate is
metadata only and must never replace the timestamps in scientific comparisons.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Any

import av
import numpy as np
from numpy.typing import NDArray


class DecodeRepresentation(StrEnum):
    """Named decoder outputs; none is mislabelled as camera-raw evidence."""

    UPRIGHT_RGB24_NATIVE_TRANSFER = "upright_rgb24_native_transfer_pyav_ffmpeg_v1"


_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_HASH_LOCK = RLock()
_VIDEO_SUFFIX_PRIORITY = {".mov": 0, ".m4v": 1, ".mp4": 2}


def _source_sha256(path: Path, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    stat = path.stat()
    key = (str(path), int(stat.st_size), int(stat.st_mtime_ns))
    with _HASH_LOCK:
        cached = _HASH_CACHE.get(key)
    if cached is not None:
        return cached
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            digest.update(chunk)
    value = digest.hexdigest()
    with _HASH_LOCK:
        _HASH_CACHE[key] = value
    return value


def _colour_label(kind: str, value: int | None) -> str:
    labels = {
        "primaries": {1: "bt709", 9: "bt2020"},
        "transfer": {1: "bt709", 13: "iec61966-2-1", 18: "arib-std-b67-hlg"},
        "space": {1: "bt709", 9: "bt2020-non-constant-luminance"},
        "range": {0: "unspecified", 1: "limited", 2: "full"},
    }
    if value is None:
        return "unspecified"
    return labels[kind].get(int(value), f"ffmpeg-enum-{int(value)}")


def _decoder_versions() -> tuple[str, str]:
    libraries = ",".join(
        f"{name}={'.'.join(str(part) for part in version)}"
        for name, version in sorted(av.library_versions.items())
    )
    return "PyAV/FFmpeg", f"PyAV={av.__version__};{libraries}"


@dataclass(frozen=True, slots=True)
class VideoSourceIdentity:
    """Content-addressed identity of an immutable source-video observation."""

    path: str
    size_bytes: int
    mtime_ns: int
    sha256: str
    immutable_source: bool = True

    @classmethod
    def inspect(cls, source_path: str | Path) -> VideoSourceIdentity:
        path = Path(source_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"video source does not exist: {path}")
        stat = path.stat()
        return cls(
            path=str(path),
            size_bytes=int(stat.st_size),
            mtime_ns=int(stat.st_mtime_ns),
            sha256=_source_sha256(path),
        )


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Observable properties of one decoded video stream."""

    source_path: str
    width_px: int
    height_px: int
    frame_count: int
    duration_s: float
    rotation_deg: int
    average_rate_hz: float
    time_base_s: float
    start_time_s: float
    backend: str = "PyAV"
    source_size_bytes: int = 0
    source_mtime_ns: int = 0
    source_sha256: str = ""
    immutable_source: bool = True
    container_format: str = "unknown"
    codec_name: str = "unknown"
    codec_tag: str = "unknown"
    codec_profile: str = "unknown"
    pixel_format: str = "unknown"
    bit_depth: int = 0
    colour_primaries: str = "unspecified"
    colour_transfer: str = "unspecified"
    colour_space: str = "unspecified"
    colour_range: str = "unspecified"
    decoder_identity: str = "PyAV/FFmpeg"
    decoder_version: str = "unknown"
    decode_representation: str = DecodeRepresentation.UPRIGHT_RGB24_NATIVE_TRANSFER
    presentation_pts: tuple[int, ...] = ()
    presentation_timestamps_s: tuple[float, ...] = ()

    @property
    def upright_width_px(self) -> int:
        return self.height_px if self.rotation_deg in {90, 270} else self.width_px

    @property
    def upright_height_px(self) -> int:
        return self.width_px if self.rotation_deg in {90, 270} else self.height_px

    def provenance(self, *, include_timestamps: bool = True) -> dict[str, Any]:
        """Return JSON-ready provenance without private container metadata."""

        payload = asdict(self)
        if not include_timestamps:
            payload.pop("presentation_pts", None)
            payload.pop("presentation_timestamps_s", None)
        return payload


@dataclass(frozen=True, slots=True, eq=False)
class VideoFrame:
    """An upright RGB image associated with its original presentation time."""

    index: int
    pts: int
    timestamp_s: float
    image_rgb: NDArray[np.uint8]
    decode_representation: str = DecodeRepresentation.UPRIGHT_RGB24_NATIVE_TRANSFER

    def __post_init__(self) -> None:
        image = np.asarray(self.image_rgb, dtype=np.uint8)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("decoded video image must have RGB shape (height, width, 3)")
        if self.index < 0:
            raise ValueError("frame index cannot be negative")
        if not np.isfinite(self.timestamp_s):
            raise ValueError("frame presentation timestamp must be finite")
        object.__setattr__(self, "image_rgb", image)


def _normalise_rotation(value: float | int | None) -> int:
    if value is None or not np.isfinite(float(value)):
        return 0
    rounded = round(float(value) / 90.0) * 90
    if abs(float(value) - rounded) > 1.0:
        raise ValueError(f"unsupported non-orthogonal display rotation: {value}°")
    return int(rounded) % 360


class VideoReader:
    """Read a local video using presentation timestamps and display rotation.

    The index stores timestamp integers, never RGB images.  A bounded image
    cache and independent streaming iterators prevent the three source videos
    from being expanded into many gigabytes of memory.
    """

    def __init__(
        self,
        source_path: str | Path,
        *,
        rotation_deg: int | None = None,
        cache_size: int = 12,
        decode_representation: DecodeRepresentation | str = (
            DecodeRepresentation.UPRIGHT_RGB24_NATIVE_TRANSFER
        ),
    ) -> None:
        self.path = Path(source_path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"video source does not exist: {self.path}")
        if cache_size < 1:
            raise ValueError("video frame cache must contain at least one frame")
        self._cache_size = int(cache_size)
        self._cache: OrderedDict[int, VideoFrame] = OrderedDict()
        self._lock = RLock()
        self._pts: NDArray[np.int64] | None = None
        self._cursor_container: av.container.InputContainer | None = None
        self._cursor_iterator: Iterator[av.VideoFrame] | None = None
        self._cursor_next_index: int | None = None
        try:
            self._decode_representation = DecodeRepresentation(str(decode_representation))
        except ValueError as exc:
            raise ValueError(f"unsupported decoder representation: {decode_representation}") from exc

        source_identity = VideoSourceIdentity.inspect(self.path)
        decoder_identity, decoder_version = _decoder_versions()

        with av.open(str(self.path)) as container:
            if not container.streams.video:
                raise ValueError(f"source does not contain a video stream: {self.path}")
            stream = container.streams.video[0]
            codec_context = stream.codec_context
            try:
                first_frame = next(container.decode(video=0))
            except StopIteration as exc:
                raise ValueError(f"video stream contains no decodable frames: {self.path}") from exc
            detected_rotation = getattr(first_frame, "rotation", 0)
            resolved_rotation = _normalise_rotation(
                detected_rotation if rotation_deg is None else rotation_deg
            )
            time_base = float(stream.time_base or first_frame.time_base or 0.0)
            if not np.isfinite(time_base) or time_base <= 0.0:
                raise ValueError("video stream does not expose a valid presentation time base")
            start_pts = int(stream.start_time or 0)
            duration = (
                float(stream.duration * stream.time_base)
                if stream.duration is not None and stream.time_base is not None
                else float((container.duration or 0) / av.time_base)
            )
            rate = float(stream.average_rate) if stream.average_rate is not None else float("nan")
            pixel_format = str(getattr(codec_context, "pix_fmt", None) or "unknown")
            components = tuple(getattr(codec_context.format, "components", ()))
            bit_depth = max((int(component.bits) for component in components), default=0)
            colour_primaries_value = getattr(codec_context, "color_primaries", None)
            colour_transfer_value = getattr(codec_context, "color_trc", None)
            colour_space_value = getattr(codec_context, "colorspace", None)
            colour_range_value = getattr(codec_context, "color_range", None)
            self.metadata = VideoMetadata(
                source_path=str(self.path),
                width_px=int(stream.codec_context.width),
                height_px=int(stream.codec_context.height),
                frame_count=max(0, int(stream.frames)),
                duration_s=duration,
                rotation_deg=resolved_rotation,
                average_rate_hz=rate,
                time_base_s=time_base,
                start_time_s=float(start_pts * time_base),
                source_size_bytes=source_identity.size_bytes,
                source_mtime_ns=source_identity.mtime_ns,
                source_sha256=source_identity.sha256,
                immutable_source=True,
                container_format=str(container.format.name or "unknown"),
                codec_name=str(getattr(codec_context, "name", None) or "unknown"),
                codec_tag=str(getattr(codec_context, "codec_tag", None) or "unknown"),
                codec_profile=str(getattr(codec_context, "profile", None) or "unknown"),
                pixel_format=pixel_format,
                bit_depth=bit_depth,
                colour_primaries=_colour_label("primaries", colour_primaries_value),
                colour_transfer=_colour_label("transfer", colour_transfer_value),
                colour_space=_colour_label("space", colour_space_value),
                colour_range=_colour_label("range", colour_range_value),
                decoder_identity=decoder_identity,
                decoder_version=decoder_version,
                decode_representation=str(self._decode_representation),
            )
            self._stream_start_pts = start_pts
            self._remember(self._convert(first_frame, 0))
        observed_pts = self._presentation_pts()
        observed_times = (observed_pts - self._stream_start_pts) * self.metadata.time_base_s
        self.metadata = replace(
            self.metadata,
            frame_count=int(observed_pts.size),
            presentation_pts=tuple(int(value) for value in observed_pts),
            presentation_timestamps_s=tuple(float(value) for value in observed_times),
        )

    def close(self) -> None:
        with self._lock:
            if self._cursor_container is not None:
                self._cursor_container.close()
            self._cursor_container = None
            self._cursor_iterator = None
            self._cursor_next_index = None

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _remember(self, frame: VideoFrame) -> None:
        self._cache[frame.index] = frame
        self._cache.move_to_end(frame.index)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def _convert(self, frame: av.VideoFrame, index: int) -> VideoFrame:
        if frame.pts is None:
            raise ValueError(f"decoded frame {index} has no presentation timestamp")
        image = frame.to_ndarray(format="rgb24")
        if self.metadata.rotation_deg:
            image = np.ascontiguousarray(np.rot90(image, k=self.metadata.rotation_deg // 90))
        timestamp = (int(frame.pts) - self._stream_start_pts) * self.metadata.time_base_s
        return VideoFrame(
            index=index,
            pts=int(frame.pts),
            timestamp_s=float(timestamp),
            image_rgb=image,
            decode_representation=str(self._decode_representation),
        )

    def assert_source_unchanged(self, *, verify_content: bool = True) -> None:
        """Fail if a source changed after the reader established its identity."""

        stat = self.path.stat()
        if int(stat.st_size) != self.metadata.source_size_bytes:
            raise RuntimeError("source video size changed after registration")
        if int(stat.st_mtime_ns) != self.metadata.source_mtime_ns:
            raise RuntimeError("source video modification time changed after registration")
        if verify_content and _source_sha256(self.path) != self.metadata.source_sha256:
            raise RuntimeError("source video content hash changed after registration")

    def _presentation_pts(self) -> NDArray[np.int64]:
        with self._lock:
            if self._pts is not None:
                return self._pts
            with av.open(str(self.path)) as container:
                stream = container.streams.video[0]
                packet_pts = [int(packet.pts) for packet in container.demux(stream) if packet.pts is not None]
            observed = np.asarray(packet_pts, dtype=np.int64)
            packet_index_is_reliable = (
                observed.size > 0
                and bool(np.all(np.diff(observed) > 0))
                and (self.metadata.frame_count == 0 or observed.size == self.metadata.frame_count)
            )
            if not packet_index_is_reliable:
                with av.open(str(self.path)) as container:
                    frame_pts = []
                    for index, frame in enumerate(container.decode(video=0)):
                        if frame.pts is None:
                            raise ValueError(f"decoded frame {index} has no presentation timestamp")
                        frame_pts.append(int(frame.pts))
                observed = np.asarray(frame_pts, dtype=np.int64)
            if observed.size < 1 or np.any(np.diff(observed) <= 0):
                raise ValueError("video presentation timestamps must be strictly increasing")
            observed.setflags(write=False)
            self._pts = observed
            return observed

    @property
    def frame_count(self) -> int:
        return int(self._presentation_pts().size)

    def timestamps(self) -> NDArray[np.float64]:
        result = (self._presentation_pts() - self._stream_start_pts) * self.metadata.time_base_s
        result = np.asarray(result, dtype=np.float64)
        result.setflags(write=False)
        return result

    def frame(self, index: int) -> VideoFrame:
        target = int(index)
        pts = self._presentation_pts()
        if target < 0 or target >= pts.size:
            raise IndexError(f"frame {target} outside valid range [0, {pts.size - 1}]")
        with self._lock:
            cached = self._cache.get(target)
            if cached is not None:
                self._cache.move_to_end(target)
                return cached
            if self._cursor_iterator is None or self._cursor_next_index != target:
                self.close()
                self._cursor_container = av.open(str(self.path))
                stream = self._cursor_container.streams.video[0]
                self._cursor_container.seek(int(pts[target]), backward=True, any_frame=False, stream=stream)
                self._cursor_iterator = iter(self._cursor_container.decode(video=0))
                self._cursor_next_index = None
            assert self._cursor_iterator is not None
            for decoded in self._cursor_iterator:
                if decoded.pts is None:
                    continue
                actual_index = int(np.searchsorted(pts, int(decoded.pts)))
                if actual_index >= pts.size or int(pts[actual_index]) != int(decoded.pts):
                    continue
                if actual_index < target:
                    continue
                if actual_index != target:
                    raise ValueError(
                        f"decoder skipped requested frame {target}: reached frame {actual_index}"
                    )
                converted = self._convert(decoded, actual_index)
                self._cursor_next_index = actual_index + 1
                self._remember(converted)
                return converted
        raise IndexError(f"decoder could not reach frame {target}")

    def frame_at_time(self, timestamp_s: float) -> VideoFrame:
        if not np.isfinite(timestamp_s):
            raise ValueError("requested presentation time must be finite")
        times = self.timestamps()
        insertion = int(np.searchsorted(times, float(timestamp_s)))
        candidates = [max(0, min(insertion, times.size - 1))]
        if insertion > 0:
            candidates.append(insertion - 1)
        nearest = min(candidates, key=lambda index: abs(float(times[index]) - float(timestamp_s)))
        return self.frame(nearest)

    def iter_frames(
        self,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
    ) -> Iterator[VideoFrame]:
        if stride < 1:
            raise ValueError("video frame stride must be positive")
        pts = self._presentation_pts()
        first = max(0, int(start))
        last = pts.size if stop is None else min(int(stop), pts.size)
        if last <= first:
            return
        with av.open(str(self.path)) as container:
            stream = container.streams.video[0]
            container.seek(int(pts[first]), backward=True, any_frame=False, stream=stream)
            for decoded in container.decode(video=0):
                if decoded.pts is None:
                    continue
                index = int(np.searchsorted(pts, int(decoded.pts)))
                if index >= last:
                    break
                if index < first or int(pts[index]) != int(decoded.pts):
                    continue
                if (index - first) % stride == 0:
                    yield self._convert(decoded, index)


@dataclass(frozen=True, slots=True)
class CorpusVideoSource:
    video_id: str
    path: Path
    source_kind: str
    identity: VideoSourceIdentity | None
    manifest_path: str | None = None
    manifest_sha256: str | None = None


def _directory_sources(video_directory: Path) -> dict[str, list[Path]]:
    candidates: dict[str, list[Path]] = {}
    if not video_directory.is_dir():
        return candidates
    for source in video_directory.iterdir():
        if not source.is_file() or source.suffix.lower() not in _VIDEO_SUFFIX_PRIORITY:
            continue
        candidates.setdefault(source.stem.casefold(), []).append(source.resolve())
    for values in candidates.values():
        values.sort(key=lambda path: (_VIDEO_SUFFIX_PRIORITY[path.suffix.lower()], path.name.casefold()))
    return candidates


def discover_corpus_sources(
    repo_root: str | Path,
    manifest_path: str | Path | None = None,
    *,
    hash_sources: bool = True,
) -> dict[str, CorpusVideoSource]:
    """Register retained source videos, preferring same-stem original MOV files.

    Discovery never searches temporary/transcoded subdirectories.  If the
    historical manifest points at a missing MP4 proxy, an E1/E2/E3 MOV in the
    canonical video directory becomes a first-class source with its own hash;
    the historical manifest hash remains provenance, not a false match.
    """

    root = Path(repo_root).expanduser().resolve()
    manifest = (
        Path(manifest_path).expanduser().resolve()
        if manifest_path is not None
        else root / "local app" / "config" / "trials.json"
    )
    if manifest_path is None and not manifest.is_file():
        manifest = root / "app" / "config" / "trials.json"
    discovered: dict[str, CorpusVideoSource] = {}
    video_directory = root / "measurments" / "video"
    directory_candidates = _directory_sources(video_directory)
    if manifest.is_file():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        for record in payload.get("videos", []):
            video_id = str(record["video_id"])
            source = record.get("source", {}).get("path")
            exact = (root / str(source)).resolve() if source else None
            same_stem = directory_candidates.get(video_id.casefold(), [])
            preferred_mov = next((path for path in same_stem if path.suffix.lower() == ".mov"), None)
            candidate = exact if exact is not None and exact.is_file() and exact.suffix.lower() == ".mov" else preferred_mov
            if candidate is None and exact is not None and exact.is_file():
                candidate = exact
            if candidate is None and same_stem:
                candidate = same_stem[0]
            if candidate is None:
                continue
            kind = "original_mov" if candidate.suffix.lower() == ".mov" else "manifest_or_retained_source"
            discovered[video_id] = CorpusVideoSource(
                video_id=video_id,
                path=candidate,
                source_kind=kind,
                identity=VideoSourceIdentity.inspect(candidate) if hash_sources else None,
                manifest_path=str(source) if source else None,
                manifest_sha256=record.get("source", {}).get("sha256"),
            )
    if discovered:
        return discovered
    for sources in directory_candidates.values():
        source = sources[0]
        video_id = source.stem
        discovered[video_id] = CorpusVideoSource(
            video_id=video_id,
            path=source,
            source_kind="directory_discovery",
            identity=VideoSourceIdentity.inspect(source) if hash_sources else None,
        )
    return discovered


def discover_corpus_videos(
    repo_root: str | Path,
    manifest_path: str | Path | None = None,
) -> dict[str, Path]:
    """Compatibility view of :func:`discover_corpus_sources`."""

    return {
        video_id: source.path
        for video_id, source in discover_corpus_sources(
            repo_root, manifest_path, hash_sources=False
        ).items()
    }
