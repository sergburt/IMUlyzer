"""Scientific spatial and temporal selection primitives for recorded video.

The classes in this module deliberately contain no UI or decoder logic.  They
record investigator-reviewed selections in immutable source-video coordinates
and actual presentation timestamps so that a future UI can remain a thin
adapter.  Spatial and temporal transformations are separate provenance items.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _xy_points(values: object, *, label: str) -> FloatArray:
    points = np.asarray(values, dtype=np.float64)
    if points.ndim == 0 or points.shape[-1] != 2:
        raise ValueError(f"{label} must have a final axis of length two")
    return points


@dataclass(frozen=True, slots=True)
class PixelROI:
    """Half-open rectangle in immutable native source pixels."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.x < 0 or self.y < 0:
            raise ValueError("ROI origin must be non-negative")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("ROI width and height must be positive")

    @property
    def x_stop(self) -> int:
        return self.x + self.width

    @property
    def y_stop(self) -> int:
        return self.y + self.height

    @property
    def xywh(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height

    def validate_within(self, frame_width: int, frame_height: int) -> None:
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("source frame dimensions must be positive")
        if self.x_stop > frame_width or self.y_stop > frame_height:
            raise ValueError("ROI must lie completely inside the native source frame")

    def expanded(self, pixels: int, *, frame_width: int, frame_height: int) -> PixelROI:
        if pixels < 0:
            raise ValueError("ROI padding must be non-negative")
        self.validate_within(frame_width, frame_height)
        x0 = max(0, self.x - pixels)
        y0 = max(0, self.y - pixels)
        x1 = min(frame_width, self.x_stop + pixels)
        y1 = min(frame_height, self.y_stop + pixels)
        return PixelROI(x0, y0, x1 - x0, y1 - y0)

    def to_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> PixelROI:
        return cls(
            x=int(payload["x"]),
            y=int(payload["y"]),
            width=int(payload["width"]),
            height=int(payload["height"]),
        )


@dataclass(frozen=True, slots=True)
class EffectiveROI:
    """A derived processing window that never mutates the locked manual ROI."""

    manual_roi: PixelROI
    padded_roi: PixelROI
    effective_roi: PixelROI
    fail_safe_expanded: bool
    clipped_to_source: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "manual_roi_native_xywh": self.manual_roi.to_dict(),
            "padded_roi_native_xywh": self.padded_roi.to_dict(),
            "effective_roi_native_xywh": self.effective_roi.to_dict(),
            "fail_safe_expanded": self.fail_safe_expanded,
            "clipped_to_source": self.clipped_to_source,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class SpatialCoordinateMap:
    """Invertible pixel-centre mapping between source, ROI, and tracker pixels.

    Resizing follows the OpenCV pixel-centre convention.  Consequently a
    source local coordinate ``x`` maps to ``(x + 0.5) * scale - 0.5``.  The
    inverse is exact up to floating-point roundoff and exports always return to
    immutable source coordinates.
    """

    source_width: int
    source_height: int
    roi: PixelROI
    tracker_width: int | None = None
    tracker_height: int | None = None

    def __post_init__(self) -> None:
        self.roi.validate_within(self.source_width, self.source_height)
        if (self.tracker_width is None) != (self.tracker_height is None):
            raise ValueError("tracker width and height must either both be set or both be omitted")
        if self.tracker_width is not None and (
            self.tracker_width <= 0 or self.tracker_height is None or self.tracker_height <= 0
        ):
            raise ValueError("tracker dimensions must be positive")

    @property
    def tracker_size(self) -> tuple[int, int]:
        return (
            self.roi.width if self.tracker_width is None else self.tracker_width,
            self.roi.height if self.tracker_height is None else self.tracker_height,
        )

    def source_to_roi(self, points_xy: object) -> FloatArray:
        points = _xy_points(points_xy, label="source coordinates").copy()
        points -= np.asarray((self.roi.x, self.roi.y), dtype=np.float64)
        return points

    def roi_to_source(self, points_xy: object) -> FloatArray:
        points = _xy_points(points_xy, label="ROI coordinates").copy()
        points += np.asarray((self.roi.x, self.roi.y), dtype=np.float64)
        return points

    def roi_to_tracker(self, points_xy: object) -> FloatArray:
        points = _xy_points(points_xy, label="ROI coordinates")
        target_width, target_height = self.tracker_size
        scale = np.asarray(
            (target_width / self.roi.width, target_height / self.roi.height),
            dtype=np.float64,
        )
        return (points + 0.5) * scale - 0.5

    def tracker_to_roi(self, points_xy: object) -> FloatArray:
        points = _xy_points(points_xy, label="tracker coordinates")
        target_width, target_height = self.tracker_size
        scale = np.asarray(
            (target_width / self.roi.width, target_height / self.roi.height),
            dtype=np.float64,
        )
        return (points + 0.5) / scale - 0.5

    def source_to_tracker(self, points_xy: object) -> FloatArray:
        return self.roi_to_tracker(self.source_to_roi(points_xy))

    def tracker_to_source(self, points_xy: object) -> FloatArray:
        return self.roi_to_source(self.tracker_to_roi(points_xy))

    def crop_frame(self, source_frame: object) -> NDArray[Any]:
        """Return an independent ROI array; the immutable source is never rewritten."""

        frame = np.asarray(source_frame)
        if frame.ndim < 2 or frame.shape[0] != self.source_height or frame.shape[1] != self.source_width:
            raise ValueError("source frame shape does not match declared native dimensions")
        return frame[self.roi.y : self.roi.y_stop, self.roi.x : self.roi.x_stop].copy()

    def to_dict(self) -> dict[str, Any]:
        target_width, target_height = self.tracker_size
        return {
            "schema": "cervical_imu_lab.spatial_coordinate_map.v1",
            "source_coordinate_system": "immutable_native_pixel_centres_xy",
            "source_size_wh": [self.source_width, self.source_height],
            "roi_native_xywh": self.roi.to_dict(),
            "tracker_size_wh": [target_width, target_height],
            "resize_mapping": "opencv_pixel_centres",
            "forward": "tracker_xy=(source_xy-roi_origin+0.5)*scale-0.5",
            "inverse": "source_xy=(tracker_xy+0.5)/scale-0.5+roi_origin",
        }


@dataclass(frozen=True, slots=True)
class LockedSpatialSelection:
    """Investigator-locked native ROI plus auditable derived safety expansion."""

    source_width: int
    source_height: int
    manual_roi: PixelROI
    padding_px: int = 0
    boundary_guard_px: int = 0
    fail_safe_padding_px: int = 0
    source_video_sha256: str = ""

    def __post_init__(self) -> None:
        self.manual_roi.validate_within(self.source_width, self.source_height)
        if min(self.padding_px, self.boundary_guard_px, self.fail_safe_padding_px) < 0:
            raise ValueError("spatial padding and guard values must be non-negative")

    @property
    def locked(self) -> bool:
        return True

    @property
    def padded_roi(self) -> PixelROI:
        return self.manual_roi.expanded(
            self.padding_px,
            frame_width=self.source_width,
            frame_height=self.source_height,
        )

    def effective_roi(self, observed_points_xy: object | None = None) -> EffectiveROI:
        """Derive a safety window without altering the investigator's locked ROI.

        Only finite, in-frame observations participate.  A finite observation
        outside the source frame is rejected instead of causing a misleading
        full-frame expansion.
        """

        padded = self.padded_roi
        if observed_points_xy is None:
            return EffectiveROI(
                self.manual_roi,
                padded,
                padded,
                False,
                False,
                "locked_manual_roi_plus_padding",
            )
        points = _xy_points(observed_points_xy, label="observed holder coordinates")
        finite = np.isfinite(points).all(axis=-1)
        selected = points[finite]
        if selected.size == 0:
            return EffectiveROI(
                self.manual_roi,
                padded,
                padded,
                False,
                False,
                "no_finite_observations_locked_roi_retained",
            )
        if (
            np.any(selected[:, 0] < 0.0)
            or np.any(selected[:, 0] > self.source_width - 1)
            or np.any(selected[:, 1] < 0.0)
            or np.any(selected[:, 1] > self.source_height - 1)
        ):
            raise ValueError("finite holder observations must remain inside the native source frame")

        guard = self.boundary_guard_px
        safe = (
            (selected[:, 0] >= padded.x + guard)
            & (selected[:, 0] <= padded.x_stop - 1 - guard)
            & (selected[:, 1] >= padded.y + guard)
            & (selected[:, 1] <= padded.y_stop - 1 - guard)
        )
        if bool(np.all(safe)):
            return EffectiveROI(
                self.manual_roi,
                padded,
                padded,
                False,
                False,
                "all_observations_inside_guarded_locked_roi",
            )

        safety = self.boundary_guard_px + self.fail_safe_padding_px
        raw_x0 = min(padded.x, int(np.floor(float(np.min(selected[:, 0])))) - safety)
        raw_y0 = min(padded.y, int(np.floor(float(np.min(selected[:, 1])))) - safety)
        raw_x1 = max(padded.x_stop, int(np.ceil(float(np.max(selected[:, 0])))) + safety + 1)
        raw_y1 = max(padded.y_stop, int(np.ceil(float(np.max(selected[:, 1])))) + safety + 1)
        x0 = max(0, raw_x0)
        y0 = max(0, raw_y0)
        x1 = min(self.source_width, raw_x1)
        y1 = min(self.source_height, raw_y1)
        effective = PixelROI(x0, y0, x1 - x0, y1 - y0)
        return EffectiveROI(
            self.manual_roi,
            padded,
            effective,
            effective != padded,
            (x0, y0, x1, y1) != (raw_x0, raw_y0, raw_x1, raw_y1),
            "holder_near_or_outside_guarded_roi_fail_safe_expansion",
        )

    def coordinate_map(
        self,
        effective: EffectiveROI | None = None,
        *,
        tracker_size_wh: tuple[int, int] | None = None,
    ) -> SpatialCoordinateMap:
        roi = self.padded_roi if effective is None else effective.effective_roi
        width = None if tracker_size_wh is None else int(tracker_size_wh[0])
        height = None if tracker_size_wh is None else int(tracker_size_wh[1])
        return SpatialCoordinateMap(self.source_width, self.source_height, roi, width, height)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.locked_spatial_selection.v1",
            "transform_kind": "spatial_native_pixel_roi",
            "source_video_sha256": self.source_video_sha256,
            "source_size_wh": [self.source_width, self.source_height],
            "manual_roi_native_xywh": self.manual_roi.to_dict(),
            "locked": True,
            "padding_px": self.padding_px,
            "boundary_guard_px": self.boundary_guard_px,
            "fail_safe_padding_px": self.fail_safe_padding_px,
            "neural_internal_roi_is_separate": True,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LockedSpatialSelection:
        source_width, source_height = payload["source_size_wh"]
        return cls(
            source_width=int(source_width),
            source_height=int(source_height),
            manual_roi=PixelROI.from_dict(payload["manual_roi_native_xywh"]),
            padding_px=int(payload.get("padding_px", 0)),
            boundary_guard_px=int(payload.get("boundary_guard_px", 0)),
            fail_safe_padding_px=int(payload.get("fail_safe_padding_px", 0)),
            source_video_sha256=str(payload.get("source_video_sha256", "")),
        )


@dataclass(frozen=True, slots=True)
class FramePTS:
    """One absolute source frame and its actual presentation timestamp."""

    frame_index: int
    pts_s: float

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("source frame index must be non-negative")
        if not np.isfinite(self.pts_s):
            raise ValueError("presentation timestamp must be finite")

    def to_dict(self) -> dict[str, float | int]:
        return {"frame_index": self.frame_index, "pts_s": self.pts_s}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FramePTS:
        return cls(frame_index=int(payload["frame_index"]), pts_s=float(payload["pts_s"]))


@dataclass(frozen=True, slots=True)
class FramePTSInterval:
    """Inclusive reviewed source interval."""

    start: FramePTS
    end: FramePTS

    def __post_init__(self) -> None:
        if self.start.frame_index > self.end.frame_index or self.start.pts_s > self.end.pts_s:
            raise ValueError("temporal interval start must not follow its end")

    def contains(self, marker: FramePTS) -> bool:
        return (
            self.start.frame_index <= marker.frame_index <= self.end.frame_index
            and self.start.pts_s <= marker.pts_s <= self.end.pts_s
        )

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start.to_dict(), "end": self.end.to_dict(), "inclusive": True}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FramePTSInterval:
        return cls(FramePTS.from_dict(payload["start"]), FramePTS.from_dict(payload["end"]))


@dataclass(frozen=True, slots=True)
class TemporalSelection:
    """Independent reviewed markers for an offline recorded-video analysis."""

    analysis_start: FramePTS
    neutral_interval: FramePTSInterval
    neutral_reference: FramePTS
    movement_onset: FramePTS
    movement_end: FramePTS
    analysis_stop: FramePTS
    source_video_sha256: str = ""

    def __post_init__(self) -> None:
        ordered = (
            self.analysis_start,
            self.neutral_interval.start,
            self.neutral_reference,
            self.neutral_interval.end,
            self.movement_onset,
            self.movement_end,
            self.analysis_stop,
        )
        frame_order = [marker.frame_index for marker in ordered]
        pts_order = [marker.pts_s for marker in ordered]
        if frame_order != sorted(frame_order) or pts_order != sorted(pts_order):
            raise ValueError(
                "temporal markers must follow analysis start, neutral, movement, analysis stop order"
            )
        if not self.neutral_interval.contains(self.neutral_reference):
            raise ValueError("neutral reference must lie inside the reviewed neutral interval")

    @property
    def analysis_interval(self) -> FramePTSInterval:
        return FramePTSInterval(self.analysis_start, self.analysis_stop)

    @property
    def pre_motion_margin_s(self) -> float:
        return self.movement_onset.pts_s - self.analysis_start.pts_s

    @property
    def post_motion_margin_s(self) -> float:
        return self.analysis_stop.pts_s - self.movement_end.pts_s

    @property
    def neutral_to_onset_margin_s(self) -> float:
        return self.movement_onset.pts_s - self.neutral_interval.end.pts_s

    def validate_minimum_margins(self, *, pre_motion_s: float, post_motion_s: float) -> None:
        if pre_motion_s < 0.0 or post_motion_s < 0.0:
            raise ValueError("minimum stationary margins cannot be negative")
        if self.pre_motion_margin_s < pre_motion_s:
            raise ValueError("analysis start does not retain the required pre-motion margin")
        if self.post_motion_margin_s < post_motion_s:
            raise ValueError("analysis stop does not retain the required post-motion margin")

    def validate_against_timeline(
        self,
        frame_indices: object,
        timestamps_s: object,
        *,
        absolute_tolerance_s: float = 1e-12,
    ) -> None:
        indices, timestamps = _validated_timeline(frame_indices, timestamps_s)
        lookup = {int(frame): float(timestamps[index]) for index, frame in enumerate(indices)}
        for marker in self.markers().values():
            if marker.frame_index not in lookup:
                raise ValueError(f"selected frame {marker.frame_index} is absent from source timeline")
            if not np.isclose(
                lookup[marker.frame_index],
                marker.pts_s,
                rtol=0.0,
                atol=absolute_tolerance_s,
            ):
                raise ValueError(
                    f"stored PTS for frame {marker.frame_index} differs from the source timeline"
                )

    def markers(self) -> dict[str, FramePTS]:
        return {
            "analysis_start": self.analysis_start,
            "neutral_start": self.neutral_interval.start,
            "neutral_reference": self.neutral_reference,
            "neutral_end": self.neutral_interval.end,
            "movement_onset": self.movement_onset,
            "movement_end": self.movement_end,
            "analysis_stop": self.analysis_stop,
        }

    def analysis_mask(self, frame_indices: object, timestamps_s: object) -> NDArray[np.bool_]:
        indices, timestamps = _validated_timeline(frame_indices, timestamps_s)
        self.validate_against_timeline(indices, timestamps)
        return (
            (indices >= self.analysis_start.frame_index)
            & (indices <= self.analysis_stop.frame_index)
            & (timestamps >= self.analysis_start.pts_s)
            & (timestamps <= self.analysis_stop.pts_s)
        )

    def neutral_mask(self, frame_indices: object, timestamps_s: object) -> NDArray[np.bool_]:
        indices, timestamps = _validated_timeline(frame_indices, timestamps_s)
        self.validate_against_timeline(indices, timestamps)
        return (
            (indices >= self.neutral_interval.start.frame_index)
            & (indices <= self.neutral_interval.end.frame_index)
            & (timestamps >= self.neutral_interval.start.pts_s)
            & (timestamps <= self.neutral_interval.end.pts_s)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.temporal_selection.v1",
            "transform_kind": "temporal_analysis_interval",
            "source_video_sha256": self.source_video_sha256,
            "analysis_start": self.analysis_start.to_dict(),
            "neutral_interval": self.neutral_interval.to_dict(),
            "neutral_reference": self.neutral_reference.to_dict(),
            "movement_onset": self.movement_onset.to_dict(),
            "movement_end": self.movement_end.to_dict(),
            "analysis_stop": self.analysis_stop.to_dict(),
            "pre_motion_margin_s": self.pre_motion_margin_s,
            "post_motion_margin_s": self.post_motion_margin_s,
            "neutral_to_onset_margin_s": self.neutral_to_onset_margin_s,
            "markers_are_independent_and_reviewable": True,
            "source_video_is_not_trimmed_or_reencoded": True,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TemporalSelection:
        return cls(
            analysis_start=FramePTS.from_dict(payload["analysis_start"]),
            neutral_interval=FramePTSInterval.from_dict(payload["neutral_interval"]),
            neutral_reference=FramePTS.from_dict(payload["neutral_reference"]),
            movement_onset=FramePTS.from_dict(payload["movement_onset"]),
            movement_end=FramePTS.from_dict(payload["movement_end"]),
            analysis_stop=FramePTS.from_dict(payload["analysis_stop"]),
            source_video_sha256=str(payload.get("source_video_sha256", "")),
        )

    @classmethod
    def from_timeline(
        cls,
        frame_indices: object,
        timestamps_s: object,
        *,
        analysis_start_frame: int,
        neutral_start_frame: int,
        neutral_reference_frame: int,
        neutral_end_frame: int,
        movement_onset_frame: int,
        movement_end_frame: int,
        analysis_stop_frame: int,
        source_video_sha256: str = "",
    ) -> TemporalSelection:
        indices, timestamps = _validated_timeline(frame_indices, timestamps_s)
        lookup = {int(frame): float(timestamps[index]) for index, frame in enumerate(indices)}

        def point(frame_index: int) -> FramePTS:
            if int(frame_index) not in lookup:
                raise ValueError(f"selected frame {frame_index} is absent from source timeline")
            return FramePTS(int(frame_index), lookup[int(frame_index)])

        return cls(
            analysis_start=point(analysis_start_frame),
            neutral_interval=FramePTSInterval(point(neutral_start_frame), point(neutral_end_frame)),
            neutral_reference=point(neutral_reference_frame),
            movement_onset=point(movement_onset_frame),
            movement_end=point(movement_end_frame),
            analysis_stop=point(analysis_stop_frame),
            source_video_sha256=source_video_sha256,
        )


@dataclass(frozen=True, slots=True)
class SelectionProvenance:
    """Persistence envelope keeping spatial and temporal transforms distinct."""

    spatial: LockedSpatialSelection
    temporal: TemporalSelection

    def __post_init__(self) -> None:
        spatial_hash = self.spatial.source_video_sha256
        temporal_hash = self.temporal.source_video_sha256
        if spatial_hash and temporal_hash and spatial_hash != temporal_hash:
            raise ValueError("spatial and temporal selections refer to different source videos")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "cervical_imu_lab.video_selection_provenance.v1",
            "spatial_transform": self.spatial.to_dict(),
            "temporal_transform": self.temporal.to_dict(),
            "transforms_are_independent": True,
        }


def _validated_timeline(
    frame_indices: object,
    timestamps_s: object,
) -> tuple[NDArray[np.int64], FloatArray]:
    indices = np.asarray(frame_indices, dtype=np.int64)
    timestamps = np.asarray(timestamps_s, dtype=np.float64)
    if indices.ndim != 1 or timestamps.ndim != 1 or indices.shape != timestamps.shape:
        raise ValueError("frame indices and presentation timestamps must be equal-length vectors")
    if indices.size == 0:
        raise ValueError("source timeline cannot be empty")
    if not np.isfinite(timestamps).all():
        raise ValueError("source presentation timestamps must be finite")
    if np.any(np.diff(indices) <= 0):
        raise ValueError("source frame indices must be strictly increasing")
    if np.any(np.diff(timestamps) <= 0.0):
        raise ValueError("source presentation timestamps must be strictly increasing")
    return indices, timestamps


__all__ = [
    "EffectiveROI",
    "FramePTS",
    "FramePTSInterval",
    "LockedSpatialSelection",
    "PixelROI",
    "SelectionProvenance",
    "SpatialCoordinateMap",
    "TemporalSelection",
]
