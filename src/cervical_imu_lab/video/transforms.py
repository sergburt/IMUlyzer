"""Explicit image, crop, physiological, and moving-base coordinate transforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _points(values: object) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0 or array.shape[-1] != 2:
        raise ValueError("image coordinates must have a final axis of length two")
    return array


@dataclass(frozen=True, slots=True)
class ImageTransform:
    """Exact coordinate bookkeeping for rotation, crop, and deterministic resize.

    Coordinates denote pixel centres.  Resize mapping follows OpenCV's
    half-pixel convention, so transforming a point into a prepared tracker
    image and back is an exact inverse (up to floating-point roundoff).  The
    image resampling itself is not lossless and is never described as adding
    measurement resolution.
    """

    raw_width: int
    raw_height: int
    rotation_degrees: int = 0
    crop_xywh: tuple[int, int, int, int] | None = None
    resize_wh: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.raw_width <= 0 or self.raw_height <= 0:
            raise ValueError("raw image dimensions must be positive")
        normalized = int(self.rotation_degrees) % 360
        if normalized not in {0, 90, 180, 270}:
            raise ValueError("encoded image rotation must be a multiple of ninety degrees")
        object.__setattr__(self, "rotation_degrees", normalized)
        if self.crop_xywh is not None:
            x, y, width, height = self.crop_xywh
            upright_width, upright_height = self.upright_size
            if min(x, y) < 0 or min(width, height) <= 0:
                raise ValueError("crop origin must be non-negative and crop size positive")
            if x + width > upright_width or y + height > upright_height:
                raise ValueError("crop must lie entirely within the upright frame")
        if self.resize_wh is not None:
            width, height = self.resize_wh
            if width <= 0 or height <= 0:
                raise ValueError("prepared image dimensions must be positive")

    @property
    def upright_size(self) -> tuple[int, int]:
        if self.rotation_degrees in {90, 270}:
            return self.raw_height, self.raw_width
        return self.raw_width, self.raw_height

    @property
    def crop_size(self) -> tuple[int, int]:
        if self.crop_xywh is None:
            return self.upright_size
        return self.crop_xywh[2], self.crop_xywh[3]

    @property
    def prepared_size(self) -> tuple[int, int]:
        return self.crop_size if self.resize_wh is None else self.resize_wh

    def raw_to_upright(self, points_xy: object) -> FloatArray:
        points = _points(points_xy)
        x, y = points[..., 0], points[..., 1]
        match self.rotation_degrees:
            case 0:
                output = np.stack((x, y), axis=-1)
            case 90:
                # PyAV rotation metadata and numpy.rot90 use positive CCW.
                output = np.stack((y, self.raw_width - 1 - x), axis=-1)
            case 180:
                output = np.stack((self.raw_width - 1 - x, self.raw_height - 1 - y), axis=-1)
            case 270:
                output = np.stack((self.raw_height - 1 - y, x), axis=-1)
        return output

    def upright_to_raw(self, points_xy: object) -> FloatArray:
        points = _points(points_xy)
        x, y = points[..., 0], points[..., 1]
        match self.rotation_degrees:
            case 0:
                output = np.stack((x, y), axis=-1)
            case 90:
                output = np.stack((self.raw_width - 1 - y, x), axis=-1)
            case 180:
                output = np.stack((self.raw_width - 1 - x, self.raw_height - 1 - y), axis=-1)
            case 270:
                output = np.stack((y, self.raw_height - 1 - x), axis=-1)
        return output

    def upright_to_crop(self, points_xy: object) -> FloatArray:
        points = _points(points_xy).copy()
        if self.crop_xywh is not None:
            points -= np.asarray(self.crop_xywh[:2], dtype=np.float64)
        return points

    def crop_to_upright(self, points_xy: object) -> FloatArray:
        points = _points(points_xy).copy()
        if self.crop_xywh is not None:
            points += np.asarray(self.crop_xywh[:2], dtype=np.float64)
        return points

    def raw_to_crop(self, points_xy: object) -> FloatArray:
        return self.upright_to_crop(self.raw_to_upright(points_xy))

    def crop_to_raw(self, points_xy: object) -> FloatArray:
        return self.upright_to_raw(self.crop_to_upright(points_xy))

    def crop_to_prepared(self, points_xy: object) -> FloatArray:
        """Map crop pixel centres to a resized prepared image."""

        points = _points(points_xy).copy()
        if self.resize_wh is None:
            return points
        crop_width, crop_height = self.crop_size
        output_width, output_height = self.resize_wh
        scale = np.asarray(
            (output_width / crop_width, output_height / crop_height),
            dtype=np.float64,
        )
        return (points + 0.5) * scale - 0.5

    def prepared_to_crop(self, points_xy: object) -> FloatArray:
        """Invert :meth:`crop_to_prepared` exactly for continuous coordinates."""

        points = _points(points_xy).copy()
        if self.resize_wh is None:
            return points
        crop_width, crop_height = self.crop_size
        output_width, output_height = self.resize_wh
        inverse_scale = np.asarray(
            (crop_width / output_width, crop_height / output_height),
            dtype=np.float64,
        )
        return (points + 0.5) * inverse_scale - 0.5

    def raw_to_prepared(self, points_xy: object) -> FloatArray:
        return self.crop_to_prepared(self.raw_to_crop(points_xy))

    def prepared_to_raw(self, points_xy: object) -> FloatArray:
        return self.crop_to_raw(self.prepared_to_crop(points_xy))

    def upright_to_prepared(self, points_xy: object) -> FloatArray:
        return self.crop_to_prepared(self.upright_to_crop(points_xy))

    def prepared_to_upright(self, points_xy: object) -> FloatArray:
        return self.crop_to_upright(self.prepared_to_crop(points_xy))


def physiological_image_positions(
    points_xy: object,
    base_index: int,
    *,
    mm_per_px: float = 1.0,
    x_sign: int = 1,
) -> FloatArray:
    """Translate to the base and map image-downward Y into cranial-positive Y."""

    points = _points(points_xy)
    if points.ndim not in {2, 3}:
        raise ValueError("holder coordinates must have shape (holder, 2) or (time, holder, 2)")
    if not 0 <= base_index < points.shape[-2]:
        raise IndexError("base holder index is outside the holder axis")
    if not np.isfinite(mm_per_px) or mm_per_px <= 0.0:
        raise ValueError("image scale must be positive finite mm/px")
    if x_sign not in {-1, 1}:
        raise ValueError("declared anterior image direction must be -1 or +1")
    base_positions = np.take(points, [base_index], axis=-2)
    output = (points - base_positions) * float(mm_per_px)
    output[..., 0] *= x_sign
    output[..., 1] *= -1.0
    if points.ndim == 2:
        if not np.isfinite(base_positions).all():
            raise ValueError("physiological anchoring requires a visible finite base holder")
        output[base_index] = 0.0
    else:
        base_visible = np.isfinite(base_positions[:, 0]).all(axis=1)
        output[base_visible, base_index, :] = 0.0
        output[~base_visible] = np.nan
    return output


def body_relative_positions(
    positions_xy: object,
    base_index: int,
    base_orientation_rad: object,
    *,
    reference_orientation_rad: float | None = None,
) -> FloatArray:
    """Remove measured base motion without forcing a physiological curve shape.

    Positions and orientations must already share the same declared Cartesian
    handedness.  A reference angle preserves the baseline frame; without one the
    first finite orientation is used.  Invalid observations remain NaN.
    """

    points = _points(positions_xy)
    if points.ndim != 3:
        raise ValueError("time-varying holder positions must have shape (time, holder, 2)")
    if not 0 <= base_index < points.shape[1]:
        raise IndexError("base holder index is outside the holder axis")
    orientations = np.asarray(base_orientation_rad, dtype=np.float64)
    if orientations.shape != (points.shape[0],):
        raise ValueError("base orientations must have one entry per frame")
    finite = np.isfinite(orientations)
    if not np.any(finite):
        raise ValueError("at least one valid base orientation is required")
    reference = float(orientations[np.flatnonzero(finite)[0]])
    if reference_orientation_rad is not None:
        reference = float(reference_orientation_rad)
    if not np.isfinite(reference):
        raise ValueError("reference base orientation must be finite")

    anchored = points - points[:, base_index : base_index + 1]
    delta = orientations - reference
    cosine = np.cos(delta)
    sine = np.sin(delta)
    output = np.empty_like(anchored)
    # Multiplication by R(-delta) with row-vector point storage.
    output[..., 0] = anchored[..., 0] * cosine[:, None] + anchored[..., 1] * sine[:, None]
    output[..., 1] = -anchored[..., 0] * sine[:, None] + anchored[..., 1] * cosine[:, None]
    output[finite, base_index, :] = 0.0
    output[~finite] = np.nan
    return output


__all__ = ["ImageTransform", "body_relative_positions", "physiological_image_positions"]
