"""One display-only scale for projected overlap thickness, never physical contact."""

import re

import numpy as np

DEFAULT_SCALE = ((0.0, "#0d9488"), (4.0, "#facc15"), (7.0, "#fdba74"), (10.0, "#dc2626"))
UNKNOWN_COLOR = "#94a3b8"
DEPTH_DESCRIPTION = (
    "Projected overlap thickness (mm), not physical 3D penetration: the diameter of the "
    "largest circle fitting inside the overlapping camera-projected outlines, estimated "
    "on the saved raster using the common reference scale. A grade starts at its threshold "
    "(≥ mm). Proximity/contact alone is acceptable. Grey means unavailable or model-only. "
    "Historical sidecars without this metric must be rebuilt for millimetre grading."
)


def normalize_scale(rows):
    if not 1 <= len(rows) <= 32:
        raise ValueError("Use between 1 and 32 scale rows")
    result = []
    for threshold, color in rows:
        threshold = float(threshold)
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Thresholds must be finite, non-negative millimetres")
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError("Choose a valid RGB colour")
        result.append((threshold, color.lower()))
    result.sort()
    if result[0][0] != 0 or len({value for value, _ in result}) != len(result):
        raise ValueError("Keep a 0 mm row and use unique thresholds")
    return tuple(result)


def grade_values(values, scale=DEFAULT_SCALE):
    scale = normalize_scale(scale)
    values = np.asarray(values, dtype=float)
    return np.where(
        np.isfinite(values) & (values >= 0),
        np.searchsorted([row[0] for row in scale], values, side="right") - 1,
        -1,
    )


def measured_depths(report):
    depth = getattr(report, "projected_overlap_depth_mm", None)
    if depth is None:
        return np.full(report.status.shape, np.nan)
    return np.where(report.measured_pair & np.isfinite(depth), depth, np.nan)


def holder_color(report, frame_index, holder, scale=DEFAULT_SCALE):
    """Worst known pair wins; any unknown prevents a misleading all-clear grade."""
    scale = normalize_scale(scale)
    rows = np.flatnonzero(report.frame_indices == frame_index)
    columns = [i for i, pair in enumerate(report.sensor_pairs) if holder in pair]
    if not len(rows) or not columns:
        return UNKNOWN_COLOR
    depth = getattr(report, "projected_overlap_depth_mm", None)
    if depth is None:
        return UNKNOWN_COLOR
    values = np.where(report.measured_pair[rows[0], columns], depth[rows[0], columns], np.nan)
    grades = grade_values(values, scale)
    finite = grades[grades >= 0]
    worst = int(finite.max()) if finite.size else -1
    if worst < 0 or (worst == 0 and np.any(grades < 0)):
        return UNKNOWN_COLOR
    return scale[worst][1]
