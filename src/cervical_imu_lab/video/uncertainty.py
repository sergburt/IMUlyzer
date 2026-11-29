"""First-order and Monte Carlo holder/video measurement uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class HolderUncertaintyBudget:
    endpoint_sigma_px: float = 1.0
    edge_height_sigma_mm: float = 0.0
    center_offset_parallel_sigma_mm: float = 0.0
    center_offset_normal_sigma_mm: float = 0.0
    synchronization_sigma_s: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "endpoint_sigma_px",
            "edge_height_sigma_mm",
            "center_offset_parallel_sigma_mm",
            "center_offset_normal_sigma_mm",
            "synchronization_sigma_s",
        ):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class HolderPoseUncertainty:
    edge_length_px: float
    orientation_sigma_rad: float
    orientation_sigma_deg: float
    scale_sigma_mm_per_px: float
    center_sigma_px: float
    center_sigma_mm: float
    offset_rotation_sigma_mm: float
    offset_dimension_sigma_mm: float
    assumptions: tuple[str, ...]


def estimate_holder_pose_uncertainty(
    *,
    edge_length_px: float,
    edge_height_mm: float,
    center_offset_parallel_mm: float = 0.0,
    center_offset_normal_mm: float = 0.0,
    budget: HolderUncertaintyBudget | None = None,
) -> HolderPoseUncertainty:
    physical = (
        edge_length_px,
        edge_height_mm,
        center_offset_parallel_mm,
        center_offset_normal_mm,
    )
    if not np.all(np.isfinite(physical)) or edge_length_px <= 0 or edge_height_mm <= 0:
        raise ValueError("observed edge length and documented physical edge height must be positive")
    uncertainty = budget or HolderUncertaintyBudget()
    sigma_edge_px = np.sqrt(2.0) * uncertainty.endpoint_sigma_px
    sigma_orientation = sigma_edge_px / edge_length_px
    mm_per_px = edge_height_mm / edge_length_px
    sigma_scale = np.hypot(
        uncertainty.edge_height_sigma_mm / edge_length_px,
        edge_height_mm * sigma_edge_px / edge_length_px**2,
    )
    perpendicular_offset = float(np.hypot(center_offset_parallel_mm, center_offset_normal_mm))
    sigma_rotation_mm = perpendicular_offset * sigma_orientation
    # The image-space offset is L*d/H.  Uncertainty in the independently
    # measured holder height therefore moves a nonzero sensing-center offset,
    # even when both investigator-mapped endpoints are known exactly.  After
    # conversion using the nominal H/L scale, its first-order contribution is
    # |d|*sigma(H)/H in millimetres.
    sigma_dimension_mm = perpendicular_offset * uncertainty.edge_height_sigma_mm / edge_height_mm
    sigma_midpoint_mm = uncertainty.endpoint_sigma_px / np.sqrt(2.0) * mm_per_px
    sigma_offset_mm = float(
        np.hypot(uncertainty.center_offset_parallel_sigma_mm, uncertainty.center_offset_normal_sigma_mm)
    )
    sigma_center_mm = float(
        np.sqrt(
            sigma_midpoint_mm**2
            + sigma_rotation_mm**2
            + sigma_dimension_mm**2
            + sigma_offset_mm**2
        )
    )
    return HolderPoseUncertainty(
        edge_length_px=float(edge_length_px),
        orientation_sigma_rad=float(sigma_orientation),
        orientation_sigma_deg=float(np.rad2deg(sigma_orientation)),
        scale_sigma_mm_per_px=float(sigma_scale),
        center_sigma_px=float(sigma_center_mm / mm_per_px),
        center_sigma_mm=sigma_center_mm,
        offset_rotation_sigma_mm=float(sigma_rotation_mm),
        offset_dimension_sigma_mm=float(sigma_dimension_mm),
        assumptions=(
            "independent isotropic endpoint digitization uncertainty",
            "documented rigid holder geometry",
            "local approximately coplanar projection",
            "lens distortion and out-of-plane tilt not independently calibrated",
        ),
    )


def monte_carlo_holder_center(
    lower_xy: tuple[float, float] | NDArray[np.float64],
    upper_xy: tuple[float, float] | NDArray[np.float64],
    *,
    edge_height_mm: float,
    center_offset_parallel_mm: float = 0.0,
    center_offset_normal_mm: float = 0.0,
    facing_sign: int = 1,
    budget: HolderUncertaintyBudget | None = None,
    samples: int = 2_000,
    seed: int = 0,
) -> dict[str, Any]:
    physical = (edge_height_mm, center_offset_parallel_mm, center_offset_normal_mm)
    if not np.all(np.isfinite(physical)) or edge_height_mm <= 0 or samples < 20 or facing_sign not in {-1, 1}:
        raise ValueError("Monte Carlo requires positive documented edge size, >=20 samples and facing ±1")
    uncertainty = budget or HolderUncertaintyBudget()
    lower = np.asarray(lower_xy, dtype=np.float64)
    upper = np.asarray(upper_xy, dtype=np.float64)
    if lower.shape != (2,) or upper.shape != (2,) or not np.all(np.isfinite([lower, upper])):
        raise ValueError("holder-edge endpoints must be finite two-dimensional points")
    rng = np.random.default_rng(seed)
    lower_draw = lower + rng.normal(0.0, uncertainty.endpoint_sigma_px, size=(samples, 2))
    upper_draw = upper + rng.normal(0.0, uncertainty.endpoint_sigma_px, size=(samples, 2))
    vector = upper_draw - lower_draw
    lengths = np.linalg.norm(vector, axis=1)
    valid = lengths > 1e-9
    if np.count_nonzero(valid) < max(20, int(samples * 0.9)):
        raise ValueError("holder-edge digitization uncertainty makes the edge orientation unidentified")
    vector = vector[valid]
    lengths = lengths[valid]
    midpoint = (lower_draw[valid] + upper_draw[valid]) / 2.0
    tangent = vector / lengths[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    height_draw = edge_height_mm + rng.normal(0.0, uncertainty.edge_height_sigma_mm, size=lengths.size)
    parallel_draw = center_offset_parallel_mm + rng.normal(
        0.0, uncertainty.center_offset_parallel_sigma_mm, size=lengths.size
    )
    normal_draw = center_offset_normal_mm + rng.normal(
        0.0, uncertainty.center_offset_normal_sigma_mm, size=lengths.size
    )
    physically_valid = height_draw > 0
    if not np.all(physically_valid):
        vector = vector[physically_valid]
        midpoint = midpoint[physically_valid]
        tangent = tangent[physically_valid]
        normal = normal[physically_valid]
        lengths = lengths[physically_valid]
        height_draw = height_draw[physically_valid]
        parallel_draw = parallel_draw[physically_valid]
        normal_draw = normal_draw[physically_valid]
    if lengths.size < max(20, int(samples * 0.9)):
        raise ValueError(
            "holder-height uncertainty leaves insufficient physically valid Monte Carlo draws"
        )
    offsets_px = lengths[:, None] / height_draw[:, None] * (
        parallel_draw[:, None] * tangent + facing_sign * normal_draw[:, None] * normal
    )
    centers = midpoint + offsets_px
    covariance = np.cov(centers.T, ddof=1)
    orientation = np.arctan2(vector[:, 1], vector[:, 0])
    # Independent Monte Carlo draws have no chronological ordering.  Unwrapping
    # them would manufacture a random walk through +/-pi and can report many
    # complete revolutions of uncertainty for a single static rear edge.  The
    # circular resultant is invariant to both draw order and the angle cut.
    mean_sine = float(np.mean(np.sin(orientation)))
    mean_cosine = float(np.mean(np.cos(orientation)))
    resultant_length = float(np.clip(np.hypot(mean_sine, mean_cosine), 0.0, 1.0))
    orientation_identifiable = resultant_length >= 0.1
    circular_sigma_rad = (
        float(np.sqrt(max(0.0, -2.0 * np.log(resultant_length))))
        if orientation_identifiable
        else float("nan")
    )
    return {
        "centers_xy": centers,
        "mean_xy": np.mean(centers, axis=0),
        "covariance_px2": covariance,
        "lower_xy": np.quantile(centers, 0.025, axis=0),
        "upper_xy": np.quantile(centers, 0.975, axis=0),
        "orientation_sigma_deg": float(np.rad2deg(circular_sigma_rad)),
        "orientation_sigma_method": "circular standard deviation from directional resultant",
        "orientation_resultant_length": resultant_length,
        "orientation_identifiable": orientation_identifiable,
        "sample_count": int(centers.shape[0]),
        "random_seed": int(seed),
        "independent_accuracy": False,
    }
