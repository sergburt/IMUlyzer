"""Holder-referenced image scale with explicit uncertainty and outlier evidence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from cervical_imu_lab.video.models import HolderAnnotation, HolderEdge, HolderGeometryProfile


@dataclass(frozen=True, slots=True)
class ScaleEstimate:
    """A physical-dimension-referenced, not camera-calibrated, metric scale.

    ``standard_uncertainty_mm_per_px`` is only the robust between-holder
    scatter contribution.  Zero scatter from one holder, identical pixel
    heights, or shared camera projection is not zero measurement uncertainty:
    endpoint digitization, physical-dimension tolerance, perspective, and
    correlated observations still need a separate propagated uncertainty model.
    """

    mm_per_px: float
    mad_mm_per_px: float
    standard_uncertainty_mm_per_px: float
    candidate_mm_per_px: tuple[float, ...]
    inlier_sensor_ids: tuple[str, ...]
    outlier_sensor_ids: tuple[str, ...]
    reference_edge_height_mm: float
    evidence_type: str = "investigator-specified rigid-holder rear-edge dimension"
    camera_calibrated: bool = False
    uncertainty_kind: str = "between_holder_scatter_only"
    uncertainty_complete: bool = False
    unmodeled_uncertainty_sources: tuple[str, ...] = (
        "endpoint digitization",
        "physical holder dimension tolerance",
        "lens distortion and perspective",
        "out-of-plane holder tilt",
        "correlated holder and camera observations",
    )

    def __post_init__(self) -> None:
        if not np.isfinite(self.mm_per_px) or self.mm_per_px <= 0.0:
            raise ValueError("pooled holder scale must be positive finite mm/px")
        if not np.isfinite(self.mad_mm_per_px) or self.mad_mm_per_px < 0.0:
            raise ValueError("scale dispersion cannot be negative")
        if not np.isfinite(self.standard_uncertainty_mm_per_px) or self.standard_uncertainty_mm_per_px < 0.0:
            raise ValueError("scale standard uncertainty cannot be negative")
        if not self.inlier_sensor_ids:
            raise ValueError("at least one valid holder is required for scale estimation")


def estimate_holder_scale(
    annotation_or_edges: HolderAnnotation | Sequence[HolderEdge],
    profile: HolderGeometryProfile,
    *,
    maximum_modified_z: float = 3.5,
    minimum_confidence: float = 0.1,
) -> ScaleEstimate:
    """Pool H / observed edge height using a robust median and MAD.

    Edge-length variation is reported rather than normalized away: perspective,
    out-of-plane motion, occlusion, and endpoint error are all plausible causes.
    """

    if not np.isfinite(maximum_modified_z) or maximum_modified_z <= 0.0:
        raise ValueError("modified-z rejection threshold must be positive finite")
    edges = (
        annotation_or_edges.edges
        if isinstance(annotation_or_edges, HolderAnnotation)
        else annotation_or_edges
    )
    observed = tuple(
        edge
        for edge in edges
        if edge.visible and edge.confidence >= minimum_confidence and edge.sensor_id in profile.sensor_ids
    )
    if not observed:
        raise ValueError("holder-referenced metric scale requires at least one reliable visible edge")
    if profile.reference_edge_length_px is not None:
        scale = profile.edge_height_mm / profile.reference_edge_length_px
        return ScaleEstimate(
            mm_per_px=scale, mad_mm_per_px=0., standard_uncertainty_mm_per_px=0.,
            candidate_mm_per_px=(scale,),
            inlier_sensor_ids=tuple(edge.sensor_id for edge in observed), outlier_sensor_ids=(),
            reference_edge_height_mm=profile.edge_height_mm,
            evidence_type="one separately mapped common reference edge for all holders",
            uncertainty_kind="single_reference_no_independent_scatter_uncertainty_unquantified",
        )
    candidates = np.asarray([
        profile.edge_height_mm / float(profile.centre_scale_length(edge.length_px)) for edge in observed
    ], dtype=np.float64)
    preliminary = float(np.median(candidates))
    deviations = np.abs(candidates - preliminary)
    mad = float(np.median(deviations))
    if mad > np.finfo(np.float64).eps:
        inlier_mask = 0.6744897501960817 * deviations / mad <= maximum_modified_z
    else:
        # Exact agreement of most holders should not silently include a gross outlier.
        tolerance = max(np.finfo(np.float64).eps * 16.0, abs(preliminary) * 1e-6)
        inlier_mask = deviations <= tolerance
    if not np.any(inlier_mask):
        inlier_mask[np.argmin(deviations)] = True
    retained = candidates[inlier_mask]
    pooled = float(np.median(retained))
    retained_mad = float(np.median(np.abs(retained - pooled)))
    robust_sigma = 1.482602218505602 * retained_mad
    standard_uncertainty = float(robust_sigma / np.sqrt(len(retained)))
    return ScaleEstimate(
        mm_per_px=pooled,
        mad_mm_per_px=retained_mad,
        standard_uncertainty_mm_per_px=standard_uncertainty,
        candidate_mm_per_px=tuple(float(value) for value in candidates),
        inlier_sensor_ids=tuple(
            edge.sensor_id for edge, included in zip(observed, inlier_mask, strict=True) if included
        ),
        outlier_sensor_ids=tuple(
            edge.sensor_id for edge, included in zip(observed, inlier_mask, strict=True) if not included
        ),
        reference_edge_height_mm=profile.edge_height_mm,
    )


def edge_scale_mm_per_px(edge: HolderEdge, profile: HolderGeometryProfile) -> float:
    return float(profile.edge_height_mm / profile.centre_scale_length(edge.length_px))


__all__ = ["ScaleEstimate", "edge_scale_mm_per_px", "estimate_holder_scale"]
