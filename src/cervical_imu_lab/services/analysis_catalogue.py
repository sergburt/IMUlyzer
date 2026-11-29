"""Analysis navigation catalogue; stable IDs are independent of display numbers."""

from .analysis_grid_blocks import GRID_BLOCKS

NEW_FIGURES = {
    "comparison_angle_phase": "External angle per phase · IMU and Video · flexion / extension",
    "comparison_angle_disagreement": "External angle per phase · IMU − Video disagreement",
    "comparison_angle_grid": "External angle · all-trial grid with disagreement",
    "comparison_chain_postures": "Holder chains · IMU and Video · start / end × flexion / extension",
    "comparison_chain_grid": "Holder chains · IMU and Video · all-trial grid",
    "comparison_endpoint_disagreement": "External-angle change · IMU − Video disagreement",
    "comparison_displacement_disagreement": "Per-sensor displacement · IMU − Video disagreement",
    "comparison_displacement_phase": "Per-sensor displacement profiles · IMU and Video medians",
    "comparison_displacement_phase_disagreement": "Per-sensor displacement profiles · paired disagreement",
}

DEFAULT_TRAJECTORIES = tuple(NEW_FIGURES)[:5]
NEW_FIGURES.update({
    fid: block.title for fid, block in GRID_BLOCKS.items()
})
DEFAULT_DISTRIBUTIONS = (
    "endpoint_angle_combined",
    "comparison_endpoint_disagreement",
    "sensor_displacement_combined",
    "comparison_displacement_disagreement",
    "comparison_displacement_phase",
    "comparison_displacement_phase_disagreement",
)
REPEATABILITY_GAP_FIGURES = {
    "repeatability_signed_gap": "Signed repeatability disagreement · IMU − Video",
    "repeatability_magnitude_gap": "Phase-resolved variability difference · IMU − Video",
    "repeatability_rmse_gap": "Whole-trial repeatability RMSE difference · IMU − Video",
    "repeatability_vector_gap": "Sensor displacement repeatability difference · IMU − Video",
}
REPEATABILITY = (
    "within_stratum_differences",
    "phase_angle_repeatability",
    "trial_angle_rmse",
    "sensor_vector_repeatability",
    "sensor_phase_heatmap",
    "comparison_sensor_phase_heatmap",
    "supplementary_spatial_profile_icc",
) + tuple(REPEATABILITY_GAP_FIGURES)
REPEATABILITY_VIDEO_IDS = frozenset({
    "within_stratum_differences", "phase_angle_repeatability",
    "comparison_sensor_phase_heatmap", "supplementary_spatial_profile_icc",
})
PROFILE_FIGURES = frozenset(NEW_FIGURES) | REPEATABILITY_VIDEO_IDS | frozenset(REPEATABILITY_GAP_FIGURES)
FULL_RANGE_GEOMETRY = {
    "geometry_retained_postures_full_range": "geometry_retained_postures",
    "geometry_phase_summary_full_range": "geometry_phase_summary",
    "geometry_trial_scores_full_range": "geometry_trial_scores",
    "geometry_location_scores_full_range": "geometry_location_scores",
}
GEOMETRY_FIGURES = {
    "geometry_retained_postures": "Saved sensor positions · median start/end postures",
    "geometry_phase_summary": "Spatial detail omitted · phase profiles and end posture",
    "geometry_location_phase": "Spatial detail omitted · location × phase",
    "geometry_trial_scores": "Spatial detail omitted · paired whole-movement trial scores",
    "geometry_location_scores": "Spatial detail omitted · location-wise paired scores",
    "geometry_chain_postures": "Fewer sensors · median start/end postures",
}
GEOMETRY_FIGURES.update({fid: GEOMETRY_FIGURES[base] + " · 2–8 sensors"
                         for fid, base in FULL_RANGE_GEOMETRY.items()})
FIGURE_HOMES = {
    # Keep the old key for session compatibility; only the visible title changes.
    "explore": DEFAULT_TRAJECTORIES
    + (
        "external_angle_overlay_total",
        "external_angle_overlay_flexion",
        "external_angle_overlay_extension",
        "trajectory_flexion",
        "trajectory_extension",
    ),
    "distributions": DEFAULT_DISTRIBUTIONS
    + (
        "endpoint_angle_flexion",
        "endpoint_angle_extension",
        "sensor_displacement_flexion",
        "sensor_displacement_extension",
    ),
    "repeatability": REPEATABILITY,
    "geometry": tuple(GEOMETRY_FIGURES),
}
DEFAULT_FIGURES = frozenset(DEFAULT_TRAJECTORIES + DEFAULT_DISTRIBUTIONS + REPEATABILITY + tuple(GEOMETRY_FIGURES))
FIGURE_NUMBERS = {
    figure_id: f"A{index}"
    for index, figure_id in enumerate((item for group in FIGURE_HOMES.values() for item in group), 1)
}
# Add suffixes only after assigning the historical numbers. Never renumber A4–A37.
FIGURE_NUMBERS.update({fid: block.code for fid, block in GRID_BLOCKS.items()})
FIGURE_HOMES["explore"] = tuple(
    item for parent in FIGURE_HOMES["explore"]
    for item in (parent, *(fid for fid, block in GRID_BLOCKS.items() if block.parent == parent))
)
DEFAULT_FIGURES |= frozenset(GRID_BLOCKS)
