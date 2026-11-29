"""A32 entry point: exactly the shared A37 saved-position data preparation."""

from .analysis_geometry import build_geometry_data

FIGURE_ID = "geometry_retained_postures"


def build_retained_postures(result, analysis=None):
    return build_geometry_data(result, FIGURE_ID, analysis)
