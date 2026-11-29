"""Orientation and external-curve estimation public API."""

from .curve import BODY_RELATIVE, GRAVITY_ALIGNED, CurveConfig, estimate_external_curves
from .orientation import (
    GyroBiasPolicy,
    OrientationBranchConfig,
    OrientationConfig,
    OrientationEstimator,
    estimate_orientation,
    estimate_orientation_branch,
)
from .rotations import (
    normalize_quaternion,
    quaternion_conjugate,
    quaternion_from_two_vectors,
    quaternion_multiply,
    quaternion_to_matrix,
    quaternion_to_rotvec,
    relative_quaternion,
    rotate_vector,
    rotvec_to_quaternion,
)
from .sensitivity import analyze_curve_sensitivity


def analyze_trial(*args, **kwargs):
    """Lazy public wrapper avoiding calibration/estimation import cycles."""

    from .pipeline import analyze_trial as implementation

    return implementation(*args, **kwargs)


def analyze_corpus(*args, **kwargs):
    """Lazy public wrapper avoiding calibration/estimation import cycles."""

    from .pipeline import analyze_corpus as implementation

    return implementation(*args, **kwargs)

__all__ = [
    "OrientationConfig",
    "OrientationBranchConfig",
    "OrientationEstimator",
    "GyroBiasPolicy",
    "BODY_RELATIVE",
    "GRAVITY_ALIGNED",
    "CurveConfig",
    "estimate_orientation",
    "estimate_orientation_branch",
    "estimate_external_curves",
    "analyze_curve_sensitivity",
    "analyze_corpus",
    "analyze_trial",
    "normalize_quaternion",
    "quaternion_conjugate",
    "quaternion_from_two_vectors",
    "quaternion_multiply",
    "quaternion_to_matrix",
    "quaternion_to_rotvec",
    "relative_quaternion",
    "rotate_vector",
    "rotvec_to_quaternion",
]
