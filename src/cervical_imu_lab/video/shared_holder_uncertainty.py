"""First-order covariance of mapped image centres with common holder metrology.

This is a diagnostic of c = m + L/H * (a*t + b*f*n), not an uncertainty
estimate for reconstructed anatomy or absolute/relative metric positions.
Millimetre summaries convert image covariance using the NOMINAL image scale.
The common reference length, height and offsets are each one shared input,
not independent measurements repeated for every holder.
"""

import numpy as np

from .uncertainty import HolderUncertaintyBudget
from .geometry_policy import effective_profile


def mapped_center_uncertainty(edges, profile, budget=None, *, use_offsets=True):
    profile = effective_profile(profile, use_offsets)
    budget = budget or HolderUncertaintyBudget()
    edges = tuple(edge for edge in edges if edge.visible)
    if not edges or len({edge.sensor_id for edge in edges}) != len(edges):
        raise ValueError("Map distinct visible holder edges to calculate uncertainty")
    if any(edge.sensor_id not in profile.sensor_ids for edge in edges):
        raise ValueError("Uncertainty holder identities differ from the measured profile")
    points = np.asarray([edge.endpoints_xy for edge in edges], float)
    vectors = points[:, 1] - points[:, 0]
    lengths = np.linalg.norm(vectors, axis=1)
    tangent = vectors / lengths[:, None]
    normal = np.stack((-tangent[:, 1], tangent[:, 0]), axis=1)
    height = profile.edge_height_mm
    common = profile.reference_edge_length_px is not None
    reference_lengths = np.asarray(profile.centre_scale_length(lengths), float)
    scales = height / reference_lengths
    k = reference_lengths / height
    parallel = profile.center_offset_parallel_mm
    perpendicular = profile.facing_sign * profile.center_offset_normal_mm
    offset = parallel * tangent + perpendicular * normal
    offset_rotation = parallel * normal - perpendicular * tangent
    endpoint_variance = budget.endpoint_sigma_px**2
    orientation_variance = 2 * endpoint_variance / lengths**2
    local = np.zeros((2 * len(edges), 2 * len(edges)))
    shared_jacobian = np.zeros((2 * len(edges), 4))
    for i in range(len(edges)):
        block = slice(2 * i, 2 * i + 2)
        # Midpoint and edge-vector errors are uncorrelated for equal independent
        # isotropic endpoint errors. Length and direction errors are orthogonal.
        local[block, block] = endpoint_variance / 2 * np.eye(2) + (
            k[i]**2 * orientation_variance[i] * np.outer(offset_rotation[i], offset_rotation[i]))
        if not common:
            local[block, block] += 2 * endpoint_variance * np.outer(offset[i], offset[i]) / height**2
        shared_jacobian[block, 0] = offset[i] / height if common else 0.
        shared_jacobian[block, 1] = -reference_lengths[i] * offset[i] / height**2
        if use_offsets:
            shared_jacobian[block, 2] = k[i] * tangent[i]
            shared_jacobian[block, 3] = k[i] * profile.facing_sign * normal[i]
    shared_variances = np.array([
        2 * endpoint_variance, budget.edge_height_sigma_mm**2,
        budget.center_offset_parallel_sigma_mm**2, budget.center_offset_normal_sigma_mm**2,
    ])
    shared = (shared_jacobian * shared_variances) @ shared_jacobian.T
    total = local + shared

    def rms(covariance):
        return np.sqrt(np.diag(covariance).reshape(-1, 2).sum(axis=1))

    scale_sigma = np.hypot(budget.edge_height_sigma_mm / reference_lengths,
                           height * np.sqrt(2 * endpoint_variance) / reference_lengths**2)
    return {
        "method": "mapped_image_center_first_order_joint_covariance_v1",
        "sensor_ids": tuple(edge.sensor_id for edge in edges),
        "uses_common_reference": common,
        "covariance_px2": total,
        "local_covariance_px2": local,
        "shared_covariance_px2": shared,
        "shared_jacobian": shared_jacobian,
        "shared_input_variances": shared_variances,
        "orientation_sigma_deg": np.rad2deg(np.sqrt(orientation_variance)),
        "scale_mm_per_px": scales,
        "scale_sigma_mm_per_px": scale_sigma,
        "center_rms_px": rms(total),
        "center_rms_nominal_mm": rms(total) * scales,
        "local_rms_nominal_mm": rms(local) * scales,
        "shared_rms_nominal_mm": rms(shared) * scales,
        "linearization_warning": bool(
            np.any(np.sqrt(orientation_variance) > .2)
            or budget.edge_height_sigma_mm / height > .1
            or np.any(np.sqrt(2 * endpoint_variance) / reference_lengths > .1)),
        "independent_accuracy": False,
    }
