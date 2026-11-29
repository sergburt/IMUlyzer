"""Auditable transforms between native workbook and published sagittal frames.

The curve estimator deliberately remains in the coordinate convention supplied
by the reference workbook.  Published application results use a separate
physiological display/export frame whose origin is the S8/C7 holder centre,
whose +X axis is anterior, and whose +Y axis is cranial.
"""

from __future__ import annotations

from typing import Any

import numpy as np

NATIVE_TO_PHYSIOLOGICAL_XY = np.asarray(((1.0, 0.0), (0.0, -1.0)), dtype=np.float64)
NATIVE_TO_PHYSIOLOGICAL_XY.setflags(write=False)

SIGNED_ANGLE_CONVENTION = (
    "counter-clockwise positive from output +X; reflecting native Y negates signed "
    "tangent changes, external-angle changes, sagittal rates, and signed curvature"
)


def reflect_xy(values: np.ndarray) -> np.ndarray:
    """Reflect native downward-positive Y into upward-positive physiological Y."""

    coordinates = np.asarray(values, dtype=np.float64)
    if coordinates.ndim < 1 or coordinates.shape[-1] != 2:
        raise ValueError("sagittal coordinates must have a final axis of length 2")
    return coordinates @ NATIVE_TO_PHYSIOLOGICAL_XY.T


def physiological_positions_xy(values: np.ndarray, base_sensor_index: int) -> np.ndarray:
    """Anchor every frame at its declared base, then reflect the sagittal Y axis."""

    positions = np.asarray(values, dtype=np.float64)
    if positions.ndim != 3 or positions.shape[2] != 2:
        raise ValueError("positions must have shape (time, sensor, 2)")
    if not 0 <= base_sensor_index < positions.shape[1]:
        raise IndexError("base sensor index is outside the sensor axis")
    anchored = positions - positions[:, base_sensor_index : base_sensor_index + 1]
    output = reflect_xy(anchored)
    # Make the declared frame invariant exact rather than relying on floating
    # subtraction of a value from itself.
    output[:, base_sensor_index] = 0.0
    return output


def reflect_signed_planar(values: np.ndarray) -> np.ndarray:
    """Transform signed planar angular quantities under the Y reflection."""

    output = -np.asarray(values, dtype=np.float64)
    return np.where(output == 0.0, 0.0, output)


def physiological_frame_label(native_frame: str) -> str:
    """Return the concise frame declaration carried by every published run."""

    return f"{native_frame} · physiological sagittal (+X anterior, +Y cranial)"


def physiological_frame_metadata(base_sensor_id: str, native_frame: str) -> dict[str, Any]:
    """Return serializable provenance for the output-only coordinate transform."""

    return {
        "name": "S8/C7-anchored physiological sagittal output frame",
        "origin_sensor_id": base_sensor_id,
        "origin_policy": "base position subtracted independently at every reported frame",
        "x_positive": "anterior",
        "x_negative": "posterior",
        "y_positive": "cranial/upward",
        "y_negative": "caudal/downward",
        "native_frame": native_frame,
        "native_workbook_y_positive": "downward/image-style",
        "native_to_output_matrix_xy": NATIVE_TO_PHYSIOLOGICAL_XY.tolist(),
        "signed_angle_convention": SIGNED_ANGLE_CONVENTION,
        "extension_to_flexion_expected_endpoint_sign": (
            "negative for anterior (+X) flexion under the declared CCW-positive tangent convention; "
            "diagnostic only and never sign-forced"
        ),
        "estimator_modified": False,
        "distance_invariants": (
            "segment lengths, pairwise distances, Euclidean errors, displacement magnitudes, "
            "and RMS magnitudes are unchanged by this rigid translation plus reflection"
        ),
    }


__all__ = [
    "NATIVE_TO_PHYSIOLOGICAL_XY",
    "SIGNED_ANGLE_CONVENTION",
    "physiological_frame_label",
    "physiological_frame_metadata",
    "physiological_positions_xy",
    "reflect_signed_planar",
    "reflect_xy",
]
