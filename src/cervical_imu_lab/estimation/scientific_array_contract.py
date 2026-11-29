"""Versioned quantities shared by Methods producers and scientific consumers.

V1 functional orientation is an unsmoothed diagnostic, not reconstructed tangent.
V2 adds that distinct quantity; historical array bytes are never migrated.
"""

from collections.abc import Mapping

import numpy as np

from cervical_imu_lab.coordinate_frames import reflect_signed_planar

LEGACY_OUTPUT_SCHEMA = "cervical_imu_lab.imu_comparison_attempt_output.v1"
OUTPUT_SCHEMA = "cervical_imu_lab.imu_comparison_attempt_output.v2"
BASE_UNITS = {
    "time_s": "s",
    "phase_percent": "%",
    "external_angle_deg": "deg",
    "functional_orientation_deg": "deg",
    "sensing_centre_position_mm": "mm",
}
RECONSTRUCTED_TANGENT = "reconstructed_tangent_change_deg"


def output_units(*, mapped_video_time=False):
    units = {**BASE_UNITS, RECONSTRUCTED_TANGENT: "deg"}
    if mapped_video_time:
        units["mapped_video_time_s"] = "s"
    return units


def validate_scientific_array_contract(metadata, arrays):
    schema = metadata.get("schema")
    if schema not in (LEGACY_OUTPUT_SCHEMA, OUTPUT_SCHEMA):
        raise ValueError(f"unsupported scientific-array metadata schema: {schema}")
    expected = dict(BASE_UNITS)
    if schema == OUTPUT_SCHEMA:
        expected[RECONSTRUCTED_TANGENT] = "deg"
        if RECONSTRUCTED_TANGENT not in arrays:
            raise ValueError("v2 requires reconstructed_tangent_change_deg")
        tangent = np.asarray(arrays[RECONSTRUCTED_TANGENT], dtype=float)
        valid = np.asarray(arrays["valid_mask"])
        if tangent.shape != valid.shape or valid.dtype != np.bool_:
            raise ValueError("reconstructed tangent must match the boolean validity mask")
        if not np.isfinite(tangent[valid]).all() or not np.isnan(tangent[~valid]).all():
            raise ValueError("reconstructed tangent must be finite exactly at valid cells")
    if "mapped_video_time_s" in arrays:
        expected["mapped_video_time_s"] = "s"
        mapped = np.asarray(arrays["mapped_video_time_s"], dtype=float)
        time = np.asarray(arrays["time_s"], dtype=float)
        if mapped.shape != time.shape or mapped.ndim != 1 or not np.isfinite(mapped).all():
            raise ValueError("mapped_video_time_s must be finite and aligned with time_s")
        if np.any(np.diff(mapped) <= 0):
            raise ValueError("mapped_video_time_s must be strictly increasing")
        if not np.allclose(mapped - mapped[0], time - time[0], rtol=1e-10, atol=1e-9):
            raise ValueError("mapped_video_time_s must preserve the recorded duration")
        alignment = metadata.get("trial_video_alignment")
        if isinstance(alignment, Mapping) and "segment_start_s" in alignment:
            if not np.allclose(mapped - time, float(alignment["segment_start_s"]), rtol=1e-10, atol=1e-9):
                raise ValueError("mapped_video_time_s differs from the saved alignment")
    units = metadata.get("units")
    if not isinstance(units, Mapping) or dict(units) != expected:
        raise ValueError("metadata units differ from the versioned scientific-array contract")
    return schema


def reconstructed_tangent_change_deg(curve):
    tangent = np.unwrap(curve.tangent_rad, axis=0)
    index = int(curve.diagnostics["curve_reference_index"])
    reference = tangent[index : index + 1]
    if curve.diagnostics.get("curve_reference_sample") == "mapped_time":
        reference = np.deg2rad(curve.diagnostics["workbook_reference_tangent_deg"])[None, :]
    return np.rad2deg(reflect_signed_planar(tangent - reference))


def normalized_continuous_quaternions(values):
    result = np.asarray(values, dtype=float).copy()
    norms = np.linalg.norm(result, axis=-1)
    good = np.isfinite(norms) & (norms > 1e-12)
    result[good] /= norms[good, None]
    result[~good] = np.nan
    for index in range(1, len(result)):
        flip = good[index] & good[index - 1] & (np.sum(result[index] * result[index - 1], axis=-1) < 0)
        result[index, flip] *= -1
    return result
