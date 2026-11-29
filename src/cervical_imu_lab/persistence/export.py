"""Portable analysis manifest plus lossless numerical arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cervical_imu_lab.domain import TrialAnalysis
from cervical_imu_lab.persistence.hashing import canonical_json, hash_file


def export_analysis(analysis: TrialAnalysis, directory: str | Path) -> Path:
    destination = Path(directory).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    arrays_path = destination / "arrays.npz"
    np.savez_compressed(
        arrays_path,
        time_s=analysis.orientation.time_s,
        acceleration_m_s2=analysis.aligned_imu.acceleration_m_s2,
        angular_velocity_rad_s=analysis.aligned_imu.angular_velocity_rad_s,
        orientation_quaternion_wxyz=analysis.orientation.quaternion_wxyz,
        orientation_valid_mask=analysis.orientation.valid_mask,
        discrete_points_mm=analysis.discrete_curve.points_mm,
        discrete_tangent_rad=analysis.discrete_curve.tangent_rad,
        spline_points_mm=analysis.spline_curve.points_mm,
        spline_tangent_rad=analysis.spline_curve.tangent_rad,
        spline_curvature_rad_per_mm=analysis.spline_curve.curvature_rad_per_mm,
        spline_position_std_mm=analysis.spline_curve.position_std_mm,
    )
    manifest = {
        "provenance": analysis.provenance,
        "sensor_ids_base_to_tip": analysis.spline_curve.sensor_ids,
        "qc": analysis.qc,
        "static_calibration": analysis.calibration,
        "functional_axis_calibration": analysis.sagittal_calibration,
        "curve_diagnostics": analysis.spline_curve.diagnostics,
        "curve_assumptions": analysis.spline_curve.assumptions,
        "sensitivity": analysis.sensitivity,
        "arrays": {"file": arrays_path.name, "sha256": hash_file(arrays_path)},
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(canonical_json(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


__all__ = ["export_analysis"]
