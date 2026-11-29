from __future__ import annotations

from pathlib import Path

import numpy as np

from cervical_imu_lab.domain import AnalysisConfig, CurveEstimate, ProjectSpec
from cervical_imu_lab.persistence import hash_object, load_project, save_project
from cervical_imu_lab.statistics import compare_curves, summarize_repeatability


def _curve(offset: float) -> CurveEstimate:
    time = np.linspace(0.0, 2.0, 21)
    points = np.zeros((len(time), 2, 2))
    points[:, 1, 0] = 20.0
    points[:, 1, 1] = offset * np.sin(np.pi * time / time[-1])
    tangent = np.zeros((len(time), 2))
    tangent[:, 1] = offset / 20.0 * np.sin(np.pi * time / time[-1])
    return CurveEstimate(
        time_s=time,
        sensor_ids=("S2", "S1"),
        points_mm=points,
        tangent_rad=tangent,
        curvature_rad_per_mm=np.zeros_like(tangent),
        position_std_mm=np.zeros_like(points),
        method="test",
        base_sensor_id="S2",
        assumptions=(),
        diagnostics={"reference_frame_mode": "base_body_relative"},
    )


def test_difference_is_labelled_between_trial_not_ground_truth_error() -> None:
    metrics = compare_curves(_curve(0.0), _curve(2.0), comparison_label="trial A vs B")
    assert metrics.position_rmse_mm > 0
    assert "not error" in metrics.interpretation
    summary = summarize_repeatability((_curve(0.0), _curve(2.0), _curve(-1.0)))
    assert summary.trial_count == 3
    assert len(summary.pairwise_position_rmse_mm) == 3
    assert "not anatomical truth" in summary.interpretation


def test_project_roundtrip_and_hash_are_deterministic(tmp_path: Path) -> None:
    project = ProjectSpec(
        name="test",
        trial_files=("b.csv", "a.csv"),
        geometry_file="geometry.xlsx",
        analysis_config=AnalysisConfig(curve_reference_sample="end"),
        notes="placement metadata",
    )
    first_hash = hash_object(project)
    assert first_hash == hash_object(project)
    path = save_project(project, tmp_path / "project.json")
    loaded = load_project(path, resolve_paths=False)
    assert loaded == project
    assert loaded.analysis_config.curve_reference_sample == "end"
