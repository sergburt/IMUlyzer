from __future__ import annotations

from pathlib import Path

import numpy as np

from cervical_imu_lab.calibration import calibrate_static_window, estimate_functional_sagittal_axes
from cervical_imu_lab.cli import main as cli_main
from cervical_imu_lab.domain import AnalysisConfig
from cervical_imu_lab.estimation.pipeline import analyze_trial
from cervical_imu_lab.io import align_inertial_channels, load_delsys_csv, load_sensor_geometry
from cervical_imu_lab.persistence import export_analysis
from cervical_imu_lab.validation import assess_imu_quality


def test_permanent_22_file_corpus_import_alignment_qc_and_functional_axes() -> None:
    repository = Path(__file__).resolve().parents[2]
    corpus = repository / "measurments" / "csv"
    trials = tuple(sorted(corpus.glob("E*_*.csv")))
    assert len(trials) == 22
    geometry = load_sensor_geometry(corpus / "initial_coordinates.xlsx", base_sensor_id="S8")
    for trial in trials:
        recording = load_delsys_csv(trial)
        aligned = align_inertial_channels(recording)
        report = assess_imu_quality(aligned, geometry)
        assert report.accepted, (trial.name, report.flags)
        calibration = calibrate_static_window(aligned)
        axes = estimate_functional_sagittal_axes(aligned, calibration)
        assert axes.axes_sensor_frame.shape == (8, 3)
        assert axes.diagnostics["reference_sensor_id"] == "S8"
        assert all(
            len(channel.time_s) <= channel.metadata.declared_points
            for channel in recording.channels
        )


def test_live_vqf_pipeline_export_and_deterministic_cli(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    repository = Path(__file__).resolve().parents[2]
    corpus = repository / "measurments" / "csv"
    config = AnalysisConfig(orientation_method="auto")
    analysis = analyze_trial(
        corpus / "E1_1.csv",
        corpus / "initial_coordinates.xlsx",
        config,
        deterministic=True,
    )
    assert analysis.orientation.method == "causal_vqf_6d_external_static_prebias"
    assert analysis.orientation.diagnostics["fallback_used"] is False
    expected = np.asarray(
        [(item.x_mm, item.y_mm) for item in analysis.geometry.base_to_tip()]
    )
    expected -= expected[0]
    np.testing.assert_allclose(analysis.spline_curve.points_mm[0], expected, atol=1e-10)
    manifest = export_analysis(analysis, tmp_path / "export")
    assert manifest.is_file()
    assert (manifest.parent / "arrays.npz").is_file()
    with np.load(manifest.parent / "arrays.npz") as arrays:
        np.testing.assert_array_equal(
            arrays["orientation_valid_mask"], analysis.orientation.valid_mask
        )

    monkeypatch.setattr("cervical_imu_lab.cli.analyze_trial", lambda *args, **kwargs: analysis)
    arguments = [
        "analyze",
        str(corpus / "E1_1.csv"),
        str(corpus / "initial_coordinates.xlsx"),
        "--output",
        str(tmp_path / "cli"),
        "--deterministic",
    ]
    assert cli_main(arguments) == 0
    first = capsys.readouterr().out
    assert cli_main(arguments) == 0
    second = capsys.readouterr().out
    assert first == second
