from __future__ import annotations

import csv
import json
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.services import (
    ComputationCancelled,
    EvidenceTier,
    RunMode,
    RunRequest,
    ScientificExportService,
)

APP_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_ROOT.parent


@pytest.fixture(scope="module")
def adapter() -> CorpusWorkbenchAdapter:
    return CorpusWorkbenchAdapter(REPO_ROOT, app_root=APP_ROOT)


def _parameters(adapter: CorpusWorkbenchAdapter, **updates):
    values = {spec.key: spec.default for spec in adapter.parameter_specs()}
    values.update(updates)
    return values


def _compute(adapter, request):
    events = []
    result = adapter.compute(request, Event(), lambda value, message: events.append((value, message)))
    assert events[0][0] >= 0.0
    assert events[-1][0] == 1.0
    return result


def test_real_adapter_catalogue_and_preview_use_vqf(adapter):
    records = tuple(adapter.trial_records())
    assert len(records) == 22
    assert records[0].trial_id == "E1_1"
    assert records[-1].trial_id == "E3_8"
    request = RunRequest(
        generation_id=1,
        mode=RunMode.PREVIEW,
        parameters=_parameters(adapter, preview_phase_samples=101),
        selected_trials=tuple(record.trial_id for record in records),
        active_trial="E1_1",
    )
    result = _compute(adapter, request)
    assert result.evidence_tier is EvidenceTier.EXPLORATORY
    assert result.positions.shape == (101, 8, 3)
    endpoint_positions = result.arrays["trial_endpoint_positions_mm::E1_1"]
    assert endpoint_positions.shape == (2, 8, 3)
    phase_positions = result.arrays["trial_phase_positions_mm::E1_1"]
    phase_tangents = result.arrays["trial_phase_tangent_change_deg::E1_1"]
    assert phase_positions.shape == (101, 8, 2)
    assert phase_tangents.shape == (101, 8)
    np.testing.assert_array_equal(phase_positions[:, 0], 0.0)
    np.testing.assert_allclose(endpoint_positions[0], result.positions[0], atol=1e-9)
    np.testing.assert_allclose(endpoint_positions[1], result.positions[-1], atol=1e-9)
    np.testing.assert_array_equal(result.positions[:, 0], 0.0)
    np.testing.assert_array_equal(result.arrays["baseline_positions_mm"][:, 0], 0.0)
    assert result.diagnostics["playback_origin"] == {
        "sensor_id": "S8",
        "sensor_index": 0,
        "coordinates_mm": [0.0, 0.0, 0.0],
        "policy": (
            "base position is subtracted at every playback sample, then native Y is reflected "
            "to physiological +Y cranial"
        ),
    }
    output_frame = result.diagnostics["output_coordinate_frame"]
    assert output_frame["x_positive"] == "anterior"
    assert output_frame["y_positive"] == "cranial/upward"
    assert output_frame["native_to_output_matrix_xy"] == [[1.0, 0.0], [0.0, -1.0]]
    assert output_frame["estimator_modified"] is False
    assert result.metrics["maximum_playback_base_offset_mm"] == 0.0
    assert result.diagnostics["orientation"]["fallback_used"] is False
    assert result.diagnostics["curve"]["curve_reference_sample"] == "start"
    assert result.diagnostics["sensor_ids"] == ["S8", "S7", "S6", "S5", "S4", "S3", "S2", "S1"]
    summary = result.diagnostics["per_trial_summary"]["E1_1"]
    assert summary["orientation_method"] == "causal_vqf_6d_external_static_prebias"
    assert summary["orientation_fallback_used"] is False
    assert summary["maximum_reference_geometry_error_mm"] < 1e-9
    assert summary["gross_direction_sign_consistent"] is True
    assert summary["extension_to_flexion_phase_endpoint_deg"] < 0.0
    assert summary["sensor_ids_base_to_tip"] == [
        "S8",
        "S7",
        "S6",
        "S5",
        "S4",
        "S3",
        "S2",
        "S1",
    ]
    assert summary["endpoint_displacement_mm_by_sensor"]["S8"] == pytest.approx(0.0)
    assert summary["endpoint_displacement_mm_by_sensor"]["S1"] > 0.0
    for sensor_id, delta in summary["recorded_endpoint_delta_xy_mm_by_sensor"].items():
        assert summary["endpoint_displacement_mm_by_sensor"][sensor_id] == pytest.approx(
            np.linalg.norm(delta)
        )
    expected = np.array(
        [[0, 0], [5, 24], [9, 48], [12, 72], [7, 96], [2, 120], [-1, 144], [-2, 167]],
        dtype=float,
    )
    np.testing.assert_allclose(result.positions[0, :, :2], expected, atol=1e-9)
    for index, sensor_id in enumerate(result.diagnostics["sensor_ids"]):
        np.testing.assert_allclose(
            summary["recorded_endpoint_delta_xy_mm_by_sensor"][sensor_id],
            result.positions[-1, index, :2] - result.positions[0, index, :2],
            atol=1e-9,
        )
    assert tuple(result.trial_series) == ("E1_1",)


def test_direction_aware_f_to_e_anchors_workbook_at_end(adapter):
    request = RunRequest(
        generation_id=2,
        mode=RunMode.PREVIEW,
        parameters=_parameters(adapter, preview_phase_samples=101),
        selected_trials=("E1_2",),
        active_trial="E1_2",
    )
    result = _compute(adapter, request)
    assert result.diagnostics["curve"]["curve_reference_sample"] == "end"
    expected = np.array(
        [[0, 0], [5, 24], [9, 48], [12, 72], [7, 96], [2, 120], [-1, 144], [-2, 167]],
        dtype=float,
    )
    np.testing.assert_allclose(result.positions[-1, :, :2], expected, atol=1e-9)
    # Phase-normalized comparison always starts at the extension reference.
    assert abs(result.trial_series["E1_2"][0]) < 1e-9
    assert result.trial_series["E1_2"][-1] < 0.0


def test_reverse_sensor_assignment_is_explicit_and_changes_the_estimate(adapter):
    baseline_request = RunRequest(
        generation_id=5,
        mode=RunMode.PREVIEW,
        parameters=_parameters(adapter, preview_phase_samples=101),
        selected_trials=("E1_1",),
        active_trial="E1_1",
    )
    reversed_request = RunRequest(
        generation_id=6,
        mode=RunMode.PREVIEW,
        parameters=_parameters(
            adapter,
            preview_phase_samples=101,
            reverse_sensor_assignment=True,
        ),
        selected_trials=("E1_1",),
        active_trial="E1_1",
    )
    baseline = _compute(adapter, baseline_request)
    result = _compute(adapter, reversed_request)

    assert result.parameters["reverse_sensor_assignment"] is True
    assert result.diagnostics["sensor_assignment_mode"] == "reversed"
    assert result.diagnostics["recorded_to_geometry_sensor_id"] == {
        "S1": "S8",
        "S2": "S7",
        "S3": "S6",
        "S4": "S5",
        "S5": "S4",
        "S6": "S3",
        "S7": "S2",
        "S8": "S1",
    }
    assert result.diagnostics["time_or_motion_direction_reversed"] is False
    assert result.diagnostics["sensor_ids"] == [
        "S8",
        "S7",
        "S6",
        "S5",
        "S4",
        "S3",
        "S2",
        "S1",
    ]
    assert result.diagnostics["per_trial_summary"]["E1_1"]["sensor_assignment_mode"] == "reversed"
    assert result.diagnostics["per_trial_summary"]["E1_1"]["maximum_reference_geometry_error_mm"] < 1e-9
    assert "S1 sagittal tangent rate (CCW +)" in result.signal_series
    assert any("Reverse sensor-to-geometry assignment is enabled" in warning for warning in result.warnings)
    np.testing.assert_allclose(result.time_s, baseline.time_s)
    assert np.max(np.abs(result.positions - baseline.positions)) > 1e-6
    assert result.run_id != baseline.run_id
    np.testing.assert_array_equal(result.positions[:, 0], 0.0)
    np.testing.assert_array_equal(result.arrays["baseline_positions_mm"][:, 0], 0.0)


def test_committed_sweep_and_reproducibility_export(adapter, tmp_path):
    request = RunRequest(
        generation_id=3,
        mode=RunMode.COMMITTED,
        parameters=_parameters(
            adapter,
            preview_phase_samples=101,
            run_smoothing_sweep=True,
            reference_frame="C7 body-relative",
            sweep_min=0.0,
            sweep_max=0.4,
            sweep_points=3,
        ),
        selected_trials=("E1_1", "E1_2"),
        active_trial="E1_1",
    )
    result = _compute(adapter, request)
    assert result.evidence_tier is EvidenceTier.EXPLORATORY
    np.testing.assert_allclose(result.arrays["sweep_spatial_smoothness"], [0.0, 0.2, 0.4])
    assert set(result.diagnostics["calibration_by_trial"]) == {"E1_1", "E1_2"}
    for trial in ("E1_1", "E1_2"):
        outcome = result.diagnostics["calibration_by_trial"][trial]
        evidence = result.context["trial_processing_evidence"][trial]
        assert outcome["status"] == "accepted_" + evidence["calibration_diagnostics"]["selection_mode"]
        diagnostics = outcome["diagnostics"]
        assert len(diagnostics["sensor_ids"]) == len(diagnostics["corrected_gyro_rms_deg_s"])
    assert result.metrics["sweep_points_completed"] == 3
    receipt = ScientificExportService().export_bundle(result, tmp_path)
    assert len(receipt.files) >= 8
    provenance = next(path for path in receipt.files if path.name.endswith("_provenance.json"))
    payload = json.loads(provenance.read_text(encoding="utf-8"))
    assert payload["schema"] == "cervical-imu-lab.run-export/2"
    assert payload["frame"].startswith("S8/C7 body-relative")
    assert payload["coordinate_frame"]["y_positive"] == "cranial/upward"
    assert payload["export_artifacts"]
    trajectory = next(path for path in receipt.files if path.name.endswith("_trajectory.csv"))
    with trajectory.open(encoding="utf-8", newline="") as handle:
        rows = csv.reader(handle)
        assert next(rows) == [
            "time_s",
            "sensor",
            "x_anterior_mm",
            "y_cranial_mm",
            "z_mm",
            "tangent_change_deg_ccw_positive",
        ]
        assert next(rows)[1] == "S8"
    overlay = next(path for path in receipt.files if path.name.endswith("_trial_overlay.csv"))
    assert overlay.read_text(encoding="utf-8").splitlines()[0].startswith("phase_percent,")
    checksums = next(path for path in receipt.files if path.name.endswith("_SHA256SUMS.json"))
    assert provenance.name in json.loads(checksums.read_text(encoding="utf-8"))


def test_pre_cancel_is_cooperative(adapter):
    event = Event()
    event.set()
    request = RunRequest(
        generation_id=4,
        mode=RunMode.PREVIEW,
        parameters=_parameters(adapter, preview_phase_samples=101),
        selected_trials=("E1_1",),
        active_trial="E1_1",
    )
    with pytest.raises(ComputationCancelled):
        adapter.compute(request, event, lambda _value, _message: None)
