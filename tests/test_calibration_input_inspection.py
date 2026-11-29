"""Real-source inspection is parser/alignment only, never a calibration run."""

from pathlib import Path

import numpy as np
import pytest

from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter


def test_real_calibration_inspection_has_exact_native_clock_and_does_not_run_models(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(root.parent, app_root=root)

    def forbidden(*args, **kwargs):
        raise AssertionError("Raw input inspection must never execute calibration/estimation")

    monkeypatch.setattr("cervical_imu_lab.core_adapter.analyze_trial", forbidden)
    monkeypatch.setattr("cervical_imu_lab.estimation.pipeline.analyze_trial", forbidden)
    monkeypatch.setattr("cervical_imu_lab.calibration.static.calibrate_static_window", forbidden)
    raw = adapter.inspect_calibration_input("E1_1")
    assert raw["source_sha256"] == adapter._entries["E1_1"]["source_csv"]["sha256"]
    assert raw["native_time_s"][0] == pytest.approx(0.2295)
    assert raw["native_time_s"][-1] == pytest.approx(7.67475)
    assert np.all(np.diff(raw["native_time_s"]) > 0)
    assert len(raw["sensor_ids"]) == 8
    assert raw["acceleration_g"].shape == (len(raw["native_time_s"]), 8, 3)
    assert raw["angular_velocity_deg_s"].shape == raw["acceleration_g"].shape
    assert raw["valid_mask"].shape == (len(raw["native_time_s"]), 8)
    assert not adapter._cache


def test_inspection_rejects_wrong_manifest_source_without_estimation():
    root = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(root.parent, app_root=root)
    adapter._entries["E1_1"]["source_csv"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source hash differs"):
        adapter.inspect_calibration_input("E1_1")
    assert not adapter._cache
    with pytest.raises(ValueError, match="unknown calibration trial"):
        adapter.inspect_calibration_input("not-a-trial")
