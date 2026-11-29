"""Methods exports the exact selected study, branches and figure locally."""

import json

from test_imu_comparison_figures import _configuration, _matched_dataset

from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.services.comparison_registry import (
    comparison_execution_key,
    comparison_execution_sha256,
)
from cervical_imu_lab.services.methods_figures import specify
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.methods_workspace import MethodsWorkspace
from cervical_imu_lab.ui.tabs import RunsTab


def test_export_selected_methods_figure_preserves_source_and_filters(qtbot, monkeypatch, tmp_path):
    result = _matched_dataset(_configuration(OrientationEstimator.OFFLINE_VQF_6D)).result
    adapter = DemoWorkbenchAdapter()
    comparison = ImuComparisonWorkspace(adapter=adapter, trials=adapter.trial_records())
    runs = RunsTab()
    panel = MethodsWorkspace(comparison, runs)
    qtbot.addWidget(panel)
    qtbot.addWidget(runs)
    comparison._result = result
    comparison.figure_combo.setCurrentIndex(comparison.figure_combo.findData("IMU-C8"))
    monkeypatch.setattr(comparison, "result_matches_parent", lambda value: value is result)
    expected = specify(result, "IMU-C8", execution_sha256=comparison_execution_sha256(result))
    monkeypatch.setattr(comparison, "_selected_figure_comparators", lambda: expected.comparator_ids)
    monkeypatch.setattr(comparison, "sensitivity_selection", lambda: None)
    with qtbot.waitSignal(panel.exportCompleted):
        receipt = panel.export_figure(directory=tmp_path)
    assert receipt is not None
    assert receipt.specification_sha256 == expected.sha256
    specification = json.loads((receipt.directory / "specification.json").read_text(encoding="utf-8"))
    assert specification["run_id"] == result.manifest.run_id
    assert specification["figure_id"] == "IMU-C8"
    assert comparison._result is result
    monkeypatch.setattr(comparison, "result_matches_parent", lambda value: False)
    assert panel.export_figure(directory=tmp_path) is None
    # Only explicit historical selection unlocks export of this other-source result.
    comparison.set_result_choices({comparison_execution_key(result): result})
    comparison._select_saved_result()
    assert comparison.historical_view_allowed(result)
    comparison.figure_combo.setCurrentIndex(comparison.figure_combo.findData("IMU-C8"))
    historical = panel.export_figure(directory=tmp_path / "historical")
    assert historical is not None
    assert historical.specification_sha256 == expected.sha256
    assert comparison._result.manifest.parent_run == result.manifest.parent_run
