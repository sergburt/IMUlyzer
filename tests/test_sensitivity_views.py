"""Views slice frozen grid tables; no estimator execution or new scientific claims."""

import json
from dataclasses import replace

import numpy as np
import pytest
from test_imu_comparison_dropdowns import _Adapter
from test_imu_comparison_figures import _grid_dataset

from cervical_imu_lab.estimation.comparison_figure_data import build_comparison_figure_data
from cervical_imu_lab.services import TrialRecord
from cervical_imu_lab.services import methods_figures as service
from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure
from cervical_imu_lab.services.comparison_registry import comparison_execution_sha256
from cervical_imu_lab.services.sensitivity_views import SensitivitySlice, apply_sensitivity_slice
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.methods_workspace import MethodsWorkspace
from cervical_imu_lab.ui.tabs import RunsTab


@pytest.fixture
def grid():
    return _grid_dataset()


@pytest.mark.parametrize(
    "selection",
    [
        SensitivitySlice(),
        SensitivitySlice("huber_threshold_deg", 6, 0.2),
        SensitivitySlice("huber_threshold_deg", 3, 0),
    ],
)
def test_slices_preserve_exact_cells_and_full_grid_evidence(grid, selection):
    original = build_comparison_figure_data(grid, "IMU-C3")
    original_hash = original.sha256
    sliced = apply_sensitivity_slice(original, selection)
    assert original.sha256 == original_hash
    assert sliced.sha256 != original_hash
    assert sliced.table("interaction_cells") == original.table("interaction_cells")
    rows = sliced.table("sensitivity_slice").records()
    assert rows
    assert all(
        row["tau_acc_s"] == selection.tau_acc_s and row[selection.fixed_parameter] == selection.fixed_value
        for row in rows
    )
    expected = [
        row
        for row in original.table("interaction_cells").records()
        if row["tau_acc_s"] == selection.tau_acc_s and row[selection.fixed_parameter] == selection.fixed_value
    ]
    assert list(rows) == expected
    rendered = render_comparison_figure(sliced)
    assert rendered.rendered
    assert len(rendered.figure.axes) == len({row["direction"] for row in rows})
    if selection.vary == "huber_threshold_deg" and selection.fixed_value == 0:
        assert all(row["huber_structurally_inactive"] for row in rows)


@pytest.mark.parametrize("values", [dict(vary="unknown"), dict(tau_acc_s=4), dict(fixed_value=99)])
def test_slice_rejects_values_outside_executed_grid(values, grid):
    with pytest.raises(ValueError):
        apply_sensitivity_slice(build_comparison_figure_data(grid, "IMU-C3"), SensitivitySlice(**values))


def test_missing_selected_cells_remain_gaps_not_zero(grid):
    original = build_comparison_figure_data(grid, "IMU-C3")
    cells = original.table("interaction_cells")
    metric = cells.columns.index("median_paired_change")
    rows = tuple(
        tuple(None if index == metric else value for index, value in enumerate(row)) for row in cells.rows
    )
    changed = replace(
        original,
        tables=tuple(
            replace(table, rows=rows) if table.name == cells.name else table for table in original.tables
        ),
    )
    sliced = apply_sensitivity_slice(changed, SensitivitySlice())
    rendered = render_comparison_figure(sliced)
    assert rendered.rendered
    assert all(np.isnan(axis.lines[0].get_ydata()).all() for axis in rendered.figure.axes)
    assert all("N/A" in axis.texts[0].get_text() for axis in rendered.figure.axes)


def test_slice_specification_roundtrip_and_export_are_exact(qtbot, grid, tmp_path, monkeypatch):
    selection = SensitivitySlice("huber_threshold_deg", 6, 0.5).to_dict()
    result = grid.result
    spec = service.specify(
        result, "IMU-C3", sensitivity_slice=selection, sensitivity_summary="median_absolute",
        execution_sha256=comparison_execution_sha256(result))
    joint = service.specify(result, "IMU-C3", execution_sha256=comparison_execution_sha256(result))
    assert "sensitivity_slice" not in joint.canonical_payload()
    assert spec.sha256 != joint.sha256
    tab = ImuComparisonWorkspace(adapter=_Adapter(), trials=(
        TrialRecord("E1_1", "E1", "E-to-F", 1, 100),))
    runs = RunsTab()
    workspace = MethodsWorkspace(tab, runs)
    qtbot.addWidget(workspace)
    qtbot.addWidget(runs)
    tab._manifest = result.manifest
    tab._set_result(result.manifest.manifest_sha256, result)
    tab.figure_combo.setCurrentIndex(tab.figure_combo.findData("IMU-C3"))
    monkeypatch.setattr(tab, "sensitivity_selection", lambda: selection)
    selected, current = workspace.selected_figure_specification()
    assert selected is result
    assert current == spec
    receipt = workspace.export_figure(directory=tmp_path)
    saved = json.loads((receipt.directory / "specification.json").read_text(encoding="utf-8"))
    assert saved["sensitivity_slice"] == selection
    data = json.loads((receipt.directory / "figure_data.json").read_text(encoding="utf-8"))
    assert any(table["name"] == "sensitivity_slice" for table in data["tables"])
    assert tab._worker is None
    tab.shutdown()


def test_methods_consolidation_and_slice_restore_never_dispatch_workers(qtbot, grid, monkeypatch):
    tab = ImuComparisonWorkspace(adapter=_Adapter(), trials=(TrialRecord("E1_1", "E1", "E-to-F", 1, 100),))
    runs = RunsTab()
    workspace = MethodsWorkspace(tab, runs)
    qtbot.addWidget(workspace)
    monkeypatch.setattr(tab, "_run", lambda: pytest.fail("Viewing a slice executed an estimator"))
    tab._manifest = grid.result.manifest
    tab._set_result(tab._manifest.manifest_sha256, grid.result)
    assert tab.figure_combo.currentData() == "IMU-C3"
    tab.sensitivity_controls.view.setCurrentIndex(1)
    tab.sensitivity_controls.vary.setCurrentIndex(1)
    selected = tab.sensitivity_selection()
    assert selected is None  # Methods now always shows joint effects.
    assert tab.sensitivity_controls.isHidden()
    tab._render_figure()
    assert tab._worker is None
    state = tab.capture_methods_state()
    assert state["sensitivity_slice"] == tab.sensitivity_controls.selection()  # Retain legacy view metadata.
    tab.sensitivity_controls.view.setCurrentIndex(0)
    tab.restore_methods_state(state)
    assert tab.sensitivity_selection() == selected
    assert [workspace.views.tabText(index) for index in range(workspace.views.count())] == [
        "Parameter sensitivity",
        "Compare saved runs",
        "Timing Sensitivity",
    ]
    workspace.open_view("smoothing")
    assert workspace.views.currentIndex() == 1
    assert not hasattr(workspace, "legacy_sweeps")
    assert runs.sensitivity_panel.isHidden()
    assert runs.sensitivity_source.count() >= 1
    tab.shutdown()
