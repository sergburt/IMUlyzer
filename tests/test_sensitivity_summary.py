"""Saved paired results support both summaries without estimator execution."""

import json
from dataclasses import replace

import numpy as np
import pytest
from test_imu_comparison_dropdowns import _Adapter
from test_imu_comparison_figures import _grid_dataset

from cervical_imu_lab.estimation.comparison_figure_data import build_comparison_figure_data
from cervical_imu_lab.estimation.comparison_runner import comparison_result_identity_sha256
from cervical_imu_lab.services import TrialRecord
from cervical_imu_lab.services import methods_figures as service
from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure
from cervical_imu_lab.services.sensitivity_views import SensitivitySummary, apply_sensitivity_summary
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.methods_session import validate_methods_state


@pytest.fixture
def grid():
    return _grid_dataset()


@pytest.mark.parametrize("changes,expected", [((-10, 10), 10), ((2, 6), 4), ((-2, -6), 4)])
def test_absolute_is_taken_before_median(grid, changes, expected):
    data = build_comparison_figure_data(grid, "IMU-C3")
    cells = data.table("interaction_cells")
    cell = cells.records()[0]
    paired = data.table("paired_trial_changes")
    trials = tuple(
        (
            cell["configuration_sha256"],
            f"trial{i}",
            cell["direction"],
            cell["unit"],
            value,
            20,
            100 * value / 20,
            "available",
        )
        for i, value in enumerate(changes)
    )
    values = dict(
        cell,
        median_paired_change=float(np.median(changes)),
        median_relative_change_percent=float(np.median(changes)) * 5,
    )
    single = replace(cells, rows=(tuple(values[key] for key in cells.columns),))
    data = replace(
        data,
        tables=tuple(
            single if t.name == cells.name else replace(paired, rows=trials) if t.name == paired.name else t
            for t in data.tables
        ),
    )
    original_hash = data.sha256
    absolute = apply_sensitivity_summary(data, SensitivitySummary.ABSOLUTE)
    signed = apply_sensitivity_summary(data, SensitivitySummary.SIGNED)
    row = absolute.table("interaction_cells").records()[0]
    assert row["summary_value"] == expected
    assert row["summary_percent"] == expected * 5
    assert signed.table("interaction_cells").records()[0]["summary_value"] == np.median(changes)
    assert absolute.table("paired_trial_changes") == paired.__class__(
        paired.name, paired.columns, paired.units, trials
    )
    assert data.sha256 == original_hash
    assert apply_sensitivity_summary(data) is data


def test_missing_and_small_reference_percentages_stay_missing(grid):
    data = build_comparison_figure_data(grid, "IMU-C3")
    paired = data.table("paired_trial_changes")
    columns = paired.columns
    rows = tuple(
        tuple(
            None if key in {"paired_change", "relative_change_percent"} else value
            for key, value in zip(columns, row, strict=True)
        )
        for row in paired.rows
    )
    changed = replace(
        data, tables=tuple(replace(t, rows=rows) if t.name == paired.name else t for t in data.tables)
    )
    summary = apply_sensitivity_summary(changed, "median_absolute")
    for original, row in zip(
        data.table("interaction_cells").records(), summary.table("interaction_cells").records(), strict=True
    ):
        assert row["summary_value"] is None
        assert row["summary_percent"] is None
        assert row["planned_trials"] == original["planned_trials"]
        assert row["completed_trials"] == original["completed_trials"]


@pytest.mark.parametrize("mode", list(SensitivitySummary))
def test_export_and_render_match_summary(grid, mode, tmp_path):
    original_hash = comparison_result_identity_sha256(grid.result)
    specification = service.specify(grid.result, "IMU-C3", sensitivity_summary=mode.value)
    data = service.validated_data(grid.result, specification)
    output = render_comparison_figure(data)
    assert output.rendered
    image = output.figure.axes[0].images[0]
    assert image.get_cmap().name == ("coolwarm" if mode is SensitivitySummary.ABSOLUTE else "viridis")
    assert image.norm.vmin == (0 if mode is SensitivitySummary.ABSOLUTE else -image.norm.vmax)
    assert mode.label in output.figure.axes[-1].get_ylabel()
    receipt = service.export(grid.result, specification, tmp_path)
    saved = json.loads((receipt.directory / "specification.json").read_text(encoding="utf-8"))
    assert saved["sensitivity_summary"] == mode.value
    saved_data = json.loads((receipt.directory / "figure_data.json").read_text(encoding="utf-8"))
    assert saved_data == json.loads(json.dumps(data.to_dict()))
    legacy = service.specify(grid.result, "IMU-C3")
    assert "sensitivity_summary" not in legacy.canonical_payload()
    assert legacy.sha256 != specification.sha256
    assert comparison_result_identity_sha256(grid.result) == original_hash


def test_ui_switch_and_session_restore_never_dispatch_worker(qtbot, grid, monkeypatch):
    tab = ImuComparisonWorkspace(adapter=_Adapter(), trials=(TrialRecord("E1_1", "E1", "E-to-F", 1, 100),))
    qtbot.addWidget(tab)
    monkeypatch.setattr(tab, "_run", lambda: pytest.fail("Summary change ran an estimator"))
    tab._manifest = grid.result.manifest
    tab._set_result(tab._manifest.manifest_sha256, grid.result)
    assert tab.sensitivity_summary_selection() == "median_absolute"
    assert not tab.sensitivity_summary_row.isHidden()
    tab._render_figure()
    calls = []
    monkeypatch.setattr(tab, "_render_figure", lambda: calls.append("render"))
    tab.sensitivity_summary_combo.setCurrentIndex(1)
    assert calls == ["render"]
    assert tab.sensitivity_summary_selection() == "median_signed"
    state = tab.capture_methods_state()
    validate_methods_state(state)
    tab.sensitivity_summary_combo.setCurrentIndex(0)
    tab.restore_methods_state(state)
    assert tab.sensitivity_summary_selection() == "median_signed"
    legacy = dict(state)
    del legacy["sensitivity_summary"]
    validate_methods_state(legacy)
    tab.restore_methods_state(legacy)
    assert tab.sensitivity_summary_selection() == "median_absolute"
    with pytest.raises(ValueError):
        validate_methods_state(dict(state, sensitivity_summary="unknown"))
    assert tab._worker is None
    tab.shutdown()
