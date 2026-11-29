"""Compact Methods controls preserve the declared grid, failures and stable IDs."""

import pytest
from PySide6.QtWidgets import QLabel
from test_imu_comparison_figures import _grid_dataset, _result

from cervical_imu_lab.estimation.comparison_figure_data import (
    adapt_comparison_run_result,
    build_comparison_figure_data,
)
from cervical_imu_lab.estimation.comparison_runner import AttemptStatus, comparison_result_identity_sha256
from cervical_imu_lab.services import TrialRecord
from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure
from cervical_imu_lab.services.methods_figure_labels import METHODS_DISPLAY_FIGURES
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace


@pytest.fixture
def partial_grid():
    manifest = _grid_dataset().result.manifest
    trials = manifest.scope.trial_ids
    configs = manifest.comparators
    return adapt_comparison_run_result(_result(manifest, statuses={
        (trials[0], configs[0].configuration_sha256): AttemptStatus.FAILED,
        (trials[1], configs[1].configuration_sha256): AttemptStatus.MISSING,
    }))


def test_methods_hidden_controls_never_prune_grid_or_restore_slice(qtbot, partial_grid):
    result = partial_grid.result
    digest = comparison_result_identity_sha256(result)
    trials = tuple(TrialRecord(name, "E1", "E-to-F", 1.0, 100.0) for name in result.manifest.scope.trial_ids)
    tab = ImuComparisonWorkspace(adapter=object(), trials=trials)
    qtbot.addWidget(tab)
    tab._manifest, tab._result = result.manifest, result
    tab._populate_result()
    tab._populate_figure_comparators()
    tab.show()
    labels = [tab.figure_combo.itemText(i) for i in range(tab.figure_combo.count())]
    assert [text.split(" · ")[0] for text in labels] == ["C1", "C2", "C3", "C4"]
    assert "Joint effects" in labels[0]
    assert not any(label.text() == "Comparison outputs" for label in tab.findChildren(QLabel))
    expected = {config.configuration_sha256 for config in result.manifest.comparators}
    for index in range(4):
        tab.figure_combo.setCurrentIndex(index)
        tab.figure_comparator_combo.set_all_checked(False)
        assert set(tab._selected_figure_comparators()) == expected
        assert tab.figure_comparator_combo.isHidden()
        assert tab.sensitivity_controls.isHidden()
        assert tab.figure_selection_note.isHidden()
        assert tab.sensitivity_selection() is None
    state = tab.capture_methods_state()
    state.update(figure_id="IMU-C3", displayed_branches=[], view="run_details",
                 sensitivity_slice={"vary": "spatial_lambda", "tau_acc_s": 3.0, "fixed_value": 3.0})
    tab.restore_methods_state(state)
    assert tab.specification_details.isHidden()
    assert tab.sensitivity_controls.isHidden()
    assert tab.sensitivity_selection() is None
    assert tab.capture_methods_state()["sensitivity_slice"] == state["sensitivity_slice"]
    assert set(tab._selected_figure_comparators()) == expected
    assert comparison_result_identity_sha256(result) == digest
    assert tab.attempt_table.rowCount() == len(result.records)
    tab.shutdown()


@pytest.mark.parametrize("figure_id", tuple(METHODS_DISPLAY_FIGURES))
def test_renumbering_and_legend_preserve_data_and_missingness(partial_grid, figure_id, tmp_path):
    data = build_comparison_figure_data(partial_grid, figure_id)
    digest = data.sha256
    rendered = render_comparison_figure(data)
    assert rendered.rendered
    assert data.sha256 == rendered.data_sha256 == digest
    figure = rendered.figure
    assert figure._suptitle.get_text().startswith(METHODS_DISPLAY_FIGURES[figure_id][0] + " · ")
    assert rendered.figure_id.value == figure_id  # Stable ID in persisted specifications.
    if figure_id == "IMU-C4":
        labels = [text.get_text() for legend in figure.legends for text in legend.get_texts()]
        assert labels == ["Dot = nominal configuration", "Line = min–max across tested configurations"]
        assert not any("not a confidence interval" in text.get_text().lower() for text in figure.texts)
        assert "not a confidence interval" in data.message  # Limit retained in scientific metadata.
        rows = data.table("trial_envelopes").records()
        assert any(row["failed_cells"] for row in rows)
        assert any(row["missing_cells"] for row in rows)
        assert all(row["planned_cells"] == 27 for row in rows)
        figure.savefig(tmp_path / "configuration-envelope.png", dpi=110)
    figure.clear()
