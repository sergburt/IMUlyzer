from dataclasses import replace

import numpy as np
import pytest
from test_imu_comparison_figures import TRIALS, _configuration, _manifest, _result

from cervical_imu_lab.estimation.comparison_figure_data import (
    FigureDataState,
    adapt_comparison_run_result,
    build_comparison_figure_data,
    build_comparison_figure_run_set,
    build_imu_c2_data,
)
from cervical_imu_lab.estimation.comparison_runner import AttemptStatus
from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator
from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure
from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace


def _phase_dataset(references=((0, 40, 0.5, -40), (0, 10, -0.5, -10)), *, missing=False):
    reference = _configuration(OrientationEstimator.CAUSAL_VQF_6D)
    offline = _configuration(OrientationEstimator.OFFLINE_VQF_6D)
    manifest = _manifest(reference, (offline,))
    statuses = {(TRIALS[0], offline.configuration_sha256): AttemptStatus.MISSING} if missing else {}
    result = _result(manifest, statuses=statuses)
    records = []
    for record in result.records:
        if record.output is None:
            records.append(record)
            continue
        index = TRIALS.index(record.attempt.trial_id)
        angle = np.asarray(references[index], dtype=float)
        if record.attempt.configuration.orientation is OrientationEstimator.OFFLINE_VQF_6D:
            angle = angle + (2.0 if index == 0 else 4.0)
        output = replace(
            record.output, arrays={**record.output.arrays, "external_angle_deg": angle},
            metadata={**record.output.metadata, "direction": "extension_to_flexion"},
        )
        records.append(replace(record, output=output))
    return adapt_comparison_run_result(replace(result, records=tuple(records)))


def test_c2_percent_uses_each_phase_and_trial_not_endpoint_or_ratio_of_medians():
    dataset = _phase_dataset()
    degrees = build_imu_c2_data(dataset)
    percent = build_imu_c2_data(dataset, unit="%")
    assert degrees.unit_groups == ("deg",) and percent.unit_groups == ("%",)
    assert degrees.sha256 != percent.sha256
    assert degrees.table("trial_phase_differences") == percent.table("trial_phase_differences")
    rows = percent.table("phase_summary").records()
    assert rows[1]["median_deg"] == 3.0
    assert rows[1]["median_percent"] == pytest.approx(22.5)  # median(5%, 40%)
    assert rows[1]["q1_percent"] == pytest.approx(13.75)
    assert rows[1]["q3_percent"] == pytest.approx(31.25)
    assert rows[1]["p95_absolute_percent"] == pytest.approx(38.25)
    assert rows[3]["median_percent"] == pytest.approx(22.5)  # absolute denominator
    assert rows[0]["median_percent"] is rows[2]["median_percent"] is None
    assert rows[2]["percentage_small_reference_trials"] == 2
    assert rows[2]["valid_trials"] == 2 and rows[2]["percentage_valid_trials"] == 0
    assert percent.state is FigureDataState.PARTIAL
    audit = percent.table("trial_phase_differences").records()[1]
    assert audit["causal_angle_deg"] == 40 and audit["offline_angle_deg"] == 42
    assert audit["relative_difference_percent"] == 5


@pytest.mark.parametrize("angle", [0.0, 0.999, -0.999, 1.0, -1.0])
def test_c2_percentage_guard_boundary(angle):
    data = build_imu_c2_data(_phase_dataset(((angle,) * 4,) * 2), unit="%")
    row = data.table("phase_summary").records()[0]
    assert row["median_percent"] == (None if abs(angle) < 1 else 300.0)
    assert row["median_deg"] == 3.0


def test_c2_missing_attempt_retains_audit_without_zero_substitution():
    data = build_imu_c2_data(_phase_dataset(missing=True), unit="%")
    row = data.table("trial_phase_differences").records()[0]
    assert row["percentage_status"] == "paired_result_missing"
    assert row["relative_difference_percent"] is None
    summary = data.table("phase_summary").records()[1]
    assert summary["percentage_valid_trials"] == 1
    assert summary["planned_trials"] == 2
    assert summary["median_percent"] == 40


def test_c2_percentage_gaps_and_labels_are_rendered_honestly():
    figure = render_comparison_figure(build_imu_c2_data(_phase_dataset(), unit="%")).figure
    assert figure is not None
    figure.canvas.draw()
    axis = figure.axes[0]
    assert "|causal| (%)" in axis.get_ylabel()
    median = next(line for line in axis.lines if line.get_label() == "median")
    assert np.isnan(median.get_ydata()[[0, 2]]).all()
    assert median.get_ydata()[1] == 22.5
    assert any("No usable trials" in text.get_text() for text in figure.axes[1].texts)
    coverage = next(ax for ax in figure.axes if ax.get_ylabel() == "valid % trials")
    assert list(coverage.lines[0].get_ydata()) == [0, 2, 0, 2]


def test_c2_all_small_denominators_show_na_and_registry_propagates_unit():
    dataset = _phase_dataset(((0.5,) * 4,) * 2)
    data = build_comparison_figure_data(dataset, "IMU-C2", c2_unit="%")
    assert data.unit_groups == ("%",)
    assert build_comparison_figure_run_set((dataset,), "IMU-C2", c2_unit="%")[0].unit_groups == ("%",)
    figure = render_comparison_figure(data).figure
    assert figure is not None
    assert any("Percentage N/A" in text.get_text() for text in figure.axes[0].texts)
    with pytest.raises(ValueError, match="C2 unit"):
        build_imu_c2_data(dataset, unit="mm")


def test_c2_ui_switch_rerenders_without_modifying_or_rerunning_result(qtbot):
    tab = ImuComparisonWorkspace(
        adapter=object(), trials=(TrialRecord("E1_1", "E1", "E-to-F", 1.0, 100.0),)
    )
    qtbot.addWidget(tab)
    try:
        result = _phase_dataset().result
        tab._manifest = result.manifest
        tab._result = result
        tab._populate_figure_comparators()
        assert tab.c2_unit_combo.isHidden()
        tab.figure_combo.setCurrentIndex(tab.figure_combo.findData("IMU-C2"))
        assert not tab.c2_unit_combo.isHidden()
        selected = tab._selected_figure_comparators()
        tab.render_button.click()
        before = tab.figure_host_layout.itemAt(0).widget()
        assert "(deg)" in before.figure.axes[0].get_ylabel()
        tab.c2_unit_combo.setCurrentIndex(1)
        after = tab.figure_host_layout.itemAt(0).widget()
        assert after is not before and "|causal| (%)" in after.figure.axes[0].get_ylabel()
        tab.c2_unit_combo.setCurrentIndex(0)
        assert "(deg)" in tab.figure_host_layout.itemAt(0).widget().figure.axes[0].get_ylabel()
        assert tab._result is result and tab._manifest is result.manifest
        assert tab._selected_figure_comparators() == selected
        tab.figure_combo.setCurrentIndex(tab.figure_combo.findData("IMU-C1"))
        assert tab.c2_unit_combo.isHidden()
    finally:
        tab.shutdown()
