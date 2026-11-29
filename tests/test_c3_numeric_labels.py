from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from test_imu_comparison_figures import TRIALS, _configuration, _grid_dataset, _manifest, _result

from cervical_imu_lab.estimation.comparison_figure_data import (
    ComparisonOutcome,
    adapt_comparison_run_result,
    build_imu_c3_data,
)
from cervical_imu_lab.estimation.comparison_runner import AttemptStatus
from cervical_imu_lab.estimation.comparison_specs import (
    ComparisonFamily,
    OrientationEstimator,
    generate_fixed_27_cell_configurations,
)
from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure


def _numeric_dataset(reference_changes=(40.0, 40.0), differences=(1.8, 1.8), *, missing=False):
    """Synthetic angle-only fixture; deliberately not a scientific estimator run."""
    reference = _configuration(OrientationEstimator.CAUSAL_VQF_6D)
    configurations = generate_fixed_27_cell_configurations(reference)
    manifest = _manifest(reference, configurations, family=ComparisonFamily.FIXED_PARAMETER_GRID)
    statuses = {
        (TRIALS[0], configurations[0].configuration_sha256): AttemptStatus.MISSING
    } if missing else {}
    result = _result(manifest, statuses=statuses)
    records = []
    for record in result.records:
        if record.output is None:
            records.append(record)
            continue
        index = TRIALS.index(record.attempt.trial_id)
        is_reference = record.attempt.configuration.configuration_sha256 == reference.configuration_sha256
        change = reference_changes[index] + (0.0 if is_reference else differences[index])
        output = replace(
            record.output,
            arrays={**record.output.arrays, "external_angle_deg": np.linspace(5.0, 5.0 + change, 4)},
            metadata={**record.output.metadata, "direction": "extension_to_flexion"},
        )
        records.append(replace(record, output=output))
    return adapt_comparison_run_result(replace(result, records=tuple(records)))


def test_c3_labels_show_degrees_percent_and_trial_coverage():
    data = build_imu_c3_data(_numeric_dataset())
    for row in data.table("interaction_cells").records():
        assert row["median_paired_change"] == pytest.approx(1.8)
        assert row["median_relative_change_percent"] == pytest.approx(4.5)
        assert row["completed_trials"] == row["percentage_valid_trials"] == 2
    figure = render_comparison_figure(data).figure
    assert figure is not None
    figure.canvas.draw()
    labels = [text.get_text() for axis in figure.axes for text in axis.texts]
    assert labels.count("+1.80°\n(+4.5%)\nn=2/2") == 27
    assert figure.axes[-1].get_position().x0 > max(axis.get_position().x1 for axis in figure.axes[:-1])


def test_c3_percent_is_median_of_trial_ratios_not_ratio_of_medians():
    data = build_imu_c3_data(_numeric_dataset((40.0, 10.0), (2.0, 4.0)))
    row = data.table("interaction_cells").records()[0]
    assert row["median_paired_change"] == pytest.approx(3.0)
    assert row["median_relative_change_percent"] == pytest.approx(22.5)
    assert row["median_relative_change_percent"] != pytest.approx(100 * 3.0 / 25.0)


@pytest.mark.parametrize("reference_change", [0.0, 0.5, -0.5, 0.999, 1.0, -1.0, -40.0])
def test_c3_denominator_guard_and_absolute_reference_magnitude(reference_change):
    data = build_imu_c3_data(_numeric_dataset((reference_change,) * 2, (-1.8,) * 2))
    row = data.table("interaction_cells").records()[0]
    assert row["median_paired_change"] == pytest.approx(-1.8)
    if abs(reference_change) < 1.0:
        assert row["median_relative_change_percent"] is None
        assert row["percentage_valid_trials"] == 0
        assert row["percentage_small_reference_trials"] == 2
    else:
        assert row["median_relative_change_percent"] == pytest.approx(-180 / abs(reference_change))
        assert row["percentage_valid_trials"] == 2


def test_c3_small_denominator_has_separate_coverage_and_exported_trial_reason():
    data = build_imu_c3_data(_numeric_dataset((0.5, 40.0)))
    row = data.table("interaction_cells").records()[0]
    assert row["completed_trials"] == 2
    assert row["percentage_valid_trials"] == 1
    assert row["percentage_small_reference_trials"] == 1
    assert row["median_relative_change_percent"] == pytest.approx(4.5)
    pair = data.table("paired_trial_changes").records()[0]
    assert pair["reference_endpoint_change_deg"] == pytest.approx(0.5)
    assert pair["relative_change_percent"] is None
    assert pair["percentage_status"] == "reference_change_below_display_threshold"
    figure = render_comparison_figure(data).figure
    assert figure is not None
    assert "n=2/2 · % n=1/2" in figure.axes[0].texts[0].get_text()


def test_c3_missing_trial_is_not_zero_in_either_aggregate():
    data = build_imu_c3_data(_numeric_dataset(missing=True))
    row = data.table("interaction_cells").records()[0]
    assert row["completed_trials"] == row["percentage_valid_trials"] == 1
    assert row["planned_trials"] == 2
    assert row["median_relative_change_percent"] == pytest.approx(4.5)
    pair = data.table("paired_trial_changes").records()[0]
    assert pair["paired_change"] is pair["relative_change_percent"] is None
    assert pair["percentage_status"] == "paired_result_missing"


def test_c3_no_percentage_is_invented_for_spatial_rms():
    data = build_imu_c3_data(_numeric_dataset(), outcome=ComparisonOutcome.WHOLE_CHAIN_RMS_MM)
    assert data.unit_groups == ("mm",)
    assert all(
        row["median_relative_change_percent"] is None for row in data.table("interaction_cells").records()
    )
    figure = render_comparison_figure(data).figure
    assert figure is not None
    labels = [text.get_text() for axis in figure.axes for text in axis.texts]
    assert all(" mm\nn=" in label and "%" not in label for label in labels)


def test_c3_two_direction_layout_reserves_colourbar_space():
    figure = render_comparison_figure(build_imu_c3_data(_grid_dataset())).figure
    assert figure is not None
    figure.canvas.draw()
    assert len(figure.axes) == 7
    assert figure.axes[-1].get_position().x0 > max(axis.get_position().x1 for axis in figure.axes[:-1])
    assert sum(len(axis.texts) for axis in figure.axes[:-1]) == 54


def test_c3_small_reference_renders_na_percentage_but_keeps_degree_result():
    figure = render_comparison_figure(build_imu_c3_data(_numeric_dataset((0.0, 0.0)))).figure
    assert figure is not None
    assert "+1.80°\nN/A %\nn=2/2 · % n=0/2" == figure.axes[0].texts[0].get_text()
