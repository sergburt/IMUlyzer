"""C4 presentation keeps identities and separates trial summaries by direction."""

from dataclasses import replace

import numpy as np
import pytest
from test_imu_comparison_figures import _grid_dataset

from cervical_imu_lab.estimation.comparison_figure_data import build_comparison_figure_data
from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure
from cervical_imu_lab.services.methods_figure_labels import methods_figure_label


def _outcome_fixture(directions, *, unknown=False):
    data = build_comparison_figure_data(_grid_dataset(), "IMU-C9")
    original = data.table("trial_specification_outcomes")
    rows = []
    for source in original.records():
        if source["direction"] not in directions:
            continue
        order = source["specification_order"]
        flexion = source["direction"] == "extension_to_flexion"
        value = float(order + (0 if flexion else 100))
        variants = ((source["trial_id"], value), ("E1_extra", value + 10)) if flexion else (
            (source["trial_id"], value),
        )
        for trial, outcome in variants:
            record = {**source, "trial_id": trial, "endpoint_external_angle_change_deg": outcome}
            if flexion and order == 2:
                record.update(endpoint_external_angle_change_deg=None, direction=None, state="failed")
            rows.append(tuple(record[key] for key in original.columns))
    if unknown:
        for choice in data.table("configuration_choices").records():
            record = {**original.records()[0], "specification_order": choice["specification_order"],
                      "configuration_sha256": choice["configuration_sha256"], "trial_id": "Lost trial",
                      "endpoint_external_angle_change_deg": None, "direction": None, "state": "missing"}
            rows.append(tuple(record[key] for key in original.columns))
    # Poison the pooled summary so accidental reuse cannot pass the direction tests.
    summary = data.table("specification_summary")
    pooled = []
    for record in summary.records():
        record["median_endpoint_change_deg"] = 9999.0
        pooled.append(tuple(record[key] for key in summary.columns))
    return replace(data, tables=tuple(
        replace(table, rows=tuple(rows)) if table.name == original.name else
        replace(table, rows=tuple(pooled)) if table.name == summary.name else table
        for table in data.tables
    ))


@pytest.mark.parametrize("directions", [
    ("extension_to_flexion", "flexion_to_extension"),
    ("extension_to_flexion",), ("flexion_to_extension",),
])
def test_trials_and_medians_are_direction_specific_with_unmodified_metadata(directions, tmp_path):
    data = _outcome_fixture(directions)
    before = data.to_dict()
    digest = data.sha256
    rendered = render_comparison_figure(data)
    figure = rendered.figure
    assert rendered.rendered and rendered.data_sha256 == digest
    assert data.to_dict() == before
    assert figure._suptitle.get_text() == "C4 · Trial outcomes across parameter configurations"
    assert len(figure.axes) == len(directions) + 1
    for axis, direction in zip(figure.axes[:-1], directions, strict=True):
        line = next(line for line in axis.lines if line.get_label() == "Median (this direction)")
        expected = np.arange(28, dtype=float) + (5 if direction == "extension_to_flexion" else 100)
        if direction == "extension_to_flexion":
            expected[2] = np.nan
        np.testing.assert_array_equal(line.get_ydata(), expected)
        labels = [text.get_text() for text in axis.get_legend().get_texts()]
        assert "Median (this direction)" in labels
        if direction == "extension_to_flexion":
            assert "E1_extra" in labels
            assert "Incomplete configuration" in labels
        assert not np.any(line.get_ydata() == 9999)
    parameters = figure.axes[-1]
    assert [label.get_text() for label in parameters.get_yticklabels()] == [
        "τAcc (s)", "Spatial smoothing λ", "Huber threshold (°)",
    ]
    assert parameters.images[0].get_array().shape == (3, 28)
    assert [label.get_text() for label in parameters.get_xticklabels()] == [
        "Ref", *[f"P{index:02d}" for index in range(1, 28)],
    ]
    assert all(len(row["configuration_sha256"]) == 64
               for row in data.table("configuration_choices").records())
    if len(directions) == 2:
        figure.savefig(tmp_path / "trial-parameter-outcomes.png", dpi=110)
    figure.clear()


def test_wholly_missing_trial_is_not_silently_assigned_to_a_direction():
    data = _outcome_fixture(("extension_to_flexion", "flexion_to_extension"), unknown=True)
    figure = render_comparison_figure(data).figure
    unknown = next(axis for axis in figure.axes if axis.get_title() == "Direction unavailable")
    assert all(np.isnan(unknown.lines[0].get_ydata()))
    assert "No available trial outcomes" in [text.get_text() for text in unknown.texts]
    assert "Lost trial" in [text.get_text() for text in unknown.get_legend().get_texts()]
    figure.clear()


def test_display_name_keeps_stable_internal_id():
    assert methods_figure_label("IMU-C9") == "C4 · Trial outcomes across parameter configurations"


def test_full_cohort_legends_and_parameter_labels_fit(tmp_path):
    data = _outcome_fixture(("extension_to_flexion", "flexion_to_extension"))
    table = data.table("trial_specification_outcomes")
    rows = []
    for record in table.records():
        if record["trial_id"] == "E1_extra":
            continue
        flexion = record["trial_id"] == "E1_1"
        for index in range(13 if flexion else 9):
            clone = {**record, "trial_id": f"E{1 if flexion else 2}_{index + 1}"}
            if clone["endpoint_external_angle_change_deg"] is not None:
                clone["endpoint_external_angle_change_deg"] += index
            rows.append(tuple(clone[key] for key in table.columns))
    data = replace(data, tables=tuple(replace(item, rows=tuple(rows)) if item.name == table.name else item
                                    for item in data.tables))
    figure = render_comparison_figure(data).figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for axis in figure.axes[:-1]:
        bounds = axis.get_legend().get_window_extent(renderer)
        assert bounds.x1 <= figure.bbox.x1
        assert bounds.y0 >= 0
    for label in figure.axes[-1].get_yticklabels():
        assert label.get_window_extent(renderer).x0 >= 0
    figure.savefig(tmp_path / "full-cohort-trial-outcomes.png", dpi=110)
    figure.clear()
