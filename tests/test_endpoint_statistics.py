from __future__ import annotations

from threading import Event

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from cervical_imu_lab.scientific_figures import (
    draw_endpoint_boxplot_grid,
    draw_phase_repeatability_disagreement_figure,
    draw_sensor_displacement_boxplot_figure,
    draw_sensor_displacement_boxplot_grid,
    draw_sensor_phase_repeatability_heatmap_figure,
    draw_sensor_vector_repeatability_figure,
    draw_spatial_profile_icc_figure,
    draw_trial_angle_repeatability_rmse_figure,
    draw_trial_endpoint_trajectory_overlay_figure,
)
from cervical_imu_lab.services import (
    COMBINED_PANEL,
    EXTENSION_PANEL,
    FLEXION_PANEL,
    DemoWorkbenchAdapter,
    RunMode,
    RunRequest,
    angle_leave_one_out_observations,
    endpoint_groups,
    endpoint_observations,
    endpoint_panel_observations,
    icc_absolute_agreement_single,
    sensor_displacement_groups,
    sensor_displacement_observations,
    sensor_displacement_panel_observations,
    sensor_phase_leave_one_out_observations,
    sensor_vector_leave_one_out_observations,
    spatial_profile_icc_observations,
    trial_endpoint_trajectories,
)


def _full_demo_result():
    adapter = DemoWorkbenchAdapter()
    trials = tuple(trial.trial_id for trial in adapter.trial_records())
    request = RunRequest(
        generation_id=1,
        mode=RunMode.COMMITTED,
        parameters={spec.key: spec.default for spec in adapter.parameter_specs()},
        selected_trials=trials,
        active_trial=trials[0],
    )
    return adapter.compute(request, Event(), lambda *_args: None)


def test_endpoint_boxplot_unit_is_one_observation_per_trial() -> None:
    result = _full_demo_result()
    observations = endpoint_observations(result)

    assert len(observations) == len(result.trial_series) == 22
    assert len(endpoint_panel_observations(observations, FLEXION_PANEL)) == 13
    assert len(endpoint_panel_observations(observations, EXTENSION_PANEL)) == 9
    assert len(endpoint_panel_observations(observations, COMBINED_PANEL)) == 22
    assert [len(group) for _series, group in endpoint_groups(observations, FLEXION_PANEL)] == [4, 4, 5]
    assert [len(group) for _series, group in endpoint_groups(observations, EXTENSION_PANEL)] == [3, 3, 3]
    assert [len(group) for _series, group in endpoint_groups(observations, COMBINED_PANEL)] == [7, 7, 8]
    assert all(observation.value_source == "per_trial_summary" for observation in observations)


def test_endpoint_boxplot_grid_contains_three_direction_panels() -> None:
    observations = endpoint_observations(_full_demo_result())
    figure = Figure(figsize=(10, 3.2))
    FigureCanvasAgg(figure)
    draw_endpoint_boxplot_grid(figure, observations)

    assert len(figure.axes) == 3
    titles = [axis.get_title() for axis in figure.axes]
    assert titles[0].startswith("Flexion trials") and "n=13" in titles[0]
    assert titles[1].startswith("Extension trials") and "n=9" in titles[1]
    assert titles[2].startswith("Combined") and "n=22" in titles[2]
    assert len({axis.get_ylim() for axis in figure.axes}) == 1


def test_sensor_displacement_boxes_use_one_observation_per_trial_and_sensor() -> None:
    observations = sensor_displacement_observations(_full_demo_result())

    assert len(observations) == 22 * 8
    assert len(sensor_displacement_panel_observations(observations, FLEXION_PANEL)) == 13 * 8
    assert len(sensor_displacement_panel_observations(observations, EXTENSION_PANEL)) == 9 * 8
    assert len(sensor_displacement_panel_observations(observations, COMBINED_PANEL)) == 22 * 8
    flexion_groups = sensor_displacement_groups(
        observations,
        FLEXION_PANEL,
        preferred_sensor_order=("S8", "S7", "S6", "S5", "S4", "S3", "S2", "S1"),
    )
    extension_groups = sensor_displacement_groups(
        observations,
        EXTENSION_PANEL,
        preferred_sensor_order=("S8", "S7", "S6", "S5", "S4", "S3", "S2", "S1"),
    )
    combined_groups = sensor_displacement_groups(
        observations,
        COMBINED_PANEL,
        preferred_sensor_order=("S8", "S7", "S6", "S5", "S4", "S3", "S2", "S1"),
    )
    assert [sensor_id for sensor_id, _group in flexion_groups] == [
        "S8",
        "S7",
        "S6",
        "S5",
        "S4",
        "S3",
        "S2",
        "S1",
    ]
    assert [len(group) for _sensor_id, group in flexion_groups] == [13] * 8
    assert [len(group) for _sensor_id, group in extension_groups] == [9] * 8
    assert [len(group) for _sensor_id, group in combined_groups] == [22] * 8
    assert all(observation.displacement_mm == 0.0 for observation in flexion_groups[0][1])
    assert all(observation.displacement_mm > 0.0 for observation in flexion_groups[-1][1])


def test_sensor_displacement_grid_contains_separate_direction_graphs() -> None:
    observations = sensor_displacement_observations(_full_demo_result())
    figure = Figure(figsize=(11, 3.2))
    FigureCanvasAgg(figure)
    draw_sensor_displacement_boxplot_grid(figure, observations)

    assert len(figure.axes) == 2
    titles = [axis.get_title() for axis in figure.axes]
    assert titles[0].startswith("Flexion trials") and "n=13 trials" in titles[0]
    assert titles[1].startswith("Extension trials") and "n=9 trials" in titles[1]
    assert len({axis.get_ylim() for axis in figure.axes}) == 1
    assert [label.get_text().splitlines()[0] for label in figure.axes[0].get_xticklabels()] == [
        "S8",
        "S7",
        "S6",
        "S5",
        "S4",
        "S3",
        "S2",
        "S1",
    ]


def test_combined_sensor_displacement_figure_pools_trials_but_preserves_markers() -> None:
    observations = sensor_displacement_observations(_full_demo_result())
    figure = Figure(figsize=(9.2, 5.0))
    FigureCanvasAgg(figure)
    draw_sensor_displacement_boxplot_figure(figure, observations, COMBINED_PANEL)

    assert len(figure.axes) == 1
    assert figure.axes[0].get_title().startswith("Combined")
    assert "n=22 trials" in figure.axes[0].get_title()
    legend_labels = [text.get_text() for legend in figure.legends for text in legend.get_texts()]
    assert "flexion trial · E→F" in legend_labels
    assert "extension trial · F→E" in legend_labels


def test_trial_endpoint_trajectories_retain_chronological_start_and_end_chains() -> None:
    trajectories = trial_endpoint_trajectories(_full_demo_result())

    assert len(trajectories) == 22
    assert sum(item.movement == FLEXION_PANEL for item in trajectories) == 13
    assert sum(item.movement == EXTENSION_PANEL for item in trajectories) == 9
    assert all(item.start_positions_mm.shape == (8, 2) for item in trajectories)
    assert all(item.end_positions_mm.shape == (8, 2) for item in trajectories)
    assert all(item.reference_sample == "start" for item in trajectories if item.movement == FLEXION_PANEL)
    assert all(item.reference_sample == "end" for item in trajectories if item.movement == EXTENSION_PANEL)
    for trajectory in trajectories:
        np.testing.assert_allclose(trajectory.start_positions_mm[0], 0.0)
        np.testing.assert_allclose(trajectory.end_positions_mm[0], 0.0)


def test_loto_repeatability_uses_series_and_direction_peers_only() -> None:
    result = _full_demo_result()
    observations = angle_leave_one_out_observations(result)

    assert len(observations) == 22
    target = next(observation for observation in observations if observation.trial_id == "E1_1")
    summary = result.diagnostics["per_trial_summary"]["E1_1"]
    peers = [
        result.trial_series[trial_id]
        for trial_id, peer_summary in result.diagnostics["per_trial_summary"].items()
        if trial_id != "E1_1"
        and peer_summary["series"] == summary["series"]
        and peer_summary["direction"] == summary["direction"]
    ]
    expected = result.trial_series["E1_1"] - np.median(np.stack(peers), axis=0)
    np.testing.assert_allclose(target.signed_difference_deg, expected)
    assert target.rmse_deg == pytest.approx(float(np.sqrt(np.mean(expected**2))))


def test_icc_a1_matches_published_balanced_wine_example() -> None:
    # Pingouin's copy of the Shrout-Fleiss wine/judge example.  The expected
    # ICC(A,1) and F interval independently exercise the ANOVA implementation.
    values = np.asarray(
        (
            (1, 2, 0, 1),
            (1, 3, 3, 2),
            (3, 8, 1, 4),
            (6, 4, 3, 3),
            (6, 5, 5, 6),
            (7, 5, 6, 2),
            (8, 7, 7, 9),
            (9, 9, 9, 8),
        ),
        dtype=float,
    )

    result = icc_absolute_agreement_single(values)

    assert result.estimate == pytest.approx(0.7276887872)
    assert result.ci95_lower == pytest.approx(0.4344896579)
    assert result.ci95_upper == pytest.approx(0.9267086063)
    assert result.target_count == 8
    assert result.occasion_count == 4


def test_spatial_profile_icc_is_stratified_and_excludes_constructed_anchor() -> None:
    result = _full_demo_result()
    observations = spatial_profile_icc_observations(result)

    assert len(observations) == 3 * 2 * 2
    assert {observation.metric for observation in observations} == {
        "endpoint_local_tangent_change_profile",
        "endpoint_displacement_magnitude_profile",
    }
    assert all(observation.computation.target_count == 7 for observation in observations)
    assert all(
        observation.target_sensor_ids == ("S7", "S6", "S5", "S4", "S3", "S2", "S1")
        for observation in observations
    )
    assert all("S8" not in observation.target_sensor_ids for observation in observations)
    assert sorted(
        observation.computation.occasion_count
        for observation in observations
        if observation.metric == "endpoint_local_tangent_change_profile"
    ) == [3, 3, 3, 4, 4, 5]
    assert all(np.isfinite(observation.computation.estimate) for observation in observations)

    figure = Figure(figsize=(10.2, 5.2))
    FigureCanvasAgg(figure)
    draw_spatial_profile_icc_figure(figure, observations)
    assert len(figure.axes) == 2
    assert all("profile" in axis.get_title().lower() for axis in figure.axes)


def test_repeatability_figures_preserve_trial_sampling_units_and_directions() -> None:
    result = _full_demo_result()
    trajectories = trial_endpoint_trajectories(result)
    angle_observations = angle_leave_one_out_observations(result)
    vector_observations = sensor_vector_leave_one_out_observations(trajectories)
    sensor_phase_observations = sensor_phase_leave_one_out_observations(result)

    assert len(vector_observations) == 22 * 8
    assert len(sensor_phase_observations) == 22
    assert all(
        observation.signed_tangent_difference_deg.shape == (result.time_s.size, 8)
        for observation in sensor_phase_observations
    )
    assert all(
        observation.displacement_disagreement_mm.shape == (result.time_s.size, 8)
        for observation in sensor_phase_observations
    )
    assert all(
        np.allclose(observation.displacement_disagreement_mm[:, 0], 0.0)
        for observation in sensor_phase_observations
    )
    assert all(
        item.disagreement_mm == pytest.approx(0.0)
        for item in vector_observations
        if item.sensor_id == "S8"
    )

    trajectory_figure = Figure(figsize=(7.2, 6.4))
    FigureCanvasAgg(trajectory_figure)
    draw_trial_endpoint_trajectory_overlay_figure(
        trajectory_figure,
        trajectories,
        FLEXION_PANEL,
    )
    assert "E→F" in trajectory_figure.axes[0].get_title()
    assert "n=13 trials" in trajectory_figure.axes[0].get_title()

    phase_figure = Figure(figsize=(10.2, 5.0))
    FigureCanvasAgg(phase_figure)
    draw_phase_repeatability_disagreement_figure(
        phase_figure,
        angle_observations,
        np.linspace(0.0, 100.0, result.time_s.size),
    )
    assert len(phase_figure.axes) == 2
    assert "n=13 trials" in phase_figure.axes[0].get_title()
    assert "n=9 trials" in phase_figure.axes[1].get_title()

    rmse_figure = Figure(figsize=(9.2, 5.0))
    FigureCanvasAgg(rmse_figure)
    draw_trial_angle_repeatability_rmse_figure(rmse_figure, angle_observations)
    assert len(rmse_figure.axes) == 2

    vector_figure = Figure(figsize=(10.2, 5.2))
    FigureCanvasAgg(vector_figure)
    draw_sensor_vector_repeatability_figure(vector_figure, vector_observations)
    assert len(vector_figure.axes) == 2

    heatmap_figure = Figure(figsize=(10.8, 7.0))
    FigureCanvasAgg(heatmap_figure)
    draw_sensor_phase_repeatability_heatmap_figure(
        heatmap_figure,
        sensor_phase_observations,
        np.linspace(0.0, 100.0, result.time_s.size),
    )
    assert len(heatmap_figure.axes) == 6
    assert all(axis.images for axis in heatmap_figure.axes[:4])
    assert "n=13 trials" in heatmap_figure.axes[0].get_title()
    assert "n=9 trials" in heatmap_figure.axes[1].get_title()
