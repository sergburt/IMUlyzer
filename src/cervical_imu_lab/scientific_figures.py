"""Shared Matplotlib renderers for interactive and exported scientific figures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .services.endpoint_statistics import (
    COMBINED_PANEL,
    ENDPOINT_PANEL_ORDER,
    EXTENSION_PANEL,
    FLEXION_PANEL,
    EndpointObservation,
    EndpointPanel,
    SensorDisplacementObservation,
    endpoint_groups,
    endpoint_panel_observations,
    sensor_displacement_groups,
    sensor_displacement_panel_observations,
)
from .services.icc_statistics import SpatialProfileICCObservation
from .services.repeatability_statistics import (
    AngleRepeatabilityObservation,
    SensorPhaseRepeatabilityObservation,
    SensorVectorRepeatabilityObservation,
    TrialEndpointTrajectory,
)

from .services.analysis_artwork_style import SERIES as SERIES_COLORS
from .services.analysis_artwork_style import analysis_legend
_PANEL_TITLES = {
    FLEXION_PANEL: "Flexion trials · E→F",
    EXTENSION_PANEL: "Extension trials · F→E",
    COMBINED_PANEL: "Combined · both directions",
}
_DISPLACEMENT_PANEL_TITLES = {
    FLEXION_PANEL: "Flexion trials · E→F",
    EXTENSION_PANEL: "Extension trials · F→E",
    COMBINED_PANEL: "Combined · both directions",
}
_SENSOR_DISPLACEMENT_GRID_PANEL_ORDER = (FLEXION_PANEL, EXTENSION_PANEL)


def draw_endpoint_boxplot_grid(figure: Any, observations: Sequence[EndpointObservation]) -> None:
    """Draw the three requested trial-level box plots in one responsive grid."""

    figure.clear()
    axes = figure.subplots(1, 3, sharey=True)
    for index, (axis, panel) in enumerate(zip(np.atleast_1d(axes), ENDPOINT_PANEL_ORDER, strict=True)):
        draw_endpoint_boxplot_axis(
            axis,
            observations,
            panel,
            show_y_label=index == 0,
        )
    figure.suptitle(
        "Direction-normalized trial endpoint distributions",
        fontsize=11,
        color="#102A43",
        fontweight="semibold",
    )
    _add_endpoint_legend(
        figure,
        observations,
        columns=4,
        y=0.91,
        location="upper center",
    )
    figure.subplots_adjust(left=0.065, right=0.99, top=0.73, bottom=0.18, wspace=0.16)


def draw_endpoint_boxplot_figure(
    figure: Any,
    observations: Sequence[EndpointObservation],
    panel: EndpointPanel,
) -> None:
    """Draw one publication-sized direction panel."""

    figure.clear()
    axis = figure.subplots()
    draw_endpoint_boxplot_axis(axis, observations, panel, show_y_label=True)
    selected = endpoint_panel_observations(observations, panel)
    _add_endpoint_legend(
        figure,
        selected,
        columns=4,
        y=0.98,
        location="upper center",
    )
    figure.subplots_adjust(left=0.115, right=0.985, top=0.76, bottom=0.23)


def draw_endpoint_boxplot_axis(
    axis: Any,
    observations: Sequence[EndpointObservation],
    panel: EndpointPanel,
    *,
    show_y_label: bool,
) -> None:
    """Draw a classic Tukey box plot with every contributing trial overlaid."""

    selected = endpoint_panel_observations(observations, panel)
    groups = endpoint_groups(observations, panel)
    axis.set_title(f"{_PANEL_TITLES[panel]} · n={len(selected)}", fontsize=9.5, color="#102A43")
    axis.axhline(0.0, color="#94A3B8", linewidth=0.8, zorder=0)
    axis.grid(axis="y", alpha=0.20)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", labelsize=8, colors="#627D98")
    for spine in axis.spines.values():
        spine.set_color("#D9E2EC")
    axis.set_xlabel("Experiment series", fontsize=8, color="#627D98")
    if show_y_label:
        axis.set_ylabel(
            "Endpoint signed external-angle change (deg; CCW +)",
            fontsize=8,
            color="#627D98",
        )
    axis.set_ylim(*_shared_endpoint_limits(observations))

    if not groups:
        axis.set_xticks([])
        axis.text(
            0.5,
            0.5,
            "No trials of this direction\nin the current result",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            color="#627D98",
        )
        return

    values = [[observation.endpoint_deg for observation in group] for _series, group in groups]
    labels = [f"{series}\n(n={len(group)})" for series, group in groups]
    boxplot = axis.boxplot(
        values,
        tick_labels=labels,
        widths=0.58,
        whis=1.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#102A43", "linewidth": 1.8},
        whiskerprops={"color": "#627D98", "linewidth": 1.1},
        capprops={"color": "#627D98", "linewidth": 1.1},
    )
    for patch, (series, _group) in zip(boxplot["boxes"], groups, strict=True):
        patch.set_facecolor(SERIES_COLORS.get(series, "#64748B"))
        patch.set_edgecolor(SERIES_COLORS.get(series, "#64748B"))
        patch.set_alpha(0.22)
        patch.set_linewidth(1.3)

    for position, (series, group) in enumerate(groups, start=1):
        offsets = _deterministic_offsets(len(group))
        color = SERIES_COLORS.get(series, "#64748B")
        for offset, observation in zip(offsets, group, strict=True):
            warning = observation.gross_direction_sign_consistent is False
            if warning:
                axis.scatter(
                    position + offset,
                    observation.endpoint_deg,
                    marker="x",
                    s=34,
                    linewidths=1.5,
                    color="#B91C1C",
                    alpha=0.95,
                    zorder=4,
                )
            else:
                axis.scatter(
                    position + offset,
                    observation.endpoint_deg,
                    marker="o" if observation.movement == FLEXION_PANEL else "D",
                    s=28,
                    linewidths=0.7,
                    facecolors=color,
                    edgecolors="white",
                    alpha=0.95,
                    zorder=4,
                )


def draw_sensor_displacement_boxplot_grid(
    figure: Any,
    observations: Sequence[SensorDisplacementObservation],
) -> None:
    """Draw separate flexion and extension box plots for all sensor nodes."""

    figure.clear()
    axes = figure.subplots(1, 2, sharey=True)
    sensor_order = tuple(dict.fromkeys(observation.sensor_id for observation in observations))
    for index, (axis, panel) in enumerate(
        zip(np.atleast_1d(axes), _SENSOR_DISPLACEMENT_GRID_PANEL_ORDER, strict=True)
    ):
        draw_sensor_displacement_boxplot_axis(
            axis,
            observations,
            panel,
            preferred_sensor_order=sensor_order,
            show_y_label=index == 0,
        )
    figure.suptitle(
        "Per-sensor endpoint-to-endpoint displacement",
        fontsize=11,
        color="#102A43",
        fontweight="semibold",
    )
    _add_sensor_displacement_legend(
        figure,
        observations,
        columns=4,
        y=0.91,
        show_movement_markers=False,
    )
    figure.subplots_adjust(left=0.065, right=0.99, top=0.73, bottom=0.25, wspace=0.12)


def draw_sensor_displacement_boxplot_figure(
    figure: Any,
    observations: Sequence[SensorDisplacementObservation],
    panel: EndpointPanel,
) -> None:
    """Draw one publication-sized population panel for all eight sensors."""

    figure.clear()
    axis = figure.subplots()
    sensor_order = tuple(dict.fromkeys(observation.sensor_id for observation in observations))
    draw_sensor_displacement_boxplot_axis(
        axis,
        observations,
        panel,
        preferred_sensor_order=sensor_order,
        show_y_label=True,
    )
    selected = sensor_displacement_panel_observations(observations, panel)
    _add_sensor_displacement_legend(
        figure,
        selected,
        columns=4,
        y=0.98,
        show_movement_markers=panel == COMBINED_PANEL,
    )
    figure.subplots_adjust(left=0.105, right=0.985, top=0.76, bottom=0.24)


def draw_sensor_displacement_boxplot_axis(
    axis: Any,
    observations: Sequence[SensorDisplacementObservation],
    panel: EndpointPanel,
    *,
    preferred_sensor_order: Sequence[str],
    show_y_label: bool,
) -> None:
    """Draw Tukey boxes with one independent observation per trial and sensor."""

    selected = sensor_displacement_panel_observations(observations, panel)
    groups = sensor_displacement_groups(
        observations,
        panel,
        preferred_sensor_order=preferred_sensor_order,
    )
    trial_count = len({observation.trial_id for observation in selected})
    axis.set_title(
        f"{_DISPLACEMENT_PANEL_TITLES[panel]} · n={trial_count} trials",
        fontsize=9.5,
        color="#102A43",
    )
    axis.axhline(0.0, color="#94A3B8", linewidth=0.8, zorder=0)
    axis.grid(axis="y", alpha=0.20)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", labelsize=7.5, colors="#627D98")
    for spine in axis.spines.values():
        spine.set_color("#D9E2EC")
    axis.set_xlabel("Sensor / investigator placement · base→tip", fontsize=8, color="#627D98")
    if show_y_label:
        axis.set_ylabel("Resultant endpoint displacement (mm)", fontsize=8, color="#627D98")
    axis.set_ylim(*_shared_sensor_displacement_limits(observations))

    if not groups:
        axis.set_xticks([])
        axis.text(
            0.5,
            0.5,
            "No trials of this direction\nin the current result",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=8,
            color="#627D98",
        )
        return

    values = [[observation.displacement_mm for observation in group] for _sensor_id, group in groups]
    labels = []
    for sensor_id, group in groups:
        placement = next((observation.placement for observation in group if observation.placement), "")
        labels.append(f"{sensor_id}\n{placement}" if placement else sensor_id)
    boxplot = axis.boxplot(
        values,
        tick_labels=labels,
        widths=0.58,
        whis=1.5,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#102A43", "linewidth": 1.8},
        whiskerprops={"color": "#627D98", "linewidth": 1.1},
        capprops={"color": "#627D98", "linewidth": 1.1},
    )
    for index, patch in enumerate(boxplot["boxes"]):
        fraction = index / max(len(boxplot["boxes"]) - 1, 1)
        patch.set_facecolor("#0F766E")
        patch.set_edgecolor("#0F766E")
        patch.set_alpha(0.16 + 0.16 * fraction)
        patch.set_linewidth(1.25)

    for position, (_sensor_id, group) in enumerate(groups, start=1):
        offsets = _deterministic_offsets(len(group))
        for offset, observation in zip(offsets, group, strict=True):
            color = SERIES_COLORS.get(observation.series, "#64748B")
            axis.scatter(
                position + offset,
                observation.displacement_mm,
                marker="o" if observation.movement == FLEXION_PANEL else "D",
                s=25,
                linewidths=0.65,
                facecolors=color,
                edgecolors="white",
                alpha=0.92,
                zorder=4,
            )


def draw_trial_endpoint_trajectory_overlay_figure(
    figure: Any,
    trajectories: Sequence[TrialEndpointTrajectory],
    movement: EndpointPanel,
) -> None:
    """Overlay chronological start/end sensor-centre chains for one movement."""

    if movement not in (FLEXION_PANEL, EXTENSION_PANEL):
        raise ValueError(f"trajectory overlay requires one movement direction, got {movement!r}")
    selected = [trajectory for trajectory in trajectories if trajectory.movement == movement]
    figure.clear()
    axis = figure.subplots()

    for trajectory in selected:
        color = SERIES_COLORS.get(trajectory.series, "#64748B")
        axis.plot(
            trajectory.start_positions_mm[:, 0],
            trajectory.start_positions_mm[:, 1],
            color=color,
            linestyle="--",
            linewidth=0.9,
            marker="o",
            markersize=2.2,
            alpha=0.24,
        )
        axis.plot(
            trajectory.end_positions_mm[:, 0],
            trajectory.end_positions_mm[:, 1],
            color=color,
            linestyle="-",
            linewidth=1.0,
            marker="o",
            markersize=2.4,
            alpha=0.38,
        )

    if selected:
        start_median = np.median(
            np.stack([trajectory.start_positions_mm for trajectory in selected]),
            axis=0,
        )
        end_median = np.median(
            np.stack([trajectory.end_positions_mm for trajectory in selected]),
            axis=0,
        )
        axis.plot(
            start_median[:, 0],
            start_median[:, 1],
            color="#475569",
            linestyle="--",
            linewidth=2.2,
            marker="o",
            markersize=3.4,
            zorder=5,
        )
        axis.plot(
            end_median[:, 0],
            end_median[:, 1],
            color="#0F766E",
            linestyle="-",
            linewidth=2.5,
            marker="o",
            markersize=3.6,
            zorder=5,
        )
    else:
        axis.text(
            0.5,
            0.5,
            "No retained endpoint trajectories for this movement",
            transform=axis.transAxes,
            ha="center",
            va="center",
            color="#627D98",
            fontsize=8,
        )

    movement_title = (
        "Flexion movement · E→F" if movement == FLEXION_PANEL else "Extension movement · F→E"
    )
    axis.set_title(
        f"{movement_title} · chronological start and end chains · n={len(selected)} trials",
        fontsize=10.5,
        color="#102A43",
    )
    axis.set_xlabel("Posterior (−X) / anterior (+X) position (mm)", fontsize=8, color="#627D98")
    axis.set_ylabel("Cranial position (+Y, mm)", fontsize=8, color="#627D98")
    axis.axvline(0.0, color="#94A3B8", linewidth=0.8, linestyle="--", zorder=0)
    axis.axhline(0.0, color="#94A3B8", linewidth=0.8, linestyle="--", zorder=0)
    axis.grid(alpha=0.16)
    axis.set_aspect("equal", adjustable="box")
    axis.tick_params(axis="both", labelsize=8, colors="#627D98")
    for spine in axis.spines.values():
        spine.set_color("#D9E2EC")
    x_limits, y_limits = _shared_trajectory_limits(trajectories)
    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.annotate(
        "S8/C7 origin",
        xy=(0.0, 0.0),
        xytext=(5, 7),
        textcoords="offset points",
        fontsize=7,
        color="#475569",
    )

    if selected:
        reference_samples = {trajectory.reference_sample for trajectory in selected}
        if reference_samples == {"start"}:
            reference_note = "Start snapshot is geometry-reference anchored"
        elif reference_samples == {"end"}:
            reference_note = "End snapshot is geometry-reference anchored"
        else:
            reference_note = "Reference anchoring varies across included trials"
        axis.text(
            0.99,
            0.015,
            reference_note,
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            color="#627D98",
        )
    _add_trajectory_overlay_legend(figure, selected)
    figure.subplots_adjust(left=0.14, right=0.98, top=0.80, bottom=0.19)


def draw_phase_repeatability_disagreement_figure(
    figure: Any,
    observations: Sequence[AngleRepeatabilityObservation],
    phase_percent: np.ndarray,
) -> None:
    """Draw absolute phase-resolved LOTO disagreement for both movements."""

    figure.clear()
    axes = np.atleast_1d(figure.subplots(1, 2, sharey=True))
    phase = np.asarray(phase_percent, dtype=float)
    all_absolute = [np.abs(observation.signed_difference_deg) for observation in observations]
    upper = max((float(np.max(values)) for values in all_absolute), default=1.0)
    upper = max(upper, 1.0) * 1.08

    for index, (axis, movement) in enumerate(
        zip(axes, _SENSOR_DISPLACEMENT_GRID_PANEL_ORDER, strict=True)
    ):
        selected = [observation for observation in observations if observation.movement == movement]
        for observation in selected:
            values = np.abs(observation.signed_difference_deg)
            if values.shape != phase.shape:
                raise ValueError("phase and repeatability trace lengths differ")
            axis.plot(
                phase,
                values,
                color=SERIES_COLORS.get(observation.series, "#64748B"),
                linewidth=0.75,
                alpha=0.18,
            )
        if selected:
            stack = np.stack([np.abs(item.signed_difference_deg) for item in selected])
            lower, median, upper_iqr, percentile_95 = np.percentile(
                stack,
                (25, 50, 75, 95),
                axis=0,
            )
            axis.fill_between(phase, lower, upper_iqr, color="#0F766E", alpha=0.14)
            axis.plot(phase, median, color="#0F766E", linewidth=2.2)
            axis.plot(phase, percentile_95, color="#D97706", linewidth=1.4, linestyle="--")
        axis.set_title(
            f"{_PANEL_TITLES[movement]} · n={len(selected)} trials",
            fontsize=9.5,
            color="#102A43",
        )
        axis.set_xlabel("Normalized extension-to-flexion phase (%)", fontsize=8, color="#627D98")
        if index == 0:
            axis.set_ylabel("Absolute LOTO angle disagreement (deg)", fontsize=8, color="#627D98")
        axis.set_ylim(-0.02 * upper, upper)
        axis.grid(alpha=0.18)
        axis.tick_params(axis="both", labelsize=8, colors="#627D98")
        for spine in axis.spines.values():
            spine.set_color("#D9E2EC")

    figure.suptitle(
        "Phase-resolved within-stratum repeatability disagreement · not accuracy",
        fontsize=11,
        color="#102A43",
        fontweight="semibold",
    )
    _add_repeatability_envelope_legend(figure, observations)
    figure.subplots_adjust(left=0.08, right=0.99, top=0.73, bottom=0.20, wspace=0.12)


def draw_trial_angle_repeatability_rmse_figure(
    figure: Any,
    observations: Sequence[AngleRepeatabilityObservation],
) -> None:
    """Draw one LOTO angular RMSE observation per trial."""

    figure.clear()
    axes = np.atleast_1d(figure.subplots(1, 2, sharey=True))
    maximum = max((observation.rmse_deg for observation in observations), default=1.0)
    upper = max(maximum, 1.0) * 1.10
    for index, (axis, movement) in enumerate(
        zip(axes, _SENSOR_DISPLACEMENT_GRID_PANEL_ORDER, strict=True)
    ):
        selected = [observation for observation in observations if observation.movement == movement]
        present = {observation.series for observation in selected}
        series_order = [series for series in ("E1", "E2", "E3") if series in present]
        groups = [
            sorted(
                (observation for observation in selected if observation.series == series),
                key=lambda observation: observation.trial_id,
            )
            for series in series_order
        ]
        if groups:
            boxplot = axis.boxplot(
                [[observation.rmse_deg for observation in group] for group in groups],
                tick_labels=[
                    f"{series}\n(n={len(group)})"
                    for series, group in zip(series_order, groups, strict=True)
                ],
                widths=0.58,
                whis=1.5,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#102A43", "linewidth": 1.8},
                whiskerprops={"color": "#627D98", "linewidth": 1.1},
                capprops={"color": "#627D98", "linewidth": 1.1},
            )
            for patch, series in zip(boxplot["boxes"], series_order, strict=True):
                color = SERIES_COLORS.get(series, "#64748B")
                patch.set_facecolor(color)
                patch.set_edgecolor(color)
                patch.set_alpha(0.22)
            for position, (series, group) in enumerate(
                zip(series_order, groups, strict=True), start=1
            ):
                color = SERIES_COLORS.get(series, "#64748B")
                for offset, observation in zip(
                    _deterministic_offsets(len(group)), group, strict=True
                ):
                    axis.scatter(
                        position + offset,
                        observation.rmse_deg,
                        s=29,
                        marker="o" if movement == FLEXION_PANEL else "D",
                        facecolors=color,
                        edgecolors="white",
                        linewidths=0.7,
                        zorder=4,
                    )
        else:
            axis.set_xticks([])
            axis.text(
                0.5,
                0.5,
                "No replicated series/direction stratum",
                transform=axis.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color="#627D98",
            )
        axis.set_title(
            f"{_PANEL_TITLES[movement]} · n={len(selected)} trials",
            fontsize=9.5,
            color="#102A43",
        )
        axis.set_xlabel("Experiment series", fontsize=8, color="#627D98")
        if index == 0:
            axis.set_ylabel("Trial LOTO external-angle RMSE (deg)", fontsize=8, color="#627D98")
        axis.set_ylim(-0.025 * upper, upper)
        axis.grid(axis="y", alpha=0.20)
        axis.tick_params(axis="both", labelsize=8, colors="#627D98")
        for spine in axis.spines.values():
            spine.set_color("#D9E2EC")
    figure.suptitle(
        "Trial-level external-angle repeatability · one value per trial · not accuracy",
        fontsize=11,
        color="#102A43",
        fontweight="semibold",
    )
    _add_boxplot_repeatability_legend(figure, observations)
    figure.subplots_adjust(left=0.08, right=0.99, top=0.73, bottom=0.20, wspace=0.12)


def draw_sensor_vector_repeatability_figure(
    figure: Any,
    observations: Sequence[SensorVectorRepeatabilityObservation],
) -> None:
    """Draw per-sensor LOTO disagreement of start-to-end displacement vectors."""

    figure.clear()
    axes = np.atleast_1d(figure.subplots(1, 2, sharey=True))
    sensor_order = tuple(dict.fromkeys(observation.sensor_id for observation in observations))
    maximum = max((observation.disagreement_mm for observation in observations), default=1.0)
    upper = max(maximum, 1.0) * 1.10
    for index, (axis, movement) in enumerate(
        zip(axes, _SENSOR_DISPLACEMENT_GRID_PANEL_ORDER, strict=True)
    ):
        selected = [observation for observation in observations if observation.movement == movement]
        groups = [
            sorted(
                (observation for observation in selected if observation.sensor_id == sensor_id),
                key=lambda observation: observation.trial_id,
            )
            for sensor_id in sensor_order
        ]
        groups = [group for group in groups if group]
        if groups:
            labels = []
            for group in groups:
                sensor_id = group[0].sensor_id
                placement = next((item.placement for item in group if item.placement), "")
                labels.append(f"{sensor_id}\n{placement}" if placement else sensor_id)
            boxplot = axis.boxplot(
                [[observation.disagreement_mm for observation in group] for group in groups],
                tick_labels=labels,
                widths=0.58,
                whis=1.5,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#102A43", "linewidth": 1.7},
                whiskerprops={"color": "#627D98", "linewidth": 1.0},
                capprops={"color": "#627D98", "linewidth": 1.0},
            )
            for patch_index, patch in enumerate(boxplot["boxes"]):
                patch.set_facecolor("#0F766E")
                patch.set_edgecolor("#0F766E")
                patch.set_alpha(0.15 + 0.16 * patch_index / max(len(groups) - 1, 1))
            for position, group in enumerate(groups, start=1):
                for offset, observation in zip(
                    _deterministic_offsets(len(group)), group, strict=True
                ):
                    axis.scatter(
                        position + offset,
                        observation.disagreement_mm,
                        s=25,
                        marker="o" if movement == FLEXION_PANEL else "D",
                        facecolors=SERIES_COLORS.get(observation.series, "#64748B"),
                        edgecolors="white",
                        linewidths=0.65,
                        zorder=4,
                    )
        trial_count = len({observation.trial_id for observation in selected})
        axis.set_title(
            f"{_PANEL_TITLES[movement]} · n={trial_count} trials",
            fontsize=9.5,
            color="#102A43",
        )
        axis.set_xlabel("Sensor / investigator placement · base→tip", fontsize=8, color="#627D98")
        if index == 0:
            axis.set_ylabel("LOTO displacement-vector disagreement (mm)", fontsize=8, color="#627D98")
        axis.set_ylim(-0.025 * upper, upper)
        axis.grid(axis="y", alpha=0.20)
        axis.tick_params(axis="both", labelsize=7.5, colors="#627D98")
        for spine in axis.spines.values():
            spine.set_color("#D9E2EC")
    figure.suptitle(
        "Per-sensor start-to-end vector repeatability · within series/direction · not accuracy",
        fontsize=11,
        color="#102A43",
        fontweight="semibold",
    )
    _add_sensor_vector_repeatability_legend(figure, observations)
    figure.subplots_adjust(left=0.08, right=0.99, top=0.73, bottom=0.23, wspace=0.12)


def draw_sensor_phase_repeatability_heatmap_figure(
    figure: Any,
    observations: Sequence[SensorPhaseRepeatabilityObservation],
    phase_percent: np.ndarray,
) -> None:
    """Draw local angle and phase-displacement LOTO maps over sensor and phase."""

    figure.clear()
    # Match the neighbouring Analysis repeatability artwork's title scale and
    # physical canvas width, rather than the older compact diagnostic layout.
    figure.set_size_inches(14, 7.7)
    axes = np.asarray(figure.subplots(2, 2, sharex=True, sharey=True), dtype=object)
    phase = np.asarray(phase_percent, dtype=float)
    if phase.ndim != 1 or phase.size < 2:
        raise ValueError("heatmap phase must be a one-dimensional shared grid")

    sensor_ids = observations[0].sensor_ids if observations else ()
    placements = observations[0].placements if observations else ()
    for observation in observations:
        expected = (phase.size, len(sensor_ids))
        if observation.sensor_ids != sensor_ids:
            raise ValueError("heatmap observations use inconsistent sensor order")
        if observation.signed_tangent_difference_deg.shape != expected:
            raise ValueError("heatmap tangent field does not match phase and sensor axes")
        if observation.displacement_disagreement_mm.shape != expected:
            raise ValueError("heatmap displacement field does not match phase and sensor axes")

    maps: dict[tuple[int, str], np.ndarray] = {}
    counts: dict[str, int] = {}
    for movement in _SENSOR_DISPLACEMENT_GRID_PANEL_ORDER:
        selected = [observation for observation in observations if observation.movement == movement]
        counts[movement] = len(selected)
        shape = (len(sensor_ids), phase.size)
        maps[(0, movement)] = (
            np.median(
                np.stack([np.abs(item.signed_tangent_difference_deg) for item in selected]),
                axis=0,
            ).T
            if selected
            else np.zeros(shape, dtype=float)
        )
        maps[(1, movement)] = (
            np.median(
                np.stack([item.displacement_disagreement_mm for item in selected]),
                axis=0,
            ).T
            if selected
            else np.zeros(shape, dtype=float)
        )

    maxima = [
        max(
            (
                float(np.max(maps[(row, movement)]))
                for movement in _SENSOR_DISPLACEMENT_GRID_PANEL_ORDER
            ),
            default=1.0,
        )
        for row in range(2)
    ]
    maxima = [max(value, np.finfo(float).eps) for value in maxima]
    row_images: list[list[Any]] = [[], []]
    extent = (float(phase[0]), float(phase[-1]), -0.5, len(sensor_ids) - 0.5)
    sensor_labels = [
        f"{sensor_id} / {placement}" if placement else sensor_id
        for sensor_id, placement in zip(sensor_ids, placements, strict=True)
    ]

    for column, movement in enumerate(_SENSOR_DISPLACEMENT_GRID_PANEL_ORDER):
        for row in range(2):
            axis = axes[row, column]
            image = axis.imshow(
                maps[(row, movement)],
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                extent=extent,
                cmap="magma" if row == 0 else "viridis",
                vmin=0.0,
                vmax=maxima[row],
            )
            row_images[row].append(image)
            axis.set_yticks(np.arange(len(sensor_ids), dtype=float))
            axis.set_yticklabels(sensor_labels)
            axis.tick_params(axis="both", labelsize=7.5, colors="#627D98")
            axis.tick_params(axis="y", labelleft=column == 0)
            if row == 0:
                axis.set_title(
                    f"{_PANEL_TITLES[movement]} · n={counts[movement]} trials",
                    fontsize=9.5,
                    color="#102A43",
                )
            else:
                axis.set_xlabel(
                    "Normalized extension-to-flexion phase (%)",
                    fontsize=8,
                    color="#627D98",
                )
            if column == 0:
                axis.set_ylabel("Sensor / placement · base→tip", fontsize=8, color="#627D98")
            for spine in axis.spines.values():
                spine.set_color("#D9E2EC")

    angle_bar_axis = figure.add_axes((0.91, 0.535, 0.014, 0.245))
    displacement_bar_axis = figure.add_axes((0.91, 0.205, 0.014, 0.245))
    angle_bar = figure.colorbar(row_images[0][0], cax=angle_bar_axis)
    angle_bar.set_label("Median absolute local-tangent LOTO (deg)", fontsize=7.5, color="#627D98")
    displacement_bar = figure.colorbar(row_images[1][0], cax=displacement_bar_axis)
    displacement_bar.set_label(
        "Median phase-displacement-vector LOTO (mm)",
        fontsize=7.5,
        color="#627D98",
    )
    for colorbar in (angle_bar, displacement_bar):
        colorbar.ax.tick_params(labelsize=7, colors="#627D98")

    figure.suptitle(
        "Sensor-by-phase within-stratum repeatability disagreement · not accuracy",
        x=0.05,
        y=0.98,
        ha="left",
        fontsize=16,
        color="#17384b",
        fontweight="bold",
    )
    from .services.figure_presentation import add_figure_footnote

    add_figure_footnote(
        figure, 0.50,
        0.135,
        (
            "Cell = median across trial-level LOTO comparisons. Phase is shown E→F for "
            "comparability; F→E recordings are time-reversed. Phase 0 and S8/C7 position "
            "are reference-zero by construction."
        ),
        ha="center",
        va="center",
        fontsize=7.2,
        color="#627D98",
    )
    figure.subplots_adjust(left=0.12, right=0.88, top=0.79, bottom=0.20, wspace=0.10, hspace=0.30)


def draw_spatial_profile_icc_figure(
    figure: Any,
    observations: Sequence[SpatialProfileICCObservation],
) -> None:
    """Draw assumption-limited supplementary ICC(A,1) profile estimates."""

    from matplotlib.lines import Line2D

    figure.clear()
    axes = np.atleast_1d(figure.subplots(1, 2, sharey=True))
    metric_specs = (
        (
            "endpoint_local_tangent_change_profile",
            "Endpoint local-tangent-change profile",
        ),
        (
            "endpoint_displacement_magnitude_profile",
            "Endpoint displacement-magnitude profile",
        ),
    )
    series_order = tuple(
        series
        for series in ("E1", "E2", "E3")
        if any(observation.series == series for observation in observations)
    )
    series_order += tuple(
        sorted({observation.series for observation in observations}.difference(series_order))
    )
    movement_style = {
        FLEXION_PANEL: ("#2563EB", "o", -0.12, "flexion · E→F"),
        EXTENSION_PANEL: ("#D97706", "D", 0.12, "extension · F→E"),
    }
    interval_values = [
        bound
        for observation in observations
        if observation.computation is not None
        for bound in (
            observation.computation.ci95_lower,
            observation.computation.ci95_upper,
        )
        if np.isfinite(bound)
    ]
    lower_limit = min(-0.10, min(interval_values, default=0.0) - 0.05)
    upper_limit = max(1.05, max(interval_values, default=1.0) + 0.03)

    for axis_index, (axis, (metric, title)) in enumerate(
        zip(axes, metric_specs, strict=True)
    ):
        for series_index, series in enumerate(series_order):
            for movement in (FLEXION_PANEL, EXTENSION_PANEL):
                selected = next(
                    (
                        observation
                        for observation in observations
                        if observation.metric == metric
                        and observation.series == series
                        and observation.movement == movement
                    ),
                    None,
                )
                if selected is None:
                    continue
                color, marker, offset, _label = movement_style[movement]
                if selected.computation is None:
                    axis.text(series_index + offset, 0, "Undefined", rotation=90,
                              fontsize=6, ha="center", va="bottom")
                    continue
                estimate = selected.computation.estimate
                lower = selected.computation.ci95_lower
                upper = selected.computation.ci95_upper
                axis.errorbar(
                    series_index + offset,
                    estimate,
                    yerr=np.asarray([[estimate - lower], [upper - estimate]]),
                    fmt=marker,
                    markersize=6.2,
                    markerfacecolor=color,
                    markeredgecolor="white",
                    markeredgewidth=0.7,
                    ecolor=color,
                    elinewidth=1.2,
                    capsize=3.0,
                    zorder=4,
                )
                axis.annotate(
                    f"k={selected.computation.occasion_count}",
                    (series_index + offset, estimate),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.3,
                    color="#627D98",
                )
        axis.axhline(0.0, color="#94A3B8", linewidth=0.9)
        axis.axhline(1.0, color="#94A3B8", linewidth=0.8, linestyle="--")
        axis.set_xticks(np.arange(len(series_order), dtype=float))
        axis.set_xticklabels(series_order)
        axis.set_title(title, fontsize=9.2, color="#102A43")
        axis.set_xlabel(
            "Experiment series · same participant/session",
            fontsize=8,
            color="#627D98",
        )
        if axis_index == 0:
            axis.set_ylabel("Spatial-profile ICC(A,1)", fontsize=8, color="#627D98")
        axis.set_xlim(-0.5, max(len(series_order) - 0.5, 0.5))
        axis.set_ylim(lower_limit, upper_limit)
        axis.grid(axis="y", alpha=0.20)
        axis.tick_params(axis="both", labelsize=8, colors="#627D98")
        for spine in axis.spines.values():
            spine.set_color("#D9E2EC")

    handles = [
        Line2D(
            [0],
            [0],
            marker=style[1],
            linestyle="none",
            markerfacecolor=style[0],
            markeredgecolor="white",
            label=style[3],
        )
        for style in movement_style.values()
    ]
    handles.append(
        Line2D([0], [0], color="#64748B", linewidth=1.2, marker="|", label="95% F interval")
    )
    analysis_legend(figure,
        handles=handles,
        frameon=False,
        fontsize=7.2,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
    )
    figure.suptitle(
        "Supplementary within-block spatial-profile ICC(A,1) · exploratory · not accuracy",
        fontsize=11,
        color="#102A43",
        fontweight="semibold",
    )
    from .services.figure_presentation import add_figure_footnote

    add_figure_footnote(
        figure, 0.50,
        0.185,
        (
            "Targets = seven non-anchored locations S7/C6–S1/C0; occasions = trials within "
            "one series/direction (k = trials).\nTwo-way random-effects, absolute agreement, "
            "single measurement; 95% parametric F interval."
        ),
        ha="center",
        va="center",
        fontsize=7.0,
        color="#627D98",
    )
    add_figure_footnote(
        figure, 0.50,
        0.125,
        (
            "Sensor targets are spatially dependent, so intervals are assumption-limited.\n"
            "This measures spatial-profile preservation only—not participant-level, per-sensor, "
            "population, anatomical, or accuracy reliability."
        ),
        ha="center",
        va="center",
        fontsize=7.0,
        color="#627D98",
    )
    figure.subplots_adjust(left=0.085, right=0.99, top=0.73, bottom=0.32, wspace=0.12)


def _deterministic_offsets(count: int) -> np.ndarray:
    if count <= 1:
        return np.zeros(max(count, 0), dtype=float)
    return np.linspace(-0.13, 0.13, count, dtype=float)


def _shared_trajectory_limits(
    trajectories: Sequence[TrialEndpointTrajectory],
) -> tuple[tuple[float, float], tuple[float, float]]:
    points = [
        positions
        for trajectory in trajectories
        for positions in (trajectory.start_positions_mm, trajectory.end_positions_mm)
    ]
    if not points:
        return (-10.0, 10.0), (-5.0, 175.0)
    stack = np.concatenate(points, axis=0)
    x_min = min(0.0, float(np.min(stack[:, 0])))
    x_max = max(0.0, float(np.max(stack[:, 0])))
    y_min = min(0.0, float(np.min(stack[:, 1])))
    y_max = max(0.0, float(np.max(stack[:, 1])))
    margin = 0.06 * max(x_max - x_min, y_max - y_min, 1.0)
    return (x_min - margin, x_max + margin), (y_min - margin, y_max + margin)


def _shared_endpoint_limits(
    observations: Sequence[EndpointObservation],
) -> tuple[float, float]:
    values = [observation.endpoint_deg for observation in observations]
    if not values:
        return -1.0, 1.0
    lower = min(0.0, min(values))
    upper = max(0.0, max(values))
    span = max(upper - lower, 1.0)
    margin = 0.08 * span
    return lower - margin, upper + margin


def _shared_sensor_displacement_limits(
    observations: Sequence[SensorDisplacementObservation],
) -> tuple[float, float]:
    values = [observation.displacement_mm for observation in observations]
    if not values:
        return -0.1, 1.0
    upper = max(values)
    span = max(upper, 1.0)
    return -0.035 * span, upper + 0.10 * span


def _add_trajectory_overlay_legend(
    figure: Any,
    trajectories: Sequence[TrialEndpointTrajectory],
) -> None:
    from matplotlib.lines import Line2D

    present = {trajectory.series for trajectory in trajectories}
    ordered = [series for series in ("E1", "E2", "E3") if series in present]
    handles = [
        Line2D([0], [0], color=SERIES_COLORS[series], linewidth=1.4, label=series)
        for series in ordered
    ]
    handles.extend(
        (
            Line2D(
                [0],
                [0],
                color="#64748B",
                linewidth=1.1,
                linestyle="--",
                label="trial start",
            ),
            Line2D([0], [0], color="#64748B", linewidth=1.1, label="trial end"),
            Line2D(
                [0],
                [0],
                color="#475569",
                linewidth=2.2,
                linestyle="--",
                label="node-wise median start",
            ),
            Line2D(
                [0],
                [0],
                color="#0F766E",
                linewidth=2.5,
                label="node-wise median end",
            ),
        )
    )
    analysis_legend(figure,
        handles=handles,
        frameon=False,
        fontsize=7.2,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
    )


def _add_repeatability_envelope_legend(
    figure: Any,
    observations: Sequence[AngleRepeatabilityObservation],
) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    present = {observation.series for observation in observations}
    ordered = [series for series in ("E1", "E2", "E3") if series in present]
    handles = [
        Line2D(
            [0],
            [0],
            color=SERIES_COLORS[series],
            linewidth=1.0,
            alpha=0.45,
            label=f"{series} trial |Δ|",
        )
        for series in ordered
    ]
    handles.extend(
        (
            Patch(facecolor="#0F766E", alpha=0.14, edgecolor="none", label="IQR"),
            Line2D([0], [0], color="#0F766E", linewidth=2.2, label="median |Δ|"),
            Line2D(
                [0],
                [0],
                color="#D97706",
                linewidth=1.4,
                linestyle="--",
                label="95th percentile |Δ|",
            ),
        )
    )
    analysis_legend(figure,
        handles=handles,
        frameon=False,
        fontsize=7.2,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
    )


def _add_boxplot_repeatability_legend(
    figure: Any,
    observations: Sequence[AngleRepeatabilityObservation],
) -> None:
    from matplotlib.lines import Line2D

    present = {observation.series for observation in observations}
    ordered = [series for series in ("E1", "E2", "E3") if series in present]
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=SERIES_COLORS[series],
            markeredgecolor="white",
            label=series,
        )
        for series in ordered
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="#102A43",
            linewidth=1.8,
            label="median; box=IQR; whisker=1.5×IQR",
        )
    )
    analysis_legend(figure,
        handles=handles,
        frameon=False,
        fontsize=7.2,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
    )


def _add_sensor_vector_repeatability_legend(
    figure: Any,
    observations: Sequence[SensorVectorRepeatabilityObservation],
) -> None:
    from matplotlib.lines import Line2D

    present = {observation.series for observation in observations}
    ordered = [series for series in ("E1", "E2", "E3") if series in present]
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=SERIES_COLORS[series],
            markeredgecolor="white",
            label=series,
        )
        for series in ordered
    ]
    handles.append(
        Line2D(
            [0],
            [0],
            color="#102A43",
            linewidth=1.8,
            label="median; box=IQR; whisker=1.5×IQR",
        )
    )
    analysis_legend(figure,
        handles=handles,
        frameon=False,
        fontsize=7.2,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
    )


def _add_sensor_displacement_legend(
    figure: Any,
    observations: Sequence[SensorDisplacementObservation],
    *,
    columns: int,
    y: float,
    show_movement_markers: bool,
) -> None:
    from matplotlib.lines import Line2D

    present_series = {observation.series for observation in observations}
    ordered_series = [series for series in ("E1", "E2", "E3") if series in present_series]
    ordered_series.extend(sorted(present_series.difference(ordered_series)))
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=SERIES_COLORS.get(series, "#64748B"),
            markeredgecolor="white",
            label=series,
        )
        for series in ordered_series
    ]
    if show_movement_markers:
        movements = {observation.movement for observation in observations}
        if FLEXION_PANEL in movements:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="none",
                    markerfacecolor="#64748B",
                    markeredgecolor="white",
                    label="flexion trial · E→F",
                )
            )
        if EXTENSION_PANEL in movements:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="D",
                    linestyle="none",
                    markerfacecolor="#64748B",
                    markeredgecolor="white",
                    label="extension trial · F→E",
                )
            )
    handles.append(
        Line2D(
            [0],
            [0],
            color="#102A43",
            linewidth=1.8,
            label="median; box=IQR; whisker=1.5×IQR",
        )
    )
    analysis_legend(figure,
        handles=handles,
        frameon=False,
        fontsize=7.2,
        ncol=min(columns, len(handles)),
        loc="upper center",
        bbox_to_anchor=(0.5, y),
    )


def _add_endpoint_legend(
    figure: Any,
    observations: Sequence[EndpointObservation],
    *,
    columns: int,
    y: float,
    location: str,
) -> None:
    from matplotlib.lines import Line2D

    movements = {observation.movement for observation in observations}
    handles = []
    if FLEXION_PANEL in movements:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor="#0F766E",
                markeredgecolor="white",
                label="flexion trial",
            )
        )
    if EXTENSION_PANEL in movements:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="D",
                linestyle="none",
                markerfacecolor="#0F766E",
                markeredgecolor="white",
                label="extension trial",
            )
        )
    handles.append(
        Line2D(
            [0],
            [0],
            color="#102A43",
            linewidth=1.8,
            label="median; box=IQR; whisker=1.5×IQR",
        )
    )
    if any(observation.gross_direction_sign_consistent is False for observation in observations):
        handles.append(
            Line2D(
                [0],
                [0],
                marker="x",
                linestyle="none",
                markeredgecolor="#B91C1C",
                color="#B91C1C",
                label="direction-sign warning retained",
            )
        )
    analysis_legend(figure,
        handles=handles,
        frameon=False,
        fontsize=7.2,
        ncol=min(columns, len(handles)),
        loc=location,
        bbox_to_anchor=(0.5, y),
    )
