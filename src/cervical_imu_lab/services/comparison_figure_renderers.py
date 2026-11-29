"""Headless Matplotlib renderers for immutable IMU-C1 through IMU-C9 data.

Renderers consume only :mod:`comparison_figure_data` scalar tables.  They never
load a trial, run an estimator, repair missing output, or choose a preferred
branch.  An unavailable data object therefore produces an explicit unavailable
render result with no Matplotlib figure.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from cervical_imu_lab.estimation.comparison_figure_data import (
    ANCHOR_LABEL,
    ComparisonFigureData,
    ComparisonFigureId,
    FigureDataState,
)

from .methods_figure_labels import methods_figure_label

SERIES_COLORS = {"E1": "#2563EB", "E2": "#D97706", "E3": "#7C3AED"}
DIRECTION_MARKERS = {
    "extension_to_flexion": "o",
    "flexion_to_extension": "D",
}
STATE_COLORS = {
    "completed": "#15803D",
    "missing": "#D97706",
    "failed": "#B91C1C",
    "cancelled": "#64748B",
    "unavailable": "#7C3AED",
}


@dataclass(frozen=True, slots=True)
class ComparisonFigureRenderResult:
    figure_id: ComparisonFigureId
    state: FigureDataState
    message: str
    data_sha256: str
    figure: Any | None

    @property
    def rendered(self) -> bool:
        return self.figure is not None


def render_comparison_figure(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    """Render one frozen data object, or return its honest unavailable state."""

    if data.state is FigureDataState.UNAVAILABLE:
        return ComparisonFigureRenderResult(
            data.figure_id,
            data.state,
            data.message,
            data.sha256,
            None,
        )
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from .rendered_figure_cache import render_cached

    def build():
        figure = Figure(figsize=_figure_size(data.figure_id), facecolor="white")
        FigureCanvasAgg(figure)
        _DRAWERS[data.figure_id](figure, data)
        _add_footer(figure, data)
        return figure

    figure = render_cached(("comparison", data.sha256), build)
    return ComparisonFigureRenderResult(
        data.figure_id,
        data.state,
        data.message,
        data.sha256,
        figure,
    )


def _render_exact(
    data: ComparisonFigureData,
    figure_id: ComparisonFigureId,
) -> ComparisonFigureRenderResult:
    if data.figure_id is not figure_id:
        raise ValueError(f"expected {figure_id.value} data, got {data.figure_id.value}")
    return render_comparison_figure(data)


def render_imu_c1(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    return _render_exact(data, ComparisonFigureId.IMU_C1)


def render_imu_c2(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    return _render_exact(data, ComparisonFigureId.IMU_C2)


def render_imu_c3(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    return _render_exact(data, ComparisonFigureId.IMU_C3)


def render_imu_c4(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    return _render_exact(data, ComparisonFigureId.IMU_C4)


def render_imu_c5(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    return _render_exact(data, ComparisonFigureId.IMU_C5)


def render_imu_c6(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    return _render_exact(data, ComparisonFigureId.IMU_C6)


def render_imu_c7(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    return _render_exact(data, ComparisonFigureId.IMU_C7)


def render_imu_c8(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    return _render_exact(data, ComparisonFigureId.IMU_C8)


def render_imu_c9(data: ComparisonFigureData) -> ComparisonFigureRenderResult:
    return _render_exact(data, ComparisonFigureId.IMU_C9)


def _records(data: ComparisonFigureData, table: str) -> tuple[dict[str, Any], ...]:
    return data.table(table).records()


def _style_axis(axis: Any) -> None:
    axis.grid(alpha=0.18)
    axis.tick_params(axis="both", labelsize=7.2, colors="#475569")
    for spine in axis.spines.values():
        spine.set_color("#CBD5E1")


def _placeholder(axis: Any, text: str) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    axis.text(
        0.5,
        0.5,
        text,
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=8,
        color="#64748B",
    )


def draw_imu_c1(figure: Any, data: ComparisonFigureData) -> None:
    rows = _records(data, "paired_effects")
    summaries = _records(data, "comparator_summary")
    outcomes = tuple(dict.fromkeys(str(row["outcome"]) for row in rows))
    ordinary = [row for row in rows if not row["diagnostic_only"]]
    gyro = [row for row in rows if row["diagnostic_only"]]
    groups = (ordinary, gyro) if gyro else (ordinary,)
    axes = np.asarray(figure.subplots(len(groups), max(len(outcomes), 1), squeeze=False), dtype=object)
    for group_index, group in enumerate(groups):
        for column, outcome in enumerate(outcomes):
            axis = axes[group_index, column]
            selected = [row for row in group if row["outcome"] == outcome]
            configurations = tuple(dict.fromkeys(str(row["configuration_sha256"]) for row in selected))
            for y, configuration in enumerate(configurations):
                observations = [
                    row
                    for row in selected
                    if row["configuration_sha256"] == configuration and row["value"] is not None
                ]
                offsets = _deterministic_offsets(len(observations), scale=0.13)
                for offset, row in zip(offsets, observations, strict=True):
                    axis.scatter(
                        float(row["value"]),
                        y + offset,
                        s=25,
                        marker=DIRECTION_MARKERS.get(str(row["direction"]), "o"),
                        facecolor=SERIES_COLORS.get(str(row["series_id"]), "#64748B"),
                        edgecolor="white",
                        linewidth=0.6,
                        zorder=3,
                    )
                summary = next(
                    (
                        row
                        for row in summaries
                        if row["configuration_sha256"] == configuration and row["outcome"] == outcome
                    ),
                    None,
                )
                if summary is not None and summary["median"] is not None:
                    axis.plot(
                        [summary["q1"], summary["q3"]],
                        [y, y],
                        color="#0F172A",
                        linewidth=2.5,
                        zorder=4,
                    )
                    axis.scatter(summary["median"], y, marker="|", s=75, color="#0F172A", zorder=5)
            labels = []
            for configuration in configurations:
                summary = next(
                    row
                    for row in summaries
                    if row["configuration_sha256"] == configuration and row["outcome"] == outcome
                )
                labels.append(
                    f"{summary['configuration_label']}\nN={summary['completed_trials']}/{summary['planned_trials']}"
                )
            axis.set_yticks(np.arange(len(configurations), dtype=float))
            axis.set_yticklabels(labels, fontsize=6.6)
            if selected:
                axis.set_xlabel(str(selected[0]["unit"]), fontsize=7.5, color="#475569")
                axis.set_title(str(selected[0]["outcome_label"]), fontsize=8.5, color="#0F172A")
            axis.axvline(0.0, color="#94A3B8", linewidth=0.8)
            _style_axis(axis)
        if group_index == 1:
            axes[group_index, 0].set_ylabel("Diagnostic negative-control scale", fontsize=7.2)
    figure.suptitle(
        "IMU-C1 · paired processing dependence · one point per trial · not accuracy",
        fontsize=11,
        color="#0F172A",
        fontweight="semibold",
    )
    figure.subplots_adjust(left=0.17, right=0.99, top=0.87, bottom=0.12, wspace=0.35, hspace=0.55)


def draw_imu_c2(figure: Any, data: ComparisonFigureData) -> None:
    from matplotlib.ticker import MaxNLocator

    percentage = data.unit_groups[0] == "%"
    unit = "%" if percentage else "deg"
    suffix = "percent" if percentage else "deg"
    field = "relative_difference_percent" if percentage else "offline_minus_causal_deg"
    coverage_field = "percentage_valid_trials" if percentage else "valid_trials"
    traces = _records(data, "trial_phase_differences")
    summaries = _records(data, "phase_summary")
    configurations = tuple(dict.fromkeys(str(row["configuration_sha256"]) for row in traces))
    directions = ("extension_to_flexion", "flexion_to_extension")
    axes = np.asarray(figure.subplots(max(len(configurations), 1), 2, squeeze=False), dtype=object)
    for row_index, configuration in enumerate(configurations):
        label = next(
            str(row["configuration_label"]) for row in traces if row["configuration_sha256"] == configuration
        )
        for column, direction in enumerate(directions):
            axis = axes[row_index, column]
            trial_ids = tuple(
                dict.fromkeys(
                    str(row["trial_id"])
                    for row in traces
                    if row["configuration_sha256"] == configuration
                    and row["direction"] == direction
                    and row["phase_percent"] is not None
                )
            )
            for trial_id in trial_ids:
                selected = [
                    row
                    for row in traces
                    if row["configuration_sha256"] == configuration
                    and row["direction"] == direction
                    and row["trial_id"] == trial_id
                    and row["phase_percent"] is not None
                ]
                if selected:
                    axis.plot(
                        [row["phase_percent"] for row in selected],
                        [np.nan if row[field] is None else row[field] for row in selected],
                        color=SERIES_COLORS.get(str(selected[0]["series_id"]), "#64748B"),
                        alpha=0.20,
                        linewidth=0.7,
                    )
            summary = [
                row
                for row in summaries
                if row["configuration_sha256"] == configuration and row["direction"] == direction
            ]
            valid_summary = [row for row in summary if row[f"median_{suffix}"] is not None]
            if valid_summary:
                # Keep NaNs so excluded phases appear as gaps, not connecting lines.
                phase = np.asarray([row["phase_percent"] for row in summary], dtype=float)
                q1 = np.asarray([row[f"q1_{suffix}"] for row in summary], dtype=float)
                median = np.asarray([row[f"median_{suffix}"] for row in summary], dtype=float)
                q3 = np.asarray([row[f"q3_{suffix}"] for row in summary], dtype=float)
                p95 = np.asarray([row[f"p95_absolute_{suffix}"] for row in summary], dtype=float)
                axis.fill_between(phase, q1, q3, color="#0F766E", alpha=0.15)
                axis.plot(phase, median, color="#0F766E", linewidth=2.0, label="median")
                axis.plot(phase, p95, color="#D97706", linestyle="--", linewidth=1.1, label="P95 |Δ|")
            else:
                axis.text(
                    0.5,
                    0.5,
                    "Percentage N/A: no usable denominators"
                    if summary and percentage
                    else "No usable trials in this direction",
                    transform=axis.transAxes,
                    ha="center",
                    fontsize=8,
                    wrap=True,
                )
            if summary:
                coverage_phase = np.asarray([row["phase_percent"] for row in summary], dtype=float)
                coverage = np.asarray([row[coverage_field] for row in summary], dtype=float)
                coverage_axis = axis.twinx()
                coverage_axis.step(
                    coverage_phase,
                    coverage,
                    where="mid",
                    color="#94A3B8",
                    alpha=0.6,
                    linewidth=0.8,
                )
                coverage_axis.set_ylabel(
                    "valid % trials" if percentage else "valid trials", fontsize=6.5, color="#64748B"
                )
                coverage_axis.yaxis.set_major_locator(MaxNLocator(integer=True))
                coverage_axis.set_ylim(0, max(1, max(coverage)) + 0.5)
                coverage_axis.tick_params(axis="y", labelsize=6, colors="#64748B")
            axis.axhline(0.0, color="#94A3B8", linewidth=0.8)
            axis.set_title(
                f"{label}\n{'Flexion · E→F' if column == 0 else 'Extension · F→E'}",
                fontsize=8.2,
            )
            axis.set_xlabel("Normalized phase (%)", fontsize=7.2)
            axis.set_xlim(0, 100)
            if column == 0:
                axis.set_ylabel(
                    "(OfflineVQF − causal) / |causal| (%)" if percentage else "OfflineVQF − causal (deg)",
                    fontsize=7.2,
                )
            _style_axis(axis)
    figure.suptitle("IMU-C2 · phase-resolved method dependence · neither branch is truth", fontsize=11)
    figure.text(
        0.5,
        0.925,
        f"Teal: median · shading: middle 50% · dashed: P95 |difference| ({unit}) · faint: trials",
        ha="center",
        fontsize=7,
    )
    if percentage:
        from cervical_imu_lab.estimation.comparison_figure_data import C2_PERCENT_MIN_REFERENCE_ANGLE_DEG

        figure.text(
            0.5,
            0.025,
            "Trial-wise % of causal angle at the SAME phase; N/A where |causal angle| < "
            f"{C2_PERCENT_MIN_REFERENCE_ANGLE_DEG:g}°; not accuracy",
            ha="center",
            fontsize=7,
        )
    figure.subplots_adjust(left=0.09, right=0.93, top=0.87, bottom=0.12, wspace=0.35, hspace=0.48)


def draw_imu_c3(figure: Any, data: ComparisonFigureData) -> None:
    if any(table.name == "sensitivity_slice" for table in data.tables):
        from .sensitivity_views import draw_sensitivity_slice

        draw_sensitivity_slice(figure, data)
        return
    from matplotlib.patches import Rectangle

    rows = _records(data, "interaction_cells")
    video_reference = any(row.get("outcome") ==
                          "median_absolute_start_to_end_angular_disagreement_deg" for row in rows)
    absolute = any(row.get("summary_mode") == "median_absolute" for row in rows)
    nonnegative = video_reference or absolute
    value_key = "summary_value" if any("summary_value" in row for row in rows) else "median_paired_change"
    summary_label = "Median absolute paired change" if absolute else "Signed median paired change"
    directions = tuple(dict.fromkeys(str(row["direction"]) for row in rows))
    tau_values = sorted({float(row["tau_acc_s"]) for row in rows})
    lambdas = sorted({float(row["spatial_lambda"]) for row in rows})
    hubers = sorted({float(row["huber_threshold_deg"]) for row in rows})
    tau_applicable = all(row["orientation_branch"] in {"causal_vqf_6d", "offline_vqf_6d"} for row in rows)
    axes = np.asarray(
        figure.subplots(max(len(directions), 1), max(len(tau_values), 1), squeeze=False),
        dtype=object,
    )
    values = [float(row[value_key]) for row in rows if row[value_key] is not None]
    bound = max((abs(value) for value in values), default=1.0) or 1.0
    images = []
    for row_index, direction in enumerate(directions):
        for column, tau in enumerate(tau_values):
            axis = axes[row_index, column]
            matrix = np.full((len(hubers), len(lambdas)), np.nan)
            records: dict[tuple[float, float], Mapping[str, Any]] = {}
            for item in rows:
                if item["direction"] == direction and float(item["tau_acc_s"]) == tau:
                    key = (float(item["spatial_lambda"]), float(item["huber_threshold_deg"]))
                    records[key] = item
                    if item[value_key] is not None:
                        matrix[hubers.index(key[1]), lambdas.index(key[0])] = float(
                            item[value_key]
                        )
            trial_counts = {
                (item["completed_trials"], item["planned_trials"])
                for item in records.values()
            }
            common_count = next(iter(trial_counts)) if len(trial_counts) == 1 else None
            count_title = (
                f"n={common_count[0]}/{common_count[1]}" if common_count is not None
                else "n varies by cell" if trial_counts else "n unavailable"
            )
            masked = np.ma.masked_invalid(matrix)
            image = axis.imshow(
                masked,
                origin="lower",
                aspect="auto",
                # User-selected palette swap; video closeness keeps its own palette.
                cmap="coolwarm" if absolute and not video_reference else "viridis",
                vmin=0 if nonnegative else -bound,
                vmax=bound,
            )
            images.append(image)
            for y, huber in enumerate(hubers):
                for x, spatial_lambda in enumerate(lambdas):
                    record = records.get((spatial_lambda, huber))
                    if record is None:
                        continue
                    value = record[value_key]
                    angular = record["unit"] == "deg"
                    if value is None:
                        label = "N/A"
                    else:
                        rounded = round(float(value), 2)
                        rounded = 0.0 if rounded == 0.0 else rounded
                        label = ((f"{rounded:.2f}°" if nonnegative else f"{rounded:+.2f}°")
                                 if angular else f"{rounded:.2f} mm")
                    if angular and not video_reference:
                        percentage = record.get("summary_percent", record.get("median_relative_change_percent"))
                        if percentage is None:
                            label += "\nN/A %"
                        else:
                            rounded = round(float(percentage), 1)
                            rounded = 0.0 if rounded == 0.0 else rounded
                            label += f"\n({rounded:.1f}%)" if absolute else f"\n({rounded:+.1f}%)"
                    if common_count is None:
                        label += f"\nn={record['completed_trials']}/{record['planned_trials']}"
                    if (angular and not video_reference
                            and record.get("percentage_valid_trials", 0) != record["completed_trials"]):
                        label += (
                            f"\n% n={record.get('percentage_valid_trials', 0)}/{record['planned_trials']}"
                        )
                    axis.text(
                        x,
                        y,
                        label,
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        color="#0F172A",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 2},
                        zorder=5,
                    )
                    if record["huber_structurally_inactive"]:
                        axis.add_patch(
                            Rectangle(
                                (x - 0.5, y - 0.5),
                                1,
                                1,
                                fill=False,
                                hatch="///",
                                edgecolor="#475569",
                                linewidth=0.6,
                            )
                        )
                    if record["locked_nominal_cell"]:
                        axis.add_patch(
                            Rectangle(
                                (x - 0.48, y - 0.48),
                                0.96,
                                0.96,
                                fill=False,
                                edgecolor="#0F172A",
                                linewidth=2.0,
                            )
                        )
            axis.set_xticks(np.arange(len(lambdas)))
            axis.set_xticklabels([f"{value:g}" for value in lambdas])
            axis.set_yticks(np.arange(len(hubers)))
            axis.set_yticklabels([f"{value:g}" for value in hubers])
            axis.set_xlabel("Spatial λ", fontsize=7.2)
            if column == 0:
                axis.set_ylabel("Huber threshold (deg)", fontsize=7.2)
            axis.set_title(
                f"{'Flexion' if direction == 'extension_to_flexion' else 'Extension'} {count_title} · "
                + (f"tauAcc={tau:g} s" if tau_applicable else "tauAcc not applicable"),
                fontsize=8,
            )
            axis.tick_params(labelsize=7)
    # Reserve a dedicated colour-bar axis: later layout changes must not move
    # the third heatmap underneath a colour bar positioned by Figure.colorbar.
    figure.subplots_adjust(left=0.07, right=0.85, top=0.84, bottom=0.14, wspace=0.22, hspace=0.40)
    if images:
        colorbar_axis = figure.add_axes((0.90, 0.20, 0.015, 0.58))
        colorbar = figure.colorbar(images[0], cax=colorbar_axis)
        colorbar.set_label(("Median absolute video disagreement (deg)" if video_reference else
                            f"{summary_label} ({data.unit_groups[0]})"), fontsize=7.2)
    figure.suptitle(
        methods_figure_label("IMU-C3", "Parameter interaction map" + (
            " · " + summary_label.lower() if not video_reference else " · absolute video disagreement")),
        fontsize=10.5,
    )
    angular = data.unit_groups[0] == "deg"
    threshold = rows[0].get("percentage_min_reference_change_deg", 1.0) if rows else 1.0
    figure.text(
        0.5,
        0.915,
        "Cells: absolute video disagreement (deg) · Titles: n=usable/planned trials "
        "(cell counts if varying)\nHatched λ=0: inactive Huber"
        if video_reference else (
            ("Cells: absolute degree difference · median absolute trial-wise % · " if absolute else
             "Cells: signed degree difference · median trial-wise % · ")
            + "Titles: n=usable/planned trials (cell counts if varying)\nHatched λ=0: inactive Huber; "
            f"% N/A if |reference change| < {threshold:g}°"
        )
        if angular
        else ("Cells: spatial RMS difference (mm) · Titles: n=usable/planned trials "
              "(cell counts if varying)\nPercentage not applicable"),
        ha="center",
        fontsize=7.4,
        color="#475569",
    )


def draw_imu_c4(figure: Any, data: ComparisonFigureData) -> None:
    rows = _records(data, "trial_envelopes")
    directions = ("extension_to_flexion", "flexion_to_extension")
    axes = np.asarray(figure.subplots(1, 2, squeeze=False), dtype=object).ravel()
    for axis, direction in zip(axes, directions, strict=True):
        selected = [row for row in rows if row["direction"] == direction]
        for index, row in enumerate(selected):
            if row["minimum_deg"] is None or row["maximum_deg"] is None:
                continue
            axis.plot(
                [index, index],
                [row["minimum_deg"], row["maximum_deg"]],
                color=SERIES_COLORS.get(str(row["series_id"]), "#64748B"),
                linewidth=2.0,
                alpha=0.75,
            )
            axis.scatter(index, row["nominal_endpoint_change_deg"], color="#0F172A", s=25, zorder=3)
        axis.set_xticks(np.arange(len(selected), dtype=float))
        axis.set_xticklabels([str(row["trial_id"]) for row in selected], rotation=60, ha="right")
        axis.set_title("Flexion · E→F" if direction == directions[0] else "Extension · F→E")
        axis.set_ylabel("Endpoint external-angle change (deg)")
        _style_axis(axis)
    from matplotlib.lines import Line2D

    figure.suptitle(methods_figure_label("IMU-C4"), fontsize=11)
    figure.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color="#0F172A",
                   label="Dot = nominal configuration"),
            Line2D([], [], linewidth=2, color="#64748B",
                   label="Line = min–max across tested configurations"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False, fontsize=8,
    )
    figure.subplots_adjust(left=0.08, right=0.99, top=0.82, bottom=0.22, wspace=0.18)


def draw_imu_c5(figure: Any, data: ComparisonFigureData) -> None:
    rows = _records(data, "sensor_phase_summary")
    configurations = tuple(dict.fromkeys(str(row["configuration_sha256"]) for row in rows))
    directions = ("extension_to_flexion", "flexion_to_extension")
    axes = np.asarray(figure.subplots(max(len(configurations), 1), 4, squeeze=False), dtype=object)
    orientation_images: list[Any] = []
    spatial_images: list[Any] = []
    orientation_values = [
        abs(float(row["median_functional_orientation_difference_deg"]))
        for row in rows
        if row["median_functional_orientation_difference_deg"] is not None
    ]
    spatial_values = [
        float(row["median_sensing_centre_vector_difference_mm"])
        for row in rows
        if row["median_sensing_centre_vector_difference_mm"] is not None
    ]
    orientation_bound = max(orientation_values, default=1.0)
    spatial_bound = max(spatial_values, default=1.0)
    for row_index, configuration in enumerate(configurations):
        config_rows = [row for row in rows if row["configuration_sha256"] == configuration]
        label = str(config_rows[0]["configuration_label"])
        sensors = tuple(dict.fromkeys(str(row["sensor_id"]) for row in config_rows))
        phases = sorted({float(row["phase_percent"]) for row in config_rows})
        for direction_index, direction in enumerate(directions):
            for metric_index, (field, cmap, bound) in enumerate(
                (
                    ("median_functional_orientation_difference_deg", "coolwarm", orientation_bound),
                    ("median_sensing_centre_vector_difference_mm", "viridis", spatial_bound),
                )
            ):
                column = metric_index * 2 + direction_index
                axis = axes[row_index, column]
                matrix = np.full((len(sensors), len(phases)), np.nan)
                for item in config_rows:
                    if item["direction"] != direction or item[field] is None:
                        continue
                    y = sensors.index(str(item["sensor_id"]))
                    x = phases.index(float(item["phase_percent"]))
                    matrix[y, x] = float(item[field])
                image = axis.imshow(
                    np.ma.masked_invalid(matrix),
                    origin="lower",
                    aspect="auto",
                    cmap=cmap,
                    vmin=-bound if metric_index == 0 else 0.0,
                    vmax=bound,
                    extent=(min(phases, default=0), max(phases, default=100), -0.5, len(sensors) - 0.5),
                )
                (orientation_images if metric_index == 0 else spatial_images).append(image)
                axis.set_yticks(np.arange(len(sensors), dtype=float))
                axis.set_yticklabels(
                    [f"{sensor} · {ANCHOR_LABEL} anchor" if sensor == "S8" else sensor for sensor in sensors]
                )
                axis.tick_params(axis="y", labelleft=column in {0, 2})
                axis.set_xlabel("Phase (%)", fontsize=7)
                unit = "orientation Δ (deg)" if metric_index == 0 else "position-vector Δ (mm)"
                movement = "flexion" if direction_index == 0 else "extension"
                axis.set_title(f"{label}\n{movement} · {unit}", fontsize=7.5)
                axis.tick_params(labelsize=6.5)
    if orientation_images:
        bar = figure.colorbar(orientation_images[0], ax=axes[:, :2].ravel().tolist(), shrink=0.62)
        bar.set_label("Median functional-orientation difference (deg)", fontsize=7)
    if spatial_images:
        bar = figure.colorbar(spatial_images[0], ax=axes[:, 2:].ravel().tolist(), shrink=0.62)
        bar.set_label("Median sensing-centre vector difference (mm)", fontsize=7)
    figure.suptitle(
        "IMU-C5 · sensor-by-phase algorithm dependence · S8 spatial anchor excluded",
        fontsize=10.5,
    )
    figure.subplots_adjust(left=0.11, right=0.91, top=0.86, bottom=0.12, wspace=0.20, hspace=0.45)


def draw_imu_c6(figure: Any, data: ComparisonFigureData) -> None:
    traces = _records(data, "elapsed_drift")
    endpoints = _records(data, "endpoint_divergence")
    configurations = tuple(dict.fromkeys(str(row["configuration_sha256"]) for row in endpoints))
    axes = np.asarray(figure.subplots(max(len(configurations), 1), 2, squeeze=False), dtype=object)
    for row_index, configuration in enumerate(configurations):
        left, right = axes[row_index]
        config_traces = [row for row in traces if row["configuration_sha256"] == configuration]
        trial_ids = tuple(dict.fromkeys(str(row["trial_id"]) for row in config_traces))
        for trial_id in trial_ids:
            selected = [
                row
                for row in config_traces
                if row["trial_id"] == trial_id and row["gyro_minus_primary_deg"] is not None
            ]
            if selected:
                left.plot(
                    [row["elapsed_time_s"] for row in selected],
                    [row["gyro_minus_primary_deg"] for row in selected],
                    color=SERIES_COLORS.get(str(selected[0]["series_id"]), "#64748B"),
                    alpha=0.35,
                    linewidth=0.9,
                )
        selected_endpoints = [
            row
            for row in endpoints
            if row["configuration_sha256"] == configuration and row["endpoint_divergence_deg"] is not None
        ]
        for index, row in enumerate(selected_endpoints):
            right.scatter(
                index,
                row["endpoint_divergence_deg"],
                marker=DIRECTION_MARKERS.get(str(row["direction"]), "o"),
                color=SERIES_COLORS.get(str(row["series_id"]), "#64748B"),
                s=28,
            )
        right.set_xticks(np.arange(len(selected_endpoints), dtype=float))
        right.set_xticklabels([str(row["trial_id"]) for row in selected_endpoints], rotation=60, ha="right")
        label = str(endpoints[0]["configuration_label"]) if endpoints else "Gyro-only"
        left.set_title(f"{label} · elapsed drift", fontsize=8.5)
        right.set_title("Trial endpoint divergence", fontsize=8.5)
        left.set_xlabel("Elapsed time (s)")
        left.set_ylabel("Gyro-only − primary (deg)")
        right.set_ylabel("Endpoint divergence (deg)")
        left.axhline(0.0, color="#94A3B8", linewidth=0.8)
        right.axhline(0.0, color="#94A3B8", linewidth=0.8)
        _style_axis(left)
        _style_axis(right)
    figure.suptitle("IMU-C6 · gyro-only negative-control drift · never a preferred estimator", fontsize=11)
    figure.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.20, wspace=0.22, hspace=0.45)


def draw_imu_c7(figure: Any, data: ComparisonFigureData) -> None:
    diagnostics = _records(data, "bias_rest_diagnostics")
    paired = _records(data, "paired_output_change")
    axes = np.asarray(figure.subplots(2, 2, squeeze=False), dtype=object).ravel()
    metrics = (
        ("median_bias_magnitude_deg_s", "Bias magnitude (deg/s)"),
        ("median_bias_uncertainty_deg_s", "Bias uncertainty (deg/s)"),
        ("rest_coverage_percent", "Rest-detection coverage (%)"),
    )
    policies = tuple(dict.fromkeys(str(row["configuration_label"]) for row in diagnostics))
    for axis, (field, label) in zip(axes[:3], metrics, strict=True):
        for x, policy in enumerate(policies):
            selected = [
                row for row in diagnostics if row["configuration_label"] == policy and row[field] is not None
            ]
            offsets = _deterministic_offsets(len(selected), scale=0.17)
            for offset, row in zip(offsets, selected, strict=True):
                axis.scatter(
                    x + offset,
                    row[field],
                    color=SERIES_COLORS.get(str(row["series_id"]), "#64748B"),
                    s=18,
                    alpha=0.75,
                )
        axis.set_xticks(np.arange(len(policies), dtype=float))
        axis.set_xticklabels(policies, rotation=20, ha="right")
        axis.set_ylabel(label)
        _style_axis(axis)
    endpoint_axis = axes[3]
    valid = [row for row in paired if row["endpoint_external_angle_difference_deg"] is not None]
    for index, row in enumerate(valid):
        endpoint_axis.scatter(
            index,
            row["endpoint_external_angle_difference_deg"],
            marker=DIRECTION_MARKERS.get(str(row["direction"]), "o"),
            color=SERIES_COLORS.get(str(row["series_id"]), "#64748B"),
            s=25,
        )
    endpoint_axis.set_xticks(np.arange(len(valid), dtype=float))
    endpoint_axis.set_xticklabels([str(row["trial_id"]) for row in valid], rotation=60, ha="right")
    endpoint_axis.set_ylabel("Paired endpoint output change (deg)")
    endpoint_axis.axhline(0.0, color="#94A3B8", linewidth=0.8)
    _style_axis(endpoint_axis)
    figure.suptitle("IMU-C7 · OfflineVQF bias-policy and rest diagnostics · not superiority", fontsize=11)
    figure.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.22, wspace=0.23, hspace=0.52)


def draw_imu_c8(figure: Any, data: ComparisonFigureData) -> None:
    rows = _records(data, "attempt_coverage")
    denominators = _records(data, "completion_denominators")
    trials = tuple(dict.fromkeys(str(row["trial_id"]) for row in rows))
    configurations = tuple(dict.fromkeys(str(row["configuration_sha256"]) for row in rows))
    state_order = ("completed", "missing", "failed", "cancelled", "unavailable")
    matrix = np.full((len(trials), len(configurations)), np.nan)
    for row in rows:
        state = str(row["figure_state"])
        matrix[trials.index(str(row["trial_id"])), configurations.index(str(row["configuration_sha256"]))] = (
            state_order.index(state) if state in state_order else state_order.index("unavailable")
        )
    axis = figure.subplots()
    from matplotlib.colors import ListedColormap

    cmap = ListedColormap([STATE_COLORS[item] for item in state_order])
    axis.imshow(matrix, origin="upper", aspect="auto", cmap=cmap, vmin=-0.5, vmax=4.5)
    axis.set_yticks(np.arange(len(trials), dtype=float))
    axis.set_yticklabels(trials)
    labels = []
    for configuration in configurations:
        row = next(item for item in denominators if item["configuration_sha256"] == configuration)
        labels.append(f"{row['configuration_label']}\n{row['completed_attempts']}/{row['planned_attempts']}")
    axis.set_xticks(np.arange(len(configurations), dtype=float))
    axis.set_xticklabels(labels, rotation=60, ha="right")
    axis.set_xlabel("Branch/configuration · directly observed completion denominator")
    axis.set_ylabel("Recorded trial")
    axis.tick_params(labelsize=6.5)
    from matplotlib.patches import Patch

    figure.legend(
        handles=[Patch(facecolor=STATE_COLORS[state], label=state) for state in state_order],
        frameon=False,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        fontsize=7,
    )
    figure.suptitle(
        methods_figure_label("IMU-C8", "Completion and failure matrix · no success-only denominator"),
        fontsize=11,
    )
    figure.subplots_adjust(left=0.08, right=0.99, top=0.80, bottom=0.32)


def draw_imu_c9(figure: Any, data: ComparisonFigureData) -> None:
    from matplotlib import colormaps

    outcomes = _records(data, "trial_specification_outcomes")
    choices = _records(data, "configuration_choices")
    orders = [int(row["specification_order"]) for row in choices]
    # Failed attempts may omit direction. Recover it only from another retained
    # outcome for the same trial; wholly unclassified trials stay explicit.
    trial_directions = {}
    for row in outcomes:
        if row["direction"]:
            trial_directions.setdefault(str(row["trial_id"]), set()).add(str(row["direction"]))

    grouped = {}
    for row in outcomes:
        known = trial_directions.get(str(row["trial_id"]), set())
        direction = row["direction"] or (next(iter(known)) if len(known) == 1 else "unavailable")
        grouped.setdefault(str(direction), []).append(row)
    direction_names = {
        "extension_to_flexion": "Flexion · E→F",
        "flexion_to_extension": "Extension · F→E",
        "unavailable": "Direction unavailable",
    }
    directions = [key for key in direction_names if key in grouped]
    directions.extend(key for key in grouped if key not in direction_names)
    figure.set_size_inches(14.0, 3.0 + 2.5 * max(len(directions), 1))
    grid = figure.add_gridspec(len(directions) + 1, 1,
                              height_ratios=[1.0] * len(directions) + [0.65], hspace=0.42)
    top = None
    trial_ids = tuple(dict.fromkeys(str(row["trial_id"]) for row in outcomes))
    trial_colors = {trial: colormaps["tab20"](index % 20) for index, trial in enumerate(trial_ids)}
    for index, direction in enumerate(directions):
        axis = figure.add_subplot(grid[index, 0], sharex=top)
        top = top or axis
        rows = grouped[direction]
        trials = tuple(dict.fromkeys(str(row["trial_id"]) for row in rows))
        for trial in trials:
            valid = [row for row in rows if str(row["trial_id"]) == trial
                     and row["endpoint_external_angle_change_deg"] is not None]
            axis.scatter(
                [row["specification_order"] for row in valid],
                [row["endpoint_external_angle_change_deg"] for row in valid],
                color=trial_colors[trial], marker=DIRECTION_MARKERS.get(direction, "o"),
                s=18, alpha=0.65, label=trial,
            )
        medians = []
        incomplete = []
        for order in orders:
            cells = [row for row in rows if row["specification_order"] == order]
            values = [row["endpoint_external_angle_change_deg"] for row in cells
                      if row["endpoint_external_angle_change_deg"] is not None]
            medians.append(float(np.median(values)) if values else np.nan)
            if len(values) < len(trials):
                incomplete.append(order)
        # NaN entries break the line; absent configurations are never bridged or imputed.
        axis.plot(orders, medians, color="#0F172A", linewidth=1.5, marker="o", markersize=3,
                  label="Median (this direction)")
        if incomplete:
            axis.scatter(incomplete, [0.035] * len(incomplete), transform=axis.get_xaxis_transform(),
                         marker="x", color="#B91C1C", s=28, label="Incomplete configuration", zorder=4)
        if not np.isfinite(medians).any():
            axis.text(0.5, 0.5, "No available trial outcomes", transform=axis.transAxes, ha="center")
            axis.set_yticks([])
        axis.set_title(direction_names.get(direction, direction))
        axis.set_ylabel("Endpoint angle change (deg)")
        axis.tick_params(axis="x", labelbottom=False)
        axis.legend(loc="upper left", bbox_to_anchor=(1.005, 1), frameon=False, fontsize=7,
                    ncol=2 if len(trials) > 8 else 1, title="Individual trials / summary", title_fontsize=7)
        _style_axis(axis)

    bottom = figure.add_subplot(grid[-1, 0], sharex=top)
    factor_fields = ("tau_acc_s", "spatial_lambda", "huber_threshold_deg")
    factor_labels = ("τAcc (s)", "Spatial smoothing λ", "Huber threshold (°)")
    matrix = np.zeros((len(factor_fields), len(choices)), dtype=float)
    for y, field in enumerate(factor_fields):
        values = tuple(sorted({float(row[field]) for row in choices}))
        for x, row in enumerate(choices):
            matrix[y, x] = values.index(float(row[field])) / max(len(values) - 1, 1)
    bottom.imshow(matrix, origin="upper", aspect="auto", interpolation="nearest", cmap="Blues",
                  vmin=0, vmax=2, extent=(orders[0] - 0.5, orders[-1] + 0.5, 2.5, -0.5))
    bottom.set_yticks(np.arange(len(factor_fields), dtype=float))
    bottom.set_yticklabels(factor_labels)
    bottom.set_xticks(orders)
    bottom.set_xticklabels(["Ref" if order == 0 else f"P{order:02d}" for order in orders],
                          rotation=60, ha="right")
    bottom.set_xlabel("Parameter configuration · Ref = reference; P01… follow saved order")
    bottom.tick_params(labelsize=7)
    for y, field in enumerate(factor_fields):
        for order, row in zip(orders, choices, strict=True):
            bottom.text(order, y, f"{float(row[field]):g}", ha="center", va="center", fontsize=6.5,
                        color="#0F172A")
    figure.suptitle(methods_figure_label("IMU-C9"), fontsize=12)
    figure.text(
        0.12, 0.945,
        "Medians use available trials within each direction; × marks incomplete configurations.",
        fontsize=8, color="#475569",
    )
    figure.subplots_adjust(left=0.12, right=0.78, top=0.89, bottom=0.14)


def _deterministic_offsets(count: int, *, scale: float) -> np.ndarray:
    if count <= 1:
        return np.zeros(max(count, 0), dtype=float)
    return np.linspace(-scale, scale, count, dtype=float)


def _add_footer(figure: Any, data: ComparisonFigureData) -> None:
    from .figure_presentation import figure_metadata_enabled

    if not figure_metadata_enabled():
        return
    from cervical_imu_lab.video.draft_predictions import LABEL

    if LABEL in data.notes:
        figure.text(.5, .98, LABEL, ha="center", va="top", color="#b45309", fontsize=10)
    figure.text(
        0.005,
        0.008,
        (
            f"{data.provenance.run_id} · manifest {data.provenance.manifest_sha256[:12]} · "
            f"data {data.sha256[:12]} · configuration dependence, not accuracy"
        ),
        ha="left",
        va="bottom",
        fontsize=5.8,
        color="#64748B",
    )


def _figure_size(figure_id: ComparisonFigureId) -> tuple[float, float]:
    return {
        ComparisonFigureId.IMU_C1: (14.0, 7.2),
        ComparisonFigureId.IMU_C2: (11.5, 7.5),
        ComparisonFigureId.IMU_C3: (12.0, 7.0),
        ComparisonFigureId.IMU_C4: (11.0, 5.5),
        ComparisonFigureId.IMU_C5: (15.0, 8.5),
        ComparisonFigureId.IMU_C6: (11.0, 6.8),
        ComparisonFigureId.IMU_C7: (11.0, 7.0),
        ComparisonFigureId.IMU_C8: (13.0, 7.0),
        ComparisonFigureId.IMU_C9: (14.0, 8.5),
    }[figure_id]


_DRAWERS: dict[ComparisonFigureId, Callable[[Any, ComparisonFigureData], None]] = {
    ComparisonFigureId.IMU_C1: draw_imu_c1,
    ComparisonFigureId.IMU_C2: draw_imu_c2,
    ComparisonFigureId.IMU_C3: draw_imu_c3,
    ComparisonFigureId.IMU_C4: draw_imu_c4,
    ComparisonFigureId.IMU_C5: draw_imu_c5,
    ComparisonFigureId.IMU_C6: draw_imu_c6,
    ComparisonFigureId.IMU_C7: draw_imu_c7,
    ComparisonFigureId.IMU_C8: draw_imu_c8,
    ComparisonFigureId.IMU_C9: draw_imu_c9,
}


__all__ = [
    "ComparisonFigureRenderResult",
    "draw_imu_c1",
    "draw_imu_c2",
    "draw_imu_c3",
    "draw_imu_c4",
    "draw_imu_c5",
    "draw_imu_c6",
    "draw_imu_c7",
    "draw_imu_c8",
    "draw_imu_c9",
    "render_comparison_figure",
    "render_imu_c1",
    "render_imu_c2",
    "render_imu_c3",
    "render_imu_c4",
    "render_imu_c5",
    "render_imu_c6",
    "render_imu_c7",
    "render_imu_c8",
    "render_imu_c9",
]
