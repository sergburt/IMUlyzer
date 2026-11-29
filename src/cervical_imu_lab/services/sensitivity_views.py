"""Read-only conditional slices of an executed C3 grid, never new estimation."""

import math
from dataclasses import asdict, dataclass, replace
from enum import StrEnum

from cervical_imu_lab.estimation.comparison_figure_data import FigureTable


class SensitivitySummary(StrEnum):
    ABSOLUTE = "median_absolute"
    SIGNED = "median_signed"

    @property
    def label(self):
        return "Median absolute paired change" if self is self.ABSOLUTE else "Signed median paired change"


def apply_sensitivity_summary(data, mode=None):
    """Summarize original paired trials, not the absolute value of a median.

    None preserves historical figure specifications byte-for-byte. Neither raw
    trials, their signed summaries, nor availability/percentage denominators change.
    """
    if mode is None:
        return data
    mode = SensitivitySummary(mode)
    if data.figure_id.value != "IMU-C3":
        raise ValueError("Sensitivity summary requires the parameter interaction grid")
    if not any(table.name == "interaction_cells" for table in data.tables):
        return data
    cells = data.table("interaction_cells")
    rows = cells.records()
    if any(row["outcome"] == "median_absolute_start_to_end_angular_disagreement_deg" for row in rows):
        raise ValueError("Video disagreement already has its own absolute estimand")
    import numpy as np

    groups = {}
    for row in data.table("paired_trial_changes").records():
        key = (row["configuration_sha256"], row["direction"], row["unit"])
        groups.setdefault(key, []).append(row)
    extra_columns = (
        "summary_mode",
        "median_absolute_paired_change",
        "median_absolute_relative_change_percent",
        "summary_value",
        "summary_percent",
    )
    updated = []
    for row, original in zip(rows, cells.rows, strict=True):
        paired = groups.get((row["configuration_sha256"], row["direction"], row["unit"]), ())
        changes = [abs(p["paired_change"]) for p in paired if p["paired_change"] is not None]
        percentages = [
            abs(p["relative_change_percent"]) for p in paired if p["relative_change_percent"] is not None
        ]
        absolute = float(np.median(changes)) if changes else None
        absolute_percent = float(np.median(percentages)) if percentages else None
        selected = absolute if mode is SensitivitySummary.ABSOLUTE else row["median_paired_change"]
        selected_percent = (
            absolute_percent if mode is SensitivitySummary.ABSOLUTE else row["median_relative_change_percent"]
        )
        updated.append((*original, mode.value, absolute, absolute_percent, selected, selected_percent))
    table = replace(
        cells,
        columns=(*cells.columns, *extra_columns),
        rows=tuple(updated),
        units=(*cells.units, None, data.unit_groups[0], "%", data.unit_groups[0], "%"),
    )
    return replace(
        data,
        title=f"Parameter interaction map · {mode.label.lower()}",
        message=(f"{mode.label} from the locked nominal result; configuration dependence, not accuracy"),
        tables=tuple(table if item.name == cells.name else item for item in data.tables),
        notes=(
            *data.notes,
            f"Summary: {mode.label}. Absolute values are taken per trial before "
            "the median; trial-wise percentages use the same rule. Signed trial values and "
            "signed medians remain in the exported tables. No estimator rerun.",
        ),
    )


@dataclass(frozen=True)
class SensitivitySlice:
    vary: str = "spatial_lambda"
    tau_acc_s: float = 3.0
    fixed_value: float = 3.0

    def __post_init__(self):
        if self.vary not in {"spatial_lambda", "huber_threshold_deg"}:
            raise ValueError("Sensitivity slice must vary smoothing or Huber")
        if not math.isfinite(self.tau_acc_s) or self.tau_acc_s <= 0:
            raise ValueError("tauAcc must be finite and positive")
        if (
            not math.isfinite(self.fixed_value)
            or self.fixed_value < 0
            or (self.vary == "spatial_lambda" and self.fixed_value == 0)
        ):
            raise ValueError("Fixed parameter is outside its numerical domain")
        object.__setattr__(self, "tau_acc_s", float(self.tau_acc_s))
        object.__setattr__(self, "fixed_value", float(self.fixed_value))

    @property
    def fixed_parameter(self):
        return "huber_threshold_deg" if self.vary == "spatial_lambda" else "spatial_lambda"

    def to_dict(self):
        return asdict(self)


def apply_sensitivity_slice(data, selection):
    if selection is None:
        return data
    selection = selection if isinstance(selection, SensitivitySlice) else SensitivitySlice(**selection)
    if data.figure_id.value != "IMU-C3":
        raise ValueError("Single-parameter effects require the executed C3 parameter grid")
    cells = data.table("interaction_cells")
    indices = {name: index for index, name in enumerate(cells.columns)}
    rows = tuple(
        row
        for row in cells.rows
        if row[indices["tau_acc_s"]] == selection.tau_acc_s
        and row[indices[selection.fixed_parameter]] == selection.fixed_value
    )
    if not rows:
        raise ValueError("Selected slice is not present in the executed grid")
    selected = replace(cells, name="sensitivity_slice", rows=rows)
    parameters = FigureTable(
        "sensitivity_selection",
        ("vary", "tau_acc_s", "fixed_parameter", "fixed_value"),
        (None, "s", None, None),
        ((selection.vary, selection.tau_acc_s, selection.fixed_parameter, selection.fixed_value),),
    )
    return replace(
        data,
        title="Single-parameter effects",
        tables=(*data.tables, selected, parameters),
        notes=(
            *data.notes,
            "Conditional slice of the same executed grid; no new computation. "
            "Changes are relative to the locked nominal configuration, not accuracy. "
            "Huber is inactive at lambda=0; missing values remain gaps.",
        ),
    )


def draw_sensitivity_slice(figure, data):
    import numpy as np

    rows = data.table("sensitivity_slice").records()
    selection = data.table("sensitivity_selection").records()[0]
    directions = tuple(dict.fromkeys(row["direction"] for row in rows))
    axes = figure.subplots(1, max(1, len(directions)), squeeze=False)[0]
    vary = selection["vary"]
    x_values = sorted({row[vary] for row in rows})
    for axis, direction in zip(axes, directions, strict=False):
        chosen = {row[vary]: row for row in rows if row["direction"] == direction}
        y = [
            chosen.get(x, {}).get("summary_value", chosen.get(x, {}).get("median_paired_change"))
            for x in x_values
        ]
        axis.plot(x_values, [np.nan if value is None else value for value in y], marker="o")
        axis.axhline(0, color="grey", linewidth=0.6)
        axis.set_xticks(x_values)
        axis.set_xlabel("Spatial smoothing λ" if vary == "spatial_lambda" else "Huber threshold (°)")
        unit = next((row["unit"] for row in chosen.values()), "deg")
        absolute = any(row.get("summary_mode") == SensitivitySummary.ABSOLUTE for row in chosen.values())
        summary_label = "Median absolute paired change" if absolute else "Signed median paired change"
        axis.set_ylabel(f"{summary_label} vs locked nominal ({unit})")
        axis.set_title(str(direction).replace("_", " "))
        for x, value in zip(x_values, y, strict=True):
            row = chosen.get(x, {})
            label = f"n={row.get('completed_trials', 0)}/{row.get('planned_trials', 0)}"
            if value is None:
                axis.text(x, 0.04, "N/A\n" + label, transform=axis.get_xaxis_transform(), ha="center")
            else:
                axis.annotate(label, (x, value), xytext=(0, 9), textcoords="offset points", ha="center")
        axis.margins(x=0.10, y=0.25)
    fixed = "Huber (°)" if vary == "spatial_lambda" else "λ"
    tau_applicable = all(row["orientation_branch"] in {"causal_vqf_6d", "offline_vqf_6d"} for row in rows)
    figure.suptitle(
        "Single-parameter effects · "
        + (f"τAcc={selection['tau_acc_s']:g} s · " if tau_applicable else "τAcc not applicable · ")
        + f"{fixed}={selection['fixed_value']:g} fixed"
    )
    figure.text(
        0.5,
        0.06,
        "Same saved grid · Huber inactive at λ=0 · configuration dependence, not accuracy",
        ha="center",
        fontsize=8,
    )
    figure.subplots_adjust(left=0.10, right=0.97, bottom=0.20, top=0.85, wspace=0.40)
