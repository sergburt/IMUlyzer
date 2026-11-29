"""One renderer for A28-A31 in Analysis, Publication and exported figures."""

import numpy as np

from .analysis_catalogue import REPEATABILITY_GAP_FIGURES
from .analysis_artwork_style import analysis_legend
from .analysis_direction_warnings import WARNING_COLOR, flagged

INK, MUTED, TEAL = "#193b4c", "#536f81", "#087f78"
COLORS = ("#2864dc", "#bf7510", "#8946bf", "#22816f")
STYLES = ("-", "--", "-.", ":")
DIRECTIONS = (("flexion", "Flexion E→F"), ("extension", "Extension F→E"))
FIELDS = {
    "repeatability_signed_gap": ("signed_gap_deg", "IMU LOTO residual − Video LOTO residual (deg)"),
    "repeatability_magnitude_gap": ("magnitude_gap_deg", "|IMU LOTO residual| − |Video LOTO residual| (deg)"),
    "repeatability_rmse_gap": ("rmse_difference_deg", "IMU LOTO RMSE − Video LOTO RMSE (deg)"),
    "repeatability_vector_gap": ("sensor_gap_mm", "IMU vector deviation − Video vector deviation (mm)"),
}


def draw_repeatability_gap(figure, figure_id, data):
    figure.clear()
    branches = data["branches"]
    field, label = FIELDS[figure_id]
    rmse = figure_id == "repeatability_rmse_gap"
    vector = figure_id == "repeatability_vector_gap"
    absolute = figure_id == "repeatability_magnitude_gap"
    records = [r for b in branches.values() for r in b["records"]]
    visible = set(data["visible_trial_ids"])
    figure._analysis_warnings = [
        f"{name} · {r['trial_id']}: {r['reason']}" for name, b in branches.items() for r in b["excluded"]
    ]
    max_count = max(
        (sum(r["direction"] == d for r in b["records"]) for b in branches.values() for d, _ in DIRECTIONS),
        default=0,
    )
    legend_height = 0 if rmse else 0.24 * max(1, (max_count + 4) // 4)
    row_height = max(3.4, max_count * 0.35) if rmse else 3.4
    height = len(branches) * (row_height + legend_height + 0.6) + 2.6
    figure.set_size_inches(14, height)
    axes = figure.subplots(max(1, len(branches)), 2, squeeze=False)
    figure.subplots_adjust(
        left=0.095,
        right=0.98,
        top=1 - (1.25 + legend_height) / height,
        bottom=1.85 / height,
        hspace=0.7,
        wspace=0.14,
    )
    figure.suptitle(
        REPEATABILITY_GAP_FIGURES[figure_id],
        x=0.06,
        y=0.98,
        ha="left",
        fontsize=16,
        weight="bold",
        color=INK,
    )
    figure.text(
        0.06,
        1 - 0.55 / height,
        "Matched trials only · identical series/direction peers · common geometry",
        color=MUTED,
        fontsize=10,
    )
    limit = max(1, max((float(np.max(np.abs(r[field]))) for r in records), default=1))
    limit *= 1.6 if rmse else 1.12
    for pair, (branch_id, branch) in zip(axes, branches.items(), strict=True):
        for ax, (direction, title) in zip(pair, DIRECTIONS, strict=True):
            rows = [r for r in branch["records"] if r["direction"] == direction]
            for i, r in enumerate(rows):
                name, values = r["trial_id"], np.asarray(r[field], float)
                color, style = COLORS[i % 4], STYLES[(i + i // 4) % 4]
                if flagged(data, branch_id, name):
                    color = WARNING_COLOR
                if rmse:
                    v = float(values)
                    (line,) = ax.plot(
                        [0, v],
                        [i, i],
                        color=color,
                        lw=1.5,
                        marker="o",
                        markevery=[1],
                        visible=name in visible,
                        zorder=4 if flagged(data, branch_id, name) else 2,
                    )
                    ax.annotate(
                        f"{name}: {v:+.2f}°",
                        (v, i),
                        xytext=(5, 7),
                        textcoords="offset points",
                        fontsize=8,
                        visible=name in visible,
                    )
                else:
                    x = np.arange(8) if vector else np.linspace(0, 100, len(values))
                    (line,) = ax.plot(
                        x,
                        values,
                        color=color,
                        ls=style,
                        lw=1.5,
                        marker="o" if vector else None,
                        ms=4,
                        label=name,
                        visible=name in visible,
                        zorder=4 if flagged(data, branch_id, name) else 2,
                    )
                line.set_gid(f"repeatability-gap-trial:{name}")
                line._exploration_label = name
            if rows and (absolute or vector):
                values = np.asarray([r[field] for r in rows], float)
                lo, centre, hi = np.percentile(values, [25, 50, 75], axis=0)
                if absolute:
                    ax.fill_between(x, lo, hi, color=TEAL, alpha=0.12, gid="iqr-band")
                (line,) = ax.plot(x, centre, color=TEAL, lw=2.5, label="Paired median")
                line.set_gid("repeatability-gap-median")
            if not rows:
                ax.text(
                    0.5,
                    0.5,
                    "Unavailable: insufficient complete paired trials\nin this direction",
                    transform=ax.transAxes,
                    ha="center",
                    color=MUTED,
                    fontsize=10,
                )
            if rmse:
                ax.axvline(0, color=INK, lw=0.8)
                ax.set(xlim=(-limit, limit), ylim=(-0.6, max(1, max_count) - 0.3), xlabel=label)
                ax.set_yticks([])
            else:
                ax.axhline(0, color=INK, lw=0.8)
                ax.set(
                    ylim=(-limit, limit),
                    xlim=(-0.2, 7.2) if vector else (0, 100),
                    xlabel="Sensor (base → tip)" if vector else "Chronological movement phase (%)",
                )
                if vector:
                    ax.set_xticks(range(8), data["sensor_ids"])
                if rows:
                    analysis_legend(ax, loc="lower left", bbox_to_anchor=(0, 1.005), ncol=4)
            ax.set_title(
                f"{branch_id} · {title} · {len(rows)} paired trials",
                fontsize=11,
                pad=10 if rmse else 15 + 72 * legend_height,
            )
            ax.grid(alpha=0.18)
            ax.set_axisbelow(True)
            ax.tick_params(colors=MUTED, labelsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        pair[0].set_ylabel("Trial" if rmse else label, fontsize=10)
    notes = [
        "Zero = identical signed departures from own peer medians; opposite signs can cancel."
        if figure_id == "repeatability_signed_gap"
        else "Positive = larger IMU deviation; negative = larger Video deviation. "
        "Paired gaps before summaries.",
        "Start-to-end displacement minus componentwise peer median; "
        "difference of norms, not vector error. S8 fixed."
        if vector
        else "Same endpoint-chord angle change from trial start. "
        "Chronological phase in both directions; no lag fitting.",
        "Within-session descriptive repeatability, not accuracy. IQR is trial spread, not confidence. "
        "Hidden trials stay in statistics.",
        f"Excluded {sum(len(b['excluded']) for b in branches.values())} trial/branch entries; "
        "missing inputs and exact peer IDs are retained in figure data. Missing is never zero.",
    ]
    from .figure_presentation import add_figure_footnote

    for i, note in enumerate(notes):
        add_figure_footnote(figure, 0.06, (0.95 - 0.23 * i) / height, note, fontsize=8, color=MUTED)
    return figure
