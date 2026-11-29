"""The single Geometry renderer used by Analysis, Publication and exports."""

import textwrap

import numpy as np
from matplotlib import colormaps
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .analysis_direction_warnings import WARNING_COLOR
from .analysis_geometry import CONFIGS, ORDER
from .analysis_catalogue import FULL_RANGE_GEOMETRY
from .analysis_artwork_style import analysis_legend
from .figure_presentation import add_figure_footnote

COLORS = {8: "#137d78", 7: "#619c38", 6: "#be4e62", 5: "#148e9c", 4: "#d78921", 3: "#3474cf", 2: "#8856b7"}
INK, MUTED, GRID = "#17384b", "#6c8394", "#e0e9ef"
TITLES = {
    "geometry_chain_postures": "Fewer sensors: less spatial detail",
    "geometry_phase_summary": "Where and when is spatial detail omitted?",
    "geometry_location_phase": "Where in the chain is detail omitted?",
    "geometry_trial_scores": "Whole-movement spatial-detail loss by trial",
    "geometry_location_scores": "Spatial-detail loss at each original location",
}


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.7)
    ax.tick_params(colors=MUTED, labelsize=9)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def empty(ax, message="No eligible observations"):
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center", color=MUTED)


def heatmap(ax, values, retained, vmax, phase=False, configurations=None):
    """Retained finite zeros grey; unavailable cells white and hatched."""
    configurations = CONFIGS if configurations is None else configurations
    counts = tuple(configurations) if configurations is not CONFIGS else (4, 3, 2)
    a = np.asarray(values, float)
    cmap = colormaps["YlOrBr"].copy()
    cmap.set_bad("white")
    extent = (0, 100, 5.5, -0.5) if phase else (-0.5, 5.5, len(counts) - 0.5, -0.5)
    artist = ax.imshow(
        np.ma.masked_invalid(a),
        cmap=cmap,
        vmin=0,
        vmax=vmax,
        aspect="auto",
        interpolation="nearest",
        extent=extent,
    )
    for row in range(a.shape[0]):
        if phase:
            finite = np.isfinite(a[row])
            for mask, missing in ((~finite, True), (finite & (row + 1 in retained), False)):
                edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
                for start, stop in zip(edges[::2], edges[1::2], strict=True):
                    ax.add_patch(
                        Rectangle(
                            (start * 100 / a.shape[1], row - 0.5),
                            (stop - start) * 100 / a.shape[1],
                            1,
                            facecolor="white" if missing else "#e7ecef",
                            edgecolor="#b5bfc5",
                            hatch="///" if missing else None,
                            linewidth=0,
                        )
                    )
            if row + 1 in retained and finite.any():
                ax.text(50, row, "Retained", ha="center", va="center", fontsize=9, color=INK)
            continue
        for col in range(a.shape[1]):
            kept = row + 1 in retained if phase else col + 1 in configurations[counts[row]]
            x = col * 100 / a.shape[1] if phase else col - 0.5
            width = 100 / a.shape[1] if phase else 1
            if not np.isfinite(a[row, col]):
                ax.add_patch(
                    Rectangle(
                        (x, row - 0.5),
                        width,
                        1,
                        facecolor="white",
                        edgecolor="#b5bfc5",
                        hatch="///",
                        linewidth=0,
                    )
                )
            elif kept:
                ax.add_patch(Rectangle((x, row - 0.5), width, 1, facecolor="#e7ecef", linewidth=0))
            if not phase:
                text = "—" if not np.isfinite(a[row, col]) else "R" if kept else f"{a[row, col]:.1f}"
                ax.text(
                    col,
                    row,
                    text,
                    ha="center",
                    va="center",
                    color="white" if np.isfinite(a[row, col]) and a[row, col] > 0.65 * vmax else INK,
                    fontsize=9,
                )
    ax.grid(False)
    if phase:
        ax.set_yticks(range(6), ORDER[1:-1])
        ax.set_xlabel("Chronological movement phase (%)")
    else:
        ax.set_xticks(range(6), ORDER[1:-1])
        ax.set_yticks(range(len(counts)), [f"{n} sensors" for n in counts])
        ax.set_xlabel("Original interior sensor location")
    return artist


def draw_geometry(figure, figure_id, data):
    if figure_id in {"geometry_trial_scores_full_range", "geometry_location_scores_full_range"}:
        figure._geometry_artwork_data = data
    full_range = figure_id in FULL_RANGE_GEOMETRY
    figure_id = FULL_RANGE_GEOMETRY.get(figure_id, figure_id)
    configs = ({int(n): tuple(ORDER.index(s) for s in ids)
                for n, ids in data["configurations"].items()} if full_range else CONFIGS)
    reduced_counts = tuple(configs) if full_range else (4, 3, 2)

    if figure_id == "geometry_retained_postures":
        from .analysis_retained_postures_rendering import draw_retained_postures

        return draw_retained_postures(figure, data)
    rows_per = {
        "geometry_chain_postures": 5,
        "geometry_phase_summary": 2,
        "geometry_location_phase": 3,
        "geometry_trial_scores": 1,
        "geometry_location_scores": 1,
    }[figure_id]
    branches = list(data["branches"].values())
    figure._analysis_warnings = [
        f"{b['label']} · {e['trial_id']}: {e['reason']}" for b in branches for e in b["excluded"]
    ] + [
        f"{b['label']} · {r['trial_id']}: incomplete native support; whole-movement score unavailable"
        for b in branches
        for g in b["groups"].values()
        for r in g["trials"]
        if not r["complete"]
    ]
    total = rows_per * len(branches)
    posture = figure_id == "geometry_chain_postures"
    height = max(8.5, (3.8 if posture else 2.95) * total + 3.3)
    figure.set_size_inches(12 if posture else 14, height)
    figure.suptitle(
        TITLES[figure_id],
        x=0.08,
        ha="left",
        y=1 - 0.2 / height,
        fontsize=19,
        fontweight="bold",
        color=INK,
    )
    if figure_id not in {"geometry_phase_summary", "geometry_trial_scores", "geometry_location_scores"}:
        figure.text(
            0.08,
            1 - 0.72 / height,
            "Saved IMU positions · 8 / 4 / 3 / 2 sensors · straight connectors only",
            color=MUTED,
            fontsize=11,
        )
    handles = [Line2D([], [], color=COLORS[n], lw=2, label=f"{n} sensors") for n in configs]
    if figure_id == "geometry_chain_postures":
        handles += [
            Line2D([], [], color=INK, ls="--", marker="o", mfc="white", label="Start 0%"),
            Line2D([], [], color=INK, marker="o", label="End 100%"),
        ]
    else:
        handles[list(configs).index(8)] = Line2D([], [], color=MUTED, ls=":", label="8 sensors · zero baseline")
    analysis_legend(figure,
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.075, 1 - 1.02 / height),
        frameon=False,
        ncol=len(handles),
        fontsize=9,
        labelcolor=INK,
    )
    grid = figure.add_gridspec(
        total,
        2,
        left=0.09,
        right=0.89,
        top=1 - 1.85 / height,
        bottom=(1.5 if posture else 2.2) / height,
        hspace=0.5 if posture else 0.65 if rows_per > 1 else 0.3,
        wspace=0.26,
    )
    axes = np.array([[figure.add_subplot(grid[r, c]) for c in range(2)] for r in range(total)])
    visible = set(data["visible_trial_ids"])
    phase = np.asarray(data["phase_percent"])
    all_heat = [
        np.asarray(g["configs"][str(n)]["heat"], float)
        for b in branches
        for g in b["groups"].values()
        for n in reduced_counts
    ]
    vmax = max([float(a[np.isfinite(a)].max()) for a in all_heat if np.isfinite(a).any()] or [1.0])
    vmax = max(vmax, 0.001)
    image = None
    for bi, branch in enumerate(branches):
        source_flags = data.get("_direction_sign_flags", {})
        branch_flags = source_flags.get(list(data["branches"])[bi], source_flags.get("primary", {}))
        base = bi * rows_per
        for col, direction in enumerate(("flexion", "extension")):
            g = branch["groups"][direction]
            header = f"{branch['label']} · {direction.capitalize()}"
            for row in range(rows_per):
                style(axes[base + row, col])
            if figure_id == "geometry_chain_postures":
                ends = np.asarray(g["endpoints"], float)
                all_ends = np.asarray([bg["endpoints"] for bg in branch["groups"].values()], float)
                finite_points = all_ends.reshape(-1, 2)
                finite_points = finite_points[np.isfinite(finite_points).all(axis=1)]
                for row, n in enumerate((*configs, None)):
                    ax = axes[base + row, col]
                    counts = tuple(configs) if n is None else (n,)
                    for count in counts:
                        ids = list(configs[count])
                        for end in (0, 1):
                            ax.plot(
                                ends[end, ids, 0],
                                ends[end, ids, 1],
                                color=COLORS[count],
                                ls="--" if end == 0 else "-",
                                lw=1.8,
                                marker="o",
                                ms=3,
                                mfc="white" if end == 0 else COLORS[count],
                            )
                    ax.set_aspect("equal", adjustable="box")
                    if len(finite_points):
                        lo, hi = finite_points.min(axis=0), finite_points.max(axis=0)
                        pad = max(float(np.max(hi - lo)) * 0.08, 5)
                        ax.set_xlim(lo[0] - pad, hi[0] + pad)
                        ax.set_ylim(lo[1] - pad, hi[1] + pad)
                    else:
                        empty(ax)
                    label = (
                        "All counts"
                        if n is None
                        else f"{n} sensors · " + "/".join(ORDER[i] for i in configs[n])
                    )
                    ax.set_title(f"{header}\n{label} · paired n={g['posture_n']}", color=INK, fontsize=9)
                    ax.set_xlabel("Anterior +X (mm)")
                    if col == 0:
                        ax.set_ylabel("Cranial +Y (mm)")
            elif figure_id == "geometry_phase_summary":
                ax = axes[base, col]
                for n in configs:
                    q = np.asarray(g["configs"][str(n)]["profile"], float)
                    ax.plot(phase, q[1], color=COLORS[n] if n != 8 else MUTED, ls="-" if n != 8 else ":")
                    if n != 8:
                        ax.fill_between(phase, q[0], q[2], color=COLORS[n], alpha=0.12)
                support = g["configs"]["8"]["phase_n"]
                ax.set_title(
                    f"{header}\nMedian / trial IQR · n={min(support)}–{max(support)} by phase",
                    color=INK,
                    fontsize=10,
                )
                ax.set_xlabel("Chronological movement phase (%)")
                ax.set_ylabel("Point-to-connector RMS (mm)")
                ax.set_ylim(bottom=0)
                ax.set_xlim(0, 100)
                end = axes[base + 1, col]
                image = heatmap(end, [g["configs"][str(n)]["end"] for n in reduced_counts], (), vmax,
                                configurations=configs if full_range else None)
                end.set_title(f"End posture · 100% · n={g['configs']['8']['end_n']}", color=INK, fontsize=10)
            elif figure_id == "geometry_location_phase":
                for row, n in enumerate((4, 3, 2)):
                    ax = axes[base + row, col]
                    image = heatmap(
                        ax, np.asarray(g["configs"][str(n)]["heat"], float).T, configs[n], vmax, True
                    )
                    support = g["configs"][str(n)]["phase_n"]
                    ax.set_title(
                        f"{header} · {n} sensors · n={min(support)}–{max(support)}", color=INK, fontsize=10
                    )
            else:
                ax = axes[base, col]
                complete = [r for r in g["trials"] if r["complete"]]
                location = figure_id == "geometry_location_scores"
                counts = reduced_counts if location else tuple(configs)
                spacing = .11 if full_range else .24
                box_width = .075 if full_range else .16
                groups = range(6) if location else (None,)
                for j in groups:
                    positions = (np.arange(len(counts)) - (len(counts) - 1) / 2) * spacing + j if location else np.arange(len(counts))
                    matrix = np.asarray(
                        [
                            [
                                r["configs"][str(n)]["local_scores"][j]
                                if location
                                else r["configs"][str(n)]["score"]
                                for n in counts
                            ]
                            for r in complete
                        ],
                        float,
                    ).reshape(-1, len(counts))
                    for k, r in enumerate(complete):
                        jitter = ((k % 9) - 4) * (0.005 if full_range and location else 0.012)
                        if r["trial_id"] in visible:
                            for x, value, n in zip(positions + jitter, matrix[k], counts, strict=True):
                                (point,) = ax.plot(
                                    x,
                                    value,
                                    marker={8: "o", 7: "v", 6: "P", 5: "^", 4: "o", 3: "s", 2: "D"}[n],
                                    linestyle="none",
                                    color=COLORS[n],
                                    ms=4,
                                    alpha=0.65,
                                )
                                point.set_gid(f"geometry-trial:{r['trial_id']}")
                                if branch_flags.get(r["trial_id"]) is False:
                                    (mark,) = ax.plot(
                                        x, value, marker="x", color=WARNING_COLOR, ms=5, zorder=5
                                    )
                                    mark.set_gid(f"geometry-trial:{r['trial_id']}")
                    for k, (x, n) in enumerate(zip(positions, counts, strict=True)):
                        if len(matrix):
                            q = np.percentile(matrix[:, k], [25, 50, 75])
                            if location:
                                ax.boxplot(
                                    matrix[:, k],
                                    positions=[x],
                                    widths=box_width,
                                    showfliers=False,
                                    manage_ticks=False,
                                    patch_artist=True,
                                    boxprops={"facecolor": COLORS[n], "alpha": 0.18},
                                    medianprops={"color": COLORS[n]},
                                    whiskerprops={"color": COLORS[n]},
                                    capprops={"color": COLORS[n]},
                                )
                            else:
                                ax.errorbar(
                                    x,
                                    q[1],
                                    yerr=[[q[1] - q[0]], [q[2] - q[1]]],
                                    fmt="_",
                                    color=INK,
                                    capsize=8,
                                    markersize=18,
                                    elinewidth=2,
                                )
                                score_label = ax.annotate(
                                    f"{q[1]:.2f}",
                                    (x, q[2]),
                                    xytext=(0, 9),
                                    textcoords="offset points",
                                    ha="center",
                                    color=INK,
                                    fontsize=9,
                                    gid="geometry-score-label",
                                )
                                score_label._geometry_score_anchor = (x, float(matrix[:, k].max()) if full_range else q[1])
                        if location and j + 1 in configs[n] and not full_range:
                            ax.annotate(
                                "R", (x, 0), xytext=(0, 8), textcoords="offset points", ha="center", color=INK
                            )
                ax.axhline(0, color=MUTED, ls=":", lw=1)
                ax.set_xticks(
                    range(6) if location else range(len(counts)), ORDER[1:-1] if location else [str(n) for n in counts]
                )
                ax.set_xlabel(
                    ("Original interior location · 2–8 within each group" if full_range else "Original interior location · 4 / 3 / 2 within each group")
                    if location
                    else "Number of retained sensors"
                )
                ax.set_ylabel(
                    "Per-location whole-movement RMS (mm)" if location else "Whole-movement RMS distance (mm)"
                )
                ax.set_title(
                    f"{header}\nComplete native support: {len(complete)}/{g['n']} trials",
                    color=INK,
                    fontsize=10,
                )
                if not complete:
                    empty(ax, "No complete native trajectories; no whole-movement scores")
        # Match vertical scales for the two directions in quantitative line/score panels.
        if figure_id in ("geometry_phase_summary", "geometry_trial_scores", "geometry_location_scores"):
            pair = axes[base]
            limit = max(ax.get_ylim()[1] for ax in pair)
            for ax in pair:
                ax.set_ylim(-0.025 * limit, limit * 1.08)
    if image is not None:
        bar = figure.colorbar(image, cax=figure.add_axes([0.925, 0.25, 0.014, 0.43]))
        bar.set_label("Median point-to-connector distance (mm)", color=INK)
    footer = [
        "4: S8/S5/S3/S1 · 3: S8/S4/S1 · 2: S8/S1. "
        "Coordinates and cohort are fixed across counts; S8 translation only.",
        "Connectors are display conventions, not inferred anatomy. "
        "Eight sensors are the comparator, not ground truth; no sparse-system rerun.",
    ]
    if full_range:
        footer[0] = "Layouts: " + "; ".join(f"{n}: {'/'.join(ORDER[i] for i in ids)}" for n, ids in configs.items())
        footer += [data["configuration_policy"]]
    if figure_id == "geometry_chain_postures":
        footer += [
            "Coordinate-wise medians; identical complete start/end pairs for every count. "
            "No rotation, scale fitting or replacement endpoints."
        ]
    else:
        footer += [
            "Distances use each original point's bracketing finite segment. "
            "Fixed six interior locations S7–S2 include retained zeros (R).",
            "Whole-movement RMS integrates squared native distances over chronological normalized phase; "
            "incomplete trials have no score.",
            "Phase summaries use available common support; hatching = unavailable, "
            "grey = retained observed zero. "
            "IQR is trial spread, not confidence.",
        ]
    if figure_id in ("geometry_trial_scores", "geometry_location_scores"):
        footer += [
            "Points show each trial without connecting lines. Hiding trial marks never changes summaries. "
            + (
                "Boxes = IQR; whiskers = 1.5×IQR."
                if figure_id.endswith("location_scores")
                else "Dark marks = median and IQR."
            )
        ]
    excluded = sum(len(b["excluded"]) for b in branches)
    frames = "; ".join(f"{b['label']}: {b['frame']}" for b in branches)
    footer += [f"Excluded native inputs: {excluded} (reasons in numerical data). Saved frames: {frames}"]
    add_figure_footnote(
        figure, 0.08,
        0.2 / height,
        "\n".join(textwrap.fill(line, 150) for line in footer),
        fontsize=8,
        color=MUTED,
        va="bottom",
        linespacing=1.5,
    )
    return figure
