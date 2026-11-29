"""Shared Analysis/Publication rendering for frozen IMU–Video comparisons."""

from math import ceil

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .analysis_catalogue import NEW_FIGURES
from .analysis_comparison_data import paired_difference, summarize
from .analysis_direction_warnings import WARNING_COLOR, flagged
from .native_comparison.sources import ORDER

from .analysis_artwork_style import SERIES, analysis_legend
SENSORS = ("#7f8c99", "#a17b00", "#6e9e45", "#008f91", "#3980ff", "#9e5bbd", "#e76e16", "#19469b")
TEAL, INK = "#107c78", "#334155"
DIRECTIONS = (("flexion", "Flexion · E→F"), ("extension", "Extension · F→E"))


def _array(row, field):
    return np.asarray(row[field], float)


def _line(ax, values, **kwargs):
    values = np.asarray(values, float)
    return ax.plot(np.linspace(0, 100, len(values)), values, **kwargs)


def _available(rows, field):
    return sum(np.isfinite(_array(r, field)).any() for r in rows)


def _style(ax):
    ax.grid(True, color="#e5ecf2", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0, color="#9cabb8", linewidth=0.7)
    ax.tick_params(labelsize=8, colors="#597083")
    for spine in ax.spines.values():
        spine.set_color("#d7e2ed")


def _common_limits(axes, *, spatial=False):
    limits = [a.get_ylim() for a in axes]
    lo, hi = min(x[0] for x in limits), max(x[1] for x in limits)
    for ax in axes:
        ax.set_ylim(lo, hi)
    if spatial:
        limits = [a.get_xlim() for a in axes]
        xlo, xhi = min(x[0] for x in limits), max(x[1] for x in limits)
        # Square common physical extent keeps nearly straight chains readable;
        # widening empty space never changes the equal millimetre scale.
        span = max(xhi - xlo, hi - lo)
        xc, yc = (xlo + xhi) / 2, (lo + hi) / 2
        for ax in axes:
            ax.set_xlim(xc - span / 2, xc + span / 2)
            ax.set_ylim(yc - span / 2, yc + span / 2)
            ax.set_aspect("equal", adjustable="box")


def _empty(ax, text="No paired observations available"):
    ax.text(0.04, 0.06, text, transform=ax.transAxes, fontsize=8, color="#708597")


def _angle_panel(ax, rows, visible, *, difference=False, grid=False, chronological=False):
    if chronological:
        # Saved angle profiles use E→F phase. Restore recorded order for both
        # modalities in extension trials, without re-zeroing or changing sign.
        rows = {
            name: {
                **row,
                **{field: row[field][::-1] for field in ("imu_angle", "video_angle")},
            } if row["direction"] == "extension" else row
            for name, row in rows.items()
        }
    for name, row in rows.items():
        if name not in visible:
            continue
        color = SERIES.get(row["series"], INK)
        imu_color = WARNING_COLOR if row.get("_source_direction_warning") else color
        if not difference:
            _line(ax, row["imu_angle"], color=imu_color, lw=1.3 if grid else 0.65,
                  alpha=1 if grid or row.get("_source_direction_warning") else 0.45,
                  zorder=4 if row.get("_source_direction_warning") else 2)
            _line(
                ax,
                row["video_angle"],
                color=color,
                ls="--",
                lw=1.3 if grid else 0.65,
                alpha=1 if grid else 0.65,
            )
        if difference or grid:
            _line(
                ax,
                paired_difference(row, "angle"),
                color=WARNING_COLOR if row.get("_source_direction_warning") else TEAL if grid else color,
                ls="-." if grid else "-",
                lw=1.2 if grid else 0.65,
                alpha=1 if grid else 0.5,
                zorder=4 if row.get("_source_direction_warning") else 2,
            )
    if not grid and rows:
        if difference:
            values = [paired_difference(r, "angle") for r in rows.values()]
            q = summarize(values)
            _line(ax, q[1], color=TEAL, lw=2)
            ax.fill_between(
                np.linspace(0, 100, len(q[1])), q[0], q[2], color=TEAL, alpha=0.12, gid="iqr-band"
            )
        else:
            for field, style in (("imu_angle", "-"), ("video_angle", "--")):
                q = summarize([r[field] for r in rows.values()])
                _line(ax, q[1], color=TEAL, lw=2, ls=style)
                if style == "-":
                    ax.fill_between(
                        np.linspace(0, 100, len(q[1])), q[0], q[2], color=TEAL, alpha=0.1, gid="iqr-band"
                    )
                else:
                    # Style 2 can display these already-computed quartiles.
                    ax._analysis_video_iqr = (np.linspace(0, 100, len(q[1])), q[0], q[2])
    if not _available(rows.values(), "video_angle"):
        _empty(ax, "IMU only · Video angle unavailable" if not difference else "No paired Video angles")
    ax.set_xlim(0, 100)


def _chain(ax, points, color, *, video=False, start=False, median=False):
    p = np.asarray(points, float)
    warning = not video and color == WARNING_COLOR
    ax.plot(
        p[:, 0],
        p[:, 1],
        color=color,
        ls="--" if video or start else "-",
        marker="x" if warning else "o",
        ms=3.5 if median else 2.5,
        mfc="white" if video else color,
        lw=2.2 if median else 0.8,
        alpha=1 if median or warning else 0.48,
        zorder=4 if warning else 2,
    )


def _chain_panel(ax, rows, visible, endpoint):
    # Use identical eligible trial sets for the two median chains. Keep all
    # individual IMU traces, including unmatched trials, explicitly labelled.
    matched = [
        r
        for r in rows.values()
        if np.isfinite(_array(r, "imu_ends")).all() and np.isfinite(_array(r, "video_ends")).all()
    ]
    for name, row in rows.items():
        if name not in visible:
            continue
        color = SERIES.get(row["series"], INK)
        for modality in ("imu", "video"):
            _chain(ax, _array(row, f"{modality}_ends")[endpoint],
                   WARNING_COLOR if modality == "imu" and row.get("_source_direction_warning") else color,
                   video=modality == "video")
    for modality, color in (("imu", TEAL), ("video", INK)):
        if matched:
            med = summarize([_array(r, f"{modality}_ends")[endpoint] for r in matched])[1]
            _chain(ax, med, color, video=modality == "video", median=True)
    ax.plot(0, 0, "x", color=INK, ms=5)
    _empty(ax, f"IMU n={len(rows)} · median pairs n={len(matched)}")


def _displacement_panel(ax, rows, *, difference=False):
    for i, color in enumerate(SENSORS):
        if not rows:
            continue
        if difference:
            data = [paired_difference(r, "displacement")[:, i] for r in rows.values()]
            _line(ax, summarize(data)[1], color=color, lw=1.6)
        else:
            for field, style in (("imu_displacement", "-"), ("video_displacement", "--")):
                data = [_array(r, field)[:, i] for r in rows.values()]
                _line(ax, summarize(data)[1], color=color, lw=1.6, ls=style)
    if not _available(rows.values(), "video_displacement"):
        _empty(ax, "Video displacement unavailable")
    ax.set_xlim(0, 100)


def _box(ax, branch, *, displacement, visible):
    metric, field = ("displacement", "displacement_mm") if displacement else ("endpoint", "endpoint_deg")
    video = {(r["trial_id"], r.get("sensor_id")): r for r in branch[metric]}
    pairs = []
    for imu in branch[f"imu_{metric}"]:
        match = video.get((imu["trial_id"], imu.get("sensor_id")))
        if match is not None and match["movement"] == imu["movement"]:
            pairs.append({**imu, "difference": imu[field] - match[field]})
    groups = ORDER if displacement else tuple(sorted({r["series"] for r in branch[f"imu_{metric}"]}))
    labels = []
    for x, group in enumerate(groups):
        rows = [r for r in pairs if r["sensor_id" if displacement else "series"] == group]
        label = f"{group}\nC{7 - x}" if displacement else group
        labels.append(f"{label}\n(n={len(rows)})")
        if rows:
            ax.boxplot(
                [r["difference"] for r in rows],
                positions=[x],
                widths=0.52,
                patch_artist=True,
                showfliers=False,
                boxprops={"facecolor": "#c4dfdd", "edgecolor": "#8bbab7", "gid": "iqr-box"},
                medianprops={"color": "#163d51", "linewidth": 1.6},
                whiskerprops={"color": "#78909f"},
                capprops={"color": "#78909f"},
            )
            for k, row in enumerate(rows):
                if row["trial_id"] in visible:
                    ax.scatter(
                        x + (k - (len(rows) - 1) / 2) * min(0.04, 0.32 / len(rows)),
                        row["difference"],
                        s=20,
                        color=SERIES.get(row["series"], INK),
                        marker="o" if row["movement"] == "flexion" else "D",
                        edgecolors="white",
                        linewidths=0.4,
                        zorder=3,
                    )
                    if row.get("_source_direction_warning"):
                        ax.scatter(x + (k - (len(rows) - 1) / 2) * min(0.04, 0.32 / len(rows)),
                                   row["difference"], marker="x", color=WARNING_COLOR, s=30, zorder=4)
    ax.set_xticks(range(len(groups)), labels)
    if not pairs:
        _empty(ax)
    ax.set_ylabel(
        "IMU − Video displacement magnitude (mm)"
        if displacement
        else "IMU − Video external-angle change (deg)"
    )
    ax.set_title("Combined directions · matched observations only", fontsize=10)


def draw_comparison(figure, figure_id, data):
    from matplotlib.figure import Figure

    from .analysis_grid_blocks import GRID_BLOCKS

    grid_block = GRID_BLOCKS.get(figure_id)
    parent_limits = []
    if grid_block:
        # Obtain exactly the parent's native autoscale, including missing data and
        # visibility, before selecting panels. No scientific arrays are modified.
        parent = draw_comparison(Figure(), grid_block.parent, data)
        per_branch = len(parent.axes) // len(data["paired_video"]["branches"])
        for offset in range(0, len(parent.axes), per_branch):
            axis = next(a for a in parent.axes[offset:offset + per_branch] if a.get_visible())
            parent_limits.append((axis.get_xlim(), axis.get_ylim()))
        parent.clear()
        figure_id = grid_block.parent
    payload = data["paired_video"]
    visible = set(data["visible_trial_ids"])
    grid = figure_id.endswith("_grid")
    chain = "chain" in figure_id
    box = figure_id in {"comparison_endpoint_disagreement", "comparison_displacement_disagreement"}
    displacement = "displacement" in figure_id
    difference = "disagreement" in figure_id
    chronological_angle = figure_id == "comparison_angle_disagreement"
    ntrials = len(payload["cohort_trial_ids"])
    grid_slots = []
    if grid:
        first = next(iter(payload["branches"].values()))["profiles"]
        series_order = dict.fromkeys(first[n]["series"] for n in payload["cohort_trial_ids"])
        for series in series_order:
            names = [n for n in payload["cohort_trial_ids"] if first[n]["series"] == series]
            grid_slots.extend(names + [None] * ((-len(names)) % 4))
    if grid_block:
        grid_slots = [name if name in payload["cohort_trial_ids"] else None for name in grid_block.trial_ids]
        grid_slots += [None] * (4 - len(grid_slots))
    rows = 2 if grid_block else max(1, ceil(len(grid_slots) / 4)) if grid else 2 if chain else 1
    cols = 2 if grid_block else 4 if grid else 1 if box else 2
    nbranches = len(payload["branches"])
    if chain:
        # Allocate square physical cells, not wide cells later shrunk by equal
        # aspect. The latter created large blank gutters in A4 and A5.
        side = 2.5 if grid else 3.7
        xgap, ygap = (0.65, 0.65) if grid else (0.9, 0.7)
        left_in, right_in, top_in, bottom_in = 0.85, 0.25, 1.3, 0.8
        nrows = rows * nbranches
        figure.set_size_inches(
            left_in + cols * side + (cols - 1) * xgap + right_in,
            top_in + nrows * side + (nrows - 1) * ygap + bottom_in,
        )
    else:
        figure.set_size_inches(8 if grid_block else 15 if grid else 12, 2.8 * rows * nbranches + 2.4)
    height = figure.get_size_inches()[1]
    axes = figure.subplots(rows * nbranches, cols, squeeze=False)
    title = NEW_FIGURES[figure_id] + (f" · n={ntrials}" if grid else "")
    if grid_block:
        title = f"{NEW_FIGURES[figure_id]} · {grid_block.label} · n={sum(n is not None for n in grid_slots)}"
    figure.suptitle(title, fontsize=15, fontweight="bold", color="#173c50", y=0.985)
    handles = []
    if displacement and not box:
        handles.extend(
            Line2D([], [], color=c, label=f"{s} / C{7 - i}")
            for i, (s, c) in enumerate(zip(ORDER, SENSORS, strict=True))
        )
    else:
        handles.extend(Line2D([], [], color=c, label=s) for s, c in SERIES.items())
    if not box:
        if not difference:
            handles += [
                Line2D([], [], color=INK, label="IMU · solid / filled", marker="o" if chain else None),
                Line2D(
                    [],
                    [],
                    color=INK,
                    ls="--",
                    label="Video · dashed / hollow",
                    marker="o" if chain else None,
                    mfc="white",
                ),
            ]
        if difference or (grid and not chain):
            handles.append(Line2D(
                [], [], color=TEAL, ls="-." if grid else "-",
                lw=2 if chronological_angle else 1.5,
                label="Median IMU − Video" if chronological_angle else "IMU − Video",
            ))
        if figure_id == "comparison_angle_phase":
            handles += [
                Line2D([], [], color=TEAL, lw=2, label="IMU median"),
                Line2D([], [], color=TEAL, lw=2, ls="--", label="Video median"),
                Patch(facecolor=TEAL, edgecolor="none", alpha=0.1, label="IMU IQR · 25–75%"),
            ]
        elif chronological_angle:
            handles.append(Patch(
                facecolor=TEAL, edgecolor="none", alpha=0.12,
                label="Paired-difference IQR · 25–75%",
            ))
        if chain and not grid:
            handles += [
                Line2D([], [], color=TEAL, lw=2, label="IMU matched median"),
                Line2D([], [], color=INK, lw=2, ls="--", label="Video matched median"),
            ]
        if chain and grid:
            # Start/end colour distinguishes postures without overloading modality dashes.
            handles += [
                Line2D([], [], color=TEAL, label="Start posture"),
                Line2D([], [], color="#aa6a2e", label="End posture"),
            ]
    else:
        handles += [
            Line2D([], [], color=INK, ls="", marker="o", label="Flexion"),
            Line2D([], [], color=INK, ls="", marker="D", label="Extension"),
        ]
    analysis_legend(figure,
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.42 / height),
        ncol=4 if grid or figure_id == "comparison_angle_phase" else 3 if chronological_angle else 5,
        fontsize=8,
        frameon=False,
    )
    for b, (branch_id, branch) in enumerate(payload["branches"].items()):
        branch = {
            **branch,
            "profiles": {name: {**row, "_source_direction_warning": flagged(data, branch_id, name)}
                         for name, row in branch["profiles"].items()},
            **{field: [{**row, "_source_direction_warning": flagged(data, branch_id, row["trial_id"])}
                        for row in branch[field]]
               for field in ("imu_endpoint", "imu_displacement") if field in branch},
        }
        block = axes[b * rows : (b + 1) * rows]
        profiles = branch["profiles"]
        active = []
        if grid:
            for ax, name in zip(block.flat, grid_slots, strict=True):
                if name is None:
                    ax.set_visible(False)
                    continue
                row = profiles[name]
                ax._analysis_trial_id = name
                if chain:
                    if name in visible:
                        for endpoint, color in enumerate((TEAL, "#aa6a2e")):
                            for modality in ("imu", "video"):
                                _chain(
                                    ax,
                                    _array(row, f"{modality}_ends")[endpoint],
                                    WARNING_COLOR
                                    if modality == "imu" and row.get("_source_direction_warning") else color,
                                    video=modality == "video",
                                )
                    if not np.isfinite(_array(row, "video_ends")).any():
                        _empty(
                            ax,
                            "IMU only · Video unavailable"
                            if np.isfinite(_array(row, "imu_ends")).any()
                            else "Native positions unavailable",
                        )
                    ax.set_xlabel("Anterior X (mm)", fontsize=8)
                    ax.set_ylabel("Cranial Y (mm)", fontsize=8)
                else:
                    _angle_panel(ax, {name: row}, visible, grid=True)
                    ax.set_xlabel("E→F phase (%)", fontsize=8)
                    ax.set_ylabel("Angle / difference (deg)", fontsize=8)
                if name not in visible:
                    _empty(ax, "Trial traces hidden")
                ax.set_title(f"{name} · {row['direction']} · {branch_id}", fontsize=9)
                active.append(ax)
        elif box:
            ax = block[0, 0]
            _box(ax, branch, displacement=displacement, visible=visible)
            ax.set_title(f"{branch_id} · {ax.get_title()}", fontsize=10)
            active.append(ax)
        else:
            for d, (direction, title) in enumerate(DIRECTIONS):
                selected = {n: r for n, r in profiles.items() if r["direction"] == direction}
                if chain:
                    for end in range(2):
                        ax = block[d, end]
                        _chain_panel(ax, selected, visible, end)
                        ax.set_title(
                            f"{branch_id} · {title} · {'Start 0%' if end == 0 else 'End 100%'}", fontsize=10
                        )
                        ax.set_xlabel("Posterior (−X) / anterior (+X) position (mm)", fontsize=9)
                        ax.set_ylabel("Cranial (+Y) position (mm)", fontsize=9)
                        active.append(ax)
                else:
                    ax = block[0, d]
                    if displacement:
                        _displacement_panel(ax, selected, difference=difference)
                    else:
                        _angle_panel(
                            ax, selected, visible, difference=difference, chronological=chronological_angle
                        )
                    field = "displacement" if displacement else "angle"
                    ni = _available(selected.values(), f"imu_{field}")
                    nv = _available(selected.values(), f"video_{field}")
                    npairs = sum(np.isfinite(paired_difference(r, field)).any() for r in selected.values())
                    counts = f"{npairs} paired trials" if difference else f"IMU n={ni} / Video n={nv}"
                    ax.set_title(f"{branch_id} · {title} · {counts}", fontsize=10)
                    ax.set_xlabel(
                        "Chronological movement phase (%)"
                        if displacement or chronological_angle
                        else "Normalized extension-to-flexion phase (%)",
                        fontsize=9,
                    )
                    ax.set_ylabel(
                        ("IMU − Video " if difference else "")
                        + ("displacement (mm)" if displacement else "external-angle change (deg; CCW +)"),
                        fontsize=9,
                    )
                    active.append(ax)
        for ax in active:
            _style(ax)
        if active:
            _common_limits(active, spatial=chain)
        if grid_block:
            for ax in active:
                ax.set_xlim(parent_limits[b][0])
                ax.set_ylim(parent_limits[b][1])
            if not active:
                ax = block[0, 0]
                ax.set_visible(True)
                ax.set_axis_off()
                _empty(ax, "No selected recordings in this block")
    if chain:
        note = (
            "Saved frames; S8/C7 fixed origin. Equal X/Y scale. No rotation or shape fitting; "
            "initial overlap can reflect shared initialization."
        )
        note2 = (
            (
                "Median chains: coordinate-wise medians; identical complete start/end pairs in both cells. "
                "Summaries, not a single measured trial."
            )
            if not grid
            else "Chronological start and end postures; gaps retain missing sensor observations."
        )
    elif displacement:
        note = (
            "Displacement = distance from chronological trial-start position, not path length or "
            "whole-body translation. S8 zero is imposed by anchoring."
        )
        note2 = (
            (
                "Pointwise median of paired trial differences; "
                "not difference of medians or positional-vector error."
            )
            if difference and not box
            else "Box: median / IQR, whiskers 1.5×IQR; one paired difference per trial/sensor."
            if box
            else (
                "All-cohort IMU median versus available Video median: populations may differ. "
                "Only time normalized; magnitudes remain in mm."
            )
        )
    else:
        note = (
            "Saved IMU model tangents versus Video endpoint centre-chords: different spatial support; "
            "disagreement is not ground-truth accuracy."
        )
        note2 = (
            "Box: median / IQR, whiskers 1.5×IQR; one paired difference per trial."
            if box
            else (
                "E→F phase (extension reversed, no sign flip). "
                "Thick curves: medians; shading: trial IQR. Differences computed before aggregation."
            )
        )
        if grid:
            note2 = (
                "E→F phase (extension reversed, no sign flip). "
                "Each cell retains its own trial and paired difference."
            )
        if chronological_angle:
            note2 = (
                "Chronological phase: 0% recorded start; 100% recorded end. No sign flip/re-zero. "
                "Green fill: paired-difference IQR (25–75%), not a confidence interval."
            )
        elif figure_id == "comparison_angle_phase":
            note2 = (
                "E→F phase (extension reversed, no sign flip). "
                "Green fill: IMU trial IQR (25–75%), not a confidence interval."
            )
    from .figure_presentation import add_figure_footnote

    add_figure_footnote(figure, 0.07, 0.45 / height, note, fontsize=8, color="#60798a")
    add_figure_footnote(figure, 0.07, 0.28 / height, note2, fontsize=8, color="#60798a")
    add_figure_footnote(
        figure, 0.07,
        0.1 / height,
        "Exact RUN/tracking bindings retained. Missing observations are not zero; "
        "support can vary across phase/sensors. Hiding traces does not change statistics.",
        fontsize=8,
        color="#60798a",
    )
    figure.subplots_adjust(
        left=left_in / figure.get_figwidth() if chain else 0.08,
        right=1 - right_in / figure.get_figwidth() if chain else 0.98,
        top=1 - 1.3 / height,
        bottom=(bottom_in if chain else 1.2 if box else 1.02) / height,
        hspace=ygap / side if chain else 0.65,
        wspace=xgap / side if chain else 0.25,
    )
    return figure
