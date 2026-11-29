"""Shared Analysis/Publication A21, A22, A26 and A27 rendering."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .analysis_direction_warnings import WARNING_COLOR

INK, MUTED, TEAL, ORANGE = "#17384b", "#6c8394", "#0f766e", "#d97706"
from .analysis_artwork_style import SERIES, analysis_legend
DASH = (0, (6, 3))
DIRECTIONS = (("flexion", "Flexion · E→F"), ("extension", "Extension · F→E"))
TITLES = {
    "within_stratum_differences": "Signed leave-one-trial-out differences · IMU and Video",
    "phase_angle_repeatability": "Phase-resolved repeatability · IMU and Video",
    "comparison_sensor_phase_heatmap": "Sensor-by-phase IMU − Video displacement disagreement",
    "supplementary_spatial_profile_icc": "Spatial-profile repeatability · IMU and mapped Video",
}


def _style(ax):
    ax.tick_params(labelsize=9, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#d4dfe8")
    ax.set_axisbelow(True)


def _angles(axes, branch, visible, absolute, flags=None):
    records = branch["angle_loto"]
    limit = max((np.max(np.abs(r["signed_difference_deg"])) for r in records), default=1) * 1.07
    limit = max(1, limit)
    for ax, (direction, title) in zip(axes, DIRECTIONS, strict=True):
        counts = {}
        for modality, style in (("imu", "-"), ("video", DASH)):
            rows = [r for r in records if (r["direction"], r["modality"]) == (direction, modality)]
            counts[modality] = len(rows)
            if not rows:
                continue
            values = np.asarray([r["signed_difference_deg"] for r in rows], float)
            if absolute:
                values = np.abs(values)
            elif direction == "extension":
                values = values[:, ::-1]
            phase = np.linspace(0, 100, values.shape[1])
            for r, v in zip(rows, values, strict=True):
                warning = modality == "imu" and (flags or {}).get(r["trial_id"]) is False
                (line,) = ax.plot(
                    phase,
                    v,
                    color=WARNING_COLOR if warning else SERIES.get(r["series"], MUTED),
                    ls=style,
                    lw=1.4 if warning else 1,
                    alpha=0.85 if warning else 0.32,
                    zorder=4 if warning else 2,
                    marker="x" if warning else None,
                    markevery=max(1, len(v) // 8),
                    ms=4,
                    visible=r["trial_id"] in visible,
                )
                line.set_gid(f"repeatability-trial:{modality}:{r['trial_id']}")
                line._exploration_label = f"{r['trial_id']} · {modality}"
            q25, median, q75, p95 = np.percentile(values, [25, 50, 75, 95], axis=0)
            if absolute:
                if modality == "imu":
                    ax.fill_between(phase, q25, q75, color=TEAL, alpha=0.15, lw=0, gid="iqr-band")
                else:
                    ax.fill_between(
                        phase,
                        q25,
                        q75,
                        facecolor="#64748b0a",
                        edgecolor="#879aa680",
                        hatch="///",
                        gid="iqr-video-band",
                        linewidth=0.4,
                    )
                (line,) = ax.plot(phase, p95, color=ORANGE, ls=style, lw=1.8)
                line.set_gid(f"repeatability-p95:{modality}")
            (line,) = ax.plot(phase, median, color=TEAL, ls=style, lw=2.5)
            line.set_gid(f"repeatability-median:{modality}")
        ax.axhline(0, color="#91a6b5", lw=0.7)
        ax.grid(True, color="#e3eaf0", lw=0.7)
        ax.set(xlim=(0, 100), ylim=(0 if absolute else -limit, limit))
        ax.set_xlabel(
            "Normalized extension-to-flexion phase (%)" if absolute else "Chronological movement phase (%)",
            fontsize=10,
        )
        ax.set_title(
            f"{title} · {counts.get('imu', 0)} IMU / {counts.get('video', 0)} Video trials", fontsize=11
        )
        if not counts.get("video"):
            ax.text(
                0.02, 0.94, "Video repeatability unavailable", transform=ax.transAxes, color=MUTED, fontsize=9
            )
        if not counts.get("imu"):
            ax.text(
                0.02,
                0.84,
                "IMU repeatability unavailable: insufficient complete peers",
                transform=ax.transAxes,
                color=MUTED,
                fontsize=8,
            )
    axes[0].set_ylabel(
        "Absolute LOTO angle difference (deg)" if absolute else "Signed LOTO angle difference (deg)",
        fontsize=10,
    )


def _heatmap(figure, axes, branch, vmax):
    from matplotlib import colormaps

    cmap = colormaps["viridis"].copy()
    cmap.set_bad("#c7ccd1")
    for ax, (direction, title) in zip(axes, DIRECTIONS, strict=True):
        panel = branch["heatmap"][direction]
        z = np.asarray(panel["median_absolute_difference_mm"], float)[:, ::-1].T
        ax.imshow(
            np.ma.masked_invalid(z),
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            extent=(0, 100, 7.5, -0.5),
            cmap=cmap,
            vmin=0,
            vmax=vmax,
        )
        ax.set_yticks(range(8), [f"S{i} / C{i - 1}" for i in range(1, 9)])
        ax.set_xlabel("Chronological movement phase (%)", fontsize=10)
        n = len(panel["pairs"])
        ax.set_title(f"{title} · {n} paired trials", fontsize=11)
        if not n:
            ax.text(0.5, 0.5, "No paired Video observations", transform=ax.transAxes, ha="center", color=INK)
    axes[0].set_ylabel("Sensor / placement · tip to base", fontsize=10)
    cb = figure.colorbar(axes[1].images[0], ax=list(axes), fraction=0.028, pad=0.025)
    cb.set_label("Median absolute magnitude difference (mm)", fontsize=9)
    cb.ax.tick_params(labelsize=8)


def _icc(axes, branch):
    records = branch["icc"]
    order = sorted({(r["series"], r["movement"]) for r in records}, key=lambda x: (x[0], x[1] != "flexion"))
    bounds = [
        r["computation"][k]
        for r in records
        if r["computation"]
        for k in ("ci95_lower", "ci95_upper", "estimate")
    ]
    limits = (min(-0.07, min(bounds, default=0) - 0.04), max(1.07, max(bounds, default=1) + 0.04))
    metrics = (
        ("endpoint_local_tangent_change_profile", "Local tangent change: end − start"),
        ("endpoint_displacement_magnitude_profile", "Endpoint displacement magnitude"),
    )
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        for y, (series, direction) in enumerate(order):
            color, marker = (SERIES["E1"], "o") if direction == "flexion" else (ORANGE, "D")
            for modality, offset in (("imu", -0.15), ("video", 0.19)):
                row = next(
                    (
                        r
                        for r in records
                        if (r["series"], r["movement"], r["metric"], r["modality"])
                        == (series, direction, metric, modality)
                    ),
                    None,
                )
                yy = y + offset
                if row is None or not row["computation"]:
                    message = (
                        "Video local angle unavailable"
                        if modality == "video" and row and not row["trial_ids"] and metric == metrics[0][0]
                        else "Video unavailable"
                        if modality == "video" and (not row or not row["trial_ids"])
                        else f"{modality.upper()} ICC undefined"
                    )
                    ax.text(
                        0.02,
                        yy,
                        message,
                        transform=ax.get_yaxis_transform(),
                        va="center",
                        fontsize=8,
                        color=MUTED,
                    )
                    continue
                c = row["computation"]
                est, lo, hi = (c[k] for k in ("estimate", "ci95_lower", "ci95_upper"))
                ax.plot([lo, hi], [yy, yy], color=color, ls="-" if modality == "imu" else DASH, lw=1.5)
                ax.plot([lo, hi], [yy, yy], color=color, ls="none", marker="|", ms=7)
                ax.plot(
                    est, yy, color=color, marker=marker, mfc=color if modality == "imu" else "white", ms=6
                )
                ax.annotate(
                    f"{est:.3f} (n={len(row['trial_ids'])})",
                    (est, yy),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                )
            if y < len(order) - 1:
                ax.axhline(y + 0.55, color="#edf1f5", lw=0.7)
        ax.set_title(title, fontsize=11)
        ax.set(xlim=limits, ylim=(max(0.6, len(order) - 0.4), -0.65))
        ax.set_xlabel("Spatial-profile ICC(A,1) · estimate and 95% F interval", fontsize=9)
        ax.axvline(0, color="#a8bac7", lw=0.8)
        ax.axvline(1, color="#a8bac7", lw=0.8, ls="--")
        ax.grid(axis="x", color="#e3eaf0", lw=0.7)
        labels = []
        for series, direction in order:
            labels.append(f"{series} · {direction.title()}")
        ax.set_yticks(range(len(order)), labels if ax is axes[0] else [""] * len(order))


def draw_repeatability_comparison(figure, figure_id, data):
    figure.clear()
    figure._analysis_warnings = [
        f"{branch_id} · {row['unavailable_reason']}"
        for branch_id, branch in data["branches"].items()
        for row in branch.get("icc", [])
        if row["computation"] is None and (row["modality"] == "imu" or row["trial_ids"])
    ]
    n = len(data["branches"])
    icc = figure_id == "supplementary_spatial_profile_icc"
    heatmap = figure_id == "comparison_sensor_phase_heatmap"
    absolute = figure_id == "phase_angle_repeatability"
    height = 4.2 * n + 3.5
    figure.set_size_inches(14, height)
    axes = np.asarray(figure.subplots(n, 2, squeeze=False))
    figure.subplots_adjust(
        left=0.18 if icc else 0.095,
        right=0.97,
        top=1 - 1.6 / height,
        bottom=1.8 / height,
        hspace=0.6,
        wspace=0.25 if icc else 0.13,
    )
    figure.suptitle(
        TITLES[figure_id],
        x=0.05,
        y=0.98,
        ha="left",
        fontsize=16,
        fontweight="bold",
        color=INK,
    )
    if icc:
        handles = [
            Line2D([], [], color=SERIES["E1"], marker="o", ls="none", label="Flexion E→F"),
            Line2D([], [], color=ORANGE, marker="D", ls="none", label="Extension F→E"),
        ]
    else:
        handles = [Line2D([], [], color=c, lw=1.2, label=f"{s} trials") for s, c in SERIES.items()]
    handles += [
        Line2D([], [], color=MUTED, lw=1.5, marker="o" if icc else None, label="IMU · solid / filled"),
        Line2D(
            [],
            [],
            color=MUTED,
            lw=1.5,
            ls=DASH,
            marker="o" if icc else None,
            mfc="white",
            label="Video · dashed / hollow",
        ),
    ]
    if not icc:
        handles.append(Line2D([], [], color=TEAL, lw=2.5, label="Median"))
    if absolute:
        handles += [
            Line2D([], [], color=ORANGE, lw=1.8, label="95th percentile"),
            Patch(facecolor=TEAL, alpha=0.15, label="IMU IQR"),
            Patch(facecolor="none", edgecolor=MUTED, hatch="///", label="Video IQR"),
        ]
    if not heatmap:
        analysis_legend(figure,
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.52, 1 - 0.48 / height),
            ncol=3 if absolute else len(handles),
            frameon=False,
            fontsize=9,
        )
    else:
        figure.text(
            0.05,
            1 - 0.65 / height,
            "Cell = median of per-trial |IMU − Video displacement magnitude|; "
            "same colour scale in both panels.",
            fontsize=10,
            color=MUTED,
        )
    finite = [
        np.asarray(p["median_absolute_difference_mm"], float)
        for b in data["branches"].values()
        for p in b.get("heatmap", {}).values()
    ]
    vmax = max((float(a[np.isfinite(a)].max()) for a in finite if np.isfinite(a).any()), default=1)
    for index, (branch_id, branch) in enumerate(data["branches"].items()):
        pair = axes[index]
        if icc:
            _icc(pair, branch)
        elif heatmap:
            _heatmap(figure, pair, branch, max(vmax, 1))
        else:
            _angles(pair, branch, set(data["visible_trial_ids"]), absolute,
                    data.get("_direction_sign_flags", {}).get(branch_id))
        for ax in pair:
            if n > 1:
                ax.set_title(f"{branch_id} · {ax.get_title()}", fontsize=10)
            _style(ax)
    if icc:
        notes = [
            "Separate within-modality ICC estimates, not IMU–Video agreement or accuracy. "
            "95% F intervals are assumption-limited.",
            "IMU: model tangent end − start. Video: observed-centre geometric tangent endpoint rotation; "
            "different spatial support, not holder orientation.",
            "Same sensor targets; S8 excluded. n = complete trials for each estimate. "
            "Video uses signed principal rotations (−180°, 180°); ambiguous half-turns excluded.",
            "Undefined groups retained individually; "
            "full series/direction/metric/trial reasons are included in exported figure data.",
        ]
    elif heatmap:
        notes = [
            "Chronological phase: 0% recorded start; 100% recorded end. "
            "Displacements are relative to each modality’s trial-start position.",
            "Pair differences before taking medians. Grey cells = unavailable; "
            "per-cell paired counts are exported. No unmatched trials contribute.",
            "S8 zero is imposed by anchoring. "
            "Magnitude disagreement does not measure directional/vector error or independent accuracy.",
        ]
    else:
        notes = [
            "Each trial uses its own modality’s other series/direction peers. "
            "All eligible IMU trials retained; Video only where available.",
            "IMU and Video summaries may use different populations; "
            "not direct IMU–Video error. Missing Video is not zero.",
            "E→F phase retained: extension recorded start is at 100%. "
            "Trial IQR/P95 are descriptive, not confidence intervals."
            if absolute
            else "Chronological phase: 0% recorded start; 100% recorded end. "
            "No sign flip or re-zeroing; signed medians can cancel deviations.",
            "IMU model-tangent versus Video centre-chord angles: different spatial support, not accuracy. "
            "Hidden traces do not change statistics.",
        ]
    from .figure_presentation import add_figure_footnote

    for i, note in enumerate(notes):
        add_figure_footnote(figure, 0.05, (1.00 - 0.23 * i) / height, note, fontsize=8, color=MUTED)
    return figure
