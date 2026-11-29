"""One retained-posture artwork for Analysis, Publication and file export."""

import textwrap

import numpy as np
from matplotlib.lines import Line2D

from .analysis_geometry import ORDER
from .analysis_catalogue import FULL_RANGE_GEOMETRY
from .analysis_artwork_style import analysis_legend
from .analysis_geometry_rendering import INK, MUTED, empty, style
from .figure_presentation import add_figure_footnote

FIGURE_ID = "geometry_retained_postures"


def draw_retained_postures(figure, data):
    # Frozen old specifications retain their original replay semantics/artwork.
    legacy = data.get("retained_reconstruction_schema") == 1
    layouts = {int(n): tuple(ORDER.index(s) for s in ids)
               for n, ids in data["configurations"].items()}
    full_range = data["figure_id"] in FULL_RANGE_GEOMETRY
    layouts = {n: layouts[n] for n in (range(2, 9) if full_range else (8, 4, 3, 2))}
    blocks = 2 if full_range else 1
    branches = list(data["branches"].values())
    height = 3.2 + 6.5 * len(branches) * blocks
    figure.set_size_inches(15, height)
    figure.suptitle("Median start and end postures",
                   x=.065, y=1 - .2 / height, ha="left", fontsize=21, fontweight="bold", color=INK)
    start, end, refstart, refend = "#2c75b9", "#d47b19", "#123c67", "#753f09"
    handles = [
        Line2D([], [], color=start, marker="o", mfc="white", lw=2, label="Start · retained sensors"),
        Line2D([], [], color=end, marker="^", lw=2, label="End · retained sensors"),
        Line2D([], [], color=refstart, ls="--", label="Start · saved 8-sensor reference"),
        Line2D([], [], color=refend, ls="--", label="End · saved 8-sensor reference"),
    ]
    analysis_legend(figure, handles=handles, loc="upper left", bbox_to_anchor=(.06, 1 - .95 / height),
                  ncol=2, frameon=False, fontsize=10, labelcolor=INK)
    grid = figure.add_gridspec(2 * len(branches) * blocks, 4, left=.075, right=.98,
                              top=1 - 1.8 / height, bottom=1.6 / height, wspace=.32, hspace=.44)
    warnings = []
    for bi, branch in enumerate(branches):
        warnings.extend(f"{branch['label']} · {e['trial_id']}: {e['reason']}" for e in branch["excluded"])
        values = [np.asarray(g["reference" if legacy else "endpoints"], float).reshape(-1, 2)
                  for g in branch["groups"].values()]
        if legacy:
            values += [np.asarray(p, float).reshape(-1, 2) for g in branch["groups"].values()
                       for p in g["postures"].values()]
        values = np.concatenate(values)
        finite = values[np.isfinite(values).all(axis=1)]
        for row, direction in enumerate(("flexion", "extension")):
            group = branch["groups"][direction]
            paired_n = group["n" if legacy else "posture_n"]
            for col, count in enumerate(layouts):
                ax = figure.add_subplot(grid[2 * blocks * bi + 2 * (col // 4) + row, col % 4])
                ax._retained_count = count
                ax._movement_direction = direction
                style(ax)
                if paired_n:
                    reference = np.asarray(group["reference" if legacy else "endpoints"], float)
                    points = (np.asarray(group["postures"][str(count)], float) if legacy
                              else reference[:, list(layouts[count])])
                    for state, color, refcolor, marker in ((0, start, refstart, "o"), (1, end, refend, "^")):
                        line, = ax.plot(points[state, :, 0], points[state, :, 1], color=color,
                                        lw=2.4, marker=marker, ms=4, mfc="white" if state == 0 else color)
                        line.set_gid(f"retained-posture:{count}:{state}")
                        line, = ax.plot(reference[state, :, 0], reference[state, :, 1],
                                        color=refcolor, lw=1.5, ls="--")
                        prefix = "saved-discrete-reference" if legacy else "saved-position-reference"
                        line.set_gid(f"{prefix}:{state}")
                else:
                    empty(ax, "No eligible paired endpoints")
                if len(finite):
                    lo, hi = finite.min(axis=0), finite.max(axis=0)
                    pad = max(5., float(np.max(hi - lo)) * .05)
                    ax.set_xlim(lo[0] - pad, hi[0] + pad)
                    ax.set_ylim(lo[1] - pad, hi[1] + pad)
                ax.set_aspect("equal", adjustable="box")
                ax.set_title(f"{count} sensors · {count - 1} segment{'s' if count > 2 else ''}",
                             color=INK, fontsize=11)
                ax.set_xlabel("Anterior +X (mm)")
                if col % 4 == 0:
                    ax.set_ylabel(
                        f"{branch['label']} · {direction.capitalize()} · n={paired_n}\nCranial +Y (mm)")
    excluded = sum(len(b["excluded"]) for b in branches)
    footer = [
        "Solid: retained-only straight links. "
        "Dashed: actual saved eight-sensor discrete baseline, not ground truth.",
        "Coordinate-wise trial medians after separate reconstruction; same complete trials for all counts. "
        "Start/end are chronological; extension is not reversed.",
        "Layouts: 4 = S8/S6/S4/S1; 3 = S8/S4/S1; 2 = S8/S1. Frozen calibration and orientations; "
        "no raw-IMU/VQF rerun, spatial smoothing or sign correction.",
        f"RUN: {data['run_id']} · Excluded inputs: {excluded} (reasons in data). "
        + "Saved frames: " + "; ".join(f"{b['label']}: {b['frame']}" for b in branches),
    ]
    if not legacy:
        layout_text = "; ".join(f"{n} = {'/'.join(data['configurations'][str(n)])}" for n in (layouts if full_range else (4, 3, 2)))
        footer[:3] = [
            "Solid: straight connectors between retained saved positions. "
            "Dashed: saved eight-sensor position chain, not ground truth.",
            "Coordinate-wise trial medians; same paired start/end trials for all counts, as A37. "
            "Start/end are chronological; extension is not reversed.",
            f"Layouts: {layout_text}. Display-only spatial downsampling; "
            "no reconstruction, orientation recalculation, smoothing or sign correction.",
        ]
    if full_range:
        footer += [data["configuration_policy"]]
    add_figure_footnote(figure, .065, .15 / height, "\n".join(textwrap.fill(s, 175) for s in footer),
                va="bottom", fontsize=8, color=MUTED, linespacing=1.5)
    figure._analysis_warnings = warnings
    return figure
