"""Approved Style 3 presentation; never changes stored scientific measurements.

Photographs are illustrative frozen Public-study examples, not per-trial frames.
The source renderer remains responsible for cohort selection and statistics.
"""

import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

VERSION = "approved-article-20261108-v1"
IDS = frozenset({"comparison_chain_postures", "geometry_retained_postures",
                 "geometry_trial_scores_full_range", "geometry_location_scores_full_range"})


def apply_approved_artwork(fig):
    fid = getattr(fig, "_analysis_figure_id", "")
    profile = json.loads(getattr(fig, "_analysis_style", "") or "{}")
    if (fid not in IDS or profile.get("name") != "Style 3"
            or getattr(fig, "_analysis_branch_count", 1) != 1):
        return False
    if getattr(fig, "_approved_article_version", None) == VERSION:
        return True
    if fid == "comparison_chain_postures":
        _chains(fig)
    elif fid == "geometry_retained_postures":
        _postures(fig)
    elif fid == "geometry_trial_scores_full_range":
        _median_connections(fig)
    else:
        _locations(fig)
    from matplotlib.text import Text
    for text in fig.findobj(match=Text):
        text.set_fontfamily([profile.get("font_family", "Arial"), "DejaVu Sans"])
    fig._approved_article_version = VERSION
    return True


def _clear_header(fig):
    for item in [*fig.legends, *fig.texts]:
        if item is fig._suptitle:
            item.set_visible(False)
        else:
            item.remove()


def _chains(fig):
    _clear_header(fig)
    fig.set_size_inches(180 / 25.4, 192 / 25.4)
    imu, video = "#0072b2", "#d55e00"
    for index, ax in enumerate(fig.axes):
        chains = [line for line in ax.lines if len(line.get_xdata()) == 8]
        for k, line in enumerate(chains):
            is_video, median = k % 2 == 1, k >= len(chains) - 2
            color = video if is_video else imu
            line.set(color=color, linestyle="--" if is_video else "-",
                     linewidth=1.65 if median else .55, alpha=1 if median else .28,
                     marker="s" if is_video else "o", markersize=3.1 if median else 1.5,
                     markerfacecolor="white" if is_video else color, markeredgecolor=color,
                     markeredgewidth=.8 if median else .35, zorder=4 if median else 2)
        ax.set_title(("Flexion start", "Flexion end", "Extension start", "Extension end")[index],
                     fontsize=9, pad=8, color="#29353d")
        ax.set_xlabel("Anterior position (mm)", fontsize=9, color="#29353d", labelpad=5)
        ax.set_ylabel("Cranial position (mm)", fontsize=9, color="#29353d", labelpad=5)
        ax.tick_params(labelsize=8, colors="#52616b", width=.5, length=2.5)
        ax.grid(True, color="#e6ecef", linewidth=.5)
        for spine in ax.spines.values():
            spine.set(color="#b6c2c9", linewidth=.55)
        ax.set_aspect("equal", adjustable="box")
    # layout_article uses explicit axes positions; restore the approved grid.
    grid = fig.add_gridspec(2, 2, left=.115, right=.985, bottom=.075, top=.91,
                           wspace=.30, hspace=.30)
    for i, ax in enumerate(fig.axes):
        ax.set_position(grid[i // 2, i % 2].get_position(fig))
    handles = []
    for label, color, ls, marker, median in (
        ("IMU recordings", imu, "-", "o", False), ("Video recordings", video, "--", "s", False),
        ("IMU median", imu, "-", "o", True), ("Video median", video, "--", "s", True),
    ):
        handles.append(Line2D([], [], color=color, ls=ls, marker=marker, ms=3,
                              mfc="white" if marker == "s" else color,
                              lw=1.65 if median else .6, alpha=1 if median else .4, label=label))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.54, .985), ncol=2,
               fontsize=8, frameon=False, columnspacing=2.2, handlelength=2.6)


def _postures(fig):
    from PIL import Image

    axes = list(fig.axes)
    _clear_header(fig)
    width, height = 180, 117.4
    fig.set_size_inches(width / 25.4, height / 25.4)
    for ax in axes:
        row = ("flexion", "extension").index(ax._movement_direction)
        col = (8, 4, 3, 2).index(ax._retained_count)
        ax.set_position([(49 + (100 / 3) * col) / width, (64.4 - 51.4 * row) / height,
                         26 / width, 33 / height])
        ax.set_title(f"{ax._retained_count} retained\nnodes", fontsize=9, pad=5, color="#143b51")
        ax.set_xlabel("Anterior position\n(mm)", fontsize=8, labelpad=3)
        ax.set_ylabel("Cranial position (mm)" if col == 0 else "", fontsize=8, labelpad=3)
        ax.tick_params(axis="both", labelsize=8, length=2, width=.45, pad=2, colors="#4c667b")
        ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100])
        ax.grid(True, color="#e4ecf3", linewidth=.4)
        for spine in ax.spines.values():
            spine.set_color("#cddbe9"); spine.set_linewidth(.5)
        for line in ax.lines:
            line.set_linewidth(.75 if (line.get_gid() or "").startswith("retained") else .6)
            line.set_markersize(2); line.set_markeredgewidth(.5)
        flexion = row == 0
        arrow = FancyArrowPatch((.36, .78) if flexion else (.66, .59),
                                (.62, .60) if flexion else (.39, .73), transform=ax.transAxes,
                                connectionstyle="arc3,rad=" + ("-0.25" if flexion else "0.25"),
                                arrowstyle="-|>", mutation_scale=10, linewidth=1.5,
                                color="#2c75b9", zorder=8)
        ax.add_patch(arrow)
    fig.canvas.draw()
    photos = Path(__file__).resolve().parents[1] / "resources" / "article"
    for row, name in enumerate(("Flexion", "Extension")):
        with Image.open(photos / f"{name.lower()}.png") as source:
            im = source.copy()
        if row == 1:
            im = im.crop((13, 0, im.width, im.height))
        plot = axes[row * 4]
        body = plot.get_position()
        pw = body.height * height * im.width / im.height
        label = plot.yaxis.label.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        left = label.x0 - (2.5 + pw) / width
        photo = fig.add_axes([left, body.y0, pw / width, body.height])
        photo.imshow(im); photo.axis("off")
        title = plot.title.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.text(2 / width, (title.y0 + title.y1) / 2, name, fontsize=9, fontweight="bold",
                 color="#143b51", ha="left", va="center")
    handles = [Line2D([], [], color=c, marker=m, mfc="white" if m == "o" else c,
                      lw=w, ms=2, ls=ls, label=label) for c, m, w, ls, label in (
        ("#2c75b9", "o", .75, "-", "Retained nodes at movement start"),
        ("#d47b19", "^", .75, "-", "Retained nodes at movement end"),
        ("#123c67", "", .6, "--", "Reference at movement start"),
        ("#753f09", "", .6, "--", "Reference at movement end"))]
    fig.legend(handles=handles, ncol=2, loc="upper center", bbox_to_anchor=(.55, .997),
               frameon=False, fontsize=8, handlelength=2, columnspacing=1.6, labelcolor="#143b51")


def _median_connections(fig):
    data = fig._geometry_artwork_data
    branch = next(iter(data["branches"].values()))
    for ax, direction in zip(fig.axes, ("flexion", "extension"), strict=True):
        trials = [r for r in branch["groups"][direction]["trials"] if r["complete"]]
        if not trials:
            continue
        medians = [float(np.median([r["configs"][str(n)]["score"] for r in trials])) for n in range(2, 9)]
        line, = ax.plot(range(7), medians, color="#17384b", lw=.8, zorder=2.5)
        line.set_gid("geometry-median-connection")
        labels = [t for t in ax.texts if t.get_gid() == "geometry-score-label"]
        for text, median in zip(labels, medians, strict=True):
            text.set_text(f"{median:.1f}")


def _locations(fig):
    from .analysis_geometry_rendering import COLORS

    data = fig._geometry_artwork_data
    branch = next(iter(data["branches"].values()))
    limits = fig.axes[0].get_ylim()
    # Recreate artists from the same frozen per-trial values, only reordering S7..S2.
    for ax in list(fig.axes):
        fig.delaxes(ax)
    _clear_header(fig)
    fig.set_size_inches(180 / 25.4, 103 / 25.4)
    grid = fig.add_gridspec(1, 2, left=.07, right=.985, bottom=.115, top=.795, wspace=.19)
    for col, direction in enumerate(("flexion", "extension")):
        ax = fig.add_subplot(grid[0, col])
        trials = [r for r in branch["groups"][direction]["trials"] if r["complete"]]
        for node in range(2, 8):
            for k, n in enumerate(range(2, 9)):
                x = node + (k - 3) * .095
                values = np.array([r["configs"][str(n)]["local_scores"][7-node] for r in trials])
                for i, (r, value) in enumerate(zip(trials, values, strict=True)):
                    if r["trial_id"] not in data["visible_trial_ids"]:
                        continue
                    line, = ax.plot(x + ((i % 9) - 4) * .0045, value,
                                    marker={8:"o",7:"v",6:"P",5:"^",4:"o",3:"s",2:"D"}[n],
                                    linestyle="none", color=COLORS[n], markersize=2.2,
                                    alpha=.65, markeredgewidth=.65, zorder=3)
                    line.set_gid(f"geometry-trial:{r['trial_id']}")
                    flags = data.get("_direction_sign_flags", {}).get(next(iter(data["branches"])), {})
                    if flags.get(r["trial_id"]) is False:
                        ax.plot(x + ((i % 9) - 4) * .0045, value, marker="x",
                                color="#b91c1c", ms=3, ls="none", zorder=5)
                if len(values):
                    ax.boxplot(values, positions=[x], widths=.065, showfliers=False, manage_ticks=False,
                               patch_artist=True, boxprops={"facecolor":COLORS[n],"edgecolor":COLORS[n],"alpha":.18,"linewidth":.55},
                               medianprops={"color":COLORS[n],"linewidth":.65}, whiskerprops={"color":COLORS[n],"linewidth":.55},
                               capprops={"color":COLORS[n],"linewidth":.55})
        ax.axhline(0, color="#6c8394", ls=":", lw=.55)
        ax.set_xticks(range(2,8), [f"S{i}" for i in range(2,8)])
        ax.set_xlim(1.48,7.52); ax.set_ylim(limits)
        ax.set_xlabel("Sensor node", fontsize=9, color="#173c50", labelpad=4)
        ax.set_ylabel("RMS omission distance (mm)", fontsize=9, color="#173c50", labelpad=4)
        ax.set_title(direction.capitalize(), fontsize=9, color="#173c50", pad=9)
        ax.tick_params(axis="both", labelsize=8, colors="#597083", length=2, width=.6, pad=3)
        ax.set_axisbelow(True); ax.grid(color="#e5ecf2", linewidth=.6)
        for spine in ax.spines.values():
            spine.set_color("#d7e2ed"); spine.set_linewidth(.6)
    handles = [Line2D([], [], color=COLORS[n] if n<8 else "#6c8394", lw=1.1 if n<8 else .8,
                      ls="-" if n<8 else ":", label=f"{n} retained nodes" if n<8 else "8 node reference") for n in range(2,9)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51,.975), ncol=4, frameon=False,
               fontsize=8, labelcolor="#173c50", columnspacing=1.2, handlelength=2, handletextpad=.5)
