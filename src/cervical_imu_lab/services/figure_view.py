"""Explicit display-only figure state shared by Analysis and publication/export."""

import math


def capture_view(figure):
    return {
        "schema": 1,
        "axes": [
            {
                "xlim": list(ax.get_xlim()),
                "ylim": list(ax.get_ylim()),
                "lines": [line.get_visible() for line in ax.lines],
            }
            for ax in figure.axes
        ],
    }


def apply_view(figure, state):
    if state.get("schema") != 1 or len(state.get("axes", ())) != len(figure.axes):
        raise ValueError("Exploratory view does not match the scientific figure")
    for ax, saved in zip(figure.axes, state["axes"], strict=True):
        if len(saved.get("lines", ())) != len(ax.lines):
            raise ValueError("Exploratory curve selection does not match the scientific figure")
        for name in ("xlim", "ylim"):
            limits = saved.get(name, ())
            if len(limits) != 2 or not all(math.isfinite(x) for x in limits) or limits[0] == limits[1]:
                raise ValueError("Invalid exploratory axis limits")
        ax.set_xlim(saved["xlim"])
        ax.set_ylim(saved["ylim"])
        for line, visible in zip(ax.lines, saved["lines"], strict=True):
            if type(visible) is not bool:
                raise ValueError("Invalid exploratory curve visibility")
            line.set_visible(visible)
