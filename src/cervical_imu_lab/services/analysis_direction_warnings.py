"""Presentation of exact saved IMU sign checks; never change numerical evidence.

Read flags from the validated RUN, including for older frozen comparison profiles
which did not carry them. This leaves historical figure-data hashes readable.
"""

import textwrap

import numpy as np

from .estimator_branches import iter_estimator_branches
from .figure_presentation import add_figure_footnote, figure_footnotes_enabled

WARNING_COLOR = "#B91C1C"
RENDER_POLICY = "source-reviewed-direction-marks-compact-chains-v4"

# Investigator confirmation, 2026-09-24: hyperextension before flexion does
# not make this a mislabeled trial. Bind the review to immutable input bytes,
# never to an E3_5 label in an unrelated dataset. This is not an IMU sign pass.
_DIRECTION_REVIEWS = {
    ("E3_5", "5f4f6dbeb3bd1c9ff3b8ff5dc19a155ef4b97ccf10f6f4d455858dfc2c8ee92e",
     "extension_to_flexion"): {
        "confirmed_direction": "flexion",
        "reviewed_on": "2026-09-24",
        "basis": "Investigator confirmed flexion with preceding accidental hyperextension",
        "presentation": "normal; no exclusion, sign correction or numerical diagnostic override",
    },
}


def direction_reviews(result, analysis=None):
    """Source-scoped human direction review, separate from angular diagnostics."""
    sources = iter_estimator_branches(result) if analysis and analysis.estimator_branch_ids else {"primary": result}
    cohort = analysis.cohort_trial_ids if analysis else tuple(result.trial_series)
    reviews = {}
    for branch, source in sources.items():
        if analysis and analysis.estimator_branch_ids and branch not in analysis.estimator_branch_ids:
            continue
        summaries = source.diagnostics.get("per_trial_summary", {})
        reviews[branch] = {}
        for trial in cohort:
            row = summaries.get(trial, {})
            key = (trial, row.get("source_sha256"), row.get("direction"))
            if key in _DIRECTION_REVIEWS:
                reviews[branch][trial] = {**_DIRECTION_REVIEWS[key], "source_sha256": key[1]}
    return reviews


def presentation_direction_flags(result, analysis=None, *, corrected=False):
    """Suppress reviewed direction *marks*, without declaring a sign-test pass."""
    flags = saved_direction_flags(result, analysis, corrected=corrected)
    for branch, rows in direction_reviews(result, analysis).items():
        for trial in rows:
            flags[branch][trial] = None
    return flags


def saved_direction_flags(result, analysis=None, *, corrected=False):
    cohort = analysis.cohort_trial_ids if analysis else tuple(result.trial_series)
    sources = (
        {
            key: value
            for key, value in iter_estimator_branches(result).items()
            if key in analysis.estimator_branch_ids
        }
        if analysis and analysis.estimator_branch_ids
        else {"primary": result}
    )
    flags = {}
    for branch, source in sources.items():
        summaries = source.diagnostics.get("per_trial_summary", {})
        flags[branch] = {}
        for trial in cohort:
            value = summaries.get(trial, {}).get("gross_direction_sign_consistent")
            flags[branch][trial] = bool(value) if isinstance(value, (bool, np.bool_)) else None
            if corrected:
                from .direction_sign import corrected_diagnostic

                flags[branch][trial] = corrected_diagnostic(source, trial)[1]
    return flags


def flagged(data, branch, trial):
    return data.get("_direction_sign_flags", {}).get(branch, {}).get(trial) is False


def add_direction_notice(figure, flags, reviews=None):
    """Retain diagnostics and optionally reserve a printed footer strip.

    All cohort flags remain available even if a trace or the footer is hidden:
    hiding marks does not remove the trial from the summary. Unknown is not a pass.
    """
    figure._direction_sign_diagnostics = flags
    figure._direction_reviews = reviews or {}
    unresolved = {b: {t: v for t, v in rows.items() if t not in (reviews or {}).get(b, {})}
                  for b, rows in flags.items()}
    failed = {b: [t for t, value in rows.items() if value is False] for b, rows in unresolved.items()}
    unknown = {b: [t for t, value in rows.items() if value is None] for b, rows in unresolved.items()}
    lines = []
    if any(failed.values()):
        lines.append(
            "Direction-sign warning — saved IMU check; no sign correction or warning-based exclusion."
        )
        lines.extend(f"{b}: {', '.join(names)}" for b, names in failed.items() if names)
    if any(unknown.values()):
        lines.append(
            "Direction-sign check unavailable (not a pass): "
            + "; ".join(f"{b}: {', '.join(names)}" for b, names in unknown.items() if names)
        )
    if not lines:
        return figure
    if any(failed.values()):
        lines.append(
            "Red individual IMU / paired-difference marks identify flagged trials where shown; "
            "summary colours and statistics are unchanged."
        )
    width, height = figure.get_size_inches()
    wrap_width = max(35, int(width * 13))
    lines = [part for line in lines for part in textwrap.wrap(line, wrap_width)]
    if not figure_footnotes_enabled():
        note = add_figure_footnote(
            figure, 0.07, 0.10 / height, "\n".join(lines), fontsize=8, va="bottom",
            color=WARNING_COLOR if any(failed.values()) else "#64748B",
        )
        note.set_gid("saved-direction-sign-notice")
        figure._analysis_warnings = [*getattr(figure, "_analysis_warnings", ()), *lines]
        return figure
    band = 0.18 + len(lines) * 0.155
    positions = [(ax, ax.get_position(original=True).frozen()) for ax in figure.axes]
    texts = [(t, t.get_position()) for t in figure.texts if t.get_transform() is figure.transFigure]
    legends = [
        (leg, leg.get_bbox_to_anchor().transformed(figure.transFigure.inverted()).frozen())
        for leg in figure.legends
    ]
    figure.set_size_inches(width, height + band)
    for ax, box in positions:
        ax.set_position(
            [
                box.x0,
                (box.y0 * height + band) / (height + band),
                box.width,
                box.height * height / (height + band),
            ]
        )
    for text, (x, y) in texts:
        text.set_position((x, (y * height + band) / (height + band)))
    for legend, box in legends:
        legend.set_bbox_to_anchor(
            (
                box.x0,
                (box.y0 * height + band) / (height + band),
                box.width,
                box.height * height / (height + band),
            ),
            transform=figure.transFigure,
        )
    note = figure.text(
        0.07,
        0.10 / (height + band),
        "\n".join(lines),
        fontsize=8,
        va="bottom",
        color=WARNING_COLOR if any(failed.values()) else "#64748B",
        linespacing=1.35,
    )
    note.set_gid("saved-direction-sign-notice")
    figure._analysis_warnings = [*getattr(figure, "_analysis_warnings", ()), *lines]
    return figure
