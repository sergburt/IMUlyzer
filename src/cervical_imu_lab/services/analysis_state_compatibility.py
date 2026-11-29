"""Retired Analysis views are history, not executable figure selections."""

from collections.abc import Mapping

RETIRED_EXPERIMENTAL_IDS = frozenset({
    "experimental_angle_phase", "experimental_angle_disagreement",
    "experimental_angle_grid", "experimental_angle_endpoint",
    "experimental_angle_endpoint_gap", "experimental_angle_rmse",
    "experimental_angle_loto", "experimental_angle_loto_absolute",
    "experimental_angle_loto_rmse",
})


def active_analysis_state(state):
    """Copy only changed UI fields; never mutate source bindings or saved evidence.

    Accept precisely the retired family, not arbitrary unknown future figure IDs.
    Preserve standard selections, explicit empty checklists and source revisions.
    """
    if not isinstance(state, Mapping):
        return state
    result = dict(state)
    retired_view = state.get("view") == "experimental"
    if retired_view:
        result["view"] = "explore"
    choices = state.get("figure_choices")
    if isinstance(choices, Mapping):
        result["figure_choices"] = {
            home: figure for home, figure in choices.items()
            if not isinstance(figure, str) or figure not in RETIRED_EXPERIMENTAL_IDS
        }
    enabled = state.get("enabled_figure_ids")
    if isinstance(enabled, list):
        remaining = [figure for figure in enabled if figure not in RETIRED_EXPERIMENTAL_IDS]
        if enabled and not remaining:
            from .analysis_catalogue import DEFAULT_FIGURES

            remaining = sorted(DEFAULT_FIGURES)
        result["enabled_figure_ids"] = remaining
    for key in ("preview", "scientific_numerical_state"):
        value = state.get(key)
        if retired_view or (isinstance(value, Mapping) and (
            value.get("view") == "experimental" or value.get("figure_id") in RETIRED_EXPERIMENTAL_IDS
        )):
            result[key] = None
    return result
