"""Stable presentation numbers; scientific IDs and evidence hashes do not change."""

from .analysis_catalogue import FIGURE_NUMBERS as ANALYSIS_FIGURE_NUMBERS
from .analysis_grid_blocks import GRID_BLOCKS


def analysis_figure_label(figure_id, title):
    number = (GRID_BLOCKS[figure_id].supplementary_code if figure_id in GRID_BLOCKS
              else ANALYSIS_FIGURE_NUMBERS.get(figure_id))
    return f"{number} · {title}" if number else title


def analysis_navigation_label(figure_id, title):
    """In-app child numbers only; publication labels and identities stay stable."""
    if figure_id in GRID_BLOCKS:
        number = GRID_BLOCKS[figure_id].code.replace("-", ".")
        return f"{number} · {title}"
    return analysis_figure_label(figure_id, title)


def export_figure_folder(figure_id, title, style=""):
    """Use the exported profile's title, never the current UI's mutable style."""
    import json
    import re

    profile = json.loads(style) if style else {}
    title = profile.get("figures", {}).get(figure_id, {}).get("title") or title
    if figure_id in {"S1", "S2", "S3", "S4"}:
        label = f"{figure_id} · {title}" if style else figure_id
    else:
        label = analysis_figure_label(figure_id, title)
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "–", label).rstrip(" .")


def supplementary_export_folder(artifact):
    import json

    spec = json.loads(dict(artifact.files)["specification.json"])
    return export_figure_folder(artifact.figure_id, spec["title"], spec.get("figure_style", ""))
