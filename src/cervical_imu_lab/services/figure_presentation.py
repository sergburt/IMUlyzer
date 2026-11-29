"""Private-workflow artwork policy; never an approval or numerical-data policy.

The sole-user workflow omits administrative notices from artwork. Keep their
underlying evidence status in specifications, data and manifests. Restore this
switch when the distribution workflow is reinstated.
"""

import re

SHOW_FIGURE_METADATA = False
SHOW_FIGURE_FOOTNOTES = False


def clean_artwork_title(figure):
    """Omit catalogue prefixes only in artwork; selectors and IDs stay stable."""
    title = getattr(figure, "_suptitle", None)
    if title is not None:
        title.set_text(re.sub(r"^A\d+\s*[·:—–-]\s*", "", title.get_text()))


def figure_footnotes_enabled():
    return SHOW_FIGURE_FOOTNOTES


def add_figure_footnote(figure, *args, **kwargs):
    """Retain explanatory text for inspection without printing it in artwork.

    Axis labels, legends and warning marks use their normal rendering paths.
    Invisible artists are omitted from raster/vector exports as well as previews.
    """
    note = figure.text(*args, **kwargs)
    note.set_gid("figure-footnote")
    note.set_visible(figure_footnotes_enabled())
    return note


def figure_metadata_enabled():
    return SHOW_FIGURE_METADATA


def add_figure_metadata(figure, *args, **kwargs):
    """Add optional provenance/status decoration, not chart labels or data."""
    if figure_metadata_enabled():
        return figure.text(*args, **kwargs)
    return None
