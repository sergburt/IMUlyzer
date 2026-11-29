"""Shared artwork typography, independent of Qt controls and numerical data."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def figure_font():
    """Discover newly installed Helvetica even with an older Matplotlib cache.

    Register installed files only; never copy licensed fonts into the project.
    Resolve once per process, not once per figure or session content check.
    """
    from matplotlib import font_manager

    known = {str(Path(f.fname).resolve()) for f in font_manager.fontManager.ttflist}
    for filename in sorted(font_manager.findSystemFonts()):
        if "helvetica" in Path(filename).name.lower() and str(Path(filename).resolve()) not in known:
            font_manager.fontManager.addfont(filename)
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((name for name in ("Helvetica LT", "Helvetica", "Arial") if name in available),
                  "DejaVu Sans")
    files = tuple(sorted(
        (str(f.fname), Path(f.fname).stat().st_size, Path(f.fname).stat().st_mtime_ns)
        for f in font_manager.fontManager.ttflist if f.name == family
    ))
    return family, files


def typography_identity():
    from .analysis_artwork_style import VERSION
    from .analysis_styles import RENDER_VERSION
    from .figure_layout import LAYOUT_VERSION
    return (
        "figure-typography-v3-symbol-fallback-clean-titles",
        LAYOUT_VERSION, VERSION, RENDER_VERSION, *figure_font(),
    )


def apply_figure_typography(figure):
    """Style all text, including ticks, legends, colourbars and annotations.

    Do not change global rcParams: background generation and Qt rendering may
    coexist. Tick creation copies the styled first tick's font properties.
    Sizes, weights, italics, visibility and scientific warning marks are retained.
    """
    from matplotlib.text import Text

    # The approved physical layout is already fully styled. Repeated export
    # preparation must not resize its legend, photo axes, arrows or labels.
    from .approved_article_artwork import VERSION, apply_approved_artwork
    if getattr(figure, "_approved_article_version", None) == VERSION:
        return figure

    from .figure_presentation import clean_artwork_title

    clean_artwork_title(figure)
    analysis = hasattr(figure, "_analysis_figure_id")
    if analysis:
        from .analysis_artwork_style import style_analysis
        style_analysis(figure)
    family, _ = figure_font()
    if analysis:
        from .analysis_styles import apply_profile
        profile = apply_profile(figure)
        if profile:
            family = profile["font_family"]
    # Helvetica LT does not contain every scientific symbol (e.g. E→F).
    # Matplotlib falls back per missing glyph, not for the whole label.
    families = [family] if family == "DejaVu Sans" else [family, "DejaVu Sans"]
    for text in figure.findobj(match=Text):
        text.set_fontfamily(families)
    figure._figure_font_family = family
    from .figure_layout import compact_figure_header

    if analysis:
        from .article_figure_layout import layout_article
        if layout_article(figure):
            apply_approved_artwork(figure)
            return figure
        from .analysis_artwork_style import layout_analysis
        from .analysis_styles import (
            position_group_labels,
            space_publication_heatmaps,
            space_sensitivity_panels,
        )
        position_group_labels(figure)
        space_sensitivity_panels(figure)
        space_publication_heatmaps(figure)
        layout_analysis(figure)
    else:
        compact_figure_header(figure)
    return figure
