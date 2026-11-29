"""Physical Style 3 typography and preserved pre-update stroke scales."""

from .analysis_catalogue import FIGURE_NUMBERS, FULL_RANGE_GEOMETRY

# Original insertion/reference widths (mm), retained only to preserve strokes.
_AUDIT_WIDTHS = {
    "A1": (168.9100, 293.6275),
    "A2": (168.9100, 290.0080),
    "A4": (151.1300, 228.5083),
    "A11": (168.9100, 241.5364),
    "A12": (168.9100, 295.6066),
    "A13": (161.2900, 338.0564),
    "A14": (161.2900, 297.5116),
    "A15": (168.9100, 289.8175),
    "A16": (168.9100, 290.0080),
    "A25": (161.2900, 325.7606),
    "A32": (168.9100, 306.0615),
    "A33": (160.0200, 349.1731),
    "A35": (160.0200, 288.6810),
    "A36": (161.2900, 288.6810),
    "S1": (168.9100, 300.2939),
    "S2": (161.2900, 273.9993),
    "S3": (161.2900, 361.2023),
    "S4": (168.9100, 258.9520),
}

_AUDIT_WIDTHS.update({FIGURE_NUMBERS[fid]: _AUDIT_WIDTHS[FIGURE_NUMBERS[base]]
                      for fid, base in FULL_RANGE_GEOMETRY.items()})

# Keep the earlier printed stroke/marker dimensions independently of the new
# canvas width. The user explicitly deferred the journal's 2 pt line change.
STROKE_SCALES = {code: width / reference for code, (width, reference) in _AUDIT_WIDTHS.items()}
POINT_SIZES = dict(title=12, panel=9, label=9, tick=8, legend=8, annotation=8)
ARTICLE_WIDTH_MM = 180.0
ARTICLE_FONTS = {
    code: tuple(POINT_SIZES.values()) for code in (*FIGURE_NUMBERS.values(), "S1", "S2", "S3", "S4")
}
ARTICLE_WIDTHS = {
    code: (ARTICLE_WIDTH_MM, _AUDIT_WIDTHS.get(code, (180, 300))[1])
    for code in ARTICLE_FONTS
}

