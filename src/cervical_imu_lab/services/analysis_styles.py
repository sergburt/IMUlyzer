"""Serializable artwork profiles. Never transform scientific values or limits."""

import json
import re

from matplotlib.ticker import Formatter

from .analysis_grid_blocks import GRID_BLOCKS, grid_parent
from .analysis_catalogue import FULL_RANGE_GEOMETRY

VERSION = "analysis-profiles-v1"
RENDER_VERSION = "publication-v12-approved-four-figures-E-labels"
IQR_GREEN, IQR_FILL, IQR_EDGE = "#29966a", "#add9be", "#579e77"

# Unspecified figures retain their established metric names and geometry.
TITLES = {
    "comparison_angle_phase": "External angle trajectories",
    "comparison_angle_disagreement": "External angle differences during movement",
    "comparison_angle_grid": "Individual external angle trajectories",
    "comparison_chain_postures": "External chain configurations",
    "comparison_chain_grid": "Individual external chain configurations",
    "endpoint_angle_combined": "Endpoint external angle changes",
    "comparison_endpoint_disagreement": "Paired endpoint angle differences",
    "sensor_displacement_combined": "Endpoint displacement magnitudes",
    "comparison_displacement_disagreement": "Paired endpoint displacement differences",
    "comparison_displacement_phase": "Median displacement profiles",
    "comparison_displacement_phase_disagreement": "Paired displacement differences during movement",
    "sensor_phase_heatmap": "Repeated movement variability",
    "geometry_retained_postures": "Reduced representations of the reconstructed chain",
    "geometry_phase_summary": "Geometric representation loss by phase and location",
    "geometry_trial_scores": "Geometric representation loss over movement",
    "geometry_location_scores": "Geometric representation loss by location",
    "S1": "Parameter sensitivity of external angle change",
    "S2": "External angle ranges across parameter settings",
    "S3": "External angle changes across parameter settings",
    "S4": "Sensitivity to video timing offset",
}
PHASE = "Normalized extension to flexion phase (%)"
CHRONO = "Chronological movement phase (%)"
LABELS = {
    "comparison_angle_phase": (PHASE, "External angle change (degrees)"),
    "comparison_angle_disagreement": (CHRONO, "Angle change difference (degrees)"),
    "comparison_angle_grid": (PHASE, "Angle change and difference (degrees)"),
    "comparison_chain_postures": ("Anterior position (mm)", "Cranial position (mm)"),
    "comparison_chain_grid": ("Anterior position (mm)", "Cranial position (mm)"),
    "endpoint_angle_combined": ("Experiment", "External angle change (degrees)"),
    "comparison_endpoint_disagreement": ("Experiment", "Angle change difference (degrees)"),
    "sensor_displacement_combined": ("Sensor node", "Displacement magnitude (mm)"),
    "comparison_displacement_disagreement": ("Sensor node", "Displacement magnitude difference (mm)"),
    "comparison_displacement_phase": (CHRONO, "Displacement magnitude (mm)"),
    "comparison_displacement_phase_disagreement": (CHRONO, "Displacement magnitude difference (mm)"),
    "sensor_phase_heatmap": (PHASE, "Sensor node"),
    "geometry_retained_postures": ("Anterior position (mm)", "Cranial position (mm)"),
    "geometry_trial_scores": ("Number of retained nodes", "RMS omission distance (mm)"),
    "geometry_location_scores": ("Internal node", "RMS omission distance (mm)"),
    "S1": ("Spatial smoothing weight", "Huber threshold (degrees)"),
    "S2": ("Movement recording", "Endpoint external angle change (degrees)"),
    "S4": ("Video timing offset (ms)", None),
}


TITLES.update({fid: TITLES[base] + " · 2–8 sensors" for fid, base in FULL_RANGE_GEOMETRY.items()})
LABELS.update({fid: LABELS[base] for fid, base in FULL_RANGE_GEOMETRY.items() if base in LABELS})

TITLES.update({fid: b.title for fid, b in GRID_BLOCKS.items()})
LABELS.update({fid: LABELS[b.parent] for fid, b in GRID_BLOCKS.items()})


def editable_profile(name="Custom style", *, publication=False):
    from .figure_typography import figure_font

    sizes = {"title": 15, "panel": 10, "label": 9, "tick": 8, "legend": 8, "annotation": 8}
    if publication:
        # Previously set_title restored Matplotlib's 12 pt panel default.
        # Scale that displayed size, and now apply it explicitly below.
        sizes["panel"] = 12
        sizes = {role: round(size * (1 if role == "title" else 1.15), 2) for role, size in sizes.items()}
    return {
        "schema": VERSION,
        "name": name,
        "wording": "publication" if publication else "legacy",
        "font_family": "Arial" if publication else figure_font()[0],
        "sizes": sizes,
        "colors": {"ink": "#173c50", "muted": "#597083", "grid": "#e5ecf2", "border": "#d7e2ed"},
        "layout": {"gap_inches": 12 / 72, "margin_inches": 14 / 72, "label_pad": 6, "title_pad": 8},
        "line_width_scale": 1.0,
        "marker_size_scale": 1.0,
        "background": "white",
        "color_replacements": {},
        "colormaps": {},
        "show_captions": False,
        "text_replacements": {},
        "figures": (
            {
                fid: {
                    "title": title,
                    **(dict(zip(("xlabel", "ylabel"), LABELS[fid], strict=True)) if fid in LABELS else {}),
                }
                for fid, title in TITLES.items()
            }
            if publication
            else {}
        ),
    }


def builtin_styles():
    from .analysis_catalogue import FIGURE_NUMBERS
    from .article_figure_fonts import ARTICLE_WIDTHS, POINT_SIZES, STROKE_SCALES

    article = editable_profile("Style 3", publication=True)
    article["sizes"] = POINT_SIZES.copy()
    article["layout"]["label_pad"] = 3
    for fid in FIGURE_NUMBERS:
        article["figures"].setdefault(fid, {})
    for fid, config in article["figures"].items():
        code = FIGURE_NUMBERS.get(fid, fid)
        insertion, reference = ARTICLE_WIDTHS[code]
        config.update(article_width_mm=insertion, reference_width_mm=reference,
                      font_units="pt", stroke_scale=STROKE_SCALES.get(code, 1.0), show_title=False)
    return {"Style 1": None, "Style 2": editable_profile("Style 2", publication=True), "Style 3": article}


def encode(profile):
    """Validate and freeze profiles before crossing worker/session boundaries."""
    if profile is None or profile == "":
        return ""
    if isinstance(profile, str):
        profile = json.loads(profile)
    if not isinstance(profile, dict):
        raise ValueError("Figure style must be a JSON object")
    required = set(editable_profile())
    if set(profile) != required or profile["schema"] != VERSION:
        raise ValueError("Unsupported or incomplete figure style")
    if profile["wording"] not in ("legacy", "publication"):
        raise ValueError("Style wording must be legacy or publication")
    if not isinstance(profile["name"], str) or not profile["name"].strip():
        raise ValueError("Style needs a name")
    from matplotlib import font_manager
    from matplotlib.colors import is_color_like

    if not isinstance(profile["font_family"], str):
        raise ValueError("Font family must be text")
    try:
        font_manager.findfont(profile["font_family"], fallback_to_default=False)
    except ValueError as exc:
        raise ValueError(f"Font is not installed: {profile['font_family']}") from exc
    defaults = editable_profile()
    for group in ("sizes", "colors", "layout"):
        if not isinstance(profile[group], dict) or set(profile[group]) != set(defaults[group]):
            raise ValueError(f"Invalid style {group}")
    for value in profile["sizes"].values():
        if type(value) not in (int, float) or not 4 <= value <= 72:
            raise ValueError("Font sizes must be 4–72 points")
    if not all(is_color_like(v) for v in profile["colors"].values()):
        raise ValueError("Invalid style colour")
    if not is_color_like(profile["background"]):
        raise ValueError("Invalid background colour")
    palette = profile["color_replacements"]
    if not isinstance(palette, dict) or not all(
        is_color_like(k) and is_color_like(v) for k, v in palette.items()
    ):
        raise ValueError("Colour replacements must map colours to colours")
    from matplotlib import colormaps

    if not isinstance(profile["colormaps"], dict) or not all(
        isinstance(k, str) and k in colormaps and isinstance(v, str) and v in colormaps
        for k, v in profile["colormaps"].items()
    ):
        raise ValueError("Colormaps must map installed Matplotlib colormap names")
    for key, value in profile["layout"].items():
        if type(value) not in (int, float) or not 0 <= value <= (2 if key.endswith("inches") else 40):
            raise ValueError("Invalid style spacing")
    for key in ("line_width_scale", "marker_size_scale"):
        if type(profile[key]) not in (int, float) or not 0.25 <= profile[key] <= 4:
            raise ValueError("Line and marker scales must be 0.25–4")
    if type(profile["show_captions"]) is not bool:
        raise ValueError("show_captions must be true or false")
    replacements = profile["text_replacements"]
    if not isinstance(replacements, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in replacements.items()
    ):
        raise ValueError("Text replacements must map exact text to text")
    if not isinstance(profile["figures"], dict):
        raise ValueError("figures must be an object keyed by figure ID")
    for config in profile["figures"].values():
        allowed = {"title", "xlabel", "ylabel", "panels", "sizes", "article_width_mm", "reference_width_mm",
                   "font_units", "stroke_scale", "show_title"}
        if not isinstance(config, dict) or set(config) - allowed:
            raise ValueError("Unsupported figure settings")
        if ("article_width_mm" in config) != ("reference_width_mm" in config):
            raise ValueError("Article and reference widths must be specified together")
        for key, value in config.items():
            if key in {"article_width_mm", "reference_width_mm"}:
                if type(value) not in (int, float) or not 50 <= value <= 600:
                    raise ValueError("Figure widths must be 50–600 mm")
            elif key == "show_title":
                if type(value) is not bool:
                    raise ValueError("show_title must be true or false")
            elif key == "font_units":
                if value != "pt":
                    raise ValueError("Physical font units must be pt")
            elif key == "stroke_scale":
                if type(value) not in (int, float) or not .1 <= value <= 4:
                    raise ValueError("Stroke scale must be 0.1–4")
            elif key == "sizes":
                if (not isinstance(value, dict) or set(value) - set(defaults["sizes"])
                        or any(type(v) not in (int, float) or not 4 <= v <= 72 for v in value.values())):
                    raise ValueError("Figure sizes must map known font roles to 4–72 points")
            elif key == "panels":
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    raise ValueError("panels must be a list of titles in axes order")
            elif value is not None and not isinstance(value, str):
                raise ValueError("Figure titles and labels must be text")
    return json.dumps(profile, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def publication_text(text):
    text = re.sub(r"\bInertial\b", "IMU", text, flags=re.I)
    text = re.sub(r"\broot[ -]mean[ -]square\b", "RMS", text, flags=re.I)
    text = re.sub(r"\b(?:Bout|Series|Experiment) ([123])\b", r"E\1", text)
    text = re.sub(r"\bE([123])_(\d+)\b", r"E\1 movement \2", text)
    text = text.replace("Recording bout", "Experiment")
    text = re.sub(r"\b(S[1-8])(?:\s*/\s*|\n)C[0-7]\b", r"\1", text)
    text = re.sub(r"\bC([0-7])\b", lambda m: f"S{int(m[1]) + 1}", text)
    # Artwork-only removal; denominators remain in the evidence exports.
    count = r"\d+(?:\s*[/–−-]\s*\d+)?"
    text = re.sub(r"\d+ IMU / \d+ Video trials", "", text)
    text = re.sub(
        rf"\b(?:IMU|Video|median pairs|cohort|visible traces|paired)\s+n\s*=\s*{count}",
        "", text, flags=re.I,
    )
    text = re.sub(rf"%\s+n\s*=\s*{count}", "", text)
    text = re.sub(rf"\(?\bn\s*=\s*{count}\)?(?: by phase)?", "", text)
    text = re.sub(r"\bn (?:varies by cell|unavailable)\b", "", text)
    text = re.sub(rf"(?:Complete native support: )?\b{count} (?:paired )?trials\b", "", text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip(" ·;/")
        if line and (not lines or line != lines[-1]):
            lines.append(line)
    return "\n".join(lines)


class StyleFormatter(Formatter):
    """Pickleable wrapper preserving scalar offset/locator behaviour."""

    def __init__(self, original, replacements=None, *, publication=True):
        self.original = original
        self.replacements = replacements or {}
        self.publication = publication

    def set_axis(self, axis):
        super().set_axis(axis)
        self.original.set_axis(axis)

    def set_locs(self, locs):
        super().set_locs(locs)
        self.original.set_locs(locs)

    def __call__(self, value, pos=None):
        label = self.original(value, pos)
        if self.publication:
            label = publication_text(label)
        return self.replacements.get(label, label)

    def get_offset(self):
        return self.original.get_offset()


LEGEND_TEXT = {
    "IMU · solid / filled": "IMU reconstruction",
    "Video · dashed / hollow": "Video tracking",
    "IMU median": "IMU median",
    "IMU matched median": "IMU median",
    "Video matched median": "Video median",
    "IMU IQR · 25–75%": "IMU interquartile range",
    "Median IMU − Video": "Median paired difference",
    "Paired-difference IQR · 25–75%": "Interquartile range",
    "IMU − Video": "Paired difference",
    "Start posture": "Movement start",
    "End posture": "Movement end",
    "IMU · flexion": "IMU flexion",
    "IMU · extension": "IMU extension",
    "Video · flexion": "Video flexion",
    "Video · extension": "Video extension",
    "Trial median": "Median across recordings",
    "Trial IQR (25–75%)": "Interquartile range",
    "Saved mapping": "Registered timing",
    "Dot = nominal configuration": "Nominal settings",
    "Line = min–max across configurations": "Range across tested settings",
    "Line = min–max across tested configurations": "Range across tested settings",
    "Median (this direction)": "Median across recordings",
    "8 sensors · zero baseline": "Eight node reference",
    "8 sensors": "Eight node reference",
    "4 sensors": "Four retained nodes",
    "5 sensors": "5 retained nodes",
    "6 sensors": "6 retained nodes",
    "7 sensors": "7 retained nodes",
    "3 sensors": "Three retained nodes",
    "2 sensors": "Two retained nodes",
    "Start · retained sensors": "Retained nodes at movement start",
    "End · retained sensors": "Retained nodes at movement end",
    "Start · saved 8-sensor reference": "Reference at movement start",
    "End · saved 8-sensor reference": "Reference at movement end",
}


def _legends(figure, fid):
    """Rebuild only when removing entries; keep original composite handlers."""
    from .analysis_artwork_style import analysis_legend

    for container in (figure, *figure.axes):
        legends = list(figure.legends) if container is figure else [container.get_legend()]
        for legend in legends:
            if legend is None:
                continue
            labels = [t.get_text() for t in legend.get_texts()]
            handles = getattr(legend, "_analysis_source_handles", legend.legend_handles)
            keep = []
            for i, label in enumerate(labels):
                bout = bool(re.fullmatch(r"E[123]", label))
                drop = (
                    (
                        fid
                        in {
                            "comparison_chain_grid",
                            "comparison_angle_grid",
                            "endpoint_angle_combined",
                            "comparison_endpoint_disagreement",
                        }
                        and bout
                    )
                    or (fid == "comparison_displacement_phase_disagreement" and label == "IMU − Video")
                    or (
                        fid in {"endpoint_angle_combined", "sensor_displacement_combined"}
                        and label == "Median; box=IQR; whisker=1.5×IQR"
                    )
                )
                if not drop:
                    keep.append(i)
            renamed = [LEGEND_TEXT.get(labels[i], labels[i]) for i in keep]
            if len(keep) != len(labels):
                opts = {
                    "loc": legend._loc,
                    "bbox_to_anchor": legend.get_bbox_to_anchor(),
                    "ncol": min(legend._ncols, max(1, len(keep))),
                    "handler_map": legend.get_legend_handler_map(),
                }
                legend.remove()
                analysis_legend(container, [handles[i] for i in keep], renamed, **opts)
            else:
                for text, label in zip(legend.get_texts(), renamed, strict=True):
                    text.set_text(label)


def _publication(figure, fid):
    full_range = fid in FULL_RANGE_GEOMETRY
    fid = FULL_RANGE_GEOMETRY.get(fid, fid)
    from matplotlib.text import Text

    fid = grid_parent(fid)
    for text in figure.findobj(match=Text):
        text.set_text(publication_text(text.get_text()))
    axes = [a for a in figure.axes if a.get_visible() and not getattr(a, "_colorbar", None)]
    for ax in axes:
        for axis in (ax.xaxis, ax.yaxis):
            original = axis.get_major_formatter()
            axis.set_major_formatter(StyleFormatter(original))
        title = ax.get_title()
        direction = "Extension" if re.search(r"\bextension\b", title, re.I) else "Flexion"
        # Keep estimator identity when multiple branches are being compared.
        branch = title.split(" · ")[0] if " · " in title else ""
        prefix = (
            f"{branch} · "
            if branch
            and getattr(figure, "_analysis_branch_count", 1) > 1
            and branch != "primary"
            and not re.search(r"\bE[123]\b", branch)
            and (title.count(" · ") >= 2 and not re.search(r"Flexion|Extension", branch))
            else ""
        )
        if fid in {"comparison_angle_grid", "comparison_chain_grid"}:
            match = re.search(r"E[123] movement \d+", title)
            if match:
                branch_suffix = (
                    " · " + title.split(" · ")[-1] if getattr(figure, "_analysis_branch_count", 1) > 1 else ""
                )
                ax.set_title(f"{match[0]} {direction.lower()}{branch_suffix}")
        elif fid == "comparison_chain_postures":
            ax.set_title(prefix + direction + (" start" if "Start" in title else " end"))
        elif fid in {
            "endpoint_angle_combined",
            "comparison_endpoint_disagreement",
            "sensor_displacement_combined",
            "comparison_displacement_disagreement",
        }:
            ax.set_title(prefix + "Flexion and extension")
        elif fid in {
            "comparison_angle_phase",
            "comparison_angle_disagreement",
            "comparison_displacement_phase",
            "comparison_displacement_phase_disagreement",
            "geometry_trial_scores",
            "geometry_location_scores",
            "S2",
        }:
            ax.set_title(prefix + direction)
        if fid == "geometry_retained_postures":
            grid = ax.get_subplotspec()
            direction = "Flexion" if grid.rowspan.start % 2 == 0 else "Extension"
            nodes = str(getattr(ax, "_retained_count", 2 + 4 * (grid.rowspan.start // 2 % 2) + grid.colspan.start)) if full_range else ("Eight", "Four", "Three", "Two")[grid.colspan.start]
            branch_prefix = (
                ax.get_ylabel().split(" · ")[0] + " · "
                if getattr(figure, "_analysis_branch_count", 1) > 1 and grid.colspan.start == 0
                else ""
            )
            ax.set_title(f"{branch_prefix}{direction}\n{nodes} retained nodes")
        if fid == "geometry_phase_summary":
            if ax.images:
                ax.set(xlabel="Internal node", ylabel="Retained node configuration")
                ax.set_yticks(range(7), [f"{n} nodes" for n in range(2, 9)]) if full_range else ax.set_yticks(range(3), ["Four nodes", "Three nodes", "Two nodes"])
                # These panels originally only say End posture; their column identifies direction.
                direction = "Flexion" if ax.get_subplotspec().colspan.start == 0 else "Extension"
                ax.set_title(direction + " endpoint")
                for text in ax.texts:
                    if text.get_text() == "R":
                        text.set_text("R" if full_range else "Retained")
                        if full_range:
                            text.set_rotation(0)
                if full_range:
                    ax.set_xlabel("Internal node (R = retained)")
            else:
                ax.set(xlabel=CHRONO, ylabel="RMS omission distance (mm)")
                ax.set_title(prefix + direction + " phase profile")
        if fid == "geometry_location_scores":
            for text in ax.texts:
                if text.get_text() == "R":
                    text.set_text("Retained")
        if fid == "S1":
            tau = re.search(r"tauAcc=(\S+) s", title)
            ax.set_title(
                direction
                + "\n"
                + (
                    f"Accelerometer time constant {tau[1]} s"
                    if tau
                    else "Accelerometer time constant not applicable"
                )
            )
        if fid == "S3":
            if ax.images:
                ax.set_title("Parameter settings")
                ax.set_xlabel("Parameter configuration")
                ax.set_yticks(
                    range(3),
                    [
                        "Accelerometer time constant (s)",
                        "Spatial smoothing weight",
                        "Huber threshold (degrees)",
                    ],
                )
                ax.yaxis.tick_right()
                ax.yaxis.set_label_position("right")
                original = ax.xaxis.get_major_formatter()
                ax.xaxis.set_major_formatter(StyleFormatter(original, {"Ref": "Nominal"}))
            else:
                ax.set_title(direction)
                ax.set_ylabel("Endpoint external angle\nchange (degrees)")
        if fid == "S4":
            position = "position" in (title + ax.get_ylabel()).lower()
            ax.set_title(direction + (" position disagreement" if position else " angle disagreement"))
            ax.set_ylabel(
                "RMS "
                + ("position difference (mm)" if position else "angle difference (degrees)")
            )
    bars = [a for a in figure.axes if getattr(a, "_colorbar", None)]
    if fid == "sensor_phase_heatmap":
        for ax in axes:
            grid = ax.get_subplotspec()
            direction = "Flexion" if grid.colspan.start == 0 else "Extension"
            ax.set_title(
                direction
                + (" displacement variability" if grid.rowspan.start == 1 else " tangent variability")
            )
        for bar in bars:
            angle = any(t in bar.get_ylabel().lower() for t in ("deg", "angle", "tangent"))
            bar.set_ylabel(
                "Median absolute tangent\ndifference (degrees)"
                if angle
                else "Median displacement vector\ndifference (mm)"
            )
    if fid == "geometry_phase_summary":
        for bar in bars:
            bar.set_ylabel("Median omission distance (mm)")
    if fid == "S1":
        for bar in bars:
            # Never relabel signed or video-reference outcomes as absolute changes.
            old = bar.get_ylabel().lower()
            bar.set_ylabel(
                "Median absolute difference (degrees)"
                if "absolute paired" in old
                else "Median absolute video disagreement (degrees)"
                if "video" in old
                else "Signed median difference (degrees)"
            )
        from matplotlib.patches import Patch

        from .analysis_artwork_style import analysis_legend

        analysis_legend(
            figure,
            handles=[
                Patch(facecolor="none", edgecolor="#0F172A", linewidth=2, label="Nominal settings"),
                Patch(facecolor="none", edgecolor="#475569", hatch="///", label="Inactive Huber weighting"),
            ],
            loc="upper center",
            ncol=2,
        )
    if fid == "S2":
        from matplotlib.lines import Line2D

        from .analysis_artwork_style import analysis_legend
        from .comparison_figure_renderers import SERIES_COLORS

        for legend in list(figure.legends):
            legend.remove()
        analysis_legend(
            figure,
            handles=[
                Line2D([], [], marker="o", ls="", color="#0F172A", label="Nominal settings"),
                Line2D([], [], color="#64748B", label="Range across tested settings"),
                *(Line2D([], [], color=c, label=publication_text(s)) for s, c in SERIES_COLORS.items()),
            ],
            loc="upper center",
            ncol=5,
        )
    if fid == "comparison_angle_phase":
        _video_iqr(figure)
    if fid == "geometry_trial_scores":
        for ax in axes:
            for text in ax.texts:
                if text.get_gid() == "geometry-score-label":
                    text.xy = text._geometry_score_anchor
                    if full_range:
                        text.set_position((0, 7))
                        text.set(ha="center", va="bottom")
                        continue
                    baseline = text.xy[0] == 0
                    text.set_position((16 if baseline else -16, 0))
                    text.set(ha="left" if baseline else "right", va="center")
    _legends(figure, fid)


def _video_iqr(figure):
    """Show the saved pointwise Video quartiles without changing their support."""
    import numpy as np
    from matplotlib.patches import Patch

    from .analysis_artwork_style import analysis_legend

    added = False
    for ax in figure.axes:
        bounds = getattr(ax, "_analysis_video_iqr", None)
        if bounds is None or not np.isfinite(bounds[1:]).any():
            continue
        ax.fill_between(
            *bounds, facecolor="none", edgecolor=IQR_EDGE, alpha=0.6,
            hatch="///", linewidth=0.6, zorder=1, gid="iqr-video-band",
        )
        added = True
    if added:
        for legend in list(figure.legends):
            handles = list(getattr(legend, "_analysis_source_handles", legend.legend_handles))
            labels = [t.get_text() for t in legend.get_texts()]
            handles.append(Patch(facecolor="none", edgecolor=IQR_EDGE, alpha=0.6, hatch="///"))
            labels.append("Video interquartile range")
            ncols = max(5, legend._ncols)
            legend.remove()
            analysis_legend(figure, handles, labels, loc="upper center", ncol=ncols)


def apply_profile(figure):
    """Called before shared measured layout; safe when export calls it again."""
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    encoded = getattr(figure, "_analysis_style", "")
    if not encoded:
        return None
    profile = json.loads(encoded)
    fid = figure._analysis_figure_id
    if fid in FULL_RANGE_GEOMETRY and fid not in profile["figures"]:
        profile["figures"][fid] = figure_config(profile, fid)
        figure._analysis_style = json.dumps(profile)
    first = not getattr(figure, "_analysis_profile_applied", False)
    if first:
        if profile["wording"] == "publication":
            _publication(figure, fid)
            _publication_iqr(figure)
        config = profile["figures"].get(fid, {})
        if config.get("title"):
            figure.suptitle(publication_text(config["title"]) if profile["wording"] == "publication" else config["title"])
        axes = [a for a in figure.axes if a.get_visible() and not getattr(a, "_colorbar", None)]
        for i, ax in enumerate(axes):
            for key in ("xlabel", "ylabel"):
                if config.get(key) is not None:
                    getattr(ax, "set_" + key)(publication_text(config[key]) if profile["wording"] == "publication" else config[key])
            if i < len(config.get("panels", [])):
                ax.set_title(publication_text(config["panels"][i]) if profile["wording"] == "publication" else config["panels"][i])
        for text in figure.findobj(match=Text):
            text.set_text(profile["text_replacements"].get(text.get_text(), text.get_text()))
        if profile["text_replacements"]:
            for ax in figure.axes:
                for axis in (ax.xaxis, ax.yaxis):
                    axis.set_major_formatter(
                        StyleFormatter(
                            axis.get_major_formatter(), profile["text_replacements"], publication=False
                        )
                    )
        _palette(figure, profile)
        figure._analysis_profile_applied = True
    sizes = {**profile["sizes"], **profile["figures"].get(fid, {}).get("sizes", {})}
    config = profile["figures"].get(fid, {})
    if "article_width_mm" in config and config.get("font_units") != "pt":
        # Audit inputs were calculated on the old, larger export canvas. Render
        # directly at the insertion width so text cannot shrink during repacking.
        ratio = config["article_width_mm"] / config["reference_width_mm"]
        sizes = {role: size * ratio for role, size in sizes.items()}
    colors = profile["colors"]
    figure.set_facecolor(profile["background"])
    for text in figure.findobj(match=Text):
        text.set_fontsize(sizes["annotation"])
    if figure._suptitle:
        figure._suptitle.set(fontsize=sizes["title"], color=colors["ink"],
                             visible=config.get("show_title", True))
    for text in figure.texts:
        if text is not figure._suptitle:
            text.set_visible(profile["show_captions"])
    for ax in figure.axes:
        ax.set_facecolor(profile["background"])
        ax.title.set(fontsize=sizes["panel"], color=colors["ink"])
        ax.set_title(
            ax.get_title(), pad=profile["layout"]["title_pad"], fontsize=sizes["panel"], color=colors["ink"]
        )
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set(fontsize=sizes["label"], color=colors["ink"])
            axis.labelpad = profile["layout"]["label_pad"]
            if (fid == "S1" and config.get("font_units") == "pt"
                    and axis is ax.yaxis and not getattr(ax, "_colorbar", None)):
                axis.labelpad = 1
        ax.tick_params(labelsize=sizes["tick"], colors=colors["muted"])
        for spine in ax.spines.values():
            spine.set_color(colors["border"])
        for line in (*ax.get_xgridlines(), *ax.get_ygridlines()):
            line.set_color(colors["grid"])
    for legend in [*figure.legends, *(a.get_legend() for a in figure.axes)]:
        if legend:
            legend.get_title().set(fontsize=sizes["legend"], color=colors["ink"])
            for text in legend.get_texts():
                text.set(fontsize=sizes["legend"], color=colors["ink"])
    if profile["wording"] == "publication" and config.get("font_units") != "pt":
        # Enlarge only the highlighted roles, not main/panel titles or cell values.
        if fid in {"S1", "S2", "S3"}:
            for legend in [*figure.legends, *(a.get_legend() for a in figure.axes)]:
                if legend:
                    for text in [legend.get_title(), *legend.get_texts()]:
                        text.set_fontsize(sizes["legend"] * 1.15)
        for ax in figure.axes:
            if fid == "S1":
                ax.xaxis.label.set_fontsize(sizes["label"] * 1.15)
                ax.yaxis.label.set_fontsize(sizes["label"] * 1.15)
            elif fid == "S3":
                if ax.images:
                    ax.tick_params(axis="y", labelsize=sizes["tick"] * 1.15)
                else:
                    ax.yaxis.label.set_fontsize(sizes["label"] * 1.15)
    for line in figure.findobj(match=Line2D):
        if not hasattr(line, "_profile_line_sizes"):
            line._profile_line_sizes = (line.get_linewidth(), line.get_markersize())
        width, marker = line._profile_line_sizes
        line.set_linewidth(width * profile["line_width_scale"])
        line.set_markersize(marker * profile["marker_size_scale"])
    return profile


def _publication_iqr(figure):
    """Restyle neutral IQR glyphs, not configuration/series colour encodings."""
    def style(artist, kind):
        if kind == "iqr-band":
            artist.set_facecolor(IQR_GREEN)
            artist.set_alpha(0.20)
        elif kind == "iqr-box":
            artist.set_facecolor(IQR_FILL)
            artist.set_edgecolor(IQR_EDGE)
        elif kind in {"iqr-video-box", "iqr-video-band"}:
            artist.set_edgecolor(IQR_EDGE)

    for artist in figure.findobj():
        style(artist, artist.get_gid())
    for legend in [*figure.legends, *(a.get_legend() for a in figure.axes)]:
        if legend is None:
            continue
        for handle, text in zip(legend.legend_handles, legend.get_texts(), strict=True):
            label = text.get_text()
            kind = (
                "iqr-box" if label == "IMU box" else
                "iqr-video-box" if label == "Video box" else
                "iqr-video-band" if label in {"Video IQR", "Video interquartile range"} else
                "iqr-band" if "interquartile range" in label.lower() or label == "IMU IQR" else None
            )
            if kind:
                style(handle, kind)


def position_group_labels(figure):
    """Place method ticks, group names and axis label in measured physical order."""
    profile = json.loads(getattr(figure, "_analysis_style", "") or "{}")
    if profile.get("wording") != "publication":
        return
    from matplotlib.backends.backend_agg import RendererAgg

    width, height = figure.get_size_inches() * figure.dpi
    renderer = RendererAgg(width, height, figure.dpi)
    gap = profile["layout"]["label_pad"] * figure.dpi / 72
    for ax in figure.axes:
        groups = [t for t in ax.texts if t.get_gid() == "paired-group-label"]
        if not groups:
            continue
        ax.get_tightbbox(renderer)  # Materialize tick positions before measuring.
        bottom = min(t.get_window_extent(renderer).y0 for t in ax.get_xticklabels())
        group_y = (bottom - gap - ax.bbox.y0) / ax.bbox.height
        for text in groups:
            text.set_y(group_y)
        bottom = min(t.get_window_extent(renderer).y0 for t in groups)
        ax.xaxis.set_label_coords(0.5, (bottom - gap - ax.bbox.y0) / ax.bbox.height)
        ax.xaxis.label.set_verticalalignment("top")


def space_sensitivity_panels(figure):
    """Keep S1 cells at their physical size; grow the canvas for larger text."""
    profile = json.loads(getattr(figure, "_analysis_style", "") or "{}")
    if (figure._analysis_figure_id != "S1" or profile.get("wording") != "publication"
            or getattr(figure, "_sensitivity_spacing_applied", False)):
        return
    import numpy as np
    from matplotlib.backends.backend_agg import RendererAgg

    axes = [ax for ax in figure.axes if ax.get_visible() and not getattr(ax, "_colorbar", None)]
    if not axes or not all(ax.images for ax in axes):
        return
    width, height = figure.get_size_inches()
    renderer = RendererAgg(width * figure.dpi, height * figure.dpi, figure.dpi)
    bounds = {a: np.array(a.get_position().bounds) * [width, height, width, height] for a in axes}
    dims = {a: np.array(a.get_tightbbox(renderer).bounds) / figure.dpi for a in axes}
    xs = sorted({round(b[0], 4) for b in bounds.values()})
    ys = sorted({round(b[1], 4) for b in bounds.values()})
    left = max(b[0] - dims[a][0] for a, b in bounds.items())
    right = max(dims[a][0] + dims[a][2] - b[0] - b[2] for a, b in bounds.items())
    below = max(b[1] - dims[a][1] for a, b in bounds.items())
    above = max(dims[a][1] + dims[a][3] - b[1] - b[3] for a, b in bounds.items())
    cellw, cellh = next(iter(bounds.values()))[2:]
    xstep = max(cellw + left + right + 12 / 72, xs[1] - xs[0] if len(xs) > 1 else 0)
    ystep = max(cellh + above + below + 24 / 72, ys[1] - ys[0] if len(ys) > 1 else 0)
    dx = (len(xs) - 1) * xstep - (xs[-1] - xs[0])
    dy = (len(ys) - 1) * ystep - (ys[-1] - ys[0])
    other = {a: np.array(a.get_position().bounds) * [width, height, width, height]
             for a in figure.axes if a not in axes}
    figure.set_size_inches(width + dx, height + dy, forward=False)
    for ax, b in bounds.items():
        b[:2] = [xs[0] + xs.index(round(b[0], 4)) * xstep,
                 ys[0] + ys.index(round(b[1], 4)) * ystep]
        ax.set_position(b / [width + dx, height + dy, width + dx, height + dy])
    for ax, b in other.items():
        b[0] += dx
        b[3] += dy
        ax.set_position(b / [width + dx, height + dy, width + dx, height + dy])
    figure._sensitivity_spacing_applied = True


def space_publication_heatmaps(figure):
    """Measured 24 pt row gap and heatmap-aligned colourbars for A25/A33."""
    profile = json.loads(getattr(figure, "_analysis_style", "") or "{}")
    fid = figure._analysis_figure_id
    if (profile.get("wording") != "publication"
            or fid not in {"sensor_phase_heatmap", "geometry_phase_summary"}
            or getattr(figure, "_publication_heatmap_spacing", False)):
        return
    import numpy as np
    from matplotlib.backends.backend_agg import RendererAgg

    width, height = figure.get_size_inches()
    renderer = RendererAgg(width * figure.dpi, height * figure.dpi, figure.dpi)
    axes = [a for a in figure.axes if a.get_visible() and not getattr(a, "_colorbar", None)]
    bounds = {a: np.array(a.get_position().bounds) * [width, height, width, height] for a in axes}
    rows = sorted({round(b[1], 4) for b in bounds.values()})
    shifts = {}
    for lower, upper in zip(rows, rows[1:], strict=False):
        below = [a for a in axes if round(bounds[a][1], 4) == lower]
        above = [a for a in axes if round(bounds[a][1], 4) == upper]
        lower_top = max(a.get_tightbbox(renderer).y1 / figure.dpi for a in below)
        upper_bottom = min(a.get_tightbbox(renderer).y0 / figure.dpi for a in above)
        shifts[upper] = shifts.get(lower, 0) + 24 / 72 - (upper_bottom - lower_top)
    delta = shifts.get(rows[-1], 0)
    bars = [a for a in figure.axes if getattr(a, "_colorbar", None)]
    bar_bounds = {a: np.array(a.get_position().bounds) * [width, height, width, height] for a in bars}
    for b in bounds.values():
        b[1] += shifts.get(round(b[1], 4), 0)
    figure.set_size_inches(width, height + delta, forward=False)
    for ax, b in bounds.items():
        ax.set_position(b / [width, height + delta, width, height + delta])
    for bar, b in bar_bounds.items():
        image_axes = bar._colorbar.mappable.axes
        target = bounds[image_axes]
        b[1], b[3] = target[1], target[3]
        # Colorbar's locator may otherwise restore the previous height on draw.
        bar.set_axes_locator(None)
        bar.set_position(b / [width, height + delta, width, height + delta])
    figure._publication_heatmap_spacing = True


def _palette(figure, profile):
    """Colour only: retain alpha, missingness, scalar ranges and legend glyphs."""
    from matplotlib.collections import Collection
    from matplotlib.colors import to_hex, to_rgba
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    replacements = {to_hex(k): to_rgba(v)[:3] for k, v in profile["color_replacements"].items()}

    def recolor(value):
        try:
            rgba = to_rgba(value)
        except (ValueError, TypeError):
            return value  # Matplotlib symbolic values such as 'auto'.
        rgb = replacements.get(to_hex(rgba))
        return (*rgb, rgba[3]) if rgb is not None else value

    if replacements:
        for line in figure.findobj(match=Line2D):
            for attribute in ("color", "markerfacecolor", "markeredgecolor"):
                getattr(line, "set_" + attribute)(recolor(getattr(line, "get_" + attribute)()))
        for patch in figure.findobj(match=Patch):
            patch.set_facecolor(recolor(patch.get_facecolor()))
            patch.set_edgecolor(recolor(patch.get_edgecolor()))
        for collection in figure.findobj(match=Collection):
            for attribute in ("facecolors", "edgecolors"):
                colors = getattr(collection, "get_" + attribute)()
                if len(colors):
                    getattr(collection, "set_" + attribute)([recolor(c) for c in colors])
    for ax in figure.axes:
        for artist in (*ax.images, *ax.collections):
            old = artist.get_cmap().name
            if old in profile["colormaps"]:
                artist.set_cmap(profile["colormaps"][old])


def figure_config(profile, figure_id):
    """Read-through style inheritance for newly added figures; never alter saved profiles."""
    configs = profile.get("figures", {})
    if figure_id in configs:
        return configs[figure_id]
    base = FULL_RANGE_GEOMETRY.get(figure_id)
    if base and base in configs:
        return {**configs[base], "title": TITLES[figure_id]}
    return {}
