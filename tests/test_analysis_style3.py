"""Article typography is a third immutable, persisted, data-neutral profile."""

import json
import pickle
from collections import OrderedDict
from copy import deepcopy
from io import BytesIO
from threading import Event
from xml.etree import ElementTree

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
from PIL import Image
from test_analysis_geometry import geometry_run  # noqa: F401
from test_analysis_workspace import source, workspace  # noqa: F401
from test_imu_comparison_figures import _grid_dataset

from cervical_imu_lab.services.analysis_catalogue import FIGURE_NUMBERS
from cervical_imu_lab.services.analysis_styles import builtin_styles, editable_profile, encode
from cervical_imu_lab.services.article_figure_fonts import (
    ARTICLE_FONTS,
    ARTICLE_WIDTHS,
    POINT_SIZES,
    STROKE_SCALES,
)
from cervical_imu_lab.services.figure_typography import apply_figure_typography
from cervical_imu_lab.ui.analysis_style_selector import AnalysisStyleSelector


@pytest.fixture(autouse=True)
def isolated_artwork_cache(monkeypatch):
    from cervical_imu_lab.services import rendered_figure_cache

    monkeypatch.setattr(rendered_figure_cache, "_entries", OrderedDict())


def test_original_styles_unchanged_and_article_is_independent():
    styles = builtin_styles()
    assert styles["Style 1"] is None
    assert styles["Style 2"] == editable_profile("Style 2", publication=True)
    assert styles["Style 3"]["sizes"] == POINT_SIZES
    assert set(styles["Style 3"]["figures"]) == set(FIGURE_NUMBERS) | {"S1", "S2", "S3", "S4"}
    assert all(c["article_width_mm"] == 180 and c["font_units"] == "pt"
               for c in styles["Style 3"]["figures"].values())
    assert encode(styles["Style 3"]) != encode(styles["Style 2"])
    styles["Style 3"]["sizes"]["tick"] = 20
    assert "sizes" not in styles["Style 2"]["figures"]["S1"]


@pytest.mark.parametrize("code", ARTICLE_FONTS)
def test_article_roles_are_physical_points_and_idempotent(code):
    fid = next((fid for fid, number in FIGURE_NUMBERS.items() if number == code), code)
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], label="Example")
    ax.set(xlabel="X", ylabel="Y", title="Flexion")
    fig.suptitle("Example")
    ax.legend()
    fig._analysis_figure_id = fid
    fig._analysis_style = encode(builtin_styles()["Style 3"])
    apply_figure_typography(fig)
    insert_mm, reference_mm = ARTICLE_WIDTHS[code]
    title, panel, label, tick, legend, _ = ARTICLE_FONTS[code]
    assert fig.get_figwidth() * 25.4 == pytest.approx(insert_mm)
    assert fig._suptitle.get_fontsize() == pytest.approx(title)
    assert ax.title.get_fontsize() == pytest.approx(panel)
    assert ax.xaxis.label.get_fontsize() == pytest.approx(label)
    assert ax.get_xticklabels()[0].get_fontsize() == pytest.approx(tick)
    assert ax.get_legend().get_texts()[0].get_fontsize() == pytest.approx(
        legend
    )
    dimensions = fig.get_size_inches().copy()
    linewidth = ax.lines[0].get_linewidth()
    assert linewidth == pytest.approx(1.5 * STROKE_SCALES.get(code, 1))
    apply_figure_typography(fig)
    assert list(fig.get_size_inches()) == list(dimensions)
    assert ax.title.get_fontsize() == pytest.approx(panel)
    assert ax.lines[0].get_linewidth() == pytest.approx(linewidth)
    assert list(ax.lines[0].get_ydata()) == [0, 1]


def test_old_sessions_gain_style3_and_custom_styles_survive(qtbot):
    old = builtin_styles()
    del old["Style 3"]
    custom = deepcopy(old["Style 2"])
    custom["name"] = "My article"
    old[custom["name"]] = custom
    widget = AnalysisStyleSelector()
    qtbot.addWidget(widget)
    widget.restore({"profiles": old, "selected": custom["name"]})
    assert widget.combo.currentText() == custom["name"]
    assert widget.profiles[custom["name"]] == custom
    assert widget.profiles["Style 3"] == builtin_styles()["Style 3"]
    widget.combo.setCurrentText("Style 3")
    state = json.loads(json.dumps(widget.capture()))
    widget.restore(state)
    assert widget.encoded() == encode(builtin_styles()["Style 3"])
    with pytest.raises(ValueError, match="built-in"):
        widget.save_profile(builtin_styles()["Style 3"])


@pytest.mark.parametrize("sizes", [{"no_such_role": 10}, {"tick": 0}, {"label": float("nan")},
                                   {"panel": True}, {"legend": 73}, []])
def test_invalid_per_figure_sizes_rejected(sizes):
    profile = builtin_styles()["Style 3"]
    profile["figures"]["S1"]["sizes"] = sizes
    with pytest.raises(ValueError, match="Figure sizes"):
        encode(profile)


def test_partial_per_figure_override():
    profile = editable_profile("Partial", publication=True)
    profile["figures"]["S1"]["sizes"] = {"tick": 16}
    assert json.loads(encode(profile))["figures"]["S1"]["sizes"] == {"tick": 16}


@pytest.mark.parametrize("widths", [
    {"article_width_mm": 160}, {"article_width_mm": 0, "reference_width_mm": 300},
    {"article_width_mm": 160, "reference_width_mm": float("inf")},
])
def test_invalid_article_dimensions(widths):
    profile = editable_profile("Invalid", publication=True)
    profile["figures"]["S1"].update(widths)
    with pytest.raises(ValueError, match="width"):
        encode(profile)


def verify_article_layout(fig, code):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert fig.get_figwidth() * 25.4 == pytest.approx(ARTICLE_WIDTHS[code][0])
    # Native print text, not nominal sizes on a larger canvas later shrunk by Word.
    texts = [t for t in fig.findobj(match=Text) if t.get_visible() and t.get_text().strip()]
    assert min(t.get_fontsize() for t in texts) >= 8
    boxes = [ax.get_tightbbox(renderer) for ax in fig.axes if ax.get_visible()]
    boxes += [legend.get_window_extent(renderer) for legend in fig.legends]
    assert not fig._suptitle.get_visible()
    for box in boxes:
        assert box.x0 >= -1 and box.y0 >= -1
        assert box.x1 <= fig.bbox.width + 1 and box.y1 <= fig.bbox.height + 1
    for ax in fig.axes:
        if ax.images:
            annotations = [t.get_window_extent(renderer) for t in ax.texts if t.get_visible()]
            assert not any(a.overlaps(b) for i, a in enumerate(annotations) for b in annotations[i + 1:])
    before = [(t.get_text(), t.get_fontsize()) for t in texts]
    dims = fig.get_size_inches().copy()
    apply_figure_typography(fig)
    fig.canvas.draw()
    after = [(t.get_text(), t.get_fontsize()) for t in fig.findobj(match=Text)
             if t.get_visible() and t.get_text().strip()]
    assert after == before
    np.testing.assert_array_equal(fig.get_size_inches(), dims)
    restored = pickle.loads(pickle.dumps(fig))
    restored.canvas.draw()
    assert restored._article_layout_done


@pytest.mark.parametrize("fid", ["S1", "S2", "S3"])
def test_article_supplementary_export_preserves_evidence(fid, monkeypatch, tmp_path):
    from cervical_imu_lab.services import analysis_supplementary

    result = _grid_dataset().result
    captured = []
    original = analysis_supplementary.prepare_artifact

    def capture(figure_id, fig, *args):
        captured.append(fig)
        return original(figure_id, fig, *args)

    monkeypatch.setattr(analysis_supplementary, "prepare_artifact", capture)
    old = analysis_supplementary.prepare(
        fid, result, "median_absolute", Event(), encode(builtin_styles()["Style 2"])
    )
    new = analysis_supplementary.prepare(
        fid, result, "median_absolute", Event(), encode(builtin_styles()["Style 3"])
    )
    assert dict(old.files)["data.json"] == dict(new.files)["data.json"]
    files = dict(new.files)
    with Image.open(BytesIO(files["figure.png"])) as png:
        assert png.width == pytest.approx(ARTICLE_WIDTHS[fid][0] / 25.4 * 300, abs=1)
        assert png.info["dpi"][0] == pytest.approx(300, abs=.01)
        rgb_pixels = np.asarray(png.convert("RGB"))
    with Image.open(BytesIO(files["figure.tiff"])) as tiff:
        assert tiff.mode == "RGB"
        assert tiff.info["dpi"] == (300, 300)
        np.testing.assert_array_equal(np.asarray(tiff), rgb_pixels)
    svg = ElementTree.fromstring(files["figure.svg"])
    assert float(svg.attrib["width"].removesuffix("pt")) == pytest.approx(
        ARTICLE_WIDTHS[fid][0] / 25.4 * 72, abs=.001
    )
    assert not analysis_supplementary.matches_style(new, encode(builtin_styles()["Style 2"]))
    verify_article_layout(captured[-1], fid)
    axes = [a for a in captured[-1].axes if not getattr(a, "_colorbar", None)]
    if fid == "S1":
        assert all(a.get_xlabel() == "λ" and a.get_ylabel() == "Huber (°)" for a in axes)
        assert all(a.yaxis.labelpad == 1 for a in axes)
        assert all("τAcc = " in a.get_title() for a in axes)
        assert all("\n" not in a.get_ylabel() for a in captured[-1].axes)
    elif fid == "S2":
        assert all(a.get_ylabel() == "External angle change (°)" for a in axes)
        assert not any("movement" in t.get_text() for a in axes for t in a.get_xticklabels())
    else:
        table = next(a for a in axes if a.images)
        assert table.get_xlabel() == "Parameter configuration"
        assert table.yaxis.get_ticks_position() == "left"
        assert [t.get_text() for t in table.get_yticklabels()] == ["τAcc (s)", "λ", "Huber (°)"]
        for ax in (a for a in axes if a.get_legend()):
            legend = ax.get_legend()
            assert legend.get_title().get_text() == ""
            assert not any("movement" in t.get_text() for t in legend.get_texts())
            points = [c for c in ax.collections if c.get_label().startswith("E")]
            assert points
            assert all(c.get_alpha() == .9 for c in points)
            assert all(c.get_sizes()[0] == pytest.approx(18 * 1.25 * STROKE_SCALES["S3"] ** 2)
                       for c in points)
    cache = analysis_supplementary.SupplementaryArtifacts()
    cache.remember(new)
    descriptor = cache.capture(tmp_path)
    cold = analysis_supplementary.SupplementaryArtifacts()
    cold.restore(tmp_path, descriptor)
    assert dict(cold.get(fid).files) == files


def test_style3_analysis_tiff_survives_cold_export(tmp_path, workspace, source):  # noqa: F811
    from hashlib import sha256
    from queue import Queue

    from cervical_imu_lab.services.analysis_figure_cache import AnalysisFigureCache
    from cervical_imu_lab.services.generated_figure_artifact import export_generated

    workspace.register_result(source, select=True)
    workspace.style_selector.combo.setCurrentText("Style 3")
    assert workspace.refresh_scientific_preview(), workspace.figure_message.text()
    analysis = workspace.current_specification()
    descriptor = workspace.capture_artifacts(tmp_path / "session")
    cache = AnalysisFigureCache()
    cache.restore(tmp_path / "session", descriptor)
    cached = cache.get(analysis, workspace.selected_figure_id, True)
    assert cached is not None
    files = dict(cached.artifact.files)
    with Image.open(BytesIO(files["figure.tiff"])) as tiff:
        assert tiff.mode == "RGB"
        assert tiff.width == pytest.approx(180 / 25.4 * 300, abs=1)
        assert tiff.info["dpi"] == (300, 300)
    receipt = export_generated([cached.artifact], tmp_path / "export", Event(), Queue())
    exported = receipt.directory / "figure-001" / "figure.tiff"
    assert exported.read_bytes() == files["figure.tiff"]
    manifest = json.loads((receipt.directory / "manifest.json").read_text())
    assert manifest["figures"][0]["sha256"]["figure.tiff"] == sha256(files["figure.tiff"]).hexdigest()


@pytest.mark.parametrize("fid, code", [
    ("geometry_phase_summary", "A33"), ("geometry_location_scores", "A36"),
])
def test_article_geometry_data_and_layout(geometry_run, fid, code):  # noqa: F811
    from dataclasses import replace

    from cervical_imu_lab.services.analysis_selection import make_analysis_specification
    from cervical_imu_lab.services.scientific_figures import ScientificFigureService
    from cervical_imu_lab.ui.analysis_preview_job import prepare_preview

    service = ScientificFigureService()
    analysis = make_analysis_specification(geometry_run)
    figures = []
    for style in ("Style 2", "Style 3"):
        styled = replace(analysis, figure_style=encode(builtin_styles()[style]))
        fig, _ = prepare_preview(service, geometry_run, styled, fid, Event())
        figures.append(fig)
    for old, new in zip(figures[0].axes, figures[1].axes, strict=True):
        np.testing.assert_array_equal(old.get_xlim(), new.get_xlim())
        np.testing.assert_array_equal(old.get_ylim(), new.get_ylim())
        for a, b in zip(old.lines, new.lines, strict=True):
            np.testing.assert_array_equal(a.get_xydata(), b.get_xydata())
        for a, b in zip(old.images, new.images, strict=True):
            np.testing.assert_array_equal(a.get_array(), b.get_array())
    verify_article_layout(figures[1], code)
    if fid == "geometry_phase_summary":
        fig = figures[1]
        assert all("\n" not in a.get_xlabel() for a in fig.axes)
        assert [t.get_text() for t in next(a for a in fig.axes if a.images).get_yticklabels()] == [
            "4 nodes", "3 nodes", "2 nodes"]
        assert [t.get_text() for t in fig.legends[0].get_texts()] == [
            "8 node reference", "4 retained nodes", "3 retained nodes", "2 retained nodes"]


@pytest.mark.parametrize("fid", FIGURE_NUMBERS)
def test_catalogue_renders_at_180mm(geometry_run, fid):  # noqa: F811
    from dataclasses import replace

    from test_paired_video_boxplots import inputs

    from cervical_imu_lab.services.analysis_selection import make_analysis_specification
    from cervical_imu_lab.services.scientific_figures import ScientificFigureService
    from cervical_imu_lab.ui.analysis_preview_job import prepare_preview

    run, analysis, bindings = inputs()
    if fid in {"sensor_phase_heatmap", "supplementary_spatial_profile_icc"}:
        from test_endpoint_statistics import _full_demo_result
        run = _full_demo_result()
        analysis, bindings = make_analysis_specification(run), None
    if fid.startswith("geometry_"):
        run, analysis, bindings = geometry_run, make_analysis_specification(geometry_run), None
    analysis = replace(analysis, figure_style=encode(builtin_styles()["Style 3"]))
    fig, _ = prepare_preview(ScientificFigureService(), run, analysis, fid, Event(), video_bindings=bindings)
    apply_figure_typography(fig)
    fig.canvas.draw()
    assert fig.get_figwidth() * 25.4 == pytest.approx(180)
    assert fig._suptitle.get_fontsize() == 12
    assert all(t.get_fontsize() in (8, 9, 12) for t in fig.findobj(match=Text)
               if t.get_visible() and t.get_text())
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(renderer) for a in fig.axes if a.get_visible()]
    assert not fig._suptitle.get_visible()
    boxes += [legend.get_window_extent(renderer) for legend in fig.legends]
    for box in boxes:
        assert box.x0 >= -1 and box.y0 >= -1
        assert box.x1 <= fig.bbox.width + 1 and box.y1 <= fig.bbox.height + 1
    if fid in {"comparison_displacement_phase_disagreement", "comparison_angle_disagreement"}:
        assert fig.legends[0]._ncols == (4 if "displacement" in fid else 5)
        assert all(a.get_xlabel() == "Chronological movement phase (%)" for a in fig.axes)
    if fid == "sensor_phase_heatmap":
        axes = [a for a in fig.axes if not getattr(a, "_colorbar", None)]
        assert all([t.get_text() for t in a.get_yticklabels()] == [f"S{i}" for i in range(8, 0, -1)]
                   for a in axes)
        for ax in (a for a in fig.axes if getattr(a, "_colorbar", None)):
            box = ax.yaxis.label.get_window_extent(renderer)
            assert box.y0 >= 0 and box.y1 <= fig.bbox.height
            assert "\n(" not in ax.get_ylabel()
            assert "degrees" not in ax.get_ylabel()
    if fid == "geometry_retained_postures":
        assert all(not any(word in a.get_title() for word in ("Eight", "Four", "Three", "Two"))
                   for a in fig.axes)
    if fid in {"geometry_trial_scores", "geometry_location_scores"}:
        assert [t.get_text() for t in fig.legends[0].get_texts()] == [
            "8 node reference", "4 retained nodes", "3 retained nodes", "2 retained nodes"]
    if fid == "comparison_endpoint_disagreement":
        from matplotlib.collections import PathCollection

        points = [c for a in fig.axes for c in a.collections if isinstance(c, PathCollection)]
        assert points
        assert all(c.get_sizes()[0] == pytest.approx(20 * STROKE_SCALES["A11"] ** 2) for c in points)


@pytest.mark.parametrize("fid", ["comparison_angle_phase", "comparison_angle_disagreement", "S4"])
def test_iqr_legend_matches_plotted_band_after_reflow_and_export_pass(fid):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from cervical_imu_lab.services.analysis_artwork_style import analysis_legend

    fig = Figure(figsize=(12, 5))
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    band = ax.fill_between([0, 1], [0, 0], [1, 1], color="#0c8281", alpha=.14, gid="iqr-band")
    handles = [Line2D([], [], color="blue", label=f"E{i}") for i in range(1, 4)]
    handles += [Line2D([], [], color="teal", label="Median paired difference"),
                Patch(color="#0c8281", alpha=.14, label="Interquartile range")]
    if fid == "S4":
        handles[3].set_label("Median across recordings")
        handles.append(Line2D([], [], color="black", ls="--", label="Registered timing"))
    analysis_legend(fig, handles=handles, ncol=3)
    fig.suptitle("Example")
    fig._analysis_figure_id = fid
    fig._analysis_style = encode(builtin_styles()["Style 3"])
    for _ in range(2):
        apply_figure_typography(fig)
        legend = fig.legends[0]
        swatch = next(h for h, t in zip(legend.legend_handles, legend.get_texts(), strict=True)
                      if t.get_text() == "Interquartile range")
        np.testing.assert_array_equal(swatch.get_facecolor(), band.get_facecolor()[0])
        assert swatch.get_alpha() == band.get_alpha()
    if fid == "S4":
        assert fig.legends[0]._ncols == 6


def test_article_timing_shows_second_column_y_ticks_without_changing_shared_scales():
    fig = Figure(figsize=(11, 7.4))
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharey="row")
    for row in range(2):
        for col in range(2):
            ax = axes[row, col]
            ax.plot([-1000, 0, 1000], [1, 2, 3])
            ax.set_title(("Flexion" if col == 0 else "Extension") + (" angle" if row == 0 else " position"))
    fig.suptitle("Timing")
    fig._analysis_figure_id = "S4"
    fig._analysis_style = encode(builtin_styles()["Style 3"])
    before = [[a.get_ylim() for a in row] for row in axes]
    apply_figure_typography(fig)
    fig.canvas.draw()
    assert axes[0, 1].get_ylabel() == "RMS angle difference (°)"
    for row in range(2):
        assert axes[row, 1].get_yticklabels()
        assert all(t.get_visible() for t in axes[row, 1].get_yticklabels())
        for col in range(2):
            assert axes[row, col].get_ylim() == before[row][col]
