"""Artwork-only profiles: rendering, provenance, cache and session round trips."""
# ruff: noqa: F811

import json
import pickle
import re
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from matplotlib.text import Text
from test_analysis_geometry import geometry_run  # noqa: F401
from test_analysis_workspace import source, workspace  # noqa: F401
from test_endpoint_statistics import _full_demo_result
from test_imu_comparison_figures import _grid_dataset
from test_paired_video_boxplots import inputs
from test_timing_sensitivity import generated

from cervical_imu_lab.services import analysis_supplementary
from cervical_imu_lab.services.analysis_selection import AnalysisSpecification, make_analysis_specification
from cervical_imu_lab.services.analysis_styles import TITLES, builtin_styles, encode
from cervical_imu_lab.services.figure_typography import apply_figure_typography
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def style2():
    return encode(builtin_styles()["Style 2"])


def verify_figure(fig, fid, tmp_path):
    fig.canvas.draw()
    assert fig._suptitle.get_text() == TITLES[fid]
    assert fig._figure_font_family == "Arial"
    texts = [t for t in fig.findobj(match=Text) if t.get_visible()]
    assert not any(re.search(r"\bC[0-7]\b|\bBout [123]\b", t.get_text()) for t in texts)
    assert not any(re.search(r"\bn\s*=|\binertial\b", t.get_text(), re.I) for t in texts)
    assert not any(re.search(r"root[ -]mean[ -]square", t.get_text(), re.I) for t in texts)
    assert fig._suptitle.get_fontsize() == 15
    assert fig.axes[0].title.get_fontsize() == 13.8
    assert fig.axes[0].xaxis.label.get_fontsize() == pytest.approx(10.35 * (1.15 if fid == "S1" else 1))
    assert all(t.get_fontfamily()[0] == "Arial" for t in texts)
    assert all(not t.get_visible() for t in fig.texts if t is not fig._suptitle)
    dimensions = fig.get_size_inches().copy()
    labels = [t.get_text() for t in texts]
    apply_figure_typography(fig)
    fig.canvas.draw()
    np.testing.assert_array_equal(fig.get_size_inches(), dimensions)
    assert [t.get_text() for t in fig.findobj(match=Text) if t.get_visible()] == labels
    # A profile must not disable the shared artwork cache through local lambdas.
    restored = pickle.loads(pickle.dumps(fig))
    assert restored._suptitle.get_text() == TITLES[fid]
    fig.savefig(tmp_path / f"{fid}.png", dpi=100)


@pytest.mark.parametrize(
    "fid", [fid for fid in TITLES if not fid.startswith(("geometry", "S")) and fid != "sensor_phase_heatmap"]
)
def test_comparison_styles_preserve_values_and_default(fid, tmp_path):
    run, analysis, bindings = inputs()
    service = ScientificFigureService()
    original, _ = prepare_preview(service, run, analysis, fid, Event(), video_bindings=bindings)
    styled, spec = prepare_preview(
        service, run, replace(analysis, figure_style=style2()), fid, Event(), video_bindings=bindings
    )
    assert "figure_style" not in analysis.canonical_payload()
    assert AnalysisSpecification.from_filters(spec.filters).figure_style == style2()
    assert len(original.axes) == len(styled.axes)
    for old, new in zip(original.axes, styled.axes, strict=True):
        np.testing.assert_array_equal(old.get_xlim(), new.get_xlim())
        np.testing.assert_array_equal(old.get_ylim(), new.get_ylim())
        assert len(old.lines) == len(new.lines)
        for a, b in zip(old.lines, new.lines, strict=True):
            np.testing.assert_array_equal(a.get_xydata(), b.get_xydata())
        for a, b in zip(old.patches, new.patches, strict=True):
            np.testing.assert_array_equal(a.get_path().vertices, b.get_path().vertices)
        existing = [c for c in new.collections if c.get_gid() != "iqr-video-band"]
        for a, b in zip(old.collections, existing, strict=True):
            np.testing.assert_array_equal(a.get_offsets(), b.get_offsets())
            for p, q in zip(a.get_paths(), b.get_paths(), strict=True):
                np.testing.assert_array_equal(p.vertices, q.vertices)
    if fid in {"comparison_chain_postures", "endpoint_angle_combined", "sensor_displacement_combined",
               "comparison_endpoint_disagreement", "comparison_displacement_disagreement"}:
        original.canvas.draw()
        assert any("n=" in t.get_text() for t in original.findobj(match=Text) if t.get_visible())
    verify_figure(styled, fid, tmp_path)
    if fid in {"endpoint_angle_combined", "sensor_displacement_combined"}:
        from matplotlib.colors import to_hex

        from cervical_imu_lab.services.analysis_styles import IQR_EDGE, IQR_FILL

        legend = styled.legends[0]
        handles = dict(zip([t.get_text() for t in legend.get_texts()], legend.legend_handles, strict=True))
        assert to_hex(handles["IMU box"].get_facecolor()) == IQR_FILL
        assert to_hex(handles["Video box"].get_edgecolor()) == IQR_EDGE
        assert handles["Video box"].get_hatch() == "///"
        renderer = styled.canvas.get_renderer()
        for ax in styled.axes:
            groups = [t for t in ax.texts if t.get_gid() == "paired-group-label"]
            assert groups
            for group in groups:
                assert group.get_window_extent(renderer).y0 > ax.xaxis.label.get_window_extent(renderer).y1
                assert group.get_window_extent(renderer).y1 < min(
                    t.get_window_extent(renderer).y0 for t in ax.get_xticklabels()
                )
        if fid == "endpoint_angle_combined":
            assert all(re.fullmatch(r"E[123]", t.get_text()) for t in groups)
        else:
            assert all(re.fullmatch(r"S[1-8]", t.get_text()) for t in groups)


@pytest.mark.parametrize("text, expected", [
    ("IMU n=13 · median pairs n=13", ""),
    ("E1\nn=7/7", "E1"),
    ("E2\n(n=7)", "E2"),
    ("S8\nC7\n(n=22)", "S8"),
    ("Flexion n=13/13\ntauAcc=1.5 s", "Flexion\ntauAcc=1.5 s"),
    ("Median / trial IQR · n=1–13 by phase", "Median / trial IQR"),
    ("Inertial reconstruction", "IMU reconstruction"),
    ("IMU only · Video angle unavailable", "IMU only · Video angle unavailable"),
    ("Direction-sign warning retained", "Direction-sign warning retained"),
    ("Complete native support: 13/13 trials", ""),
    ("0.50°\n(2.4%)\n% n=3/9", "0.50°\n(2.4%)"),
])
def test_publication_count_removal_preserves_other_information(text, expected):
    from cervical_imu_lab.services.analysis_styles import publication_text
    assert publication_text(text) == expected


def test_obsolete_supplementary_style_artwork_is_not_reused():
    from types import SimpleNamespace

    from cervical_imu_lab.services.analysis_styles import RENDER_VERSION

    def artifact(spec):
        return SimpleNamespace(files=(("specification.json", json.dumps(spec).encode()),))

    spec = {"figure_style": style2()}
    assert not analysis_supplementary.matches_style(artifact(spec), style2())
    spec["style_renderer"] = RENDER_VERSION
    assert analysis_supplementary.matches_style(artifact(spec), style2())
    assert analysis_supplementary.matches_style(artifact({}))


def test_video_iqr_is_pointwise_with_gaps_and_style2_only():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from cervical_imu_lab.services.analysis_artwork_style import analysis_legend
    from cervical_imu_lab.services.analysis_comparison_rendering import _angle_panel

    rows = {
        str(i): {"series": "E1", "imu_angle": [0, 1, 2, 3, 4],
                 "video_angle": [i, 2 * i, np.nan, 3 * i, 4 * i]}
        for i in (1, 2, 3, 4)
    }
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    _angle_panel(ax, rows, set())  # Hidden traces still contribute to quartiles.
    assert not any(c.get_gid() == "iqr-video-band" for c in ax.collections)
    np.testing.assert_allclose(ax._analysis_video_iqr[1], [1.75, 3.5, np.nan, 5.25, 7])
    np.testing.assert_allclose(ax._analysis_video_iqr[2], [3.25, 6.5, np.nan, 9.75, 13])
    ax.set_ylim(-1, 17)  # The production renderer fixes common panel limits.
    limits = ax.get_xlim(), ax.get_ylim()
    analysis_legend(fig, [Line2D([], [])], ["Video median"])
    fig._analysis_figure_id = "comparison_angle_phase"
    fig._analysis_style = style2()
    for _ in range(2):
        apply_figure_typography(fig)
        bands = [c for c in ax.collections if c.get_gid() == "iqr-video-band"]
        assert len(bands) == 1
        assert len(bands[0].get_paths()) == 2  # No interpolation across missing data.
        assert bands[0].get_hatch() == "///"
        assert (ax.get_xlim(), ax.get_ylim()) == limits
        assert [t.get_text() for t in fig.legends[0].get_texts()].count("Video interquartile range") == 1


def test_saved_builtin_style2_refreshes_but_custom_sizes_survive(qtbot):
    from copy import deepcopy

    from cervical_imu_lab.ui.analysis_style_selector import AnalysisStyleSelector

    old = builtin_styles()
    old["Style 2"]["sizes"] = {"title": 15, "panel": 10, "label": 9, "tick": 8, "legend": 8, "annotation": 8}
    custom = deepcopy(old["Style 2"])
    custom["name"] = "My saved style"
    old[custom["name"]] = custom
    widget = AnalysisStyleSelector()
    qtbot.addWidget(widget)
    widget.restore({"profiles": old, "selected": "Style 2"})
    assert widget.encoded() == style2()
    assert widget.profiles[custom["name"]] == custom


@pytest.mark.parametrize("fid", [fid for fid in TITLES if fid.startswith("geometry")])
def test_geometry_styles(geometry_run, fid, tmp_path):
    service = ScientificFigureService()
    analysis = replace(make_analysis_specification(geometry_run), figure_style=style2())
    fig, _ = prepare_preview(service, geometry_run, analysis, fid, Event())
    verify_figure(fig, fid, tmp_path)
    if fid == "geometry_phase_summary":
        verify_heatmap_spacing(fig)
    if fid == "geometry_trial_scores":
        for ax in fig.axes:
            for label in ax.texts:
                if label.get_gid() == "geometry-score-label":
                    assert label.xy == label._geometry_score_anchor
                    assert label.get_position() == (16 if label.xy[0] == 0 else -16, 0)
                    assert label.get_ha() == ("left" if label.xy[0] == 0 else "right")
                    assert label.get_va() == "center"
                    assert float(label.get_text()) == pytest.approx(label.xy[1], abs=0.0051)


@pytest.mark.parametrize("fid", ("S1", "S2", "S3", "S4"))
def test_supplementary_styles_preserve_evidence(fid, monkeypatch, tmp_path):
    result = generated() if fid == "S4" else _grid_dataset().result
    captured = []
    original_prepare = analysis_supplementary.prepare_artifact

    def capture(figure_id, fig, *args):
        artifact = original_prepare(figure_id, fig, *args)
        captured.append(fig)
        return artifact

    monkeypatch.setattr(analysis_supplementary, "prepare_artifact", capture)
    legacy = analysis_supplementary.prepare(fid, result, "median_absolute", Event())
    styled = analysis_supplementary.prepare(fid, result, "median_absolute", Event(), style2())
    assert dict(legacy.files)["data.json"] == dict(styled.files)["data.json"]
    assert analysis_supplementary.matches_source(styled, result, "median_absolute", style2())
    assert not analysis_supplementary.matches_style(legacy, style2())
    assert not analysis_supplementary.matches_source(styled, result, "median_absolute")
    verify_figure(captured[-1], fid, tmp_path)
    if fid == "S1":
        fig = captured[-1]
        renderer = fig.canvas.get_renderer()
        top, bottom = fig.axes[0], fig.axes[3]
        gap = top.xaxis.label.get_window_extent(renderer).y0 - bottom.title.get_window_extent(renderer).y1
        assert gap / fig.dpi * 72 >= 23.9
        assert fig.axes[-1].yaxis.label.get_fontsize() == pytest.approx(10.35 * 1.15)
    if fid in {"S1", "S2", "S3"}:
        fig = captured[-1]
        for legend in [*fig.legends, *(a.get_legend() for a in fig.axes)]:
            if legend:
                assert all(t.get_fontsize() == pytest.approx(9.2 * 1.15) for t in legend.get_texts())
    if fid == "S3":
        bottom = captured[-1].axes[-1]
        assert bottom.yaxis.get_ticks_position() == "right"
        assert all(t.get_fontsize() == pytest.approx(9.2 * 1.15) for t in bottom.get_yticklabels())
        fig = captured[-1]
        renderer = fig.canvas.get_renderer()
        top_label = fig.axes[0].yaxis.label.get_window_extent(renderer)
        lower_label = fig.axes[1].yaxis.label.get_window_extent(renderer)
        assert top_label.y0 > lower_label.y1


def test_style_selection_saved_copies_and_restore(workspace, source, tmp_path, qtbot):
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication

    from cervical_imu_lab.ui.style import workbench_stylesheet

    QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    QApplication.instance().setFont(QFont("Segoe UI", 9))
    workspace.setStyleSheet(workbench_stylesheet())
    workspace.register_result(source, select=True)
    initial = workspace.current_specification()
    workspace.style_selector.combo.setCurrentText("Style 2")
    selected = workspace.current_specification()
    assert selected.sha256 != initial.sha256
    assert selected.source_sha256 == initial.source_sha256
    assert workspace.supplementary._style == style2()
    custom = builtin_styles()["Style 2"]
    custom.update(name="Manuscript")
    custom["sizes"]["title"] = 18
    workspace.style_selector.save_profile(custom)
    saved = json.loads(json.dumps(workspace.capture_state()))
    workspace.style_selector.combo.setCurrentText("Style 1")
    workspace.restore_state(saved, {source.run_id: source})
    assert workspace.style_selector.combo.currentText() == "Manuscript"
    assert json.loads(workspace.current_specification().figure_style)["sizes"]["title"] == 18
    assert workspace._preview_future is None
    workspace.style_selector.combo.setCurrentText("Style 1")
    assert workspace.current_specification() == initial
    workspace.style_selector.combo.setCurrentText("Style 2")
    workspace.show()
    qtbot.waitUntil(lambda: workspace.panel_preferences.ready)
    workspace.selection_card.set_collapsed(False)
    qtbot.wait(100)
    assert workspace.style_selector.isVisible()
    workspace.selection_card.grab().save(str(tmp_path / "style-selector.png"))


def test_validation_and_legacy_identity():
    profile = builtin_styles()["Style 2"]
    assert json.loads(encode(profile))["font_family"] == "Arial"
    assert encode(None) == ""
    profile["line_width_scale"] = -1
    with pytest.raises(ValueError, match="scales"):
        encode(profile)


@pytest.mark.parametrize("fid", ("comparison_angle_grid", "comparison_chain_grid"))
def test_all_22_grid_titles_match_recording_ids(fid, tmp_path):
    run = _full_demo_result()
    analysis = replace(make_analysis_specification(run), figure_style=style2())
    fig, _ = prepare_preview(ScientificFigureService(), run, analysis, fid, Event())
    directions = {
        1: ("flexion", "extension", "flexion", "extension", "flexion", "extension", "flexion"),
        2: ("flexion", "extension", "flexion", "extension", "flexion", "extension", "flexion"),
        3: ("flexion", "extension", "flexion", "extension", "flexion", "flexion", "extension", "flexion"),
    }
    expected = [
        f"E{bout} movement {index} {direction}"
        for bout, movements in directions.items()
        for index, direction in enumerate(movements, 1)
    ]
    assert [a.get_title() for a in fig.axes if a.get_visible()] == expected
    verify_figure(fig, fid, tmp_path)
    subset = replace(analysis, cohort_trial_ids=("E3_6", "E3_7", "E3_8"), visible_trial_ids=("E3_6", "E3_8"))
    filtered, _ = prepare_preview(ScientificFigureService(), run, subset, fid, Event())
    assert [a.get_title() for a in filtered.axes if a.get_visible()] == expected[-3:]


def test_repeatability_heatmap_labels_and_values(tmp_path):
    run = _full_demo_result()
    analysis = make_analysis_specification(run)
    service = ScientificFigureService()
    original, _ = prepare_preview(service, run, analysis, "sensor_phase_heatmap", Event())
    styled, _ = prepare_preview(
        service, run, replace(analysis, figure_style=style2()), "sensor_phase_heatmap", Event()
    )
    assert [ax.get_title() for ax in styled.axes[:4]] == [
        "Flexion tangent variability",
        "Extension tangent variability",
        "Flexion displacement variability",
        "Extension displacement variability",
    ]
    for old, new in zip(original.axes[:4], styled.axes[:4], strict=True):
        np.testing.assert_array_equal(old.images[0].get_array(), new.images[0].get_array())
    verify_figure(styled, "sensor_phase_heatmap", tmp_path)
    verify_heatmap_spacing(styled)


def verify_heatmap_spacing(fig):
    renderer = fig.canvas.get_renderer()
    axes = [a for a in fig.axes if not getattr(a, "_colorbar", None) and a.get_visible()]
    rows = sorted({round(a.get_position().y0, 5) for a in axes})
    lower = [a for a in axes if round(a.get_position().y0, 5) == rows[0]]
    upper = [a for a in axes if round(a.get_position().y0, 5) == rows[1]]
    gap = min(a.get_tightbbox(renderer).y0 for a in upper) - max(a.get_tightbbox(renderer).y1 for a in lower)
    assert gap / fig.dpi * 72 == pytest.approx(24, abs=0.1)
    for bar in (a for a in fig.axes if getattr(a, "_colorbar", None)):
        host = bar._colorbar.mappable.axes.get_position()
        assert bar.get_position().y0 == pytest.approx(host.y0)
        assert bar.get_position().height == pytest.approx(host.height)


def test_signed_sensitivity_is_not_relabelled_absolute(monkeypatch):
    captured = []
    monkeypatch.setattr(
        analysis_supplementary, "prepare_artifact", lambda fid, fig, *args: captured.append(fig)
    )
    analysis_supplementary.prepare("S1", _grid_dataset().result, "median_signed", Event(), style2())
    apply_figure_typography(captured[0])
    assert captured[0].axes[-1].get_ylabel() == "Signed median difference (degrees)"


def test_custom_profile_text_palette_and_scaling_are_idempotent():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    (line,) = ax.plot([0, 1], [2, 3], color="#2864ff", lw=1, marker="o", ms=3)
    ax.set_xticks([0, 1], ["E1", "E2"])
    profile = builtin_styles()["Style 2"]
    profile.update(
        name="Custom",
        line_width_scale=2,
        marker_size_scale=1.5,
        color_replacements={"#2864ff": "#ff0000"},
        text_replacements={"E1": "First bout"},
    )
    fig._analysis_figure_id = "comparison_angle_phase"
    fig._analysis_style = encode(profile)
    fig.suptitle("Original")
    apply_figure_typography(fig)
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["First bout", "E2"]
    from matplotlib.colors import to_hex

    assert to_hex(line.get_color()) == "#ff0000"
    for _ in range(2):
        apply_figure_typography(fig)
        assert line.get_linewidth() == 2
        assert line.get_markersize() == 4.5
        np.testing.assert_array_equal(line.get_xydata(), [[0, 2], [1, 3]])
