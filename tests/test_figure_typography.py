"""Artwork-only updates must retain metrics, warning marks and native exports."""

from io import BytesIO
from threading import Event

import pytest
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.text import Text
from test_analysis_geometry import geometry_run  # noqa: F401

from cervical_imu_lab.services.analysis_geometry import build_geometry_data
from cervical_imu_lab.services.analysis_geometry_rendering import draw_geometry
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.figure_typography import apply_figure_typography, figure_font
from cervical_imu_lab.services.generated_figure_artifact import prepare_artifact
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


@pytest.mark.parametrize("figure_id", ["geometry_retained_postures", "geometry_phase_summary",
                                     "geometry_trial_scores", "geometry_location_scores"])
def test_requested_geometry_subtitles_removed(geometry_run, figure_id):
    fig, _ = prepare_preview(ScientificFigureService(), geometry_run,
                             make_analysis_specification(geometry_run), figure_id, Event())
    assert not any(t.get_visible() and t.get_text().startswith(("Saved IMU", "Frozen IMU"))
                   for t in fig.texts)
    fig.savefig(BytesIO(), format="png", dpi=50)
    assert all(t.get_fontfamily()[0] == figure_font()[0] for t in fig.findobj(match=Text))


@pytest.mark.parametrize("figure_id", ["geometry_trial_scores", "geometry_location_scores"])
def test_geometry_points_unconnected_but_warnings_retained(geometry_run, figure_id):
    data = build_geometry_data(geometry_run, figure_id)
    data["_direction_sign_flags"] = {"primary": {"E1_1": False}}
    fig = draw_geometry(Figure(), figure_id, data)
    trial_marks = [line for ax in fig.axes for line in ax.lines
                   if str(line.get_gid()).startswith("geometry-trial:")]
    assert trial_marks
    assert all(len(line.get_xdata()) == 1 for line in trial_marks)
    assert any(line.get_marker() == "x" for line in trial_marks)
    assert any(line.get_marker() == "D" for line in trial_marks)
    assert any(ax.get_ylabel() for ax in fig.axes)


def test_typography_preserves_styles_without_global_rc_changes():
    before = rcParams.copy()
    fig = Figure()
    ax = fig.subplots()
    ax.plot([0, 1], [-1, 2], label="Trial")
    title = ax.set_title("Bold heading", weight="bold")
    note = ax.text(.5, .5, "Italic", style="italic")
    ax.legend()
    fig.colorbar(ax.imshow([[0, 1], [2, 3]]), ax=ax)
    apply_figure_typography(fig)
    # New tick labels must inherit the family when limits/ticks change later.
    ax.set_xticks(range(15))
    fig.savefig(BytesIO(), format="png")
    assert title.get_weight() == "bold" and note.get_style() == "italic"
    assert all(t.get_fontfamily()[0] == figure_font()[0] for t in fig.findobj(match=Text))
    assert dict(rcParams) == dict(before)


def test_native_export_formats_share_font():
    fig = Figure(figsize=(4, 3))
    fig.subplots().set_title("Figure typography · E→F · λ · −1°")
    artifact = prepare_artifact("font-test", fig, {}, {}, None, {}, Event())
    files = dict(artifact.files)
    assert files["figure.png"].startswith(b"\x89PNG")
    assert files["figure.pdf"].startswith(b"%PDF")
    assert b"<svg" in files["figure.svg"]
    assert fig._figure_font_family == figure_font()[0]
    assert all(t.get_fontfamily()[0] == figure_font()[0] for t in fig.findobj(match=Text))


def test_catalogue_prefix_is_removed_only_from_artwork_title():
    from cervical_imu_lab.services.analysis_figure_labels import analysis_figure_label

    label = analysis_figure_label("geometry_trial_scores", "Trial scores")
    assert label == "A35 · Trial scores"
    fig = Figure()
    fig.suptitle(label)
    fig.subplots().set_xlabel("A35 comparison reference")
    apply_figure_typography(fig)
    assert fig._suptitle.get_text() == "Trial scores"
    assert fig.axes[0].get_xlabel() == "A35 comparison reference"


def test_a25_title_matches_repeatability_style():
    from test_endpoint_statistics import _full_demo_result

    run = _full_demo_result()
    fig, _ = prepare_preview(ScientificFigureService(), run,
                            make_analysis_specification(run), "sensor_phase_heatmap", Event())
    title = fig._suptitle
    from cervical_imu_lab.services.analysis_artwork_style import TITLE
    assert title.get_fontsize() == TITLE
    assert title.get_weight() == "bold"
    assert title.get_ha() == "center"
    assert title.get_position()[0] == .5
    fig.savefig(BytesIO(), format="png", dpi=80)
    renderer = fig.canvas.get_renderer()
    bounds = title.get_window_extent(renderer)
    assert bounds.x0 >= 0 and bounds.x1 <= fig.bbox.x1
    assert all(bounds.y0 > ax.get_tightbbox(renderer).y1 for ax in fig.axes)


def test_analysis_reuses_only_same_artwork_revision(monkeypatch, geometry_run):  # noqa: F811
    from cervical_imu_lab.services import analysis_figure_cache
    service = ScientificFigureService()
    analysis = make_analysis_specification(geometry_run)
    monkeypatch.setattr(analysis_figure_cache, "renderer_identity", lambda: "first-style")
    args = service, geometry_run, analysis, "comparison_chain_postures", Event()
    first, specification = prepare_preview(*args)
    same, _ = prepare_preview(*args, existing_figure=first, existing_specification=specification)
    assert same is first
    monkeypatch.setattr(analysis_figure_cache, "renderer_identity", lambda: "new-style")
    changed, new_specification = prepare_preview(*args, existing_figure=first,
                                               existing_specification=specification)
    assert changed is not first
    assert changed._analysis_renderer_identity == "new-style"
    assert new_specification.figure_data_sha256 == specification.figure_data_sha256
