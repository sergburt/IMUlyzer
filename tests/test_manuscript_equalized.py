"""Numerical, artwork and storage contracts for the manuscript export."""

from io import BytesIO
from queue import Queue
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pypdf import PdfWriter

from cervical_imu_lab.services.manuscript import data
from cervical_imu_lab.services.manuscript.export import FIGURES, prepare_manuscript_export
from cervical_imu_lab.services.manuscript.omission import omission_figure
from cervical_imu_lab.services.manuscript.pages import pdf_bytes, tiff_bytes
from cervical_imu_lab.services.manuscript.parameter_results import parameter_panels
from cervical_imu_lab.services.manuscript.style import apply_print_style


def test_tiff_alignment_padding_is_deterministic_without_changing_strips():
    stream = BytesIO()
    Image.new("RGB", (30, 18), "white").save(stream, format="TIFF", compression="tiff_lzw")
    with Image.open(stream) as image:
        end = max(offset + size for offset, size in zip(image.tag_v2[273], image.tag_v2[279], strict=True))
    original = stream.getvalue()
    assert end % 2 and int.from_bytes(original[4:8], "little" if original[:2] == b"II" else "big") == end + 1
    noisy = original[:end] + b"\xff" + original[end + 1 :]
    assert tiff_bytes(BytesIO(noisy)) == original[:end] + b"\x00" + original[end + 1 :]


def movement(trial_id, series, end):
    positions = np.zeros((2, 8, 2))
    positions[:, :, 0] = np.arange(8)
    positions[-1, -1] += end
    video = positions.copy()
    video[-1, -1] -= 2 * np.array(end)
    return SimpleNamespace(
        trial_id=trial_id,
        bout=series,
        direction="flexion",
        imu=positions,
        video=video,
        extras={"native_time_relative_s": np.array([0.0, 1.0])},
    )


def test_opposite_motion_has_equal_lengths_and_nonzero_vector_gap():
    trial = movement("E1_1", "E1", (0.0, 5.0))
    bundle = SimpleNamespace(trials=[trial])
    row = data.endpoint_rows(bundle)[-1]
    assert row["absolute_magnitude_difference_mm"] == 0
    assert row["vector_disagreement_mm"] == row["y"] == 10
    assert data.endpoint_rows(bundle)[0]["vector_disagreement_mm"] == 0


def test_intervals_use_within_recording_series_variation():
    original = []
    for direction in data.DIRECTIONS:
        for node in data.ORDER[1:]:
            for series, displacement in (("E1", 0.0), ("E2", 20.0)):
                for i in range(2):
                    original.append(
                        dict(
                            direction=direction,
                            sensor_id=node,
                            series=series,
                            trial_id=f"{series}_{i}",
                            x=displacement,
                            y=0.0,
                        )
                    )
    _, intervals = data.endpoint_intervals(original)
    for row in intervals:
        expected = 10.0 if row["component"] == "x" else 0.0
        assert row["ci95_low_mm"] == row["mean_mm"] == row["ci95_high_mm"] == expected


def test_omission_counts_all_endpoint_preserving_layouts_and_retained_zeros():
    trial = movement("E1_1", "E1", (0.0, 0.0))
    trial.imu[:, 4, 1] = 2.0
    other = SimpleNamespace(**{**vars(trial), "direction": "extension"})
    scores = data.omission_scores(SimpleNamespace(trials=[trial, other]), Event())["flexion"]
    assert [len(scores[n][1]) for n in range(2, 9)] == [1, 6, 15, 20, 15, 6, 1]
    assert scores[2][0][0] == pytest.approx(2 / np.sqrt(6))
    assert scores[2][2][0, -1] == 0.0
    assert np.all(scores[8][2] == 0.0)


def test_parameter_results_never_borrow_another_runs_setting_files(tmp_path):
    bundle = SimpleNamespace(provenance={"run_sha256": "a" * 64})
    (tmp_path / ("b" * 64)).mkdir()
    with pytest.raises(ValueError, match="No saved parameter trajectories"):
        parameter_panels(bundle, Event(), tmp_path)


def test_omission_range_has_its_own_symbol_and_legend():
    flex = movement("E1_1", "E1", (0.0, 0.0))
    ext = SimpleNamespace(**{**vars(flex), "direction": "extension"})
    scores = data.omission_scores(SimpleNamespace(trials=[flex, ext]), Event())
    fig = omission_figure(scores)
    apply_print_style(8, fig)
    try:
        labels = [t.get_text() for t in fig.legends[0].get_texts()]
        assert labels == [
            "Number of retained nodes",
            *map(str, range(2, 9)),
            "Median and interquartile range",
            "Median and full layout range",
        ]
        for index, ax in enumerate(fig.axes):
            for interval in ax.containers:
                mark = interval.lines[0]
                assert mark.get_alpha() == 0.8
                if index in (2, 3):
                    assert mark.get_marker() == "D"
                    assert mark.get_markeredgewidth() == 0
                    assert mark.get_markersize() * np.sqrt(2) == pytest.approx(5)
                else:
                    assert mark.get_marker() == "_"
    finally:
        fig.clear()


def test_raster_diamond_is_symmetric_about_the_stem_at_the_median():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from cervical_imu_lab.services.manuscript.omission_raster import range_row_pixels

    fig = Figure(figsize=(2, 2), dpi=300)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8], xlim=(0, 3), ylim=(0, 10))
    ax.set_axis_off()
    x, median = 1.234, 3.25
    interval = ax.errorbar(x, median, yerr=[[1], [5]], fmt="D", ms=5 / np.sqrt(2),
                           markeredgewidth=0.7, color="black", elinewidth=0.8, capsize=1.6)
    interval.lines[0].set(markeredgewidth=0, markeredgecolor="none")
    apply_print_style(8, fig)
    pixels = np.asarray(range_row_pixels(fig, [ax], legend=False))[:, :, 0]
    expected_y = fig.canvas.get_width_height()[1] - ax.transData.transform((x, median))[1] - 0.5
    mid = round(expected_y)
    stem = np.flatnonzero(pixels[mid - 20] < 128)
    centre = (stem[0] + stem[-1]) // 2
    glyph = pixels[mid - 12 : mid + 13, centre - 12 : centre + 13]
    assert np.array_equal(glyph, glyph[:, ::-1])
    widths = (glyph < 128).sum(axis=1)
    # The threshold excludes antialiased tips, especially between adjacent pixel rows.
    assert abs(widths.max() - 5 * fig.dpi / 72) <= 2
    widest = np.flatnonzero(widths == widths.max()).mean() + mid - 12
    assert abs(widest - expected_y) < 1


@pytest.mark.parametrize("diagram_available", [True, False])
def test_partial_export_retains_current_numbering_and_explains_availability(monkeypatch, diagram_available):
    def diagram():
        if not diagram_available:
            raise FileNotFoundError("Figure 2 requires a browser")
        book = PdfWriter()
        book.add_blank_page(100, 100)
        return {"tiff": b"tiff", "png": b"png", "pdf": pdf_bytes(book)}, (300, 300), b"<svg/>"

    monkeypatch.setattr("cervical_imu_lab.services.manuscript.export.workflow_page", diagram)
    art = prepare_manuscript_export([], {}, Event(), Queue(), None)
    assert list(FIGURES) == list(range(3, 11))
    assert [e["number"] for e in art.entries] == list(range(2, 11))
    assert art.exported_count == int(diagram_available)
    if diagram_available:
        assert art.entries[0]["source_type"] == "author-supplied Draw.io diagram"
        assert "Article/Figure_2.drawio.svg" in dict(art.files)
    else:
        assert art.entries[0]["reason"] == "Figure 2 requires a browser"
    assert all(e["status"] == "skipped" and e["reason"] for e in art.entries[1:])
    assert all(f"Article/Figures_{first}-10.pdf" not in dict(art.files) for first in (2, 3))
