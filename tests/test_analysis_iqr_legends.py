"""The legend describes the actual green band without changing statistics."""

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from cervical_imu_lab.services.analysis_comparison_rendering import draw_comparison


@pytest.mark.parametrize("difference", [False, True])
def test_angle_iqr_legend_matches_band_and_fits(difference, tmp_path):
    profiles = {
        f"E1_{i}": {
            "series": "E1", "direction": "flexion",
            "imu_angle": [0, i, 2 * i], "video_angle": [0, 3 * i, 4 * i],
        }
        for i in range(1, 5)
    }
    data = {
        "visible_trial_ids": list(profiles),
        "paired_video": {
            "cohort_trial_ids": list(profiles),
            "branches": {"primary": {"profiles": profiles}},
        },
    }
    figure_id = "comparison_angle_disagreement" if difference else "comparison_angle_phase"
    fig = draw_comparison(Figure(), figure_id, data)
    labels = [t.get_text() for t in fig.legends[0].texts]
    expected = "Paired-difference IQR · 25–75%" if difference else "IMU IQR · 25–75%"
    assert expected in labels
    assert ("Median IMU − Video" if difference else "IMU median") in labels
    assert difference or "Video median" in labels
    assert any("not a confidence interval" in t.get_text() for t in fig.texts)
    values = np.array([p["imu_angle"] for p in profiles.values()], float)
    if difference:
        values -= np.array([p["video_angle"] for p in profiles.values()], float)
    q25, median, q75 = np.percentile(values, [25, 50, 75], axis=0)
    median_line = next(line for line in fig.axes[0].lines if line.get_linewidth() == 2)
    np.testing.assert_allclose(median_line.get_ydata(), median)
    vertices = fig.axes[0].collections[0].get_paths()[0].vertices
    assert vertices[:, 1].min() == pytest.approx(q25.min())
    assert vertices[:, 1].max() == pytest.approx(q75.max())
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    renderer = canvas.get_renderer()
    legend = fig.legends[0].get_window_extent(renderer)
    assert legend.x0 >= 0 and legend.x1 <= fig.bbox.width
    assert legend.y0 > max(ax.title.get_window_extent(renderer).y1 for ax in fig.axes)
    fig.savefig(tmp_path / f"{figure_id}.png")
    fig.clear()
