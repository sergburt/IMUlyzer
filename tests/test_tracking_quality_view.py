"""Missing holders stay visible without altering shared measurement evidence."""

from copy import deepcopy

import numpy as np
import pytest
from test_shared_video_measurement_invariants import dataset_fixture

from cervical_imu_lab.ui import plotting
from cervical_imu_lab.ui.shared_video_views import SharedVideoPlots
from cervical_imu_lab.ui.tracking_quality import validity_intervals


@pytest.mark.parametrize("backend", ["pyqtgraph", "matplotlib"])
def test_missing_sensor_has_own_red_lane_and_confidence_remains_missing(qtbot, monkeypatch, backend):
    if backend == "matplotlib":
        monkeypatch.setattr(plotting, "_PG_AVAILABLE", False)
    dataset = dataset_fixture(missing=True)
    before = deepcopy(dataset)
    view = SharedVideoPlots()
    qtbot.addWidget(view)
    view.set_measurements(dataset, [])
    quality = view.plots[3]
    assert quality.visibility.backend_name == backend
    assert quality.row_labels == ["S1 (1/5)"] + [f"S{i} (0/5)" for i in range(2, 9)]
    missing = [run for run in quality.intervals if not run[3]]
    assert len(missing) == 1
    assert missing[0][:2] == pytest.approx((.15, .25))
    assert missing[0][2] == 0  # S1, never hidden by the seven valid holders.
    assert np.isnan(view._series[3][0].y[2])
    assert len(view._series[3]) == 8
    for timestamp in (.1, .2, .3):
        view.set_playhead(timestamp)
    assert quality.visibility._cursor_value == quality.confidence._cursor_value == .3
    if backend == "matplotlib":
        assert len(quality.visibility._axes.lines) == 1
        assert len(quality.confidence._axes.lines) == 9  # Eight traces and ONE cursor.
    view.set_visible_branches([])
    if backend == "matplotlib":
        assert len(quality.confidence._axes.lines) == 9
    assert view.dataset == dataset == before
    assert len([run for run in quality.intervals if not run[3]]) == 1
    view.set_measurements(None, [])
    view.set_playhead(None)
    assert quality.intervals == quality.row_labels == []
    assert quality.visibility._cursor_value is None


def test_all_rejected_and_unknown_confidence_do_not_hide_or_change_validity(qtbot):
    dataset = dataset_fixture()
    dataset["tracking"]["valid"] = np.zeros((5, 8), bool).tolist()
    view = SharedVideoPlots()
    qtbot.addWidget(view)
    view.set_measurements(dataset, [])
    quality = view.plots[3]
    assert len(quality.intervals) == 8
    assert all(not run[3] for run in quality.intervals)
    assert all("(5/5)" in label for label in quality.row_labels)
    dataset["tracking"]["valid"][0][0] = True
    dataset["tracking"]["confidence"][0][0] = None
    view.set_measurements(dataset, [])
    assert any(run[2] == 0 and run[3] for run in quality.intervals)
    assert np.isnan(view._series[3][0].y[0])


def test_visibility_does_not_bridge_untracked_original_frames():
    intervals = validity_intervals([0., .1, .4], [0, 1, 4], [[True], [True], [True]])
    assert len(intervals) == 2
    assert intervals[0][:2] == pytest.approx((-.05, .15))
    assert intervals[1][:2] == pytest.approx((.35, .45))
    assert validity_intervals([], [], np.empty((0, 8), bool)) == []
    assert len(validity_intervals([1.], [30], [[False]])) == 1
