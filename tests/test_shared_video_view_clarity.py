"""Quick-view presentation never invents unavailable comparison measurements."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
from test_shared_video_measurement_invariants import dataset_fixture, frozen_alignment, retained_run

from cervical_imu_lab.services.estimator_branches import iter_estimator_branches
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.ui.shared_video_views import SharedVideoAnalysisPanel, SharedVideoPlots
from cervical_imu_lab.video.shared_comparison import compare_trial


def test_unpaired_chain_uses_original_frame_and_frozen_scale_only(qtbot):
    dataset = dataset_fixture()
    original = deepcopy(dataset)
    view = SharedVideoPlots()
    qtbot.addWidget(view)
    view.set_measurements(dataset, [])
    view.set_playhead(0.4)
    assert len(view._chains) == 1
    assert view._chains[0].name == "Video only — unpaired"
    centers = np.asarray(dataset["tracking"]["centers_xy"][-1])
    expected = (centers - centers[-1]) * (1.0, -1.0)
    np.testing.assert_allclose(view._chains[0].points, expected)
    assert "original frame 4" in view.message.text()
    assert view._series[1] == view._series[2] == []
    assert len(view._series[3]) == 8
    assert view.dataset == dataset == original
    view.set_playhead(1.0)
    assert view._chains == []
    assert "no extrapolation" in view.message.text()


def test_available_angle_still_reports_missing_spatial_anchor_and_shows_unpaired_chain(qtbot):
    run = retained_run()
    run = replace(run, parameters={**run.parameters, "reference_frame_mode": "base_body_relative"})
    dataset = dataset_fixture()
    comparison = compare_trial(run, "E1_1", dataset)
    assert comparison["available"] and not comparison["spatial"]["available"]
    before = deepcopy(comparison)
    view = SharedVideoPlots()
    qtbot.addWidget(view)
    view.set_measurements(dataset, [comparison])
    assert comparison["reason"] in view.message.text()
    assert "unpaired" in view._chains[0].name
    assert len(view._series[1]) == 3  # The available shared angle is not discarded.
    assert view._series[2] == []
    assert comparison == before == view.records[0]


def test_analysis_summary_uses_plain_metric_and_coverage_labels(qtbot):
    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(), frozen_alignment())
    panel = SharedVideoAnalysisPanel(registry)
    qtbot.addWidget(panel)
    panel.show()
    panel.set_scope(run, ("E1_1",), tuple(iter_estimator_branches(run)))
    assert "Median absolute endpoint disagreement" in panel.summary.text()
    assert "1/1 trials (100% coverage)" in panel.summary.text()
    assert "{" not in panel.summary.text()
