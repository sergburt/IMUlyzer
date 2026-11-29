"""Shared numerical records are reused, not reinterpreted by display workspaces."""

import json
from copy import deepcopy
from dataclasses import fields, replace

import numpy as np
import pytest
from test_shared_video_measurement_invariants import (
    dataset_fixture,
    frozen_alignment,
    retained_run,
    tracked_evidence,
    video_identity,
)

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.video.measurement_dataset import dataset_from_tracking, validate_dataset
from cervical_imu_lab.video.shared_comparison import compare_native_positions, compare_trial


def test_methods_native_and_run_retained_comparisons_are_numerically_identical():
    run, dataset, alignment = retained_run(), dataset_fixture(), frozen_alignment()
    displayed = compare_trial(run, "E1_1", dataset)
    methods = compare_native_positions(
        [2.0, 2.1, 2.2],
        run.positions,
        run.diagnostics["sensor_ids"],
        dataset,
        alignment,
        run_id=run.run_id,
        run_sha256=result_semantic_sha256(run),
        trial_id="E1_1",
        configuration_sha256=hash_object(dict(run.parameters)),
        frame_mode=run.parameters["reference_frame_mode"],
    )
    assert methods["endpoint"] == displayed["endpoint"]
    for group in ("angle", "spatial"):
        for key, actual in methods[group].items():
            expected = displayed[group][key]
            if isinstance(actual, list) and actual and not isinstance(actual[0], str):
                np.testing.assert_allclose(np.asarray(actual, float), np.asarray(expected, float), atol=1e-12)
            elif isinstance(actual, float):
                assert actual == pytest.approx(expected, abs=1e-12)
            else:
                assert actual == expected


def test_geometry_reference_edges_outside_tracking_are_frozen_without_refit():
    tracking = tracked_evidence()
    geometry = {
        "frame_index": 0,
        "timestamp_s": 0.0,
        "endpoints_xy": tracking.endpoints_xy[0],
        "sensor_ids": tracking.sensor_ids,
        "source_video_sha256": "b" * 64,
    }
    # The reference is an independently captured annotation, not another sample
    # inserted into tracking or a clock baseline.
    tracking = replace(
        tracking,
        **{
            field.name: getattr(tracking, field.name)[1:]
            for field in fields(tracking)
            if isinstance(getattr(tracking, field.name), np.ndarray)
        },
    )
    dataset = dataset_from_tracking(tracking, video_identity(), initial_geometry=geometry)
    assert dataset["scale"]["mm_per_px"] == 1.0
    assert dataset["scale"]["reference_frame"] == 0
    assert dataset["tracking"]["frame_indices"] == [1, 2, 3, 4]
    result = compare_trial(retained_run(), "E1_1", dataset)
    assert result["endpoint"]["available"]
    assert result["spatial"]["scale"]["mm_per_px"] == 1.0


def test_provided_original_pts_are_checked_by_exact_frame_index():
    tracking = tracked_evidence()
    identity = {**video_identity(), "timestamps_s": tracking.timestamps_s.tolist()}
    dataset = dataset_from_tracking(tracking, identity)
    validate_dataset(dataset)
    identity["timestamps_s"][2] = 0.201
    with pytest.raises(ValueError, match="presentation timestamps"):
        dataset_from_tracking(tracking, identity)


def test_body_reference_uses_saved_anchor_and_does_not_guess_start():
    run = retained_run()
    run = replace(run, parameters={**run.parameters, "reference_frame_mode": "base_body_relative"})
    missing = compare_trial(run, "E1_1", dataset_fixture())
    assert missing["endpoint"]["available"]
    assert not missing["spatial"]["available"]
    assert "reference time" in missing["reason"]
    anchored = replace(run, parameters={**run.parameters, "curve_reference_sample": "end"})
    result = compare_trial(anchored, "E1_1", dataset_fixture())
    assert result["available"]
    assert result["binding"]["spatial_reference_time_s"] == pytest.approx(0.2)
    assert result["endpoint"]["signed_difference_deg"] == pytest.approx(0.0, abs=1e-12)


def test_registry_reopen_reuses_historical_calculations_without_recalculation(monkeypatch):
    run, dataset = retained_run(), dataset_fixture()
    registry = SharedVideoRegistry()
    registry.bind(run.run_id, "E1_1", dataset, frozen_alignment())
    expected = registry.compare(run, "E1_1", run_sha256=result_semantic_sha256(run))
    snapshot = json.loads(json.dumps(registry.to_dict(), allow_nan=False))
    restored = SharedVideoRegistry()
    from cervical_imu_lab.video import shared_comparison

    monkeypatch.setattr(shared_comparison, "compare_trial", lambda *_a, **_kw: pytest.fail("Recalculated"))
    restored.restore(snapshot)
    actual = restored.compare(run, "E1_1", run_sha256=result_semantic_sha256(run))
    assert actual == expected
    actual["endpoint"]["signed_difference_deg"] = 99.0
    assert restored.compare(run, "E1_1", run_sha256=result_semantic_sha256(run)) == expected


def test_video_and_analysis_plot_instances_keep_exact_shared_arrays(qtbot):
    from cervical_imu_lab.ui.shared_video_views import SharedVideoPlots

    dataset, record = dataset_fixture(), compare_trial(retained_run(), "E1_1", dataset_fixture())
    before = deepcopy(record)
    video, analysis = SharedVideoPlots(), SharedVideoPlots()
    qtbot.addWidget(video)
    qtbot.addWidget(analysis)
    video.set_measurements(dataset, [record])
    analysis.set_measurements(dataset, [record])
    assert video.records == analysis.records == [before]
    video.set_playhead(0.2)
    analysis.set_playhead(0.3)
    video.tabs.setCurrentIndex(3)
    analysis.tabs.setCurrentIndex(1)
    assert video.records == analysis.records == [before]
    assert video.dataset == analysis.dataset == dataset
    assert video.tabs.count() == analysis.tabs.count() == 4


def test_body_rotation_spatial_anchor_is_end_while_angle_baseline_stays_start():
    tracking = tracked_evidence()
    orientation = np.tile(np.linspace(-np.pi / 2, -np.pi / 3, 5)[:, None], (1, 8))
    vector = 10 * np.stack((np.cos(orientation), np.sin(orientation)), axis=-1)
    edges = np.stack((tracking.centers_xy - vector / 2, tracking.centers_xy + vector / 2), axis=-2)
    tracking = replace(tracking, endpoints_xy=edges, orientation_rad=orientation)
    dataset = dataset_from_tracking(tracking, video_identity(), initial_geometry={"reference_frame": 0})
    run = retained_run()
    run = replace(
        run,
        parameters={
            **run.parameters,
            "reference_frame_mode": "base_body_relative",
            "curve_reference_sample": "end",
        },
    )
    result = compare_trial(run, "E1_1", dataset)
    video_positions = np.asarray(result["spatial"]["video_positions_mm"])
    gravity = run.positions[..., :2]
    np.testing.assert_allclose(video_positions[-1], gravity[-1], atol=1e-12)
    assert not np.allclose(video_positions[0], gravity[0])
    assert result["angle"]["video_angle_deg"][0] == pytest.approx(0.0)
    assert result["endpoint"]["signed_difference_deg"] == pytest.approx(0.0, abs=1e-12)
