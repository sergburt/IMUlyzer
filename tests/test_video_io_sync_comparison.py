"""Video timestamps, registration, agreement and uncertainty invariants."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.video.comparison import (
    compare_angle_series,
    compare_holder_orientation_series,
    compare_sensor_trajectories,
    external_angle_from_positions,
    holder_relative_orientation_changes_deg,
    holder_relative_positions,
)
from cervical_imu_lab.video.io import VideoReader, discover_corpus_videos
from cervical_imu_lab.video.models import HolderGeometryProfile
from cervical_imu_lab.video.persistence import load_annotation_session, save_annotation_session
from cervical_imu_lab.video.synchronization import (
    SynchronizationAnchor,
    SynchronizationModel,
    estimate_affine_alignment,
    fit_anchor_alignment,
    interpolate_visible,
)
from cervical_imu_lab.video.uncertainty import (
    HolderUncertaintyBudget,
    estimate_holder_pose_uncertainty,
    monte_carlo_holder_center,
)


def test_retained_video_preserves_real_irregular_pts_and_rotation() -> None:
    from pathlib import Path

    repository = Path(__file__).resolve().parents[2]
    paths = discover_corpus_videos(repository)
    assert set(paths) == {"E1", "E2", "E3"}
    with VideoReader(paths["E1"]) as reader:
        observed = reader.timestamps()
        assert observed.shape == (3860,)
        assert reader.metadata.rotation_deg == 180
        assert reader.metadata.upright_width_px == 1920
        assert reader.metadata.codec_name == "hevc"
        assert reader.metadata.codec_profile == "Main 10"
        assert reader.metadata.bit_depth == 10
        assert reader.metadata.colour_primaries == "bt2020"
        assert reader.metadata.colour_transfer == "arib-std-b67-hlg"
        assert np.unique(np.round(np.diff(observed), 7)).size >= 2
        assert reader.frame(100).timestamp_s == pytest.approx(observed[100])
        assert reader.frame(101).index == 101
        assert reader.frame_at_time(observed[103] + 0.001).index == 103
        assert [frame.index for frame in reader.iter_frames(100, 105, 2)] == [100, 102, 104]


def test_weighted_anchor_fit_preserves_affine_time_mapping() -> None:
    anchors = (
        SynchronizationAnchor(0.0, 12.25),
        SynchronizationAnchor(5.0, 17.30),
        SynchronizationAnchor(9.0, 21.34),
    )
    model = fit_anchor_alignment(anchors)
    assert model.scale == pytest.approx(1.01)
    assert model.offset_s == pytest.approx(12.25)
    assert model.residual_s < 1e-10
    assert model.diagnostics["hardware_synchronized"] is False
    assert model.diagnostics["residual_is_structural"] is False


def test_exact_two_anchor_affine_fit_does_not_claim_independent_precision() -> None:
    model = fit_anchor_alignment(
        (SynchronizationAnchor(0.0, 8.0), SynchronizationAnchor(2.0, 10.02))
    )
    assert model.residual_s == pytest.approx(0.0, abs=1e-12)
    assert model.diagnostics["residual_is_structural"] is True
    assert model.confidence <= 0.5


def test_bounded_signal_alignment_identifies_nominated_window_only() -> None:
    imu_time = np.linspace(0.0, 4.0, 300)
    video_time = np.linspace(8.0, 13.0, 500)
    imu_signal = np.sin(imu_time * 1.7) + 0.15 * np.cos(imu_time * 4.2)
    video_signal = np.sin((video_time - 8.4) * 1.7) + 0.15 * np.cos((video_time - 8.4) * 4.2)
    model = estimate_affine_alignment(
        imu_time,
        imu_signal,
        video_time,
        video_signal,
        initial_offset_s=8.35,
        max_offset_adjustment_s=0.25,
    )
    assert model.offset_s == pytest.approx(8.4, abs=0.04)
    assert model.confidence > 0.85
    assert model.diagnostics["independent_timing_validation"] is False
    assert np.isnan(model.residual_s)
    assert model.diagnostics["timing_residual_identifiable"] is False


def test_signal_alignment_does_not_bridge_unobserved_video_interval() -> None:
    imu_time = np.linspace(0.0, 4.0, 300)
    video_time = np.linspace(8.0, 13.0, 500)
    imu_signal = np.sin(imu_time * 1.7) + 0.15 * np.cos(imu_time * 4.2)
    video_signal = np.sin((video_time - 8.4) * 1.7) + 0.15 * np.cos((video_time - 8.4) * 4.2)
    video_signal[(video_time > 9.6) & (video_time < 10.4)] = np.nan
    model = estimate_affine_alignment(
        imu_time,
        imu_signal,
        video_time,
        video_signal,
        initial_offset_s=8.4,
        max_offset_adjustment_s=0.1,
    )
    assert model.diagnostics["missing_video_samples_are_not_bridged"] is True
    assert model.diagnostics["overlap_fraction"] < 0.9
    assert np.isnan(model.residual_s)
    assert model.diagnostics["timing_residual_identifiable"] is False


def test_visibility_interpolation_never_fills_an_occlusion_gap() -> None:
    times = np.arange(6, dtype=np.float64)
    values = times * 2.0
    target = np.asarray([0.5, 2.5, 4.5])
    visible = np.asarray([True, True, False, False, True, True])
    observed = interpolate_visible(times, values, target, visible=visible)
    assert observed[0] == pytest.approx(1.0)
    assert np.isnan(observed[1])
    assert observed[2] == pytest.approx(9.0)


def test_angle_and_spatial_comparison_report_disagreement_not_accuracy() -> None:
    times = np.linspace(0.0, 2.0, 20)
    imu_angle = times * 5.0 + 2.0
    video_angle = times * 5.0
    angles = compare_angle_series(times, imu_angle, times, video_angle)
    assert angles.summary.rmse == pytest.approx(2.0)
    assert angles.summary.independent_accuracy is False
    assert angles.metadata["independent_ground_truth"] is False

    imu = np.zeros((times.size, 2, 2), dtype=np.float64)
    video = imu.copy()
    imu[:, 0, 0] = 3.0
    spatial = compare_sensor_trajectories(times, imu, times, video, ("S1", "S8"))
    assert spatial.per_sensor["S1"].rmse == pytest.approx(3.0)
    assert np.isnan(spatial.per_sensor["S1"].bias)
    assert spatial.per_sensor_components["S1"]["x_anterior"].bias == pytest.approx(3.0)
    assert spatial.metadata["base_zero_is_structural"] is True


@pytest.mark.parametrize("reference_length, scale", [(None, 2.), (40., .5)])
def test_holder_relative_positions_use_fixed_metric_scale_and_anchor(reference_length, scale) -> None:
    centers = np.asarray([[[10.0, 10.0], [10.0, 30.0]], [[12.0, 10.0], [10.0, 30.0]]])
    endpoints = np.asarray(
        [
            [[[10.0, 15.0], [10.0, 5.0]], [[10.0, 35.0], [10.0, 25.0]]],
            [[[12.0, 15.0], [12.0, 5.0]], [[10.0, 35.0], [10.0, 25.0]]],
        ]
    )
    result = SimpleNamespace(
        sensor_ids=("S1", "S8"),
        centers_xy=centers,
        endpoints_xy=endpoints,
        orientation_rad=np.full((2, 2), -np.pi / 2),
        valid=np.ones((2, 2), dtype=bool),
        profile=HolderGeometryProfile("measured", 20., reference_edge_length_px=reference_length),
    )
    positions = holder_relative_positions(result)
    assert np.array_equal(positions[:, 1], np.zeros((2, 2)))
    assert positions[0, 0, 1] == pytest.approx(20. * scale)
    assert positions[1, 0, 0] == pytest.approx(2. * scale)
    assert external_angle_from_positions(positions, result.sensor_ids).shape == (2,)


def test_holder_rotation_respects_reference_camera_sign_and_missingness() -> None:
    result = SimpleNamespace(
        sensor_ids=("S1", "S8"),
        orientation_rad=np.deg2rad([[-90.0, -90.0], [-120.0, -100.0], [-140.0, -110.0]]),
        valid=np.asarray([[True, True], [False, True], [True, True]]),
    )
    changes = holder_relative_orientation_changes_deg(result)
    assert np.allclose(changes[:, 1], 0.0)
    assert changes[0, 0] == pytest.approx(0.0)
    assert np.isnan(changes[1, 0])
    assert changes[2, 0] == pytest.approx(30.0)

    extension_reference = holder_relative_orientation_changes_deg(result, reference_index=2)
    assert extension_reference[0, 0] == pytest.approx(-30.0)
    assert extension_reference[2, 0] == pytest.approx(0.0)

    mirrored = holder_relative_orientation_changes_deg(result, x_anterior_sign=-1)
    assert mirrored[2, 0] == pytest.approx(-30.0)


def test_holder_orientation_disagreement_discloses_distinct_proxy_estimands() -> None:
    times = np.arange(4, dtype=np.float64)
    video = np.column_stack((times * 5.0, np.zeros_like(times)))
    imu = video.copy()
    imu[:, 0] += 3.0
    visible = np.ones_like(video, dtype=bool)
    visible[2, 0] = False
    agreement = compare_holder_orientation_series(
        times,
        imu,
        times,
        video,
        ("S1", "S8"),
        video_visible=visible,
    )
    assert agreement.per_sensor["S1"].bias == pytest.approx(3.0)
    assert agreement.per_sensor["S1"].rmse == pytest.approx(3.0)
    assert np.isnan(agreement.video_orientation_deg[2, 0])
    assert agreement.metadata["estimands_are_identical"] is False
    assert agreement.metadata["independent_ground_truth"] is False
    assert agreement.metadata["base_zero_is_structural"] is True


def test_uncertainty_matches_documented_first_order_example() -> None:
    uncertainty = estimate_holder_pose_uncertainty(
        edge_length_px=20.0,
        edge_height_mm=24.0,
        budget=HolderUncertaintyBudget(endpoint_sigma_px=1.0),
    )
    assert uncertainty.orientation_sigma_deg == pytest.approx(4.0514, abs=0.01)
    draw = monte_carlo_holder_center((10, 30), (10, 10), edge_height_mm=24, samples=500, seed=11)
    assert draw["sample_count"] == 500
    assert draw["independent_accuracy"] is False


@pytest.mark.parametrize("invalid", (np.nan, np.inf, -np.inf, 0.0, -1.0))
def test_uncertainty_rejects_nonphysical_holder_dimensions(invalid: float) -> None:
    with pytest.raises(ValueError):
        estimate_holder_pose_uncertainty(edge_length_px=20.0, edge_height_mm=invalid)
    with pytest.raises(ValueError):
        monte_carlo_holder_center((10, 30), (10, 10), edge_height_mm=invalid)


def test_session_round_trip_preserves_operator_observations(tmp_path) -> None:
    annotation = {"frame_index": 42, "edges": {"S8": [[20, 30], [20, 10]]}}
    target = save_annotation_session(
        tmp_path / "annotation.json",
        annotation,
        synchronization=SynchronizationModel(offset_s=1.5),
    )
    loaded = load_annotation_session(target)
    assert loaded["annotation"] == annotation
    assert loaded["synchronization"]["offset_s"] == pytest.approx(1.5)
    assert loaded["evidence"]["video_is_independent_ground_truth"] is False
