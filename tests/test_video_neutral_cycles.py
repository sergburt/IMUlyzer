"""Focused tests for robust neutral references and offline cycle proposals."""

from __future__ import annotations

import numpy as np
import pytest

from cervical_imu_lab.video.neutral_cycles import (
    NeutralEstimate,
    detect_offline_cycles,
    estimate_neutral_reference,
    neutral_reference_outputs,
    propose_neutral_events,
    review_neutral_candidates,
)
from cervical_imu_lab.video.selection import TemporalSelection


def _selection(frames: np.ndarray, timestamps: np.ndarray) -> TemporalSelection:
    return TemporalSelection.from_timeline(
        frames,
        timestamps,
        analysis_start_frame=100,
        neutral_start_frame=100,
        neutral_reference_frame=102,
        neutral_end_frame=104,
        movement_onset_frame=105,
        movement_end_frame=109,
        analysis_stop_frame=110,
    )


def test_robust_neutral_estimate_and_referencing_preserve_missingness() -> None:
    frames = np.arange(100, 111, dtype=np.int64)
    timestamps = np.arange(frames.size, dtype=np.float64) * 0.1
    positions = np.zeros((frames.size, 2, 2), dtype=np.float64)
    positions[:, 0] = np.asarray([10.0, 20.0])
    positions[:5, 0] += np.asarray(
        [[0.0, 0.0], [0.1, -0.1], [-0.1, 0.1], [50.0, 50.0], [0.05, 0.0]]
    )
    positions[:, 1] = np.asarray([30.0, 40.0])
    orientations = np.zeros((frames.size, 2), dtype=np.float64)
    orientations[:5, 0] = np.deg2rad([179.0, -179.0, 180.0, 178.0, -178.0])
    holder_valid = np.ones((frames.size, 2), dtype=bool)
    holder_valid[:3, 1] = False
    external = np.asarray([10.0, 10.2, 9.8, 100.0, 10.1, 20, 25, 30, 20, 10, 5], dtype=float)

    neutral = estimate_neutral_reference(
        frames,
        timestamps,
        positions,
        orientations,
        external,
        _selection(frames, timestamps),
        sensor_ids=("S1", "S2"),
        holder_valid=holder_valid,
        min_valid_samples=3,
    )
    np.testing.assert_allclose(neutral.position_xy[0], [10.05, 20.0], atol=1e-12)
    assert abs(abs(np.rad2deg(neutral.holder_orientation_rad[0])) - 180.0) < 0.25
    assert neutral.external_angle_deg == pytest.approx(10.1, abs=0.15)
    assert neutral.position_valid_counts.tolist() == [5, 2]
    assert np.isnan(neutral.position_xy[1]).all()

    positions[7, 0] = np.nan
    external[8] = np.nan
    outputs = neutral_reference_outputs(
        frames,
        timestamps,
        positions,
        orientations,
        external,
        neutral,
        holder_valid=holder_valid,
    )
    assert np.isnan(outputs.position_delta_xy[7, 0]).all()
    assert np.isnan(outputs.external_angle_delta_deg[8])
    assert np.isnan(outputs.position_delta_xy[:, 1]).all()
    assert abs(np.rad2deg(outputs.holder_orientation_delta_rad[1, 0])) < 2.0

    restored = NeutralEstimate.from_dict(neutral.to_dict())
    np.testing.assert_allclose(restored.position_xy, neutral.position_xy, equal_nan=True)
    assert restored.sensor_ids == neutral.sensor_ids


def test_neutral_dwell_and_crossing_are_proposals_until_explicit_review() -> None:
    frames = np.arange(13, dtype=np.int64)
    timestamps = frames.astype(np.float64) * 0.1
    signal = np.asarray([0.2, 0.1, -0.1, 0.0, 3.0, 5.0, 2.0, -1.0, -3.0, -0.2, 0.0, 0.1, 0.1])
    candidates = propose_neutral_events(
        frames,
        timestamps,
        signal,
        tolerance_deg=0.5,
        minimum_dwell_s=0.29,
        maximum_dwell_speed_deg_s=5.0,
        crossing_window_deg=2.1,
    )
    assert len([item for item in candidates if item.kind == "dwell"]) == 2
    assert len([item for item in candidates if item.kind == "crossing"]) == 1
    assert all(item.review_status == "proposed" and not item.confirmed for item in candidates)

    dwell_ids = {item.candidate_id for item in candidates if item.kind == "dwell"}
    reviewed = review_neutral_candidates(candidates, accepted_ids=dwell_ids)
    assert sum(item.confirmed for item in reviewed) == 2
    assert next(item for item in reviewed if item.kind == "crossing").review_status == "proposed"
    with pytest.raises(KeyError, match="unknown neutral candidate"):
        review_neutral_candidates(candidates, accepted_ids={"not-present"})


def test_confirmed_neutral_events_bound_offline_cycle_without_filling_gap() -> None:
    frames = np.arange(13, dtype=np.int64)
    timestamps = frames.astype(np.float64) * 0.1
    signal = np.asarray([0.2, 0.1, -0.1, 0.0, 3.0, 5.0, 2.0, -1.0, -3.0, -0.2, 0.0, 0.1, 0.1])
    candidates = propose_neutral_events(
        frames,
        timestamps,
        signal,
        tolerance_deg=0.5,
        minimum_dwell_s=0.29,
        maximum_dwell_speed_deg_s=5.0,
        crossing_window_deg=2.1,
    )
    dwell_ids = {item.candidate_id for item in candidates if item.kind == "dwell"}
    reviewed = review_neutral_candidates(candidates, accepted_ids=dwell_ids)
    cycles = detect_offline_cycles(
        frames,
        timestamps,
        signal,
        reviewed_neutral_events=reviewed,
        minimum_excursion_deg=3.0,
        minimum_duration_s=0.2,
    )
    assert len(cycles) == 1
    assert cycles[0].boundary_mode == "confirmed_neutral_to_neutral"
    assert cycles[0].excursion_deg == pytest.approx(5.0)
    assert cycles[0].contains_missing is False

    signal_with_gap = signal.copy()
    signal_with_gap[6] = np.nan
    cycles_with_gap = detect_offline_cycles(
        frames,
        timestamps,
        signal_with_gap,
        reviewed_neutral_events=reviewed,
        minimum_excursion_deg=3.0,
        minimum_duration_s=0.2,
    )
    assert len(cycles_with_gap) == 1
    assert cycles_with_gap[0].contains_missing is True
    assert cycles_with_gap[0].observed_fraction < 1.0


def test_offline_reversal_fallback_does_not_invent_neutral_or_bridge_missing_data() -> None:
    frames = np.arange(9, dtype=np.int64)
    timestamps = frames.astype(np.float64) * 0.1
    signal = np.asarray([0.0, 2.0, 5.0, 2.0, 0.0, -2.0, -5.0, -2.0, 0.0])
    cycles = detect_offline_cycles(
        frames,
        timestamps,
        signal,
        minimum_excursion_deg=3.0,
        minimum_duration_s=0.2,
    )
    assert len(cycles) == 1
    assert cycles[0].boundary_mode == "direction_reversal_to_reversal"
    assert cycles[0].start_frame_index == 2
    assert cycles[0].end_frame_index == 6
    assert cycles[0].excursion_deg == pytest.approx(10.0)

    signal[4] = np.nan
    assert detect_offline_cycles(
        frames,
        timestamps,
        signal,
        minimum_excursion_deg=3.0,
        minimum_duration_s=0.2,
    ) == ()

