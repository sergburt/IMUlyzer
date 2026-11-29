from __future__ import annotations

import json

import numpy as np
import pytest

from cervical_imu_lab.video.synchronization import SynchronizationAnchor
from cervical_imu_lab.video.synchronization_validation import (
    AlignedCrossModalCandidate,
    MovementEvent,
    NeutralMarkerAlternative,
    SynchronizationWindow,
    enumerate_synchronization_candidates,
    propagate_cross_modal_metric,
    synchronization_candidate_id,
)


def _irregular_pts(start: float = 10.0) -> np.ndarray:
    intervals = np.asarray((0.031, 0.037, 0.032, 0.050, 0.029, 0.041, 0.033, 0.036))
    return start + np.concatenate(([0.0], np.cumsum(intervals)))


def test_manual_anchor_ensemble_retains_actual_pts_and_clock_scale_scenarios() -> None:
    anchors = (
        SynchronizationAnchor(0.0, 10.0, uncertainty_s=0.02),
        SynchronizationAnchor(0.10, 10.10, uncertainty_s=0.02),
        SynchronizationAnchor(0.20, 10.20, uncertainty_s=0.02),
    )
    pts = _irregular_pts()
    ensemble = enumerate_synchronization_candidates(
        manual_anchors=anchors,
        video_pts_s=pts,
        frame_perturbation_steps=(-1, 1, 3),
        clock_scale_deviations=(0.01,),
    )
    families = [candidate.family for candidate in ensemble.candidates]
    assert families.count("manual_anchor") == 2
    assert families.count("frame_offset_perturbation") == 6
    assert families.count("clock_scale_sensitivity") == 2
    assert len({candidate.candidate_id for candidate in ensemble.candidates}) == 10
    assert dict(ensemble.provenance)["irregular_video_pts_used"] is True
    assert ensemble.to_dict()["equally_defensible_candidates_collapsed"] is False

    plus_one = next(
        candidate
        for candidate in ensemble.candidates
        if candidate.family == "frame_offset_perturbation"
        and dict(candidate.parameters)["frame_step"] == 1
    )
    actual_delta = dict(plus_one.parameters)["actual_pts_delta_s"]
    assert np.any(np.isclose(actual_delta, np.diff(pts), atol=1e-12, rtol=0.0))
    assert actual_delta != pytest.approx(float(np.median(np.diff(pts))), abs=1e-4)

    base = next(candidate for candidate in ensemble.candidates if candidate.family == "manual_anchor")
    scale = next(
        candidate
        for candidate in ensemble.candidates
        if candidate.family == "clock_scale_sensitivity"
        and dict(candidate.parameters)["parent_candidate_id"] == base.candidate_id
    )
    pivot = dict(scale.parameters)["imu_pivot_s"]
    assert scale.model.imu_to_video((pivot,))[0] == pytest.approx(
        base.model.imu_to_video((pivot,))[0]
    )


def test_candidate_identity_is_semantic_and_not_shifted_by_optional_evidence() -> None:
    anchors = (
        SynchronizationAnchor(0.0, 10.0, uncertainty_s=0.02),
        SynchronizationAnchor(1.0, 11.0, uncertainty_s=0.02),
    )
    without_neutral = enumerate_synchronization_candidates(
        manual_anchors=anchors,
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )
    with_neutral = enumerate_synchronization_candidates(
        manual_anchors=anchors,
        neutral_marker_alternatives=(
            NeutralMarkerAlternative("reviewed-neutral", 0.0, 10.0),
        ),
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )
    expected = synchronization_candidate_id("manual_anchor", "all-anchors-fixed-clock")
    assert expected in without_neutral.expected_candidate_ids
    assert expected in with_neutral.expected_candidate_ids


def test_signal_peak_trim_and_neutral_alternatives_are_all_retained() -> None:
    imu_time = np.linspace(0.0, 4.0, 300)
    video_pts = np.linspace(8.0, 13.0, 500) + 0.0005 * np.sin(np.linspace(0.0, 20.0, 500))
    imu_signal = np.sin(imu_time * 1.7) + 0.15 * np.cos(imu_time * 4.2)
    video_signal = np.sin((video_pts - 8.4) * 1.7) + 0.15 * np.cos(
        (video_pts - 8.4) * 4.2
    )
    ensemble = enumerate_synchronization_candidates(
        imu_times_s=imu_time,
        imu_signal=imu_signal,
        video_pts_s=video_pts,
        video_signal=video_signal,
        initial_offset_s=8.35,
        max_offset_adjustment_s=0.25,
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
        trim_scenarios=(
            SynchronizationWindow("middle-motion", 0.5, 3.5, 8.8, 12.0),
            SynchronizationWindow("empty-review", 20.0, 21.0, 30.0, 31.0),
        ),
        neutral_marker_alternatives=(
            NeutralMarkerAlternative("neutral-frame", 0.0, 8.4, uncertainty_s=0.04),
        ),
        maximum_local_peak_candidates=4,
    )
    families = {candidate.family for candidate in ensemble.candidates}
    assert {
        "bounded_signal_correlation",
        "bounded_derivative_correlation",
        "bounded_local_peak",
        "neutral_marker",
    }.issubset(families)
    trim_candidates = [
        candidate
        for candidate in ensemble.candidates
        if dict(candidate.parameters).get("trim_scenario") == "middle-motion"
    ]
    assert len(trim_candidates) == 2
    for candidate in trim_candidates:
        parameters = dict(candidate.parameters)
        assert parameters["trim_bounds_source"] == "explicit_reviewed_bounds"
        assert parameters["imu_trim_start_s"] == pytest.approx(0.5)
        assert parameters["imu_trim_stop_s"] == pytest.approx(3.5)
        assert parameters["video_trim_start_s"] == pytest.approx(8.8)
        assert parameters["video_trim_stop_s"] == pytest.approx(12.0)
    assert any(failure.family == "trim_sensitivity" for failure in ensemble.failed_attempts)
    signal_candidate = next(
        candidate for candidate in ensemble.candidates if candidate.family == "bounded_signal_correlation"
    )
    assert signal_candidate.model.offset_s == pytest.approx(8.4, abs=0.04)
    assert any("not independent" in warning for warning in signal_candidate.dependence_warnings)
    with pytest.raises(TypeError):
        signal_candidate.model.diagnostics["mutated"] = True
    json.dumps(ensemble.to_dict(), allow_nan=False)


def test_ensemble_hash_binds_candidate_manifest_and_manual_anchor_payload() -> None:
    anchors = (
        SynchronizationAnchor(
            0.0,
            10.0,
            source="reviewed_neutral",
            uncertainty_s=0.025,
        ),
        SynchronizationAnchor(
            2.0,
            12.01,
            source="reviewed_motion_end",
            uncertainty_s=0.04,
        ),
    )
    ensemble = enumerate_synchronization_candidates(
        manual_anchors=anchors,
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )
    payload = ensemble.to_dict()

    assert payload["ensemble_sha256"] == ensemble.ensemble_sha256
    assert payload["expected_candidate_ids"] == list(ensemble.expected_candidate_ids)
    assert len(payload["ensemble_sha256"]) == 64
    assert payload["candidates"][0]["model"]["anchors"] == [
        {
            "imu_time_s": 0.0,
            "video_time_s": 10.0,
            "source": "reviewed_neutral",
            "uncertainty_s": 0.025,
        },
        {
            "imu_time_s": 2.0,
            "video_time_s": 12.01,
            "source": "reviewed_motion_end",
            "uncertainty_s": 0.04,
        },
    ]
    assert json.loads(json.dumps(payload, allow_nan=False))["ensemble_sha256"] == (
        ensemble.ensemble_sha256
    )

    changed = enumerate_synchronization_candidates(
        manual_anchors=(anchors[0], SynchronizationAnchor(2.0, 12.02)),
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )
    assert changed.ensemble_sha256 != ensemble.ensemble_sha256


def test_equal_neutral_markers_remain_distinct_and_unselected() -> None:
    ensemble = enumerate_synchronization_candidates(
        neutral_marker_alternatives=(
            NeutralMarkerAlternative("reviewer-a", 1.0, 11.0),
            NeutralMarkerAlternative("reviewer-b", 1.0, 11.0),
        ),
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )
    assert len(ensemble.candidates) == 2
    assert ensemble.candidates[0].model.offset_s == ensemble.candidates[1].model.offset_s
    assert ensemble.candidates[0].candidate_id != ensemble.candidates[1].candidate_id
    assert any(len(group) == 2 for group in ensemble.equally_defensible_groups)
    assert ensemble.selection_status == "not_selected_multiple_equally_defensible_candidates_retained"
    assert dict(ensemble.provenance)["selected_candidate_id"] is None


def test_direction_consistency_and_unmatched_movements_remain_candidate_evidence() -> None:
    imu_events = (
        MovementEvent("imu-flex", 1.0, "flexion"),
        MovementEvent("imu-extend", 2.0, "extension"),
        MovementEvent("imu-unmatched", 3.0, "flexion"),
    )
    video_events = (
        MovementEvent("video-flex", 11.02, "flexion"),
        MovementEvent("video-wrong-direction", 12.01, "flexion"),
        MovementEvent("video-unmatched", 15.0, "extension"),
    )
    ensemble = enumerate_synchronization_candidates(
        neutral_marker_alternatives=(NeutralMarkerAlternative("neutral", 0.0, 10.0),),
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
        imu_movements=imu_events,
        video_movements=video_events,
        movement_match_tolerance_s=0.1,
    )
    audit = ensemble.candidates[0].movement_audit
    assert len(audit.matches) == 2
    assert audit.direction_consistent is False
    assert audit.unmatched_imu_event_ids == ("imu-unmatched",)
    assert audit.unmatched_video_event_ids == ("video-unmatched",)
    assert audit.to_dict()["unmatched_movements_preserved"] is True


def test_metric_propagation_keeps_nan_gaps_for_every_candidate() -> None:
    ensemble = enumerate_synchronization_candidates(
        neutral_marker_alternatives=(
            NeutralMarkerAlternative("same-clock-a", 0.0, 0.0),
            NeutralMarkerAlternative("same-clock-b", 1.0, 1.0),
        ),
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )
    times = np.arange(6, dtype=np.float64)
    imu_values = times.copy()
    video_values = np.asarray((0.0, 1.0, np.nan, np.nan, 4.0, 5.0))
    visibility = np.asarray((True, True, False, False, True, True))
    seen: list[np.ndarray] = []

    def metric(aligned: AlignedCrossModalCandidate) -> float:
        seen.append(aligned.video_values_at_imu.copy())
        difference = aligned.imu_values[aligned.valid] - aligned.video_values_at_imu[
            aligned.valid
        ]
        return float(np.sqrt(np.mean(np.square(difference))))

    propagated = propagate_cross_modal_metric(
        ensemble,
        imu_times_s=times,
        imu_values=imu_values,
        video_times_s=times,
        video_values=video_values,
        video_visible=visibility,
        max_interpolation_gap_s=1.1,
        metric=metric,
    )
    assert len(propagated.evaluations) == 2
    assert propagated.missing_samples_filled is False
    assert all(item.valid_sample_count == 4 for item in propagated.evaluations)
    assert all(item.observed_fraction == pytest.approx(4 / 6) for item in propagated.evaluations)
    assert all(item.metric_value == pytest.approx(0.0) for item in propagated.evaluations)
    assert all(np.isnan(values[2:4]).all() for values in seen)


def test_invalid_partial_signal_request_and_nominal_frame_delta_are_rejected() -> None:
    with pytest.raises(ValueError, match="both timelines and both signals"):
        enumerate_synchronization_candidates(
            imu_times_s=np.arange(5.0),
            imu_signal=np.arange(5.0),
        )
    with pytest.raises(ValueError, match="nonzero"):
        enumerate_synchronization_candidates(
            neutral_marker_alternatives=(NeutralMarkerAlternative("neutral", 0.0, 1.0),),
            frame_perturbation_steps=(0,),
            clock_scale_deviations=(),
        )


def test_derivative_candidate_does_not_bridge_missing_imu_interval() -> None:
    imu_time = np.linspace(0.0, 2.0, 80)
    video_time = np.linspace(5.0, 7.5, 100)
    imu_signal = np.sin(imu_time * 3.0)
    video_signal = np.sin((video_time - 5.2) * 3.0)
    imu_signal[30:40] = np.nan
    ensemble = enumerate_synchronization_candidates(
        imu_times_s=imu_time,
        imu_signal=imu_signal,
        video_pts_s=video_time,
        video_signal=video_signal,
        initial_offset_s=5.2,
        max_offset_adjustment_s=0.1,
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )
    assert any(candidate.family == "bounded_signal_correlation" for candidate in ensemble.candidates)
    assert not any(
        candidate.family == "bounded_derivative_correlation"
        for candidate in ensemble.candidates
    )
    assert any(
        failure.family == "bounded_derivative_correlation"
        and "missing IMU" in failure.reason
        for failure in ensemble.failed_attempts
    )


def test_metric_propagation_preserves_component_level_missingness() -> None:
    ensemble = enumerate_synchronization_candidates(
        neutral_marker_alternatives=(NeutralMarkerAlternative("same-clock", 0.0, 0.0),),
        frame_perturbation_steps=(),
        clock_scale_deviations=(),
    )
    times = np.arange(4, dtype=np.float64)
    imu = np.column_stack((times, times))
    video = imu.copy()
    video[1, 1] = np.nan
    captured: list[AlignedCrossModalCandidate] = []

    def metric(aligned: AlignedCrossModalCandidate) -> int:
        captured.append(aligned)
        return int(np.count_nonzero(aligned.element_valid))

    result = propagate_cross_modal_metric(
        ensemble,
        imu_times_s=times,
        imu_values=imu,
        video_times_s=times,
        video_values=video,
        max_interpolation_gap_s=1.1,
        metric=metric,
    )
    assert result.evaluations[0].metric_value == 7
    aligned = captured[0]
    assert aligned.element_valid[1].tolist() == [True, False]
    assert not aligned.valid[1]
    assert aligned.video_values_at_imu[1, 0] == pytest.approx(1.0)
    assert np.isnan(aligned.video_values_at_imu[1, 1])
