"""Focused contracts for the additive Offline Multipass KLT/ECC backend."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from cervical_imu_lab.video.backends.advanced_klt import (
    AdvancedKLTConfig,
    AdvancedKLTTracker,
    _DirectionalPass,
)
from cervical_imu_lab.video.backends.base import TrackingConfig
from cervical_imu_lab.video.backends.offline_multipass import (
    BACKEND_ID,
    HolderScalePolicy,
    OfflineMultipassConfig,
    OfflineMultipassKLTECCTracker,
    scale_advanced_config_for_holder_size,
)
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile
from cervical_imu_lab.video.persistence import export_tracking_results


class _PTSReader:
    def __init__(self) -> None:
        self.frame_count = 7
        self._timestamps = np.asarray((0.00, 0.08, 0.17, 0.29, 0.42, 0.58, 0.77))
        self.metadata = SimpleNamespace(
            presentation_pts=(100, 104, 109, 116, 124, 134, 145)
        )

    def timestamps(self) -> np.ndarray:
        return self._timestamps.copy()


class _ImagePTSReader(_PTSReader):
    """Seekable synthetic video used for one real-engine smoke test."""

    def __init__(self) -> None:
        images: list[np.ndarray] = []
        for frame in range(7):
            image = np.zeros((130, 170, 3), dtype=np.uint8)
            x = 55 + frame
            cv2.rectangle(image, (x, 42), (x + 18, 82), (100, 100, 100), -1)
            cv2.line(image, (x, 78), (x, 48), (245, 245, 245), 2)
            cv2.circle(image, (x + 6, 52), 2, (230, 180, 80), -1)
            cv2.circle(image, (x + 13, 65), 2, (150, 240, 190), -1)
            cv2.line(image, (x + 4, 73), (x + 14, 70), (130, 130, 250), 1)
            images.append(image)
        self.frame_count = len(images)
        self._timestamps = np.asarray((0.00, 0.08, 0.17, 0.29, 0.42, 0.58, 0.77))
        pts = (100, 104, 109, 116, 124, 134, 145)
        self.metadata = SimpleNamespace(presentation_pts=pts)
        self._frames = tuple(
            SimpleNamespace(
                index=index,
                pts=pts[index],
                timestamp_s=float(self._timestamps[index]),
                image_rgb=image,
            )
            for index, image in enumerate(images)
        )

    def iter_frames(self, start: int = 0, stop: int | None = None, stride: int = 1):
        limit = self.frame_count if stop is None else min(int(stop), self.frame_count)
        yield from self._frames[int(start) : limit : int(stride)]


def _directional_pass(
    *,
    reverse: bool,
    disagree_frame: int = 2,
) -> _DirectionalPass:
    count = 7
    endpoints = np.full((count, 1, 2, 2), np.nan, dtype=np.float64)
    valid = np.ones((count, 1), dtype=np.bool_)
    if reverse:
        valid[1, 0] = False
    else:
        valid[4, 0] = False
    valid[3, 0] = False
    for frame in range(count):
        if not valid[frame, 0]:
            continue
        x = 10.0 + frame
        if reverse and frame == disagree_frame:
            x += 8.0
        endpoints[frame, 0] = ((x, 20.0), (x, 0.0))
    confidence = np.where(valid, 0.98, 0.0)
    fb_error = np.where(valid, 0.15, np.nan)
    support_count = np.where(valid, 12, 0)
    length_ratio = np.where(valid, 1.0, np.nan)
    endpoint_observed = np.repeat(valid[..., None], 2, axis=2)
    source = np.where(valid, "enhanced_klt_ecc", "missing")
    anchor_frame = np.where(valid, 6 if reverse else 0, -1)
    return _DirectionalPass(
        endpoints_xy=endpoints,
        confidence=confidence,
        valid=valid,
        forward_backward_error_px=fb_error,
        support_point_count=support_count,
        edge_length_ratio=length_ratio,
        endpoint_observed=endpoint_observed,
        observation_source=source,
        anchor_frame=anchor_frame,
        metadata={
            "direction": "reverse" if reverse else "forward",
            "ecc_refinement": {"accepted": int(np.count_nonzero(valid))},
        },
    )


class _DeterministicEngine(AdvancedKLTTracker):
    def __init__(
        self,
        config: AdvancedKLTConfig,
        profile: HolderGeometryProfile,
        calls: list[int],
    ) -> None:
        super().__init__(config, profile=profile)
        self._calls = calls

    def _directional_pass(self, *args: Any, direction: int, **kwargs: Any) -> _DirectionalPass:
        del args, kwargs
        self._calls.append(direction)
        return _directional_pass(reverse=direction < 0)


def _fixture() -> tuple[
    _PTSReader,
    tuple[HolderEdge, ...],
    HolderGeometryProfile,
    dict[int, tuple[HolderEdge, ...]],
]:
    reader = _PTSReader()
    initial = (HolderEdge("S1", (10.0, 20.0), (10.0, 0.0), frame_index=0),)
    profile = HolderGeometryProfile(
        name="known 20 mm test holder",
        edge_height_mm=20.0,
        sensor_ids=("S1",),
    )
    reviewed = {
        6: (HolderEdge("S1", (16.0, 20.0), (16.0, 0.0), frame_index=6),)
    }
    return reader, initial, profile, reviewed


def test_holder_size_scaling_changes_only_declared_pixel_distances() -> None:
    edge = HolderEdge("S1", (0.0, 60.0), (0.0, 0.0))
    base = AdvancedKLTConfig(
        klt=TrackingConfig(
            window_size_px=21,
            maximum_forward_backward_px=2.0,
            maximum_photometric_error=35.0,
            pyramid_levels=3,
        ),
        ecc_minimum_correlation=0.61,
        fusion_maximum_endpoint_disagreement_px=3.0,
        temporal_smoothing_lambda=7.0,
    )

    scaled = scale_advanced_config_for_holder_size(
        (edge,),
        base,
        HolderScalePolicy(reference_edge_length_px=30.0),
    )

    assert scaled.observed_median_edge_px == pytest.approx(60.0)
    assert scaled.raw_scale_factor == pytest.approx(2.0)
    assert scaled.applied_scale_factor == pytest.approx(2.0)
    assert scaled.config.klt.window_size_px == 43
    assert scaled.config.klt.maximum_forward_backward_px == pytest.approx(4.0)
    assert scaled.config.fusion_maximum_endpoint_disagreement_px == pytest.approx(6.0)
    assert scaled.config.klt.pyramid_levels == 3
    assert scaled.config.klt.maximum_photometric_error == pytest.approx(35.0)
    assert scaled.config.ecc_minimum_correlation == pytest.approx(0.61)
    assert scaled.config.temporal_smoothing_lambda == pytest.approx(7.0)
    assert "klt.window_size_px" in scaled.scaled_fields
    assert "photometric_and_eigenvalue_thresholds" in scaled.unchanged_fields


def test_disabled_holder_scaling_retains_base_pixel_parameters() -> None:
    base = AdvancedKLTConfig()
    edge = HolderEdge("S1", (0.0, 90.0), (0.0, 0.0))

    scaled = scale_advanced_config_for_holder_size(
        (edge,),
        base,
        HolderScalePolicy(enabled=False, reference_edge_length_px=30.0),
    )

    assert scaled.raw_scale_factor == pytest.approx(3.0)
    assert scaled.applied_scale_factor == pytest.approx(1.0)
    assert scaled.config == base


def test_offline_multipass_preserves_pts_and_separate_representations() -> None:
    reader, initial, profile, reviewed = _fixture()
    calls: list[int] = []

    def factory(config: AdvancedKLTConfig, selected: HolderGeometryProfile) -> AdvancedKLTTracker:
        return _DeterministicEngine(config, selected, calls)

    tracker = OfflineMultipassKLTECCTracker(
        OfflineMultipassConfig(
            advanced=AdvancedKLTConfig(
                fusion_maximum_endpoint_disagreement_px=2.0,
                temporal_smoothing_minimum_run_frames=2,
            ),
            holder_scale=HolderScalePolicy(reference_edge_length_px=20.0),
            template_update_minimum_confidence=0.90,
            template_update_minimum_interval_frames=2,
        ),
        profile=profile,
        engine_factory=factory,
    )

    result = tracker.track_video(
        reader,
        initial,
        start_frame=0,
        stop_frame=6,
        reviewed_keyframes=reviewed,
    )

    assert tracker.backend_id == BACKEND_ID
    assert calls == [1, -1]
    assert result.available_representations() == ("forward", "reverse", "fused", "smoothed")
    np.testing.assert_array_equal(result.source_pts, (100, 104, 109, 116, 124, 134, 145))
    np.testing.assert_array_equal(result.fused.frame_indices, np.arange(7))
    np.testing.assert_array_equal(result.fused.timestamps_s, reader.timestamps())
    assert result.forward.valid[1, 0]
    assert not result.reverse.valid[1, 0]
    assert not result.forward.valid[4, 0]
    assert result.reverse.valid[4, 0]
    assert result.metadata["offline_full_sequence"] is True
    assert result.metadata["source_pts_preserved"] is True

    numeric = result.numeric_representation("reverse")
    np.testing.assert_array_equal(numeric["source_pts"], result.source_pts)
    np.testing.assert_array_equal(numeric["anchor_frame"], result.quality_maps.reverse_anchor_frame)
    numeric["source_pts"][0] = -999
    assert result.source_pts[0] == 100


def test_directional_disagreement_and_absence_remain_missing_through_smoothing() -> None:
    reader, initial, profile, reviewed = _fixture()
    tracker = OfflineMultipassKLTECCTracker(
        OfflineMultipassConfig(
            advanced=AdvancedKLTConfig(
                fusion_maximum_endpoint_disagreement_px=2.0,
                temporal_smoothing_minimum_run_frames=2,
            ),
            holder_scale=HolderScalePolicy(reference_edge_length_px=20.0),
        ),
        profile=profile,
        engine_factory=lambda config, selected: _DeterministicEngine(config, selected, []),
    )

    result = tracker.track_video(
        reader,
        initial,
        start_frame=0,
        stop_frame=6,
        reviewed_keyframes=reviewed,
    )

    assert not result.fused.valid[2, 0]
    assert not result.fused.valid[3, 0]
    assert np.isnan(result.fused.endpoints_xy[2:4, 0]).all()
    assert result.smoothed is not None
    assert not result.smoothed.valid[2, 0]
    assert not result.smoothed.valid[3, 0]
    assert np.isnan(result.smoothed.endpoints_xy[2:4, 0]).all()
    assert result.fused.metadata["directional_disagreement_is_missing"] is True
    assert result.fused.metadata["no_gap_interpolation"] is True
    assert result.quality_maps.directional_disagreement_px[2, 0] == pytest.approx(8.0)
    assert np.isnan(result.quality_maps.directional_disagreement_px[3, 0])


def test_forward_derived_reverse_seed_is_explicitly_dependent_evidence() -> None:
    reader, initial, profile, _reviewed = _fixture()
    tracker = OfflineMultipassKLTECCTracker(
        OfflineMultipassConfig(
            advanced=AdvancedKLTConfig(fusion_maximum_endpoint_disagreement_px=2.0),
            holder_scale=HolderScalePolicy(reference_edge_length_px=20.0),
        ),
        profile=profile,
        engine_factory=lambda config, selected: _DeterministicEngine(
            config, selected, []
        ),
    )

    result = tracker.track_video(reader, initial, start_frame=0, stop_frame=6)

    seed = result.metadata["reverse_seed_source_per_holder"]["S1"]
    assert seed["source"] == "forward_derived"
    assert seed["dependent_on_forward_pass"] is True
    assert result.metadata["forward_derived_reverse_is_dependent_evidence"] is True
    assert result.metadata["directional_agreement_is_review_evidence_not_accuracy"] is True


def test_reacquisition_keeps_ranked_directional_observations_plus_null() -> None:
    reader, initial, profile, reviewed = _fixture()
    tracker = OfflineMultipassKLTECCTracker(
        OfflineMultipassConfig(
            advanced=AdvancedKLTConfig(fusion_maximum_endpoint_disagreement_px=2.0),
            holder_scale=HolderScalePolicy(reference_edge_length_px=20.0),
            reacquisition_top_k=2,
        ),
        profile=profile,
        engine_factory=lambda config, selected: _DeterministicEngine(config, selected, []),
    )

    result = tracker.track_video(
        reader,
        initial,
        start_frame=0,
        stop_frame=6,
        reviewed_keyframes=reviewed,
    )
    by_frame = {item.frame_index: item for item in result.reacquisition_hypotheses}

    disagreement = by_frame[2]
    assert disagreement.missing_reason == "directional_disagreement"
    assert {candidate.branch for candidate in disagreement.candidates} == {"forward", "reverse"}
    assert [candidate.quality_score for candidate in disagreement.candidates] == sorted(
        (candidate.quality_score for candidate in disagreement.candidates), reverse=True
    )
    assert all(candidate.rank >= 1 for candidate in disagreement.candidates)
    assert all(
        set(candidate.score_components)
        == {"directional_confidence", "edge_length_consistency"}
        for candidate in disagreement.candidates
    )
    assert disagreement.null_hypothesis.rank >= 1
    assert disagreement.null_hypothesis.retained_as_missing is True
    assert disagreement.selected_candidate_id is None
    assert disagreement.automatic_selection_applied is False
    assert not result.fused.valid[2, 0]

    absent = by_frame[3]
    assert absent.missing_reason == "no_accepted_directional_observation"
    assert absent.candidates == ()
    assert absent.null_hypothesis.retained_as_missing is True


def test_template_updates_apply_reviewed_only_and_record_conservative_proposals() -> None:
    _, initial, profile, reviewed = _fixture()
    reader = _ImagePTSReader()
    tracker = OfflineMultipassKLTECCTracker(
        OfflineMultipassConfig(
            advanced=AdvancedKLTConfig(fusion_maximum_endpoint_disagreement_px=2.0),
            holder_scale=HolderScalePolicy(reference_edge_length_px=20.0),
            template_update_minimum_confidence=0.90,
            template_update_minimum_interval_frames=2,
            template_update_minimum_image_quality=0.0,
            template_update_maximum_boundary_clipping_fraction=1.0,
        ),
        profile=profile,
        engine_factory=lambda config, selected: _DeterministicEngine(config, selected, []),
    )

    result = tracker.track_video(
        reader,
        initial,
        start_frame=0,
        stop_frame=6,
        reviewed_keyframes=reviewed,
    )

    reviewed_records = [
        record
        for record in result.template_updates
        if record.evidence_kind == "investigator_reviewed"
    ]
    proposals = [
        record
        for record in result.template_updates
        if record.evidence_kind == "high_confidence_proposal"
    ]
    assert {(record.frame_index, record.sensor_id) for record in reviewed_records} == {
        (0, "S1"),
        (6, "S1"),
    }
    assert all(record.affects_current_tracking for record in reviewed_records)
    assert all(record.status == "applied_reviewed_anchor" for record in reviewed_records)
    assert [record.frame_index for record in proposals] == [5]
    assert all(record.status == "eligible_not_applied" for record in proposals)
    assert all(not record.affects_current_tracking for record in proposals)
    assert result.metadata["template_update_policy"]["unreviewed_template_updates_applied"] is False


def test_smoothing_can_be_disabled_without_hiding_other_representations() -> None:
    reader, initial, profile, reviewed = _fixture()
    tracker = OfflineMultipassKLTECCTracker(
        OfflineMultipassConfig(
            advanced=AdvancedKLTConfig(fusion_maximum_endpoint_disagreement_px=2.0),
            holder_scale=HolderScalePolicy(reference_edge_length_px=20.0),
            enable_temporal_smoothing=False,
        ),
        profile=profile,
        engine_factory=lambda config, selected: _DeterministicEngine(config, selected, []),
    )

    result = tracker.track_video(
        reader,
        initial,
        start_frame=0,
        stop_frame=6,
        reviewed_keyframes=reviewed,
    )

    assert result.available_representations() == ("forward", "reverse", "fused")
    assert result.smoothed is None
    with pytest.raises(ValueError, match="was not computed"):
        result.representation("smoothed")
    assert result.metadata["smoothing"] == {"computed": False}


def test_iterable_track_path_rejects_nonseekable_processing() -> None:
    tracker = OfflineMultipassKLTECCTracker()
    with pytest.raises(RuntimeError, match="seekable recorded-video reader"):
        tracker.track((), ())


def test_cancellation_aborts_before_any_complete_bundle_is_returned() -> None:
    reader, initial, profile, reviewed = _fixture()
    tracker = OfflineMultipassKLTECCTracker(
        OfflineMultipassConfig(
            holder_scale=HolderScalePolicy(reference_edge_length_px=20.0)
        ),
        profile=profile,
        engine_factory=lambda config, selected: _DeterministicEngine(
            config, selected, []
        ),
    )

    with pytest.raises(RuntimeError, match="construction cancelled"):
        tracker.track_video(
            reader,
            initial,
            start_frame=0,
            stop_frame=6,
            reviewed_keyframes=reviewed,
            cancelled=lambda: True,
        )


def test_real_advanced_klt_engine_runs_through_offline_multipass_contract() -> None:
    reader = _ImagePTSReader()
    initial = (HolderEdge("S1", (55.0, 78.0), (55.0, 48.0), frame_index=0),)
    reviewed = {
        6: (HolderEdge("S1", (61.0, 78.0), (61.0, 48.0), frame_index=6),)
    }
    profile = HolderGeometryProfile(
        name="known synthetic 30 mm holder",
        edge_height_mm=30.0,
        sensor_ids=("S1",),
    )
    tracker = OfflineMultipassKLTECCTracker(
        OfflineMultipassConfig(
            advanced=AdvancedKLTConfig(enable_ecc=False),
            holder_scale=HolderScalePolicy(reference_edge_length_px=30.0),
        ),
        profile=profile,
    )

    result = tracker.track_video(
        reader,
        initial,
        start_frame=0,
        stop_frame=6,
        reviewed_keyframes=reviewed,
    )

    assert result.forward.frame_count == 7
    assert result.reverse.frame_count == 7
    assert result.fused.valid[0, 0]
    assert result.fused.valid[-1, 0]
    np.testing.assert_array_equal(result.source_pts, reader.metadata.presentation_pts)
    assert result.fused.metadata["bidirectional_fusion"]["reviewed_exact"] == 2
    assert len(result.metadata["configuration_sha256"]) == 64
    for quality_name in (
        "texture_quality",
        "edge_strength_quality",
        "blur_quality",
        "saturation_quality",
        "visibility_evidence_score",
        "boundary_clipping_fraction",
    ):
        values = getattr(result.quality_maps, quality_name)
        assert np.isfinite(values[result.fused.valid]).all()


def test_offline_multipass_export_retains_every_labelled_representation(tmp_path) -> None:
    reader, initial, profile, reviewed = _fixture()
    tracker = OfflineMultipassKLTECCTracker(
        OfflineMultipassConfig(
            advanced=AdvancedKLTConfig(fusion_maximum_endpoint_disagreement_px=2.0),
            holder_scale=HolderScalePolicy(reference_edge_length_px=20.0),
        ),
        profile=profile,
        engine_factory=lambda config, selected: _DeterministicEngine(
            config, selected, []
        ),
    )
    result = tracker.track_video(
        reader,
        initial,
        start_frame=0,
        stop_frame=6,
        reviewed_keyframes=reviewed,
    )

    files = export_tracking_results(
        tmp_path,
        result.fused,
        multipass_result=result,
        include_figures=False,
    )

    assert files["offline_multipass_arrays"].is_file()
    assert files["offline_multipass_descriptor"].is_file()
    with np.load(files["offline_multipass_arrays"], allow_pickle=False) as arrays:
        for representation in ("forward", "reverse", "fused", "smoothed"):
            assert f"{representation}__valid" in arrays
        assert "quality__directional_disagreement_px" in arrays
        assert "quality__boundary_clipping_fraction" in arrays
