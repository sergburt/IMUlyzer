from __future__ import annotations

import io
import json

import numpy as np
import pytest

from cervical_imu_lab.video.geometry_assistance import (
    GeometryAssistanceConfig,
    GeometryEvidenceLabel,
    MeasuredGeometrySet2D,
    MeasuredHolderGeometry2D,
    RawHolderGeometryHypothesis,
    apply_measured_geometry_assistance,
    assist_geometry_batch,
    assist_holder_hypothesis,
)
from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.persistence import export_tracking_results

SOURCE_SHA = "a" * 64
DOCUMENT_SHA = "b" * 64


def _holder(sensor_id: str, *, normal_offset_mm: float = 5.0) -> MeasuredHolderGeometry2D:
    return MeasuredHolderGeometry2D(
        sensor_id=sensor_id,
        back_edge_height_mm=20.0,
        back_edge_height_tolerance_mm=0.2,
        center_offset_parallel_mm=0.0,
        center_offset_normal_mm=normal_offset_mm,
        center_offset_parallel_tolerance_mm=0.1,
        center_offset_normal_tolerance_mm=0.1,
        facing_sign=1,
        silhouette_local_mm=((-10.0, 0.0), (10.0, 0.0), (10.0, 6.0), (-10.0, 6.0)),
        measurement_note="digital-caliper fixture measurement",
    )


def _geometry_set(*sensor_ids: str, soft_pitch: bool = False) -> MeasuredGeometrySet2D:
    return MeasuredGeometrySet2D(
        holders=tuple(_holder(sensor_id) for sensor_id in sensor_ids),
        measurement_source="investigator caliper worksheet revision 2",
        source_document_sha256=DOCUMENT_SHA,
        nominal_inter_holder_pitch_mm=24.0 if soft_pitch else None,
        inter_holder_pitch_tolerance_mm=2.0 if soft_pitch else None,
    )


def _hypothesis(
    sensor_id: str = "S1",
    *,
    frame_index: int = 10,
    endpoints: tuple[tuple[float, float], tuple[float, float]] | None = (
        (0.0, 20.0),
        (0.0, 0.0),
    ),
    line_points: tuple[tuple[float, float], ...] = (),
    silhouette: tuple[tuple[float, float], ...] = (),
    confidence: float = 1.0,
    model_only: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> RawHolderGeometryHypothesis:
    return RawHolderGeometryHypothesis(
        hypothesis_id=f"hypothesis-{sensor_id}-{frame_index}",
        source_video_sha256=SOURCE_SHA,
        sensor_id=sensor_id,
        frame_index=frame_index,
        pts_s=frame_index / 30.0,
        edge_endpoints_xy=endpoints,
        line_points_xy=line_points,
        silhouette_points_xy=silhouette,
        confidence=confidence,
        endpoint_sigma_px=0.25,
        model_only_edge_xy=model_only,
    )


def _tracking_result() -> TrackingResult:
    profile = HolderGeometryProfile(
        name="legacy midpoint-only tracking profile",
        edge_height_mm=20.0,
        sensor_ids=("S1", "S2"),
    )
    endpoints = np.asarray(
        [
            [((0.0, 20.0), (0.0, 0.0)), ((0.0, 44.0), (0.0, 24.0))],
            [((np.nan, np.nan), (np.nan, np.nan)), ((1.0, 44.0), (1.0, 24.0))],
        ],
        dtype=np.float64,
    )
    valid = np.asarray(((True, True), (False, True)), dtype=np.bool_)
    centers = np.full((2, 2, 2), np.nan, dtype=np.float64)
    orientation = np.full((2, 2), np.nan, dtype=np.float64)
    for row, column in zip(*np.nonzero(valid), strict=True):
        centers[row, column] = np.mean(endpoints[row, column], axis=0)
        vector = endpoints[row, column, 1] - endpoints[row, column, 0]
        orientation[row, column] = np.arctan2(vector[1], vector[0])
    return TrackingResult(
        backend_id="advanced-klt",
        sensor_ids=("S1", "S2"),
        frame_indices=np.asarray((10, 11), dtype=np.int64),
        timestamps_s=np.asarray((1.0, 1.04), dtype=np.float64),
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=orientation,
        confidence=np.asarray(((0.9, 0.8), (0.0, 0.85)), dtype=np.float64),
        valid=valid,
        profile=profile,
        endpoint_observed=np.asarray(
            (((True, True), (True, True)), ((False, False), (True, True))),
            dtype=np.bool_,
        ),
        observation_source=np.asarray(
            (("klt_consensus", "klt_consensus"), ("missing", "klt_consensus"))
        ),
        metadata={"source_video_sha256": SOURCE_SHA},
    )


def _polygon_samples(
    vertices: tuple[tuple[float, float], ...], samples_per_edge: int = 12
) -> tuple[tuple[float, float], ...]:
    points: list[tuple[float, float]] = []
    fractions = np.linspace(0.0, 1.0, samples_per_edge, endpoint=False)
    for start, stop in zip(vertices, vertices[1:] + vertices[:1], strict=True):
        start_array = np.asarray(start)
        stop_array = np.asarray(stop)
        points.extend(tuple(point) for point in start_array + fractions[:, None] * (stop_array - start_array))
    return tuple((float(x), float(y)) for x, y in points)


def test_geometry_provenance_and_ab_configuration_are_deterministic() -> None:
    geometry = _geometry_set("S1")
    payload = geometry.canonical_payload()
    assert payload["units"] == "mm"
    assert payload["cad_or_step_dependency"] is False
    assert payload["independent_ground_truth"] is False
    assert "undirected back-edge line" in payload["two_dimensional_symmetry_limit"]
    assert geometry.geometry_sha256 == _geometry_set("S1").geometry_sha256
    assert geometry.geometry_sha256 != MeasuredGeometrySet2D(
        holders=(_holder("S1", normal_offset_mm=5.1),),
        measurement_source=geometry.measurement_source,
        source_document_sha256=DOCUMENT_SHA,
    ).geometry_sha256
    off, assisted = GeometryAssistanceConfig.ab_pair(maximum_line_rms_px=1.5)
    assert off.mode == "off_unconstrained"
    assert assisted.mode == "measured_2d_assistance"
    assert off.configuration_sha256 != assisted.configuration_sha256
    assert assisted.canonical_payload()["offline_primary"] is True


def test_exact_edge_derives_sensor_center_and_keeps_layers_separate() -> None:
    decision = assist_holder_hypothesis(
        _hypothesis(),
        _geometry_set("S1"),
        GeometryAssistanceConfig(enabled=True),
    )
    assert decision.assisted is not None
    assert decision.assisted.center_xy == pytest.approx((5.0, 10.0))
    assert decision.assisted.lower_xy == (0.0, 20.0)
    assert decision.assisted.upper_xy == (0.0, 0.0)
    assert decision.selected_measurement_center_xy == pytest.approx((5.0, 10.0))
    assert decision.rejected is None
    assert decision.missing is None
    assert set(decision.evidence_labels) == {
        GeometryEvidenceLabel.RAW,
        GeometryEvidenceLabel.UNCONSTRAINED,
        GeometryEvidenceLabel.ASSISTED,
        GeometryEvidenceLabel.UNCERTAINTY,
    }
    assert decision.uncertainty is not None
    assert decision.uncertainty.center_sigma_px > 0.0
    json.dumps(decision.to_dict(), allow_nan=False)


def test_tls_line_fit_accepts_stable_support_and_rejects_large_residual() -> None:
    stable = _hypothesis(
        line_points=((0.0, 20.0), (0.1, 15.0), (-0.1, 10.0), (0.05, 5.0), (0.0, 0.0)),
    )
    accepted = assist_holder_hypothesis(
        stable,
        _geometry_set("S1"),
        GeometryAssistanceConfig(enabled=True, maximum_line_rms_px=0.2),
    )
    assert accepted.assisted is not None
    assert accepted.scores is not None and accepted.scores.line_rms_px < 0.2

    unstable = _hypothesis(
        line_points=((0.0, 20.0), (5.0, 15.0), (-5.0, 10.0), (5.0, 5.0), (0.0, 0.0)),
    )
    rejected = assist_holder_hypothesis(
        unstable,
        _geometry_set("S1"),
        GeometryAssistanceConfig(enabled=True, maximum_line_rms_px=0.2),
    )
    assert rejected.unconstrained is not None
    assert rejected.assisted is None
    assert rejected.rejected is not None
    assert rejected.missing is not None
    assert rejected.selected_measurement_center_xy is None
    assert "line residual" in rejected.rejected.reasons[0]

    undirected = assist_holder_hypothesis(
        _hypothesis(endpoints=None, line_points=stable.line_points_xy),
        _geometry_set("S1"),
        GeometryAssistanceConfig(enabled=True),
    )
    assert undirected.unconstrained is not None
    assert undirected.assisted is None
    assert undirected.missing is not None
    assert undirected.rejected is not None
    assert "180-degree ambiguous" in undirected.rejected.reasons[0]


def test_silhouette_score_uses_observed_pixels_without_forcing_fit() -> None:
    predicted_vertices = ((0.0, 20.0), (0.0, 0.0), (6.0, 0.0), (6.0, 20.0))
    observed = _polygon_samples(predicted_vertices)
    accepted = assist_holder_hypothesis(
        _hypothesis(silhouette=observed),
        _geometry_set("S1"),
        GeometryAssistanceConfig(enabled=True, maximum_silhouette_rms_px=0.01),
    )
    assert accepted.assisted is not None
    assert accepted.scores is not None
    assert accepted.scores.silhouette_rms_px == pytest.approx(0.0, abs=1e-12)

    shifted = tuple((x + 15.0, y) for x, y in observed)
    rejected = assist_holder_hypothesis(
        _hypothesis(silhouette=shifted),
        _geometry_set("S1"),
        GeometryAssistanceConfig(enabled=True, maximum_silhouette_rms_px=2.0),
    )
    assert rejected.assisted is None
    assert rejected.rejected is not None
    assert any("silhouette residual" in reason for reason in rejected.rejected.reasons)


def test_model_only_proposal_never_becomes_a_measurement_or_fills_missing() -> None:
    hypothesis = _hypothesis(
        endpoints=None,
        model_only=((0.0, 20.0), (0.0, 0.0)),
    )
    decision = assist_holder_hypothesis(
        hypothesis,
        _geometry_set("S1"),
        GeometryAssistanceConfig(enabled=True, allow_model_only_output=True),
    )
    assert decision.model_only is not None
    assert decision.assisted is None
    assert decision.missing is not None
    assert decision.selected_measurement_center_xy is None
    assert GeometryEvidenceLabel.MODEL_ONLY in decision.evidence_labels
    assert GeometryEvidenceLabel.MISSING in decision.evidence_labels
    assert decision.to_dict()["model_only_is_not_measurement"] is True
    assert decision.to_dict()["missing_data_filled"] is False


def test_inter_holder_prior_is_a_diagnostic_score_and_never_moves_pose() -> None:
    geometry = _geometry_set("S1", "S2", soft_pitch=True)
    config = GeometryAssistanceConfig(enabled=True, use_inter_holder_soft_prior=True)
    hypotheses = (
        _hypothesis("S1", endpoints=((0.0, 20.0), (0.0, 0.0))),
        _hypothesis("S2", endpoints=((0.0, 44.0), (0.0, 24.0))),
    )
    batch = assist_geometry_batch(hypotheses, geometry, config)
    assert len(batch.soft_prior_scores) == 1
    score = batch.soft_prior_scores[0]
    assert score.observed_distance_mm == pytest.approx(24.0)
    assert score.standardized_residual == pytest.approx(0.0)
    assert score.influenced_pose is False
    assert batch.decisions[0].assisted is not None
    assert batch.decisions[0].assisted.center_xy == pytest.approx((5.0, 10.0))
    assert batch.to_dict()["exact_rigidity_scope"] == "within_each_holder_only"


def test_post_tracking_integration_preserves_gaps_and_exports_numeric_evidence() -> None:
    source = _tracking_result()
    output = apply_measured_geometry_assistance(
        source,
        _geometry_set("S1", "S2"),
        GeometryAssistanceConfig(enabled=True),
        endpoint_sigma_px=0.25,
    )
    assert output.source is source
    assert output.primary is not source
    assert output.primary.backend_id == source.backend_id
    assert np.array_equal(output.primary.valid, source.valid)
    assert output.primary.centers_xy[0, 0] == pytest.approx((5.0, 10.0))
    assert output.primary.centers_xy[0, 1] == pytest.approx((5.0, 34.0))
    assert np.isnan(output.primary.endpoints_xy[1, 0]).all()
    assert np.isnan(output.primary.centers_xy[1, 0]).all()
    assert output.primary.observation_source[1, 0] == "missing"
    assert output.primary.metadata["geometry_assistance"]["missing_data_filled"] is False

    numeric = output.numeric_evidence()
    assert numeric["raw_valid"].shape == (2, 2)
    assert numeric["assisted_centers_xy"].shape == (2, 2, 2)
    assert np.isnan(numeric["assisted_centers_xy"][1, 0]).all()
    assert numeric["missing"][1, 0]
    assert numeric["source_video_sha256"].item() == SOURCE_SHA
    stream = io.BytesIO()
    np.savez_compressed(stream, **numeric)
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as restored:
        assert restored["assisted_valid"].tolist() == source.valid.tolist()
        assert restored["geometry_sha256"].item() == output.evidence.geometry_provenance[
            "geometry_sha256"
        ]


def test_post_tracking_rejection_becomes_missing_not_invented_continuity() -> None:
    source = _tracking_result()
    output = apply_measured_geometry_assistance(
        source,
        _geometry_set("S1", "S2"),
        GeometryAssistanceConfig(enabled=True, minimum_raw_confidence=0.88),
    )
    assert output.primary.valid.tolist() == [[True, False], [False, False]]
    assert np.isnan(output.primary.centers_xy[0, 1]).all()
    assert output.evidence.decisions[1].rejected is not None
    assert output.evidence.decisions[1].missing is not None


def test_post_tracking_off_branch_is_true_raw_baseline_not_assisted_evidence() -> None:
    source = _tracking_result()
    output = apply_measured_geometry_assistance(
        source,
        _geometry_set("S1", "S2"),
        GeometryAssistanceConfig(enabled=False),
    )
    assert np.array_equal(output.primary.valid, source.valid)
    assert np.allclose(output.primary.endpoints_xy, source.endpoints_xy, equal_nan=True)
    assert np.allclose(output.primary.centers_xy, source.centers_xy, equal_nan=True)
    numeric = output.numeric_evidence()
    assert numeric["primary_valid"].tolist() == source.valid.tolist()
    assert not np.any(numeric["assisted_valid"])
    assert np.isnan(numeric["assisted_centers_xy"]).all()
    assert output.primary.metadata["geometry_assistance"]["mode"] == "off_unconstrained"


def test_common_tracking_container_refuses_heterogeneous_nominal_geometry() -> None:
    source = _tracking_result()
    geometry = MeasuredGeometrySet2D(
        holders=(_holder("S1"), _holder("S2", normal_offset_mm=6.0)),
        measurement_source="separate measured holders",
    )
    with pytest.raises(ValueError, match="cannot encode different nominal geometry"):
        apply_measured_geometry_assistance(
            source,
            geometry,
            GeometryAssistanceConfig(enabled=True),
        )


def test_geometry_assistance_export_keeps_raw_and_assisted_evidence_separate(
    tmp_path,
) -> None:
    output = apply_measured_geometry_assistance(
        _tracking_result(),
        _geometry_set("S1", "S2"),
        GeometryAssistanceConfig(enabled=True),
        source_video_sha256=SOURCE_SHA,
        endpoint_sigma_px=0.25,
    )

    files = export_tracking_results(
        tmp_path,
        output.primary,
        geometry_assisted_tracking=output,
        include_figures=False,
    )

    assert files["geometry_assistance_arrays"].is_file()
    assert files["geometry_assistance_descriptor"].is_file()
    with np.load(files["geometry_assistance_arrays"], allow_pickle=False) as arrays:
        assert "raw_endpoints_xy" in arrays
        assert "unconstrained_endpoints_xy" in arrays
        assert "assisted_endpoints_xy" in arrays
        assert "model_only_valid" in arrays
        assert "missing" in arrays
    descriptor = json.loads(files["geometry_assistance_descriptor"].read_text("utf-8"))
    assert descriptor["raw_source_result_preserved"] is True
    assert descriptor["missing_data_filled"] is False
    assert descriptor["cad_or_step_dependency"] is False


def test_source_sha_and_batch_identity_are_strict() -> None:
    source = _tracking_result()
    with pytest.raises(ValueError, match="SHA-256 disagree"):
        apply_measured_geometry_assistance(
            source,
            _geometry_set("S1", "S2"),
            GeometryAssistanceConfig(enabled=False),
            source_video_sha256="c" * 64,
        )
    with pytest.raises(ValueError, match="cannot mix source videos"):
        assist_geometry_batch(
            (
                _hypothesis("S1"),
                RawHolderGeometryHypothesis(
                    hypothesis_id="different-source",
                    source_video_sha256="c" * 64,
                    sensor_id="S2",
                    frame_index=10,
                    pts_s=1.0,
                    edge_endpoints_xy=((0.0, 44.0), (0.0, 24.0)),
                ),
            ),
            _geometry_set("S1", "S2"),
            GeometryAssistanceConfig(enabled=True),
        )
