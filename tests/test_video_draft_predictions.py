"""Strict evidence is immutable; draft inclusion is explicit and reproducible."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from cervical_imu_lab.video.draft_predictions import (
    LABEL,
    POLICY,
    calculation_view,
    draft_payload,
    review_evidence,
    support_summary,
)
from cervical_imu_lab.video.measurement_dataset import (
    dataset_from_tracking,
    tracking_from_dataset,
    with_draft_predictions,
)
from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.trial_alignment import capture_alignment, timeline_identity


def prediction(*, mode="forward_backward", reverse=True, bad=None, invisible=False):
    endpoints = np.zeros((5, 8, 2, 2))
    endpoints[..., 0] = np.arange(8)[None, :, None] * 10 + 20
    endpoints[..., 0, 1] = 60
    endpoints[..., 1, 1] = 40
    forward = endpoints[:, 0].copy()
    backward = forward + [10, 0]
    vis = np.ones((5, 2), bool)
    if invisible:
        vis[:, 0] = False
    if bad:
        bad(forward, backward)
    passes = [
        dict(
            holder_index=0,
            direction="forward",
            frame_indices=list(range(5)),
            raw_model_tracks_xy=forward,
            model_point_visibility=vis,
            model_point_confidence=vis.astype(float),
        )
    ]
    if reverse:
        passes.append(dict(passes[0], direction="reverse", raw_model_tracks_xy=backward))
    raw = endpoints.reshape(5, 16, 2).copy()
    valid = np.ones((5, 8), bool)
    valid[1:4, 0] = False
    endpoints[~valid] = np.nan
    source = np.where(valid, "tapnext_prediction", "missing").astype("U64")
    source[0] = "investigator_reviewed_initial_keyframe"
    return TrackingResult(
        backend_id="tapnext",
        sensor_ids=tuple(f"S{i + 1}" for i in range(8)),
        frame_indices=np.arange(5),
        timestamps_s=np.arange(5) / 10,
        endpoints_xy=endpoints,
        centers_xy=endpoints.mean(axis=2),
        orientation_rad=np.where(valid, -np.pi / 2, np.nan),
        valid=valid,
        confidence=np.where(valid, 1.0, 0.0),
        endpoint_observed=np.zeros((5, 8, 2), bool),
        observation_source=source,
        profile=HolderGeometryProfile("test", edge_height_mm=20.0),
        metadata={
            "source_video_sha256": "b" * 64,
            "review_image_size_wh": [128, 96],
            "raw_model_tracks_xy": raw,
            "model_point_visibility": np.ones((5, 16), bool),
            "model_point_confidence": np.ones((5, 16)),
            "tracking_revision": {"id": "exact-revision"},
            "tapnext_corrections": {"correction_mode": mode, "agreement_threshold_px": 3.0},
            "tapnext_correction_passes": passes,
        },
    )


def dataset(tracking=None):
    return dataset_from_tracking(
        tracking or prediction(),
        {"sha256": "b" * 64, "timeline": timeline_identity(np.arange(5) / 10)},
        initial_geometry={
            "metadata": {"reference_frame": 0, "reference_timestamp_s": 0.0, "source_video_sha256": "b" * 64}
        },
    )


def test_every_review_status_and_directional_mean():
    result = prediction()
    r = review_evidence(result, (128, 96))
    assert list(r["status"][0, 0]) == ["blue", "blue"]
    assert list(r["status"][4, 1]) == ["green", "green"]
    assert list(r["status"][2, 0]) == ["yellow", "yellow"]
    assert "disagreement" in r["reason"][2, 0]
    np.testing.assert_array_equal(r["selected_endpoints_xy"][2, 0], [[25, 60], [25, 40]])
    assert r["draft_inclusion_mask"].sum() == 3
    r = review_evidence(prediction(invisible=True), (128, 96))
    assert r["status"][2, 0, 0] == "invisible"


@pytest.mark.parametrize("kind", ["nan", "outside", "degenerate"])
def test_unusable_coordinates_never_included(kind):
    def damage(f, b):
        if kind == "nan":
            f[:] = b[:] = np.nan
        elif kind == "outside":
            f[:] = b[:] = -10
        else:
            f[:, 1] = f[:, 0]
            b[:, 1] = b[:, 0]

    r = review_evidence(prediction(bad=damage, invisible=True), (128, 96))
    assert not r["draft_inclusion_mask"].any()
    assert (r["status"][1:4, 0] == "missing").all()


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_sole_usable_direction_is_explicit(direction):
    def damage(f, b):
        (b if direction == "forward" else f)[:] = np.nan

    result = prediction(bad=damage, invisible=True)
    r = review_evidence(result, (128, 96))
    assert r["draft_inclusion_mask"][2, 0]
    assert all(r["selection"][2, 0] == f"{direction} prediction")
    assert r["selected_endpoints_xy"][2, 0, 0, 0] == (20 if direction == "forward" else 30)


def test_forward_only_never_uses_reverse_and_unknown_rejection_not_admitted():
    result = prediction(mode="forward_only", invisible=True)
    r = review_evidence(result, (128, 96))
    np.testing.assert_array_equal(r["selected_endpoints_xy"][2, 0], [[20, 60], [20, 40]])
    assert (r["selection"][2, 0] == "forward prediction").all()
    # Finite raw predictions alone do not authorize draft inclusion.
    r = review_evidence(prediction(mode="forward_only", reverse=False), (128, 96))
    assert not r["draft_inclusion_mask"].any()


def test_strict_is_bitwise_unchanged_and_draft_has_separate_identity():
    strict = prediction()
    assert calculation_view(strict, None) is strict
    record = dataset(strict)
    before = deepcopy(record)
    assert with_draft_predictions(record) is record
    draft = with_draft_predictions(record, enabled=True)
    assert record == before
    assert draft["tracking"] == before["tracking"]
    assert draft["dataset_sha256"] != record["dataset_sha256"]
    assert with_draft_predictions(draft, enabled=False) == record
    restored = json.loads(json.dumps(draft, allow_nan=False))
    view = tracking_from_dataset(restored)
    frozen = tracking_from_dataset(restored, strict=True)
    assert view.valid.all() and not frozen.valid[2, 0]
    np.testing.assert_array_equal(view.endpoints_xy[strict.valid], strict.endpoints_xy[strict.valid])
    np.testing.assert_array_equal(view.centers_xy[strict.valid], strict.centers_xy[strict.valid])
    np.testing.assert_array_equal(view.confidence, strict.confidence)
    np.testing.assert_array_equal(view.endpoint_observed, strict.endpoint_observed)
    assert draft["draft_calculations"]["tracking_revision_id"] == "exact-revision"
    assert draft["draft_calculations"]["policy"] == POLICY


def test_tampered_policy_or_mask_rejected():
    strict = prediction()
    payload = draft_payload(strict, (128, 96))
    with pytest.raises(ValueError, match="policy"):
        calculation_view(strict, {**payload, "policy": "guess"})
    payload["inclusion_mask"][0][0] = True
    with pytest.raises(ValueError, match="overlaps"):
        calculation_view(strict, payload)


def test_shared_comparisons_strict_missing_draft_consistent():
    from test_shared_video_measurement_invariants import retained_run

    from cervical_imu_lab.video.shared_comparison import (
        compare_native_positions,
        compare_trial,
        video_endpoint_reference,
    )

    strict = dataset()
    draft = with_draft_predictions(strict, enabled=True)
    alignment = capture_alignment("E1_1", [2.0, 2.1, 2.2], "a" * 64, 0.1, draft["video_identity"])
    run = retained_run()
    run = replace(run, context={"trial_video_alignments": {"E1_1": alignment}})
    direct = compare_trial(run, "E1_1", draft)
    native = compare_native_positions(
        time_s=run.time_s,
        positions=run.positions,
        sensor_ids=run.diagnostics["sensor_ids"],
        dataset=draft,
        alignment=alignment,
        run_id=run.run_id,
        run_sha256=direct["binding"]["run_sha256"],
        trial_id="E1_1",
        configuration_sha256=direct["binding"]["configuration_sha256"],
    )
    assert direct["angle"] == native["angle"]
    reference = video_endpoint_reference(draft, alignment)
    assert reference["available"]
    assert not video_endpoint_reference(strict, alignment)["available"]
    assert direct["draft_calculations"]["yellow_at_requested_times"] == [True, True]
    assert support_summary(draft, [0.0, 0.15])["yellow_at_requested_times"] == [False, True]
    assert not compare_trial(run, "E1_1", strict)["available"]


def test_draft_figure_has_no_artwork_label_but_cannot_be_clean(tmp_path):
    from test_stage14_publication import _demo_result, _specification

    from cervical_imu_lab.services.scientific_figures import ScientificFigureService

    service = ScientificFigureService()
    result = _demo_result()
    result = replace(result, context={**result.context, "video_draft_predictions": True})
    spec = _specification(service, result)
    assert LABEL in spec.limitations
    assert not spec.scientific_contract_verified
    from cervical_imu_lab.services.scientific_figures import PublicationExportMode

    with pytest.raises(PermissionError, match="unreviewed"):
        service._validate_request(result, spec, PublicationExportMode.CLEAN, None)
    figure = service.render(result, spec, mode=PublicationExportMode.DIAGNOSTIC)
    assert not any(LABEL in text.get_text() for text in figure.texts)


def test_trial_initialization_uses_same_draft_positions_and_flags_use():
    from cervical_imu_lab.persistence.hashing import hash_object
    from cervical_imu_lab.services.processing_geometry import restore_geometry
    from cervical_imu_lab.services.video_trial_geometry import MissingTrialStartGeometry, trial_start_geometry
    from cervical_imu_lab.video.shared_comparison import _video_positions
    from cervical_imu_lab.video.trial_alignment import tracked_pose_at_times

    strict = dataset()
    strict["initial_geometry"]["metadata"].update(
        investigator_reviewed=True, profile={**strict["tracking"]["profile"], "dimensions_verified": True}
    )
    strict["dataset_sha256"] = hash_object({k: v for k, v in strict.items() if k != "dataset_sha256"})
    draft = with_draft_predictions(strict, enabled=True)
    alignment = capture_alignment("E1_1", [0.0, 0.1, 0.2], "a" * 64, 0.1, draft["video_identity"])
    with pytest.raises(MissingTrialStartGeometry):
        trial_start_geometry(strict, alignment)
    snapshot = trial_start_geometry(draft, alignment)
    assert snapshot["metadata"]["yellow_geometry_at_initialization"]
    assert snapshot["metadata"]["tracking_dataset_sha256"] == draft["dataset_sha256"]
    provider = restore_geometry(snapshot)
    native = np.array([(p.x_mm, -p.y_mm) for p in provider.get_geometry().coordinates])
    shared = _video_positions(
        draft, tracked_pose_at_times(tracking_from_dataset(draft), [0.1]), "base_translated_gravity_aligned"
    )[0]
    np.testing.assert_allclose(native, shared)


def test_methods_figure_hides_draft_label_but_export_retains_metadata(tmp_path):
    from test_imu_comparison_figures import _grid_dataset, _result

    from cervical_imu_lab.estimation.comparison_figure_data import (
        adapt_comparison_run_result,
        build_comparison_figure_data,
    )
    from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest, EvidenceSnapshot
    from cervical_imu_lab.services.comparison_figure_renderers import render_comparison_figure
    from cervical_imu_lab.services.shared_video_export import export_shared_video

    marker = EvidenceSnapshot(
        "methods:parent_processing", '{"schema":"draft_test.v1","video_draft_predictions":true}'
    )
    manifest = _grid_dataset().result.manifest
    manifest = replace(
        manifest,
        sources=(*manifest.sources, EvidenceDigest(marker.name, marker.sha256)),
        evidence_snapshots=(marker,),
    )
    data = build_comparison_figure_data(adapt_comparison_run_result(_result(manifest)), "IMU-C4")
    assert LABEL in data.notes
    rendered = render_comparison_figure(data)
    assert not any(LABEL in text.get_text() for text in rendered.figure.texts)
    draft = with_draft_predictions(dataset(), enabled=True)
    folder = export_shared_video(draft, [], tmp_path)
    assert LABEL in (folder / "DRAFT_UNREVIEWED_PREDICTIONS.txt").read_text(encoding="utf-8")
    with (
        np.load(folder / "holder_tracking.npz") as strict,
        np.load(folder / "draft_calculation_view.npz") as view,
    ):
        assert not strict["valid"][2, 0]
        assert view["calculation_valid"][2, 0] and view["draft_inclusion_mask"][2, 0]


def test_prepared_predictions_use_source_coordinates_and_prepared_gate():
    result = prediction(invisible=True)
    metadata = dict(result.metadata)
    metadata["tracker_input_preprocessing"] = {
        "configuration": {"roi_upright_xywh": [10, 10, 100, 80], "output_size_wh": [50, 40]}
    }
    # Raw y=60 is outside the 40-pixel prepared frame; mapped coordinates must not be admitted.
    r = review_evidence(replace(result, metadata=metadata), (128, 96))
    assert not r["draft_inclusion_mask"].any()
    assert (r["status"][2, 0] == "missing").all()


def test_methods_uses_exact_draft_reference_and_numerics():
    from types import SimpleNamespace

    from test_methods_shared_video_reference import snapshot
    from test_shared_video_measurement_invariants import native_positions

    from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest
    from cervical_imu_lab.estimation.video_reference import compare_methods_native
    from cervical_imu_lab.video.shared_comparison import compare_native_positions

    draft = with_draft_predictions(dataset(), enabled=True)
    alignment = capture_alignment("E1_1", [2.0, 2.1, 2.2], "a" * 64, 0.1, draft["video_identity"])
    parent = EvidenceDigest("RUN-test", "d" * 64)
    evidence = SimpleNamespace(evidence_snapshots=(snapshot(parent, draft, alignment),))
    ids = tuple(f"S{i + 1}" for i in range(8))
    actual = compare_methods_native(
        evidence,
        "E1_1",
        [2.0, 2.1, 2.2],
        native_positions(),
        ids,
        "e" * 64,
        frame_mode="base_gravity_aligned",
    )
    expected = compare_native_positions(
        [2.0, 2.1, 2.2],
        native_positions(),
        ids,
        draft,
        alignment,
        run_id=parent.name,
        run_sha256=parent.sha256,
        trial_id="E1_1",
        configuration_sha256="e" * 64,
        frame_mode="base_gravity_aligned",
    )
    assert actual == expected
    assert actual["draft_calculations"]["calculation_yellow_count"] == 3


def test_derived_calculation_view_cannot_be_published_as_strict_tracking():
    strict = prediction()
    derived = calculation_view(strict, draft_payload(strict, (128, 96)))
    with pytest.raises(ValueError, match="not strict tracking"):
        dataset(derived)
    sources = np.full(strict.valid.shape, "model_unreviewed", dtype="U64")
    sources[~strict.valid] = "missing"
    result = replace(strict, observation_source=sources)
    assert not (review_evidence(result, (128, 96))["status"] == "blue").any()


def test_old_tracking_can_freeze_known_source_size_without_retracking():
    strict = prediction()
    metadata = dict(strict.metadata)
    metadata.pop("review_image_size_wh")
    record = dataset(replace(strict, metadata=metadata))
    draft = with_draft_predictions(record, enabled=True, image_size_wh=(128, 96))
    assert with_draft_predictions(draft, enabled=True) == draft


def test_draft_missing_alignment_remains_explicitly_unavailable():
    from cervical_imu_lab.video.shared_comparison import compare_native_positions, video_endpoint_reference

    draft = with_draft_predictions(dataset(), enabled=True)
    assert not video_endpoint_reference(draft, None)["available"]
    result = compare_native_positions(
        [0.0, 0.1],
        np.zeros((2, 8, 3)),
        prediction().sensor_ids,
        draft,
        None,
        run_id="run",
        run_sha256="r" * 64,
        trial_id="E1_1",
        configuration_sha256="c" * 64,
    )
    assert not result["available"] and result["reason"]
