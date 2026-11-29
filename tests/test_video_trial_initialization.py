"""Tracking seeds are not trial anchors; compare identical observed poses across consumers."""

from copy import deepcopy

import numpy as np
import pytest
from test_processing_geometry import mapping_provider
from test_shared_video_measurement_invariants import dataset_fixture, frozen_alignment

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services.processing_geometry import (
    capture_geometry,
    mapped_trial_reference,
    restore_geometry,
    validate_video_mapping,
)
from cervical_imu_lab.services.video_trial_geometry import (
    MIXED_POLICY,
    POLICY,
    freeze_trial_geometries,
    geometry_for_trial,
    trial_start_geometry,
)
from cervical_imu_lab.video.measurement_dataset import tracking_from_dataset
from cervical_imu_lab.video.shared_comparison import _video_positions
from cervical_imu_lab.video.trial_alignment import trial_tracking_view


def dataset():
    result = dataset_fixture()
    result["initial_geometry"]["metadata"].update(
        investigator_reviewed=True, profile={**result["tracking"]["profile"], "dimensions_verified": True})
    return rehash(result)


def rehash(value):
    value["dataset_sha256"] = hash_object({k: v for k, v in value.items() if k != "dataset_sha256"})
    return value


def test_two_trials_use_different_actual_start_poses_with_one_mapping_before_both():
    evidence = dataset()
    before = deepcopy(evidence)
    records = {"E1_1": frozen_alignment(start=.1), "E1_2": frozen_alignment(start=.2, trial="E1_2")}
    context = {"processing_geometry": capture_geometry(mapping_provider(initialization_policy=POLICY)),
               "processing_video_datasets": {evidence["dataset_sha256"]: evidence},
               "trial_video_alignments": records}
    frozen = freeze_trial_geometries(context, records, {"E1_1": "E-to-F", "E1_2": "F-to-E"})
    first = restore_geometry(frozen["processing_geometry_by_trial"]["E1_1"])
    second = restore_geometry(frozen["processing_geometry_by_trial"]["E1_2"])
    assert first.get_geometry().coordinates != second.get_geometry().coordinates
    for trial, record in records.items():
        provider = geometry_for_trial(frozen, trial, None)
        validate_video_mapping(provider)
        assert mapped_trial_reference(provider, trial) == 0.
        metadata = provider.describe()
        assert metadata["tracking_initialization_frame"] == 0
        assert metadata["tracking_initialization_timestamp_s"] == 0.
        assert metadata["reference_timestamp_s"] == record["segment_start_s"]
        assert metadata["reference_posture"] == "unknown"
        view = trial_tracking_view(tracking_from_dataset(evidence), record, np.array([0., .1, .2]))
        shared_points = _video_positions(evidence, view, "base_translated_gravity_aligned")[0]
        geometry = provider.get_geometry()
        native = np.array([(p.x_mm, p.y_mm) for p in geometry.coordinates])
        native[:, 1] *= -1
        np.testing.assert_allclose(native, shared_points, atol=1e-10)
    assert evidence == before


def test_fractional_start_retains_exact_time_and_both_supporting_frames():
    provider = restore_geometry(trial_start_geometry(dataset(), frozen_alignment(start=.15)))
    metadata = provider.describe()
    assert metadata["reference_timestamp_s"] == .15
    assert metadata["tracking_support_frames"] == [1, 2]
    assert mapped_trial_reference(provider, "E1_1") == 0.


@pytest.mark.parametrize("case", ["occlusion", "outside", "gap", "scale", "identity", "seed"])
def test_unavailable_start_never_falls_back_to_mapped_pose(case):
    evidence = dataset()
    record = frozen_alignment(start=.15)
    if case == "occlusion":
        evidence["tracking"]["valid"][1][0] = False
    elif case == "outside":
        record = frozen_alignment(start=0.)
        for key, value in evidence["tracking"].items():
            if isinstance(value, list) and len(value) == 5:
                evidence["tracking"][key] = value[1:]
    elif case == "gap":
        for key, value in evidence["tracking"].items():
            if isinstance(value, list) and len(value) == 5:
                evidence["tracking"][key] = [v for i, v in enumerate(value) if i != 1]
    elif case == "scale":
        evidence["initial_geometry"]["metadata"]["profile"]["dimensions_verified"] = False
    elif case == "identity":
        evidence["sensor_holder_correspondence"]["S1"] = "S2"
    else:
        evidence["initial_geometry"]["metadata"]["reference_timestamp_s"] = .3
    with pytest.raises(ValueError):
        trial_start_geometry(rehash(evidence), record)


def test_freeze_rejects_missing_trial_or_measurements_and_keeps_input_unchanged():
    context = {"processing_geometry": capture_geometry(mapping_provider(initialization_policy=POLICY)),
               "trial_video_alignments": {"E1_1": frozen_alignment()}}
    before = deepcopy(context)
    with pytest.raises(ValueError, match="complete Video tracking"):
        freeze_trial_geometries(context, ["E1_1"], {"E1_1": "E-to-F"})
    assert context == before
    with pytest.raises(ValueError, match="alignment is unavailable"):
        freeze_trial_geometries(context, ["E1_2"], {"E1_2": "F-to-E"})


@pytest.mark.parametrize("mixed,missing_start", [(False, False), (True, False), (True, True)])
def test_real_processing_branches_and_methods_use_frozen_per_trial_geometry(tmp_path, mixed, missing_start):
    import json
    from dataclasses import replace
    from pathlib import Path
    from threading import Event
    from types import SimpleNamespace

    from test_shared_video_measurement_invariants import tracked_evidence

    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
    from cervical_imu_lab.estimation.corpus_comparison import CorpusComparisonExecutionAdapter
    from cervical_imu_lab.services.models import RunMode, RunRequest
    from cervical_imu_lab.video.measurement_dataset import dataset_from_tracking
    from cervical_imu_lab.video.trial_alignment import capture_alignment, timeline_identity

    app = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(app.parent, app_root=app)
    trials = ("E1_1", "E2_2", "E3_1") if mixed else ("E1_1", "E1_2")
    if missing_start:
        trials = ("E1_1", "E1_2", "E2_2")
    times = np.arange(0., 60.01, .1)
    base = tracked_evidence()
    endpoints = np.repeat(base.endpoints_xy[:1], len(times), axis=0)
    endpoints[:, 0, :, 0] += times[:, None] * .2
    shape = (len(times), 8)
    track = replace(base, timestamps_s=times, frame_indices=np.arange(len(times)), endpoints_xy=endpoints,
                    centers_xy=endpoints.mean(axis=2), orientation_rad=np.full(shape, -np.pi / 2),
                    valid=np.ones(shape, bool), confidence=np.full(shape, .9),
                    observation_source=np.full(shape, "image_observation"))
    if missing_start:
        valid, source = track.valid.copy(), track.observation_source.copy()
        valid[200, 0], source[200, 0] = False, "missing"
        track = replace(track, valid=valid, observation_source=source)
    video = {"sha256": "b" * 64, "timeline": timeline_identity(times)}
    measured = dataset_from_tracking(track, video, initial_geometry=dataset()["initial_geometry"])
    alignments = {}
    video_trials = trials[:1] if mixed else trials
    aligned_trials = trials[:2] if missing_start else video_trials
    for trial, start in zip(aligned_trials, (1., 20.) if len(aligned_trials) == 2 else (1.,), strict=True):
        raw = adapter.inspect_calibration_input(trial)
        alignments[trial] = capture_alignment(trial, raw["native_time_s"], raw["source_sha256"], start, video)
    params = {spec.key: spec.default for spec in adapter.parameter_specs()}
    params["preview_phase_samples"] = 101
    context = {"processing_geometry": capture_geometry(mapping_provider(initialization_policy=POLICY)),
               "processing_video_datasets": {measured["dataset_sha256"]: measured},
               "trial_video_alignments": alignments,
               "processing_estimators": {"selected": ["vqf", "complementary"], "primary": "vqf"}}
    if mixed:
        context["processing_geometry_policy"] = MIXED_POLICY
    if missing_start:
        from cervical_imu_lab.services.video_trial_geometry import SEGMENT_FALLBACK_POLICY
        context["processing_geometry_policy"] = SEGMENT_FALLBACK_POLICY
    # Use canonical branch identifiers, not display labels.
    from cervical_imu_lab.services.estimator_branches import BRANCH_METHODS

    selected = list(BRANCH_METHODS)[:2]
    context["processing_estimators"] = {"selected": selected, "primary": selected[0]}
    result = adapter.compute(RunRequest(generation_id=1, mode=RunMode.COMMITTED, parameters=params,
                                       selected_trials=trials, active_trial=trials[0], context=context),
                             Event(), lambda *_: None)
    assert set(result.context["processing_geometry_by_trial"]) == set(trials)
    assert result.context["processing_video_datasets"][measured["dataset_sha256"]] == measured
    from cervical_imu_lab.services.estimator_branches import iter_estimator_branches

    assert len(iter_estimator_branches(result)) == 2
    for branch in iter_estimator_branches(result).values():
        assert (branch.context["processing_geometry_by_trial"] ==
                result.context["processing_geometry_by_trial"])
    from cervical_imu_lab.estimation.comparison_specs import EvidenceSnapshot
    from cervical_imu_lab.estimation.corpus_comparison import (
        ComparisonCommonConfig,
        ComparisonEvidenceResolver,
    )
    from cervical_imu_lab.services.run_result_bundle import export_run_result_bundle, load_run_result_bundle

    reopened = load_run_result_bundle(export_run_result_bundle(result, tmp_path / "frozen.zip"))
    assert reopened.context["processing_geometry_by_trial"] == result.context["processing_geometry_by_trial"]
    assert reopened.context["processing_video_datasets"] == result.context["processing_video_datasets"]
    evidence = ComparisonEvidenceResolver(evidence_snapshots=(EvidenceSnapshot(
        "methods:parent_processing", json.dumps({**result.context,
            "schema": "methods_parent_processing.v1",
            "trials": result.context["trial_processing_evidence"]})),))
    methods = CorpusComparisonExecutionAdapter(repo_root=app.parent, entries=adapter._entries,
        geometry_provider=adapter.get_geometry_provider(), evidence=evidence,
        common=ComparisonCommonConfig(reference_frame_mode="base_translated_gravity_aligned"))
    for trial in trials:
        frozen = restore_geometry(result.context["processing_geometry_by_trial"][trial])
        assert methods._prepare(trial).geometry == frozen.get_geometry()
        assert methods._reference_time(trial) == (0. if trial in video_trials else None)
        if trial not in video_trials:
            assert frozen.source_kind == "workbook"
            assert frozen.get_geometry() == adapter.get_geometry_provider().get_geometry()
            assert result.context["processing_geometry_sources"][trial]["fallback_reason"]
            assert methods._reference_sample(trial) in {"start", "end"}
        assert f"video_trial_geometry:{trial}" in result.source_hashes
    # Workbook policy remains source-dependent, not overridden globally.
    assert methods._reference_sample("E1_1") == "mapped_time"
    from test_corpus_comparison_manifest_binding import _manifest

    compared_trial = trials[1]
    output = methods.execute(SimpleNamespace(trial_id=compared_trial,
                                             configuration=_manifest(adapter).reference),
                             Event(), lambda *_: None)
    if not mixed:
        assert output.metadata["initial_geometry"]["reference_timestamp_s"] == 20.
    else:
        assert result.diagnostics["model_source"] == "mixed"
        assert output.metadata["initial_geometry"]["source_kind"] == "workbook"
        assert (reopened.context["processing_geometry_sources"] ==
                result.context["processing_geometry_sources"])
    native_time = result.arrays[f"trial_native_time::{compared_trial}"]
    native_positions = np.pad(result.arrays[f"trial_native_positions_mm::{compared_trial}"],
                              ((0, 0), (0, 0), (0, 1)))
    expected = np.stack([np.stack([
        np.interp(output.arrays["time_s"], native_time, native_positions[:, sensor, axis])
        for axis in range(3)], axis=1) for sensor in range(8)], axis=1)
    np.testing.assert_allclose(output.arrays["sensing_centre_position_mm"], expected, atol=1e-7)


def test_registry_current_measurement_identity_survives_sorted_save_without_promoting_history():
    import json

    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    registry = SharedVideoRegistry()
    first = dataset()
    registry.publish_dataset(first)
    other = deepcopy(first)
    other["tracking"]["metadata"]["revision"] = 2
    rehash(other)
    registry.publish_dataset(other)
    registry.register_dataset(first)  # Reading/binding history must not promote it to current setup.
    restored = SharedVideoRegistry()
    restored.restore(json.loads(json.dumps(registry.to_dict(), sort_keys=True)))
    assert restored.current_datasets == {"b" * 64: other["dataset_sha256"]}
    assert len(restored.datasets) == 2
