"""Independent cross-workspace evidence invariants, not UI happy-path checks."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from cervical_imu_lab.video.measurement_dataset import (
    dataset_from_tracking,
    tracking_from_dataset,
    validate_dataset,
)
from cervical_imu_lab.video.models import HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.shared_comparison import (
    compare_native_positions,
    compare_trial,
    validate_comparison,
    video_endpoint_reference,
)
from cervical_imu_lab.video.trial_alignment import capture_alignment, timeline_identity


def tracked_evidence(*, missing=False):
    """A fixed 1 mm/px mapped scale, later apparent edge doubling, native PTS."""
    timestamps = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    ids = tuple(f"S{number}" for number in range(1, 9))
    centers = np.zeros((5, 8, 2))
    centers[..., 0] = np.arange(8)[None, :] * 2.0
    centers[..., 1] = np.arange(8)[None, :] * 20.0
    centers[:, 0, 0] += np.arange(5) * 2.0
    lengths = np.array([10.0, 12.5, 15.0, 17.5, 20.0])
    endpoints = np.repeat(centers[:, :, None, :], 2, axis=2)
    endpoints[:, :, 0, 1] += lengths[:, None] / 2
    endpoints[:, :, 1, 1] -= lengths[:, None] / 2
    valid = np.ones((5, 8), dtype=bool)
    if missing:
        valid[2, 0] = False
        centers[2, 0] = np.nan
        endpoints[2, 0] = np.nan
    return TrackingResult(
        backend_id="independent-synthetic-observations", sensor_ids=ids,
        frame_indices=np.arange(5), timestamps_s=timestamps, endpoints_xy=endpoints,
        centers_xy=centers, orientation_rad=np.full((5, 8), -np.pi / 2),
        confidence=np.where(valid, .8, 0.), valid=valid,
        profile=HolderGeometryProfile("Measured test holder", edge_height_mm=10.),
        observation_source=np.where(valid, "image_observation", "missing"),
        metadata={"source_video_sha256": "b" * 64},
    )


def video_identity():
    return {"path": "detached-original.MOV", "sha256": "b" * 64,
            "timeline": timeline_identity([0., .1, .2, .3, .4])}


def dataset_fixture(*, missing=False):
    return dataset_from_tracking(
        tracked_evidence(missing=missing), video_identity(),
        initial_geometry={"metadata": {
            "reference_frame": 0, "reference_timestamp_s": 0.,
            "source_video_sha256": "b" * 64,
        }}, review={"status": "reviewed", "historical_annotations": {
            "neutral_reference": 3, "movement_onset": 2}},
    )


def frozen_alignment(*, start=.1, trial="E1_1"):
    return capture_alignment(trial, [2., 2.1, 2.2], "a" * 64, start, video_identity())


def native_positions():
    centers = tracked_evidence().centers_xy[1:4].copy()
    centers -= centers[:, -1:]
    centers[..., 1] *= -1
    return np.pad(centers, ((0, 0), (0, 0), (0, 1)))


def retained_run():
    from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult

    positions = native_positions()
    return RunResult(
        generation_id=1, run_id="RUN-independent-shared-test", mode=RunMode.COMMITTED,
        evidence_tier=EvidenceTier.EXPLORATORY, algorithm_name="native-test",
        algorithm_version="1", frame="physiological_s8_relative", position_unit="mm",
        angle_unit="deg", time_s=np.array([0., .1, .2]), positions=positions,
        orientations_deg=np.zeros((3, 8)), signal_series={}, trial_series={"E1_1": np.zeros(3)},
        metrics={}, diagnostics={"sensor_ids": tracked_evidence().sensor_ids},
        parameters={"orientation_method": "vqf", "reference_frame_mode": "base_gravity_aligned"},
        context={"trial_video_alignments": {"E1_1": frozen_alignment()}},
        arrays={"trial_native_time::E1_1": np.array([0., .1, .2]),
                "trial_native_positions_mm::E1_1": positions}, source_hashes={"E1_1": "a" * 64},
    )


def compare(dataset=None, alignment=None, **changes):
    arguments = dict(time_s=[0., .1, .2], positions=native_positions(),
                     sensor_ids=tracked_evidence().sensor_ids,
                     dataset=dataset or dataset_fixture(), alignment=alignment or frozen_alignment(),
                     run_id="RUN-independent-shared-test", run_sha256="r" * 64,
                     trial_id="E1_1", configuration_sha256="f" * 64)
    arguments.update(changes)
    return compare_native_positions(**arguments)


def test_fixed_scale_is_identified_by_original_mapping_not_later_apparent_size():
    dataset = dataset_fixture()
    assert dataset["scale"]["mm_per_px"] == pytest.approx(1.)
    assert dataset["scale"]["reference_frame"] == 0
    assert dataset["initial_geometry"]["metadata"]["reference_frame"] == 0
    last_frame_geometry = dataset_from_tracking(tracked_evidence(), video_identity(),
                                                initial_geometry={"reference_frame": 4})
    assert last_frame_geometry["scale"]["mm_per_px"] == pytest.approx(.5)
    assert dataset["dataset_sha256"] != last_frame_geometry["dataset_sha256"]


def test_static_geometry_is_never_accepted_as_tracked_motion():
    with pytest.raises(ValueError, match="motion"):
        dataset_from_tracking({"positions_mm": [[0, 0], [0, 10]]}, video_identity())


def test_tracking_source_identity_cannot_be_relabelled():
    wrong_video = {**video_identity(), "sha256": "c" * 64}
    with pytest.raises(ValueError, match="source|identity|video",):
        dataset_from_tracking(tracked_evidence(), wrong_video)


def test_detached_dataset_roundtrip_preserves_original_pts_missingness_and_annotations():
    dataset = dataset_fixture(missing=True)
    serialized = json.dumps(dataset, allow_nan=False)
    restored = json.loads(serialized)
    validate_dataset(restored)
    assert restored == dataset
    tracking = tracking_from_dataset(restored)
    np.testing.assert_array_equal(tracking.frame_indices, np.arange(5))
    np.testing.assert_array_equal(tracking.timestamps_s, tracked_evidence().timestamps_s)
    assert not tracking.valid[2, 0]
    assert np.isnan(tracking.centers_xy[2, 0]).all()
    assert restored["review"]["historical_annotations"]["neutral_reference"] == 3


def test_measurement_revision_changes_identity_without_mutating_prior_dataset():
    first = dataset_fixture()
    before = deepcopy(first)
    revised_tracking = replace(tracked_evidence(), confidence=np.full((5, 8), .6))
    revised = dataset_from_tracking(revised_tracking, video_identity())
    assert first == before
    assert revised["dataset_sha256"] != first["dataset_sha256"]


def test_comparison_uses_fixed_geometry_scale_not_aligned_start_or_end_scale():
    dataset = dataset_fixture()
    first = compare(dataset)
    assert first["available"] and first["endpoint"]["available"]
    np.testing.assert_allclose(first["spatial"]["video_positions_mm"],
                               native_positions()[..., :2], atol=1e-12)
    np.testing.assert_allclose(first["spatial"]["vector_difference_mm"], 0., atol=1e-12)
    assert first["endpoint"]["absolute_difference_deg"] == pytest.approx(0., abs=1e-12)
    later = compare(dataset, frozen_alignment(start=.2))
    assert later["spatial"]["scale"] == first["spatial"]["scale"]
    assert later["binding"]["alignment_sha256"] != first["binding"]["alignment_sha256"]
    assert dataset["initial_geometry"]["metadata"]["reference_frame"] == 0


def test_full_comparison_and_endpoint_reference_have_identical_video_outcomes():
    result = compare()
    endpoints = video_endpoint_reference(dataset_fixture(), frozen_alignment())
    assert result["endpoint"]["video_change_deg"] == endpoints["video_change_deg"]
    assert result["endpoint"]["endpoint_video_times_s"] == endpoints["endpoint_video_times_s"]
    assert result["endpoint"]["metric_definition"] == endpoints["metric_definition"]


def test_unobserved_endpoint_is_not_replaced_by_interior_good_frame():
    missing = dataset_fixture(missing=True)
    # Start lies on missing frame 2, while the final frame is observed.
    result = compare(missing, frozen_alignment(start=.2))
    assert not result["endpoint"]["available"]
    assert result["endpoint"]["absolute_difference_deg"] is None
    assert not any(result["angle"]["valid"])


@pytest.mark.parametrize("change", ["trial", "video", "timegrid", "clock_origin"])
def test_mismatched_trial_source_and_clock_are_explicitly_unavailable(change):
    if change == "trial":
        result = compare(trial_id="E1_2")
    elif change == "video":
        video = {**video_identity(), "sha256": "c" * 64}
        alignment = capture_alignment("E1_1", [2., 2.1, 2.2], "a" * 64, .1, video)
        result = compare(alignment=alignment)
    elif change == "timegrid":
        result = compare(time_s=[0., .11, .2])
    else:
        result = compare(time_s=[10., 10.1, 10.2])
    assert not result["available"]
    assert result["reason"]
    assert not result["endpoint"]["available"]


def test_saved_run_mapping_wins_and_display_arrays_cannot_replace_native_samples():
    run = retained_run()
    assert compare_trial(run, "E1_1", dataset_fixture())["available"]
    altered_alignment = compare_trial(run, "E1_1", dataset_fixture(), frozen_alignment(start=.2))
    assert not altered_alignment["available"]
    assert "reprocess" in altered_alignment["reason"]
    legacy = replace(run, arrays={}, diagnostics={**run.diagnostics, "active_trial": "E1_1"})
    unavailable = compare_trial(legacy, "E1_1", dataset_fixture())
    assert not unavailable["available"]
    assert "native" in unavailable["reason"]


def test_wrong_imu_source_hash_cannot_bind_to_frozen_alignment():
    wrong = replace(retained_run(), source_hashes={"E1_1": "c" * 64})
    result = compare_trial(wrong, "E1_1", dataset_fixture())
    assert not result["available"]
    assert "source" in result["reason"]


def test_selected_estimator_uses_its_own_native_positions():
    from cervical_imu_lab.services.estimator_branches import pack_estimator_branches

    primary = retained_run()
    different = native_positions()
    different[-1, 0, 0] += 15.
    secondary = replace(primary, parameters={**primary.parameters, "orientation_method": "offline_vqf"},
                        positions=different, arrays={**primary.arrays,
                            "trial_native_positions_mm::E1_1": different})
    packed = pack_estimator_branches("causal_vqf", {"causal_vqf": primary, "offline_vqf": secondary})
    first = compare_trial(packed, "E1_1", dataset_fixture(), branch_id="causal_vqf")
    second = compare_trial(packed, "E1_1", dataset_fixture(), branch_id="offline_vqf")
    assert first["endpoint"]["absolute_difference_deg"] == pytest.approx(0., abs=1e-12)
    assert second["endpoint"]["absolute_difference_deg"] > 1.
    assert first["comparison_sha256"] != second["comparison_sha256"]


def test_registry_roundtrip_retains_revisions_without_calculation(monkeypatch):
    import cervical_imu_lab.video.shared_comparison as calculation
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(), frozen_alignment())
    original = registry.compare(run, "E1_1", run_sha256="r" * 64)
    validate_comparison(original)
    revised = dataset_from_tracking(replace(tracked_evidence(), confidence=np.full((5, 8), .6)),
                                    video_identity())
    registry.bind(run.run_id, "E1_1", revised, frozen_alignment())
    snapshot = json.loads(json.dumps(registry.to_dict(), allow_nan=False))
    assert len(snapshot["runs"][run.run_id]["E1_1"]["revisions"]) == 2

    def no_calculation(*args, **kwargs):
        raise AssertionError("Restoring historical results must not recalculate them")

    monkeypatch.setattr(calculation, "compare_trial", no_calculation)
    reopened = SharedVideoRegistry()
    reopened.restore(snapshot)
    assert reopened.to_dict() == snapshot
    assert original in reopened.comparisons.values()


def test_local_trace_visibility_is_not_a_calculator_input():
    import inspect

    signature = inspect.signature(compare_native_positions)
    view_parameters = {"visible_trials", "visible_sensors", "selected_estimators", "playhead", "zoom"}
    assert not view_parameters.intersection(signature.parameters)
    first = compare()
    # Arbitrary local view state cannot rewrite detached comparison evidence.
    local_view = {"visible_sensors": [], "playhead": 2, "zoom": [0.1, .15]}
    local_view["visible_sensors"] = ["S1"]
    assert compare()["comparison_sha256"] == first["comparison_sha256"]


def test_principal_angular_disagreement_does_not_report_full_turn_boundary_artifact():
    from cervical_imu_lab.video.shared_comparison import compare_endpoint_outcome

    result = compare_endpoint_outcome(179., {"available": True, "video_change_deg": -179.})
    assert result["signed_difference_deg"] == pytest.approx(-2.)
    assert result["absolute_difference_deg"] == pytest.approx(2.)


def test_methods_and_run_entrypoints_produce_identical_numerical_results():
    from types import SimpleNamespace

    from cervical_imu_lab.estimation.comparison_specs import EvidenceSnapshot
    from cervical_imu_lab.estimation.video_reference import compare_methods_native
    from cervical_imu_lab.persistence.hashing import hash_object

    run = retained_run()
    dataset, alignment = dataset_fixture(), frozen_alignment()
    regular = compare_trial(run, "E1_1", dataset, alignment, run_sha256="r" * 64)
    payload = {"schema": "methods_video_reference.v1",
               "parent_run": {"name": run.run_id, "sha256": "r" * 64},
               "trials": {"E1_1": {"dataset": dataset, "alignment": alignment}}}
    snapshot = EvidenceSnapshot("methods:video_reference", json.dumps(payload, allow_nan=False))
    result = compare_methods_native(SimpleNamespace(evidence_snapshots=(snapshot,)), "E1_1",
                                    run.time_s, run.positions, run.diagnostics["sensor_ids"],
                                    hash_object(run.parameters), frame_mode="base_gravity_aligned")
    assert result["angle"] == regular["angle"]
    assert result["spatial"] == regular["spatial"]
    assert result["endpoint"] == regular["endpoint"]


def test_video_and_analysis_quick_views_share_exact_numbers_not_display_recalculation(qtbot):
    from cervical_imu_lab.ui.shared_video_views import GRAPH_TITLES, SharedVideoPlots

    video, analysis = SharedVideoPlots(), SharedVideoPlots()
    qtbot.addWidget(video)
    qtbot.addWidget(analysis)
    dataset, record = dataset_fixture(), compare()
    video.set_measurements(dataset, [record])
    analysis.set_measurements(dataset, [record])
    assert tuple(video.tabs.tabText(i) for i in range(video.tabs.count())) == GRAPH_TITLES
    assert video.tabs.count() == 4
    assert video.records == analysis.records
    for first_plot, second_plot in zip(video._series, analysis._series, strict=True):
        assert len(first_plot) == len(second_plot)
        for first, second in zip(first_plot, second_plot, strict=True):
            np.testing.assert_array_equal(first.x, second.x)
            np.testing.assert_array_equal(first.y, second.y)
    before = deepcopy(video.records)
    video.set_playhead(.2)
    video.plots[1].set_cursor(.1)
    video.tabs.setCurrentIndex(2)
    assert video.records == before
    assert analysis.records == before


def test_shared_publication_restores_exact_figure_without_recalculating(qtbot, monkeypatch):
    import cervical_imu_lab.video.shared_comparison as calculation
    from cervical_imu_lab.ui.shared_video_views import SharedVideoPlots, SharedVideoPublicationPanel

    origin = SharedVideoPlots()
    publication = SharedVideoPublicationPanel()
    qtbot.addWidget(origin)
    qtbot.addWidget(publication)
    origin.set_measurements(dataset_fixture(), [compare()])
    origin.tabs.setCurrentIndex(1)
    specification = json.loads(json.dumps(origin.specification(), allow_nan=False))

    def no_calculation(*args, **kwargs):
        raise AssertionError("Publication must consume the prepared numerical record")

    monkeypatch.setattr(calculation, "compare_trial", no_calculation)
    monkeypatch.setattr(calculation, "compare_native_positions", no_calculation)
    publication.set_specification(specification)
    assert publication.specification == specification
    assert publication.plots.records == origin.records
    assert publication.plots.tabs.currentIndex() == 1
    figure = publication.plots.render_figure()
    assert len(figure.axes[0].lines) == len(origin._series[1])
    for line, series in zip(figure.axes[0].lines, origin._series[1], strict=True):
        np.testing.assert_array_equal(line.get_xdata(), series.x)
        np.testing.assert_array_equal(line.get_ydata(), series.y)
    publication.invalidate()
    assert not publication.export_button.isEnabled()
    assert publication.specification == specification


def test_registry_metric_revision_never_reuses_old_calculation(monkeypatch):
    import cervical_imu_lab.video.shared_comparison as calculation
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(), frozen_alignment())
    original = registry.compare(run, "E1_1", run_sha256="r" * 64)
    monkeypatch.setitem(calculation.METRIC, "id", "endpoint_link_external_angle_change_future_test")
    revised = registry.compare(run, "E1_1", run_sha256="r" * 64)
    assert revised["comparison_sha256"] != original["comparison_sha256"]
    assert original in registry.comparisons.values()
    assert revised in registry.comparisons.values()


def test_registry_rejects_cross_video_binding_before_activation():
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    registry = SharedVideoRegistry()
    video = {**video_identity(), "sha256": "c" * 64}
    mismatched = capture_alignment("E1_1", [2., 2.1, 2.2], "a" * 64, .1, video)
    with pytest.raises(ValueError, match="source|video"):
        registry.bind("RUN-test", "E1_1", dataset_fixture(), mismatched)
    assert not registry.runs


def test_registry_restore_rejects_self_hashed_comparison_with_unrelated_alignment():
    from cervical_imu_lab.persistence.hashing import hash_object
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry, identity

    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(), frozen_alignment())
    registry.compare(run, "E1_1", run_sha256="r" * 64)
    snapshot = registry.to_dict()
    comparison = next(iter(snapshot["comparisons"].values()))
    comparison["binding"]["alignment_sha256"] = "e" * 64
    comparison["comparison_sha256"] = hash_object({
        key: value for key, value in comparison.items() if key != "comparison_sha256"})
    snapshot["sha256"] = identity({key: value for key, value in snapshot.items() if key != "sha256"})
    reopened = SharedVideoRegistry()
    with pytest.raises(ValueError, match="alignment"):
        reopened.restore(snapshot)
    assert not reopened.runs  # Validation is transactional, not a partial restore.


def test_registry_retains_historical_figure_but_rejects_broken_comparison_references():
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry, identity

    registry = SharedVideoRegistry()
    run = retained_run()
    dataset = dataset_fixture()
    registry.bind(run.run_id, "E1_1", dataset, frozen_alignment())
    record = registry.compare(run, "E1_1", run_sha256="r" * 64)
    figure = {"schema": "cervical_imu_lab.shared_video_figure.v1", "figure_index": 1,
              "dataset": dataset, "comparisons": [record],
              "comparison_identities": [record["comparison_sha256"]], "playhead_video_time_s": None,
              "export_tier": "diagnostic_video_measurement_not_ground_truth"}
    signature = identity(figure)
    registry.figures[signature] = {**figure, "specification_sha256": signature}
    registry.active_figure = signature
    snapshot = registry.to_dict()
    restored = SharedVideoRegistry()
    restored.restore(snapshot)
    assert restored.figures == registry.figures
    assert restored.active_figure == signature
    revised = deepcopy(figure)
    revised["comparison_identities"] = ["e" * 64]
    signature = identity(revised)
    snapshot["figures"] = {signature: {**revised, "specification_sha256": signature}}
    snapshot["sha256"] = identity({key: value for key, value in snapshot.items() if key != "sha256"})
    with pytest.raises(ValueError, match="comparison identities"):
        SharedVideoRegistry().restore(snapshot)


def test_registered_dataset_batch_binding_owns_copy_and_validates_payload_once(monkeypatch):
    import cervical_imu_lab.video.measurement_dataset as measurements
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    registry = SharedVideoRegistry()
    dataset = dataset_fixture()
    original_validate = measurements.validate_dataset
    calls = []

    def validate(value):
        calls.append(value["dataset_sha256"])
        return original_validate(value)

    monkeypatch.setattr(measurements, "validate_dataset", validate)
    dataset_id = registry.register_dataset(dataset)
    dataset["tracking"]["confidence"][0][0] = .1  # Caller changes cannot rewrite the owned copy.
    for trial in ("E1_1", "E1_2", "E1_3"):
        registry.bind_registered("RUN-test", trial, dataset_id, frozen_alignment(trial=trial))
    assert len(calls) == 1
    assert registry.resolve("RUN-test", "E1_1")["dataset"]["tracking"]["confidence"][0][0] == .8
    with pytest.raises(ValueError, match="digest"):
        registry.bind("RUN-test", "E1_1", dataset, frozen_alignment())
    assert len(calls) == 2  # Public entry does not bypass fresh-payload validation.


def test_registry_restore_does_not_trigger_live_view_calculation_callbacks():
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    registry = SharedVideoRegistry()

    def forbidden_refresh():
        raise AssertionError("Historical restore must not implicitly start a live view calculation")

    registry.subscribe(forbidden_refresh)
    registry.restore(SharedVideoRegistry().to_dict())
    assert registry.revision == 1


def test_video_controller_does_not_overlay_saved_measurements_on_another_video():
    from types import SimpleNamespace

    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
    from cervical_imu_lab.ui.shared_video_controller import refresh_shared_measurements

    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(), frozen_alignment())
    original = registry.compare(run, "E1_1", branch_id="causal_vqf", run_sha256="r" * 64)
    seen = {}

    def display(dataset, records, *, reason):
        seen.update(dataset=dataset, records=records, reason=reason)

    tab = SimpleNamespace(
        shared_video_registry=registry,
        _tracking_result=replace(tracked_evidence(), metadata={"source_video_sha256": "c" * 64}),
        _imu_run=run, _video_sha256="c" * 64, _video_path="another-video.MOV",
        _timestamps=tracked_evidence().timestamps_s, _frame_index=1, _imu_identity="r" * 64,
        trial_combo=SimpleNamespace(currentData=lambda: "E1_1"),
        _imu_branches={"causal_vqf": run},
        imu_estimator_selector=SimpleNamespace(checked_data=lambda: ("causal_vqf",)),
        shared_plots=SimpleNamespace(set_measurements=display, set_playhead=lambda _: None),
    )
    refresh_shared_measurements(tab)
    assert not tab._shared_comparison_records
    assert not seen["records"]
    assert "another video" in seen["reason"]
    assert seen["dataset"]["video_identity"]["sha256"] == "c" * 64
    assert original in registry.comparisons.values()  # Old evidence is preserved, not relabelled.


def test_registry_cached_only_restore_selection_never_calculates_missing_branch(monkeypatch):
    import cervical_imu_lab.video.shared_comparison as calculation
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(), frozen_alignment())
    original = registry.compare(run, "E1_1", branch_id="causal_vqf", run_sha256="r" * 64)

    def no_calculation(*args, **kwargs):
        raise AssertionError("Cached-only selection must not calculate a missing result")

    monkeypatch.setattr(calculation, "compare_trial", no_calculation)
    cached = registry.compare(run, "E1_1", branch_id="causal_vqf", run_sha256="r" * 64,
                              allow_calculation=False)
    assert cached == original
    with pytest.raises(ValueError, match="No saved shared comparison"):
        registry.compare(run, "E1_1", branch_id="offline_vqf", run_sha256="r" * 64,
                         allow_calculation=False)


def test_registered_cohort_batch_notifies_subscribers_once():
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    registry = SharedVideoRegistry()
    dataset_id = registry.register_dataset(dataset_fixture())
    notifications = []
    registry.subscribe(lambda: notifications.append(registry.revision))
    changed = False
    for trial in ("E1_1", "E1_2", "E1_3"):
        changed |= registry.bind_registered("RUN-test", trial, dataset_id,
                                            frozen_alignment(trial=trial), notify=False)
    assert not notifications and registry.revision == 0
    if changed:
        registry.notify_changed()
    assert notifications == [1]
    assert len(registry.runs["RUN-test"]) == 3


def test_registry_restore_rejects_valid_record_under_another_selection_cache_key():
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry, identity

    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(), frozen_alignment())
    result = registry.compare(run, "E1_1", run_sha256="r" * 64)
    snapshot = registry.to_dict()
    snapshot["comparisons"] = {"e" * 64: result}
    snapshot["sha256"] = identity({key: value for key, value in snapshot.items() if key != "sha256"})
    with pytest.raises(ValueError, match="cache identity"):
        SharedVideoRegistry().restore(snapshot)
