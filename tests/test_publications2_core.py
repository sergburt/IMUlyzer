"""Shared native-time source and scientific missingness boundaries."""

from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from test_shared_video_measurement_invariants import dataset_fixture as _dataset_fixture
from test_shared_video_measurement_invariants import retained_run

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.services.models import RunMode
from cervical_imu_lab.services.native_comparison.contract import Unavailable
from cervical_imu_lab.services.native_comparison.sources import (
    ORDER,
    _reference_time,
    prepare_bundle,
)


def dataset_fixture(**kwargs):
    dataset = _dataset_fixture(**kwargs)
    dataset["initial_geometry"]["metadata"]["profile"] = {"dimensions_verified": True}
    dataset["dataset_sha256"] = hash_object(
        {key: value for key, value in dataset.items() if key != "dataset_sha256"}
    )
    return dataset


def saved_run():
    source = retained_run()
    return replace(
        source,
        diagnostics={
            **source.diagnostics,
            "per_trial_summary": {
                "E1_1": {
                    "series": "E1",
                    "direction": "extension_to_flexion",
                    "sensor_ids_base_to_tip": list(source.diagnostics["sensor_ids"]),
                }
            },
        },
    )


def test_sources_use_physical_time_and_absolute_angle_not_initial_change():
    bundle = prepare_bundle(saved_run(), [dataset_fixture()], {}, Event())
    trial = bundle.trials[0]
    np.testing.assert_allclose(trial.time_s, [2.0, 2.1, 2.2])
    np.testing.assert_allclose(trial.video_time_s, [0.1, 0.2, 0.3])
    assert trial.sensor_ids == ORDER
    assert trial.imu_angle[0] != 0
    np.testing.assert_allclose(trial.imu_angle, trial.video_angle, atol=1e-10)
    np.testing.assert_allclose(trial.imu, trial.video, atol=1e-10)


def test_mapped_reference_uses_elapsed_not_absolute_imu_clock():
    run = saved_run()
    alignment = run.context["trial_video_alignments"]["E1_1"]
    summary = {"curve_reference_sample": "mapped_time", "curve_reference_time_s": 2.1}
    assert _reference_time(run, summary, alignment) == pytest.approx(0.1)
    with pytest.raises(Unavailable, match="outside"):
        _reference_time(run, {**summary, "curve_reference_time_s": 3.0}, alignment)


@pytest.mark.parametrize("saved, expected", [("E-to-F", "flexion"), ("F-to-E", "extension")])
def test_explicit_saved_direction_aliases(saved, expected):
    run = saved_run()
    summaries = run.diagnostics["per_trial_summary"]
    run = replace(
        run,
        diagnostics={
            **run.diagnostics,
            "per_trial_summary": {"E1_1": {**summaries["E1_1"], "direction": saved}},
        },
    )
    assert prepare_bundle(run, [dataset_fixture()], {}, Event()).trials[0].direction == expected


def test_missing_video_and_orientation_masks_are_not_filled():
    source = saved_run()
    valid = np.ones((3, 8), bool)
    valid[2, 3] = False
    source = replace(source, arrays={**source.arrays, "trial_native_orientation_valid::E1_1": valid})
    trial = prepare_bundle(source, [dataset_fixture(missing=True)], {}, Event()).trials[0]
    assert np.isnan(trial.video_angle[1])
    assert np.isnan(trial.imu[2]).all()
    assert np.isnan(trial.imu_angle[2])


def test_exact_binding_never_substitutes_same_video_other_revision():
    source, dataset = saved_run(), dataset_fixture()
    binding = {"dataset": dataset, "alignment": source.context["trial_video_alignments"]["E1_1"]}
    result = prepare_bundle(
        source, [dataset_fixture(missing=True)], {}, Event(), {"registry_bindings": {"E1_1": binding}}
    )
    assert np.isnan(result.trials[0].video).all()
    assert "not selected" in result.extras["unavailable_trials"][0]["reason"]
    ambiguous = prepare_bundle(source, [dataset, dataset_fixture(missing=True)], {}, Event())
    assert "exactly one" in ambiguous.extras["unavailable_trials"][0]["reason"]
    with pytest.raises(Unavailable, match="committed"):
        prepare_bundle(replace(source, mode=RunMode.PREVIEW), [dataset], {}, Event())


def test_unverified_scale_retains_angles_but_never_claims_metric_positions():
    trial = prepare_bundle(saved_run(), [_dataset_fixture()], {}, Event()).trials[0]
    assert not trial.extras["scale_verified"]
    assert np.isfinite(trial.video_angle).all()
    assert np.isnan(trial.video).all()
    assert np.isfinite(trial.extras["angular_video_positions"]).all()
    assert "dimensions" in trial.extras["missing_reason"]


def test_effective_revision_is_part_of_generation_provenance():
    run = saved_run()
    datasets = [dataset_fixture(), dataset_fixture(missing=True)]
    alignment = run.context["trial_video_alignments"]["E1_1"]
    results = [
        prepare_bundle(
            run,
            datasets,
            {},
            Event(),
            {
                "registry_bindings": {"E1_1": {"dataset": dataset, "alignment": alignment}},
            },
        )
        for dataset in datasets
    ]
    assert results[0].provenance != results[1].provenance
    for result, dataset in zip(results, datasets, strict=True):
        actual = result.provenance["effective_trial_sources"]["E1_1"]
        assert actual["dataset_sha256"] == dataset["dataset_sha256"]
    unavailable = prepare_bundle(
        run,
        datasets,
        {},
        Event(),
        {
            "registry_bindings": {"E1_1": {"unavailable_reason": "inactive mapping"}},
        },
    )
    assert np.isnan(unavailable.trials[0].video).all()
    assert "inactive mapping" in unavailable.trials[0].extras["missing_reason"]


def test_unknown_direction_is_never_guessed_from_trial_id():
    run = saved_run()
    run = replace(run, diagnostics={"sensor_ids": run.diagnostics["sensor_ids"]})
    with pytest.raises(Unavailable, match="unclassified"):
        prepare_bundle(run, [dataset_fixture()], {}, Event())
