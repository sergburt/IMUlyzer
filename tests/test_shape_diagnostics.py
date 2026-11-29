"""Controlled shape ablations preserve sources, geometry, missingness and history."""

from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from test_publications2_core import dataset_fixture, saved_run

from cervical_imu_lab.estimation.curve import (
    _integrate_change_spline,
    _integrate_segments,
    _robust_smooth_tangent,
    integrate_holder_changes,
)
from scripts.shape_diagnostics import (
    LABELS,
    _continuous_change,
    compare_shapes,
    controlled_paths,
    generate_shape_diagnostics,
    load_diagnostics,
    save_diagnostics,
    shape_quantities,
    validate_diagnostics,
    validate_history,
)


def reference():
    angles = np.linspace(0.3, 1.2, 7)
    links = 15 * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    return np.concatenate([np.zeros((1, 2)), np.cumsum(links, axis=0)])


@pytest.mark.parametrize("smoothing,huber", [(0.0, 3.0), (0.2, 3.0), (1.0, 1.5)])
def test_shared_kernel_matches_original_processing_loop(smoothing, huber):
    p = reference()
    change = np.random.default_rng(743).normal(0, 0.3, (11, 8))
    links = np.linalg.norm(np.diff(p, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(links)]
    segment = np.unwrap(np.arctan2(np.diff(p[:, 1]), np.diff(p[:, 0])))
    discrete = _integrate_segments(links, segment + 0.5 * (change[:, :-1] + change[:, 1:]))
    smooth = np.array([_robust_smooth_tangent(row, smoothing, np.deg2rad(huber)) for row in change])
    robust = np.array([_integrate_change_spline(arc, segment, row) for row in smooth])
    actual = integrate_holder_changes(p, change, smoothing=smoothing, huber_deg=huber)
    for a, b in zip(actual, (discrete, robust, smooth), strict=True):
        np.testing.assert_array_equal(a, b)


def test_rigid_rotation_does_not_change_local_bend_but_differential_motion_does():
    p = reference()
    common = np.repeat(np.linspace(0, 0.8, 5)[:, None], 8, axis=1)
    discrete, robust, _ = integrate_holder_changes(p, common)
    q = shape_quantities(discrete)
    np.testing.assert_allclose(q["local_turn_deg"], np.repeat(q["local_turn_deg"][:1], 5, axis=0), atol=1e-12)
    np.testing.assert_allclose(
        q["global_chord_angle_deg"] - q["global_chord_angle_deg"][0], np.rad2deg(common[:, 0]), atol=1e-12
    )
    differential = common + np.linspace(0, -0.5, 8)[None] * np.linspace(0, 1, 5)[:, None]
    bent = integrate_holder_changes(p, differential)[0]
    assert abs(np.diff(shape_quantities(bent)["net_bend_deg"])[-1]) > 5
    body = integrate_holder_changes(p, differential - differential[:, :1])[0]
    np.testing.assert_allclose(
        shape_quantities(body)["local_turn_deg"], shape_quantities(bent)["local_turn_deg"], atol=1e-12
    )


def test_ablation_fixed_lengths_isolates_spacing_and_preserves_saved_a():
    p = reference()
    video = p[None] * np.array([1.0, 1.1, 1.2])[:, None, None]
    a = np.repeat(p[None], 3, axis=0)
    before = a.copy()
    paths = controlled_paths(p, a, a, video, np.zeros((3, 8)), smoothing=0.2, huber_deg=3)
    np.testing.assert_array_equal(paths["A_robust"], before)
    np.testing.assert_array_equal(a, before)
    np.testing.assert_allclose(paths["C"], a, atol=1e-12)
    q, metrics, mask = compare_shapes(paths)
    assert mask.all()
    assert metrics["C"]["position_rmse_mm"] > 0
    assert metrics["C"]["local_turn_rmse_deg"] < 1e-10
    assert q["D"]["chain_length_mm"][-1] > q["C"]["chain_length_mm"][-1]


def test_missing_samples_degenerate_links_and_cancellation_are_not_zero():
    p = reference()
    angles = np.zeros((3, 8))
    angles[1, 3] = np.nan
    a, b, _ = integrate_holder_changes(p, angles)
    assert np.isnan(a[1]).all() and np.isnan(b[1]).all()
    paths = {key: a.copy() for key in LABELS}
    paths["D"][2, 2] = paths["D"][2, 1]
    _, metrics, common = compare_shapes(paths)
    assert common.tolist() == [True, False, False]
    assert all(m["paired_frames"] == 1 for m in metrics.values())
    angle = np.array([[3.0], [-3.0], [np.nan], [-2.8]])
    change = _continuous_change(angle, np.array([3.0]), np.arange(4), 0.0)
    assert change[1, 0] == pytest.approx(2 * np.pi - 6)
    assert np.isnan(change[2:]).all()
    event = Event()
    event.set()
    with pytest.raises(CancelledError):
        controlled_paths(p, a, a, a, angles, smoothing=0.2, huber_deg=3, cancel=event)


def diagnostic_run():
    run = saved_run()
    return replace(
        run,
        parameters={
            **run.parameters,
            "curve_reference_sample": "start",
            "spatial_smoothness": 0.7,
            "robust_huber_deg": 1.5,
        },
        arrays={
            **run.arrays,
            "trial_native_baseline_positions_mm::E1_1": run.arrays["trial_native_positions_mm::E1_1"].copy(),
        },
    )


def generated(*, missing=False):
    run = diagnostic_run()
    binding = {
        "dataset": dataset_fixture(missing=missing),
        "alignment": run.context["trial_video_alignments"]["E1_1"],
    }
    return generate_shape_diagnostics(run, {"E1_1": binding}, ("E1_1",), None, Event())


def test_real_source_adapter_and_artifact_roundtrip(tmp_path):
    result = generated(missing=True)
    row = result["trials"]["E1_1"]
    assert row["status"] == "Partial", row
    assert row["common_valid"].tolist() == [True, False, False]
    assert result["provenance"]["configuration"]["spatial_smoothness"] == 0.7
    assert row["provenance"]["dataset_sha256"] == dataset_fixture(missing=True)["dataset_sha256"]
    save_diagnostics(result, tmp_path / "diagnostics.zip")
    restored = load_diagnostics(tmp_path / "diagnostics.zip")
    for key in LABELS:
        np.testing.assert_array_equal(row["paths"][key], restored["trials"]["E1_1"]["paths"][key])
    assert restored["provenance"] == result["provenance"]
    validate_history({"schema": 1, "results": [result, restored], "selected": 0})
    bad = deepcopy(result)
    bad["trials"]["E1_1"]["quantities"]["D"]["net_bend_deg"][0] += 2
    with pytest.raises(ValueError, match="Inconsistent"):
        validate_diagnostics(bad)


def test_missing_binding_and_wrong_timing_are_explicit_not_latest_fallback():
    run = diagnostic_run()
    result = generate_shape_diagnostics(run, {}, ("E1_1",), None, Event())
    assert result["trials"]["E1_1"]["status"] == "Unavailable"
    assert "binding" in result["trials"]["E1_1"]["reason"]
    alignment = deepcopy(run.context["trial_video_alignments"]["E1_1"])
    alignment["segment_start_s"] += 0.01
    result = generate_shape_diagnostics(
        run, {"E1_1": {"dataset": dataset_fixture(), "alignment": alignment}}, ("E1_1",), None, Event()
    )
    assert "timing differs" in result["trials"]["E1_1"]["reason"]


def test_generation_preserves_input_run_and_binding():
    run = diagnostic_run()
    binding = {"dataset": dataset_fixture(), "alignment": run.context["trial_video_alignments"]["E1_1"]}
    before = deepcopy(binding)
    arrays = {key: value.copy() for key, value in run.arrays.items()}
    result = generate_shape_diagnostics(run, {"E1_1": binding}, ("E1_1",), None, Event())
    assert result["trials"]["E1_1"]["status"] == "Completed", result
    assert before == binding
    for key in arrays:
        np.testing.assert_array_equal(run.arrays[key], arrays[key])


def test_reflection_and_frame_rotation_are_consistent_in_both_models():
    p = reference()
    changes = np.arange(8)[None] * np.linspace(0.0, 0.09, 5)[:, None]
    gravity = integrate_holder_changes(p, changes)
    reflected = integrate_holder_changes(p * [1, -1], -changes)
    common = np.linspace(0.0, 0.5, 5)[:, None]
    rotated = integrate_holder_changes(p, changes + common)
    for original, mirror, rotation in zip(gravity[:2], reflected[:2], rotated[:2], strict=True):
        np.testing.assert_allclose(mirror, original * [1, -1], atol=1e-10)
        np.testing.assert_allclose(
            shape_quantities(original)["local_turn_deg"],
            shape_quantities(rotation)["local_turn_deg"],
            atol=1e-10,
        )


def test_saved_tangent_plot_obeys_full_chain_validity_mask():
    run = diagnostic_run()
    valid = np.ones((3, 8), bool)
    valid[1, 2] = False
    run = replace(
        run,
        arrays={
            **run.arrays,
            "trial_native_orientation_valid::E1_1": valid,
            "trial_native_tangent_change_deg::E1_1": np.zeros((3, 8)),
        },
    )
    result = generate_shape_diagnostics(
        run,
        {"E1_1": {"dataset": dataset_fixture(), "alignment": run.context["trial_video_alignments"]["E1_1"]}},
        ("E1_1",),
        None,
        Event(),
    )
    row = result["trials"]["E1_1"]
    assert np.isnan(row["imu_tangent_change_deg"][1]).all()
    assert row["common_valid"].tolist() == [True, False, True]
