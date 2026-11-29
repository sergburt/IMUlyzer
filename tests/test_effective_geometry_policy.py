"""One offset switch across mapping, tracking initialization and validation."""

from copy import deepcopy

import numpy as np
import pytest
from test_revision_holder_uncertainty import complete_sample
from test_shared_video_measurement_invariants import frozen_alignment
from test_video_processing_handoff import mapped_tab  # noqa: F401
from test_video_trial_initialization import rehash

from cervical_imu_lab.services.processing_geometry import restore_geometry
from cervical_imu_lab.services.video_trial_geometry import trial_start_geometry
from cervical_imu_lab.ui.shared_video_controller import geometry_snapshot
from cervical_imu_lab.video.geometry_policy import effective_profile, mapping_matches, revision_uses_offsets
from cervical_imu_lab.video.measurement_dataset import tracking_from_dataset
from cervical_imu_lab.video.revision_holder_uncertainty import revision_uncertainty


def disabled_dataset():
    _, dataset, _ = complete_sample()
    raw = dataset["initial_geometry"]["metadata"]["profile"]
    raw["center_offset_normal_mm"] = 3.0
    inputs = dataset["tracking"]["metadata"]["tracking_revision"]["inputs"]
    inputs["profile"] = deepcopy(raw)
    inputs["sensor_center_offset_applied"] = False
    dataset["tracking"]["profile"] = effective_profile(dataset["tracking"]["profile"], False)
    dataset["scale"]["mm_per_px"] = raw["edge_height_mm"] / 40.0
    return rehash(dataset)


def test_ui_switch_updates_centres_and_snapshot_preserves_measured_offsets(mapped_tab):  # noqa: F811
    tab = mapped_tab
    raw = tab._profile_payload()
    assert raw["center_offset_normal_mm"] != 0
    tab.geometry_assistance_checkbox.setChecked(False)
    for sensor, edge in tab.canvas.annotation_edges().items():
        np.testing.assert_array_equal(tab.canvas._centers[sensor], np.mean(edge, axis=0))
    snapshot = geometry_snapshot(tab)
    assert snapshot["profile"] == raw
    assert snapshot["effective_profile"]["center_offset_normal_mm"] == 0
    assert snapshot["sensor_center_offset_applied"] is False
    assert tab.effective_holder_profile().center_offset_normal_mm == 0
    tab.geometry_assistance_checkbox.setChecked(True)
    assert tab.holder_profile().center_offset_normal_mm == raw["center_offset_normal_mm"]
    assert tab.effective_holder_profile() == tab.holder_profile()


def test_disabled_offsets_agree_uncertainty_and_processing_without_mutating_revision():
    dataset = disabled_dataset()
    before = deepcopy(dataset)
    tracking = tracking_from_dataset(dataset)
    assert tracking.profile.center_offset_normal_mm == 0
    uncertainty = revision_uncertainty(dataset)
    assert uncertainty["available"]
    np.testing.assert_array_equal(uncertainty["result"]["shared_rms_nominal_mm"], np.zeros(8))
    geometry = restore_geometry(trial_start_geometry(dataset, frozen_alignment()))
    metadata = geometry.describe()
    assert metadata["profile"]["center_offset_normal_mm"] == 0
    assert metadata["measured_profile"]["center_offset_normal_mm"] == 3.0
    assert metadata["sensor_center_offset_applied"] is False
    assert dataset == before


def test_disabled_offsets_do_not_hide_missing_observations():
    dataset = disabled_dataset()
    dataset["tracking"]["valid"][0][0] = False
    dataset["tracking"]["observation_source"][0][0] = "missing"
    if dataset["tracking"].get("endpoint_observed") is not None:
        dataset["tracking"]["endpoint_observed"][0][0] = [False, False]
    rehash(dataset)
    tracking = tracking_from_dataset(dataset)
    assert not tracking.valid[0, 0]


def test_enabled_offsets_and_legacy_profiles_keep_prior_calculation():
    _, dataset, _ = complete_sample()
    tracking = tracking_from_dataset(dataset)
    enabled = tracking.profile
    del dataset["tracking"]["metadata"]["tracking_revision"]["inputs"]["sensor_center_offset_applied"]
    rehash(dataset)
    legacy = tracking_from_dataset(dataset).profile
    assert enabled == legacy
    assert not revision_uncertainty(dataset)["available"]  # Do not invent an uncertainty policy.


def test_conflicting_saved_offset_policy_fails_closed():
    metadata = {"tracking_revision": {"inputs": {"sensor_center_offset_applied": False}}}
    with pytest.raises(ValueError, match="Conflicting"):
        revision_uses_offsets(metadata, {"sensor_center_offset_applied": True})
    with pytest.raises(ValueError, match="boolean"):
        effective_profile({}, "false")


def test_legacy_snapshot_compatibility_requires_matching_frozen_offset_policy(mapped_tab):  # noqa: F811
    tab = mapped_tab
    tab.geometry_assistance_checkbox.setChecked(False)
    current = geometry_snapshot(tab)
    old = {k: v for k, v in current.items() if k not in (
        "effective_profile", "sensor_center_offset_applied", "geometry_policy")}
    frozen = deepcopy(old)
    metadata = {"offline_workbench_run": {"sensor_center_offset_applied": False}}
    assert mapping_matches(old, current, metadata)
    assert old == frozen
    assert not mapping_matches(None, current, metadata)
    assert not mapping_matches(old, current, {})
    current["effective_profile"]["center_offset_normal_mm"] = 99
    assert not mapping_matches(old, current, metadata)


def test_disabled_offset_tracking_save_reopen_and_processing_handoff(mapped_tab, qtbot, monkeypatch, tmp_path):  # noqa: F811
    from test_retracked_geometry_handoff import (
        test_completed_tracking_and_reopen_accept_unchanged_geometry as run_handoff,
    )

    mapped_tab.geometry_assistance_checkbox.setChecked(False)
    run_handoff(mapped_tab, qtbot, monkeypatch, tmp_path)
