from copy import deepcopy

import numpy as np
import pytest
from tracking_revision_fixtures import sample
from test_video_processing_handoff import mapped_tab as mapped_tab  # noqa: F401
from test_video_trial_initialization import rehash

from cervical_imu_lab.ui import video_reference_edge
from cervical_imu_lab.video.measurement_dataset import json_safe
from cervical_imu_lab.video.revision_holder_uncertainty import revision_uncertainty


def complete_sample():
    run, dataset, method = sample()
    profile = dataset["initial_geometry"]["metadata"]["profile"]
    profile.update(
        endpoint_sigma_px_assumed=0.15,
        reference_edge_length_px=40.0,
        common_reference_edge={
            "endpoints_xy": [[20.0, 20.0], [20.0, 60.0]],
            "frame_index": 0,
            "timestamp_s": 0.0,
            "video_sha256": dataset["video_identity"]["sha256"],
        },
    )
    inputs = dataset["tracking"]["metadata"]["tracking_revision"]["inputs"]
    inputs.update(profile=deepcopy(profile), sensor_center_offset_applied=True)
    dataset["tracking"]["profile"]["reference_edge_length_px"] = 40.0
    rehash(dataset)
    return run, dataset, method


@pytest.mark.parametrize("offsets", [True, False])
def test_exact_agreement_with_video_display_and_no_editor_dependency(mapped_tab, offsets):
    tab = mapped_tab
    video_reference_edge.begin(tab)
    video_reference_edge.clicked(tab, (20.0, 20.0))
    video_reference_edge.clicked(tab, (20.0, 60.0))
    tab.edge_height_sigma_mm.setValue(0.1)
    tab.offset_parallel_sigma_mm.setValue(0.2)
    tab.offset_normal_sigma_mm.setValue(0.3)
    tab.geometry_assistance_checkbox.setChecked(offsets)
    expected = deepcopy(tab._displayed_holder_uncertainty)
    dataset = {
        "dataset_sha256": "a" * 64,
        "video_identity": {"sha256": tab._video_sha256, "timestamps_s": tab._timestamps.tolist()},
        "tracking": {
            "sensor_ids": list(tab.holder_profile().sensor_ids),
            "frame_indices": [tab._annotation_frame_index],
            "timestamps_s": [float(tab._timestamps[tab._annotation_frame_index])],
            "metadata": {
                "tracking_revision": {
                    "id": "chosen",
                    "inputs": {
                        "reference_frame": tab._annotation_frame_index,
                        "initial_edges": json_safe(tab.holder_edges()),
                        "profile": tab._profile_payload(),
                        "sensor_center_offset_applied": offsets,
                    },
                }
            },
        },
    }
    frozen = deepcopy(dataset)
    result = revision_uncertainty(dataset)
    assert result["available"], result["reason"]
    assert not result["partial"]
    for key in (
        "covariance_px2",
        "center_rms_nominal_mm",
        "orientation_sigma_deg",
        "scale_sigma_mm_per_px",
        "shared_covariance_px2",
        "local_covariance_px2",
    ):
        np.testing.assert_array_equal(result["result"][key], expected[key])
    tab.offset_normal_sigma_mm.setValue(5)
    assert dataset == frozen
    assert revision_uncertainty(dataset) == result


@pytest.mark.parametrize("field", ["common_reference_edge", "endpoint_sigma_px_assumed", "edge_height_mm"])
def test_missing_input_named_and_not_replaced_from_other_saved_profile(field):
    _, dataset, _ = complete_sample()
    del dataset["tracking"]["metadata"]["tracking_revision"]["inputs"]["profile"][field]
    result = revision_uncertainty(dataset)
    assert not result["available"]
    assert field in result["reason"]
    assert "K7" not in result["reason"]


def test_unknown_sigmas_are_named_partial_budget_not_zero_certainty():
    _, dataset, _ = complete_sample()
    profile = dataset["tracking"]["metadata"]["tracking_revision"]["inputs"]["profile"]
    profile["edge_height_sigma_mm"] = None
    profile["center_offset_parallel_sigma_mm"] = 0.0
    result = revision_uncertainty(dataset)
    assert result["available"] and result["partial"]
    assert "edge_height_sigma_mm (unknown σ; excluded)" in result["reason"]
    assert "center_offset_parallel_sigma_mm (unknown σ; excluded)" in result["reason"]
    assert result["inputs"]["profile"]["edge_height_sigma_mm"] is None


def test_missing_mapped_sensor_stays_missing_despite_valid_tracked_prediction():
    _, dataset, _ = complete_sample()
    inputs = dataset["tracking"]["metadata"]["tracking_revision"]["inputs"]
    inputs["initial_edges"] = inputs["initial_edges"][1:]
    result = revision_uncertainty(dataset)
    assert result["available"] and result["partial"]
    assert result["rows"][0]["center_rms_px"] is None
    assert "mapped edge S1" in result["reason"]


def test_reference_identity_mismatch_and_bad_sigma_are_explicit():
    _, dataset, _ = complete_sample()
    profile = dataset["tracking"]["metadata"]["tracking_revision"]["inputs"]["profile"]
    profile["common_reference_edge"]["video_sha256"] = "e" * 64
    result = revision_uncertainty(dataset)
    assert not result["available"] and "video/frame/timestamp" in result["reason"]
    profile["common_reference_edge"]["video_sha256"] = dataset["video_identity"]["sha256"]
    profile["center_offset_normal_sigma_mm"] = -1
    result = revision_uncertainty(dataset)
    assert not result["available"] and "center_offset_normal_sigma_mm" in result["reason"]




def test_multiple_revisions_calculated_independently():
    run, dataset, method = complete_sample()
    other = deepcopy(dataset)
    record = other["tracking"]["metadata"]["tracking_revision"]
    record["id"] = "another"
    record["inputs"]["profile"]["endpoint_sigma_px_assumed"] = 0.5
    rehash(other)
    sections = [revision_uncertainty(item) for item in (dataset, other)]
    assert sections[0]["inputs_sha256"] != sections[1]["inputs_sha256"]
    assert sections[0]["medians"]["center_rms_px"] < sections[1]["medians"]["center_rms_px"]
