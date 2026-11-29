"""Video local ICC uses observed node geometry, not global angle/holder pose."""

from copy import deepcopy
from dataclasses import replace
from threading import Event

import numpy as np
import pytest
from test_paired_video_boxplots import inputs

from cervical_imu_lab.services.analysis_comparison_data import validate_profiles
from cervical_imu_lab.services.analysis_repeatability_data import video_icc
from cervical_imu_lab.services.icc_statistics import icc_absolute_agreement_single
from cervical_imu_lab.services.paired_video_boxplots import build_video_payload
from cervical_imu_lab.services.video_local_tangents import METHOD, endpoint_tangent_change


def chain(angle):
    theta = np.deg2rad(angle)
    return np.arange(8)[:, None] * np.array([np.cos(theta), np.sin(theta)])


@pytest.mark.parametrize("start,end,expected", [(0, 30, 30), (30, 0, -30), (179, -179, 2)])
def test_chronological_signed_change_and_angle_wrap(start, end, expected):
    points = np.stack([chain(start), chain(end)])
    before = points.copy()
    np.testing.assert_allclose(endpoint_tangent_change(points), expected)
    np.testing.assert_allclose(endpoint_tangent_change(points * 7 + [100, -200]), expected)
    np.testing.assert_array_equal(points, before)


def test_local_stencil_not_global_rotation_and_missing_not_filled():
    start = np.column_stack([np.zeros(8), np.arange(8)])
    end = start.copy()
    end[:, 0] = np.arange(8) ** 2 / 20
    points = np.stack([start, end])
    got = endpoint_tangent_change(points)
    expected = [np.degrees(np.arctan2(1, 0.05)) - 90]
    expected += [np.degrees(np.arctan2(2, i / 5)) - 90 for i in range(1, 7)]
    expected += [np.degrees(np.arctan2(1, 0.65)) - 90]
    np.testing.assert_allclose(got, expected)
    points[1, 3] = np.nan
    bad = endpoint_tangent_change(points)
    assert np.isnan(bad[2:5]).all()
    np.testing.assert_allclose(bad[[0, 1, 5, 6, 7]], got[[0, 1, 5, 6, 7]])
    assert np.isnan(endpoint_tangent_change(np.zeros((2, 8, 2)))).all()
    assert np.isnan(endpoint_tangent_change(np.stack([chain(0), chain(180)]))).all()
    assert np.isnan(endpoint_tangent_change(None)).all()


def test_metric_specific_icc_and_incomplete_trial_exclusion():
    names = ["E1_1", "E1_3", "E1_5"]
    profiles = {
        name: {
            "sensor_ids": [f"S{i}" for i in range(8, 0, -1)],
            "video_local_tangent_change_deg": (np.arange(8) * (1 + i / 10)).tolist(),
            "video_local_tangent_method": METHOD,
            "video_ends": np.full((2, 8, 2), np.nan).tolist(),
        }
        for i, name in enumerate(names)
    }
    imu = {
        "trial_ids": names,
        "series": "E1",
        "movement": "flexion",
        "unit": "deg",
        "target_sensor_ids": [f"S{i}" for i in range(7, 0, -1)],
        "metric": "endpoint_local_tangent_change_profile",
    }
    row = video_icc(profiles, [imu])[0]
    expected = np.stack([np.arange(1, 8) * (1 + i / 10) for i in range(3)], axis=1)
    np.testing.assert_allclose(row["values"], expected)
    assert row["computation"]["estimate"] == pytest.approx(icc_absolute_agreement_single(expected).estimate)
    profiles[names[0]]["video_local_tangent_change_deg"][3] = None
    row = video_icc(profiles, [imu])[0]
    assert row["trial_ids"] == names[1:]
    assert row["excluded_trials"][0]["trial_id"] == names[0]
    profiles[names[1]].pop("video_local_tangent_change_deg")
    row = video_icc(profiles, [imu])[0]
    assert row["computation"] is None
    assert all(name in row["unavailable_reason"] for name in ("E1", "flexion", "E1_5"))


def test_payload_contains_frozen_local_geometry_and_validates_method():
    run, analysis, bindings = inputs()
    before = deepcopy(bindings)
    payload = build_video_payload(run, analysis, bindings, Event(), include_profiles=True)
    row = payload["branches"]["primary"]["profiles"]["E1_1"]
    assert row["video_local_tangent_method"] == METHOD
    assert np.isfinite(row["video_local_tangent_change_deg"]).all()
    validate_profiles(payload, analysis)
    assert bindings == before
    row["video_local_tangent_method"] = "holder_orientation"
    with pytest.raises(ValueError, match="local-tangent"):
        validate_profiles(payload, analysis)


def test_local_angles_do_not_require_verified_metric_scale():
    from cervical_imu_lab.persistence.hashing import hash_object
    from cervical_imu_lab.services.paired_video_boxplots import binding_identity

    run, analysis, bindings = inputs()
    dataset = bindings["E1_1"]["dataset"]
    dataset["initial_geometry"]["metadata"]["profile"]["dimensions_verified"] = False
    dataset["dataset_sha256"] = hash_object({k: v for k, v in dataset.items() if k != "dataset_sha256"})
    analysis = replace(analysis, video_sources_sha256=binding_identity(bindings))
    payload = build_video_payload(run, analysis, bindings, Event(), include_profiles=True)
    row = payload["branches"]["primary"]["profiles"]["E1_1"]
    assert np.isfinite(row["video_local_tangent_change_deg"]).all()
    assert np.isnan(np.asarray(row["video_ends"], float)).all()
