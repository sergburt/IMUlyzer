from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from cervical_imu_lab.video.synthetic_validation import (
    SyntheticConditionKind,
    SyntheticConditionWindow,
    SyntheticMotionKeyframe,
    SyntheticValidationConfig,
    SyntheticVisibility,
    generate_synthetic_validation_sequence,
)


def _canonical_sha(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_synthetic_sequence_is_deterministic_immutable_and_pts_exact() -> None:
    config = SyntheticValidationConfig(
        width_px=320,
        height_px=320,
        frame_count=7,
        sensor_ids=("S1", "S2", "S8"),
        motion_keyframes=(
            SyntheticMotionKeyframe(0),
            SyntheticMotionKeyframe(6, (12.0, -5.0), rotation_deg=18.0, scale=1.15),
        ),
    )
    first = generate_synthetic_validation_sequence(config)
    second = generate_synthetic_validation_sequence(config)

    assert np.array_equal(first.frames_rgb, second.frames_rgb)
    assert first.manifest == second.manifest
    assert first.manifest.source_sha256 == hashlib.sha256(first.frames_rgb.tobytes()).hexdigest()
    assert first.manifest.manifest_sha256 == _canonical_sha(
        first.manifest.canonical_payload(include_manifest_hash=False)
    )
    assert first.manifest.frame_indices == tuple(range(7))
    assert first.manifest.pts == tuple(index * 1001 for index in range(7))
    assert first.manifest.presentation_times_s[6] == pytest.approx(6006 / 30_000)
    assert first.frames_rgb.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        first.frames_rgb[0, 0, 0, 0] = 0

    for frame_index in range(7):
        base = first.manifest.record(frame_index, "S8")
        assert base.s8_relative_xy_px == pytest.approx((0.0, 0.0))
        assert base.s8_relative_xy_mm == pytest.approx((0.0, 0.0))
        assert base.source_frame_index == frame_index
        assert base.pts == first.manifest.pts[frame_index]
    start = first.manifest.record(0, "S1")
    stop = first.manifest.record(6, "S1")
    assert stop.midpoint_xy != pytest.approx(start.midpoint_xy)
    base_start = first.manifest.record(0, "S8")
    base_stop = first.manifest.record(6, "S8")
    assert np.asarray(base_stop.midpoint_xy) - np.asarray(base_start.midpoint_xy) == pytest.approx(
        (12.0, -5.0)
    )
    wrapped_rotation = np.arctan2(
        np.sin(stop.angle_rad - start.angle_rad),
        np.cos(stop.angle_rad - start.angle_rad),
    )
    assert np.rad2deg(wrapped_rotation) == pytest.approx(18.0)
    assert stop.transform_scale == pytest.approx(1.15)
    assert stop.local_scale_mm_per_px == pytest.approx(start.local_scale_mm_per_px / 1.15)
    assert first.manifest.independent_ground_truth_scope == "synthetic_fixture_only"

    with pytest.raises(ValueError, match="manifest hash"):
        replace(first.manifest, manifest_sha256="f" * 64)


def test_synthetic_conditions_and_initialization_faults_do_not_rewrite_truth() -> None:
    conditions = (
        SyntheticConditionWindow(
            SyntheticConditionKind.ENDPOINT_ORDER_ERROR,
            0,
            0,
            ("S1",),
        ),
        SyntheticConditionWindow(SyntheticConditionKind.FACING_SIGN_ERROR, 0, 0, ("S1",)),
        SyntheticConditionWindow(
            SyntheticConditionKind.PARTIAL_OCCLUSION,
            2,
            3,
            ("S1",),
            0.5,
        ),
        SyntheticConditionWindow(SyntheticConditionKind.FULL_OCCLUSION, 4, 4, ("S2",)),
        SyntheticConditionWindow(SyntheticConditionKind.GAP, 5, 5, ("S1",)),
        SyntheticConditionWindow(
            SyntheticConditionKind.CROSSING,
            2,
            6,
            ("S1", "S2"),
            1.0,
        ),
        SyntheticConditionWindow(SyntheticConditionKind.IDENTITY_AMBIGUITY, 7, 7, ("S2",)),
        SyntheticConditionWindow(SyntheticConditionKind.MOTION_BLUR, 1, 8, magnitude=2.0),
        SyntheticConditionWindow(SyntheticConditionKind.GAUSSIAN_NOISE, 1, 8, magnitude=3.0),
        SyntheticConditionWindow(SyntheticConditionKind.HDR_TONE_TRANSFORM, 1, 8, magnitude=0.5),
    )
    config = SyntheticValidationConfig(
        width_px=320,
        height_px=320,
        frame_count=9,
        sensor_ids=("S1", "S2", "S8"),
        conditions=conditions,
    )
    sequence = generate_synthetic_validation_sequence(config)

    assert sequence.manifest.record(2, "S1").visibility is SyntheticVisibility.PARTIALLY_OCCLUDED
    assert sequence.manifest.record(4, "S2").visibility is SyntheticVisibility.FULLY_OCCLUDED
    assert sequence.manifest.record(5, "S1").visibility is SyntheticVisibility.FULLY_OCCLUDED
    assert sequence.manifest.record(4, "S1").identity_ambiguous is True
    assert sequence.manifest.record(7, "S2").identity_ambiguous is True
    assert sequence.manifest.record(0, "S1").visibility is SyntheticVisibility.VISIBLE

    truth = sequence.manifest.record(0, "S1")
    initial = next(edge for edge in sequence.initialization_edges if edge.sensor_id == "S1")
    assert initial.lower_xy == pytest.approx(truth.ordered_upper_xy)
    assert initial.upper_xy == pytest.approx(truth.ordered_lower_xy)
    assert sequence.declared_facing_sign_by_sensor["S1"] == -config.true_facing_sign
    assert {fault.kind for fault in sequence.initialization_faults} == {
        SyntheticConditionKind.ENDPOINT_ORDER_ERROR,
        SyntheticConditionKind.FACING_SIGN_ERROR,
    }
    assert all(fault.truth_preserved for fault in sequence.initialization_faults)

    clean = generate_synthetic_validation_sequence(
        replace(config, conditions=tuple(row for row in conditions if row.start_frame == 0))
    )
    assert sequence.manifest.source_sha256 != clean.manifest.source_sha256


def test_synthetic_condition_contract_rejects_ambiguous_configuration() -> None:
    with pytest.raises(ValueError, match="between zero and one"):
        SyntheticConditionWindow(
            SyntheticConditionKind.CROSSING,
            0,
            4,
            ("S1", "S2"),
            1.1,
        )
    with pytest.raises(ValueError, match="frame-wide transform"):
        SyntheticConditionWindow(
            SyntheticConditionKind.GAUSSIAN_NOISE,
            0,
            4,
            ("S1",),
            2.0,
        )
