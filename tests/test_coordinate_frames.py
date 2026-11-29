from __future__ import annotations

import numpy as np

from cervical_imu_lab.coordinate_frames import (
    NATIVE_TO_PHYSIOLOGICAL_XY,
    physiological_frame_metadata,
    physiological_positions_xy,
    reflect_signed_planar,
    reflect_xy,
)


def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points[:, :, None] - points[:, None, :], axis=-1)


def test_physiological_transform_anchors_c7_and_makes_cranial_y_positive() -> None:
    reference = np.asarray(
        [[3, 168], [8, 144], [12, 120], [15, 96], [10, 72], [5, 48], [2, 24], [1, 1]],
        dtype=float,
    )
    translated_motion = reference + np.asarray([17.0, -9.0])
    translated_motion[:, 0] += np.linspace(0.0, 12.0, len(reference))
    native = np.stack((reference, translated_motion))

    output = physiological_positions_xy(native, base_sensor_index=0)

    expected_reference = np.asarray(
        [[0, 0], [5, 24], [9, 48], [12, 72], [7, 96], [2, 120], [-1, 144], [-2, 167]],
        dtype=float,
    )
    np.testing.assert_array_equal(output[:, 0], 0.0)
    np.testing.assert_allclose(output[0], expected_reference)
    assert output[0, -1, 1] > 0.0
    assert output[1, -1, 0] > output[0, -1, 0]


def test_translation_and_reflection_preserve_distances_and_displacement_magnitudes() -> None:
    rng = np.random.default_rng(20260824)
    native = rng.normal(size=(5, 8, 2)) * 30.0
    output = physiological_positions_xy(native, base_sensor_index=3)

    np.testing.assert_allclose(_pairwise_distances(output), _pairwise_distances(native), atol=1e-12)
    anchored_native = native - native[:, 3:4]
    native_displacement = np.linalg.norm(anchored_native[-1] - anchored_native[0], axis=1)
    output_displacement = np.linalg.norm(output[-1] - output[0], axis=1)
    np.testing.assert_allclose(output_displacement, native_displacement, atol=1e-12)
    np.testing.assert_allclose(NATIVE_TO_PHYSIOLOGICAL_XY.T @ NATIVE_TO_PHYSIOLOGICAL_XY, np.eye(2))


def test_reflection_transforms_vectors_and_all_signed_planar_quantities() -> None:
    vectors = np.asarray(([2.5, -7.0], [-4.0, 3.0]))
    np.testing.assert_allclose(reflect_xy(vectors), [[2.5, 7.0], [-4.0, -3.0]])

    native_signed = np.asarray([-1.2, 0.0, 3.4])
    np.testing.assert_allclose(reflect_signed_planar(native_signed), [1.2, 0.0, -3.4])


def test_frame_metadata_declares_transform_without_claiming_estimator_change() -> None:
    metadata = physiological_frame_metadata("S8", "native workbook estimator frame")

    assert metadata["origin_sensor_id"] == "S8"
    assert metadata["x_positive"] == "anterior"
    assert metadata["y_positive"] == "cranial/upward"
    assert metadata["native_to_output_matrix_xy"] == [[1.0, 0.0], [0.0, -1.0]]
    assert metadata["estimator_modified"] is False
    assert "counter-clockwise positive" in metadata["signed_angle_convention"]
