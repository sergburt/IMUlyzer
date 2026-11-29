"""CPU-only contracts for sparse, canonical endpoint handoff identities."""

from __future__ import annotations

import numpy as np
import pytest

from cervical_imu_lab.video.backends._spatialtracker_endpoint_probe import (
    restore_active_identity,
    validate_inputs,
)
from cervical_imu_lab.video.backends._spatialtracker_identity import scatter_endpoint_array


def _inputs(*, sparse=True):
    points = np.column_stack((np.arange(16) + 0.25, np.arange(16) + 0.75))
    mask = np.ones(16, dtype=bool)
    if sparse:
        mask[:] = False
        mask[[1, 7, 15]] = True
        points[~mask] = np.nan
    return dict(
        frames_rgb=np.zeros((3, 32, 48, 3), dtype=np.uint8),
        query_points_xy=points,
        frame_indices=np.arange(212, 215, dtype=np.int64),
        timestamps_s=np.arange(212, 215, dtype=np.float64) / 30,
        active_endpoint_mask=mask,
    )


def _identity(accepted=(0, 2), count=3):
    accepted = np.asarray(accepted, dtype=np.int64)
    return dict(
        accepted_endpoint_indices=accepted,
        rejected_endpoints=~np.isin(np.arange(count), accepted),
        selection_scores=np.linspace(0.1, 0.9, count),
        sampled_queries_internal_txy=np.column_stack(
            (np.zeros(count), np.arange(count) + 0.25, np.arange(count) + 0.75)
        ),
        preflight_completed=True,
        tracking_executed=False,
    )


def test_sparse_validation_preserves_all_inputs_and_copies_active_mask():
    payload = _inputs()
    before = {key: value.copy() for key, value in payload.items()}
    result = validate_inputs(**payload)
    for key, value in before.items():
        np.testing.assert_array_equal(payload[key], value)
        np.testing.assert_array_equal(result[key], value)
    result["active_endpoint_mask"][:] = False
    np.testing.assert_array_equal(payload["active_endpoint_mask"], before["active_endpoint_mask"])


def test_full_sixteen_legacy_input_matches_explicit_mask():
    payload = _inputs(sparse=False)
    explicit = validate_inputs(**payload)
    payload.pop("active_endpoint_mask")
    legacy = validate_inputs(**payload)
    for key in explicit:
        np.testing.assert_array_equal(legacy[key], explicit[key])


@pytest.mark.parametrize("mask", [
    np.zeros(16, dtype=bool), np.ones(15, dtype=bool),
    np.ones((16, 1), dtype=bool), np.ones(16, dtype=np.int64),
])
def test_invalid_active_masks_fail_closed(mask):
    payload = _inputs()
    payload["active_endpoint_mask"] = mask
    with pytest.raises(ValueError, match="active endpoint mask"):
        validate_inputs(**payload)


@pytest.mark.parametrize("endpoint,xy", [
    (1, [np.nan, 1]), (7, [1, np.inf]),
    (0, [0, 0]), (0, [np.nan, 0]), (0, [np.inf, np.inf]),
])
def test_active_nonfinite_or_inactive_nonmissing_queries_rejected(endpoint, xy):
    payload = _inputs()
    payload["query_points_xy"][endpoint] = xy
    with pytest.raises(ValueError, match="inactive points must remain NaN"):
        validate_inputs(**payload)


@pytest.mark.parametrize("xy", [[-0.01, 0], [48, 0], [0, 32]])
def test_active_out_of_frame_queries_rejected(xy):
    payload = _inputs()
    payload["query_points_xy"][1] = xy
    with pytest.raises(ValueError, match="within source pixel centres"):
        validate_inputs(**payload)


def test_boundary_pixel_centres_are_preserved_without_clipping():
    payload = _inputs()
    payload["query_points_xy"][[1, 7]] = [[0, 0], [47, 31]]
    result = validate_inputs(**payload)
    np.testing.assert_array_equal(result["query_points_xy"][[1, 7]], [[0, 0], [47, 31]])


def test_restore_sparse_local_ids_then_scatter_to_correct_global_slots():
    identity = _identity()
    before = {key: value.copy() if isinstance(value, np.ndarray) else value
              for key, value in identity.items()}
    active = np.asarray([1, 7, 15], dtype=np.int64)
    restored = restore_active_identity(identity, active)
    np.testing.assert_array_equal(restored["accepted_endpoint_indices"], [1, 15])
    np.testing.assert_array_equal(np.flatnonzero(restored["active_endpoint_mask"]), active)
    np.testing.assert_array_equal(np.flatnonzero(~restored["rejected_endpoints"]), [1, 15])
    np.testing.assert_array_equal(restored["selection_scores"][active], identity["selection_scores"])
    np.testing.assert_array_equal(restored["sampled_queries_internal_txy"][active],
                                  identity["sampled_queries_internal_txy"])
    assert np.isnan(restored["selection_scores"][~restored["active_endpoint_mask"]]).all()
    assert np.isnan(restored["sampled_queries_internal_txy"][~restored["active_endpoint_mask"]]).all()
    values = np.arange(18, dtype=np.float64).reshape(3, 2, 3)
    scattered = scatter_endpoint_array(values, restored["accepted_endpoint_indices"])
    np.testing.assert_array_equal(scattered[:, [1, 15]], values)
    assert np.isnan(scattered[:, restored["rejected_endpoints"]]).all()
    for key, value in before.items():
        np.testing.assert_array_equal(identity[key], value)


def test_zero_accepted_preserves_active_evidence_but_all_global_slots_missing():
    restored = restore_active_identity(_identity(accepted=()), np.asarray([1, 7, 15], dtype=np.int64))
    assert restored["accepted_endpoint_indices"].dtype == np.int64
    assert restored["accepted_endpoint_indices"].size == 0
    assert restored["rejected_endpoints"].all()
    assert restored["active_endpoint_mask"].sum() == 3
    output = scatter_endpoint_array(np.empty((3, 0, 2)), restored["accepted_endpoint_indices"])
    assert output.shape == (3, 16, 2)
    assert np.isnan(output).all()


def test_full_identity_restoration_is_unchanged():
    identity = _identity(accepted=tuple(range(16)), count=16)
    restored = restore_active_identity(identity, np.arange(16, dtype=np.int64))
    for key in identity:
        np.testing.assert_array_equal(restored[key], identity[key])


@pytest.mark.parametrize("active", [
    np.asarray([7, 1, 15], dtype=np.int64), np.asarray([1, 1, 15], dtype=np.int64),
    np.asarray([-1, 7, 15], dtype=np.int64), np.asarray([1, 7, 16], dtype=np.int64),
    np.asarray([1, 7, 15], dtype=np.float64), np.asarray([], dtype=np.int64),
])
def test_restore_rejects_invalid_global_id_mapping(active):
    with pytest.raises(ValueError, match="strictly ordered original IDs"):
        restore_active_identity(_identity(), active)


@pytest.mark.parametrize("accepted", [[2, 0], [0, 0], [-1], [3]])
def test_restore_rejects_invalid_local_accepted_ids(accepted):
    with pytest.raises(ValueError, match="local accepted endpoint"):
        restore_active_identity(_identity(accepted), np.asarray([1, 7, 15], dtype=np.int64))


@pytest.mark.parametrize("field,value", [
    ("selection_scores", np.zeros(16)),
    ("sampled_queries_internal_txy", np.zeros((16, 3))),
])
def test_restore_rejects_preflight_subset_shape_mismatch(field, value):
    identity = _identity()
    identity[field] = value
    with pytest.raises(ValueError, match="preflight shape mismatch"):
        restore_active_identity(identity, np.asarray([1, 7, 15], dtype=np.int64))
