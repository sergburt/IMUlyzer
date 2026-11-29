"""Identity policy tests: pure NumPy fakes, no models, network, GPU or UI."""

from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.video.backends import _spatialtracker_identity as identity
from cervical_imu_lab.video.backends._spatialtracker_endpoint_probe import (
    official_preprocess_transform,
    validate_outputs,
)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    source = tmp_path / "SpaTrack.py"
    source.write_bytes(b"fake pinned source")
    monkeypatch.setattr(identity, "SPATRACK_SOURCE_SHA256", sha256(source.read_bytes()).hexdigest())
    state = SimpleNamespace(
        scores=np.ones(16), calls=[], support_calls=0, substitute_calls=0,
        mutate_order=False, skip_sampler=False, drift_mask=False, tracking_error=False,
    )

    def sampler(mask, coords):
        points = np.rint(coords[0, 0]).astype(int)
        return mask[0, points[:, 0], 0, points[:, 2], points[:, 1]][None, None, :, None]

    def support(*_args, **_kwargs):
        state.support_calls += 1
        return None

    module = SimpleNamespace(__file__=str(source), sample_features5d=sampler, get_track_points=support)

    class Predictor:
        S_wind = 200
        training = False

        def forward(self, video, **kwargs):
            original = kwargs["queries"].copy()
            state.calls.append({"queries": original, "full_point": kwargs["full_point"]})
            assert kwargs["depth"][0, 0, 0] == 1  # Prior call must not change this input.
            kwargs["depth"][0, 0, 0] = 999
            video[0, 0, 0, 0] = 999
            kwargs["queries"][:, 1:] *= 2  # Mimic upstream in-place rescaling.
            order = np.argsort(kwargs["queries"][:, 0])
            coords = kwargs["queries"][order][None, None]
            if state.mutate_order:
                coords = coords[:, :, ::-1]
            mask = np.zeros((1, 2, 1, 20, 40))
            mask[0, 0, 0, 4, np.arange(16) * 2] = state.scores
            if kwargs["full_point"]:
                if state.drift_mask:
                    mask[0, 0, 0, 0, 0] += 0.1
                module.get_track_points(20, 40, 2, None, unc_metric=mask[0], mode="mixed")
                if state.tracking_error:
                    raise RuntimeError("synthetic tracking failure")
                return original
            if state.skip_sampler:
                return None
            sampled = module.sample_features5d(mask, coords).squeeze()
            if np.any(sampled <= 0.5):
                state.substitute_calls += 1
                raise AssertionError("unsafe upstream substitution was reached")
            return original

    kwargs = {
        "queries": np.column_stack((np.zeros(16), np.arange(16), np.full(16, 2))).astype(np.float32),
        "depth": np.ones((2, 10, 20)), "unc_metric": np.ones((2, 10, 20)),
        "intrs": np.repeat(np.eye(3)[None], 2, axis=0),
        "extrs": np.repeat(np.eye(4)[None], 2, axis=0),
        "stage": 1, "full_point": False, "query_no_BA": True,
    }
    return state, module, Predictor(), np.zeros((2, 3, 10, 20)), kwargs, sampler, support


@pytest.mark.parametrize("accepted", ([], [7], [0, 3, 8, 15], list(range(16))))
def test_preflight_tracks_only_survivors_without_substitution_and_restores_hooks(harness, accepted):
    state, module, predictor, video, kwargs, sampler, support = harness
    original_queries = kwargs["queries"].copy()
    state.scores[:] = 0
    state.scores[accepted] = 0.9
    snapshots = []
    returned, evidence = identity.predict_with_endpoint_identity(
        predictor, module, video, on_preflight=lambda value: snapshots.append(value["tracking_executed"]),
        **kwargs,
    )
    np.testing.assert_array_equal(evidence["accepted_endpoint_indices"], accepted)
    np.testing.assert_array_equal(evidence["selection_scores"], state.scores)
    assert snapshots == [False]
    assert len(state.calls) == (2 if accepted else 1)
    assert state.calls[0]["full_point"] is False
    assert evidence["tracking_executed"] is bool(accepted)
    if accepted:
        assert state.calls[1]["full_point"] is True
        np.testing.assert_array_equal(returned, original_queries[accepted])
        np.testing.assert_array_equal(state.calls[1]["queries"], original_queries[accepted])
    else:
        assert returned is None
        assert state.support_calls == 0
    assert state.substitute_calls == 0
    assert module.sample_features5d is sampler
    assert module.get_track_points is support
    np.testing.assert_array_equal(kwargs["queries"], original_queries)
    assert np.all(kwargs["depth"] == 1)
    assert np.all(video == 0)


@pytest.mark.parametrize("failure", ("mutate_order", "skip_sampler", "drift_mask", "tracking_error"))
def test_contract_drift_and_tracking_errors_restore_hooks_and_do_not_retry(harness, failure):
    state, module, predictor, video, kwargs, sampler, support = harness
    setattr(state, failure, True)
    with pytest.raises((ValueError, RuntimeError)):
        identity.predict_with_endpoint_identity(predictor, module, video, **kwargs)
    assert len(state.calls) <= 2
    assert state.substitute_calls == 0
    assert module.sample_features5d is sampler
    assert module.get_track_points is support


def test_source_drift_is_rejected_before_predictor_execution(harness):
    state, module, predictor, video, kwargs, *_ = harness
    module.__file__ = __file__
    with pytest.raises(ValueError, match="exact pinned"):
        identity.predict_with_endpoint_identity(predictor, module, video, **kwargs)
    assert state.calls == []


@pytest.mark.parametrize(
    "invalid", ("training", "window", "stage", "full_point", "depth", "queries_3d", "time"),
)
def test_unsupported_paths_are_rejected_before_preflight(harness, invalid):
    state, module, predictor, video, kwargs, *_ = harness
    if invalid == "training":
        predictor.training = True
    elif invalid == "window":
        predictor.S_wind = 1
    elif invalid == "time":
        kwargs["queries"][0, 0] = 1
    else:
        kwargs[invalid] = {
            "stage": 0, "full_point": True, "depth": None, "queries_3d": np.zeros((16, 3)),
        }[invalid]
    with pytest.raises(ValueError, match="single-window"):
        identity.predict_with_endpoint_identity(predictor, module, video, **kwargs)
    assert not state.calls


def test_rejection_includes_threshold_boundary_and_nonfinite_values():
    values = np.array([np.nan, np.inf, -np.inf, 0, 0.5, 0.50001, 1])
    np.testing.assert_array_equal(identity.accepted_endpoint_indices(values), [5, 6])


@pytest.mark.parametrize("accepted", ([], [9], [15, 3, 8, 0], list(range(16))))
def test_scatter_and_output_validation_preserve_ids_pts_and_explicit_missing(accepted):
    ids = np.asarray(accepted, dtype=np.int64)
    coords = np.ones((2, len(ids), 3))
    coords[..., 0] = ids[None] + 5
    coords[..., 1] = 10
    tracks = identity.scatter_endpoint_array(coords, ids)
    visibility = identity.scatter_endpoint_array(np.ones((2, len(ids), 1)), ids)
    confidence = visibility.copy()
    rejected = ~np.isin(np.arange(16), ids)
    timeline = np.array([0.131, 0.179], dtype=np.float64)
    output = validate_outputs(
        tracks, visibility, confidence, np.array([212, 213], dtype=np.int64), timeline,
        official_preprocess_transform(10, 20), rejected_endpoints=rejected,
    )
    np.testing.assert_array_equal(output["raw_tracks_prepared_xyd"][:, ids], coords)
    assert np.isnan(output["tracks_xy"][:, rejected]).all()
    assert np.isnan(output["visibility_scores"][:, rejected]).all()
    assert np.isnan(output["confidence"][:, rejected]).all()
    assert not output["valid"][:, rejected].any()
    np.testing.assert_array_equal(output["endpoint_indices"], np.arange(16))
    np.testing.assert_array_equal(output["timestamps_s"], timeline)


@pytest.mark.parametrize("ids", ([1, 1], [-1, 2], [2, 16]))
def test_scatter_refuses_duplicate_or_out_of_range_identity(ids):
    with pytest.raises(ValueError):
        identity.scatter_endpoint_array(np.zeros((2, 2, 3)), np.array(ids, dtype=np.int64))


def test_rejected_endpoint_cannot_be_given_substitute_coordinates_or_scores():
    with pytest.raises(ValueError, match="must remain missing"):
        validate_outputs(
            np.ones((2, 16, 3)), np.ones((2, 16, 1)), np.ones((2, 16, 1)),
            np.array([0, 1], dtype=np.int64), np.array([0.0, 0.1], dtype=np.float64),
            official_preprocess_transform(10, 20), rejected_endpoints=np.ones(16, dtype=bool),
        )
