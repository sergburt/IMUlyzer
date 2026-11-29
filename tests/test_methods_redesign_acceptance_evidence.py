"""Adversarial independent tests of Data QC to Methods typed evidence receipts."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_imu_comparison_figures import _configuration

from cervical_imu_lab.estimation import corpus_comparison
from cervical_imu_lab.estimation.comparison_specs import EvidenceSnapshot, OrientationEstimator
from cervical_imu_lab.estimation.corpus_comparison import (
    ComparisonEvidenceResolver,
    CorpusComparisonExecutionAdapter,
    SharedFunctionalAxes,
)
from cervical_imu_lab.services.calibration_review import (
    CalibrationReview,
    CalibrationReviewStore,
    CalibrationScope,
    bind_core_acceptance,
    edit_review,
)
from cervical_imu_lab.services.methods_evidence import (
    MethodsCalibrationSnapshot,
    axes_from_snapshot,
    build_axis_selection,
    build_session_calibration_snapshot,
)

SESSION = "independent-session"
CONFIG = "c" * 64
SOURCES = {"E1_1": "a" * 64, "E1_2": "b" * 64}
ORIGINS = {"E1_1": 0.2295, "E1_2": 7.25}


def _review(trial_id):
    return CalibrationReview(
        scope=CalibrationScope(SESSION, trial_id, SOURCES[trial_id]),
        window_s=(0.1, 0.9), request="reviewed_window", time_basis="trial_relative",
        config_sha256=CONFIG, native_time_origin_s=ORIGINS[trial_id],
    )


def _raw(trial_id):
    return {"trial_id": trial_id, "source_sha256": SOURCES[trial_id],
            "source_path": f"synthetic/{trial_id}.csv", "sensor_ids": ("S1", "S2"),
            "native_time_s": np.linspace(ORIGINS[trial_id], ORIGINS[trial_id] + 2., 201)}


def _store():
    store = CalibrationReviewStore()
    for trial_id in SOURCES:
        store.set(_review(trial_id))
    return store


def _build(store=None, **changes):
    kwargs = dict(session_id=SESSION, trial_ids=tuple(SOURCES), source_hashes=SOURCES,
                  review_store=store if store is not None else _store(), input_provider=_raw,
                  configuration_sha256=CONFIG, accepted_results={})
    kwargs.update(changes)
    return build_session_calibration_snapshot(**kwargs)


def test_multi_trial_nonzero_origins_are_converted_once_without_core_acceptance():
    store = _store()
    original = store.to_dict()
    snapshot = _build(store)
    resolver = snapshot.to_resolver(ComparisonEvidenceResolver())
    for trial_id, origin in ORIGINS.items():
        interval = resolver.reviewed_static[trial_id]
        assert (interval.start_s, interval.end_s) == pytest.approx((origin + 0.1, origin + 0.9))
    assert store.to_dict() == original
    assert "pending" in snapshot.status_summary.lower()
    assert MethodsCalibrationSnapshot.from_dict(json.loads(json.dumps(snapshot.to_dict()))).to_dict() == (
        snapshot.to_dict())


def test_native_review_window_is_not_shifted_a_second_time():
    store = _store()
    store.set(replace(_review("E1_2"), time_basis="synchronized_native", window_s=(7.35, 8.15)))
    interval = _build(store).to_resolver(ComparisonEvidenceResolver()).reviewed_static["E1_2"]
    assert (interval.start_s, interval.end_s) == pytest.approx((7.35, 8.15))


@pytest.mark.parametrize("request_mode", ["rejected", "invalid", "not_requested", "find_candidates"])
def test_non_review_requests_never_enter_snapshot(request_mode):
    store = _store()
    store.set(replace(_review("E1_2"), request=request_mode))
    with pytest.raises(ValueError):
        _build(store)


@pytest.mark.parametrize("changes", [
    {"session_id": "foreign-session"},
    {"source_hashes": {**SOURCES, "E1_2": "d" * 64}},
    {"configuration_sha256": "e" * 64},
    {"trial_ids": ("E1_1", "missing")},
    {"trial_ids": ()},
])
def test_missing_or_foreign_bindings_are_not_silently_dropped(changes):
    with pytest.raises(ValueError):
        _build(**changes)


@pytest.mark.parametrize("origin", [None, 0.0, 1.0])
def test_unknown_or_stale_native_origin_is_refused(origin):
    store = _store()
    store.set(replace(_review("E1_1"), native_time_origin_s=origin))
    with pytest.raises(ValueError):
        _build(store)


def test_raw_source_disagrees_with_selected_receipt_blocks_snapshot():
    def changed_raw(trial_id):
        return {**_raw(trial_id), "source_sha256": "f" * 64}

    with pytest.raises(ValueError):
        _build(input_provider=changed_raw)


def test_later_review_edits_change_new_snapshot_but_never_historical_snapshot():
    store = _store()
    historical = _build(store)
    encoded = json.dumps(historical.to_dict(), sort_keys=True)
    historical_hash = historical.snapshot_sha256
    store.set(edit_review(_review("E1_2"), window_s=(0.2, 1.0)))
    current = _build(store)
    assert current.snapshot_sha256 != historical_hash
    assert historical.snapshot_sha256 == historical_hash
    assert json.dumps(historical.to_dict(), sort_keys=True) == encoded


def test_claimed_core_acceptance_without_exact_retained_result_is_refused():
    store = _store()
    review = _review("E1_1")
    store.set(bind_core_acceptance(
        review, result_scope=review.scope, result_id="not-retained", result_sha256="d" * 64,
        config_sha256=CONFIG, request_sha256=review.request_sha256(),
        core_status="accepted_reviewed_explicit",
    ))
    with pytest.raises(ValueError, match="acceptance"):
        _build(store)


@pytest.mark.parametrize("field,value", [
    ("review_request_sha256", "f" * 64),
    ("native_time_origin_s", 9.0),
    ("methods_calibration_acceptance", "accepted"),
])
def test_receipt_provenance_or_acceptance_label_tampering_is_refused(field, value):
    payload = _build().to_dict()
    payload["receipts"][0][field] = value
    with pytest.raises(ValueError):
        MethodsCalibrationSnapshot.from_dict(payload)


def _axes():
    first = SharedFunctionalAxes(("S1", "S2"), np.asarray([[0., 1., 0.], [0., 1., 0.]]),
                                 ("E1_1",), "d" * 64)
    second = SharedFunctionalAxes(("S1", "S2"), np.asarray([[1., 0., 0.], [1., 0., 0.]]),
                                  ("E1_2",), "e" * 64)
    return {first.evidence_sha256: first, second.evidence_sha256: second}


def test_two_axis_artifacts_keep_explicit_cross_trial_mapping_not_first_file():
    artifacts = _axes()
    mapping = {"E1_2": "d" * 64, "E1_1": "e" * 64}
    specification, sources, snapshot = build_axis_selection(mapping, artifacts)
    assert {item.trial_id: item.evidence_sha256 for item in specification.trial_evidence} == mapping
    assert specification.evidence_sha256 == snapshot.sha256
    assert len(sources) == 3
    restored = axes_from_snapshot(snapshot)
    assert set(restored) == set(artifacts)
    for digest, original in artifacts.items():
        assert restored[digest].sensor_ids == original.sensor_ids
        assert restored[digest].contributing_trial_ids == original.contributing_trial_ids
        np.testing.assert_array_equal(restored[digest].axes_sensor_frame, original.axes_sensor_frame)


@pytest.mark.parametrize("mapping", [{}, {"E1_1": "d" * 64}, {"E1_2": "e" * 64},
                                     {"E1_1": "f" * 64}])
def test_axis_missing_mapping_changed_artifact_or_contributor_leak_fails(mapping):
    with pytest.raises(ValueError):
        build_axis_selection(mapping, _axes())


def test_saved_axis_wrong_coordinate_frame_is_refused_even_with_rehashed_snapshot():
    _, _, snapshot = build_axis_selection({"E1_2": "d" * 64}, _axes())
    payload = json.loads(snapshot.canonical_json)
    payload["artifacts"]["d" * 64]["coordinate_frame"] = "world"
    changed = EvidenceSnapshot(snapshot.name, json.dumps(payload))
    with pytest.raises(ValueError, match="frame"):
        axes_from_snapshot(changed)


def test_each_method_uses_same_per_trial_window_and_still_enters_numerical_calibration(tmp_path, monkeypatch):
    snapshot = _build()
    execution = CorpusComparisonExecutionAdapter(
        repo_root=tmp_path, entries={}, geometry_provider=object(), evidence=snapshot.to_resolver())
    calls = []
    sentinel = object()

    def numerical_gate(aligned, configuration):
        calls.append((aligned, configuration.start_s, configuration.end_s))
        return sentinel

    monkeypatch.setattr(corpus_comparison, "calibrate_static_window", numerical_gate)
    for trial_id, origin in ORIGINS.items():
        aligned = SimpleNamespace(time_s=_raw(trial_id)["native_time_s"], sensor_ids=("S1", "S2"))
        prepared = SimpleNamespace(aligned=aligned, source_sha256=SOURCES[trial_id])
        for orientation in (OrientationEstimator.CAUSAL_VQF_6D, OrientationEstimator.OFFLINE_VQF_6D):
            configuration = replace(_configuration(orientation), static_calibration=snapshot.static_spec)
            attempt = SimpleNamespace(trial_id=trial_id, configuration=configuration)
            assert execution._calibration(attempt, prepared) is sentinel
            assert calls[-1][0] is aligned
            assert calls[-1][1:] == pytest.approx((origin + 0.1, origin + 0.9))
    assert len(calls) == 4


@pytest.mark.parametrize("mismatch", ["source", "clock", "sensor_order"])
def test_executor_refuses_changed_source_clock_or_sensors_before_numerical_gate(
    tmp_path, monkeypatch, mismatch,
):
    snapshot = _build()
    execution = CorpusComparisonExecutionAdapter(
        repo_root=tmp_path, entries={}, geometry_provider=object(), evidence=snapshot.to_resolver())
    monkeypatch.setattr(corpus_comparison, "calibrate_static_window",
                        lambda *_: pytest.fail("Mismatched evidence reached numerical calibration"))
    trial_id = "E1_1"
    aligned = SimpleNamespace(
        time_s=_raw(trial_id)["native_time_s"] + (0.01 if mismatch == "clock" else 0.),
        sensor_ids=("S2", "S1") if mismatch == "sensor_order" else ("S1", "S2"),
    )
    prepared = SimpleNamespace(aligned=aligned,
                               source_sha256="f" * 64 if mismatch == "source" else SOURCES[trial_id])
    configuration = replace(_configuration(OrientationEstimator.CAUSAL_VQF_6D),
                            static_calibration=snapshot.static_spec)
    attempt = SimpleNamespace(trial_id=trial_id, configuration=configuration)
    with pytest.raises(corpus_comparison.ComparisonMissingData, match="evidence differs"):
        execution._calibration(attempt, prepared)
