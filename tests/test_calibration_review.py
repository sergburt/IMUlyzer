"""Contract-level tests: no widgets, workers, models, or existing artifact writes."""

import json
from dataclasses import replace

import pytest

from cervical_imu_lab.services.calibration_review import (
    CalibrationReview,
    CalibrationReviewStore,
    CalibrationScope,
    bind_core_acceptance,
    configuration_sha256,
    core_context,
    edit_review,
    native_window,
    reject_review,
)

SOURCE = "a" * 64
CONFIG = "b" * 64
RESULT = "c" * 64


def make_review(**changes):
    values = dict(
        scope=CalibrationScope("session-1", "E1_1", SOURCE),
        window_s=(0.04, 1.2),
        request="reviewed_window",
        config_sha256=CONFIG,
        native_time_origin_s=0.2295,
    )
    values.update(changes)
    return CalibrationReview(**values)


def accepted(review=None, **changes):
    review = review or make_review()
    values = dict(
        result_scope=review.scope,
        result_id="run-1",
        result_sha256=RESULT,
        config_sha256=CONFIG,
        request_sha256=review.request_sha256(),
        core_status="accepted_reviewed_explicit",
    )
    values.update(changes)
    return bind_core_acceptance(review, **values)


def test_plot_relative_interval_is_converted_once_at_core_boundary():
    review = make_review()
    context = core_context(review, active_scope=review.scope, native_bounds_s=(0.2295, 7.67475))
    assert context["window_s"] == pytest.approx([0.2695, 1.4295])
    assert context["time_basis"] == "synchronized_native"
    assert context["review_time_basis"] == "trial_relative"
    assert context["scope"]["source_sha256"] == SOURCE
    assert context["review_request_sha256"] == review.request_sha256()
    assert review.window_s == (0.04, 1.2)
    assert review.acceptance is None  # Valid bounds do not establish quietness or core acceptance.


def test_native_legacy_interval_is_not_shifted_again():
    review = make_review(window_s=(0.2695, 1.4295), time_basis="synchronized_native")
    assert native_window(review, native_bounds_s=(0.2295, 7.67475)) == review.window_s


@pytest.mark.parametrize("window", [(1, 1), (2, 1), (-1, 1)])
def test_bad_finite_edit_invalidates_acceptance_and_retains_invalid_draft(window):
    original = accepted()
    edited = edit_review(original, window_s=window)
    assert edited.request == "invalid"
    assert edited.acceptance is None
    assert original.acceptance is not None
    assert core_context(edited, active_scope=edited.scope)["request"] == "invalid"


@pytest.mark.parametrize("window", [(float("nan"), 1), (0, float("inf")), (0, -float("inf")), (0,), "12"])
def test_nonfinite_or_malformed_window_is_refused(window):
    with pytest.raises(ValueError):
        make_review(window_s=window)


@pytest.mark.parametrize("window", [(-0.1, 1), (0, 8), (2, 1), (1, 1)])
def test_outside_data_reversed_or_empty_window_does_not_reach_core(window):
    review = make_review(window_s=window)
    with pytest.raises(ValueError, match="outside synchronized data or reversed"):
        core_context(review, active_scope=review.scope, native_bounds_s=(0.2295, 7.67475))


def test_unknown_or_mismatched_time_origin_is_not_guessed():
    for origin in (None, 0.1):
        review = make_review(native_time_origin_s=origin)
        with pytest.raises(ValueError, match="time origin"):
            native_window(review, native_bounds_s=(0.2295, 7.67475))
    with pytest.raises(ValueError, match="bounds are required"):
        core_context(make_review(), active_scope=make_review().scope)


@pytest.mark.parametrize(
    "field,value", [("session_id", "session-2"), ("trial_id", "E2_1"), ("source_sha256", "d" * 64)]
)
def test_review_window_and_rejection_never_leak_to_another_scope(field, value):
    review = accepted()
    other = replace(review.scope, **{field: value})
    store = CalibrationReviewStore()
    store.set(review)
    assert store.get(other) is None
    assert core_context(review, active_scope=other) == {"request": "not_requested"}
    assert core_context(reject_review(review), active_scope=other) == {"request": "not_requested"}


def test_active_trial_only_request_leaves_other_included_trials_without_override():
    review = make_review()
    included = [review.scope, replace(review.scope, trial_id="E1_2")]
    contexts = [
        core_context(review, active_scope=scope, native_bounds_s=(0.2295, 7.67475)) for scope in included
    ]
    assert contexts[0]["request"] == "reviewed_window"
    assert contexts[1] == {"request": "not_requested"}


def test_rejection_preserved_without_claiming_core_acceptance():
    original = accepted()
    rejected = reject_review(original)
    assert rejected.request == "rejected" and rejected.acceptance is None
    assert original.acceptance is not None
    with pytest.raises(ValueError, match="does not match"):
        accepted(rejected)


@pytest.mark.parametrize(
    "change",
    [
        {"config_sha256": "d" * 64},
        {"request_sha256": "d" * 64},
        {"result_scope": CalibrationScope("session-1", "E2_1", SOURCE)},
        {"core_status": "pending_core_review"},
        {"core_status": "rejected_insufficient_quiet_data"},
        {"core_status": "invalid_nonfinite_samples"},
        {"core_status": "rejected_padding"},
    ],
)
def test_mismatched_or_failed_core_evidence_cannot_establish_acceptance(change):
    with pytest.raises(ValueError):
        accepted(**change)


def test_editing_window_config_or_request_invalidates_current_acceptance_only():
    original = accepted()
    for changes in (
        {"window_s": (0.1, 1.1)},
        {"config_sha256": "d" * 64},
        {"request": "find_candidates"},
        {"native_time_origin_s": 0.3},
    ):
        edited = edit_review(original, **changes)
        assert edited.acceptance is None
        assert original.acceptance is not None


def test_round_trip_preserves_exact_request_acceptance_and_multiple_source_revisions():
    review = accepted()
    store = CalibrationReviewStore()
    store.set(review)
    other = make_review(scope=replace(review.scope, source_sha256="d" * 64))
    store.set(other)
    encoded = json.dumps(store.to_dict(), allow_nan=False)
    restored = CalibrationReviewStore.from_dict(json.loads(encoded))
    assert restored.get(review.scope) == review
    assert restored.get(other.scope) == other
    assert restored.get(other.scope).acceptance is None


def test_tampered_persisted_acceptance_is_rejected():
    payload = accepted().to_dict()
    payload["window_s"] = [0.1, 1.1]
    with pytest.raises(ValueError, match="acceptance does not match"):
        CalibrationReview.from_dict(payload)


def test_legacy_unambiguous_scope_keeps_native_clock_and_never_synthesizes_acceptance():
    store = CalibrationReviewStore()
    scope = make_review().scope
    review = store.migrate_legacy(
        {"request": "reviewed_window", "window_s": [0.27, 1.43], "status": "accepted_reviewed_explicit"},
        proven_scope=scope,
        config_sha256=CONFIG,
    )
    assert review.time_basis == "synchronized_native"
    assert review.acceptance is None
    assert core_context(review, active_scope=scope, native_bounds_s=(0.2295, 7.67475))["window_s"] == [
        0.27,
        1.43,
    ]


def test_legacy_ambiguous_or_source_mismatch_retained_without_applying():
    legacy = {"request": "rejected", "window_s": [0.27, 1.43]}
    store = CalibrationReviewStore()
    assert store.migrate_legacy(legacy, proven_scope=None) is None
    assert store.legacy_unbound[0]["context"] == legacy
    assert "explicit review" in store.legacy_unbound[0]["unavailable_reason"]
    wrong_scope = replace(make_review().scope, source_sha256="d" * 64)
    legacy["scope"] = {
        "session_id": wrong_scope.session_id,
        "trial_id": wrong_scope.trial_id,
        "source_sha256": wrong_scope.source_sha256,
    }
    assert store.migrate_legacy(legacy, proven_scope=make_review().scope) is None
    assert store.get(make_review().scope) is None


def test_legacy_migration_never_overwrites_new_review():
    store = CalibrationReviewStore()
    review = accepted()
    store.set(review)
    assert store.migrate_legacy({"request": "rejected"}, proven_scope=review.scope) is None
    assert store.get(review.scope) == review


def test_schema_duplicates_and_nonexact_hashes_rejected():
    review = accepted()
    with pytest.raises(ValueError, match="schema"):
        CalibrationReviewStore.from_dict({"schema_version": 22})
    with pytest.raises(ValueError, match="Duplicate"):
        CalibrationReviewStore.from_dict({"schema_version": 1, "reviews": [review.to_dict()] * 2})
    with pytest.raises(ValueError, match="SHA-256"):
        replace(review.scope, source_sha256="path-to-file")


def test_configuration_identity_is_order_independent_and_refuses_nonfinite_configuration():
    assert configuration_sha256({"a": 1, "b": 2}) == configuration_sha256({"b": 2, "a": 1})
    assert configuration_sha256({"a": 1}) != configuration_sha256({"a": 2})
    with pytest.raises(ValueError):
        configuration_sha256({"a": float("nan")})
