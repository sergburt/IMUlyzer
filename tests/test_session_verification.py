from __future__ import annotations

import json
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from threading import Event, get_ident
from types import MappingProxyType

import numpy as np
import pytest
from test_run_result_bundle import _result

from cervical_imu_lab.services import run_result_bundle as bundle
from cervical_imu_lab.services.session_verification import (
    SessionVerificationCache,
    _content_guard,
    fork_verification_receipts,
    session_verification_scope,
    verified_digest,
)
from cervical_imu_lab.services.scientific_identity import _result_sha256


def test_detached_receipts_keep_content_and_contract_checks_but_not_load_cancellation():
    original_cancel = Event()
    value = {"samples": [1.0, None, 2.0]}
    computed = []

    def compute(label):
        computed.append(label)
        return label

    with session_verification_scope(cancel=original_cancel) as original:
        assert verified_digest("contract-A", value, lambda: compute("original")) == "original"
        detached = fork_verification_receipts()
    original_cancel.set()
    assert detached is not original and detached.entries is not original.entries
    assert detached.cancel is None and not detached.counts
    with session_verification_scope(detached):
        assert verified_digest("contract-A", value, lambda: compute("unexpected")) == "original"
        other = verified_digest("contract-B", value, lambda: compute("different contract"))
        assert other == "different contract"
        value["samples"][0] = 9.0
        assert verified_digest("contract-A", value, lambda: compute("changed")) == "changed"
    assert computed == ["original", "different contract", "changed"]
    assert len(original.entries) == 1 and len(detached.entries) == 3
    next_cancel = Event()
    worker = detached.fork_receipts(cancel=next_cancel)
    next_cancel.set()
    with session_verification_scope(worker), pytest.raises(CancelledError):
        verified_digest("contract-A", value, lambda: compute("cancelled"))
    assert len(fork_verification_receipts().entries) == 0


def test_detached_receipts_preserve_bound_and_do_not_retain_source():
    import gc
    import weakref

    value = np.arange(6.0)
    reference = weakref.ref(value)
    cache = SessionVerificationCache(max_entries=2)
    with session_verification_scope(cache):
        for index in range(4):
            verified_digest(str(index), value, lambda: "digest")
        detached = fork_verification_receipts()
    del value
    gc.collect()
    assert reference() is None
    assert detached.max_entries == 2 and len(detached.entries) == 2


def test_same_content_reuses_digest_but_mutated_nested_content_does_not():
    result = _result()
    with session_verification_scope() as cache:
        first = bundle.run_result_semantic_sha256(result)
        assert bundle.run_result_semantic_sha256(replace(result)) == first
        result.positions[0, 0, 0] = 123.0
        changed = bundle.run_result_semantic_sha256(result)
        assert changed != first
        result.context["review"]["status"] = "changed"
        assert bundle.run_result_semantic_sha256(result) != changed
    assert cache.counts[(bundle.RUN_RESULT_BUNDLE_SCHEMA, "hit")] == 1
    assert cache.counts[(bundle.RUN_RESULT_BUNDLE_SCHEMA, "miss")] == 3


def test_hash_contracts_remain_distinct_and_outside_scope_is_uncached(monkeypatch):
    result = _result()
    semantic = bundle.run_result_semantic_sha256(result)
    publication = _result_sha256(result)
    assert semantic != publication
    with session_verification_scope() as cache:
        for _ in range(2):
            assert bundle.run_result_semantic_sha256(result) == semantic
            assert _result_sha256(result) == publication
    assert len(cache.entries) == 2
    assert sum(n for (_, event), n in cache.counts.items() if event == "hit") == 2
    monkeypatch.setattr(bundle, "_manifest_payload", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError()))
    with pytest.raises(RuntimeError):
        bundle.run_result_semantic_sha256(result)


def test_worker_context_can_be_reused_on_main_thread():
    result = _result()
    with session_verification_scope() as cache, ThreadPoolExecutor(max_workers=1) as worker:
        digest = worker.submit(copy_context().run, bundle.run_result_semantic_sha256, result).result()
        assert bundle.run_result_semantic_sha256(result) == digest
    assert cache.statistics()["counts"][f"{bundle.RUN_RESULT_BUNDLE_SCHEMA}:hit"] == 1


def test_content_guard_is_framed_and_covers_dtype_shape_and_values():
    candidates = [
        [1, 23], [12, 3], (1, 23), {"a": 1, "b": 23}, {"a": 12, "b": 3},
        np.array([1, 23], dtype="int32"), np.array([1, 23], dtype="int64"),
        np.array([[1, 23]], dtype="int64"), np.array([1, 24], dtype="int64"),
    ]
    assert len({_content_guard(value) for value in candidates}) == len(candidates)
    assert _content_guard(np.arange(12).reshape(3, 4)[:, ::2]) == _content_guard(
        np.arange(12).reshape(3, 4)[:, ::2].copy()
    )


def test_cache_is_bounded_and_cancellation_and_errors_are_not_cached():
    stop = Event()
    cache = SessionVerificationCache(max_entries=2, cancel=stop)
    with session_verification_scope(cache):
        for index in range(3):
            assert verified_digest("test", index, lambda value=index: str(value)) == str(index)
        assert len(cache.entries) == 2
        with pytest.raises(ValueError):
            verified_digest("test", 9, lambda: (_ for _ in ()).throw(ValueError("bad input")))
        assert len(cache.entries) == 2
        stop.set()
        with pytest.raises(CancelledError):
            verified_digest("test", 2, lambda: "should not run")


def test_unsupported_values_do_not_enable_unsafe_reuse():
    class Unknown:
        pass

    unknown = Unknown()
    cache = SessionVerificationCache()
    assert cache.digest("test", unknown, lambda: "one") == "one"
    assert cache.digest("test", unknown, lambda: "two") == "two"
    assert cache.counts[("test", "uncacheable")] == 2


def test_scalar_fast_path_preserves_historical_canonical_bytes():
    # Independent legacy implementation: preserve the previous dispatch order.
    import math
    from collections.abc import Mapping

    def legacy(value):
        if isinstance(value, np.generic):
            return legacy(value.item())
        if isinstance(value, np.ndarray):
            return [legacy(item) for item in value.tolist()]
        if isinstance(value, float) and not math.isfinite(value):
            if math.isnan(value):
                return {"__nonfinite_float__": "nan"}
            return {"__nonfinite_float__": "positive_infinity" if value > 0 else "negative_infinity"}
        if isinstance(value, datetime):
            return {"__datetime__": value.isoformat()}
        if isinstance(value, Path):
            return {"__path__": str(value)}
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, Mapping):
            return {str(key): legacy(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [legacy(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        raise TypeError()

    payload = {
        "scalars": [1, 1.25, -0.0, True, None, "e\u00e9", float("nan"), float("inf"), -float("inf")],
        "native_arrays": [np.arange(24).reshape(3, 8), np.linspace(0, 1, 12).reshape(3, 4)],
        "missing": np.array([1.0, float("nan"), float("inf")]),
        "other": [np.float32(1.5), Path("data"), datetime(2026, 9, 20, tzinfo=UTC)],
        "proxy": MappingProxyType({1: (False, "v")}),
    }
    assert bundle._canonical_bytes(bundle._jsonable(payload)) == bundle._canonical_bytes(legacy(payload))
    assert json.loads(bundle._canonical_bytes(bundle._jsonable(payload)))


def test_semantic_hash_does_not_retain_all_array_members():
    result = _result()
    retained, members = bundle._manifest_payload(result)
    streaming, discarded = bundle._manifest_payload(result, retain_members=False)
    assert members and not discarded
    assert bundle._canonical_bytes(retained) == bundle._canonical_bytes(streaming)


def test_storage_order_change_cannot_reuse_bundle_hash():
    result = _result()
    changed = replace(result, positions=np.asfortranarray(result.positions))
    baseline = bundle.run_result_semantic_sha256(changed)
    with session_verification_scope():
        assert bundle.run_result_semantic_sha256(result) != baseline
        assert bundle.run_result_semantic_sha256(changed) == baseline


def test_prewarm_selected_results_does_not_recalculate_estimators():
    from cervical_imu_lab.services.session_verification import prewarm_run_results

    result = _result()
    with session_verification_scope() as cache:
        prewarm_run_results([result], include_branches=False)
        misses = sum(n for (_, event), n in cache.counts.items() if event == "miss")
        bundle.run_result_semantic_sha256(result)
        _result_sha256(result)
        assert sum(n for (_, event), n in cache.counts.items() if event == "miss") == misses == 2


def test_input_changed_during_digest_is_rejected_not_cached():
    cache = SessionVerificationCache()
    value = {"n": 1}

    def changing():
        value["n"] = 2
        return "digest for two"

    with pytest.raises(ValueError, match="changed during"):
        cache.digest("test", value, changing)
    value["n"] = 1
    assert cache.digest("test", value, lambda: "digest for one") == "digest for one"
    assert cache.counts[("test", "changed_during_verification")] == 1


def test_cancellation_during_unsupported_fallback_wins():
    cache = SessionVerificationCache(cancel=Event())

    def compute():
        cache.cancel.set()
        return "must not deliver"

    with pytest.raises(CancelledError):
        cache.digest("test", object(), compute)


def test_guard_is_stable_when_bindings_change_reference_counts():
    nested = {"list": [[1.5, 2.5], [3.5, 4.5]], "settings": {"source": "saved"}}
    guard = _content_guard(nested)
    aliases = [nested["list"], nested["list"][0], nested["settings"]]
    assert _content_guard(nested) == guard
    clone = json.loads(json.dumps(nested))
    assert _content_guard(clone) == guard
    assert len(aliases) == 3
    cache = SessionVerificationCache()

    def attach_binding():
        aliases.append(nested["list"][1])
        return "unchanged scientific content"

    assert cache.digest("test", nested, attach_binding) == "unchanged scientific content"
    assert cache.digest("test", clone, lambda: "must not recompute") == "unchanged scientific content"


def test_publication_native_container_fast_path_preserves_bytes():
    from collections.abc import Mapping
    from dataclasses import fields, is_dataclass
    from enum import StrEnum

    from cervical_imu_lab.services.scientific_identity import _json_value

    def legacy(value):
        if is_dataclass(value) and not isinstance(value, type):
            return {field.name: legacy(getattr(value, field.name)) for field in fields(value)}
        if isinstance(value, np.ndarray):
            return legacy(value.tolist())
        if isinstance(value, np.generic):
            return legacy(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return {"nonfinite": "nan" if np.isnan(value) else ("+inf" if value > 0 else "-inf")}
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, StrEnum):
            return value.value
        if isinstance(value, Mapping):
            return {str(key): legacy(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [legacy(item) for item in value]
        return value

    payload = {
        "arrays": [np.arange(8).reshape(2, 4), np.array([float("nan"), float("inf"), -0.0])],
        "mapping": MappingProxyType({1: (1.25, False, None, "\u00e9", Path("data"))}),
        "nested": [[np.float32(1.25)], [np.int64(7), -float("inf")]],
    }
    assert bundle._canonical_bytes(_json_value(payload)) == bundle._canonical_bytes(legacy(payload))


def test_dispatch_moves_guard_and_compute_to_worker_without_holding_cache_lock(monkeypatch):
    from cervical_imu_lab.services import session_verification as verification

    owner_thread = get_ident()
    guard_threads, compute_threads = [], []
    original_guard = verification._content_guard

    def guard(*args, **kwargs):
        guard_threads.append(get_ident())
        return original_guard(*args, **kwargs)

    monkeypatch.setattr(verification, "_content_guard", guard)
    with ThreadPoolExecutor(max_workers=1) as worker:
        def dispatch(operation):
            if get_ident() != owner_thread:
                return operation()
            return worker.submit(copy_context().run, operation).result(timeout=5)

        def compute():
            compute_threads.append(get_ident())
            # A nested contract uses the same worker and its reentrant cache
            # lock, not a second worker or a lock held by the GUI thread.
            return verified_digest("inner", {"value": 1}, lambda: "digest")

        with session_verification_scope(dispatch=dispatch) as cache:
            assert verified_digest("outer", {"value": 2}, compute) == "digest"
            assert verified_digest("outer", {"value": 2}, compute) == "digest"
            assert cache.counts[("outer", "hit")] == 1
    assert guard_threads and set(guard_threads).isdisjoint({owner_thread})
    assert len(compute_threads) == 1 and compute_threads[0] != owner_thread


def test_dispatched_scope_preserves_cancellation_and_restores_context():
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as worker:
        def dispatch(operation):
            return worker.submit(copy_context().run, operation).result(timeout=5)

        with session_verification_scope(cancel=stop, dispatch=dispatch):
            stop.set()
            with pytest.raises(CancelledError):
                verified_digest("test", {}, lambda: "must not calculate")
    assert verified_digest("test", {}, lambda: "outside scope") == "outside scope"


def test_complete_cohort_read_only_projection_reuses_both_verified_contracts():
    from cervical_imu_lab.services.analysis_selection import make_analysis_specification, project_result

    result = _result()
    result.diagnostics["per_trial_summary"] = {"E1_1": {"value": 1}, "E2_1": {"value": 2}}
    result.arrays["pairwise_repeatability_rms_deg"] = np.array([[0.0, 3.0], [3.0, 0.0]])
    result.trial_series["E1_1"][2] = float("nan")
    specification = make_analysis_specification(result)
    projected = project_result(result, specification)
    assert isinstance(projected.diagnostics, MappingProxyType)
    expected = (bundle.run_result_semantic_sha256(result), _result_sha256(result))
    assert (bundle.run_result_semantic_sha256(projected), _result_sha256(projected)) == expected
    with session_verification_scope() as cache:
        assert (bundle.run_result_semantic_sha256(result), _result_sha256(result)) == expected
        assert (bundle.run_result_semantic_sha256(projected), _result_sha256(projected)) == expected
        assert cache.counts[(bundle.RUN_RESULT_BUNDLE_SCHEMA, "hit")] == 1
        assert cache.counts[("stage14.figure_result.v1", "hit")] == 1
        assert len(cache.entries) == 2
        result.trial_series["E1_1"][2] = 0.5
        changed = (bundle.run_result_semantic_sha256(projected), _result_sha256(projected))
        assert changed[0] != expected[0] and changed[1] != expected[1]


def test_subset_and_reordered_pairwise_projection_remain_distinct():
    from cervical_imu_lab.services.analysis_selection import make_analysis_specification, project_result

    result = _result()
    result.arrays["pairwise_repeatability_rms_deg"] = np.array([[0.0, 1.0], [2.0, 3.0]])
    subset = project_result(result, make_analysis_specification(result, cohort_trial_ids=("E1_1",)))
    reordered = project_result(
        result, make_analysis_specification(result, cohort_trial_ids=("E2_1", "E1_1"))
    )
    with session_verification_scope() as cache:
        for hash_function in (bundle.run_result_semantic_sha256, _result_sha256):
            assert len({hash_function(candidate) for candidate in (result, subset, reordered)}) == 3
    assert sum(number for (_, event), number in cache.counts.items() if event == "miss") == 6


def test_mapping_equivalence_is_contract_specific_and_mutations_are_checked():
    original = {"a": 1, "b": {"c": 2}}
    read_only = MappingProxyType({"b": MappingProxyType({"c": 2}), "a": 1})
    cache = SessionVerificationCache()
    assert cache.digest("unknown", original, lambda: "mutable") == "mutable"
    assert cache.digest("unknown", read_only, lambda: "read-only") == "read-only"
    assert cache.digest("stage14.figure_result.v1", original, lambda: "same content") == "same content"
    assert cache.digest("stage14.figure_result.v1", read_only, lambda: "must not run") == "same content"
    original["b"]["c"] = 3
    assert cache.digest("stage14.figure_result.v1", original, lambda: "changed") == "changed"


def test_mapping_key_string_collisions_keep_last_value_wins_identity():
    first = replace(_result(), diagnostics={"collision": {1: "integer", "1": "string"}})
    second = replace(first, diagnostics={"collision": {"1": "string", 1: "integer"}})
    with session_verification_scope() as cache:
        assert bundle.run_result_semantic_sha256(first) != bundle.run_result_semantic_sha256(second)
        assert _result_sha256(first) != _result_sha256(second)
    assert len(cache.entries) == 4


def test_dataclass_mapping_uses_uncached_publication_fields_not_mapping_items():
    from collections.abc import Mapping
    from dataclasses import dataclass

    @dataclass
    class TaggedMap(Mapping):
        hidden: int

        def __getitem__(self, key):
            if key != "value":
                raise KeyError(key)
            return 1

        def __iter__(self):
            return iter(("value",))

        def __len__(self):
            return 1

    first = replace(_result(), context=TaggedMap(1))
    second = replace(first, context=TaggedMap(2))
    expected = (_result_sha256(first), _result_sha256(second))
    assert expected[0] != expected[1]
    with session_verification_scope() as cache:
        assert (_result_sha256(first), _result_sha256(second)) == expected
        assert cache.counts[("stage14.figure_result.v1", "uncacheable")] == 2
        assert not cache.entries
    with session_verification_scope() as cache:
        assert verified_digest("unknown", TaggedMap(1), lambda: "one") == "one"
        assert verified_digest("unknown", TaggedMap(2), lambda: "two") == "two"
        assert not cache.entries


def test_dataclass_sequence_uses_uncached_bundle_sequence_not_fields():
    from dataclasses import dataclass

    @dataclass
    class TaggedList(list):
        hidden: int = 1

    first_list, second_list = TaggedList(), TaggedList()
    first_list.append(1)
    second_list.append(2)
    first = replace(_result(), context={"sequence": first_list})
    second = replace(first, context={"sequence": second_list})
    expected = (bundle.run_result_semantic_sha256(first), bundle.run_result_semantic_sha256(second))
    assert expected[0] != expected[1]
    with session_verification_scope() as cache:
        actual = (bundle.run_result_semantic_sha256(first), bundle.run_result_semantic_sha256(second))
        assert actual == expected
        assert cache.counts[(bundle.RUN_RESULT_BUNDLE_SCHEMA, "uncacheable")] == 2
        assert not cache.entries
def test_caller_counts_are_separate_from_scientific_contract_and_bounded():
    from cervical_imu_lab.services.session_verification import SessionVerificationCache

    cache = SessionVerificationCache()
    assert cache.digest("contract", {"secret": 1}, lambda: "digest", caller="ui.first") == "digest"
    assert cache.digest("contract", {"secret": 1}, lambda: "not used", caller="ui.second") == "digest"
    assert cache.caller_counts[("contract", "ui.first", "miss")] == 1
    assert cache.caller_counts[("contract", "ui.second", "hit")] == 1
    for index in range(300):
        cache.digest("contract", {"secret": 1}, lambda: "not used", caller=f"ui.caller_{index}")
    assert len(cache.caller_counts) <= 260  # At most four overflow event categories.
    assert "secret" not in str(cache.statistics())


def test_guard_diagnostics_measure_cpu_sizes_without_logging_values(monkeypatch):
    from cervical_imu_lab.services import session_verification as module

    events = []
    monkeypatch.setattr(module, "loading_event", lambda name, **fields: events.append((name, fields)))
    value = {"private_value": np.arange(1000, dtype=np.float64)}
    stats = {}
    assert module._content_guard(value, metrics=stats) == module._content_guard(value)
    cache = module.SessionVerificationCache()
    assert cache.digest("test", value, lambda: "digest") == "digest"
    assert len(events) == 2  # Before and after first calculation.
    for name, fields in events:
        assert name == "Scientific guard operation statistics"
        assert fields["completed"] and fields["thread_cpu_seconds"] >= 0
        assert fields["payload_bytes"] >= 8000 and fields["medium_payloads"] >= 1
        assert "private_value" not in str(fields)
