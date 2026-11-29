"""Scalar batching must preserve complete mutation detection, not trust IDs."""

from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
import pytest
from test_run_result_bundle import _result

from cervical_imu_lab.services.guard_sequences import scalar_tree_bytes
from cervical_imu_lab.services.preview_snapshot import _freeze
from cervical_imu_lab.services.session_verification import SessionVerificationCache, _content_guard
from cervical_imu_lab.services.scientific_identity import _uncached_result_sha256


def guard(value, **kwargs):
    return _content_guard(value, equivalent_mappings=True, equivalent_sequences=True, **kwargs)


def test_packed_nested_mutation_and_list_tuple_equivalence():
    mutable = {"values": [[[float(i), True, None, "α😀"], []] for i in range(1030)]}
    frozen = _freeze(mutable, {})
    assert guard(mutable) == guard(frozen)
    changed = guard(mutable)
    mutable["values"][512][0][0] = -8.0
    assert guard(mutable) != changed
    assert guard(frozen) == changed
    stats = {}
    guard(mutable, metrics=stats)
    assert stats["scalar_tree_batches"] > 0
    assert stats["small_payloads"] < 50


@pytest.mark.parametrize("index", [0, 255, 256, 511, 512])
def test_every_chunk_boundary_is_checked_on_hits(index):
    values = [[float(i), [None, -0.0]] for i in range(513)]
    cache = SessionVerificationCache()
    assert cache.digest("stage14.figure_result.v1", values, lambda: "before") == "before"
    assert cache.digest("stage14.figure_result.v1", values, lambda: pytest.fail("miss")) == "before"
    values[index][1][1] = 0.0
    assert cache.digest("stage14.figure_result.v1", values, lambda: "after") == "after"


def test_batch_framing_preserves_types_nesting_and_special_values():
    values = [
        [],
        [[]],
        [[], []],
        [1],
        [True],
        [1.0],
        [-0.0],
        [0.0],
        [None],
        ["null"],
        [float("nan")],
        ["NaN"],
        [float("inf")],
        ["Infinity"],
        [1, 23],
        [12, 3],
        [[1], [23]],
        [[1, 23]],
        ["α"],
        ["\\u03b1"],
    ]
    assert len({guard(v) for v in values}) == len(values)
    assert guard([[1], [2]]) == guard(((1,), (2,)))
    assert guard({"b": [1], "a": [2]}) == guard(MappingProxyType({"a": (2,), "b": (1,)}))


def test_typed_values_and_hybrid_containers_never_enter_native_encoder():
    @dataclass
    class TaggedList(list):
        hidden: int = 1

    for value in [[np.float64(1)], [{"a": 1}], [TaggedList()], [object()]]:
        assert scalar_tree_bytes(value, lambda: None) is None
    with pytest.raises(TypeError, match="hybrid"):
        guard([TaggedList()])
    assert guard([np.float32(1)]) != guard([np.float64(1)])


def test_bounds_and_cancellation_cannot_return_partial_proof():
    assert scalar_tree_bytes(list(range(10)), lambda: None, max_nodes=3) is None
    assert scalar_tree_bytes(["big" * 100], lambda: None, max_bytes=10) is None
    assert scalar_tree_bytes(["😀" * 10], lambda: None, max_bytes=100) is None
    assert len(scalar_tree_bytes(["😀" * 10], lambda: None, max_bytes=200)) <= 200
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(TypeError, match="cyclic"):
        guard(cyclic)

    def cancel():
        raise CancelledError()

    with pytest.raises(CancelledError):
        scalar_tree_bytes(list(range(2000)), cancel)
    with pytest.raises(CancelledError):
        guard([1], checkpoint=cancel)


def test_change_during_calculation_is_still_rejected():
    value = [[i] for i in range(512)]
    cache = SessionVerificationCache()

    def changed():
        value[300][0] = 99
        return "invalid receipt"

    with pytest.raises(ValueError, match="changed during"):
        cache.digest("stage14.figure_result.v1", value, changed)
    assert not cache.entries


def test_real_scientific_hash_unchanged_and_mutations_recompute():
    run = replace(_result(), context={"nested": [[[float(i), False]] for i in range(600)]})
    expected = _uncached_result_sha256(run)
    cache = SessionVerificationCache()
    assert cache.digest("stage14.figure_result.v1", run, lambda: _uncached_result_sha256(run)) == expected
    frozen = _freeze(run, {})
    # A sealed copy owns a separate lifetime receipt; it is verified once before reuse.
    assert cache.digest("stage14.figure_result.v1", frozen, lambda: _uncached_result_sha256(frozen)) == expected
    assert cache.digest("stage14.figure_result.v1", frozen, lambda: pytest.fail("miss")) == expected
    run.context["nested"][555][0][0] += 1
    actual = cache.digest("stage14.figure_result.v1", run, lambda: _uncached_result_sha256(run))
    assert actual != expected
    assert actual == _uncached_result_sha256(run)
