"""Experimental call batching preserves the current guard byte-for-byte."""

import hashlib
import importlib.util
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

from cervical_imu_lab.services.session_verification import _content_guard

spec = importlib.util.spec_from_file_location(
    "guard_buffer_prototype", Path(__file__).parents[1] / "scripts" / "benchmark_guard_contention.py")
prototype = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prototype)


@pytest.mark.parametrize("equivalent", [False, True])
@pytest.mark.parametrize("limit", [64 * 1024, 1024 * 1024, 4 * 1024 * 1024])
def test_exact_current_guard_stream(equivalent, limit):
    @dataclass
    class Example:
        values: object

    payload = Example({"samples": np.arange(40000, dtype=float)[::2],
                       "nested": MappingProxyType({"unicode": "α😀", "list": [1, None, -0.0]}),
                       "flags": np.ones((2, 2000), dtype=bool), "many": [{"x": i} for i in range(1000)]})
    assert prototype.buffered_guard(limit)(payload, equivalent_mappings=equivalent) == _content_guard(
        payload, equivalent_mappings=equivalent)


@pytest.mark.parametrize("limit", [64 * 1024, 1024 * 1024, 4 * 1024 * 1024])
def test_bounded_memory_mutable_views_consumed_at_update(limit):
    expected = hashlib.sha256()
    actual = prototype.BufferedSHA256(limit=limit)
    for length in (0, 1, 2048, limit - 1, limit, limit + 1000):
        value = bytearray(b"x" * length)
        expected.update(value)
        actual.update(memoryview(value))
        value[:] = b"y" * length
        assert len(actual.pending) <= actual.limit
    assert actual.hexdigest() == expected.hexdigest()
    assert actual.maximum_pending <= actual.limit
    assert not actual.pending


def test_cancel_and_array_mutation_do_not_reuse_old_identity():
    value = {"data": np.arange(4096, dtype=float)}
    guard = prototype.buffered_guard()
    first = guard(value)
    value["data"][0] = -1
    assert guard(value) != first
    assert guard(value) == _content_guard(value)

    def cancelled():
        raise CancelledError()

    with pytest.raises(CancelledError):
        guard(value, cancelled)


def test_medium_updates_are_batched_without_stream_change():
    actual = prototype.BufferedSHA256()
    expected = hashlib.sha256()
    for _ in range(1000):
        for data in (b"B", b"4096", b":", b"x" * 4096):
            actual.update(data)
            expected.update(data)
    assert actual.hexdigest() == expected.hexdigest()
    assert actual.digest_calls < actual.input_calls // 20
