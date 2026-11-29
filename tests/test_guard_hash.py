"""Production guard batching changes only SHA update boundaries, never bytes."""

import hashlib
from concurrent.futures import CancelledError
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from types import FunctionType, MappingProxyType

import numpy as np
import pytest

from cervical_imu_lab.services.guard_hash import BufferedGuardSHA256
from cervical_imu_lab.services.session_verification import _content_guard


def legacy_guard():
    namespace = dict(_content_guard.__globals__)
    namespace["BufferedGuardSHA256"] = lambda **_: hashlib.sha256()
    function = FunctionType(_content_guard.__code__, namespace, _content_guard.__name__,
                            _content_guard.__defaults__, _content_guard.__closure__)
    function.__kwdefaults__ = _content_guard.__kwdefaults__
    return function


@pytest.mark.parametrize("equivalent", [False, True])
def test_full_typed_guard_matches_legacy_sha_stream(equivalent):
    class Kind(Enum):
        FIRST = "first"

    @dataclass
    class Record:
        content: object

    repeated = np.arange(300000, dtype=np.float64)
    value = Record({
        "big": repeated, "alias": repeated, "strided": repeated[::2],
        "matrix": np.asfortranarray(np.arange(8000, dtype=np.int32).reshape(80, 100)),
        "nested": MappingProxyType({"unicode": "α😀", "scalar": np.float32(0.5),
                                    "list": [1, None, -0.0, True]}),
        "path": Path("data/input.csv"), "date": datetime(2026, 9, 20, tzinfo=UTC),
        "enum": Kind.FIRST, "empty": np.zeros((0, 3)),
        "many": [{"x": i, "payload": [1.0, 2.0]} for i in range(3000)],
    })
    metrics = {}
    actual = _content_guard(value, equivalent_mappings=equivalent, metrics=metrics)
    assert actual == legacy_guard()(value, equivalent_mappings=equivalent)
    assert 0 < metrics["sha_buffer_peak_bytes"] <= BufferedGuardSHA256.limit
    assert metrics["sha_update_bytes"] > metrics["payload_bytes"]
    assert metrics["sha_update_calls"] < sum(metrics[key] for key in (
        "small_payloads", "medium_payloads", "large_payloads")) * 4


@pytest.mark.parametrize("value,stream", [(None, b"S4:null"), (True, b"S4:true"),
                                        (1, b"S1:1"), ("a", b'S3:"a"')])
def test_known_framed_truth_vectors(value, stream):
    assert _content_guard(value) == hashlib.sha256(stream).hexdigest()


def test_buffer_consumes_mutable_views_now_and_keeps_bounded_pending_data():
    metrics = {}
    actual, expected = BufferedGuardSHA256(metrics=metrics), hashlib.sha256()
    limit = actual.limit
    for length in (0, 1, 2048, 65536, limit - 1, limit, limit + 7):
        value = bytearray(b"x" * length)
        expected.update(value)
        actual.update(memoryview(value))
        value[:] = b"y" * length
        assert len(actual._pending) <= limit
    assert actual.hexdigest() == expected.hexdigest()
    assert not actual._pending
    assert metrics["sha_buffer_peak_bytes"] <= limit
    assert actual.hexdigest() == expected.hexdigest()
    actual.update(b"later")
    expected.update(b"later")
    assert actual.hexdigest() == expected.hexdigest()


@pytest.mark.parametrize("factory", [_content_guard, legacy_guard()])
def test_cancel_and_unsupported_input_do_not_return_partial_identity(factory):
    checks = []

    def stop():
        checks.append(True)
        if len(checks) == 2:
            raise CancelledError()

    with pytest.raises(CancelledError):
        factory({"array": np.arange(4096, dtype=float)}, stop, equivalent_mappings=True)
    with pytest.raises(TypeError):
        factory(object())


def test_content_and_array_header_mutations_remain_visible():
    value = np.arange(4096, dtype=np.int32)
    before = _content_guard(value)
    value[0] = -1
    changed = _content_guard(value)
    assert changed != before
    value.shape = (2, 2048)
    assert _content_guard(value) != changed
    assert _content_guard(value) == legacy_guard()(value)
