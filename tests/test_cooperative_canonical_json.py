from __future__ import annotations

import hashlib
import json
import random
from concurrent.futures import CancelledError

import pytest

from cervical_imu_lab.persistence.canonical_json import (
    canonical_json_bytes,
    canonical_json_sha256,
    cooperative_json_active,
    cooperative_json_loads,
    cooperative_json_scope,
)


def _legacy(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def test_encoding_diagnostics_preserve_digest_and_report_only_counts(monkeypatch):
    from importlib import import_module

    module = import_module("cervical_imu_lab.persistence.canonical_json")

    events = []
    monkeypatch.setattr(module, "loading_event", lambda label, **row: events.append((label, row)))
    value = {"private-patient-field": list(range(5000))}
    expected = _legacy(value)
    with cooperative_json_scope():
        assert canonical_json_sha256(value) == hashlib.sha256(expected).hexdigest()
    label, event = events.pop()
    assert label == "Canonical JSON operation statistics"
    assert event["completed"] is True
    assert event["payload_bytes"] == len(expected)
    assert event["chunks"] > 1
    assert event["digest_seconds"] >= 0
    assert event["encoding_and_wait_seconds"] >= 0
    assert "private-patient-field" not in repr(event)
    with cooperative_json_scope(), pytest.raises(ValueError):
        canonical_json_sha256(float("nan"))
    assert events[-1][1]["completed"] is False
    assert events[-1][1]["payload_bytes"] == 0


def test_randomized_plain_json_has_identical_bytes_and_digest():
    randomizer = random.Random(921)
    atoms = [None, True, False, 0, -12, 2**130, 1.25, -0.0, 1e-300, 1e300,
             "\u00e9\U0001f600", "\n\r\t\b\f\"\\/", "", "plain"]

    def tree(depth):
        if depth == 0 or randomizer.random() < 0.4:
            return randomizer.choice(atoms)
        if randomizer.random() < 0.5:
            return [tree(depth - 1) for _ in range(randomizer.randrange(8))]
        return {f"key-{index}": tree(depth - 1) for index in range(randomizer.randrange(8))}

    for _ in range(100):
        value = tree(5)
        expected = _legacy(value)
        with cooperative_json_scope():
            assert canonical_json_bytes(value) == expected
            assert canonical_json_sha256(value) == hashlib.sha256(expected).hexdigest()


@pytest.mark.parametrize("value", [
    {2: "two", 1: "one"}, {2.5: "float", 1: "int"}, {True: "yes", False: "no"},
    {None: "nothing"}, (1, [2, 3]), {"large": "\u00e9\U0001f600" * 10000},
])
def test_supported_key_and_string_rules_match_standard_encoder(value):
    expected = _legacy(value)
    with cooperative_json_scope():
        assert canonical_json_bytes(value) == expected


@pytest.mark.parametrize("value", [
    float("nan"), float("inf"), -float("inf"), {"a": float("nan")},
    {"string": 1, 1: 2}, {(1, 2): "unsupported key"}, object(), "\ud800",
])
def test_invalid_inputs_keep_historical_rejection(value):
    try:
        _legacy(value)
    except Exception as expected:
        with cooperative_json_scope(), pytest.raises(type(expected)):
            canonical_json_bytes(value)
    else:
        pytest.fail("Fixture must be rejected by historical serializer")


def test_cycles_rejected_and_scope_restored_after_failure():
    value = []
    value.append(value)
    with cooperative_json_scope(), pytest.raises(ValueError):
        canonical_json_sha256(value)
    assert not cooperative_json_active()


def test_cancellation_between_batches_stops_and_does_not_leak_scope():
    calls = 0

    def checkpoint():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise CancelledError()

    with pytest.raises(CancelledError), cooperative_json_scope(checkpoint):
        canonical_json_sha256(list(range(20000)))
    assert calls == 3
    assert not cooperative_json_active()
    assert canonical_json_bytes({"after": True}) == _legacy({"after": True})


def test_session_hash_contracts_are_identical_inside_cooperative_scope():
    from test_run_result_bundle import _result

    from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
    from cervical_imu_lab.services.session_verification import session_verification_scope
    from cervical_imu_lab.services.scientific_figures import _result_sha256

    result = _result()
    expected = (run_result_semantic_sha256(result), _result_sha256(result))
    with session_verification_scope():
        assert (run_result_semantic_sha256(result), _result_sha256(result)) == expected


@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_explicit_ascii_policy_is_preserved(ensure_ascii):
    payload = {"unicode": ["\u00e9\U0001f600", "\n\"\\", "ASCII"]}
    expected = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=ensure_ascii, allow_nan=False
    ).encode("utf-8")
    assert canonical_json_bytes(payload, ensure_ascii=ensure_ascii) == expected
    with cooperative_json_scope():
        assert canonical_json_bytes(payload, ensure_ascii=ensure_ascii) == expected
        expected_sha = hashlib.sha256(expected).hexdigest()
        assert canonical_json_sha256(payload, ensure_ascii=ensure_ascii) == expected_sha


def test_nested_scopes_preserve_both_cancellation_callbacks():
    calls = []
    with cooperative_json_scope(lambda: calls.append("outer")):
        with cooperative_json_scope(lambda: calls.append("inner")):
            canonical_json_sha256([1, 2, 3])
    assert "outer" in calls and "inner" in calls
    assert not cooperative_json_active()


@pytest.mark.parametrize("payload", [
    '[0,-0.0,1.2345678901234567,1e-300,1e300,123456789012345678901234567890,true,null]',
    '{"duplicate":1,"duplicate":2,"text":"\\u00e9\\ud83d\\ude00"}',
    '[NaN,Infinity,-Infinity,1e9999]',
    '[]', '{"nested":[[1,2.0],{"value":false}]}',
])
def test_loading_reader_preserves_standard_decoding(payload):
    expected = json.dumps(json.loads(payload), ensure_ascii=True, allow_nan=True)
    with cooperative_json_scope():
        for raw in (payload, payload.encode(), payload.encode("utf-16")):
            assert json.dumps(cooperative_json_loads(raw), ensure_ascii=True, allow_nan=True) == expected


@pytest.mark.parametrize("payload", ['[1,]', '{"a":}', '[01]', '"unterminated', '[1] extra'])
def test_loading_reader_preserves_parse_errors(payload):
    with pytest.raises(json.JSONDecodeError) as original:
        json.loads(payload)
    with cooperative_json_scope(), pytest.raises(json.JSONDecodeError) as actual:
        cooperative_json_loads(payload)
    assert (actual.value.msg, actual.value.pos) == (original.value.msg, original.value.pos)


def test_loading_reader_cancels_inside_numeric_member_and_preserves_custom_hooks():
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise CancelledError()

    with cooperative_json_scope(cancel), pytest.raises(CancelledError):
        cooperative_json_loads(json.dumps(list(range(10000))))
    assert calls == 3
    options = dict(parse_float=lambda value: ("float", value),
                   parse_int=lambda value: ("int", value), object_pairs_hook=tuple)
    text = '{"a":1,"a":-0.0}'
    with cooperative_json_scope():
        assert cooperative_json_loads(text, **options) == json.loads(text, **options)


def test_loading_reader_preserves_decoder_subclass_defaults():
    class Decoder(json.JSONDecoder):
        def __init__(self, **kwargs):
            kwargs.setdefault("parse_int", lambda raw: "tag:" + raw)
            super().__init__(**kwargs)

    with cooperative_json_scope():
        assert cooperative_json_loads("[1]", cls=Decoder) == json.loads("[1]", cls=Decoder) == ["tag:1"]


@pytest.mark.parametrize("count", [0, 1, 2047, 2048, 2049, 4095, 4096, 4097, 8193])
@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_large_nested_native_sequences_match_full_encoder(count, ensure_ascii):
    row = ([], {}, [0.0, -0.0, 1.7976931348623157e308, 5e-324], "é😀\n\\")
    value = {"z": [row] * count, "a": ([], [None, True, False], {"x": list(range(31))})}
    expected = json.dumps(value, **dict(sort_keys=True, separators=(",", ":"),
                                      ensure_ascii=ensure_ascii, allow_nan=False)).encode()
    with cooperative_json_scope():
        assert canonical_json_bytes(value, ensure_ascii=ensure_ascii) == expected
        assert canonical_json_sha256(value, ensure_ascii=ensure_ascii) == hashlib.sha256(expected).hexdigest()


def test_large_sequences_keep_subclass_and_non_string_key_behavior():
    class ReversedList(list):
        def __iter__(self):
            return reversed(self)

    class ExtraDict(dict):
        def items(self):
            return [*super().items(), ("extra", 3)]

    value = [list(range(5000)), ReversedList([1, 2, 3]), ExtraDict(a=2), {2: "b", 1: "a"}]
    with cooperative_json_scope():
        assert canonical_json_bytes(value) == _legacy(value)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "\ud800", object()])
def test_invalid_tail_after_multiple_native_chunks_never_returns_digest(bad):
    value = [*range(20000), bad]
    with pytest.raises(Exception) as expected:
        _legacy(value)
    with cooperative_json_scope(), pytest.raises(type(expected.value)):
        canonical_json_sha256(value)


def test_cycle_crossing_native_chunk_boundary_is_rejected_but_aliases_are_valid():
    value = list(range(10000))
    child = {"parent": value}
    value.append(child)
    with cooperative_json_scope(), pytest.raises(ValueError, match="Circular"):
        canonical_json_bytes(value)
    shared = [1, 2, [3, 4]]
    value = [shared] * 10000
    with cooperative_json_scope():
        assert canonical_json_bytes(value) == _legacy(value)
