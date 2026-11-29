"""Methods manifests keep historical JSON bytes under cooperative verification."""

import json
from concurrent.futures import CancelledError
from dataclasses import replace
from hashlib import sha256

import pytest
from test_imu_comparison_specs import _configuration, _manifest

from cervical_imu_lab.estimation.comparison_specs import (
    EvidenceDigest,
    EvidenceSnapshot,
    OrientationEstimator,
    _canonical_bytes,
    canonical_sha256,
)
from cervical_imu_lab.persistence.canonical_json import cooperative_json_scope


def old_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def test_nested_methods_evidence_matches_native_bytes_and_manifest_identity():
    payload = {"schema": "fixture.v1", "unicode": "Rīga 🧪", "observations": [
        [float(index) / 7, -0.0, None, True] for index in range(4000)]}
    expected = old_bytes(payload)
    snapshot = EvidenceSnapshot("fixture:tracking", expected.decode("utf-8"))
    original = _manifest(_configuration(), (_configuration(
        orientation=OrientationEstimator.OFFLINE_VQF_6D),))
    manifest = replace(original, evidence_snapshots=(snapshot,),
                       sources=(*original.sources, EvidenceDigest(snapshot.name, snapshot.sha256)))
    manifest_expected = sha256(old_bytes(manifest.to_dict(include_identity=False))).hexdigest()
    checks = []
    with cooperative_json_scope(lambda: checks.append(True)):
        assert _canonical_bytes(payload) == expected
        assert canonical_sha256(payload) == sha256(expected).hexdigest()
        assert EvidenceSnapshot.from_dict(snapshot.to_dict()) == snapshot
        assert manifest.manifest_sha256 == manifest_expected
    assert len(checks) > 3


@pytest.mark.parametrize("value", [float("nan"), float("inf"), {"bad": object()}, {1: 2, "x": 3}])
def test_invalid_methods_canonical_values_still_rejected(value):
    with pytest.raises((ValueError, TypeError)) as native:
        old_bytes(value)
    with cooperative_json_scope(), pytest.raises(type(native.value)):
        canonical_sha256(value)


def test_methods_hash_cancellation_returns_no_digest():
    checks = 0

    def stop():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise CancelledError()

    with cooperative_json_scope(stop), pytest.raises(CancelledError):
        canonical_sha256(list(range(10000)))
