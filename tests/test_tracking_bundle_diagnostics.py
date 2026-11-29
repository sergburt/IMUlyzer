from concurrent.futures import CancelledError
from threading import Event

import numpy as np
import pytest

from cervical_imu_lab.persistence import tracking_bundle as bundle
from cervical_imu_lab.services.session_verification import session_verification_scope


def test_reader_reports_exclusive_phases_and_sizes_without_values(tmp_path, monkeypatch):
    value = {"private source": [[float(i), i + .5] for i in range(3000)],
             "array": np.arange(32, dtype=np.int16)}
    path = bundle.save_tracking_bundle(value, tmp_path / "private-name.zip")
    events = []
    monkeypatch.setattr(bundle, "loading_event", lambda label, **data: events.append((label, data)))
    restored = bundle.load_tracking_bundle(path)
    assert restored["private source"] == value["private source"]
    np.testing.assert_array_equal(restored["array"], value["array"])
    label, metrics = events[-1]
    assert label == "Result artifact read statistics" and metrics["completed"]
    for phase in ("read_decompress", "json_decode", "checksum", "sequence_validation",
                  "array_decode", "canonicalization", "sequence_copy", "graph_reconstruction"):
        assert metrics["phase_seconds"][phase] >= 0
    assert sum(metrics["phase_seconds"].values()) <= metrics["elapsed_seconds"] + .0001
    assert metrics["counts"]["decoded_nodes"] > 0
    assert metrics["counts"]["stored_bytes"] >= metrics["counts"]["compressed_bytes"]
    assert "private" not in str(metrics)


def test_cancelled_reader_preserves_archive_and_can_retry(tmp_path, monkeypatch):
    value = [[float(i), i + .5] for i in range(3000)]
    path = bundle.save_tracking_bundle(value, tmp_path / "result.zip")
    before = path.read_bytes()
    original = bundle._packed_sequence_profile
    stop = Event()
    events = []

    def cancel_inside_sequence(*args, **kwargs):
        stop.set()
        return original(*args, **kwargs)

    monkeypatch.setattr(bundle, "_packed_sequence_profile", cancel_inside_sequence)
    monkeypatch.setattr(bundle, "loading_event", lambda label, **data: events.append(data))
    with session_verification_scope(cancel=stop), pytest.raises(CancelledError):
        bundle.load_tracking_bundle(path)
    assert events[-1]["completed"] is False
    assert path.read_bytes() == before
    monkeypatch.setattr(bundle, "_packed_sequence_profile", original)
    assert bundle.load_tracking_bundle(path) == value


@pytest.mark.parametrize("container", [list, tuple])
def test_copy_large_sequence_checks_cancellation_between_blocks(container):
    calls = 0

    def checkpoint():
        nonlocal calls
        calls += 1
        if calls == 3:
            raise CancelledError()

    with pytest.raises(CancelledError):
        bundle._copy_packed_sequence(list(range(8000)), container, checkpoint=checkpoint)
    assert calls == 3
