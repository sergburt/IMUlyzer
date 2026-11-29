"""Real isolated processes, descendant file locks and non-masking cleanup."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_video_neural_acceptance import SUCCESS_WORKER, _ipc_request, _runtime_manifest
from test_video_tapnext_corrections import edges

from cervical_imu_lab.video.backends import neural, neural_lifecycle as life, neural_worker
from cervical_imu_lab.video.backends.tapnext_corrections import build_correction_payload, correction_schedule


def budget_request():
    indices = np.arange(10, 15)
    initial = edges()
    payload = build_correction_payload(initial, {12: (replace(initial[0], frame_index=12),)},
                                       indices, (96, 128), 8.)
    return SimpleNamespace(frame_shape=(5, 96, 128, 3), frame_indices=indices,
                           backend_id="tapnext", tapnext_corrections=payload)


def test_budget_counts_actual_forward_reverse_frame_work_without_mutating_runtime():
    request = budget_request()
    options = {"timeout_s": 3600.}
    budget = life.runtime_budget(SimpleNamespace(model_options=options), request)
    schedule = correction_schedule(request.tapnext_corrections, request.frame_indices)
    assert budget["scheduled_passes"] == 1 + len(schedule) == 4
    assert budget["scheduled_frame_evaluations"] == 14
    assert budget["timeout_s"] == 10080.
    assert options == {"timeout_s": 3600.}
    request.tapnext_corrections = None
    assert life.runtime_budget(SimpleNamespace(model_options=options), request)["timeout_s"] == 3600.


def test_explicit_total_deadline_is_respected():
    budget = life.runtime_budget(SimpleNamespace(model_options={"timeout_s": 3600., "total_timeout_s": 90.}),
                                 budget_request())
    assert budget["timeout_s"] == 90. and budget["explicit_total_override"]


@pytest.mark.parametrize("option", ["timeout_s", "total_timeout_s"])
@pytest.mark.parametrize("value", [-1, 0, float("nan"), float("inf")])
def test_invalid_budgets_rejected_before_launch(tmp_path, monkeypatch, option, value):
    runtime = _runtime_manifest(tmp_path, "raise AssertionError('must not execute')")
    runtime = replace(runtime, model_options={"timeout_s": 2., option: value})
    monkeypatch.setattr(neural.subprocess, "Popen", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(ValueError, match="timeout"):
        neural.IsolatedNeuralRuntimeClient(runtime)(_ipc_request(tmp_path, runtime))


# Child intentionally holds the same sort of memory-mapped spool as the model.
# All processes/files below belong solely to this synthetic test request.
LOCKING_WORKER = r'''
import argparse, json, subprocess, sys, time
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--request')
request = json.loads(Path(parser.parse_args().request).read_text())
child = """
import mmap, sys, time
from pathlib import Path
with open(sys.argv[1], 'r+b') as stream:
    with mmap.mmap(stream.fileno(), 0) as mapped:
        Path(sys.argv[2]).write_text('locked')
        time.sleep(30)
"""
process = subprocess.Popen([sys.executable, '-c', child, request['frames_path'],
                            str(Path(request['output_directory']) / 'child.ready')])
process.wait()
'''


@pytest.mark.parametrize("action", ["timeout", "cancel", "callback_error"])
def test_worker_tree_releases_descendant_spool_lock(tmp_path, action):
    runtime = _runtime_manifest(tmp_path, LOCKING_WORKER, timeout_s=2. if action == "timeout" else 10.)
    request = _ipc_request(tmp_path, runtime)
    ready = request.output_directory / "child.ready"
    def cancelled():
        if ready.exists() and action == "callback_error":
            raise RuntimeError("synthetic callback failure")
        return ready.exists() and action == "cancel"
    expected = {"timeout": TimeoutError, "cancel": neural.NeuralTrackingCancelled,
                "callback_error": RuntimeError}[action]
    with pytest.raises(expected):
        neural.IsolatedNeuralRuntimeClient(runtime)(request, cancelled=cancelled)
    assert ready.exists(), "The real child must acquire its mapping before testing shutdown"
    # Windows refuses this unlink if the orphan model still owns its mapping.
    request.frames_path.unlink()
    assert not request.frames_path.exists()
    assert not (request.output_directory / "response.json").exists()


def test_noisy_worker_cannot_deadlock_on_unread_pipes(tmp_path):
    runtime = _runtime_manifest(tmp_path,
        "import sys\nsys.stdout.write('o' * 1000000)\nsys.stdout.flush()\n"
        "sys.stderr.write('e' * 1000000)\nsys.stderr.flush()\n" + SUCCESS_WORKER, timeout_s=10.)
    prediction = neural.IsolatedNeuralRuntimeClient(runtime)(_ipc_request(tmp_path, runtime))
    assert prediction.tracks_xy.shape == (2, 16, 2)
    assert prediction.metadata["runtime_budget"]["timeout_s"] == 10.


def test_original_runtime_error_survives_cleanup_failure(monkeypatch):
    original = life.cleanup_spool
    paths = []
    def locked(path):
        paths.append(path)
        raise PermissionError("[WinError 32] simulated remaining lock")
    monkeypatch.setattr(life, "cleanup_spool", locked)
    failure = TimeoutError("TAPNext exceeded the declared runtime limit")
    try:
        with pytest.raises(TimeoutError) as raised:
            with life.frame_spool("test"):
                raise failure
        assert raised.value is failure
        assert "WinError 32" in raised.value.__notes__[0]
        assert "Temporary tracking files retained" in raised.value.__notes__[0]
    finally:
        for path in paths:
            original(path)


def test_cleanup_retries_transient_lock_and_removes_only_owned_spool(tmp_path, monkeypatch):
    owned = tmp_path / "owned"
    owned.mkdir()
    sibling = tmp_path / "keep"
    sibling.mkdir()
    original = life.shutil.rmtree
    attempts = []
    def flaky(path):
        attempts.append(path)
        if len(attempts) < 3:
            raise PermissionError("transient sharing lock")
        original(path)
    monkeypatch.setattr(life.shutil, "rmtree", flaky)
    monkeypatch.setattr(life.time, "sleep", lambda _: None)
    life.cleanup_spool(owned)
    assert attempts == [owned] * 3 and not owned.exists() and sibling.is_dir()


def test_success_is_not_discarded_when_cleanup_stays_locked(monkeypatch, caplog):
    cleanup = life.cleanup_spool
    def locked(_):
        raise PermissionError("remaining sharing lock")
    monkeypatch.setattr(life, "cleanup_spool", locked)
    with life.frame_spool("test") as path:
        result = "complete measurement"
    try:
        assert result == "complete measurement"
        assert "Temporary tracking files retained" in caplog.text
        assert str(path) in caplog.text
    finally:
        cleanup(path)


@pytest.mark.parametrize("fail", [False, True])
def test_worker_closes_memmap_on_every_exit(tmp_path, monkeypatch, fail):
    frames = np.memmap(tmp_path / "mapped.bin", mode="w+", dtype=np.uint8, shape=(2, 4, 4, 3))
    monkeypatch.setattr(neural_worker, "_load_request", lambda _: ({}, None, frames))
    def run(*args):
        if fail:
            raise ValueError("model failed")
    monkeypatch.setattr(neural_worker, "_run_loaded_request", run)
    if fail:
        with pytest.raises(ValueError, match="model failed"):
            neural_worker.run_request(Path("unused"))
    else:
        neural_worker.run_request(Path("unused"))
    assert frames._mmap.closed
    (tmp_path / "mapped.bin").unlink()
