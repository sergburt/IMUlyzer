"""Model-window checkpoint identity stays bound across the isolated IPC boundary."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from cervical_imu_lab.video.backends import neural, neural_worker
from cervical_imu_lab.video.backends.neural_protocol import (
    NeuralInferenceRequest,
    NeuralRuntimeManifest,
    current_worker_script,
    with_model_input_resolution,
)


def manifest(tmp_path, *, backend="tapnext", resolution=256, custom=False, checkpoint_bytes=None):
    checkpoint = tmp_path / f"weights-{backend}-{resolution}.pt"
    checkpoint.write_bytes(checkpoint_bytes or f"test-{backend}-{resolution}".encode())
    worker = current_worker_script()
    if custom:
        worker = tmp_path / "custom.py"
        worker.write_text("# trusted test worker\n", encoding="utf-8")
    name = "manifest-512.json" if resolution == 512 else "manifest.json"
    result = NeuralRuntimeManifest(
        backend_id=backend,
        model_variant="tapnextpp" if backend == "tapnext" else backend,
        python_executable=Path(sys.executable),
        worker_script=worker,
        repository_root=tmp_path,
        repository_url="https://github.com/google-deepmind/tapnet",
        repository_commit="1" * 40,
        checkpoint_path=checkpoint,
        checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
        device="cpu",
        validated=True,
        model_options={"resolution": resolution, "timeout_s": 20},
        manifest_path=tmp_path / name,
    )
    result.manifest_path.write_text(json.dumps(result.serializable_payload()), encoding="utf-8")
    return result


def request(tmp_path, runtime, *, resolution=None):
    frames_path = tmp_path / "frames.bin"
    frames_path.write_bytes(bytes(2 * 12 * 16 * 3))
    return NeuralInferenceRequest(
        backend_id=runtime.backend_id,
        manifest_path=runtime.manifest_path,
        frames_path=frames_path,
        frame_shape=(2, 12, 16, 3),
        query_points_xy=np.column_stack([np.arange(16), np.ones(16)]),
        frame_indices=np.array([4, 5]),
        timestamps_s=np.array([0.1, 0.2]),
        output_directory=tmp_path / "output",
        model_input_resolution=resolution,
    )


def fake_process(monkeypatch, *, before_load=None, alter_metadata=None, attest=True):
    seen = {}

    class Process:
        returncode = 0

        def poll(self):
            return self.returncode

        def communicate(self):
            return "", ""

    def launch(command, **kwargs):
        path = Path(command[-1])
        raw_request = json.loads(path.read_text(encoding="utf-8"))
        seen.update(command=command, request=raw_request, kwargs=kwargs)
        if before_load:
            before_load(raw_request)
        payload, runtime, _ = neural_worker._load_request(path)
        seen["runtime"] = runtime
        tracks = np.broadcast_to(payload["query_points_xy"], (2, 16, 2)).copy()
        neural_worker._write_success(payload, tracks, np.ones((2, 16), bool), np.ones((2, 16)), {})
        output_path = payload["output_directory"] / "response.json"
        response = json.loads(output_path.read_text(encoding="utf-8"))
        if not attest:
            response["metadata"] = {}
        if alter_metadata:
            alter_metadata(response["metadata"])
        output_path.write_text(json.dumps(response), encoding="utf-8")
        return Process()

    monkeypatch.setattr(neural.subprocess, "Popen", launch)
    return seen


@pytest.mark.parametrize("resolution", [256, 512])
@pytest.mark.parametrize("backend", ["tapir", "bootstapir", "tapir_online", "bootstapir_online"])
def test_tapir_window_override_is_nondestructive(tmp_path, backend, resolution):
    original = manifest(tmp_path, backend=backend)
    original_bytes = original.manifest_path.read_bytes()
    selected = with_model_input_resolution(original, resolution)
    assert selected.model_options["resolution"] == resolution
    assert selected.checkpoint_sha256 == original.checkpoint_sha256
    assert original.model_options["resolution"] == 256
    assert original.manifest_path.read_bytes() == original_bytes


def test_tapnext_512_requires_matching_distinct_companion(tmp_path):
    original = manifest(tmp_path)
    with pytest.raises(ValueError, match="not installed"):
        with_model_input_resolution(original, 512)
    manifest(tmp_path, resolution=512, checkpoint_bytes=original.checkpoint_path.read_bytes())
    with pytest.raises(ValueError, match="distinct trained"):
        with_model_input_resolution(original, 512)
    companion = manifest(tmp_path, resolution=512)
    selected = with_model_input_resolution(original, 512)
    assert selected.checkpoint_sha256 == companion.checkpoint_sha256
    assert selected.manifest_path == companion.manifest_path
    assert with_model_input_resolution(selected, 256).checkpoint_sha256 == original.checkpoint_sha256


@pytest.mark.parametrize("backend", ["tapnext_base", "bootstapnext"])
def test_original_tapnext_variants_native_window_only(tmp_path, backend):
    original = manifest(tmp_path, backend=backend)
    baseline = original.manifest_path.read_bytes()
    assert with_model_input_resolution(original, None) is original
    selected = with_model_input_resolution(original, 256)
    assert selected.checkpoint_sha256 == original.checkpoint_sha256
    with pytest.raises(ValueError, match="only its native 256"):
        with_model_input_resolution(original, 512)
    assert original.manifest_path.read_bytes() == baseline
    invalid = replace(original, model_options={"resolution": 512})
    with pytest.raises(ValueError, match="must declare its native 256"):
        with_model_input_resolution(invalid, None)


def test_tapnext_companion_rejects_wrong_resolution(tmp_path):
    original = manifest(tmp_path)
    companion = manifest(tmp_path, resolution=512)
    payload = companion.serializable_payload()
    payload["model_options"]["resolution"] = 256
    companion.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="does not declare"):
        with_model_input_resolution(original, 512)


def test_request_default_omits_new_keys_and_explicit_serializes_both(tmp_path):
    runtime = manifest(tmp_path)
    original = request(tmp_path, runtime)
    path = original.write_json(tmp_path / "request.json")
    payload = json.loads(path.read_text())
    assert "model_input_resolution" not in payload
    assert "expected_runtime_manifest_sha256" not in payload
    baseline = path.read_bytes()
    replace(original, model_input_resolution=None, expected_runtime_manifest_sha256=None).write_json(path)
    assert path.read_bytes() == baseline
    replace(original, model_input_resolution=512, expected_runtime_manifest_sha256="a" * 64).write_json(path)
    payload = json.loads(path.read_text())
    assert payload["model_input_resolution"] == 512
    assert payload["expected_runtime_manifest_sha256"] == "a" * 64


@pytest.mark.parametrize("resolution", [None, 256, 512])
def test_client_worker_bind_exact_checkpoint_and_preserve_registered_provenance(
    tmp_path, monkeypatch, resolution,
):
    original = manifest(tmp_path)
    companion = manifest(tmp_path, resolution=512)
    seen = fake_process(monkeypatch)
    req = request(tmp_path, original, resolution=resolution)
    prediction = neural.IsolatedNeuralRuntimeClient(original)(req)
    expected = companion if resolution == 512 else original
    assert seen["runtime"].checkpoint_sha256 == expected.checkpoint_sha256
    assert seen["runtime"].manifest_path.name == "runtime-bound.json"
    assert seen["request"]["expected_runtime_manifest_sha256"] == sha256(
        seen["runtime"].manifest_path.read_bytes()
    ).hexdigest()
    assert prediction.metadata["effective_runtime"]["checkpoint_sha256"] == expected.checkpoint_sha256
    assert prediction.metadata["effective_runtime"]["manifest_path"] == str(expected.manifest_path)
    assert prediction.metadata["runtime_attestation_status"] == "bound_manifest_and_checkpoint_verified"


@pytest.mark.parametrize("field", ["backend_id", "manifest_path"])
def test_client_rejects_request_redirect_before_launch(tmp_path, monkeypatch, field):
    runtime = manifest(tmp_path)
    req = request(tmp_path, runtime)
    wrong = {"backend_id": "tapir", "manifest_path": tmp_path / "different.json"}[field]
    monkeypatch.setattr(neural.subprocess, "Popen", lambda *a, **kw: pytest.fail("must not launch"))
    with pytest.raises(ValueError, match="does not match"):
        neural.IsolatedNeuralRuntimeClient(runtime)(replace(req, **{field: wrong}))


def test_registered_manifest_change_does_not_redirect_bound_request(tmp_path, monkeypatch):
    runtime = manifest(tmp_path)

    def change_registered(_):
        runtime.manifest_path.write_text("not JSON anymore", encoding="utf-8")

    fake_process(monkeypatch, before_load=change_registered)
    prediction = neural.IsolatedNeuralRuntimeClient(runtime)(request(tmp_path, runtime))
    assert prediction.metadata["effective_runtime"]["checkpoint_sha256"] == runtime.checkpoint_sha256


def test_worker_rejects_changed_snapshot_before_parsing(tmp_path, monkeypatch):
    runtime = manifest(tmp_path)

    def change_snapshot(payload):
        Path(payload["manifest_path"]).write_bytes(b"not JSON anymore")

    fake_process(monkeypatch, before_load=change_snapshot)
    with pytest.raises(ValueError, match="snapshot SHA-256 mismatch"):
        neural.IsolatedNeuralRuntimeClient(runtime)(request(tmp_path, runtime))


def test_worker_rechecks_checkpoint_after_client_verified_it(tmp_path, monkeypatch):
    runtime = manifest(tmp_path)

    def change_checkpoint(_):
        runtime.checkpoint_path.write_bytes(b"changed checkpoint with new length")

    fake_process(monkeypatch, before_load=change_checkpoint)
    with pytest.raises(ValueError, match="checkpoint SHA-256 mismatch"):
        neural.IsolatedNeuralRuntimeClient(runtime)(request(tmp_path, runtime))


@pytest.mark.parametrize(
    "field", ["runtime_identity", "runtime_manifest_sha256", "checkpoint_sha256_verified"],
)
def test_client_rejects_worker_attestation_mismatch(tmp_path, monkeypatch, field):
    runtime = manifest(tmp_path)
    fake_process(monkeypatch, alter_metadata=lambda metadata: metadata.update({field: "wrong"}))
    with pytest.raises(RuntimeError, match="runtime identity"):
        neural.IsolatedNeuralRuntimeClient(runtime)(request(tmp_path, runtime))


def test_standard_worker_cannot_silently_skip_attestation(tmp_path, monkeypatch):
    runtime = manifest(tmp_path)
    fake_process(monkeypatch, attest=False)
    with pytest.raises(RuntimeError, match="runtime identity"):
        neural.IsolatedNeuralRuntimeClient(runtime)(request(tmp_path, runtime))


def test_trusted_custom_worker_is_explicitly_nonattested(tmp_path, monkeypatch):
    runtime = manifest(tmp_path, custom=True)
    fake_process(monkeypatch, attest=False)
    prediction = neural.IsolatedNeuralRuntimeClient(runtime)(request(tmp_path, runtime))
    assert prediction.metadata["runtime_attestation_status"] == "custom_worker_not_attested"
    assert "effective_runtime" not in prediction.metadata
    assert prediction.metadata["submitted_runtime"]["checkpoint_sha256"] == runtime.checkpoint_sha256


def test_custom_worker_cannot_silently_ignore_explicit_resolution(tmp_path, monkeypatch):
    runtime = manifest(tmp_path, custom=True)
    fake_process(monkeypatch, attest=False)
    with pytest.raises(RuntimeError, match="runtime identity"):
        neural.IsolatedNeuralRuntimeClient(runtime)(request(tmp_path, runtime, resolution=256))


def test_timeout_uses_selected_companion_not_base(tmp_path, monkeypatch):
    original = manifest(tmp_path)
    companion = manifest(tmp_path, resolution=512)
    payload = companion.serializable_payload()
    payload["model_options"]["timeout_s"] = -1
    companion.manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    class Process:
        def kill(self):
            pass

    monkeypatch.setattr(neural.subprocess, "Popen", lambda *a, **kw: Process())
    with pytest.raises(ValueError, match="timeout"):
        neural.IsolatedNeuralRuntimeClient(original)(request(tmp_path, original, resolution=512))
