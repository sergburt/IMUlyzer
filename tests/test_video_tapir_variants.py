"""Truthful TAPIR family discovery and one-frame causal inference contracts."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from cervical_imu_lab.video.backends import (
    BootsTAPIROnlineTracker,
    BootsTAPIRTracker,
    TAPIROnlineTracker,
    TAPIRTracker,
)
from cervical_imu_lab.video.backends.neural_protocol import (
    RUNTIME_ROOT_ENV,
    NeuralRuntimeManifest,
    current_worker_script,
    load_runtime_manifest,
)
from cervical_imu_lab.video.backends.neural_worker import _tapir_torch_options, _tapir_torch_pyramid_level
from cervical_imu_lab.video.backends.registry import get_backend, list_backends
from cervical_imu_lab.video.backends.tapir_online import causal_sequence, checkpoint_pyramid_level
from cervical_imu_lab.video.backends.tapnext import TAPNextTracker

VARIANTS = (
    ("tapir", TAPIRTracker),
    ("bootstapir", BootsTAPIRTracker),
    ("tapir_online", TAPIROnlineTracker),
    ("bootstapir_online", BootsTAPIROnlineTracker),
)


def make_manifest(tmp_path, backend_id, *, variant=None, checkpoint_name="test.pt"):
    checkpoint = tmp_path / checkpoint_name
    checkpoint.write_bytes(b"unit test only, not model weights")
    manifest = NeuralRuntimeManifest(
        backend_id=backend_id,
        model_variant=variant or backend_id,
        python_executable=sys.executable,
        worker_script=current_worker_script(),
        repository_root=tmp_path,
        repository_url="https://github.com/google-deepmind/tapnet",
        repository_commit="1" * 40,
        checkpoint_path=checkpoint,
        checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
        device="cpu",
        validated=True,
    )
    directory = tmp_path / backend_id
    directory.mkdir(exist_ok=True)
    path = directory / "manifest.json"
    payload = manifest.public_provenance()
    payload.update(
        python_executable=str(manifest.python_executable),
        worker_script=str(manifest.worker_script),
        repository_root=str(tmp_path),
        checkpoint_path=str(checkpoint),
        validated=True,
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    return NeuralRuntimeManifest.from_path(path)


@pytest.mark.parametrize(("backend_id", "adapter"), VARIANTS)
def test_four_distinct_operational_backends(tmp_path, monkeypatch, backend_id, adapter):
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(tmp_path))
    make_manifest(tmp_path, backend_id)
    choices = {item.id: item for item in list_backends()}
    assert choices[backend_id].available
    assert isinstance(get_backend(backend_id), adapter)
    assert get_backend(backend_id).backend_id == backend_id
    for other_id, _ in VARIANTS:
        if other_id != backend_id:
            assert not choices[other_id].available


@pytest.mark.parametrize(("backend_id", "adapter"), VARIANTS)
def test_adapter_rejects_other_weights_identity(tmp_path, backend_id, adapter):
    wrong_variant = "bootstapir" if backend_id == "tapir" else "tapir"
    manifest = make_manifest(tmp_path, backend_id, variant=wrong_variant)
    with pytest.raises(ValueError, match="requires runtime variant"):
        adapter(runtime=manifest)


def test_legacy_boots_manifest_is_only_boots_and_stays_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(tmp_path))
    original = make_manifest(tmp_path, "tapir", variant="bootstapir")
    before = original.manifest_path.read_bytes()
    choices = {item.id: item for item in list_backends()}
    assert not choices["tapir"].available
    assert choices["bootstapir"].available
    selected = get_backend("BootsTAPIR")
    assert isinstance(selected, BootsTAPIRTracker)
    assert selected.runtime.backend_id == "bootstapir"
    assert selected.runtime.checkpoint_sha256 == original.checkpoint_sha256
    assert selected.runtime.manifest_path == original.manifest_path
    assert original.manifest_path.read_bytes() == before
    assert load_runtime_manifest("tapir_online") is None
    assert load_runtime_manifest("bootstapir_online") is None


@pytest.mark.parametrize("backend_id", ["tapir_online", "bootstapir_online"])
def test_online_human_label_resolves_without_offline_alias(tmp_path, monkeypatch, backend_id):
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(tmp_path))
    make_manifest(tmp_path, backend_id)
    label = "BootsTAPIR Online / causal" if backend_id.startswith("boots") else "TAPIR Online / causal"
    assert get_backend(label).backend_id == backend_id


def test_tapnext_display_is_only_plus_plus_and_id_stable():
    assert TAPNextTracker.display_name == "TAPNext++"
    assert TAPNextTracker.backend_id == "tapnext"
    assert next(item for item in list_backends() if item.id == "tapnext").display_name == "TAPNext++"


@pytest.mark.parametrize("resolution", [256, 512])
@pytest.mark.parametrize("backend_id", ["tapir", "bootstapir", "bootstapir_online"])
def test_torch_model_architecture_is_variant_specific(tmp_path, backend_id, resolution):
    manifest = make_manifest(tmp_path, backend_id, checkpoint_name="causal_bootstapir_checkpoint.pt")
    manifest = replace(manifest, model_options={"resolution": resolution})
    causal, boots, actual_resolution, _ = _tapir_torch_options(manifest)
    assert causal == (backend_id == "bootstapir_online")
    assert boots == (backend_id != "tapir")
    assert actual_resolution == resolution


def test_online_cannot_silently_load_offline_checkpoint(tmp_path):
    manifest = make_manifest(tmp_path, "bootstapir_online", checkpoint_name="bootstapir_checkpoint_v2.pt")
    with pytest.raises(ValueError, match="causal_bootstapir_checkpoint.pt"):
        _tapir_torch_options(manifest)


def test_torch_rejects_unknown_resolution(tmp_path):
    manifest = make_manifest(tmp_path, "tapir")
    with pytest.raises(ValueError, match="256 or 512"):
        _tapir_torch_options(replace(manifest, model_options={"resolution": 384}))


@pytest.mark.parametrize("level", [0, 1])
def test_jax_checkpoint_architecture_derived_from_weight_shape(level):
    params = {"tapir_model/pips_mlp_mixer/linear": {"w": np.zeros((388 + 49 * (level + 2), 512))}}
    assert checkpoint_pyramid_level(params) == level


def test_jax_checkpoint_unrecognized_shape_is_not_guessed():
    with pytest.raises(ValueError, match="unrecognized"):
        checkpoint_pyramid_level({"tapir_model/pips_mlp_mixer/linear": {"w": np.zeros((7, 8))}})


@pytest.mark.parametrize("level", [0, 1])
def test_torch_checkpoint_architecture_derived_from_weight_shape(level):
    state = {"torch_pips_mixer.linear.weight": np.zeros((512, 388 + 49 * (level + 2)))}
    assert _tapir_torch_pyramid_level(state) == level


@pytest.mark.parametrize("shape", [(512, 7), (16, 486), (512, 584)])
def test_torch_checkpoint_unrecognized_shape_is_not_guessed(shape):
    with pytest.raises(ValueError, match="unrecognized|unsupported"):
        _tapir_torch_pyramid_level({"torch_pips_mixer.linear.weight": np.zeros(shape)})


def test_causal_scheduler_has_first_frame_only_query_and_prefix_invariance():
    def run(values):
        events = []

        def prepare(index):
            events.append(("prepare", index))
            return np.full((1, 1, 2, 2, 3), values[index])

        def initialize(frame):
            assert frame.shape[:2] == (1, 1)
            events.append(("query", int(frame[0, 0, 0, 0, 0])))
            return 100, 0

        def predict(frame, query, state):
            assert frame.shape[:2] == (1, 1)
            value = int(frame[0, 0, 0, 0, 0])
            events.append(("predict", value))
            state += value
            return np.full((16, 2), query + state), np.ones(16), state

        return causal_sequence(len(values), prepare, initialize, predict), events

    (full, scores), events = run([1, 2, 3, 99])
    (prefix, _), _ = run([1, 2, 3])
    (changed, _), _ = run([1, 2, 3, -99])
    np.testing.assert_array_equal(full[:3], prefix)
    np.testing.assert_array_equal(full[:3], changed[:3])
    assert scores.shape == (4, 16)
    assert events[:3] == [("prepare", 0), ("query", 1), ("predict", 1)]
    assert [e for e in events if e[0] == "query"] == [("query", 1)]


def test_causal_scheduler_copies_reused_prediction_buffers():
    xy, confidence = np.zeros((16, 2)), np.zeros(16)

    def predict(frame, features, state):
        xy[:] = frame
        confidence[:] = frame / 10
        return xy, confidence, state

    tracks, scores = causal_sequence(3, lambda i: i, lambda _: (None, None), predict)
    np.testing.assert_array_equal(tracks[:, 0, 0], [0, 1, 2])
    np.testing.assert_allclose(scores[:, 0], [0, 0.1, 0.2])
