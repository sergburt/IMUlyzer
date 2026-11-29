"""Separate original TAPNext identities, complete loading and causal scheduling."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.video.backends import BootsTAPNextTracker, TAPNextBaseTracker, TAPNextTracker
from cervical_imu_lab.video.backends.neural_protocol import (
    RUNTIME_ROOT_ENV,
    NeuralRuntimeManifest,
    current_worker_script,
)
from cervical_imu_lab.video.backends.neural_worker import _run_tapnext_original
from cervical_imu_lab.video.backends.registry import get_backend, list_backends
from cervical_imu_lab.video.backends.tapir import TAPIRTracker
from cervical_imu_lab.video.backends.tapnext_original import (
    OFFICIAL_CHECKPOINT_SHA256,
    ORIGINAL_VARIANTS,
    original_causal_sequence,
    original_checkpoint_schema,
    original_query_points_tyx,
    original_tracks_to_source_xy,
    validate_original_checkpoint_arrays,
    validate_original_runtime,
)

VARIANTS = [
    ("tapnext_base", "tapnext", TAPNextBaseTracker, "TAPNext Online / causal"),
    ("bootstapnext", "bootstapnext", BootsTAPNextTracker, "BootsTAPNext Online / causal"),
]


def runtime(tmp_path, backend):
    directory = tmp_path / backend
    directory.mkdir()
    checkpoint = directory / ORIGINAL_VARIANTS[backend][1]
    checkpoint.write_bytes(b"unit fixture only; never an executable checkpoint")
    result = NeuralRuntimeManifest(
        backend_id=backend,
        model_variant=ORIGINAL_VARIANTS[backend][0],
        python_executable=Path(sys.executable),
        worker_script=current_worker_script(),
        repository_root=tmp_path,
        repository_url="https://github.com/google-deepmind/tapnet",
        repository_commit="1" * 40,
        checkpoint_path=checkpoint,
        checkpoint_sha256=OFFICIAL_CHECKPOINT_SHA256[backend],
        device="cpu",
        validated=True,
        manifest_path=directory / "manifest.json",
    )
    result.manifest_path.write_text(json.dumps(result.serializable_payload()), encoding="utf-8")
    return result


@pytest.mark.parametrize(("backend", "variant", "adapter", "label"), VARIANTS)
def test_distinct_original_variants_and_exact_dropdown_labels(
    tmp_path, monkeypatch, backend, variant, adapter, label,
):
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(tmp_path))
    runtime(tmp_path, backend)
    choices = {item.id: item for item in list_backends()}
    assert choices[backend].available
    assert choices[backend].display_name == label
    assert isinstance(get_backend(backend), adapter)
    assert get_backend(label).backend_id == backend
    assert get_backend(backend).runtime.model_variant == variant
    assert not choices["tapnext"].available


def test_existing_tapnext_id_and_correction_class_stay_plus_plus(tmp_path, monkeypatch):
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(tmp_path))
    assert TAPNextTracker.backend_id == "tapnext"
    assert TAPNextTracker.display_name == "TAPNext++"
    assert TAPIRTracker.display_name == "TAPIR Offline"
    assert get_backend("TAPIR Offline").backend_id == "tapir"
    assert get_backend("TAPIR").backend_id == "tapir"


@pytest.mark.parametrize(("backend", "variant", "adapter", "label"), VARIANTS)
def test_original_adapters_reject_wrong_identity_and_512_default(
    tmp_path, backend, variant, adapter, label,
):
    original = runtime(tmp_path, backend)
    with pytest.raises(ValueError, match="native 256"):
        adapter(runtime=replace(original, model_options={"resolution": 512}))
    with pytest.raises(ValueError, match="must match"):
        adapter(runtime=replace(original, model_variant="tapnextpp"))
    with pytest.raises(ValueError, match="SHA-256"):
        adapter(runtime=replace(original, checkpoint_sha256="0" * 64))


@pytest.mark.parametrize("backend", ["tapnext_base", "bootstapnext"])
def test_worker_rejects_invalid_original_runtime_before_optional_imports(tmp_path, backend):
    original = runtime(tmp_path, backend)
    invalid = replace(original, model_options={"resolution": 512})
    with pytest.raises(ValueError, match="native 256"):
        _run_tapnext_original(np.zeros((1, 4, 8, 3)), np.zeros((16, 2)), invalid)


@pytest.mark.parametrize("adapter", [TAPNextBaseTracker, BootsTAPNextTracker])
def test_original_adapters_do_not_accept_plus_plus_reviewed_corrections(adapter):
    tracker = adapter(predictor=lambda *a, **kw: pytest.fail("must not infer"))
    with pytest.raises(ValueError, match=r"only by TAPNext\+\+"):
        tracker.track([], [], reviewed_keyframes={3: [object()]})
    with pytest.raises(ValueError, match=r"only by TAPNext\+\+"):
        tracker.track([], [], _reviewed_keyframes={3: [object()]})


def test_original_weights_cannot_be_relabelled_as_boots(tmp_path):
    original = runtime(tmp_path, "tapnext_base")
    renamed_path = original.checkpoint_path.with_name("bootstapnext_ckpt.npz")
    renamed_path.write_bytes(original.checkpoint_path.read_bytes())
    relabelled = replace(
        original, backend_id="bootstapnext", model_variant="bootstapnext", checkpoint_path=renamed_path,
    )
    with pytest.raises(ValueError, match="SHA-256"):
        validate_original_runtime(relabelled)


def fake_model(*, extra_parameter=False, extra_buffer=False):
    shapes = {
        "lin_proj.weight": (768, 3, 8, 8), "lin_proj.bias": (768,),
        "mask_token": (1, 1, 1, 768), "point_query_token": (1, 1, 1, 768),
        "unknown_token": (1, 1, 768), "image_pos_emb": (1, 1024, 768),
        "encoder_norm.weight": (768,), "encoder_norm.bias": (768,),
    }
    blocks = []
    for index in range(12):
        prefix = f"blocks.{index}"
        ssm_parameter = SimpleNamespace(shape=(4, 3))
        shapes[f"{prefix}.ssm_block.linear.weight"] = ssm_parameter.shape
        blocks.append(SimpleNamespace(ssm_block=SimpleNamespace(
            named_parameters=lambda parameter=ssm_parameter: [("linear.weight", parameter)],
        )))
        for norm in ("ln_1", "ln_2"):
            for field in ("weight", "bias"):
                shapes[f"{prefix}.vit_block.{norm}.{field}"] = (768,)
        shapes.update({
            f"{prefix}.vit_block.mlp.0.weight": (3072, 768),
            f"{prefix}.vit_block.mlp.0.bias": (3072,),
            f"{prefix}.vit_block.mlp.3.weight": (768, 3072),
            f"{prefix}.vit_block.mlp.3.bias": (768,),
            f"{prefix}.vit_block.self_attention.in_proj_weight": (2304, 768),
            f"{prefix}.vit_block.self_attention.in_proj_bias": (2304,),
            f"{prefix}.vit_block.self_attention.out_proj.weight": (768, 768),
            f"{prefix}.vit_block.self_attention.out_proj.bias": (768,),
        })
    for head, output_width in (("visible_head", 1), ("coordinate_head", 512)):
        for index, shape in ((0, (256, 768)), (1, (256,)), (3, (256, 256)), (4, (256,)),
                             (6, (output_width, 256))):
            shapes[f"{head}.{index}.weight"] = shape
            shapes[f"{head}.{index}.bias"] = (shape[0],)
    if extra_parameter:
        shapes["new_unmapped_parameter"] = (3,)
    buffers = [("query_pos_embed", SimpleNamespace(shape=(1, 65536, 768)))]
    if extra_buffer:
        buffers.append(("unmapped_learned_buffer", SimpleNamespace(shape=(4,))))
    return SimpleNamespace(
        blocks=blocks,
        named_parameters=lambda: [(name, SimpleNamespace(shape=shape)) for name, shape in shapes.items()],
        named_buffers=lambda: buffers,
    )


def test_checkpoint_schema_includes_embedding_qkv_and_head_transforms():
    schema = original_checkpoint_schema(fake_model())
    assert schema["backbone/embedding/kernel"] == (1, 8, 8, 3, 768)
    assert schema["backbone/pos_embedding"] == (1, 1024, 768)
    prefix = "backbone/Transformer/encoderblock_11"
    assert schema[f"{prefix}/ssm_block/linear/kernel"] == (3, 4)
    assert schema[f"{prefix}/vit_block/MultiHeadDotProductAttention_0/query/kernel"] == (768, 12, 64)
    assert schema["coordinate_head/layers_6/kernel"] == (256, 512)
    assert schema["visible_head/layers_6/kernel"] == (256, 1)
    assert "query_pos_embed" not in schema


def test_checkpoint_loader_schema_cannot_leave_new_parameters_or_buffers_random():
    with pytest.raises(ValueError, match="uncovered parameters"):
        original_checkpoint_schema(fake_model(extra_parameter=True))
    with pytest.raises(ValueError, match="unmapped state buffers"):
        original_checkpoint_schema(fake_model(extra_buffer=True))


@pytest.mark.parametrize("case", ["missing", "extra", "shape", "nan", "object"])
def test_npz_preflight_rejects_incomplete_malformed_or_nonfinite_arrays(case):
    schema = {"kernel": (2, 3)}
    arrays = {"kernel": np.ones((2, 3), dtype=np.float32)}
    if case == "missing":
        arrays.clear()
    elif case == "extra":
        arrays["unexpected_parameter"] = np.zeros(1)
    elif case == "shape":
        arrays["kernel"] = np.ones((3, 2), dtype=np.float32)
    elif case == "nan":
        arrays["kernel"][0, 0] = np.nan
    else:
        arrays["kernel"] = arrays["kernel"].astype(object)
    with pytest.raises(ValueError, match="keys mismatch|shape mismatch|finite floating"):
        validate_original_checkpoint_arrays(arrays, schema)


def test_npz_preflight_reports_complete_coverage():
    audit = validate_original_checkpoint_arrays({"w": np.ones((2, 3), np.float32)}, {"w": (2, 3)})
    assert audit["checkpoint_array_count"] == 1
    assert audit["checkpoint_parameter_elements"] == 6
    assert audit["checkpoint_key_shape_coverage"].startswith("complete")


def test_native_query_output_conversion_preserves_endpoint_order_on_rectangular_roi():
    source_xy = np.array([[10, 20], [50, 40], [100, 60]], dtype=float)
    tyx = original_query_points_tyx(source_xy, (80, 160))
    np.testing.assert_array_equal(tyx[..., 0], 0)
    np.testing.assert_allclose(tyx[0, 0], [0, 64, 16])
    outputs_yx = np.stack([tyx[0, :, 1:], tyx[0, :, 1:] + [16, 8]])
    source_tracks = original_tracks_to_source_xy(outputs_yx, (80, 160))
    np.testing.assert_allclose(source_tracks[0], source_xy)
    np.testing.assert_allclose(source_tracks[1], source_xy + [5, 5])


def test_causal_scheduler_uses_previous_state_first_query_only_and_is_prefix_invariant():
    def run(values):
        events = []
        coordinates = np.zeros((16, 2))

        def prepare(index):
            events.append(("prepare", index))
            return values[index]

        def predict(frame, queries, state):
            events.append(("predict", frame, queries is not None, state))
            state = (state or 0) + frame
            coordinates[:] = state
            return coordinates, np.full(16, frame), state

        result = original_causal_sequence(len(values), prepare, np.zeros((1, 16, 3)), predict)
        return result, events

    (full, _), events = run([1, 2, 3, 7])
    (changed_future, _), _ = run([1, 2, 3, -7])
    (prefix, _), _ = run([1, 2, 3])
    np.testing.assert_array_equal(full[:3], prefix)
    np.testing.assert_array_equal(full[:3], changed_future[:3])
    np.testing.assert_array_equal(full[:, 0, 0], [1, 3, 6, 13])
    assert [event[2] for event in events if event[0] == "predict"] == [True, False, False, False]
    assert events[:2] == [("prepare", 0), ("predict", 1, True, None)]


@pytest.mark.parametrize("options", [
    {"half_precision": True}, {"autocast": True}, {"tapnext_support_grid_size": 2},
    {"tapnext_support_points_xy": [[1, 2]]}, {"visibility_threshold": 0.7},
])
def test_original_runtime_rejects_unsupported_silently_ignored_model_options(tmp_path, options):
    original = runtime(tmp_path, "tapnext_base")
    with pytest.raises(ValueError, match="float32|no support points|fixed upstream"):
        validate_original_runtime(replace(original, model_options=options))


def test_original_runtime_accepts_explicit_qualified_precision_and_no_support(tmp_path):
    original = runtime(tmp_path, "bootstapnext")
    validate_original_runtime(replace(original, model_options={
        "autocast": False, "half_precision": False, "tapnext_support_grid_size": 0,
        "tapnext_support_points_xy": [], "resolution": 256, "visibility_threshold": 0.5,
    }))
