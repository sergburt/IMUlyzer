"""Pure endpoint feasibility contracts, without loading SpatialTracker or CUDA."""

from __future__ import annotations

import builtins
import importlib.util
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.video.backends import _spatialtracker_endpoint_probe as probe


def _inputs():
    return {
        "frames_rgb": np.zeros((3, 96, 128, 3), dtype=np.uint8),
        "query_points_xy": np.column_stack((np.linspace(10, 90, 16), np.linspace(20, 75, 16))),
        "frame_indices": np.asarray([10, 11, 12], dtype=np.int64),
        "timestamps_s": np.asarray([0.20, 0.23, 0.27], dtype=np.float64),
    }


@pytest.mark.parametrize(
    ("height", "width", "resized_height", "crop_top"),
    ((96, 128, 392, 0), (960, 540, 924, 203)),
)
def test_official_pixel_center_resize_crop_mapping_and_inverse(
    height, width, resized_height, crop_top,
):
    # Independently derived from upstream preprocess_image(crop): width518,
    # round(height*518/width/14)*14, bicubic align_corners=False, centre crop.
    transform = probe.official_preprocess_transform(height, width)
    source = np.asarray([[0.0, 0.0], [width - 1.0, height - 1.0], [width / 3.0, height / 4.0]])
    expected = (source + 0.5) * np.asarray([518.0 / width, resized_height / height]) - 0.5
    expected[:, 1] -= crop_top
    prepared = probe.transform_points(source, transform)
    np.testing.assert_allclose(prepared, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(probe.transform_points(prepared, transform, inverse=True), source,
                               rtol=0, atol=1e-12)
    if crop_top:
        assert prepared[0, 1] < 0  # Removed endpoints must not be silently clamped into the crop.


@pytest.mark.parametrize(("height", "width"), ((0, 128), (96, 0), (-1, 128)))
def test_transform_rejects_nonpositive_source_dimensions(height, width):
    with pytest.raises(ValueError):
        probe.official_preprocess_transform(height, width)


def test_input_validation_accepts_sixteen_ordered_endpoints_and_exact_pts():
    payload = _inputs()
    queries = payload["query_points_xy"].copy()
    frames = payload["frame_indices"].copy()
    timestamps = payload["timestamps_s"].copy()
    assert isinstance(probe.validate_inputs(**payload), dict)
    np.testing.assert_array_equal(payload["query_points_xy"], queries)
    np.testing.assert_array_equal(payload["frame_indices"], frames)
    np.testing.assert_array_equal(payload["timestamps_s"], timestamps)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("frames_rgb", np.zeros((3, 96, 128, 3), dtype=np.float32)),
        ("frames_rgb", np.zeros((1, 96, 128, 3), dtype=np.uint8)),
        ("frames_rgb", np.zeros((2, 96, 128, 3), dtype=np.uint8)),
        ("query_points_xy", np.zeros((15, 2), dtype=np.float64)),
        ("query_points_xy", np.zeros((16, 2), dtype=np.float32)),
        ("query_points_xy", np.full((16, 2), np.nan, dtype=np.float64)),
        ("query_points_xy", np.full((16, 2), 128.0, dtype=np.float64)),
        ("frame_indices", np.asarray([-1, 0, 1], dtype=np.int64)),
        ("frame_indices", np.asarray([10, 10, 11], dtype=np.int64)),
        ("frame_indices", np.asarray([10, 11, 13], dtype=np.int64)),
        ("frame_indices", np.asarray([10, 11, 12], dtype=np.int32)),
        ("timestamps_s", np.asarray([0.2, 0.2, 0.3], dtype=np.float64)),
        ("timestamps_s", np.asarray([0.2, np.nan, 0.3], dtype=np.float64)),
        ("timestamps_s", np.asarray([0.2, 0.3, 0.4], dtype=np.float32)),
    ),
)
def test_invalid_endpoint_input_is_rejected_without_coercion(field, value):
    payload = _inputs()
    payload[field] = value
    with pytest.raises(ValueError):
        probe.validate_inputs(**payload)


def _outputs():
    inputs = _inputs()
    transform = probe.official_preprocess_transform(96, 128)
    queries = probe.transform_points(inputs["query_points_xy"], transform)
    tracks = np.ones((3, 16, 3), dtype=np.float64)
    tracks[..., :2] = queries[None]
    return {
        "track2d": tracks,
        "visibility_scores": np.full((3, 16, 1), 0.9, dtype=np.float64),
        "confidence": np.full((3, 16, 1), 0.8, dtype=np.float64),
        "frame_indices": inputs["frame_indices"],
        "timestamps_s": inputs["timestamps_s"],
        "transform": transform,
    }


def test_outputs_preserve_source_coordinates_identity_pts_and_explicit_missingness():
    payload = _outputs()
    payload["visibility_scores"][1, 0, 0] = 0.5
    payload["visibility_scores"][1, 1, 0] = 0.50001
    payload["visibility_scores"][1, 2, 0] = 1.2  # Upstream adds0.2: this is not a probability.
    payload["track2d"][1, 3, :2] = probe.transform_points(
        np.asarray([[128.0, 30.0]]), payload["transform"],
    )[0]
    payload["track2d"][1, 4, 0] = np.nan
    payload["visibility_scores"][1, 4, 0] = 0.0
    raw_before = payload["track2d"].copy()
    result = probe.validate_outputs(**payload)

    assert result["tracks_xy"].shape == (3, 16, 2)
    np.testing.assert_allclose(result["tracks_xy"][0], _inputs()["query_points_xy"], atol=1e-12)
    np.testing.assert_array_equal(result["frame_indices"], payload["frame_indices"])
    np.testing.assert_array_equal(result["timestamps_s"], payload["timestamps_s"])
    np.testing.assert_array_equal(result["raw_tracks_prepared_xyd"], raw_before)
    assert not result["visible"][1, 0]
    assert result["visible"][1, 1] and result["visible"][1, 2]
    assert float(np.asarray(result["visibility_scores"])[1, 2].item()) == 1.2
    assert not result["in_bounds"][1, 3]
    assert not result["valid"][1, 3] and not result["valid"][1, 4]
    assert np.isnan(result["tracks_xy"][1, [0, 3, 4]]).all()
    np.testing.assert_array_equal(payload["track2d"], raw_before)


def test_prediction_outside_prepared_crop_is_missing_even_if_inside_original_source():
    payload = _outputs()
    payload["transform"] = probe.official_preprocess_transform(960, 540)
    payload["track2d"][..., :2] = probe.transform_points(
        np.asarray([[270.0, 480.0]]), payload["transform"],
    )[0]
    payload["track2d"][1, 0, :2] = [100.0, -1.0]
    inverse = probe.transform_points(payload["track2d"][1, 0, :2], payload["transform"], inverse=True)
    assert 0 < inverse[1] < 959
    result = probe.validate_outputs(**payload)
    assert result["visible"][1, 0]
    assert not result["in_bounds"][1, 0] and not result["valid"][1, 0]
    assert np.isnan(result["tracks_xy"][1, 0]).all()


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("track2d", np.zeros((3, 16, 2))),
        ("track2d", np.zeros((3, 15, 3))),
        ("track2d", np.full((3, 16, 3), np.nan)),
        ("visibility_scores", np.ones((3, 16))),
        ("visibility_scores", np.full((3, 16, 1), np.nan)),
        ("confidence", np.ones((2, 16, 1))),
        ("confidence", np.full((3, 16, 1), np.inf)),
    ),
)
def test_output_contract_rejects_misaligned_or_nonfinite_evidence(field, value):
    payload = _outputs()
    payload[field] = value
    with pytest.raises(ValueError):
        probe.validate_outputs(**payload)


def test_probe_sha256_binds_exact_file_bytes(tmp_path):
    path = tmp_path / "fixture.bin"
    path.write_bytes(b"abc")
    assert probe.sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize("state", ("clean", "wrong_revision", "modified"))
def test_repository_verification_requires_pinned_revision_and_unmodified_tracked_source(
    tmp_path, monkeypatch, state,
):
    def git_result(command, **_):
        if command[1] == "rev-parse":
            revision = "0" * 40 if state == "wrong_revision" else probe.REPOSITORY_SHA
            return SimpleNamespace(stdout=revision)
        return SimpleNamespace(stdout=" M inference.py" if state == "modified" else "")

    monkeypatch.setattr(probe.subprocess, "run", git_result)
    if state == "clean":
        probe._verify_repository(tmp_path)
    else:
        with pytest.raises(ValueError, match="revision mismatch|local modifications"):
            probe._verify_repository(tmp_path)


@pytest.mark.parametrize("changed_config", ("front", "offline"))
def test_checkpoint_configuration_hash_mismatch_is_rejected_before_model_import(
    tmp_path, monkeypatch, changed_config,
):
    request = {"repository_root": str(tmp_path), "output_directory": str(tmp_path), "request_id": "test"}
    for key in ("front", "offline"):
        directory = tmp_path / key
        directory.mkdir()
        (directory / "model.safetensors").write_bytes(b"synthetic weight identity")
        (directory / "config.json").write_text("{}", encoding="utf-8")
        request[f"{key}_checkpoint_directory"] = str(directory)
    monkeypatch.setattr(probe, "_verify_repository", lambda _path: None)

    def fake_digest(path):
        if path.name == "model.safetensors":
            return probe.CHECKPOINT_SHA256[path.parent.name]
        return "0" * 64 if path.parent.name == changed_config else probe.CONFIG_SHA256[path.parent.name]

    original_import = builtins.__import__

    def forbid_model_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("models."):
            pytest.fail("model imports occurred before configuration identity rejection")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(probe, "sha256_file", fake_digest)
    monkeypatch.setattr(builtins, "__import__", forbid_model_import)
    with pytest.raises(ValueError, match=f"{changed_config} checkpoint config SHA-256 mismatch"):
        probe.run_probe(request)


@pytest.fixture
def request_harness(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "tools" / "probe_spatialtracker_endpoints.py"
    spec = importlib.util.spec_from_file_location("endpoint_request_harness_test", path)
    assert spec is not None and spec.loader is not None
    harness = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(harness)
    video = tmp_path / "source.mp4"
    video.write_bytes(b"synthetic source video identity")
    source_hash = sha256(video.read_bytes()).hexdigest()
    annotation = {
        "source_video_sha256": source_hash,
        "reference_frame_index": 10,
        "reference_timestamp_s": 1000.0,
        "holder_edges": {
            f"S{index}": {
                "lower_xy": [index * 5.0, 65.0], "upper_xy": [index * 5.0, 45.0],
                "visible": True, "source": "investigator_reviewed_keyframe",
            }
            for index in range(8, 0, -1)
        },
    }
    annotation_path = tmp_path / "annotation.json"
    annotation_path.write_text(json.dumps({"annotation": annotation}), encoding="utf-8")
    frames = [
        SimpleNamespace(index=10 + index, timestamp_s=1000.0 + index * 0.03,
                        image_rgb=np.full((96, 128, 3), index, dtype=np.uint8))
        for index in range(3)
    ]
    reader = SimpleNamespace(
        metadata=SimpleNamespace(source_sha256=source_hash, backend="pyav_pts"),
        frames=frames, source_checked=False,
    )

    class FakeVideoReader:
        def __init__(self, _video):
            self.metadata = reader.metadata

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def iter_frames(self, *, start, stop):
            assert (start, stop) == (10, 13)
            return iter(reader.frames)

        def assert_source_unchanged(self, **_):
            reader.source_checked = True

    monkeypatch.setattr(harness, "VideoReader", FakeVideoReader)
    args = SimpleNamespace(
        annotation=annotation_path, video=video, frames=3, output=tmp_path / "evidence",
        repository=tmp_path / "repository", front_checkpoint=tmp_path / "front",
        offline_checkpoint=tmp_path / "offline",
    )
    return harness, args, reader


def test_request_preparation_binds_canonical_holder_endpoints_hashes_and_exact_pts(request_harness):
    harness, args, reader = request_harness
    request_path = harness.prepare_request(args)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    bundle = Path(request["frames_path"])
    assert reader.source_checked
    assert request["sensor_ids"] == [f"S{index}" for index in range(1, 9)]
    assert request["annotation_sha256"] == sha256(args.annotation.read_bytes()).hexdigest()
    assert request["input_frames_sha256"] == sha256(bundle.read_bytes()).hexdigest()
    with np.load(bundle, allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["frame_indices"], [10, 11, 12])
        np.testing.assert_array_equal(arrays["timestamps_s"], [frame.timestamp_s for frame in reader.frames])
        expected = [[index * 5.0, y] for index in range(1, 9) for y in (65.0, 45.0)]
        np.testing.assert_array_equal(arrays["query_points_xy"], expected)
        assert arrays["frames_rgb"].shape == (3, 96, 128, 3)


def test_two_frame_preparation_rejected_before_source_decode(request_harness):
    harness, args, _reader = request_harness
    args.frames = 2
    with pytest.raises(ValueError, match="3-16 real frames"):
        harness.prepare_request(args)
    assert not args.output.exists()


def test_predicted_query_provenance_never_defaults_to_manual():
    active = np.ones(16, dtype=bool)
    request = {"query_origin": ["predicted_handoff"] * 16}
    with pytest.raises(ValueError, match="explicit window"):
        probe.validate_query_provenance(request, active)
    request["window_policy"] = probe.WINDOW_POLICY_ID
    assert probe.validate_query_provenance(request, active) == ["predicted_handoff"] * 16
    active[3] = False
    with pytest.raises(ValueError, match="missing endpoint"):
        probe.validate_query_provenance(request, active)
    request["query_origin"][3] = "missing"
    assert probe.validate_query_provenance(request, active)[3] == "missing"


@pytest.mark.parametrize("mismatch", ("source_hash", "approximate_pts", "pts_drift"))
def test_request_preparation_rejects_unbound_or_approximate_source_observations(request_harness, mismatch):
    harness, args, reader = request_harness
    if mismatch == "source_hash":
        reader.metadata.source_sha256 = "0" * 64
    elif mismatch == "approximate_pts":
        reader.metadata.backend = "opencv_approximate_timestamps"
    else:
        reader.frames[0].timestamp_s += 0.001  # 1ms at1000s must not pass a relative tolerance.
    with pytest.raises(ValueError):
        harness.prepare_request(args)
    assert not args.output.exists()


@pytest.mark.parametrize("refusal", ("tampered_bundle", "insufficient_memory"))
def test_resource_and_hash_gate_refusals_do_not_launch_child_or_write_attempt_log(
    request_harness, monkeypatch, refusal,
):
    harness, args, _reader = request_harness
    request_path = harness.prepare_request(args)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    monkeypatch.setattr(harness.subprocess, "Popen", lambda *_a, **_kw: pytest.fail("worker launched"))
    if refusal == "tampered_bundle":
        Path(request["frames_path"]).write_bytes(b"changed after preparation")
        monkeypatch.setattr(harness.subprocess, "run", lambda *_a, **_kw: pytest.fail("queried GPU"))
        expected_error = ValueError
    else:
        monkeypatch.setattr(harness.subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout="5000\n"))
        expected_error = RuntimeError
    with pytest.raises(expected_error, match="bundle changed|admission deferred"):
        harness.run_request(request_path, args.repository / "python.exe", 30)
    assert not (args.output / "worker.log").exists()
    assert not (args.output / "execution.json").exists()
