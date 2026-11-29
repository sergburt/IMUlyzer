"""Backend-neutral acceptance tests for isolated learned point trackers.

These tests deliberately do not import or execute PyTorch, TAPIR, TAPNext, or
CoTracker model code.  They verify the scientific and process boundary shared
by every optional learned tracker: sixteen investigator-labelled image points
cross the isolated-worker protocol, while holder identity, visibility and
rigid sensing-centre geometry remain controlled by the main application.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cervical_imu_lab.video.backends.base import UnavailableTrackingBackend
from cervical_imu_lab.video.backends.cotracker import CoTracker3Tracker
from cervical_imu_lab.video.backends.neural import (
    IsolatedNeuralRuntimeClient,
    NeuralTrackingCancelled,
)
from cervical_imu_lab.video.backends.neural_protocol import (
    PROTOCOL_VERSION,
    RUNTIME_ROOT_ENV,
    NeuralInferenceRequest,
    NeuralRuntimeManifest,
    PointTrackingPrediction,
    verify_checkpoint_sha256,
)
from cervical_imu_lab.video.backends.registry import get_backend, list_backends
from cervical_imu_lab.video.backends.tapir import TAPIRTracker
from cervical_imu_lab.video.backends.tapnext import TAPNextTracker
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.persistence import export_tracking_results
from cervical_imu_lab.video.quality import assess_tracking_quality
from cervical_imu_lab.video.rigid_holder import edge_to_pose

NEURAL_TRACKERS = (TAPIRTracker, TAPNextTracker, CoTracker3Tracker)
EDGE_ORDER = ("S8", "S3", "S1", "S6", "S2", "S7", "S4", "S5")


def _profile() -> HolderGeometryProfile:
    return HolderGeometryProfile(
        name="acceptance-test measured holder",
        edge_height_mm=18.0,
        center_offset_parallel_mm=1.25,
        center_offset_normal_mm=3.5,
        facing_sign=-1,
    )


def _edges(*, frame_index: int = 10) -> tuple[HolderEdge, ...]:
    output: list[HolderEdge] = []
    for edge_index, sensor_id in enumerate(EDGE_ORDER):
        lower = (9.0 + 11.0 * edge_index, 70.0 - 2.0 * edge_index)
        upper = (12.0 + 11.0 * edge_index, 52.0 - 2.0 * edge_index)
        output.append(
            HolderEdge(
                sensor_id,
                lower,
                upper,
                frame_index=frame_index,
                confidence=0.83 + 0.01 * edge_index,
            )
        )
    return tuple(output)


def _frames(count: int = 3) -> list[np.ndarray]:
    return [np.full((96, 128, 3), 30 + index, dtype=np.uint8) for index in range(count)]


def _expected_queries(edges: tuple[HolderEdge, ...]) -> np.ndarray:
    return np.concatenate([edge.endpoints_xy for edge in edges], axis=0)


def _translated_prediction(
    request: NeuralInferenceRequest,
    translations: np.ndarray,
) -> PointTrackingPrediction:
    tracks = request.query_points_xy[None, :, :] + translations[:, None, :]
    confidence = np.tile(np.linspace(0.98, 0.68, 16), (len(translations), 1))
    return PointTrackingPrediction(
        tracks_xy=tracks,
        visible=np.ones(tracks.shape[:2], dtype=bool),
        confidence=confidence,
        metadata={"confidence_semantics": "synthetic acceptance score; uncalibrated"},
    )


def _two_frame_neural_result() -> TrackingResult:
    def predict(request: NeuralInferenceRequest, **_: Any) -> PointTrackingPrediction:
        return _translated_prediction(request, np.asarray(((0.2, -0.1), (2.0, -1.0))))

    return TAPIRTracker(predictor=predict).track(
        _frames(2),
        _edges(),
        _profile(),
        frame_indices=(10, 11),
        timestamps_s=(2.50, 2.535),
    )


@pytest.mark.parametrize("tracker_type", NEURAL_TRACKERS)
@pytest.mark.parametrize("streamed", (False, True))
def test_neural_stage_progress_separates_preparation_inference_and_assembly(
    tracker_type, streamed: bool, monkeypatch,
) -> None:
    """Stage events carry measured work counts, never an overall completion claim."""
    stages = []

    def predict(request, **_):
        assert stages[-1].stage == "inference"
        assert stages[-1].total is None
        return _translated_prediction(request, np.zeros((3, 2)))

    tracker = tracker_type(predictor=predict)
    original_assemble = tracker._assemble_result

    def assemble(*args, **kwargs):
        assert stages[-1].stage == "finalizing"
        assert stages[-1].total is None
        return original_assemble(*args, **kwargs)

    monkeypatch.setattr(tracker, "_assemble_result", assemble)
    frames = _frames()
    result = tracker.track(
        iter(frames) if streamed else frames,
        _edges(), _profile(), stage_progress=stages.append,
    )
    assert len(result.frame_indices) == 3
    ordered_stages = list(dict.fromkeys(item.stage for item in stages))
    assert ordered_stages == ["preparing", "inference", "finalizing"]
    prepared = [item for item in stages if item.stage == "preparing" and item.completed > 0]
    assert [item.completed for item in prepared] == [1, 2, 3]
    assert all(item.total == (None if streamed else 3) for item in prepared)
    assert all(item.backend_name for item in stages)


@pytest.mark.parametrize("tracker_type", NEURAL_TRACKERS)
def test_neural_legacy_numeric_callback_remains_compatible(tracker_type) -> None:
    counts = []

    def predict(request, **_):
        return _translated_prediction(request, np.zeros((3, 2)))

    tracker_type(predictor=predict).track(
        _frames(), _edges(), _profile(),
        progress=lambda completed, total: counts.append((completed, total)),
    )
    assert counts == [(1, 3), (2, 3), (3, 3)]


@pytest.mark.parametrize("tracker_type", NEURAL_TRACKERS)
@pytest.mark.parametrize("cancel_phase", ("preparation", "inference"))
def test_neural_stage_boundaries_honor_cancellation_before_finalization(
    tracker_type, cancel_phase: str,
) -> None:
    stages = []
    cancelled = False
    predictor_called = False

    def stage_changed(event):
        nonlocal cancelled
        stages.append(event.stage)
        if cancel_phase == "preparation" and event.stage == "preparing" and event.completed == 3:
            cancelled = True

    def predict(request, **_):
        nonlocal cancelled, predictor_called
        predictor_called = True
        cancelled = True
        return _translated_prediction(request, np.zeros((3, 2)))

    with pytest.raises(NeuralTrackingCancelled, match="cancelled"):
        tracker_type(predictor=predict).track(
            _frames(), _edges(), _profile(), stage_progress=stage_changed,
            cancelled=lambda: cancelled,
        )
    assert predictor_called is (cancel_phase == "inference")
    assert "finalizing" not in stages


@pytest.mark.parametrize("tracker_type", NEURAL_TRACKERS)
def test_common_adapter_preserves_query_identity_pts_and_rigid_geometry(
    tracker_type: type[TAPIRTracker | TAPNextTracker | CoTracker3Tracker],
) -> None:
    """All learned backends must produce the same audited holder representation."""

    captured: dict[str, NeuralInferenceRequest] = {}
    translations = np.asarray(((0.3, -0.4), (2.25, -1.5), (-3.75, 4.0)))

    def predict(
        request: NeuralInferenceRequest,
        **_: Any,
    ) -> PointTrackingPrediction:
        captured["request"] = request
        return _translated_prediction(request, translations)

    edges = _edges()
    indices = (10, 11, 13)
    timestamps = (2.50, 2.535, 2.611)
    result = tracker_type(predictor=predict).track(
        _frames(),
        edges,
        _profile(),
        frame_indices=indices,
        timestamps_s=timestamps,
    )
    request = captured["request"]

    assert request.query_points_xy.shape == (16, 2)
    np.testing.assert_array_equal(request.query_points_xy, _expected_queries(edges))
    np.testing.assert_array_equal(request.frame_indices, indices)
    np.testing.assert_array_equal(request.timestamps_s, timestamps)
    assert request.frame_shape == (3, 96, 128, 3)
    assert request.query_points_xy.flags.writeable is False
    assert request.frame_indices.flags.writeable is False
    assert request.timestamps_s.flags.writeable is False

    # Deliberately non-canonical annotation order must survive end to end.  A
    # silent sort would attach another physical holder's track to an identity.
    assert result.sensor_ids == EDGE_ORDER
    assert result.metadata["query_point_labels"] == tuple(
        label
        for sensor_id in EDGE_ORDER
        for label in (f"{sensor_id}:lower", f"{sensor_id}:upper")
    )
    np.testing.assert_array_equal(result.frame_indices, indices)
    np.testing.assert_array_equal(result.timestamps_s, timestamps)

    # Frame zero is the investigator's exact keyframe, not the model's slightly
    # shifted echo of those query coordinates.
    np.testing.assert_array_equal(
        result.endpoints_xy[0],
        np.asarray([edge.endpoints_xy for edge in edges]),
    )
    np.testing.assert_array_equal(result.endpoint_observed[0], True)
    np.testing.assert_array_equal(result.endpoint_observed[1:], False)
    assert set(result.observation_source[0]) == {"investigator_reviewed_initial_keyframe"}
    assert set(result.observation_source[1]) == {tracker_type.prediction_source}

    expected_tracks = _expected_queries(edges)[None, :, :] + translations[:, None, :]
    for frame_offset in (1, 2):
        for holder_offset, edge in enumerate(edges):
            predicted_edge = HolderEdge(
                edge.sensor_id,
                tuple(expected_tracks[frame_offset, 2 * holder_offset]),
                tuple(expected_tracks[frame_offset, 2 * holder_offset + 1]),
                frame_index=indices[frame_offset],
            )
            pose = edge_to_pose(predicted_edge, _profile())
            np.testing.assert_allclose(
                result.endpoints_xy[frame_offset, holder_offset],
                predicted_edge.endpoints_xy,
                atol=0.0,
            )
            np.testing.assert_allclose(
                result.centers_xy[frame_offset, holder_offset],
                pose.center_xy,
                atol=1e-12,
            )
            assert result.orientation_rad[frame_offset, holder_offset] == pytest.approx(
                pose.orientation_rad,
                abs=1e-12,
            )

    point_confidence = np.linspace(0.98, 0.68, 16).reshape(8, 2)
    np.testing.assert_allclose(result.confidence[1], np.min(point_confidence, axis=1))
    np.testing.assert_allclose(result.confidence[0], [edge.confidence for edge in edges])
    assert result.metadata["independent_ground_truth"] is False
    assert result.metadata["automatic_reacquisition_is_model_prediction"] is True
    assert result.endpoints_xy.flags.writeable is False
    assert result.centers_xy.flags.writeable is False


@pytest.mark.parametrize("tracker_type", NEURAL_TRACKERS)
def test_hidden_out_of_frame_or_degenerate_points_never_create_holder_poses(
    tracker_type: type[TAPIRTracker | TAPNextTracker | CoTracker3Tracker],
) -> None:
    """Auditable raw predictions may remain, but invalid poses must stay missing."""

    raw_tracks_seen: np.ndarray | None = None

    def predict(
        request: NeuralInferenceRequest,
        **_: Any,
    ) -> PointTrackingPrediction:
        nonlocal raw_tracks_seen
        tracks = np.repeat(request.query_points_xy[None, :, :], 2, axis=0)
        visible = np.ones((2, 16), dtype=bool)
        confidence = np.full((2, 16), 0.91)
        visible[1, 1] = False  # S8 upper endpoint is model-hidden.
        tracks[1, 1] = np.nan
        tracks[1, 2] = (999.0, 20.0)  # S3 lower endpoint is outside the image.
        tracks[1, 5] = tracks[1, 4]  # S1 edge collapses to one point.
        raw_tracks_seen = tracks.copy()
        return PointTrackingPrediction(tracks, visible, confidence)

    result = tracker_type(predictor=predict).track(
        _frames(2),
        _edges(),
        _profile(),
        frame_indices=(10, 12),
        timestamps_s=(1.0, 1.08),
    )
    assert raw_tracks_seen is not None

    invalid_holders = (0, 1, 2)
    np.testing.assert_array_equal(result.valid[1, list(invalid_holders)], False)
    assert np.isnan(result.endpoints_xy[1, list(invalid_holders)]).all()
    assert np.isnan(result.centers_xy[1, list(invalid_holders)]).all()
    assert np.isnan(result.orientation_rad[1, list(invalid_holders)]).all()
    np.testing.assert_array_equal(result.confidence[1, list(invalid_holders)], 0.0)
    assert set(result.observation_source[1, list(invalid_holders)]) == {"missing"}
    np.testing.assert_array_equal(result.valid[1, 3:], True)

    # Rejected coordinates are retained only as explicitly raw model evidence.
    np.testing.assert_allclose(
        result.metadata["raw_model_tracks_xy"],
        raw_tracks_seen,
        equal_nan=True,
    )
    assert result.metadata["occluded_prediction_policy"].startswith(
        "raw point-model coordinates are retained"
    )


def _request(
    tmp_path: Path,
    *,
    query_points: np.ndarray | None = None,
    frame_indices: np.ndarray | None = None,
    timestamps: np.ndarray | None = None,
    request_id: str = "acceptance-request",
) -> NeuralInferenceRequest:
    return NeuralInferenceRequest(
        backend_id="tapir",
        frames_path=tmp_path / "frames.bin",
        frame_shape=(2, 8, 9, 3),
        query_points_xy=(
            np.arange(32, dtype=np.float64).reshape(16, 2)
            if query_points is None
            else query_points
        ),
        frame_indices=(
            np.asarray((5, 8), dtype=np.int64) if frame_indices is None else frame_indices
        ),
        timestamps_s=(
            np.asarray((0.20, 0.31), dtype=np.float64) if timestamps is None else timestamps
        ),
        output_directory=tmp_path / "output",
        manifest_path=tmp_path / "manifest.json",
        request_id=request_id,
    )


def test_worker_request_round_trip_carries_exact_coordinates_frame_ids_and_pts(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    request_path = request.write_json(tmp_path / "request.json")
    payload = json.loads(request_path.read_text(encoding="utf-8"))

    assert payload["protocol_version"] == PROTOCOL_VERSION
    assert payload["request_id"] == "acceptance-request"
    assert payload["frame_dtype"] == "uint8"
    assert payload["frame_shape"] == [2, 8, 9, 3]
    assert payload["query_points_xy"] == request.query_points_xy.tolist()
    assert payload["frame_indices"] == [5, 8]
    assert payload["timestamps_s"] == [0.20, 0.31]
    assert request.query_points_xy.flags.writeable is False
    assert request.frame_indices.flags.writeable is False
    assert request.timestamps_s.flags.writeable is False


@pytest.mark.parametrize(
    ("override", "message"),
    (
        ({"query_points": np.zeros((15, 2))}, "exactly 16"),
        (
            {"query_points": np.r_[np.full((1, 2), np.nan), np.zeros((15, 2))]},
            "finite endpoint",
        ),
        ({"frame_indices": np.asarray((5, 5))}, "strictly increasing"),
        ({"timestamps": np.asarray((0.2, 0.2))}, "strictly increasing"),
    ),
)
def test_worker_request_rejects_ambiguous_point_or_frame_identity(
    tmp_path: Path,
    override: dict[str, np.ndarray],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _request(tmp_path, **override)


def _runtime_manifest(
    tmp_path: Path,
    worker_source: str,
    *,
    timeout_s: float = 2.0,
) -> NeuralRuntimeManifest:
    repository = tmp_path / "repository"
    repository.mkdir()
    worker = repository / "worker.py"
    worker.write_text(worker_source, encoding="utf-8")
    checkpoint = tmp_path / "checkpoint.bin"
    checkpoint.write_bytes(b"acceptance checkpoint bytes")
    return NeuralRuntimeManifest(
        backend_id="tapir",
        model_variant="tapir",
        python_executable=Path(sys.executable),
        worker_script=worker,
        repository_root=repository,
        repository_url="https://example.invalid/acceptance-runtime",
        repository_commit="0123456789abcdef",
        checkpoint_path=checkpoint,
        checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
        device="cpu",
        validated=True,
        license_notice="synthetic test runtime only",
        runtime_versions={"python": sys.version.split()[0]},
        model_options={"timeout_s": timeout_s},
        manifest_path=tmp_path / "manifest.json",
    )


def _ipc_request(tmp_path: Path, manifest: NeuralRuntimeManifest) -> NeuralInferenceRequest:
    frames = tmp_path / "frames.bin"
    frames.write_bytes(bytes(2 * 8 * 9 * 3))
    request = _request(tmp_path, request_id="ipc-acceptance")
    return NeuralInferenceRequest(
        backend_id=request.backend_id,
        frames_path=frames,
        frame_shape=request.frame_shape,
        query_points_xy=request.query_points_xy,
        frame_indices=request.frame_indices,
        timestamps_s=request.timestamps_s,
        output_directory=request.output_directory,
        manifest_path=manifest.manifest_path or tmp_path / "manifest.json",
        request_id=request.request_id,
    )


SUCCESS_WORKER = r"""
import argparse
import json
import struct
from pathlib import Path


def save_npy(path, descriptor, shape, payload):
    header = repr({"descr": descriptor, "fortran_order": False, "shape": tuple(shape)})
    header_bytes = header.encode("latin-1")
    padding = (16 - ((10 + len(header_bytes) + 1) % 16)) % 16
    header_bytes += b" " * padding + b"\n"
    prefix = b"\x93NUMPY" + bytes((1, 0)) + struct.pack("<H", len(header_bytes))
    Path(path).write_bytes(prefix + header_bytes + payload)

parser = argparse.ArgumentParser()
parser.add_argument("--request", required=True)
request = json.loads(Path(parser.parse_args().request).read_text(encoding="utf-8"))
output = Path(request["output_directory"])
queries = request["query_points_xy"]
frames = len(request["frame_indices"])
flat_tracks = [float(value) for _ in range(frames) for point in queries for value in point]
save_npy(
    output / "tracks_xy.npy",
    "<f8",
    (frames, len(queries), 2),
    struct.pack(f"<{len(flat_tracks)}d", *flat_tracks),
)
save_npy(
    output / "visible.npy",
    "|b1",
    (frames, len(queries)),
    bytes((1,)) * (frames * len(queries)),
)
flat_confidence = [0.75] * (frames * len(queries))
save_npy(
    output / "confidence.npy",
    "<f8",
    (frames, len(queries)),
    struct.pack(f"<{len(flat_confidence)}d", *flat_confidence),
)
(output / "response.json").write_text(json.dumps({
    "status": "ok",
    "protocol_version": request["protocol_version"],
    "request_id": request["request_id"],
    "metadata": {"worker": "synthetic"},
}), encoding="utf-8")
"""


def test_isolated_worker_ipc_success_and_checkpoint_provenance(tmp_path: Path) -> None:
    manifest = _runtime_manifest(tmp_path, SUCCESS_WORKER)
    verify_checkpoint_sha256(manifest)
    request = _ipc_request(tmp_path, manifest)

    prediction = IsolatedNeuralRuntimeClient(manifest)(request)

    assert prediction.tracks_xy.shape == (2, 16, 2)
    np.testing.assert_array_equal(prediction.tracks_xy[0], request.query_points_xy)
    np.testing.assert_array_equal(prediction.visible, True)
    np.testing.assert_array_equal(prediction.confidence, 0.75)
    assert prediction.metadata["worker"] == "synthetic"
    assert prediction.tracks_xy.flags.writeable is False
    provenance = manifest.public_provenance()
    assert provenance["repository_commit"] == "0123456789abcdef"
    assert provenance["checkpoint_sha256"] == manifest.checkpoint_sha256
    assert provenance["license_notice"] == "synthetic test runtime only"

    manifest.checkpoint_path.write_bytes(b"tampered checkpoint with a different size")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checkpoint_sha256(manifest)


@pytest.mark.parametrize(
    "response_fragment",
    (
        '"protocol_version": 999, "request_id": request["request_id"]',
        '"protocol_version": request["protocol_version"], "request_id": "wrong-request"',
    ),
)
def test_isolated_worker_rejects_stale_or_cross_request_response(
    tmp_path: Path,
    response_fragment: str,
) -> None:
    worker = SUCCESS_WORKER.replace(
        '"protocol_version": request["protocol_version"],\n    "request_id": request["request_id"]',
        response_fragment,
    )
    manifest = _runtime_manifest(tmp_path, worker)
    request = _ipc_request(tmp_path, manifest)

    with pytest.raises(RuntimeError, match="protocol version|submitted request"):
        IsolatedNeuralRuntimeClient(manifest)(request)


def test_isolated_worker_cancellation_terminates_without_partial_result(tmp_path: Path) -> None:
    manifest = _runtime_manifest(tmp_path, "import time\ntime.sleep(30)\n", timeout_s=10.0)
    request = _ipc_request(tmp_path, manifest)

    with pytest.raises(NeuralTrackingCancelled, match="cancelled"):
        IsolatedNeuralRuntimeClient(manifest)(request, cancelled=lambda: True)
    assert not (request.output_directory / "response.json").exists()


def test_main_process_backend_discovery_does_not_import_torch(tmp_path: Path) -> None:
    source_root = Path(__file__).resolve().parents[1] / "src"
    environment = dict(os.environ)
    environment[RUNTIME_ROOT_ENV] = str(tmp_path / "no-runtimes")
    environment["PYTHONPATH"] = os.pathsep.join(
        (str(source_root), environment.get("PYTHONPATH", ""))
    )
    script = """
import sys
from cervical_imu_lab.video.backends import registry
from cervical_imu_lab.video.backends import cotracker, neural, tapir, tapnext
registry.list_backends()
loaded = sorted(name for name in sys.modules if name == 'torch' or name.startswith('torch.'))
if loaded:
    raise SystemExit('main process imported optional framework: ' + ', '.join(loaded))
"""
    completed = subprocess.run(  # noqa: S603 - current validated test interpreter
        [sys.executable, "-c", script],
        env=environment,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_registry_is_truthful_without_installed_optional_runtimes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(tmp_path / "empty-runtime-root"))
    information = {item.id: item for item in list_backends()}

    for backend_id in ("tapir", "tapnext", "cotracker3", "spatialtrackerv2"):
        assert information[backend_id].available is False
        assert information[backend_id].reason
        assert isinstance(get_backend(backend_id), UnavailableTrackingBackend)
    assert "Apache-2.0" in information["tapir"].license_notice
    assert "Apache-2.0" in information["tapnext"].license_notice
    assert "non-commercial" in information["cotracker3"].license_notice.lower()
    assert "non-commercial" in information["spatialtrackerv2"].license_notice.lower()
    assert "depth" in information["spatialtrackerv2"].license_notice.lower()


def _install_registry_manifest(
    runtime_root: Path,
    *,
    backend_id: str,
    model_variant: str,
    license_notice: str,
) -> Path:
    runtime_directory = runtime_root / backend_id
    repository = runtime_directory / "repository"
    repository.mkdir(parents=True)
    worker = runtime_directory / "worker.py"
    worker.write_text("raise SystemExit('registry test never executes worker')\n", encoding="utf-8")
    checkpoint = runtime_directory / "checkpoint.bin"
    checkpoint.write_bytes(f"{backend_id} acceptance checkpoint".encode())
    manifest = runtime_directory / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "backend_id": backend_id,
                "model_variant": model_variant,
                "python_executable": sys.executable,
                "worker_script": str(worker),
                "repository_root": str(repository),
                "repository_url": f"https://example.invalid/{backend_id}",
                "repository_commit": f"acceptance-{backend_id}-commit",
                "checkpoint_path": str(checkpoint),
                "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                "device": "cpu",
                "validated": True,
                "protocol_version": PROTOCOL_VERSION,
                "license_notice": license_notice,
                "runtime_versions": {"synthetic": "1"},
                "model_options": {"timeout_s": 2.0},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


@pytest.mark.parametrize(
    ("backend_id", "variant", "tracker_type", "license_notice"),
    (
        ("tapir", "tapir", TAPIRTracker, "Apache-2.0 synthetic acceptance runtime"),
        ("tapnext", "tapnextpp", TAPNextTracker, "Apache-2.0 synthetic acceptance runtime"),
        (
            "cotracker3",
            "cotracker3_online",
            CoTracker3Tracker,
            "non-commercial synthetic acceptance runtime",
        ),
    ),
)
def test_validated_manifest_enables_only_its_concrete_isolated_backend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend_id: str,
    variant: str,
    tracker_type: type[TAPIRTracker | TAPNextTracker | CoTracker3Tracker],
    license_notice: str,
) -> None:
    runtime_root = tmp_path / "runtimes"
    manifest_path = _install_registry_manifest(
        runtime_root,
        backend_id=backend_id,
        model_variant=variant,
        license_notice=license_notice,
    )
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(runtime_root))

    information = {item.id: item for item in list_backends()}
    assert information[backend_id].available is True
    for other_backend in {"tapir", "tapnext", "cotracker3"} - {backend_id}:
        assert information[other_backend].available is False

    backend = get_backend(backend_id)
    assert isinstance(backend, tracker_type)
    assert backend.runtime is not None
    assert backend.runtime.backend_id == backend_id
    assert backend.runtime.model_variant == variant
    assert backend.runtime.manifest_path == manifest_path.resolve()
    assert backend.runtime.public_provenance()["license_notice"] == license_notice


def test_invalid_runtime_manifest_is_reported_without_breaking_other_backends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_root = tmp_path / "runtimes"
    manifest = runtime_root / "tapir" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"backend_id": "tapir", "validated": true}', encoding="utf-8")
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(runtime_root))

    information = {item.id: item for item in list_backends()}
    assert information["tapir"].available is False
    assert "manifest is invalid" in information["tapir"].reason
    assert information["advanced_klt"].available is information["klt"].available
    assert isinstance(get_backend("tapir"), UnavailableTrackingBackend)


def test_quality_and_exports_call_learned_coordinates_predictions_not_patch_observations(
    tmp_path: Path,
) -> None:
    result = _two_frame_neural_result()
    report = assess_tracking_quality(result)
    prediction_flags = tuple(
        flag for flag in report.flags if flag.code == "holder_edge_model_prediction"
    )
    assert len(prediction_flags) == 8
    assert all(flag.frame_index == 11 for flag in prediction_flags)
    assert all("learned-model predictions" in flag.message for flag in prediction_flags)
    assert all("robust patch" not in flag.message for flag in prediction_flags)

    outputs = export_tracking_results(tmp_path / "export", result, include_figures=True)
    with outputs["observations"].open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    learned_row = next(
        row for row in rows if row["frame_index"] == "11" and row["sensor_id"] == "S8"
    )
    assert learned_row["valid_holder_pose"] == "True"
    assert learned_row["direct_endpoint_observation_present"] == "False"
    assert learned_row["lower_endpoint_observed"] == "False"
    assert learned_row["upper_endpoint_observed"] == "False"
    assert learned_row["edge_observation_support"] == "learned_model_visible_prediction"
    assert learned_row["observation_source"] == "tapir_model_visible_prediction"

    provenance = json.loads(outputs["provenance"].read_text(encoding="utf-8"))
    assert provenance["evidence"]["source"] == (
        "investigator_digitized_initial_edges_plus_learned_point_predictions"
    )
    assert provenance["evidence"]["learned_coordinates_are_model_predictions_not_direct_observations"]
    assert provenance["evidence"]["support_only_pose_requires_explicit_rigid_patch_inference"] is False
    assert provenance["tracking_metadata"]["independent_ground_truth"] is False
    assert outputs["visibility_figure"].is_file()


def test_neural_backend_requires_all_eight_visible_unique_investigator_mappings() -> None:
    def predictor(request: NeuralInferenceRequest, **_: Any) -> PointTrackingPrediction:
        return _translated_prediction(request, np.zeros((1, 2)))

    tracker = TAPIRTracker(predictor=predictor)
    frames = _frames(1)

    with pytest.raises(ValueError, match="exactly eight"):
        tracker.track(frames, _edges()[:-1], _profile())
    duplicate = list(_edges())
    duplicate[-1] = HolderEdge(
        duplicate[0].sensor_id,
        duplicate[-1].lower_xy,
        duplicate[-1].upper_xy,
        frame_index=10,
    )
    with pytest.raises(ValueError, match="duplicate"):
        tracker.track(frames, duplicate, _profile())
    hidden = list(_edges())
    hidden[-1] = HolderEdge(
        hidden[-1].sensor_id,
        hidden[-1].lower_xy,
        hidden[-1].upper_xy,
        frame_index=10,
        visible=False,
    )
    with pytest.raises(ValueError, match="investigator-visible"):
        tracker.track(frames, hidden, _profile())
