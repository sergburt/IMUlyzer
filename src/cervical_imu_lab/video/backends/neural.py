"""Shared main-process adapter for isolated learned point trackers."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from typing import Any, Literal, Protocol

import numpy as np

from cervical_imu_lab.video.backends.base import (
    CancellationCallback,
    ProgressCallback,
    TrackingBackend,
    TrackingConfig,
)
from cervical_imu_lab.video.backends.neural_protocol import (
    PROTOCOL_VERSION,
    NeuralInferenceRequest,
    NeuralRuntimeManifest,
    PointTrackingPrediction,
    isolated_python_environment,
    isolated_worker_command,
    verify_checkpoint_sha256,
    with_model_input_resolution,
)
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from .neural_lifecycle import diagnostic_tail, frame_spool, runtime_budget, stop_worker_tree
from cervical_imu_lab.video.processing_log import CURRENT, ENV_DIRECTORY, event, measure, timed


class NeuralTrackingCancelled(RuntimeError):
    """Raised after the isolated worker is terminated by an explicit cancellation."""


@dataclass(frozen=True, slots=True)
class NeuralTrackingProgress:
    """Stage-local work, never an estimate of overall inference completion.

    Legacy ``progress(completed, total)`` callbacks remain frame-count callbacks.
    Interactive consumers should use ``stage_progress`` instead, because loading
    every frame does not mean that a learned tracker has finished inference.
    """

    stage: Literal["preparing", "inference", "finalizing"]
    backend_name: str
    completed: int = 0
    total: int | None = None
    detail: str = ""


class PointPredictionRunner(Protocol):
    def __call__(
        self,
        request: NeuralInferenceRequest,
        *,
        progress: ProgressCallback | None = None,
        cancelled: CancellationCallback | None = None,
    ) -> PointTrackingPrediction: ...


class IsolatedNeuralRuntimeClient:
    """Invoke one validated optional runtime without importing it in the GUI process."""

    def __init__(self, manifest: NeuralRuntimeManifest) -> None:
        self.manifest = manifest

    def __call__(
        self,
        request: NeuralInferenceRequest,
        *,
        progress: ProgressCallback | None = None,
        cancelled: CancellationCallback | None = None,
        inference_status: Callable[[str], None] | None = None,
    ) -> PointTrackingPrediction:
        if request.backend_id != self.manifest.backend_id:
            raise ValueError("neural request backend does not match its runtime client")
        if (self.manifest.manifest_path is None
                or request.manifest_path.resolve() != self.manifest.manifest_path):
            raise ValueError("neural request manifest path does not match its runtime client")
        effective_manifest = with_model_input_resolution(self.manifest, request.model_input_resolution)
        budget = runtime_budget(effective_manifest, request)
        with measure("parent_checkpoint_verification"):
            verify_checkpoint_sha256(effective_manifest)
        output = request.output_directory.resolve()
        output.mkdir(parents=True, exist_ok=True)
        encoded_manifest = json.dumps(
            effective_manifest.serializable_payload(), sort_keys=True, indent=2, allow_nan=False,
        ).encode("utf-8")
        snapshot_path = output / "runtime-bound.json"
        snapshot_path.write_bytes(encoded_manifest)
        snapshot_digest = sha256(encoded_manifest).hexdigest()
        bound_request = replace(
            request,
            manifest_path=snapshot_path,
            expected_runtime_manifest_sha256=snapshot_digest,
        )
        request_path = bound_request.write_json(output / "request.json")
        response_path = output / "response.json"
        tracks_path = output / "tracks_xy.npy"
        visible_path = output / "visible.npy"
        confidence_path = output / "confidence.npy"
        command = isolated_worker_command(effective_manifest, request_path)
        creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) if os.name == "nt" else 0
        timeout_s = budget["timeout_s"]
        event("runtime_budget", **budget)
        environment = isolated_python_environment(effective_manifest.repository_root)
        if CURRENT.get() is not None:
            environment[ENV_DIRECTORY] = str(CURRENT.get().directory)
        # File-backed output cannot deadlock on full unread PIPE buffers. Read only
        # bounded diagnostic tails into GUI memory after termination/completion.
        with (measure("isolated_worker_wall", **budget),
              open(output / "worker.stdout.log", "w+b") as out_log,
              open(output / "worker.stderr.log", "w+b") as err_log):
            process = subprocess.Popen(  # noqa: S603 - validated local runtime
                command, cwd=str(effective_manifest.repository_root),
                env=environment,
                stdout=out_log, stderr=err_log, creationflags=creationflags,
                start_new_session=os.name != "nt",
            )
            start = monotonic()
            last_status_check, last_status_text = 0., ""
            try:
                while process.poll() is None:
                    if cancelled is not None and cancelled():
                        raise NeuralTrackingCancelled(f"{self.manifest.backend_id} isolated tracking was cancelled")
                    if monotonic() - start > timeout_s:
                        raise TimeoutError(
                            f"{self.manifest.backend_id} isolated tracking exceeded {timeout_s:g} seconds "
                            f"({budget['scheduled_passes']} scheduled passes; "
                            f"{budget['scheduled_frame_evaluations']} frame evaluations)"
                        )
                    if inference_status is not None and monotonic() - last_status_check >= 1.:
                        last_status_check = monotonic()
                        try:
                            status = json.loads((output / "pass-cache-status.json").read_text(encoding="utf-8"))
                            detail = (f"{status['reused_passes']}/{status['total_passes']} passes reused · "
                                      f"{status['pending_passes']} to compute")
                            if status.get("current_holder"):
                                detail += f" · {status['current_holder']} {status['current_direction']}"
                            remaining = status.get("estimated_inference_remaining_s")
                            if remaining is not None:
                                detail += f" · estimated inference remaining {remaining / 60:.1f} min"
                            if detail != last_status_text:
                                inference_status(detail)
                                last_status_text = detail
                        except (OSError, ValueError, KeyError, TypeError):
                            pass
                    sleep(0.05)
            except BaseException as exc:
                try:
                    stop_worker_tree(process)
                except Exception as stop_error:
                    exc.add_note(f"Neural worker shutdown failed: {stop_error}")
                try:
                    detail = diagnostic_tail(err_log) or diagnostic_tail(out_log)
                    if detail:
                        exc.add_note(f"Worker diagnostic tail: {detail}")
                except OSError as log_error:
                    exc.add_note(f"Worker diagnostic log unavailable: {log_error}")
                raise
            stdout, stderr = diagnostic_tail(out_log), diagnostic_tail(err_log)
        if process.returncode != 0:
            detail = stderr.strip() or stdout.strip() or "no runtime diagnostic"
            raise RuntimeError(
                f"{self.manifest.backend_id} isolated worker failed with exit code "
                f"{process.returncode}: {detail[-4000:]}"
            )
        if not response_path.is_file():
            raise RuntimeError("neural worker completed without a response manifest")
        try:
            response = json.loads(response_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"cannot read neural worker response: {exc}") from exc
        if response.get("status") != "ok":
            raise RuntimeError(str(response.get("error", "neural worker reported failure")))
        if int(response.get("protocol_version", -1)) != PROTOCOL_VERSION:
            raise RuntimeError("neural worker response uses an incompatible protocol version")
        if str(response.get("request_id", "")) != request.request_id:
            raise RuntimeError("neural worker response does not match the submitted request")
        for path in (tracks_path, visible_path, confidence_path):
            if not path.is_file() or path.parent != output:
                raise RuntimeError(f"neural worker omitted required output {path.name}")
        worker_metadata = dict(response.get("metadata", {}))
        worker_metadata["runtime_budget"] = budget
        standard_worker = command[1:3] == ["-m", "cervical_imu_lab.video.backends.neural_worker"]
        attested_identity = worker_metadata.get("runtime_identity")
        if standard_worker or request.model_input_resolution is not None or attested_identity is not None:
            if (attested_identity != effective_manifest.runtime_identity()
                    or worker_metadata.get("runtime_manifest_sha256") != snapshot_digest
                    or worker_metadata.get("checkpoint_sha256_verified") is not True):
                raise RuntimeError("neural worker runtime identity does not match the bound request")
            worker_metadata["runtime_attestation_status"] = "bound_manifest_and_checkpoint_verified"
            worker_metadata["effective_runtime"] = effective_manifest.public_provenance()
        else:
            # Trusted custom workers remain supported, but their model execution
            # is not attested by the standard protocol and must not be labelled so.
            worker_metadata["runtime_attestation_status"] = "custom_worker_not_attested"
            worker_metadata["submitted_runtime"] = effective_manifest.public_provenance()
            worker_metadata.pop("effective_runtime", None)
        worker_metadata["runtime_snapshot_path"] = str(snapshot_path)
        worker_metadata["runtime_snapshot_sha256"] = snapshot_digest
        worker_metadata["requested_model_input_resolution"] = request.model_input_resolution
        with measure("read_worker_baseline_arrays"):
            prediction = PointTrackingPrediction(
                tracks_xy=np.load(tracks_path, allow_pickle=False),
                visible=np.load(visible_path, allow_pickle=False),
                confidence=np.load(confidence_path, allow_pickle=False),
                metadata=worker_metadata,
            )
        if request.tapnext_corrections is not None:
            from cervical_imu_lab.video.backends.tapnext_corrections import load_correction_passes

            metadata = dict(prediction.metadata)
            with measure("read_validate_correction_evidence"):
                metadata["tapnext_correction_passes"] = load_correction_passes(
                    output, metadata, request.tapnext_corrections,
                )
            prediction = PointTrackingPrediction(
                prediction.tracks_xy, prediction.visible, prediction.confidence, metadata
            )
        if progress is not None:
            progress(request.frame_shape[0], request.frame_shape[0])
        return prediction


class NeuralPointTrackerBackend(TrackingBackend):
    """Convert raw point-model output to the common rigid-holder result.

    A learned point coordinate is a model prediction, not a direct optical
    endpoint observation.  Except for the investigator-mapped first frame,
    both endpoints must be predicted visible, finite, inside the source frame,
    and distinct before a holder pose is exposed as valid.
    """

    backend_id = "neural"
    display_name = "Isolated neural point tracker"
    prediction_source = "neural_model_visible_prediction"

    def __init__(
        self,
        *,
        runtime: NeuralRuntimeManifest | None = None,
        predictor: PointPredictionRunner | None = None,
        config: TrackingConfig | None = None,
    ) -> None:
        if predictor is None and runtime is None:
            raise ValueError("an installed runtime or explicit prediction runner is required")
        if runtime is not None and runtime.backend_id != self.backend_id:
            raise ValueError(f"runtime {runtime.backend_id!r} cannot execute backend {self.backend_id!r}")
        self.runtime = runtime
        self.predictor = predictor if predictor is not None else IsolatedNeuralRuntimeClient(runtime)
        self.config = config or TrackingConfig()

    def track(
        self,
        frames: Iterable[np.ndarray | Any],
        initial_edges: Sequence[HolderEdge],
        profile: HolderGeometryProfile | None = None,
        *,
        frame_indices: Sequence[int] | None = None,
        timestamps_s: Sequence[float] | None = None,
        progress: ProgressCallback | None = None,
        cancelled: CancellationCallback | None = None,
        stage_progress: Callable[[NeuralTrackingProgress], None] | None = None,
        model_input_resolution: int | None = None,
        cache_context: dict[str, Any] | None = None,
        reuse_pass_cache: bool = True,
        _reviewed_keyframes: Mapping[int, Sequence[HolderEdge]] | None = None,
        _correction_agreement_threshold_px: float = 8.0,
        _correction_mode: str = "forward_backward",
    ) -> TrackingResult:
        edges = tuple(initial_edges)
        if self.runtime is not None:
            # Fail before spooling a long video if the requested checkpoint is absent.
            with_model_input_resolution(self.runtime, model_input_resolution)
        selected_profile = self._validate_inputs(edges, profile)
        query_points = np.concatenate([edge.endpoints_xy for edge in edges], axis=0)
        total_hint = len(frames) if hasattr(frames, "__len__") else None

        def report_stage(
            stage: Literal["preparing", "inference", "finalizing"],
            completed: int = 0,
            detail: str = "",
        ) -> None:
            if stage_progress is not None:
                stage_progress(
                    NeuralTrackingProgress(
                        stage,
                        self.display_name,
                        completed,
                        total_hint if stage == "preparing" else None,
                        detail,
                    )
                )

        report_stage("preparing")
        with frame_spool(self.backend_id) as temporary:
            temporary_path = Path(temporary)
            frames_path = temporary_path / "frames_rgb_uint8.bin"
            indices: list[int] = []
            timestamps: list[float] = []
            height = width = 0
            timestamp_evidence: set[str] = set()
            with measure("decode_preprocess_and_write_frame_spool"), frames_path.open("wb") as stream:
                for sequence_index, item in enumerate(frames):
                    if cancelled is not None and cancelled():
                        raise NeuralTrackingCancelled(
                            f"{self.backend_id} tracking was cancelled while preparing frames"
                        )
                    image, index, timestamp, evidence = self._decode_frame(
                        item,
                        sequence_index,
                        frame_indices,
                        timestamps_s,
                        default_start_index=edges[0].frame_index,
                    )
                    if sequence_index == 0:
                        height, width = image.shape[:2]
                    elif image.shape[:2] != (height, width):
                        raise ValueError("all neural-tracking frames must share one upright image shape")
                    stream.write(np.ascontiguousarray(image).tobytes(order="C"))
                    indices.append(index)
                    timestamps.append(timestamp)
                    timestamp_evidence.add(evidence)
                    if progress is not None:
                        progress(sequence_index + 1, total_hint)
                    report_stage("preparing", sequence_index + 1)
            frame_count = len(indices)
            event("frame_spool", frames=frame_count, height=height, width=width,
                  bytes=frames_path.stat().st_size)
            if frame_count == 0:
                raise ValueError("neural point tracking requires at least one decoded video frame")
            self._validate_sequence(indices, timestamps, frame_indices, timestamps_s)
            if any(edge.frame_index != indices[0] for edge in edges):
                raise ValueError("initial holder edges must be mapped on the first tracked frame")
            correction_payload = None
            if _reviewed_keyframes or _correction_mode != "forward_backward":
                from cervical_imu_lab.video.backends.tapnext_corrections import build_correction_payload

                correction_payload = build_correction_payload(
                    edges,
                    _reviewed_keyframes or {},
                    np.asarray(indices),
                    (height, width),
                    _correction_agreement_threshold_px,
                    mode=_correction_mode,
                )
            request = NeuralInferenceRequest(
                backend_id=self.backend_id,
                frames_path=frames_path,
                frame_shape=(frame_count, height, width, 3),
                query_points_xy=query_points,
                frame_indices=np.asarray(indices, dtype=np.int64),
                timestamps_s=np.asarray(timestamps, dtype=np.float64),
                output_directory=temporary_path / "output",
                manifest_path=(
                    self.runtime.manifest_path
                    if self.runtime is not None and self.runtime.manifest_path is not None
                    else temporary_path / "injected-runtime.json"
                ),
                tapnext_corrections=correction_payload,
                model_input_resolution=model_input_resolution,
                cache_context=cache_context,
                reuse_pass_cache=reuse_pass_cache,
            )
            if cancelled is not None and cancelled():
                raise NeuralTrackingCancelled(f"{self.backend_id} tracking was cancelled")
            detail = ""
            if self.runtime is not None:
                budget = runtime_budget(with_model_input_resolution(self.runtime, model_input_resolution), request)
                detail = (f"{budget['scheduled_passes']} scheduled passes · "
                          f"runtime limit {budget['timeout_s'] / 60:g} min")
            report_stage("inference", detail=detail)
            prediction = self.predictor(
                request,
                progress=progress,
                cancelled=cancelled,
                **({"inference_status": lambda detail: report_stage("inference", detail=detail)}
                   if isinstance(self.predictor, IsolatedNeuralRuntimeClient) else {}),
            )
            if cancelled is not None and cancelled():
                raise NeuralTrackingCancelled(f"{self.backend_id} tracking was cancelled")
            report_stage("finalizing")
            result = self._assemble_result(
                prediction,
                edges,
                selected_profile,
                np.asarray(indices, dtype=np.int64),
                np.asarray(timestamps, dtype=np.float64),
                (height, width),
                tuple(sorted(timestamp_evidence)),
            )
            if correction_payload is not None:
                from cervical_imu_lab.video.backends.tapnext_corrections import apply_corrections

                with measure("correction_fusion_and_validation"):
                    result = apply_corrections(
                        result, prediction, correction_payload, (height, width),
                        self._poses_from_endpoints, request_id=request.request_id,
                    )
            if cancelled is not None and cancelled():
                raise NeuralTrackingCancelled(f"{self.backend_id} tracking was cancelled")
            return result

    def _validate_inputs(
        self,
        edges: tuple[HolderEdge, ...],
        profile: HolderGeometryProfile | None,
    ) -> HolderGeometryProfile:
        if profile is None:
            raise ValueError("neural holder tracking requires investigator-verified holder geometry")
        if len(edges) != 8:
            raise ValueError("neural holder tracking requires exactly eight mapped holders")
        sensor_ids = tuple(edge.sensor_id for edge in edges)
        if len(sensor_ids) != len(set(sensor_ids)):
            raise ValueError("initial neural query mapping contains duplicate holder identities")
        if not set(sensor_ids).issubset(profile.sensor_ids):
            raise ValueError("mapped holder identities are absent from the geometry profile")
        if any(not edge.visible for edge in edges):
            raise ValueError("every initial neural query endpoint must be investigator-visible")
        return profile

    @timed("assemble_holder_result")
    def _assemble_result(
        self,
        prediction: PointTrackingPrediction,
        edges: tuple[HolderEdge, ...],
        profile: HolderGeometryProfile,
        frame_indices: np.ndarray,
        timestamps: np.ndarray,
        image_shape: tuple[int, int],
        timestamp_evidence: tuple[str, ...],
    ) -> TrackingResult:
        frame_count = len(frame_indices)
        holder_count = len(edges)
        expected_points = holder_count * 2
        if prediction.tracks_xy.shape != (frame_count, expected_points, 2):
            raise ValueError(
                "neural worker returned incompatible track shape; expected "
                f"{(frame_count, expected_points, 2)}, got {prediction.tracks_xy.shape}"
            )
        raw_tracks = np.asarray(prediction.tracks_xy, dtype=np.float64)
        raw_visible = np.asarray(prediction.visible, dtype=np.bool_)
        # PointTrackingPrediction intentionally freezes its audit arrays.  The
        # adapter assigns the investigator-reviewed first-frame confidence in
        # a holder-shaped working copy, never in the raw model evidence.
        raw_confidence = np.asarray(prediction.confidence, dtype=np.float64)
        height, width = image_shape
        finite = np.isfinite(raw_tracks).all(axis=2)
        in_bounds = (
            finite
            & (raw_tracks[..., 0] >= 0.0)
            & (raw_tracks[..., 0] <= width - 1.0)
            & (raw_tracks[..., 1] >= 0.0)
            & (raw_tracks[..., 1] <= height - 1.0)
        )
        effective_point_visible = raw_visible & in_bounds
        raw_edges = raw_tracks.reshape(frame_count, holder_count, 2, 2)
        point_visible = effective_point_visible.reshape(frame_count, holder_count, 2)
        point_confidence = raw_confidence.reshape(frame_count, holder_count, 2).copy()
        distinct = np.linalg.norm(raw_edges[..., 1, :] - raw_edges[..., 0, :], axis=2) > 1e-9
        valid = np.all(point_visible, axis=2) & distinct

        endpoints = np.full_like(raw_edges, np.nan)
        endpoints[valid] = raw_edges[valid]
        # The first frame is the direct investigator mapping, not a model
        # observation.  Preserve it exactly even if model preprocessing moves
        # the returned query by a fraction of a pixel.
        endpoints[0] = np.asarray([edge.endpoints_xy for edge in edges], dtype=np.float64)
        valid[0] = True
        point_visible[0] = True
        point_confidence[0] = 1.0

        centers, orientation = self._poses_from_endpoints(endpoints, valid, profile)
        confidence = np.zeros((frame_count, holder_count), dtype=np.float64)
        confidence[valid] = np.min(point_confidence, axis=2)[valid]
        confidence[0] = np.asarray([edge.confidence for edge in edges], dtype=np.float64)
        endpoint_observed = np.zeros((frame_count, holder_count, 2), dtype=np.bool_)
        endpoint_observed[0] = True
        source = np.full((frame_count, holder_count), "missing", dtype="<U64")
        source[valid] = self.prediction_source
        source[0] = "investigator_reviewed_initial_keyframe"

        initial_length = np.asarray([edge.length_px for edge in edges], dtype=np.float64)
        edge_length = np.linalg.norm(endpoints[..., 1, :] - endpoints[..., 0, :], axis=2)
        edge_ratio = np.full((frame_count, holder_count), np.nan, dtype=np.float64)
        edge_ratio[valid] = (edge_length / initial_length[None, :])[valid]
        runtime_provenance = (
            dict(prediction.metadata.get("effective_runtime", self.runtime.public_provenance()))
            if self.runtime
            else {
                "injected_prediction_runner": True,
                "backend_id": self.backend_id,
            }
        )
        labels = tuple(
            label for edge in edges for label in (f"{edge.sensor_id}:lower", f"{edge.sensor_id}:upper")
        )
        return TrackingResult(
            backend_id=self.backend_id,
            sensor_ids=tuple(edge.sensor_id for edge in edges),
            frame_indices=frame_indices,
            timestamps_s=timestamps,
            endpoints_xy=endpoints,
            centers_xy=centers,
            orientation_rad=orientation,
            confidence=confidence,
            valid=valid,
            profile=profile,
            edge_length_ratio=edge_ratio,
            endpoint_observed=endpoint_observed,
            observation_source=source,
            metadata={
                "implementation_version": "isolated_neural_point_adapter_v1",
                "tracking_config": asdict(self.config),
                "runtime": runtime_provenance,
                "worker_metadata": dict(prediction.metadata),
                "query_point_labels": labels,
                "model_point_visibility": raw_visible,
                "effective_in_frame_point_visibility": effective_point_visible,
                "model_point_confidence": raw_confidence,
                "raw_model_tracks_xy": raw_tracks,
                "review_image_size_wh": [width, height],
                "point_confidence_semantics": str(
                    prediction.metadata.get("confidence_semantics", "backend-reported; uncalibrated")
                ),
                "holder_validity_policy": (
                    "both model-visible endpoints finite, within the upright source image, and "
                    "geometrically distinct; no edge-length plausibility gate"
                ),
                "endpoint_observation_policy": (
                    "only the investigator-mapped first frame is a direct endpoint observation; "
                    "later learned coordinates are model predictions"
                ),
                "occluded_prediction_policy": (
                    "raw point-model coordinates are retained in metadata for audit but hidden or "
                    "out-of-frame points never create valid holder poses"
                ),
                "timestamp_evidence": timestamp_evidence,
                "automatic_reacquisition_is_model_prediction": True,
                "metric_scale_evidence": (
                    "investigator-verified holder rear-edge height; not camera calibration"
                ),
                "independent_ground_truth": False,
            },
        )

    @staticmethod
    def _poses_from_endpoints(
        endpoints: np.ndarray,
        valid: np.ndarray,
        profile: HolderGeometryProfile,
    ) -> tuple[np.ndarray, np.ndarray]:
        centers = np.full(endpoints.shape[:2] + (2,), np.nan, dtype=np.float64)
        orientation = np.full(endpoints.shape[:2], np.nan, dtype=np.float64)
        vector = endpoints[..., 1, :] - endpoints[..., 0, :]
        length = np.linalg.norm(vector, axis=2)
        tangent = np.divide(
            vector,
            length[..., None],
            out=np.full_like(vector, np.nan),
            where=length[..., None] > 1e-9,
        )
        normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=2)
        scale_length = profile.centre_scale_length(length)[..., None]
        calculated = np.mean(endpoints, axis=2) + scale_length / profile.edge_height_mm * (
            profile.center_offset_parallel_mm * tangent
            + profile.facing_sign * profile.center_offset_normal_mm * normal
        )
        centers[valid] = calculated[valid]
        angles = np.arctan2(vector[..., 1], vector[..., 0])
        orientation[valid] = angles[valid]
        return centers, orientation

    def _decode_frame(
        self,
        item: Any,
        sequence_index: int,
        frame_indices: Sequence[int] | None,
        timestamps_s: Sequence[float] | None,
        *,
        default_start_index: int,
    ) -> tuple[np.ndarray, int, float, str]:
        if isinstance(item, np.ndarray):
            image = np.asarray(item)
        elif hasattr(item, "image_rgb"):
            image = np.asarray(item.image_rgb)
        elif hasattr(item, "image_bgr"):
            image = np.asarray(item.image_bgr)[..., ::-1]
        elif hasattr(item, "image"):
            image = np.asarray(item.image)
        else:
            raise TypeError("neural tracking frames must expose an RGB image array")
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("neural tracking requires three-channel upright RGB frames")
        if image.dtype != np.uint8:
            if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
                raise ValueError("neural tracking frame pixels must be finite numeric RGB values")
            if np.any((image < 0) | (image > 255)):
                raise ValueError("neural tracking frame pixels must lie in [0, 255]")
            image = np.rint(image).astype(np.uint8)
        else:
            image = np.ascontiguousarray(image)

        if frame_indices is not None:
            try:
                index = int(frame_indices[sequence_index])
            except IndexError as exc:
                raise ValueError("explicit frame indices are shorter than the frame sequence") from exc
        elif hasattr(item, "index"):
            index = int(item.index)
        elif hasattr(item, "frame_index"):
            index = int(item.frame_index)
        else:
            index = default_start_index + sequence_index

        if timestamps_s is not None:
            try:
                timestamp = float(timestamps_s[sequence_index])
            except IndexError as exc:
                raise ValueError("explicit timestamps are shorter than the frame sequence") from exc
            evidence = "explicit frame presentation timestamps"
        elif hasattr(item, "timestamp_s"):
            timestamp = float(item.timestamp_s)
            evidence = "decoded frame presentation timestamp"
        elif hasattr(item, "timestamp_seconds"):
            timestamp = float(item.timestamp_seconds)
            evidence = "decoded frame presentation timestamp"
        elif self.config.assumed_frame_rate_hz is not None:
            timestamp = index / self.config.assumed_frame_rate_hz
            evidence = "explicitly assumed constant frame rate; not presentation timestamps"
        else:
            timestamp = float(index)
            evidence = "frame index only; not calibrated seconds"
        return image, index, timestamp, evidence

    @staticmethod
    def _validate_sequence(
        indices: list[int],
        timestamps: list[float],
        explicit_indices: Sequence[int] | None,
        explicit_timestamps: Sequence[float] | None,
    ) -> None:
        if explicit_indices is not None and len(explicit_indices) != len(indices):
            raise ValueError("explicit frame indices must exactly match the frame sequence")
        if explicit_timestamps is not None and len(explicit_timestamps) != len(indices):
            raise ValueError("explicit timestamps must exactly match the frame sequence")
        index_array = np.asarray(indices, dtype=np.int64)
        timestamp_array = np.asarray(timestamps, dtype=np.float64)
        if np.any(index_array < 0) or (len(index_array) > 1 and np.any(np.diff(index_array) <= 0)):
            raise ValueError("neural tracking frame indices must be non-negative and increasing")
        if not np.isfinite(timestamp_array).all() or (
            len(timestamp_array) > 1 and np.any(np.diff(timestamp_array) <= 0)
        ):
            raise ValueError("neural tracking timestamps must be finite and strictly increasing")


__all__ = [
    "IsolatedNeuralRuntimeClient",
    "NeuralPointTrackerBackend",
    "NeuralTrackingCancelled",
    "NeuralTrackingProgress",
    "PointPredictionRunner",
]
