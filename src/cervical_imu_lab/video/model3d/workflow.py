"""UI-agnostic end-to-end provider for STEP model diagnostics."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cervical_imu_lab.loading_diagnostics import loading_stage

from ..models import TrackingResult
from .assets import (
    AnalyticalHolderSpec,
    CadLandmark,
    CadModelFrame,
    HolderCadAsset,
    HolderMesh,
    TessellationCancelled,
    TessellationRequest,
    holder_mesh_content_sha256,
    ingest_holder_step,
    tessellate_holder_asset,
)
from .overlap import (
    ModelOverlapReport,
    OverlapSensitivityConfiguration,
    OverlapThresholds,
    build_model_overlap_report,
)
from .persistence import (
    _validate_npz_container,
    load_model_overlap_report_npz,
    load_video_driven_pose_series_npz,
    save_model_overlap_report_npz,
    save_video_driven_pose_series_npz,
    verify_model_overlap_csv_bundle,
    write_model_overlap_csv_bundle,
)
from .poses import (
    CadPoseRegistration,
    Planar25DConfiguration,
    VideoDrivenModelPoseSeries,
    build_video_driven_pose_series,
)

CancelCheck = Callable[[], bool]
ProgressCallback = Callable[[str, int, int, str], None]

_WORKFLOW_SCHEMA_VERSION = "model3d-diagnostic-workflow-v1"
# Incremental per-frame provenance can legitimately exceed the old 2 MB cap.
# Keep a bounded JSON budget and apply identical limits before save and load.
_MAX_BUNDLE_MANIFEST_BYTES = 32_000_000
_MAX_BUNDLE_MEMBER_BYTES = 256_000_000
_MAX_BUNDLE_TOTAL_BYTES = 512_000_000


def _validate_bundle_sizes(sizes: dict[str, int]) -> None:
    if (any(size > _MAX_BUNDLE_MEMBER_BYTES for size in sizes.values())
            or sum(sizes.values()) > _MAX_BUNDLE_TOTAL_BYTES):
        raise ValueError("model3d bundle exceeds the safe uncompressed-size limit")
    if sizes["bundle_manifest.json"] > _MAX_BUNDLE_MANIFEST_BYTES:
        raise ValueError("model3d bundle manifest exceeds the safe size limit")


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _validate_sha256(value: str, *, label: str) -> str:
    digest = value.strip().lower()
    if len(digest) != 64:
        raise ValueError(f"{label} must contain 64 hexadecimal characters")
    try:
        int(digest, 16)
    except ValueError as error:
        raise ValueError(f"{label} must be hexadecimal") from error
    return digest


def discover_single_holder_step(directory: str | Path) -> Path:
    """Discover exactly one STEP file; ambiguity fails closed."""

    source = Path(directory).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"3-D model directory is unavailable: {source}")
    candidates = sorted(
        (item.resolve() for item in source.iterdir() if item.suffix.lower() in {".step", ".stp"}),
        key=lambda item: item.name.casefold(),
    )
    if len(candidates) != 1:
        raise RuntimeError(f"expected exactly one holder STEP file in {source}; found {len(candidates)}")
    return candidates[0]


@dataclass(frozen=True, slots=True)
class Model3DWorkflowRequest:
    model_directory: str
    cache_directory: str
    source_video_sha256: str
    acquisition_image_size_px: tuple[int, int]
    presentation_pts: tuple[int, ...]
    presentation_time_base_s: float
    presentation_start_pts: int
    model_frame: CadModelFrame
    landmarks: tuple[CadLandmark, ...]
    registration: CadPoseRegistration
    expected_step_sha256: str | None = None
    tessellation: TessellationRequest = field(default_factory=TessellationRequest)
    planar_configuration: Planar25DConfiguration = field(default_factory=Planar25DConfiguration)
    overlap_thresholds: OverlapThresholds = field(default_factory=OverlapThresholds)
    sensitivity: OverlapSensitivityConfiguration = field(default_factory=OverlapSensitivityConfiguration)
    freecad_cmd: str | None = None
    analytical_fallback: AnalyticalHolderSpec | None = None
    force_analytical_fallback: bool = False
    require_real_step_mesh: bool = True
    schema_version: str = _WORKFLOW_SCHEMA_VERSION
    step_path: str | None = None

    def __post_init__(self) -> None:
        model_directory = Path(self.model_directory).expanduser().resolve()
        cache_directory = Path(self.cache_directory).expanduser().resolve()
        width, height = (int(item) for item in self.acquisition_image_size_px)
        if width <= 0 or height <= 0:
            raise ValueError("workflow acquisition image dimensions must be positive")
        landmarks = tuple(self.landmarks)
        presentation_pts = tuple(int(value) for value in self.presentation_pts)
        if not landmarks:
            raise ValueError("workflow needs reviewed CAD landmarks before model posing")
        if not self.registration.reviewed:
            raise ValueError("workflow requires an investigator-reviewed CAD registration")
        if any(not landmark.reviewed for landmark in landmarks):
            raise ValueError("workflow cannot use unreviewed CAD landmarks")
        if not presentation_pts or any(
            current <= previous
            for previous, current in zip(presentation_pts, presentation_pts[1:], strict=False)
        ):
            raise ValueError("workflow presentation PTS must be non-empty and strictly increasing")
        time_base = float(self.presentation_time_base_s)
        if not np.isfinite(time_base) or time_base <= 0.0:
            raise ValueError("workflow presentation time base must be positive and finite")
        expected_step = self.expected_step_sha256
        if expected_step is not None:
            expected_step = _validate_sha256(expected_step, label="expected STEP SHA-256")
        if self.require_real_step_mesh and expected_step is None:
            raise ValueError("production model diagnostics require the expected STEP SHA-256")
        object.__setattr__(self, "model_directory", str(model_directory))
        object.__setattr__(self, "cache_directory", str(cache_directory))
        object.__setattr__(
            self,
            "source_video_sha256",
            _validate_sha256(self.source_video_sha256, label="source-video SHA-256"),
        )
        object.__setattr__(self, "acquisition_image_size_px", (width, height))
        object.__setattr__(self, "landmarks", landmarks)
        object.__setattr__(self, "presentation_pts", presentation_pts)
        object.__setattr__(self, "presentation_time_base_s", time_base)
        object.__setattr__(self, "presentation_start_pts", int(self.presentation_start_pts))
        object.__setattr__(self, "expected_step_sha256", expected_step)

    @property
    def request_sha256(self) -> str:
        return _sha256_text(_canonical_json(self.identity_dict()))

    def to_dict(self) -> dict[str, Any]:
        return {
            **({"step_path": self.step_path} if self.step_path else {}),
            "schema_version": self.schema_version,
            "model_directory": self.model_directory,
            "cache_directory": self.cache_directory,
            "source_video_sha256": self.source_video_sha256,
            "acquisition_image_size_px": list(self.acquisition_image_size_px),
            "presentation_pts": list(self.presentation_pts),
            "presentation_time_base_s": self.presentation_time_base_s,
            "presentation_start_pts": self.presentation_start_pts,
            "model_frame": self.model_frame.to_dict(),
            "landmarks": [item.to_dict() for item in self.landmarks],
            "registration": self.registration.to_dict(),
            "expected_step_sha256": self.expected_step_sha256,
            "tessellation": self.tessellation.to_dict(),
            "planar_configuration": self.planar_configuration.to_dict(),
            "overlap_thresholds": self.overlap_thresholds.to_dict(),
            "sensitivity": self.sensitivity.to_dict(),
            "freecad_cmd": self.freecad_cmd,
            "analytical_fallback": (
                None if self.analytical_fallback is None else self.analytical_fallback.to_dict()
            ),
            "force_analytical_fallback": self.force_analytical_fallback,
            "require_real_step_mesh": self.require_real_step_mesh,
        }

    def identity_dict(self) -> dict[str, Any]:
        """Relocation-safe scientific request identity; paths remain provenance only."""

        payload = self.to_dict()
        payload.pop("model_directory")
        payload.pop("cache_directory")
        payload.pop("freecad_cmd")
        payload.pop("step_path", None)
        return payload


@dataclass(frozen=True, slots=True)
class Model3DDiagnosticBundle:
    """Provider-ready sidecar bundle with no mutable primary-result reference."""

    request_sha256: str
    source_video_sha256: str
    acquisition_image_size_px: tuple[int, int]
    cad_asset: HolderCadAsset
    mesh: HolderMesh
    poses: VideoDrivenModelPoseSeries
    overlap: ModelOverlapReport
    schema_version: str = _WORKFLOW_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_sha256(self.request_sha256, label="workflow request SHA-256")
        _validate_sha256(self.source_video_sha256, label="source-video SHA-256")
        if self.cad_asset.asset_sha256 != self.mesh.asset_sha256:
            raise ValueError("bundle CAD asset and mesh evidence do not match")
        if self.cad_asset.asset_sha256 != self.poses.cad_asset_sha256:
            raise ValueError("bundle CAD asset and pose evidence do not match")
        if self.source_video_sha256 != self.poses.source_video_sha256:
            raise ValueError("bundle source video and pose evidence do not match")
        if self.poses.pose_series_sha256 != self.overlap.pose_series_sha256:
            raise ValueError("bundle pose and overlap evidence do not match")
        if self.mesh.mesh_sha256 != self.overlap.mesh_sha256:
            raise ValueError("bundle mesh and overlap evidence do not match")
        if self.acquisition_image_size_px != self.overlap.acquisition_image_size_px:
            raise ValueError("bundle image size and overlap projection space do not match")
        if not np.array_equal(self.poses.frame_indices, self.overlap.frame_indices):
            raise ValueError("bundle pose and overlap frame timelines do not match")
        if not np.array_equal(self.poses.timestamps_s, self.overlap.timestamps_s):
            raise ValueError("bundle pose and overlap presentation timelines do not match")

    @property
    def bundle_sha256(self) -> str:
        return _sha256_text(
            _canonical_json(
                {
                    "schema_version": self.schema_version,
                    "request_sha256": self.request_sha256,
                    "source_video_sha256": self.source_video_sha256,
                    "acquisition_image_size_px": list(self.acquisition_image_size_px),
                    "cad_asset_sha256": self.cad_asset.asset_sha256,
                    "mesh_sha256": self.mesh.mesh_sha256,
                    "mesh_evidence_sha256": self.mesh.to_manifest_dict()["evidence_sha256"],
                    "pose_series_sha256": self.poses.pose_series_sha256,
                    "overlap_report_sha256": self.overlap.report_sha256,
                }
            )
        )

    def to_provider_dict(self) -> dict[str, Any]:
        """Small immutable manifest suitable for UI/service provider registration."""

        return {
            "schema_version": self.schema_version,
            "request_sha256": self.request_sha256,
            "source_video_sha256": self.source_video_sha256,
            "acquisition_image_size_px": list(self.acquisition_image_size_px),
            "cad_asset": self.cad_asset.to_dict(),
            "mesh": self.mesh.to_manifest_dict(),
            "poses": self.poses.to_dict(include_arrays=False),
            "overlap": self.overlap.to_dict(include_arrays=False),
            "scientific_role": "diagnostic_sidecar_no_video_or_imu_write_back",
        }


def _check_cancel(cancelled: CancelCheck | None, stage: str) -> None:
    if cancelled is not None and cancelled():
        raise TessellationCancelled(f"model diagnostic workflow cancelled before {stage}")


def _progress(
    callback: ProgressCallback | None,
    stage: str,
    completed: int,
    total: int,
    message: str,
) -> None:
    if callback is not None:
        callback(stage, completed, total, message)


def run_model3d_diagnostic_workflow(
    tracking: TrackingResult,
    request: Model3DWorkflowRequest,
    *,
    cancelled: CancelCheck | None = None,
    progress: ProgressCallback | None = None,
    _prepare_only: bool = False,
    previous_bundle=None,
) -> Model3DDiagnosticBundle:
    """Run discover/ingest/tessellate/pose/overlap as one cancellable sidecar."""

    from .multi_model import MultiModelRequest, run_multi_model

    if isinstance(request, MultiModelRequest):
        return run_multi_model(tracking, request, cancelled=cancelled, progress=progress,
                               previous_bundle=previous_bundle)
    total = 5
    _check_cancel(cancelled, "STEP discovery")
    step_path = (
        Path(request.step_path) if request.step_path else discover_single_holder_step(request.model_directory)
    )
    _progress(progress, "discover", 1, total, step_path.name)
    _check_cancel(cancelled, "STEP ingestion")
    asset = ingest_holder_step(
        step_path,
        model_frame=request.model_frame,
        landmarks=request.landmarks,
    )
    if request.expected_step_sha256 is not None and asset.source_sha256 != request.expected_step_sha256:
        raise RuntimeError("discovered STEP bytes do not match the reviewed request identity")
    request.registration.validate_asset(asset)
    _progress(progress, "ingest", 2, total, asset.source_sha256)
    _check_cancel(cancelled, "STEP tessellation")
    mesh = tessellate_holder_asset(
        asset,
        request.cache_directory,
        request=request.tessellation,
        freecad_cmd=request.freecad_cmd,
        analytical_fallback=request.analytical_fallback,
        force_analytical_fallback=request.force_analytical_fallback,
        cancelled=cancelled,
    )
    if request.require_real_step_mesh and mesh.mesh_source != "freecad_step":
        raise RuntimeError(
            "production model diagnostics require the real STEP tessellation; "
            "analytical fallback is test-only"
        )
    _progress(progress, "tessellate", 3, total, mesh.mesh_sha256)
    _check_cancel(cancelled, "video-driven model pose")
    poses = build_video_driven_pose_series(
        tracking,
        asset,
        request.registration,
        source_video_sha256=request.source_video_sha256,
        presentation_pts=request.presentation_pts,
        presentation_time_base_s=request.presentation_time_base_s,
        presentation_start_pts=request.presentation_start_pts,
        configuration=request.planar_configuration,
        previous=None if previous_bundle is None else previous_bundle.poses,
    )
    _progress(progress, "pose", 4, total, poses.pose_series_sha256)
    if _prepare_only:
        return asset, mesh, poses
    _check_cancel(cancelled, "projected overlap diagnostics")
    overlap = build_model_overlap_report(
        poses,
        mesh,
        thresholds=request.overlap_thresholds,
        sensitivity_configuration=request.sensitivity,
        acquisition_image_size_px=request.acquisition_image_size_px,
        cancelled=cancelled,
        previous=previous_bundle,
        reuse_progress=lambda reused, total: _progress(
            progress, "reuse", reused, total, f"Reusing {reused:,}/{total:,} unchanged frames"),
        progress=lambda completed, frame_total: _progress(
            progress,
            "overlap_frames",
            completed,
            frame_total,
            f"projected STEP overlap {completed:,}/{frame_total:,} frames",
        ),
    )
    _progress(progress, "overlap", 5, total, overlap.report_sha256)
    return Model3DDiagnosticBundle(
        request_sha256=request.request_sha256,
        source_video_sha256=request.source_video_sha256,
        acquisition_image_size_px=request.acquisition_image_size_px,
        cad_asset=asset,
        mesh=mesh,
        poses=poses,
        overlap=overlap,
    )


def save_model3d_bundle_zip(
    bundle: Model3DDiagnosticBundle,
    path: str | Path,
    *,
    cancelled: CancelCheck | None = None,
) -> Path:
    """Atomically export the manifest, mesh, poses, overlap, and CSV evidence."""

    from .multi_model import MultiModelBundle, save_multi_model

    if isinstance(bundle, MultiModelBundle):
        return save_multi_model(bundle, path, cancelled=cancelled)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary_zip = Path(temporary_name)
    try:
        _check_cancel(cancelled, "bundle serialization")
        with tempfile.TemporaryDirectory(prefix="cervical_imu_model3d_export_") as temp_name:
            temp = Path(temp_name)
            with (temp / "holder_mesh.npz").open("wb") as handle:
                np.savez_compressed(
                    handle,
                    vertices_mm=bundle.mesh.vertices_mm,
                    faces=bundle.mesh.faces,
                    manifest_json=np.asarray(_canonical_json(bundle.mesh.to_manifest_dict())),
                )
            _check_cancel(cancelled, "pose serialization")
            save_video_driven_pose_series_npz(bundle.poses, temp / "video_driven_poses.npz")
            _check_cancel(cancelled, "overlap serialization")
            save_model_overlap_report_npz(bundle.overlap, temp / "model_overlap.npz")
            _check_cancel(cancelled, "CSV serialization")
            write_model_overlap_csv_bundle(bundle.overlap, temp, stem="model_overlap")
            member_receipts: dict[str, dict[str, object]] = {}
            for file_path in sorted(temp.iterdir(), key=lambda item: item.name):
                _check_cancel(cancelled, f"receipt generation for {file_path.name}")
                digest = hashlib.sha256()
                with file_path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                        _check_cancel(cancelled, f"hashing {file_path.name}")
                member_receipts[file_path.name] = {
                    "sha256": digest.hexdigest(),
                    "size_bytes": file_path.stat().st_size,
                }
            (temp / "bundle_manifest.json").write_text(
                _canonical_json(
                    {
                        **bundle.to_provider_dict(),
                        "bundle_sha256": bundle.bundle_sha256,
                        "member_receipts": member_receipts,
                    }
                ),
                encoding="utf-8",
                newline="\n",
            )
            _validate_bundle_sizes({file.name: file.stat().st_size for file in temp.iterdir()})
            _check_cancel(cancelled, "ZIP creation")
            with zipfile.ZipFile(
                temporary_zip,
                mode="w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            ) as archive:
                for file_path in sorted(temp.iterdir(), key=lambda item: item.name):
                    _check_cancel(cancelled, f"archiving {file_path.name}")
                    archive.write(file_path, arcname=file_path.name)
        _check_cancel(cancelled, "atomic bundle publication")
        os.replace(temporary_zip, target)
    finally:
        temporary_zip.unlink(missing_ok=True)
    return target


@loading_stage("3D sidecar archive decoding and verification", nested_only=True)
def load_model3d_bundle_zip(
    path: str | Path,
    *,
    expected_source_video_sha256: str | None = None,
    require_real_step_mesh: bool = True,
    _allow_multi: bool = True,
) -> Model3DDiagnosticBundle:
    """Load and hash-verify one sidecar bundle without executing the producer."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if _allow_multi:
        with zipfile.ZipFile(source) as probe:
            if "bundle_manifest.json" not in probe.namelist():
                from .multi_model import load_multi_model

                return load_multi_model(source, expected_source_video_sha256=expected_source_video_sha256,
                                        require_real_step_mesh=require_real_step_mesh)
    evidence_members = {
        "holder_mesh.npz",
        "video_driven_poses.npz",
        "model_overlap.npz",
        "model_overlap_frame_metrics.csv",
        "model_overlap_events.csv",
        "model_overlap_trial_summaries.csv",
    }
    required = {
        "bundle_manifest.json",
        *evidence_members,
    }
    with zipfile.ZipFile(source) as archive:
        infos = archive.infolist()
        raw_names = [item.filename for item in infos]
        names = set(raw_names)
        if len(raw_names) != len(names):
            raise ValueError("model3d bundle contains duplicate ZIP member names")
        missing = required - names
        if missing:
            raise ValueError(f"model3d bundle is missing: {', '.join(sorted(missing))}")
        unexpected = names - required
        if unexpected:
            raise ValueError("model3d bundle contains unexpected members: " + ", ".join(sorted(unexpected)))
        if any(Path(name).is_absolute() or ".." in Path(name).parts for name in names):
            raise ValueError("model3d bundle contains an unsafe archive path")
        if any(info.flag_bits & 0x1 for info in infos):
            raise ValueError("encrypted model3d bundle members are unsupported")
        _validate_bundle_sizes({info.filename: info.file_size for info in infos})
        with archive.open("bundle_manifest.json") as stream:
            manifest_bytes = stream.read(_MAX_BUNDLE_MANIFEST_BYTES + 1)
        if len(manifest_bytes) > _MAX_BUNDLE_MANIFEST_BYTES:
            raise ValueError("model3d bundle manifest exceeds the safe size limit")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("model3d bundle manifest must be an object")
        expected_bundle = _validate_sha256(
            str(manifest.get("bundle_sha256", "")),
            label="bundle SHA-256",
        )
        receipts = manifest.get("member_receipts")
        if not isinstance(receipts, dict) or set(receipts) != evidence_members:
            raise ValueError("model3d bundle member receipts are missing or incomplete")
        expected_member_hashes: dict[str, str] = {}
        for name in sorted(evidence_members):
            receipt = receipts.get(name)
            if not isinstance(receipt, dict):
                raise ValueError(f"model3d bundle receipt for {name} is invalid")
            expected_member_hash = _validate_sha256(
                str(receipt.get("sha256", "")),
                label=f"{name} SHA-256",
            )
            if archive.getinfo(name).file_size != int(receipt.get("size_bytes", -1)):
                raise ValueError(f"model3d bundle member size mismatch: {name}")
            expected_member_hashes[name] = expected_member_hash
        with tempfile.TemporaryDirectory(prefix="cervical_imu_model3d_load_") as temp_name:
            temp = Path(temp_name)
            for name in evidence_members:
                digest = hashlib.sha256()
                size = 0
                with archive.open(name) as source_stream, (temp / name).open("wb") as target_stream:
                    for block in iter(lambda: source_stream.read(1024 * 1024), b""):
                        size += len(block)
                        if size > _MAX_BUNDLE_MEMBER_BYTES:
                            raise ValueError(f"model3d bundle member expanded beyond limit: {name}")
                        digest.update(block)
                        target_stream.write(block)
                if digest.hexdigest() != expected_member_hashes[name]:
                    raise ValueError(f"model3d bundle member hash mismatch: {name}")
            holder_mesh_path = temp / "holder_mesh.npz"
            _validate_npz_container(
                holder_mesh_path,
                {"vertices_mm", "faces", "manifest_json"},
            )
            with np.load(holder_mesh_path, allow_pickle=False) as mesh_payload:
                mesh_manifest = json.loads(str(mesh_payload["manifest_json"].item()))
                mesh = HolderMesh(
                    vertices_mm=mesh_payload["vertices_mm"],
                    faces=mesh_payload["faces"],
                    asset_sha256=str(mesh_manifest["asset_sha256"]),
                    mesh_sha256=str(mesh_manifest["mesh_sha256"]),
                    cache_key=str(mesh_manifest["cache_key"]),
                    mesh_source=str(mesh_manifest["mesh_source"]),
                    engine_identity=str(mesh_manifest["engine_identity"]),
                    request=TessellationRequest(**mesh_manifest["request"]),
                    metadata=mesh_manifest.get("metadata", {}),
                )
                if holder_mesh_content_sha256(mesh.vertices_mm, mesh.faces) != mesh.mesh_sha256:
                    raise ValueError("model3d bundle mesh geometry hash does not match")
                if str(mesh_manifest.get("evidence_sha256", "")) != str(
                    mesh.to_manifest_dict()["evidence_sha256"]
                ):
                    raise ValueError("model3d bundle mesh evidence hash does not match")
                if require_real_step_mesh and mesh.mesh_source != "freecad_step":
                    raise ValueError("production model diagnostics require a real STEP-derived mesh")
            poses = load_video_driven_pose_series_npz(temp / "video_driven_poses.npz")
            overlap = load_model_overlap_report_npz(temp / "model_overlap.npz")
            verify_model_overlap_csv_bundle(overlap, temp)
    cad_payload = manifest.get("cad_asset")
    if not isinstance(cad_payload, dict):
        raise ValueError("model3d bundle has no CAD asset manifest")
    frame_payload = cad_payload.get("model_frame", {})
    asset = HolderCadAsset(
        source_path=str(cad_payload["source_path"]),
        source_name=str(cad_payload["source_name"]),
        source_sha256=str(cad_payload["source_sha256"]),
        size_bytes=int(cad_payload["size_bytes"]),
        units=str(cad_payload["units"]),
        units_evidence=str(cad_payload["units_evidence"]),
        model_frame=CadModelFrame(
            origin_mm=tuple(frame_payload.get("origin_mm", (0.0, 0.0, 0.0))),
            x_axis=tuple(frame_payload.get("x_axis", (1.0, 0.0, 0.0))),
            y_axis=tuple(frame_payload.get("y_axis", (0.0, 1.0, 0.0))),
            z_axis=tuple(frame_payload.get("z_axis", (0.0, 0.0, 1.0))),
            label=str(frame_payload.get("label", "cad_native")),
        ),
        landmarks=tuple(
            CadLandmark(
                name=str(item["name"]),
                point_mm=tuple(item["point_mm"]),
                role=str(item["role"]),
                reviewed=bool(item.get("reviewed", True)),
            )
            for item in cad_payload.get("landmarks", ())
        ),
        step_metadata=cad_payload.get("step_metadata", {}),
        schema_version=str(cad_payload.get("schema_version", "holder-cad-asset-v1")),
    )
    bundle = Model3DDiagnosticBundle(
        request_sha256=str(manifest["request_sha256"]),
        source_video_sha256=str(manifest["source_video_sha256"]),
        acquisition_image_size_px=tuple(manifest["acquisition_image_size_px"]),
        cad_asset=asset,
        mesh=mesh,
        poses=poses,
        overlap=overlap,
        schema_version=str(manifest.get("schema_version", _WORKFLOW_SCHEMA_VERSION)),
    )
    if bundle.bundle_sha256 != expected_bundle:
        raise ValueError("model3d bundle manifest hash does not match its reconstructed evidence")
    if expected_source_video_sha256 is not None:
        expected = _validate_sha256(
            expected_source_video_sha256,
            label="expected source-video SHA-256",
        )
        if bundle.source_video_sha256 != expected:
            raise ValueError("model3d bundle belongs to another source video")
    return bundle


def _atomic_copy_sidecar(source, target, *, cancelled=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(descriptor)
    try:
        shutil.copyfile(source, temporary)
        _check_cancel(cancelled, "atomic multi-model publication")
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return target
