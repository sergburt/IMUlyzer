"""Per-holder CAD assignments using the existing pose and overlap engines."""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType

import numpy as np

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle, save_tracking_bundle

from .assets import (
    CadLandmark,
    CadModelFrame,
    HolderCadAsset,
    HolderMesh,
    TessellationRequest,
    holder_mesh_content_sha256,
)
from .poses import CadPoseRegistration, Planar25DConfiguration

SCHEMA = "cervical_imu_lab.multi_holder_sidecar.v1"


@dataclass(frozen=True)
class HolderModelEvidence:
    asset: HolderCadAsset
    mesh: HolderMesh
    configuration: Planar25DConfiguration
    registration: CadPoseRegistration

    def __post_init__(self):
        self.registration.validate_asset(self.asset)
        if self.asset.asset_sha256 != self.mesh.asset_sha256:
            raise ValueError("Assigned mesh does not match its CAD asset")


def pack_model(asset, mesh):
    return {
        "asset": asset.to_dict(),
        "mesh": mesh.to_manifest_dict(),
        "vertices_mm": mesh.vertices_mm,
        "faces": mesh.faces,
    }


def unpack_model(value):
    asset = dict(value["asset"])
    asset["model_frame"] = CadModelFrame(**asset["model_frame"])
    asset["landmarks"] = tuple(CadLandmark(**item) for item in asset["landmarks"])
    asset = HolderCadAsset(**asset)
    manifest = value["mesh"]
    mesh = HolderMesh(
        vertices_mm=value["vertices_mm"],
        faces=value["faces"],
        asset_sha256=manifest["asset_sha256"],
        mesh_sha256=manifest["mesh_sha256"],
        cache_key=manifest["cache_key"],
        mesh_source=manifest["mesh_source"],
        engine_identity=manifest["engine_identity"],
        request=TessellationRequest(**manifest["request"]),
        metadata=manifest["metadata"],
    )
    if (
        asset.asset_sha256 != mesh.asset_sha256
        or holder_mesh_content_sha256(mesh.vertices_mm, mesh.faces) != mesh.mesh_sha256
        or mesh.to_manifest_dict()["evidence_sha256"] != manifest["evidence_sha256"]
    ):
        raise ValueError("Assigned CAD model identity does not match its geometry")
    return asset, mesh


def catalogue_identity(models, assignments):
    value = {
        "assignments": dict(assignments),
        "models": {
            key: {
                "cad_asset_sha256": value.asset.asset_sha256,
                "mesh_evidence_sha256": value.mesh.to_manifest_dict()["evidence_sha256"],
                "configuration": value.configuration.to_dict(),
                "registration": value.registration.to_dict(),
            }
            for key, value in models.items()
        },
    }
    return json.loads(json.dumps(value, sort_keys=True))


@dataclass(frozen=True)
class MultiModelRequest:
    models: dict
    assignments: dict

    def __post_init__(self):
        if not self.models or not self.assignments or set(self.assignments.values()) - set(self.models):
            raise ValueError("Every sensor needs an available CAD model assignment")
        object.__setattr__(self, "models", MappingProxyType(dict(self.models)))
        object.__setattr__(self, "assignments", MappingProxyType(dict(self.assignments)))

    @property
    def request_sha256(self):
        return hash_object(
            {
                "models": {key: value.request_sha256 for key, value in self.models.items()},
                "assignments": dict(self.assignments),
            }
        )


@dataclass(frozen=True)
class MultiModelBundle:
    base: object
    models: dict
    assignments: dict

    def __post_init__(self):
        if set(self.assignments) != set(self.base.poses.sensor_ids):
            raise ValueError("Sidecar assignments do not match its sensors")
        if set(self.assignments.values()) != set(self.models):
            raise ValueError("Sidecar model catalogue does not match its assignments")
        if any(key != value.asset.source_sha256 for key, value in self.models.items()):
            raise ValueError("Sidecar CAD model key differs from its source")
        identity = catalogue_identity(self.models, self.assignments)
        centres = {
            sensor: list(
                self.models[key].asset.landmark(self.models[key].registration.sensor_center_landmark).point_mm
            )
            for sensor, key in self.assignments.items()
        }
        if json.loads(self.base.poses.metadata.get("sensor_centres_mm", "{}")) != centres:
            raise ValueError("Sidecar sensor centres differ from their assigned CAD models")
        if json.loads(self.base.poses.metadata.get("holder_models", "{}")) != identity:
            raise ValueError("Sidecar poses and CAD assignments differ")
        if self.base.overlap.metadata.get("holder_models_sha256") != hash_object(identity):
            raise ValueError("Sidecar overlap and CAD assignments differ")
        object.__setattr__(self, "models", MappingProxyType(dict(self.models)))
        object.__setattr__(self, "assignments", MappingProxyType(dict(self.assignments)))

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def sensor_meshes(self):
        return {sensor: self.models[key].mesh for sensor, key in self.assignments.items()}

    @property
    def bundle_sha256(self):
        return hash_object(
            {
                "base": self.base.bundle_sha256,
                "holder_models": catalogue_identity(self.models, self.assignments),
            }
        )

    def to_provider_dict(self):
        return {
            **self.base.to_provider_dict(),
            "holder_models": catalogue_identity(self.models, self.assignments),
        }


def run_multi_model(tracking, request, *, cancelled=None, progress=None, previous_bundle=None):
    from .overlap import build_model_overlap_report
    from .workflow import Model3DDiagnosticBundle, _check_cancel, run_model3d_diagnostic_workflow

    if set(request.assignments) != set(tracking.sensor_ids):
        raise ValueError("Assign a CAD model to every tracked sensor before building")
    used = sorted(set(request.assignments.values()))
    models, poses = {}, {}
    reference_request = request.models[used[0]]
    for number, key in enumerate(used, 1):
        _check_cancel(cancelled, "assigned model preparation")
        item = request.models[key]
        for name in (
            "source_video_sha256",
            "acquisition_image_size_px",
            "presentation_pts",
            "presentation_time_base_s",
            "presentation_start_pts",
            "overlap_thresholds",
            "sensitivity",
        ):
            if getattr(item, name) != getattr(reference_request, name):
                raise ValueError(f"Assigned models have different {name}")
        for name in ("reference_frame_index", "reference_timestamp_s", "reference_video_sha256"):
            if getattr(item.planar_configuration, name) != getattr(
                reference_request.planar_configuration, name
            ):
                raise ValueError(f"Assigned models have different {name}")
        if item.planar_configuration.projection_plane is None:
            raise ValueError("Per-sensor CAD models require planar alignment")
        if progress:
            progress("models", number - 1, len(used), f"Model {number}/{len(used)}")
        asset, mesh, series = run_model3d_diagnostic_workflow(
            tracking, item, cancelled=cancelled, _prepare_only=True, previous_bundle=previous_bundle
        )
        models[key] = HolderModelEvidence(asset, mesh, item.planar_configuration, item.registration)
        poses[key] = series
    first = used[0]
    base = poses[first]
    for item in poses.values():
        if (
            item.source_video_sha256 != base.source_video_sha256
            or item.tracking_result_sha256 != base.tracking_result_sha256
            or not np.array_equal(item.timestamps_s, base.timestamps_s)
            or not np.array_equal(item.frame_indices, base.frame_indices)
        ):
            raise ValueError("Assigned models have incompatible tracking timelines")
    names = (
        "model_matrices",
        "projected_edge_endpoints_xy",
        "translation_xy_px",
        "in_plane_orientation_rad",
        "apparent_scale_px_per_mm",
        "pose_available",
        "measurement_valid",
        "model_only",
        "evidence",
    )
    arrays = {
        name: np.stack(
            [
                getattr(poses[request.assignments[sensor]], name)[:, column]
                for column, sensor in enumerate(tracking.sensor_ids)
            ],
            axis=1,
        )
        for name in names
    }
    identity = catalogue_identity(models, request.assignments)
    centres = {
        sensor: list(models[key].asset.landmark(models[key].registration.sensor_center_landmark).point_mm)
        for sensor, key in request.assignments.items()
    }
    pose_keys = {key: json.loads(series.metadata["incremental_pose_keys"])
                 for key, series in poses.items()}
    combined = replace(
        base,
        **arrays,
        component_provenance={
            **base.component_provenance,
            "cad_assignment": "per_sensor_frozen_model_catalogue",
            "model_registration_rotation": "per_model_alignment_not_measured_motion",
        },
        metadata={
            **base.metadata,
            "incremental_pose_keys": json.dumps([
                [pose_keys[request.assignments[sensor]][row][column]
                 for column, sensor in enumerate(tracking.sensor_ids)]
                for row in range(len(tracking.frame_indices))
            ], separators=(",", ":")),
            "holder_models": json.dumps(identity, sort_keys=True),
            "sensor_centres_mm": json.dumps(centres, sort_keys=True),
            "cad_asset_field_semantics": (
                "primary_model_compatibility_anchor; see holder_models for all sensors"
            ),
        },
    )
    parameters = request.models[first]
    report = build_model_overlap_report(
        combined,
        models[first].mesh,
        holder_models={sensor: models[key] for sensor, key in request.assignments.items()},
        thresholds=parameters.overlap_thresholds,
        sensitivity_configuration=parameters.sensitivity,
        acquisition_image_size_px=parameters.acquisition_image_size_px,
        cancelled=cancelled,
        previous=previous_bundle,
        reuse_progress=(lambda reused, total: progress(
            "reuse", reused, total, f"Reusing {reused:,}/{total:,} unchanged frames")) if progress else None,
        progress=(lambda n, total: progress("overlap_frames", n, total, f"Overlap {n}/{total} frames"))
        if progress
        else None,
    )
    report = replace(
        report,
        metadata={
            **report.metadata,
            "holder_models_sha256": hash_object(identity),
            "mesh_field_semantics": "primary_model_compatibility_anchor; all assigned meshes are hash-bound",
        },
    )
    result = Model3DDiagnosticBundle(
        request_sha256=request.request_sha256,
        source_video_sha256=base.source_video_sha256,
        acquisition_image_size_px=parameters.acquisition_image_size_px,
        cad_asset=models[first].asset,
        mesh=models[first].mesh,
        poses=combined,
        overlap=report,
    )
    return MultiModelBundle(result, models, dict(request.assignments))


def save_multi_model(bundle, path, *, cancelled=None):
    from .workflow import _check_cancel, save_model3d_bundle_zip

    with TemporaryDirectory(prefix="multi-holder-save-") as temporary:
        primary = Path(temporary) / "base.zip"
        save_model3d_bundle_zip(bundle.base, primary, cancelled=cancelled)
        payload = {
            "schema": SCHEMA,
            "base": np.frombuffer(primary.read_bytes(), dtype=np.uint8),
            "assignments": dict(bundle.assignments),
            "bundle_sha256": bundle.bundle_sha256,
            "models": {
                key: {
                    **pack_model(value.asset, value.mesh),
                    "configuration": value.configuration.to_dict(),
                    "registration": value.registration.to_dict(),
                }
                for key, value in bundle.models.items()
            },
        }
        _check_cancel(cancelled, "multi-model serialization")
        staged = Path(temporary) / "sidecar.zip"
        save_tracking_bundle(payload, staged)
        _check_cancel(cancelled, "multi-model publication")
        # Serializer performs the final atomic replacement on the destination filesystem.
        from .workflow import _atomic_copy_sidecar

        return _atomic_copy_sidecar(staged, path, cancelled=cancelled)


def load_multi_model(path, *, expected_source_video_sha256=None, require_real_step_mesh=True):
    from .workflow import load_model3d_bundle_zip

    payload = load_tracking_bundle(path)
    if payload.get("schema") != SCHEMA:
        raise ValueError("Unsupported multi-model sidecar")
    raw = payload["base"]
    if not isinstance(raw, np.ndarray) or raw.dtype != np.uint8 or raw.ndim != 1 or raw.size > 512_000_000:
        raise ValueError("Invalid nested sidecar")
    with TemporaryDirectory(prefix="multi-holder-load-") as temporary:
        primary = Path(temporary) / "base.zip"
        primary.write_bytes(raw.tobytes())
        base = load_model3d_bundle_zip(
            primary,
            expected_source_video_sha256=expected_source_video_sha256,
            require_real_step_mesh=require_real_step_mesh,
            _allow_multi=False,
        )
    models = {}
    for key, value in payload["models"].items():
        asset, mesh = unpack_model(value)
        if require_real_step_mesh and mesh.mesh_source != "freecad_step":
            raise ValueError("Assigned models must be STEP-derived meshes")
        models[key] = HolderModelEvidence(
            asset=asset,
            mesh=mesh,
            configuration=Planar25DConfiguration(**value["configuration"]),
            registration=CadPoseRegistration(**value["registration"]),
        )
    bundle = MultiModelBundle(base, models, payload["assignments"])
    if bundle.bundle_sha256 != payload["bundle_sha256"]:
        raise ValueError("Multi-model sidecar identity mismatch")
    return bundle
