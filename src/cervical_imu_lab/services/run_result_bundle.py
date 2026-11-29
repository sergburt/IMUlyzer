"""Deterministic, lossless persistence for committed :class:`RunResult` objects.

The normal scientific export is deliberately human-readable and is not a
round-trip execution artifact.  Stage K and Stage 14 need a stronger contract:
the exact numerical result shown in a publication figure must be recoverable,
hashable, and frozen into the same evidence snapshot that authorizes it.

This module stores one self-contained ZIP with canonical JSON metadata and one
pickle-free ``.npy`` member per numerical array.  ZIP member timestamps are
fixed so identical results produce identical bytes on the same Python/NumPy
stack.  More importantly, ``run_result_sha256`` is a semantic digest over the
canonical metadata and every array byte digest, independent of ZIP container
metadata.
"""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from cervical_imu_lab.loading_diagnostics import loading_stage
from cervical_imu_lab.persistence.canonical_json import canonical_json_bytes, canonical_json_sha256
from cervical_imu_lab.video.validation_protocol import DeclaredConfiguration

from .models import EvidenceTier, RunMode, RunResult

RUN_RESULT_BUNDLE_SCHEMA = "cervical_imu_lab.run_result_bundle.v1"
_MANIFEST_NAME = "manifest.json"
_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_MAX_MEMBER_COUNT = 4096
_MAX_UNCOMPRESSED_BYTES = 8 * 1024**3


@dataclass(frozen=True, slots=True)
class RunResultBundleInspection:
    path: Path
    valid: bool
    message: str
    run_result_sha256: str = ""
    run_id: str = ""
    trial_ids: tuple[str, ...] = ()
    source_hashes: Mapping[str, str] | None = None
    configuration_applicability: str = ""
    execution_configuration_sha256: tuple[str, ...] = ()
    publication_identity: Mapping[str, Any] | None = None


def _canonical_bytes(value: Any) -> bytes:
    return canonical_json_bytes(value)


def _jsonable(value: Any) -> Any:
    # Saved video provenance contains millions of built-in numeric leaves.
    # Keep their exact encoding without NumPy/ABC dispatch for every value.
    kind = type(value)
    if kind in (str, int, bool, type(None)):
        return value
    if kind is float and math.isfinite(value):
        return value
    if kind is dict:
        return {str(key): _jsonable(item) for key, item in value.items()}
    if kind in (tuple, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, np.ndarray):
        if value.ndim > 0 and (
            value.dtype.kind in "biu" or (value.dtype.kind == "f" and np.isfinite(value).all())
        ):
            return value.tolist()
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return {"__nonfinite_float__": "nan"}
        return {"__nonfinite_float__": "positive_infinity" if value > 0 else "negative_infinity"}
    if isinstance(value, datetime):
        return {"__datetime__": value.isoformat()}
    if isinstance(value, Path):
        return {"__path__": str(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"RunResult metadata contains unsupported value {type(value).__name__}")


def _from_jsonable(value: Any) -> Any:
    if isinstance(value, list):
        return [_from_jsonable(item) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"__nonfinite_float__"}:
        name = value["__nonfinite_float__"]
        return {
            "nan": float("nan"),
            "positive_infinity": float("inf"),
            "negative_infinity": float("-inf"),
        }[name]
    if set(value) == {"__datetime__"}:
        return datetime.fromisoformat(str(value["__datetime__"]))
    if set(value) == {"__path__"}:
        return Path(str(value["__path__"]))
    return {str(key): _from_jsonable(item) for key, item in value.items()}


def _array_bytes(value: np.ndarray) -> bytes:
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError("RunResult bundles never permit pickle/object arrays")
    stream = io.BytesIO()
    np.lib.format.write_array(stream, array, allow_pickle=False)
    return stream.getvalue()


@loading_stage("Prepare RUN array bytes and digests", nested_only=True)
def _normalised_array_groups(
    result: RunResult, *, retain_members=True
) -> tuple[dict[str, Any], dict[str, bytes]]:
    groups: dict[str, Mapping[str, np.ndarray]] = {
        "core": {
            "time_s": result.time_s,
            "positions": result.positions,
            "orientations_deg": result.orientations_deg,
        },
        "signal_series": result.signal_series,
        "trial_series": result.trial_series,
        "arrays": result.arrays,
    }
    descriptors: dict[str, Any] = {}
    members: dict[str, bytes] = {}
    index = 0
    for group_name, values in groups.items():
        rows: list[dict[str, Any]] = []
        for logical_name in sorted(values):
            array = np.asarray(values[logical_name])
            payload = _array_bytes(array)
            member = f"arrays/{index:04d}.npy"
            index += 1
            if retain_members:
                members[member] = payload
            rows.append(
                {
                    "name": str(logical_name),
                    "member": member,
                    "dtype": array.dtype.str,
                    "shape": list(array.shape),
                    "npy_sha256": sha256(payload).hexdigest(),
                    "npy_size_bytes": len(payload),
                }
            )
        descriptors[group_name] = rows
    return descriptors, members


def _manifest_payload(result: RunResult, *, retain_members=True) -> tuple[dict[str, Any], dict[str, bytes]]:
    arrays, members = _normalised_array_groups(result, retain_members=retain_members)
    with loading_stage("Verify RUN publication configuration binding", nested_only=True):
        configuration_binding = _publication_configuration_binding(result)
    with loading_stage("Canonicalize RUN parameter metadata", nested_only=True):
        parameters = _jsonable(result.parameters)
    with loading_stage("Canonicalize RUN diagnostic metadata", nested_only=True):
        metrics, diagnostics, context = (
            _jsonable(result.metrics), _jsonable(result.diagnostics), _jsonable(result.context))
    payload: dict[str, Any] = {
        "schema": RUN_RESULT_BUNDLE_SCHEMA,
        "generation_id": int(result.generation_id),
        "run_id": str(result.run_id),
        "mode": result.mode.value,
        "evidence_tier": result.evidence_tier.value,
        "algorithm_name": str(result.algorithm_name),
        "algorithm_version": str(result.algorithm_version),
        "frame": str(result.frame),
        "position_unit": str(result.position_unit),
        "angle_unit": str(result.angle_unit),
        "metrics": metrics,
        "diagnostics": diagnostics,
        "parameters": parameters,
        "context": context,
        "warnings": list(result.warnings),
        "source_hashes": dict(sorted((str(key), str(value)) for key, value in result.source_hashes.items())),
        "completed_at": result.completed_at.isoformat(),
        "trial_ids": sorted(str(key) for key in result.trial_series),
        "configuration_binding": configuration_binding,
        "publication_identity": _publication_identity(result, json_parameters=parameters),
        "array_groups": arrays,
        "pickle_used": False,
        "missing_values_preserved": True,
    }
    payload["run_result_sha256"] = canonical_json_sha256(payload)
    return payload, members


@loading_stage("Prepare RUN publication provenance identity", nested_only=True)
def _publication_identity(result: RunResult, *, json_parameters=None) -> dict[str, Any]:
    """Return a recomputable identity for cross-artifact K8 membership.

    The semantic bundle digest proves that one ZIP reconstructs one exact
    :class:`RunResult`; it does not, by itself, prove that the result belongs to
    the frozen campaign.  This identity exposes the immutable trial/source and
    numerical-configuration facts needed by the K8 cross-artifact gate.  It is
    derived only from numerical-result provenance, never from a later UI form.
    """

    trial_ids = tuple(sorted(str(key) for key in result.trial_series))
    diagnostics = result.diagnostics if isinstance(result.diagnostics, Mapping) else {}
    summaries = diagnostics.get("per_trial_summary", {})
    summaries = summaries if isinstance(summaries, Mapping) else {}
    trial_imu_sources: dict[str, dict[str, str]] = {}
    for trial_id in trial_ids:
        summary = summaries.get(trial_id, {})
        summary = summary if isinstance(summary, Mapping) else {}
        series_id = str(summary.get("series", trial_id.split("_", 1)[0])).strip().upper()
        digest = str(result.source_hashes.get(trial_id, "")).strip().lower()
        if (
            not series_id
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            # Older/demo results remain round-trippable, but cannot claim exact
            # corpus membership until their per-trial source identities exist.
            continue
        trial_imu_sources[f"{series_id}:{trial_id}"] = {
            "series_id": series_id,
            "trial_id": trial_id,
            "source_csv_sha256": digest,
        }

    initial = diagnostics.get("initial_geometry", {})
    initial = initial if isinstance(initial, Mapping) else {}
    geometry_source_hashes = {
        str(key): str(value).lower()
        for key, value in sorted(result.source_hashes.items())
        if str(key) not in trial_ids and str(key) != "trials.json"
    }
    numerical_configuration = {
        "algorithm_name": str(result.algorithm_name),
        "algorithm_version": str(result.algorithm_version),
        "parameters": _jsonable(result.parameters) if json_parameters is None else json_parameters,
        "frame": str(result.frame),
        "position_unit": str(result.position_unit),
        "angle_unit": str(result.angle_unit),
        "initial_geometry": _jsonable(initial),
    }
    initial_source_sha256 = str(
        initial.get("source_sha256", result.source_hashes.get("initial_geometry", ""))
    ).lower()
    source_video_sha256 = str(
        initial.get("source_video_sha256", result.source_hashes.get("source_video", ""))
    ).lower()
    return {
        "trial_keys": sorted(trial_imu_sources),
        "trial_imu_source_identity_by_key": dict(sorted(trial_imu_sources.items())),
        "corpus_manifest_sha256": str(result.source_hashes.get("trials.json", "")).lower(),
        "geometry_source_hashes": geometry_source_hashes,
        "initial_geometry_source_kind": str(
            initial.get("source_kind", diagnostics.get("model_source", ""))
        ).casefold(),
        "initial_geometry_source_sha256": initial_source_sha256,
        "source_video_sha256": source_video_sha256,
        "numerical_configuration_sha256": canonical_json_sha256(numerical_configuration),
    }


def _publication_configuration_binding(result: RunResult) -> dict[str, Any]:
    """Derive a typed video-configuration identity from immutable provenance.

    A bare digest in ``context`` is not accepted: it could be typed by an
    operator after seeing results.  Video-dependent results must embed the
    complete numerical configuration payload, from which the protocol's
    execution digest is recomputed.  Explicitly IMU-only/workbook-derived
    results carry a documented not-applicable binding.
    """

    diagnostics = result.diagnostics if isinstance(result.diagnostics, Mapping) else {}
    initial = diagnostics.get("initial_geometry", {})
    initial = initial if isinstance(initial, Mapping) else {}
    source_kind = str(initial.get("source_kind", diagnostics.get("model_source", ""))).casefold()
    video_role = str(initial.get("video_role", "")).casefold()
    not_applicable_sources = {
        "workbook",
        "corpus_reference",
        "imu_only",
        "reference_workbook",
    }
    not_applicable_roles = {"none", "not_used", "imu_only", "validation_evidence_only"}
    if source_kind in not_applicable_sources and (not video_role or video_role in not_applicable_roles):
        return {
            "applicability": "not_applicable_imu_only",
            "basis": "immutable RunResult initial-geometry provenance",
            "execution_configuration_sha256": [],
        }

    raw = diagnostics.get("stage_k_execution_configuration")
    if not isinstance(raw, Mapping):
        return {
            "applicability": "undeclared",
            "basis": "no recomputable video execution configuration in RunResult provenance",
            "execution_configuration_sha256": [],
        }
    try:
        declared = DeclaredConfiguration(
            configuration_id=str(raw.get("configuration_id", "publication-result")),
            backend_id=str(raw["backend_id"]),
            preprocessing_profile_id=str(raw["preprocessing_profile_id"]),
            software_version=str(raw["software_version"]),
            settings=dict(raw["settings"]),
            declared_role=str(raw.get("declared_role", "accepted_publication_result")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"video-dependent RunResult has an invalid configuration payload: {exc}") from exc
    initial_geometry_sha256 = str(
        initial.get("source_sha256", result.source_hashes.get("initial_geometry", ""))
    ).lower()
    if source_kind not in not_applicable_sources:
        if (
            len(initial_geometry_sha256) != 64
            or str(declared.settings.get("initial_geometry_sha256", "")).lower()
            != initial_geometry_sha256
        ):
            raise ValueError(
                "video-dependent RunResult configuration does not bind its initial geometry SHA-256"
            )
        source_video_sha256 = str(
            initial.get("source_video_sha256", result.source_hashes.get("source_video", ""))
        ).lower()
        if source_video_sha256 and str(
            declared.settings.get("source_video_sha256", "")
        ).lower() != source_video_sha256:
            raise ValueError(
                "video-dependent RunResult configuration does not bind its source video SHA-256"
            )
    claimed = raw.get("execution_sha256")
    if claimed is not None and str(claimed) != declared.execution_sha256:
        raise ValueError("RunResult configuration payload contradicts its claimed execution digest")
    return {
        "applicability": "required",
        "basis": "recomputed from immutable RunResult configuration payload",
        "execution_configuration_sha256": [declared.execution_sha256],
        "configuration_id": declared.configuration_id,
        "backend_id": declared.backend_id,
        "preprocessing_profile_id": declared.preprocessing_profile_id,
        "software_version": declared.software_version,
    }


@loading_stage("Verify RUN semantic hash", nested_only=True)
def run_result_semantic_sha256(result: RunResult) -> str:
    """Return the exact digest used to bind a result to Stage K8 evidence."""

    from .session_verification import verified_digest

    def compute():
        payload, _members = _manifest_payload(result, retain_members=False)
        return str(payload["run_result_sha256"])

    return verified_digest(RUN_RESULT_BUNDLE_SCHEMA, result, compute)


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(filename=name, date_time=_FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    info.create_system = 3
    return info


def export_run_result_bundle(result: RunResult, destination: str | Path) -> Path:
    """Atomically export a committed, lossless result bundle."""

    if result.mode is not RunMode.COMMITTED:
        raise ValueError("only a committed result can enter the Stage K publication bundle")
    target = Path(destination).expanduser().resolve()
    if target.suffix.casefold() != ".zip":
        raise ValueError("RunResult bundle destination must end in .zip")
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest, members = _manifest_payload(result)
    descriptor = _canonical_bytes(manifest) + b"\n"
    handle, temporary_name = tempfile.mkstemp(prefix=f".{target.name}-", suffix=".tmp", dir=target.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            archive.writestr(_zip_info(_MANIFEST_NAME), descriptor)
            for name in sorted(members):
                archive.writestr(_zip_info(name), members[name])
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def _read_bundle(path: str | Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    with zipfile.ZipFile(source, "r") as archive:
        infos = archive.infolist()
        if not infos or len(infos) > _MAX_MEMBER_COUNT:
            raise ValueError("RunResult bundle member count is invalid")
        names = [info.filename for info in infos]
        if len(names) != len(set(names)) or _MANIFEST_NAME not in names:
            raise ValueError("RunResult bundle has duplicate members or no manifest")
        if any(name.startswith(("/", "\\")) or ".." in Path(name).parts or "\\" in name for name in names):
            raise ValueError("RunResult bundle contains an unsafe member path")
        total_size = sum(int(info.file_size) for info in infos)
        if total_size > _MAX_UNCOMPRESSED_BYTES:
            raise ValueError("RunResult bundle exceeds the uncompressed safety limit")
        manifest = json.loads(archive.read(_MANIFEST_NAME).decode("utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema") != RUN_RESULT_BUNDLE_SCHEMA:
            raise ValueError("unsupported RunResult bundle manifest")
        claimed = str(manifest.get("run_result_sha256", ""))
        digest_payload = dict(manifest)
        digest_payload.pop("run_result_sha256", None)
        if len(claimed) != 64 or sha256(_canonical_bytes(digest_payload)).hexdigest() != claimed:
            raise ValueError("RunResult semantic digest is invalid")
        arrays: dict[str, np.ndarray] = {}
        expected_members = {_MANIFEST_NAME}
        groups = manifest.get("array_groups")
        if not isinstance(groups, dict):
            raise ValueError("RunResult bundle has no array-group manifest")
        for group_name, rows in groups.items():
            if group_name not in {"core", "signal_series", "trial_series", "arrays"} or not isinstance(
                rows, list
            ):
                raise ValueError("RunResult bundle contains an unknown array group")
            logical_names: set[str] = set()
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("RunResult array descriptor must be an object")
                logical_name = str(row.get("name", ""))
                member = str(row.get("member", ""))
                if not logical_name or logical_name in logical_names or member not in names:
                    raise ValueError("RunResult array descriptor identity is invalid")
                logical_names.add(logical_name)
                expected_members.add(member)
                payload = archive.read(member)
                if len(payload) != int(row.get("npy_size_bytes", -1)) or sha256(
                    payload
                ).hexdigest() != row.get("npy_sha256"):
                    raise ValueError("RunResult array bytes do not match their descriptor")
                array = np.load(io.BytesIO(payload), allow_pickle=False)
                if array.dtype.hasobject:
                    raise ValueError("RunResult bundle contains a forbidden object array")
                if list(array.shape) != row.get("shape") or array.dtype.str != row.get("dtype"):
                    raise ValueError("RunResult array shape or dtype differs from its descriptor")
                arrays[f"{group_name}\0{logical_name}"] = array
        if set(names) != expected_members:
            raise ValueError("RunResult bundle contains unregistered members")
    return manifest, arrays


def load_run_result_bundle(path: str | Path) -> RunResult:
    """Verify and reconstruct the exact committed result."""

    manifest, flat = _read_bundle(path)

    def group(name: str) -> dict[str, np.ndarray]:
        prefix = f"{name}\0"
        return {key[len(prefix) :]: value for key, value in flat.items() if key.startswith(prefix)}

    core = group("core")
    if set(core) != {"time_s", "positions", "orientations_deg"}:
        raise ValueError("RunResult bundle core arrays are incomplete")
    result = RunResult(
        generation_id=int(manifest["generation_id"]),
        run_id=str(manifest["run_id"]),
        mode=RunMode(str(manifest["mode"])),
        evidence_tier=EvidenceTier(str(manifest["evidence_tier"])),
        algorithm_name=str(manifest["algorithm_name"]),
        algorithm_version=str(manifest["algorithm_version"]),
        frame=str(manifest["frame"]),
        position_unit=str(manifest["position_unit"]),
        angle_unit=str(manifest["angle_unit"]),
        time_s=core["time_s"],
        positions=core["positions"],
        orientations_deg=core["orientations_deg"],
        signal_series=group("signal_series"),
        trial_series=group("trial_series"),
        metrics=_from_jsonable(manifest["metrics"]),
        diagnostics=_from_jsonable(manifest["diagnostics"]),
        parameters=_from_jsonable(manifest["parameters"]),
        context=_from_jsonable(manifest["context"]),
        warnings=tuple(str(item) for item in manifest.get("warnings", ())),
        arrays=group("arrays"),
        source_hashes={str(key): str(value) for key, value in manifest.get("source_hashes", {}).items()},
        completed_at=datetime.fromisoformat(str(manifest["completed_at"])),
    )
    if run_result_semantic_sha256(result) != manifest["run_result_sha256"]:
        raise ValueError("reconstructed RunResult does not match the frozen semantic digest")
    return result


def inspect_run_result_bundle(path: str | Path) -> RunResultBundleInspection:
    source = Path(path).expanduser().resolve()
    try:
        manifest, _arrays = _read_bundle(source)
        result = load_run_result_bundle(source)
        return RunResultBundleInspection(
            path=source,
            valid=True,
            message="lossless committed RunResult bundle verified",
            run_result_sha256=str(manifest["run_result_sha256"]),
            run_id=result.run_id,
            trial_ids=tuple(sorted(result.trial_series)),
            source_hashes=dict(result.source_hashes),
            configuration_applicability=str(
                manifest.get("configuration_binding", {}).get("applicability", "")
            ),
            execution_configuration_sha256=tuple(
                str(value)
                for value in manifest.get("configuration_binding", {}).get(
                    "execution_configuration_sha256", ()
                )
            ),
            publication_identity=dict(manifest.get("publication_identity", {})),
        )
    except Exception as exc:
        return RunResultBundleInspection(
            path=source,
            valid=False,
            message=f"{type(exc).__name__}: {exc}",
        )


__all__ = [
    "RUN_RESULT_BUNDLE_SCHEMA",
    "RunResultBundleInspection",
    "export_run_result_bundle",
    "inspect_run_result_bundle",
    "load_run_result_bundle",
    "run_result_semantic_sha256",
]
