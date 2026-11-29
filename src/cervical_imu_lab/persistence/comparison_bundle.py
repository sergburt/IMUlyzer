"""Atomic, hash-verified bundles for offline IMU comparison results."""

from __future__ import annotations

import io
import json
import os
import tempfile
import zipfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    AttemptRecord,
    AttemptStatus,
    ComparisonRunResult,
    RunState,
    build_attempts,
    comparison_result_identity_sha256,
)
from cervical_imu_lab.estimation.comparison_specs import (
    AlgorithmConfiguration,
    AnalysisScope,
    AxisTrialEvidence,
    CommonPipelineSpec,
    ComparisonFamily,
    ComparisonManifest,
    ComparisonMode,
    EvidenceDigest,
    EvidenceSnapshot,
    FunctionalAxisSource,
    FunctionalAxisSpec,
    GyroscopeBiasPolicy,
    OrientationEstimator,
    ParameterGridCell,
    ReconstructionMode,
    ReconstructionSpec,
    ScopeKind,
    StaticCalibrationSource,
    StaticCalibrationSpec,
    canonical_sha256,
)

BUNDLE_SCHEMA = "cervical_imu_lab.imu_comparison_bundle.v1"
_MANIFEST_NAME = "manifest.json"
_HUMAN_REPORT_NAME = "comparison_report.txt"
_FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
_MAX_MEMBER_COUNT = 8192
_MAX_UNCOMPRESSED_BYTES = 8 * 1024**3


@dataclass(frozen=True, slots=True)
class ComparisonBundleInspection:
    path: Path
    valid: bool
    message: str
    run_id: str = ""
    manifest_sha256: str = ""
    result_sha256: str = ""
    scientific_result_sha256: str = ""
    state: str = ""
    attempt_count: int = 0


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _npy_bytes(value: np.ndarray) -> bytes:
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError("comparison bundles never permit object/pickle arrays")
    stream = io.BytesIO()
    np.lib.format.write_array(stream, array, allow_pickle=False)
    return stream.getvalue()


def _human_report(result: ComparisonRunResult) -> bytes:
    status_counts = {
        status.value: sum(record.status is status for record in result.records) for status in AttemptStatus
    }
    lines = [
        "Cervical IMU Lab - offline algorithm comparison",
        "",
        f"Run: {result.manifest.run_id}",
        f"Manifest SHA-256: {result.manifest.manifest_sha256}",
        f"Scientific result SHA-256: {comparison_result_identity_sha256(result)}",
        f"State: {result.state.value}",
        f"Comparison family: {result.manifest.family.value}",
        f"Comparison mode: {result.manifest.mode.value}",
        f"Scope: {result.manifest.scope.kind.value}",
        f"Trials: {', '.join(result.manifest.scope.trial_ids)}",
        f"Reference: {result.manifest.reference.configuration_id}",
        f"Reference SHA-256: {result.manifest.reference.configuration_sha256}",
        "Comparators:",
        *(
            f"  - {item.configuration_id}  {item.configuration_sha256}"
            for item in result.manifest.comparators
        ),
        "Attempt states:",
        *(f"  - {name}: {count}" for name, count in status_counts.items()),
        "",
        "Scientific interpretation:",
        "  Processing-method/configuration dependence and sensitivity only.",
        "  This bundle is not accuracy evidence and contains no ground-truth claim.",
        "  Missing and failed attempts remain explicit and are never replaced.",
        "  Frames, holders, phase samples, and grid cells are not independent participants.",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _payload(result: ComparisonRunResult) -> tuple[dict[str, Any], dict[str, bytes]]:
    members: dict[str, bytes] = {}
    records: list[dict[str, Any]] = []
    array_index = 0
    for record in result.records:
        output_payload: dict[str, Any] | None = None
        if record.output is not None:
            arrays: list[dict[str, Any]] = []
            for name, array in sorted(record.output.arrays.items()):
                member = f"arrays/{array_index:06d}.npy"
                array_index += 1
                data = _npy_bytes(array)
                members[member] = data
                arrays.append(
                    {
                        "name": name,
                        "member": member,
                        "npy_sha256": sha256(data).hexdigest(),
                        "npy_size_bytes": len(data),
                        "dtype": np.asarray(array).dtype.str,
                        "shape": list(np.asarray(array).shape),
                    }
                )
            output_payload = {
                "metadata": dict(record.output.metadata),
                "valid_observation_count": record.output.valid_observation_count,
                "missing_observation_count": record.output.missing_observation_count,
                "output_sha256": record.output.output_sha256,
                "arrays": arrays,
            }
        records.append(
            {
                "ordinal": record.attempt.ordinal,
                "attempt_id": record.attempt.attempt_id,
                "attempt_sha256": record.attempt.attempt_sha256,
                "trial_id": record.attempt.trial_id,
                "role": record.attempt.role,
                "configuration_sha256": record.attempt.configuration.configuration_sha256,
                "status": record.status.value,
                "runtime_seconds": record.runtime_seconds,
                "message": record.message,
                "exception_type": record.exception_type,
                "output": output_payload,
            }
        )
    report = _human_report(result)
    members[_HUMAN_REPORT_NAME] = report
    body: dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "comparison_manifest": result.manifest.to_dict(),
        "run_state": result.state.value,
        "scientific_result_sha256": comparison_result_identity_sha256(result),
        "runtime_seconds": result.runtime_seconds,
        "records": records,
        "all_planned_attempts_preserved": True,
        "missingness_is_not_imputed": True,
        "pickle_used": False,
        "human_report": {
            "member": _HUMAN_REPORT_NAME,
            "sha256": sha256(report).hexdigest(),
            "size_bytes": len(report),
        },
    }
    body["result_sha256"] = canonical_sha256(body)
    return body, members


def export_comparison_bundle(result: ComparisonRunResult, path: str | Path) -> Path:
    """Atomically write and re-read a bundle before publishing it at ``path``."""

    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload, members = _payload(result)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            _write_member(archive, _MANIFEST_NAME, _canonical_bytes(payload))
            for name, data in sorted(members.items()):
                _write_member(archive, name, data)
        restored = load_comparison_bundle(temporary)
        if restored.manifest.manifest_sha256 != result.manifest.manifest_sha256:
            raise ValueError("written comparison bundle changed manifest identity")
        if _payload(restored)[0]["result_sha256"] != payload["result_sha256"]:
            raise ValueError("written comparison bundle failed semantic hash verification")
        os.replace(temporary, destination)
        temporary = None
        return destination
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _write_member(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=_FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    archive.writestr(info, data)


def load_comparison_bundle(path: str | Path) -> ComparisonRunResult:
    source = Path(path).expanduser().resolve()
    with zipfile.ZipFile(source, "r") as archive:
        if "COMPLETE.json" in archive.namelist():
            from .comparison_compact import load_compact_bundle

            return load_compact_bundle(source)
        infos = archive.infolist()
        if len(infos) > _MAX_MEMBER_COUNT:
            raise ValueError("comparison bundle contains too many members")
        names = [item.filename for item in infos]
        if len(names) != len(set(names)) or _MANIFEST_NAME not in names:
            raise ValueError("comparison bundle has duplicate members or no manifest")
        if any(name.startswith(("/", "\\")) or ".." in Path(name).parts or "\\" in name for name in names):
            raise ValueError("comparison bundle contains an unsafe member path")
        if sum(item.file_size for item in infos) > _MAX_UNCOMPRESSED_BYTES:
            raise ValueError("comparison bundle exceeds the uncompressed-size limit")
        payload = json.loads(archive.read(_MANIFEST_NAME))
        if payload.get("schema") != BUNDLE_SCHEMA:
            raise ValueError("unsupported comparison bundle schema")
        claimed_result_sha256 = str(payload.get("result_sha256", ""))
        body = {key: value for key, value in payload.items() if key != "result_sha256"}
        if canonical_sha256(body) != claimed_result_sha256:
            raise ValueError("comparison bundle semantic digest does not match its manifest")
        manifest = _parse_manifest(payload["comparison_manifest"])
        attempts = build_attempts(manifest)
        record_payloads = payload.get("records", [])
        if len(record_payloads) != len(attempts):
            raise ValueError("comparison bundle does not preserve every planned attempt")
        declared_members = {_MANIFEST_NAME}
        report_descriptor = payload.get("human_report")
        if not isinstance(report_descriptor, dict):
            raise ValueError("comparison bundle has no registered human-readable report")
        report_member = str(report_descriptor.get("member", ""))
        if report_member != _HUMAN_REPORT_NAME or report_member not in names:
            raise ValueError("comparison bundle human-readable report member is invalid")
        report = archive.read(report_member)
        if len(report) != int(report_descriptor.get("size_bytes", -1)):
            raise ValueError("comparison human-readable report size does not match")
        if sha256(report).hexdigest() != report_descriptor.get("sha256"):
            raise ValueError("comparison human-readable report failed SHA-256 verification")
        declared_members.add(report_member)
        records: list[AttemptRecord] = []
        for attempt, row in zip(attempts, record_payloads, strict=True):
            _verify_attempt_row(attempt, row)
            output_row = row.get("output")
            output: AttemptOutput | None = None
            if output_row is not None:
                arrays: dict[str, np.ndarray] = {}
                for descriptor in output_row.get("arrays", []):
                    member = str(descriptor["member"])
                    if member in declared_members or member not in names:
                        raise ValueError("comparison bundle has duplicate or absent array members")
                    declared_members.add(member)
                    data = archive.read(member)
                    if len(data) != int(descriptor["npy_size_bytes"]):
                        raise ValueError("comparison array size does not match its descriptor")
                    if sha256(data).hexdigest() != descriptor["npy_sha256"]:
                        raise ValueError("comparison array bytes failed SHA-256 verification")
                    array = np.load(io.BytesIO(data), allow_pickle=False)
                    if array.dtype.str != descriptor["dtype"] or list(array.shape) != descriptor["shape"]:
                        raise ValueError("comparison array dtype/shape differs from its descriptor")
                    arrays[str(descriptor["name"])] = array
                output = AttemptOutput(
                    arrays=arrays,
                    metadata=output_row.get("metadata", {}),
                    valid_observation_count=int(output_row.get("valid_observation_count", 0)),
                    missing_observation_count=int(output_row.get("missing_observation_count", 0)),
                )
                if output.output_sha256 != output_row.get("output_sha256"):
                    raise ValueError("comparison output semantic digest does not match")
            records.append(
                AttemptRecord(
                    attempt=attempt,
                    status=AttemptStatus(row["status"]),
                    runtime_seconds=float(row["runtime_seconds"]),
                    output=output,
                    message=str(row.get("message", "")),
                    exception_type=str(row.get("exception_type", "")),
                )
            )
        if set(names) != declared_members:
            raise ValueError("comparison bundle contains unregistered members")
    result = ComparisonRunResult(
        manifest=manifest,
        state=RunState(payload["run_state"]),
        records=tuple(records),
        runtime_seconds=float(payload["runtime_seconds"]),
    )
    if _payload(result)[0]["result_sha256"] != claimed_result_sha256:
        raise ValueError("reconstructed comparison result changed semantic digest")
    from cervical_imu_lab.services.comparison_registry import comparison_execution_key

    from .hashing import hash_file

    comparison_execution_key(result)
    object.__setattr__(result, "_bundle_source", (str(source), hash_file(source)))
    return result


def inspect_comparison_bundle(path: str | Path) -> ComparisonBundleInspection:
    source = Path(path).expanduser().resolve()
    try:
        result = load_comparison_bundle(source)
        with zipfile.ZipFile(source) as archive:
            compact = "COMPLETE.json" in archive.namelist()
        if compact:
            from cervical_imu_lab.services.comparison_registry import comparison_execution_sha256

            payload = {"result_sha256": comparison_execution_sha256(result),
                       "scientific_result_sha256": comparison_result_identity_sha256(result)}
        else:
            payload, _members = _payload(result)
        return ComparisonBundleInspection(
            path=source,
            valid=True,
            message="comparison bundle is valid",
            run_id=result.manifest.run_id,
            manifest_sha256=result.manifest.manifest_sha256,
            result_sha256=payload["result_sha256"],
            scientific_result_sha256=payload["scientific_result_sha256"],
            state=result.state.value,
            attempt_count=len(result.records),
        )
    except Exception as exc:
        return ComparisonBundleInspection(source, False, str(exc))


def _verify_attempt_row(attempt: Any, row: dict[str, Any]) -> None:
    expected = {
        "ordinal": attempt.ordinal,
        "attempt_id": attempt.attempt_id,
        "attempt_sha256": attempt.attempt_sha256,
        "trial_id": attempt.trial_id,
        "role": attempt.role,
        "configuration_sha256": attempt.configuration.configuration_sha256,
    }
    if any(row.get(key) != value for key, value in expected.items()):
        raise ValueError("comparison attempt record differs from its locked manifest")


def _parse_manifest(payload: dict[str, Any], *, snapshots=None) -> ComparisonManifest:
    scope_row = payload["scope"]
    common_row = payload.get("common_pipeline", {})
    manifest = ComparisonManifest(
        parent_run=(
            EvidenceDigest(payload["parent_run"]["name"], payload["parent_run"]["sha256"])
            if payload.get("parent_run") is not None else None
        ),
        family=ComparisonFamily(payload["family"]),
        mode=ComparisonMode(payload["mode"]),
        scope=AnalysisScope(
            kind=ScopeKind(scope_row["kind"]),
            trial_ids=tuple(scope_row["trial_ids"]),
            series_id=scope_row.get("series_id"),
            direction=scope_row.get("direction"),
        ),
        reference=_parse_configuration(payload["reference"]),
        comparators=tuple(_parse_configuration(item) for item in payload["comparators"]),
        sources=tuple(EvidenceDigest(item["name"], item["sha256"]) for item in payload["sources"]),
        code_identity=EvidenceDigest(payload["code_identity"]["name"], payload["code_identity"]["sha256"]),
        evidence_snapshots=snapshots if snapshots is not None else tuple(
            EvidenceSnapshot.from_dict(item) for item in payload.get("evidence_snapshots", [])
        ),
        common_pipeline=CommonPipelineSpec(
            base_sensor_id=str(common_row.get("base_sensor_id", "S8")),
            reverse_sensor_assignment=bool(common_row.get("reverse_sensor_assignment", False)),
            reference_frame_mode=str(common_row.get("reference_frame_mode", "base_body_relative")),
            reference_sample_policy=str(
                common_row.get("reference_sample_policy", "direction_aware_extension")
            ),
            automatic_static_window_s=float(common_row.get("automatic_static_window_s", 0.5)),
            nominal_sagittal_axis=str(common_row.get("nominal_sagittal_axis", "Y")),
            complementary_gain=float(common_row.get("complementary_gain", 1.8)),
            complementary_acceleration_tolerance_g=float(
                common_row.get("complementary_acceleration_tolerance_g", 0.18)
            ),
            compute_uncertainty=bool(common_row.get("compute_uncertainty", False)),
            uncertainty_stride=int(common_row.get("uncertainty_stride", 1)),
            phase_normalization=str(
                common_row.get(
                    "phase_normalization",
                    "chronological_linear_101_point_grid_gap_preserving",
                )
            ),
            missingness_policy=str(
                common_row.get(
                    "missingness_policy",
                    "whole_chain_validity_no_gap_interpolation",
                )
            ),
        ),
    )
    from cervical_imu_lab.estimation.comparison_specs import SCHEMA
    if payload.get("schema") != SCHEMA:
        raise ValueError("comparison manifest schema is unsupported")
    if payload.get("manifest_sha256") != manifest.manifest_sha256:
        raise ValueError("comparison manifest SHA-256 does not match reconstructed content")
    if payload.get("run_id") != manifest.run_id:
        raise ValueError("comparison manifest run identity does not match reconstructed content")
    return manifest


def _parse_configuration(payload: dict[str, Any]) -> AlgorithmConfiguration:
    static_row = payload["static_calibration"]
    axis_row = payload["functional_axis"]
    reconstruction_row = payload["reconstruction"]
    grid_row = payload.get("grid_cell")
    grid_cell = (
        None
        if grid_row is None
        else ParameterGridCell(
            float(grid_row["tau_acc_s"]),
            float(grid_row["spatial_lambda"]),
            float(grid_row["huber_threshold_deg"]),
        )
    )
    configuration = AlgorithmConfiguration(
        orientation=OrientationEstimator(payload["orientation"]),
        bias_policy=GyroscopeBiasPolicy(payload["bias_policy"]),
        static_calibration=StaticCalibrationSpec(
            StaticCalibrationSource(static_row["source"]),
            evidence_sha256=static_row.get("evidence_sha256"),
        ),
        functional_axis=FunctionalAxisSpec(
            FunctionalAxisSource(axis_row["source"]),
            evidence_sha256=axis_row.get("evidence_sha256"),
            contributing_trial_ids=tuple(axis_row.get("contributing_trial_ids", [])),
            trial_evidence=tuple(
                AxisTrialEvidence(
                    item["trial_id"], item["evidence_sha256"], tuple(item["contributing_trial_ids"])
                )
                for item in axis_row.get("trial_evidence", [])
            ),
        ),
        reconstruction=ReconstructionSpec(
            ReconstructionMode(reconstruction_row["mode"]),
            spatial_lambda=float(reconstruction_row["spatial_lambda"]),
            huber_threshold_deg=float(reconstruction_row["huber_threshold_deg"]),
        ),
        tau_acc_s=float(payload["tau_acc_s"]),
        diagnostic_only=bool(payload.get("diagnostic_only", False)),
        grid_cell=grid_cell,
    )
    if payload.get("configuration_sha256") != configuration.configuration_sha256:
        raise ValueError("comparison configuration SHA-256 does not match")
    if payload.get("configuration_id") != configuration.configuration_id:
        raise ValueError("comparison configuration identifier does not match")
    return configuration


__all__ = [
    "BUNDLE_SCHEMA",
    "ComparisonBundleInspection",
    "export_comparison_bundle",
    "inspect_comparison_bundle",
    "load_comparison_bundle",
]
