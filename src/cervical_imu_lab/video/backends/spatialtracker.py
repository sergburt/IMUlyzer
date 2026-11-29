"""Truthful, process-isolated SpatialTrackerV2 feasibility diagnostics.

This module deliberately contains no PyTorch or SpatialTracker imports.  The
candidate Python 3.11 runtime executes ``_spatialtracker_probe.py`` in a child
process, and the primary application receives only bounded JSON diagnostics.
It is a compatibility probe, not an operational tracking adapter.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SPEC_PATH = Path(__file__).with_name("runtime_specs") / "spatialtrackerv2.json"
_PROBE_PATH = Path(__file__).with_name("_spatialtracker_probe.py")


def load_spatialtracker_v2_contract(path: str | Path | None = None) -> dict[str, Any]:
    """Load and minimally validate the immutable Stage-19 runtime contract."""

    contract_path = _SPEC_PATH if path is None else Path(path)
    payload = json.loads(contract_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("backend_id") != "spatialtrackerv2":
        raise ValueError("invalid SpatialTrackerV2 runtime contract")
    scientific = payload.get("scientific_output", {})
    if scientific.get("depth_is_measured") is not False:
        raise ValueError("SpatialTrackerV2 inferred depth must be explicitly non-measured")
    label = str(scientific.get("depth_label", ""))
    if "not measured physical depth" not in label:
        raise ValueError("SpatialTrackerV2 depth label must state its non-measured status")
    if payload.get("readiness", {}).get("end_to_end_endpoint_inference_required") is not True:
        raise ValueError("SpatialTrackerV2 readiness must require end-to-end endpoint inference")
    return payload


@dataclass(frozen=True, slots=True)
class SpatialTrackerV2ProbeConfig:
    """Locations and timeout for one isolated compatibility probe."""

    python_executable: str | Path
    repository_root: str | Path | None = None
    front_checkpoint: str | Path | None = None
    offline_checkpoint: str | Path | None = None
    timeout_s: float = 45.0
    contract_path: str | Path | None = None
    probe_script_path: str | Path | None = None

    def __post_init__(self) -> None:
        if not str(self.python_executable).strip():
            raise ValueError("candidate SpatialTrackerV2 Python executable is required")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0.0:
            raise ValueError("SpatialTrackerV2 probe timeout must be positive and finite")


@dataclass(frozen=True, slots=True)
class SpatialTrackerV2CompatibilityReport:
    """Serializable Stage-19 decision without model or depth overclaiming."""

    status: str
    ready: bool
    blocking_codes: tuple[str, ...]
    messages: tuple[str, ...]
    warnings: tuple[str, ...]
    diagnostics: Mapping[str, Any]
    depth_label: str
    upstream_license: str
    backend_id: str = "spatialtrackerv2"
    inferred_depth_is_measured: bool = False

    @property
    def backend_available(self) -> bool:
        return self.ready

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "backend_id": self.backend_id,
            "status": self.status,
            "ready": self.ready,
            "backend_available": self.backend_available,
            "blocking_codes": list(self.blocking_codes),
            "messages": list(self.messages),
            "warnings": list(self.warnings),
            "diagnostics": dict(self.diagnostics),
            "scientific_output": {
                "depth_label": self.depth_label,
                "depth_is_measured": self.inferred_depth_is_measured,
            },
            "upstream_license": self.upstream_license,
        }


def _resolved_executable(value: str | Path) -> str | None:
    text = str(value).strip()
    candidate = Path(text).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    return shutil.which(text)


def _version_without_build(value: Any) -> str | None:
    if value is None:
        return None
    return str(value).split("+", maxsplit=1)[0]


def _safe_capability(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        return int(value[0]), int(value[1])
    except (TypeError, ValueError):
        return None


def _failed_report(
    status: str,
    code: str,
    message: str,
    *,
    diagnostics: Mapping[str, Any] | None = None,
    contract: Mapping[str, Any] | None = None,
) -> SpatialTrackerV2CompatibilityReport:
    active_contract = load_spatialtracker_v2_contract() if contract is None else contract
    return SpatialTrackerV2CompatibilityReport(
        status=status,
        ready=False,
        blocking_codes=(code,),
        messages=(message,),
        warnings=(),
        diagnostics={} if diagnostics is None else diagnostics,
        depth_label=str(active_contract["scientific_output"]["depth_label"]),
        upstream_license=str(active_contract["upstream"]["license"]),
    )


def evaluate_spatialtracker_v2_diagnostics(
    diagnostics: Mapping[str, Any],
    *,
    contract: Mapping[str, Any] | None = None,
) -> SpatialTrackerV2CompatibilityReport:
    """Evaluate child-process facts against the explicit official-path contract."""

    active_contract = load_spatialtracker_v2_contract() if contract is None else dict(contract)
    if diagnostics.get("probe_error"):
        return _failed_report(
            "probe_failed",
            "isolated_probe_error",
            f"isolated probe failed: {diagnostics['probe_error']}",
            diagnostics=diagnostics,
            contract=active_contract,
        )

    blocking_codes: list[str] = []
    messages: list[str] = []
    warnings: list[str] = []
    incompatible = False

    def block(code: str, message: str, *, incompatibility: bool = False) -> None:
        nonlocal incompatible
        if code not in blocking_codes:
            blocking_codes.append(code)
            messages.append(message)
        incompatible = incompatible or incompatibility

    def warn(message: str) -> None:
        if message not in warnings:
            warnings.append(message)

    environment = active_contract["environment"]
    python_status = diagnostics.get("python", {})
    actual_python = python_status.get("version", ())
    expected_python = tuple(environment["python_major_minor"])
    if tuple(actual_python[:2]) != expected_python:
        actual_text = ".".join(str(item) for item in actual_python[:3]) or "unknown"
        block(
            "python_version_mismatch",
            f"official isolated runtime requires Python 3.11; probe used {actual_text}",
        )

    packages = diagnostics.get("packages", {})
    for package_name in ("torch", "torchvision", "torchaudio"):
        expected = str(environment[package_name])
        status = packages.get(package_name, {})
        if not status.get("available", False):
            block(
                f"{package_name}_missing",
                f"required isolated package {package_name}=={expected} is unavailable",
            )
            continue
        actual = _version_without_build(status.get("version"))
        if actual != expected:
            block(
                f"{package_name}_version_mismatch",
                f"required {package_name}=={expected}; detected {actual or 'unknown'}",
            )

    module_status = diagnostics.get("modules", {})
    missing_modules = [
        package_name
        for package_name in environment["required_modules"]
        if not module_status.get(package_name, {}).get("available", False)
    ]
    if missing_modules:
        block(
            "dependencies_missing",
            "upstream dependency modules are missing: " + ", ".join(sorted(missing_modules)),
        )

    repository = diagnostics.get("repository", {})
    if not repository.get("present", False):
        block("repository_missing", "local SpatialTrackerV2 repository is unavailable")
    else:
        missing_files = [
            relative for relative, present in repository.get("files", {}).items() if not present
        ]
        if missing_files:
            block(
                "repository_incomplete",
                "SpatialTrackerV2 repository/submodule files are missing: "
                + ", ".join(sorted(missing_files)),
            )

    checkpoint_status = diagnostics.get("checkpoints", {})
    missing_checkpoints = [
        name
        for name in active_contract["checkpoints"]
        if not checkpoint_status.get(name, {}).get("present", False)
    ]
    if missing_checkpoints:
        block(
            "checkpoints_missing",
            "required local model checkpoints are missing: "
            + ", ".join(sorted(missing_checkpoints)),
        )

    torch_runtime = diagnostics.get("torch_runtime", {})
    if not torch_runtime.get("cuda_available", False):
        block("cuda_unavailable", "PyTorch CUDA is unavailable in the isolated runtime")
    elif not torch_runtime.get("float32_cuda_smoke_passed", False):
        block(
            "cuda_smoke_failed",
            "the isolated runtime did not complete a real CUDA tensor operation",
            incompatibility=True,
        )
    cuda_build = str(torch_runtime.get("cuda_build") or "")
    if torch_runtime.get("available", False) and not cuda_build.startswith("12.4"):
        block(
            "cuda_build_mismatch",
            f"official PyTorch configuration uses CUDA 12.4 wheels; detected {cuda_build or 'none'}",
        )

    nvidia_smi = diagnostics.get("nvidia_smi", {})
    gpu_name = torch_runtime.get("gpu_name") or nvidia_smi.get("name")
    capability = _safe_capability(torch_runtime.get("compute_capability"))
    if capability is None:
        capability = _safe_capability(nvidia_smi.get("compute_capability"))
    if capability is None:
        block("compute_capability_unknown", "GPU compute capability could not be verified")
    elif capability[0] < 8:
        warn(
            f"{gpu_name or 'GPU'} has compute capability {capability[0]}.{capability[1]}; "
            "this does not establish native or efficient BF16 hardware, so the executed "
            "BF16 CUDA operation and end-to-end inference evidence govern readiness"
        )

    if active_contract["hardware"]["bf16_required_for_unmodified_official_rgb_path"]:
        bf16_attempted = torch_runtime.get("bf16_cuda_smoke_attempted") is True
        bf16_passed = torch_runtime.get("bf16_cuda_smoke_passed") is True
        if not bf16_attempted:
            block(
                "bf16_smoke_unverified",
                "a real BF16 CUDA operation required by the official RGB path was not attempted",
            )
        elif not bf16_passed:
            block(
                "bf16_smoke_failed",
                "the isolated runtime attempted but did not complete a real BF16 CUDA operation",
                incompatibility=True,
            )

    end_to_end = diagnostics.get("end_to_end_inference", {})
    if active_contract.get("readiness", {}).get("end_to_end_endpoint_inference_required", True):
        if end_to_end.get("passed") is not True:
            block(
                "end_to_end_inference_unverified",
                "SpatialTrackerV2 endpoint inference has not passed an end-to-end model smoke test",
            )

    ready = not blocking_codes
    status = "ready" if ready else ("incompatible" if incompatible else "unavailable")
    if ready:
        messages.append(
            "official-path environment, repository, checkpoints, CUDA, BF16 and end-to-end "
            "endpoint inference probes passed"
        )
    return SpatialTrackerV2CompatibilityReport(
        status=status,
        ready=ready,
        blocking_codes=tuple(blocking_codes),
        messages=tuple(messages),
        warnings=tuple(warnings),
        diagnostics=diagnostics,
        depth_label=str(active_contract["scientific_output"]["depth_label"]),
        upstream_license=str(active_contract["upstream"]["license"]),
    )


def probe_spatialtracker_v2_compatibility(
    config: SpatialTrackerV2ProbeConfig,
) -> SpatialTrackerV2CompatibilityReport:
    """Run the candidate environment probe without importing it into this process."""

    contract_path = _SPEC_PATH if config.contract_path is None else Path(config.contract_path)
    contract = load_spatialtracker_v2_contract(contract_path)
    executable = _resolved_executable(config.python_executable)
    if executable is None:
        return _failed_report(
            "unavailable",
            "python_executable_missing",
            f"candidate isolated Python was not found: {config.python_executable}",
            contract=contract,
        )
    probe_path = _PROBE_PATH if config.probe_script_path is None else Path(config.probe_script_path)
    if not probe_path.is_file():
        return _failed_report(
            "unavailable",
            "probe_script_missing",
            f"isolated SpatialTrackerV2 probe script was not found: {probe_path}",
            contract=contract,
        )

    command = [
        executable,
        str(probe_path.resolve()),
        "--contract",
        str(contract_path.resolve()),
    ]
    optional_paths = (
        ("--repository", config.repository_root),
        ("--front-checkpoint", config.front_checkpoint),
        ("--offline-checkpoint", config.offline_checkpoint),
    )
    for flag, value in optional_paths:
        if value is not None:
            command.extend((flag, str(Path(value).expanduser().resolve())))

    environment = dict(os.environ)
    environment["PYTHONNOUSERSITE"] = "1"
    environment["PYTHONUTF8"] = "1"
    creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=config.timeout_s,
            check=False,
            env=environment,
            creationflags=creation_flags,
        )
    except subprocess.TimeoutExpired:
        return _failed_report(
            "timeout",
            "probe_timeout",
            f"isolated SpatialTrackerV2 probe exceeded {config.timeout_s:g} seconds",
            contract=contract,
        )
    except OSError as exc:
        return _failed_report(
            "probe_failed",
            "probe_process_error",
            f"could not start isolated SpatialTrackerV2 probe: {type(exc).__name__}: {exc}",
            contract=contract,
        )
    if completed.returncode != 0:
        stderr = completed.stderr.strip()
        return _failed_report(
            "probe_failed",
            "probe_nonzero_exit",
            f"isolated SpatialTrackerV2 probe exited with {completed.returncode}: "
            f"{stderr[-800:] or 'no diagnostic'}",
            contract=contract,
        )
    try:
        output_lines = [line for line in completed.stdout.splitlines() if line.strip()]
        diagnostics = json.loads(output_lines[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        return _failed_report(
            "probe_failed",
            "probe_invalid_json",
            f"isolated SpatialTrackerV2 probe returned invalid JSON: {type(exc).__name__}",
            diagnostics={"stderr": completed.stderr[-800:]},
            contract=contract,
        )
    if not isinstance(diagnostics, dict):
        return _failed_report(
            "probe_failed",
            "probe_invalid_payload",
            "isolated SpatialTrackerV2 probe JSON was not an object",
            contract=contract,
        )
    return evaluate_spatialtracker_v2_diagnostics(diagnostics, contract=contract)


__all__ = [
    "SpatialTrackerV2CompatibilityReport",
    "SpatialTrackerV2ProbeConfig",
    "evaluate_spatialtracker_v2_diagnostics",
    "load_spatialtracker_v2_contract",
    "probe_spatialtracker_v2_compatibility",
]
