"""Isolated SpatialTrackerV2 environment probe.

This file is executed by the candidate Python 3.11 interpreter as a script.  It
must never be imported by the primary application because importing PyTorch is
part of the compatibility evidence being isolated.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _module_status(package_name: str, module_name: str) -> dict[str, Any]:
    try:
        available = importlib.util.find_spec(module_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError) as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    result: dict[str, Any] = {"available": available}
    if available:
        try:
            result["version"] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            result["version"] = None
    return result


def _nvidia_smi_status() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "reason": "nvidia-smi was not found"}
    command = [
        executable,
        "--query-gpu=name,driver_version,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=8.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    if completed.returncode != 0:
        return {
            "available": False,
            "reason": completed.stderr.strip() or f"exit code {completed.returncode}",
        }
    first_line = next((line for line in completed.stdout.splitlines() if line.strip()), "")
    fields = [part.strip() for part in first_line.split(",")]
    if len(fields) != 4:
        return {"available": False, "reason": "unexpected nvidia-smi output"}
    capability: list[int] | None = None
    try:
        capability = [int(part) for part in fields[3].split(".", maxsplit=1)]
    except ValueError:
        pass
    return {
        "available": True,
        "name": fields[0],
        "driver_version": fields[1],
        "memory_total_mib": fields[2],
        "compute_capability": capability,
    }


def _contains_file(path: Path) -> bool:
    """Require an actual nonempty weight file, not a config or partial download.

    This remains a presence check, not checkpoint identity/readiness evidence;
    the endpoint runner independently verifies exact weight and config hashes.
    """
    def is_weight(candidate: Path) -> bool:
        return (
            candidate.suffix.lower() in {".safetensors", ".pt", ".pth", ".bin"}
            and candidate.is_file() and candidate.stat().st_size > 0
        )

    if path.is_file():
        return is_weight(path)
    if not path.is_dir():
        return False
    try:
        return any(is_weight(candidate) for candidate in path.rglob("*"))
    except OSError:
        return False


def _huggingface_hub_roots() -> tuple[Path, ...]:
    explicit = os.environ.get("HUGGINGFACE_HUB_CACHE")
    hf_home = os.environ.get("HF_HOME")
    roots: list[Path] = []
    if explicit:
        roots.append(Path(explicit))
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return tuple(dict.fromkeys(roots))


def _checkpoint_status(model_id: str, explicit_path: str | None) -> dict[str, Any]:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        return {
            "model_id": model_id,
            "source": "explicit_local_path",
            "path": str(path),
            "present": _contains_file(path),
        }
    cache_name = "models--" + model_id.replace("/", "--")
    searched: list[str] = []
    for hub_root in _huggingface_hub_roots():
        candidate = hub_root / cache_name / "snapshots"
        searched.append(str(candidate))
        if _contains_file(candidate):
            return {
                "model_id": model_id,
                "source": "huggingface_local_cache",
                "path": str(candidate),
                "present": True,
            }
    return {
        "model_id": model_id,
        "source": "not_found_locally",
        "path": None,
        "present": False,
        "searched": searched,
    }


def _bf16_autocast_smoke(torch: Any) -> tuple[bool, str]:
    """Exercise the official RGB autocast path, not just BF16 storage/conversion."""

    reference = torch.eye(8, device="cuda", dtype=torch.float32)
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        product = reference @ reference
    torch.cuda.synchronize()
    return (
        product.dtype == torch.bfloat16 and bool(torch.equal(product.float(), reference)),
        str(product.dtype),
    )


def _torch_status() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {
            "available": False,
            "cuda_available": False,
            "bf16_supported": None,
            "float32_cuda_smoke_passed": False,
            "bf16_cuda_smoke_attempted": False,
            "bf16_cuda_smoke_passed": False,
        }
    try:
        import torch  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - depends on an external broken runtime
        return {
            "available": False,
            "import_error": f"{type(exc).__name__}: {exc}",
            "cuda_available": False,
            "bf16_supported": None,
            "float32_cuda_smoke_passed": False,
            "bf16_cuda_smoke_attempted": False,
            "bf16_cuda_smoke_passed": False,
        }

    result: dict[str, Any] = {
        "available": True,
        "version": str(torch.__version__),
        "cuda_build": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "bf16_supported": None,
        "float32_cuda_smoke_passed": False,
        "bf16_cuda_smoke_attempted": False,
        "bf16_cuda_smoke_passed": False,
    }
    if not result["cuda_available"]:
        return result
    try:
        device_index = int(torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(device_index)
        result.update(
            {
                "device_index": device_index,
                "gpu_name": str(properties.name),
                "compute_capability": [int(properties.major), int(properties.minor)],
                "memory_total_bytes": int(properties.total_memory),
            }
        )
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        result["memory_free_bytes"] = int(free_bytes)
        result["memory_total_bytes_reported"] = int(total_bytes)
        float_value = float(torch.ones(4, device="cuda", dtype=torch.float32).sum().cpu())
        result["float32_cuda_smoke_passed"] = float_value == 4.0
        bf16_supported = bool(torch.cuda.is_bf16_supported())
        result["bf16_supported"] = bf16_supported
        result["bf16_cuda_smoke_attempted"] = True
        result["bf16_cuda_smoke_operation"] = "CUDA BF16 autocast identity matrix multiplication"
        try:
            passed, output_dtype = _bf16_autocast_smoke(torch)
            result["bf16_cuda_smoke_passed"] = passed
            result["bf16_cuda_smoke_output_dtype"] = output_dtype
        except Exception as exc:  # pragma: no cover - hardware/runtime-specific
            result["bf16_cuda_smoke_error"] = f"{type(exc).__name__}: {exc}"
        torch.cuda.empty_cache()
    except Exception as exc:  # pragma: no cover - hardware/runtime-specific
        result["cuda_probe_error"] = f"{type(exc).__name__}: {exc}"
    return result


def _probe(args: argparse.Namespace) -> dict[str, Any]:
    contract_path = Path(args.contract).resolve()
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    required_modules = contract["environment"]["required_modules"]
    module_status = {
        package_name: _module_status(package_name, module_name)
        for package_name, module_name in required_modules.items()
    }

    repository: dict[str, Any] = {"path": None, "present": False, "files": {}}
    if args.repository:
        repository_path = Path(args.repository).expanduser().resolve()
        files = {
            relative: (repository_path / relative).is_file()
            for relative in contract["upstream"]["required_repository_files"]
        }
        repository = {
            "path": str(repository_path),
            "present": repository_path.is_dir(),
            "files": files,
        }

    checkpoints = contract["checkpoints"]
    return {
        "schema_version": 1,
        "python": {
            "executable": sys.executable,
            "version": list(sys.version_info[:3]),
            "implementation": sys.implementation.name,
        },
        "packages": {
            "torch": _module_status("torch", "torch"),
            "torchvision": _module_status("torchvision", "torchvision"),
            "torchaudio": _module_status("torchaudio", "torchaudio"),
        },
        "modules": module_status,
        "torch_runtime": _torch_status(),
        "nvidia_smi": _nvidia_smi_status(),
        "repository": repository,
        "checkpoints": {
            "front": _checkpoint_status(checkpoints["front"], args.front_checkpoint),
            "offline": _checkpoint_status(checkpoints["offline"], args.offline_checkpoint),
        },
        "end_to_end_inference": {
            "attempted": False,
            "passed": False,
            "reason": "compatibility probe does not execute model endpoint tracking",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", required=True)
    parser.add_argument("--repository")
    parser.add_argument("--front-checkpoint")
    parser.add_argument("--offline-checkpoint")
    args = parser.parse_args()
    try:
        payload = _probe(args)
    except Exception as exc:  # pragma: no cover - last-resort worker containment
        payload = {
            "schema_version": 1,
            "probe_error": f"{type(exc).__name__}: {exc}",
        }
    print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
