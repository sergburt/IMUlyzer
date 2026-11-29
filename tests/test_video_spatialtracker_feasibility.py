from __future__ import annotations

import copy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from cervical_imu_lab.video.backends.spatialtracker import (
    SpatialTrackerV2ProbeConfig,
    evaluate_spatialtracker_v2_diagnostics,
    load_spatialtracker_v2_contract,
    probe_spatialtracker_v2_compatibility,
)


def _ready_diagnostics() -> dict[str, object]:
    contract = load_spatialtracker_v2_contract()
    modules = {
        package: {"available": True, "version": "test"}
        for package in contract["environment"]["required_modules"]
    }
    return {
        "schema_version": 1,
        "python": {
            "executable": "C:/isolated-spatialtracker/python.exe",
            "version": [3, 11, 9],
            "implementation": "cpython",
        },
        "packages": {
            "torch": {"available": True, "version": "2.4.1+cu124"},
            "torchvision": {"available": True, "version": "0.19.1+cu124"},
            "torchaudio": {"available": True, "version": "2.4.1+cu124"},
        },
        "modules": modules,
        "torch_runtime": {
            "available": True,
            "version": "2.4.1+cu124",
            "cuda_build": "12.4",
            "cuda_available": True,
            "gpu_name": "NVIDIA GeForce RTX test device",
            "compute_capability": [8, 6],
            "bf16_supported": True,
            "float32_cuda_smoke_passed": True,
            "bf16_cuda_smoke_attempted": True,
            "bf16_cuda_smoke_passed": True,
        },
        "nvidia_smi": {
            "available": True,
            "name": "NVIDIA GeForce RTX test device",
            "compute_capability": [8, 6],
        },
        "repository": {
            "path": "C:/models/SpaTrackerV2",
            "present": True,
            "files": {
                relative: True for relative in contract["upstream"]["required_repository_files"]
            },
        },
        "checkpoints": {
            name: {"model_id": model_id, "present": True, "path": f"C:/models/{name}"}
            for name, model_id in contract["checkpoints"].items()
        },
        "end_to_end_inference": {
            "attempted": True,
            "passed": True,
            "mode": "test endpoint inference",
        },
    }


def test_spatialtracker_contract_pins_official_isolated_environment_and_depth_semantics() -> None:
    contract = load_spatialtracker_v2_contract()
    environment = contract["environment"]
    assert environment["python_major_minor"] == [3, 11]
    assert environment["torch"] == "2.4.1"
    assert environment["torchvision"] == "0.19.1"
    assert environment["torchaudio"] == "2.4.1"
    assert environment["pytorch_wheel_index"].endswith("/cu124")
    assert contract["hardware"]["bf16_required_for_unmodified_official_rgb_path"] is True
    assert contract["readiness"]["end_to_end_endpoint_inference_required"] is True
    assert contract["scientific_output"] == {
        "depth_label": "model-inferred monocular depth diagnostic (not measured physical depth)",
        "depth_is_measured": False,
    }


def test_ready_probe_requires_complete_official_path_and_keeps_depth_non_measured() -> None:
    report = evaluate_spatialtracker_v2_diagnostics(_ready_diagnostics())
    assert report.status == "ready"
    assert report.ready is True
    assert report.backend_available is True
    assert report.blocking_codes == ()
    assert report.inferred_depth_is_measured is False
    assert "not measured physical depth" in report.depth_label
    assert report.as_dict()["scientific_output"]["depth_is_measured"] is False


def test_gtx1080_with_real_bf16_pass_is_not_rejected_by_compute_capability() -> None:
    diagnostics = _ready_diagnostics()
    diagnostics["packages"] = {
        "torch": {"available": True, "version": "2.12.0+cu126"},
        "torchvision": {"available": True, "version": "0.27.0+cu126"},
        "torchaudio": {"available": True, "version": "2.12.0+cu126"},
    }
    diagnostics["torch_runtime"] = {
        "available": True,
        "version": "2.12.0+cu126",
        "cuda_build": "12.6",
        "cuda_available": True,
        "gpu_name": "NVIDIA GeForce GTX 1080",
        "compute_capability": [6, 1],
        "bf16_supported": True,
        "float32_cuda_smoke_passed": True,
        "bf16_cuda_smoke_attempted": True,
        "bf16_cuda_smoke_passed": True,
    }
    diagnostics["nvidia_smi"] = {
        "available": True,
        "name": "NVIDIA GeForce GTX 1080",
        "compute_capability": [6, 1],
    }
    diagnostics["end_to_end_inference"] = {
        "attempted": False,
        "passed": False,
    }
    report = evaluate_spatialtracker_v2_diagnostics(diagnostics)
    assert report.status == "unavailable"
    assert report.ready is False
    assert "torch_version_mismatch" in report.blocking_codes
    assert "cuda_build_mismatch" in report.blocking_codes
    assert "end_to_end_inference_unverified" in report.blocking_codes
    assert "bf16_smoke_failed" not in report.blocking_codes
    assert "bf16_smoke_unverified" not in report.blocking_codes
    assert any("GTX 1080" in warning and "6.1" in warning for warning in report.warnings)
    assert report.inferred_depth_is_measured is False


def test_compute_capability_61_can_pass_when_real_ops_and_end_to_end_inference_pass() -> None:
    diagnostics = _ready_diagnostics()
    diagnostics["torch_runtime"] = {
        "available": True,
        "version": "2.4.1+cu124",
        "cuda_build": "12.4",
        "cuda_available": True,
        "gpu_name": "NVIDIA GeForce GTX 1080",
        "compute_capability": [6, 1],
        "bf16_supported": True,
        "float32_cuda_smoke_passed": True,
        "bf16_cuda_smoke_attempted": True,
        "bf16_cuda_smoke_passed": True,
    }
    report = evaluate_spatialtracker_v2_diagnostics(diagnostics)
    assert report.status == "ready"
    assert report.ready is True
    assert report.blocking_codes == ()
    assert any("compute capability 6.1" in warning for warning in report.warnings)


def test_attempted_bf16_operation_failure_is_a_confirmed_incompatibility() -> None:
    diagnostics = _ready_diagnostics()
    diagnostics["torch_runtime"]["bf16_cuda_smoke_passed"] = False
    diagnostics["torch_runtime"]["bf16_cuda_smoke_error"] = "RuntimeError: unsupported"
    report = evaluate_spatialtracker_v2_diagnostics(diagnostics)
    assert report.status == "incompatible"
    assert "bf16_smoke_failed" in report.blocking_codes


def test_missing_dependencies_repository_and_checkpoints_keep_backend_unavailable() -> None:
    diagnostics = _ready_diagnostics()
    diagnostics["modules"] = copy.deepcopy(diagnostics["modules"])
    diagnostics["modules"]["pycolmap"] = {"available": False}
    diagnostics["repository"] = {"path": None, "present": False, "files": {}}
    diagnostics["checkpoints"] = {
        "front": {"present": False},
        "offline": {"present": False},
    }
    report = evaluate_spatialtracker_v2_diagnostics(diagnostics)
    assert report.status == "unavailable"
    assert report.ready is False
    assert {
        "dependencies_missing",
        "repository_missing",
        "checkpoints_missing",
    }.issubset(report.blocking_codes)


def test_missing_candidate_interpreter_is_safe_and_does_not_import_torch(tmp_path: Path) -> None:
    torch_was_loaded = "torch" in sys.modules
    report = probe_spatialtracker_v2_compatibility(
        SpatialTrackerV2ProbeConfig(python_executable=tmp_path / "missing-python.exe")
    )
    assert report.status == "unavailable"
    assert report.blocking_codes == ("python_executable_missing",)
    assert report.backend_available is False
    assert ("torch" in sys.modules) is torch_was_loaded


def test_probe_timeout_is_contained_in_child_process(tmp_path: Path) -> None:
    slow_probe = tmp_path / "slow_probe.py"
    slow_probe.write_text("import time\ntime.sleep(5)\n", encoding="utf-8")
    report = probe_spatialtracker_v2_compatibility(
        SpatialTrackerV2ProbeConfig(
            python_executable=sys.executable,
            probe_script_path=slow_probe,
            timeout_s=0.05,
        )
    )
    assert report.status == "timeout"
    assert report.blocking_codes == ("probe_timeout",)
    assert report.backend_available is False


def test_current_app_interpreter_probe_remains_isolated_and_truthful() -> None:
    torch_was_loaded = "torch" in sys.modules
    report = probe_spatialtracker_v2_compatibility(
        SpatialTrackerV2ProbeConfig(python_executable=sys.executable, timeout_s=30.0)
    )
    assert report.ready is False
    assert report.status == "unavailable"
    assert "python_version_mismatch" in report.blocking_codes or "repository_missing" in report.blocking_codes
    assert report.inferred_depth_is_measured is False
    assert ("torch" in sys.modules) is torch_was_loaded


def test_probe_configuration_rejects_nonpositive_or_nonfinite_timeout() -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        SpatialTrackerV2ProbeConfig(python_executable=sys.executable, timeout_s=0.0)
    with pytest.raises(ValueError, match="positive and finite"):
        SpatialTrackerV2ProbeConfig(python_executable=sys.executable, timeout_s=float("nan"))


@pytest.mark.parametrize("output_dtype,expected", [("bfloat16", True), ("float32", False)])
def test_bf16_probe_requires_real_autocast_output_not_float32_fallback(output_dtype, expected) -> None:
    from cervical_imu_lab.video.backends._spatialtracker_probe import _bf16_autocast_smoke

    calls = []

    class Tensor:
        dtype = output_dtype

        def __matmul__(self, other):
            calls.append("matmul")
            return self

        def float(self):
            return self

    def autocast(**kwargs):
        assert kwargs == {"device_type": "cuda", "dtype": "bfloat16"}
        calls.append("autocast")
        return nullcontext()

    torch = SimpleNamespace(
        eye=lambda *args, **kwargs: Tensor(),
        amp=SimpleNamespace(autocast=autocast),
        cuda=SimpleNamespace(synchronize=lambda: calls.append("synchronize")),
        float32="float32",
        bfloat16="bfloat16",
        equal=lambda first, second: True,
    )
    assert _bf16_autocast_smoke(torch) == (expected, output_dtype)
    assert calls == ["autocast", "matmul", "synchronize"]


def test_bf16_probe_does_not_hide_official_autocast_rejection() -> None:
    from cervical_imu_lab.video.backends._spatialtracker_probe import _bf16_autocast_smoke

    def autocast(**kwargs):
        raise RuntimeError("Current CUDA Device does not support bfloat16")

    torch = SimpleNamespace(
        eye=lambda *args, **kwargs: object(),
        amp=SimpleNamespace(autocast=autocast),
        float32="float32",
        bfloat16="bfloat16",
    )
    with pytest.raises(RuntimeError, match="does not support bfloat16"):
        _bf16_autocast_smoke(torch)


def test_checkpoint_presence_rejects_metadata_and_incomplete_weights(tmp_path: Path) -> None:
    from cervical_imu_lab.video.backends._spatialtracker_probe import _checkpoint_status

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors.part").write_bytes(b"partial")
    (tmp_path / "model.safetensors").touch()
    assert _checkpoint_status("test/model", str(tmp_path))["present"] is False
    (tmp_path / "model.safetensors").write_bytes(b"presence only; identity checked separately")
    assert _checkpoint_status("test/model", str(tmp_path))["present"] is True


def test_explicit_config_is_not_a_checkpoint(tmp_path: Path) -> None:
    from cervical_imu_lab.video.backends._spatialtracker_probe import _checkpoint_status

    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    assert _checkpoint_status("test/model", str(config))["present"] is False
