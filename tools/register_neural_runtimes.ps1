param(
    [Parameter(Mandatory = $true)]
    [string]$RuntimePython,

    [Parameter(Mandatory = $true)]
    [string]$CheckpointRoot,

    [string]$SourceRoot = (Join-Path $env:LOCALAPPDATA "CervicalIMULab\source-cache"),
    [string]$RuntimeRoot = ""
)

$ErrorActionPreference = "Stop"

$runtimePythonPath = (Resolve-Path -LiteralPath $RuntimePython).Path
$checkpointRootPath = (Resolve-Path -LiteralPath $CheckpointRoot).Path
$sourceRootPath = (Resolve-Path -LiteralPath $SourceRoot).Path
$runtimeRootPath = if ($RuntimeRoot.Trim()) {
    [System.IO.Path]::GetFullPath($RuntimeRoot)
} else {
    # Microsoft Store Python transparently virtualizes LocalAppData.  Ask the
    # exact isolated interpreter for its effective path so the main app can
    # subsequently discover the manifests it writes.
    (& $runtimePythonPath -c "import os, pathlib; print((pathlib.Path(os.environ['LOCALAPPDATA']) / 'CervicalIMULab' / 'runtimes').resolve())").Trim()
}
$workerPath = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\src\cervical_imu_lab\video\backends\neural_worker.py")).Path

$cudaProbe = @'
import json
import sys
import cv2
import torch
import torchvision

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in the isolated neural runtime")
x = torch.tensor([2.0], device="cuda")
y = float((x * x).cpu().item())
if y != 4.0:
    raise SystemExit("CUDA tensor smoke test returned an unexpected value")
print(json.dumps({
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "opencv": cv2.__version__,
    "cuda_runtime": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "compute_capability": ".".join(str(v) for v in torch.cuda.get_device_capability(0)),
}))
'@
$runtimeVersions = $cudaProbe | & $runtimePythonPath -c "import sys; exec(sys.stdin.read())" | ConvertFrom-Json

$specs = @(
    @{
        BackendId = "tapir"
        ModelVariant = "bootstapir"
        RepositoryDirectory = "tapnet"
        RepositoryUrl = "https://github.com/google-deepmind/tapnet"
        RepositoryCommit = "c2cbab81cc06092b5f05bfe2da7bfec54e2079c9"
        CheckpointRelativePath = "tapnet\bootstapir_checkpoint_v2.pt"
        CheckpointSha256 = "8493c7a69e02c85b9382fbb3c7b8b539b36bc08ede744b9e99feb739a0129f4b"
        LicenseNotice = "TAPNet/TAPIR code and released pretrained model: Apache-2.0; retain upstream notices."
        ModelOptions = @{
            timeout_s = 3600.0
            roi_enabled = $true
            roi_margin_px = 128
            roi_min_size_px = 256
            resolution = 256
            visibility_threshold = 0.5
        }
    },
    @{
        BackendId = "tapnext"
        ModelVariant = "tapnextpp"
        RepositoryDirectory = "tapnet"
        RepositoryUrl = "https://github.com/google-deepmind/tapnet"
        RepositoryCommit = "c2cbab81cc06092b5f05bfe2da7bfec54e2079c9"
        CheckpointRelativePath = "tapnet\tapnextpp_ckpt.pt"
        CheckpointSha256 = "cb96a43444ccb4fbdb25d800b88c7ba196179a526e78f01b021a16b1c1eff6da"
        LicenseNotice = "TAPNet/TAPNext++ code and released pretrained model: Apache-2.0; retain upstream notices."
        ModelOptions = @{
            timeout_s = 3600.0
            roi_enabled = $true
            roi_margin_px = 128
            roi_min_size_px = 256
            resolution = 256
            half_precision = $false
            autocast = $true
            tapnext_support_points_xy = @()
            tapnext_support_grid_size = 0
        }
    },
    @{
        BackendId = "cotracker3"
        ModelVariant = "cotracker3_online"
        RepositoryDirectory = "co-tracker"
        RepositoryUrl = "https://github.com/facebookresearch/co-tracker"
        RepositoryCommit = "82e02e8029753ad4ef13cf06be7f4fc5facdda4d"
        CheckpointRelativePath = "cotracker3\scaled_online.pth"
        CheckpointSha256 = "205d34789f19699d64b22cf93f9b697f15f28d4025240e31532e504109837218"
        LicenseNotice = "CoTracker code/checkpoint: CC-BY-NC-4.0; restricted to non-commercial research use with attribution."
        ModelOptions = @{
            timeout_s = 3600.0
            roi_enabled = $true
            roi_margin_px = 128
            roi_min_size_px = 256
            window_length = 16
        }
    }
)

foreach ($spec in $specs) {
    $repositoryPath = (Resolve-Path -LiteralPath (Join-Path $sourceRootPath $spec.RepositoryDirectory)).Path
    $checkpointPath = (Resolve-Path -LiteralPath (Join-Path $checkpointRootPath $spec.CheckpointRelativePath)).Path
    $actualCommit = (& git -C $repositoryPath rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or $actualCommit -ne $spec.RepositoryCommit) {
        throw "$($spec.BackendId): repository commit mismatch; expected $($spec.RepositoryCommit), got $actualCommit"
    }
    $actualHash = (Get-FileHash -LiteralPath $checkpointPath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actualHash -ne $spec.CheckpointSha256) {
        throw "$($spec.BackendId): checkpoint SHA-256 mismatch; expected $($spec.CheckpointSha256), got $actualHash"
    }

    $backendRoot = Join-Path $runtimeRootPath $spec.BackendId
    New-Item -ItemType Directory -Path $backendRoot -Force | Out-Null
    $manifest = [ordered]@{
        protocol_version = 1
        backend_id = $spec.BackendId
        model_variant = $spec.ModelVariant
        python_executable = $runtimePythonPath
        worker_script = $workerPath
        repository_root = $repositoryPath
        repository_url = $spec.RepositoryUrl
        repository_commit = $spec.RepositoryCommit
        checkpoint_path = $checkpointPath
        checkpoint_sha256 = $spec.CheckpointSha256
        device = "cuda"
        validated = $true
        license_notice = $spec.LicenseNotice
        runtime_versions = [ordered]@{
            python = $runtimeVersions.python
            torch = $runtimeVersions.torch
            torchvision = $runtimeVersions.torchvision
            opencv = $runtimeVersions.opencv
            cuda_runtime = $runtimeVersions.cuda_runtime
            gpu = $runtimeVersions.gpu
            compute_capability = $runtimeVersions.compute_capability
        }
        model_options = $spec.ModelOptions
    }
    $manifestPath = Join-Path $backendRoot "manifest.json"
    $manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $manifestPath -Encoding UTF8
    Write-Host "Registered $($spec.BackendId): $manifestPath"
}

Write-Host "Pinned neural runtimes registered after CUDA, commit, and checkpoint-hash verification."
