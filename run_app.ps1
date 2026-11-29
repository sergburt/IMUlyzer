[CmdletBinding()]
param(
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path,
    [string[]]$AppArguments = @()
)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Virtual environment is missing. Run install.ps1 first."
}

$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
& $python -m cervical_imu_lab --repo-root $RepoRoot @AppArguments
exit $LASTEXITCODE

