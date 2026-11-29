[CmdletBinding()]
param(
    [switch]$Recreate
)

$ErrorActionPreference = 'Stop'
$appRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPath = Join-Path $appRoot '.venv'
$venvPython = Join-Path $venvPath 'Scripts\python.exe'

if ($Recreate -and (Test-Path -LiteralPath $venvPath)) {
    throw 'For safety, remove the existing .venv explicitly before using -Recreate.'
}

if (-not (Test-Path -LiteralPath $venvPython)) {
    python -m venv $venvPath
}

& $venvPython -m pip install --disable-pip-version-check -r (Join-Path $appRoot 'requirements-lock.txt')
if ($LASTEXITCODE -ne 0) {
    throw "Locked dependency installation failed with exit code $LASTEXITCODE"
}
& $venvPython -m pip install --disable-pip-version-check --no-deps -e $appRoot
if ($LASTEXITCODE -ne 0) {
    throw "Application installation failed with exit code $LASTEXITCODE"
}

Write-Host "Cervical IMU Lab environment is ready: $venvPython"
