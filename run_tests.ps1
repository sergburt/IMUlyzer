[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw "Virtual environment is missing. Run install.ps1 first."
}

$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
$env:QT_QPA_PLATFORM = 'offscreen'
& $python -m pytest -q
exit $LASTEXITCODE

