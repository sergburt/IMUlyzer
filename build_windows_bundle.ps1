[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$OutputDir,
    [Parameter(Mandatory = $true)][string]$PackagingToolsDir,
    [string]$PythonExe = '',
    [switch]$LightPortable,
    [switch]$AllowDevelopmentEnvironment
)

$ErrorActionPreference = 'Stop'
$python = if ($PythonExe) { [System.IO.Path]::GetFullPath($PythonExe) } else { Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
$licenseCollector = Join-Path $PSScriptRoot 'scripts\collect_third_party.py'
if (-not $AllowDevelopmentEnvironment) {
    & $python $licenseCollector --check-environment
    if ($LASTEXITCODE -ne 0) { throw 'Use an isolated build venv, or explicitly allow a local development audit build.' }
    & $python $licenseCollector --check-video-runtime
    if ($LASTEXITCODE -ne 0) { throw 'Resolve the FFmpeg runtime licensing conflict before packaging.' }
} else {
    Write-Warning 'Development audit build only. Not cleared for distribution.'
}
$output = [System.IO.Path]::GetFullPath($OutputDir)
$env:PYTHONPATH = [System.IO.Path]::GetFullPath($PackagingToolsDir) + ';' + (Join-Path $PSScriptRoot 'src')
# Unrelated tool runtimes on PATH may supply incompatible ICU/UCRT DLLs.
# Keep dependency discovery restricted to Windows and the application Python.
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;" + (Split-Path $python)

# Use a flat layout so config paths remain next to the executable.
# The tools can be installed separately with pip --target to preserve .venv.
$portableOptions = @()
if ($LightPortable) {
    $portableOptions = @('--runtime-hook', (Join-Path $PSScriptRoot 'scripts\pyinstaller_hooks\runtime_light_portable.py'))
}
& $python -m PyInstaller `
    @portableOptions `
    --onedir --contents-directory . --hide-console hide-early --noupx `
    --name CervicalIMULab `
    --paths "$PSScriptRoot\src" `
    --additional-hooks-dir "$PSScriptRoot\scripts\pyinstaller_hooks" `
    --distpath "$output\dist" --workpath "$output\build" --specpath $output `
    --add-data "$PSScriptRoot\config:config" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\resources\article:cervical_imu_lab/resources/article" `
    --add-data "$PSScriptRoot\docs\USER_GUIDE.md:." `
    --add-data "$PSScriptRoot\LICENSE:." `
    --add-data "$PSScriptRoot\NOTICE:." `
    --add-data "$PSScriptRoot\LICENSE_SCOPE.md:." `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\__init__.py:cervical_worker_source/cervical_imu_lab" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\__init__.py:cervical_worker_source/cervical_imu_lab/video" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\models.py:cervical_worker_source/cervical_imu_lab/video" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\processing_log.py:cervical_worker_source/cervical_imu_lab/video" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\backends\tapnext_cache.py:cervical_worker_source/cervical_imu_lab/video/backends" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\backends\__init__.py:cervical_worker_source/cervical_imu_lab/video/backends" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\backends\neural_protocol.py:cervical_worker_source/cervical_imu_lab/video/backends" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\backends\neural_worker.py:cervical_worker_source/cervical_imu_lab/video/backends" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\backends\tapnext_corrections.py:cervical_worker_source/cervical_imu_lab/video/backends" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\backends\tapir_online.py:cervical_worker_source/cervical_imu_lab/video/backends" `
    --add-data "$PSScriptRoot\src\cervical_imu_lab\video\backends\tapnext_original.py:cervical_worker_source/cervical_imu_lab/video/backends" `
    --collect-submodules cervical_imu_lab `
    --collect-all av --collect-all vqf --collect-data pyvista `
    --hidden-import pypdfium2 --collect-all pypdfium2_raw --collect-data pypdfium2 `
    --copy-metadata pypdf --copy-metadata pypdfium2 `
    --hidden-import matplotlib.backends.backend_pdf --hidden-import matplotlib.backends.backend_svg `
    --hidden-import vtkmodules.qt.QVTKRenderWindowInteractor `
    --exclude-module PyQt5 --exclude-module PyQt6 --exclude-module PySide2 `
    --exclude-module qtpy.QtDataVisualization --exclude-module qtpy.QtDatavisualization `
    --exclude-module PySide6.QtDataVisualization --exclude-module PySide6.QtVirtualKeyboard `
    --exclude-module tkinter --exclude-module torch --exclude-module torchvision --exclude-module tensorflow --exclude-module jax `
    --exclude-module cotracker --exclude-module spatracker --exclude-module spatracker_v2 `
    --exclude-module Cython --exclude-module cython --exclude-module pytest --exclude-module hypothesis --exclude-module wheel `
    "$PSScriptRoot\CervicalIMULab.py"
if ($LASTEXITCODE -ne 0) {
    throw "Windows bundle failed with exit code $LASTEXITCODE"
}
$bundleRoot = Join-Path $output 'dist\CervicalIMULab'
& $python "$PSScriptRoot\scripts\check_apache_payload.py" --bundle $bundleRoot --analysis "$output\build\CervicalIMULab\Analysis-00.toc"
if ($LASTEXITCODE -ne 0) { throw 'Known GPL-only Qt component entered the Apache bundle.' }
& $python $licenseCollector --output (Join-Path $bundleRoot 'licensing') --bundle-root $bundleRoot --probe-video
if ($LASTEXITCODE -ne 0) { throw 'Third-party evidence collection failed; do not distribute this build.' }
Write-Warning 'Licensing evidence collected; unresolved source and license review gates still block public release.'
Write-Host "Windows bundle created under $output\dist\CervicalIMULab"
