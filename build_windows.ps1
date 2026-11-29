[CmdletBinding()]
param(
    [string]$NuitkaCacheDir = '',
    [string]$OutputDir = '',
    [string]$PythonExe = '',
    [switch]$AllowDevelopmentEnvironment
)

$ErrorActionPreference = 'Stop'
$python = if ($PythonExe) { [System.IO.Path]::GetFullPath($PythonExe) } else { Join-Path $PSScriptRoot '.venv\Scripts\python.exe' }
if (-not (Test-Path -LiteralPath $python)) {
    throw "Virtual environment is missing. Run install.ps1 first."
}
$licenseCollector = Join-Path $PSScriptRoot 'scripts\collect_third_party.py'
if (-not $AllowDevelopmentEnvironment) {
    & $python $licenseCollector --check-environment
    if ($LASTEXITCODE -ne 0) { throw 'Use an isolated build venv, or explicitly allow a local development audit build.' }
    & $python $licenseCollector --check-video-runtime
    if ($LASTEXITCODE -ne 0) { throw 'Resolve the FFmpeg runtime licensing conflict before packaging.' }
} else {
    Write-Warning 'Development audit build only. Not cleared for distribution.'
}

# Do not compile src\cervical_imu_lab\__main__.py as a script. Its directory
# would become a top-level import location, making cervical_imu_lab\io visible
# as stdlib-shadowing module "io" during CPython startup. The root launcher
# preserves the package namespace.
$entry = Join-Path $PSScriptRoot 'CervicalIMULab.py'
$output = if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    Join-Path $PSScriptRoot 'dist'
} else {
    [System.IO.Path]::GetFullPath($OutputDir)
}
$env:PYTHONPATH = Join-Path $PSScriptRoot 'src'

# Microsoft Store Python virtualizes profile cache paths below a very long
# AppX path. MinGW then fails to resolve its own Windows SDK headers even
# though they exist. Default to a short path on the workspace drive; callers
# can override it with -NuitkaCacheDir when that drive root is not writable.
if ([string]::IsNullOrWhiteSpace($NuitkaCacheDir)) {
    $workspaceDrive = [System.IO.Path]::GetPathRoot($PSScriptRoot)
    $NuitkaCacheDir = Join-Path $workspaceDrive 'NuitkaCache'
}
$env:NUITKA_CACHE_DIR = $NuitkaCacheDir
Write-Host "Nuitka cache: $NuitkaCacheDir"

# PyAV's Cython modules import these extensions dynamically; Nuitka's static
# import scan misses them, and copying PYDs after linking does not register them.
& $python -m nuitka `
    --standalone `
    --assume-yes-for-downloads `
    --enable-plugin=pyside6 `
    --include-package=cervical_imu_lab `
    --include-package=pyqtgraph `
    --include-package=matplotlib `
    --include-package=cv2 `
    --include-module=av.utils `
    --include-module=av.sidedata.encparams `
    --include-package=pyvista `
    --include-package=pyvistaqt `
    --include-package=qtpy `
    --nofollow-import-to=qtpy.QtDataVisualization,qtpy.QtDatavisualization,PySide6.QtDataVisualization,PySide6.QtVirtualKeyboard `
    --noinclude-dlls=**/qtvirtualkeyboardplugin.dll `
    --noinclude-dlls=**/Qt6VirtualKeyboard.dll `
    --noinclude-dlls=**/Qt6DataVisualization.dll `
    --include-package=vtk `
    --nofollow-import-to=Cython,cython,pytest,hypothesis,wheel `
    --nofollow-import-to=torch,tensorflow,jax,cotracker,spatracker,spatracker_v2 `
    --include-data-dir="$PSScriptRoot\config=config" `
    --windows-console-mode=disable `
    --output-filename=CervicalIMULab.exe `
    --output-dir=$output `
    $entry

if ($LASTEXITCODE -ne 0) {
    throw "Windows package build failed with exit code $LASTEXITCODE"
}

$guideSource = Join-Path $PSScriptRoot 'docs\USER_GUIDE.md'
$guideDestination = Join-Path $output 'CervicalIMULab.dist\USER_GUIDE.md'
Copy-Item -LiteralPath $guideSource -Destination $guideDestination -Force
$bundleRoot = Join-Path $output 'CervicalIMULab.dist'
foreach ($name in @('LICENSE', 'NOTICE', 'LICENSE_SCOPE.md')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination (Join-Path $bundleRoot $name)
}
& $python "$PSScriptRoot\scripts\check_apache_payload.py" --bundle $bundleRoot
if ($LASTEXITCODE -ne 0) { throw 'Known GPL-only Qt component entered the Apache bundle.' }
& $python $licenseCollector --output (Join-Path $bundleRoot 'licensing') --bundle-root $bundleRoot --probe-video
if ($LASTEXITCODE -ne 0) { throw 'Third-party evidence collection failed; do not distribute this build.' }
Write-Warning 'Licensing evidence collected; unresolved source and license review gates still block public release.'

Write-Host "Windows one-folder package created under $output"
