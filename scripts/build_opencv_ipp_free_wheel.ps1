[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$PythonExe,
    [Parameter(Mandatory = $true)][string]$Output,
    [string]$VisualStudio = 'C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools'
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Output) { throw 'Use a new wheel output directory.' }
$Source = (Resolve-Path -LiteralPath $Source).Path
$PythonExe = (Resolve-Path -LiteralPath $PythonExe).Path
$Output = [System.IO.Path]::GetFullPath($Output)
$dev = Join-Path $VisualStudio 'Common7/Tools/VsDevCmd.bat'
$cmakeBin = Join-Path $VisualStudio 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin'
$env:PATH = "$cmakeBin;$env:PATH"
$env:CMAKE_GENERATOR = 'Visual Studio 17 2022'
$env:CMAKE_BUILD_PARALLEL_LEVEL = '4'
$env:CMAKE_ARGS = '-DWITH_IPP=OFF -DBUILD_WITH_STATIC_CRT=OFF -DOPENCV_FORCE_3RDPARTY_BUILD=ON -DOPENCV_SKIP_OPENEXR_FIND_PACKAGE=ON -DWITH_VTK=OFF -DWITH_QT=OFF -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF -DWITH_OPENVINO=OFF -DWITH_TBB=OFF -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF -DPYTHON3_LIMITED_API=ON'
# Apply cmake/opencv-ipp-free-wheel-version.patch to this disposable source first.
# Build tools are isolated; do not install the result into the research environment.
$command = "call `"$dev`" -arch=x64 -host_arch=x64 && cd /d `"$Source`" && `"$PythonExe`" setup.py bdist_wheel --dist-dir `"$Output`""
& $env:ComSpec /d /c $command
if ($LASTEXITCODE -ne 0) { throw "IPP-free wheel build failed: $LASTEXITCODE" }
