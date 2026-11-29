[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$PythonExe,
    [Parameter(Mandatory = $true)][string]$Build,
    [string]$VisualStudio = 'C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
if ((Test-Path -LiteralPath $Build) -and -not $Resume) {
    throw 'Use a new isolated candidate directory, or explicitly resume the same build.'
}
$Source = [System.IO.Path]::GetFullPath($Source).Replace('\', '/')
$PythonExe = (Resolve-Path -LiteralPath $PythonExe).Path.Replace('\', '/')
$Build = [System.IO.Path]::GetFullPath($Build).Replace('\', '/')
$pythonInfo = & $PythonExe -c 'import json,sys,numpy; print(json.dumps({"base":sys.base_prefix,"numpy":numpy.get_include()}))' | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect the isolated Python build environment.' }
$base = $pythonInfo.base.Replace('\', '/')
$numpyInclude = $pythonInfo.numpy.Replace('\', '/')
$dev = Join-Path $VisualStudio 'Common7/Tools/VsDevCmd.bat'
$cmake = Join-Path $VisualStudio 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
$ninja = Join-Path $VisualStudio 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
# Preserve the release's full OpenCV module set and its ordinary codecs/backends.
# Do not install into site-packages. Downloads are version/hash pinned upstream
# by the exact source tree; its cache must be inventoried before distribution.
$options = '-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_WITH_STATIC_CRT=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_opencv_java=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=ON -DWITH_IPP=OFF -DWITH_VTK=OFF -DWITH_QT=OFF -DWITH_LAPACK=OFF -DWITH_EIGEN=OFF -DWITH_OPENVINO=OFF -DWITH_TBB=OFF -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF'
$options += " -DPYTHON3_EXECUTABLE=`"$PythonExe`" -DPYTHON_DEFAULT_EXECUTABLE=`"$PythonExe`" -DPYTHON3_INCLUDE_DIR=`"$base/include`" -DPYTHON3_LIBRARY=`"$base/libs/python312.lib`" -DPYTHON3_NUMPY_INCLUDE_DIRS=`"$numpyInclude`" -DOPENCV_DOWNLOAD_PATH=`"$Build/download-cache`""
$options += ' -DOPENCV_FORCE_3RDPARTY_BUILD=ON -DOPENCV_SKIP_OPENEXR_FIND_PACKAGE=ON'
$command = "call `"$dev`" -arch=x64 -host_arch=x64 && `"$cmake`" -S `"$Source`" -B `"$Build`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$ninja`" $options && `"$cmake`" --build `"$Build`" --target opencv_python3 --parallel 4"
& $env:ComSpec /d /c $command
if ($LASTEXITCODE -ne 0) { throw "IPP-free OpenCV candidate build failed: $LASTEXITCODE" }
