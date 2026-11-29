[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$QtSdk,
    [Parameter(Mandatory = $true)][string]$Build,
    [string]$VisualStudio = 'C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools'
)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $Build) { throw 'Use a new build directory; preserve previous evidence.' }
$dev = Join-Path $VisualStudio 'Common7/Tools/VsDevCmd.bat'
$cmake = Join-Path $VisualStudio 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
$ninja = Join-Path $VisualStudio 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
# The upstream source contains the separately recorded marker-only patch.
# Invoke one compiler shell; no installation, deletion or app replacement occurs.
$command = "call `"$dev`" -arch=x64 -host_arch=x64 && `"$cmake`" -S `"$Source`" -B `"$Build`" -G Ninja -DCMAKE_MAKE_PROGRAM=`"$ninja`" -DCMAKE_PREFIX_PATH=`"$QtSdk`" -DCMAKE_BUILD_TYPE=Release -DQT_BUILD_TESTS=OFF -DQT_BUILD_EXAMPLES=OFF -DQT_BUILD_EXAMPLES_BY_DEFAULT=OFF && `"$cmake`" --build `"$Build`" --target Svg --parallel 4"
& $env:ComSpec /d /c $command
if ($LASTEXITCODE -ne 0) { throw "QtSvg replacement build failed: $LASTEXITCODE" }
