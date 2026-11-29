[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$FFmpeg,
    [Parameter(Mandatory = $true)][string]$Build,
    [string]$CoreBuild = '',
    [string]$VisualStudio = 'C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
if ((Test-Path -LiteralPath $Build) -and -not $Resume) { throw 'Use a new output directory or explicitly resume this probe build.' }
$dev = Join-Path $VisualStudio 'Common7/Tools/VsDevCmd.bat'
$cmake = Join-Path $VisualStudio 'Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe'
$ninja = Join-Path $VisualStudio 'Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe'
$modulePath = (Join-Path $PSScriptRoot 'cmake').Replace('\', '/')
$Source = [System.IO.Path]::GetFullPath($Source).Replace('\', '/')
$FFmpeg = [System.IO.Path]::GetFullPath($FFmpeg).Replace('\', '/')
$Build = [System.IO.Path]::GetFullPath($Build).Replace('\', '/')
$core = if ($CoreBuild) { [System.IO.Path]::GetFullPath($CoreBuild).Replace('\', '/') } else { "$Build/core" }
$options = '-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DBUILD_LIST=core,imgproc,imgcodecs,videoio -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF -DCPU_DISPATCH= -DWITH_IPP=OFF -DWITH_ADE=OFF -DWITH_LAPACK=OFF -DWITH_OPENCL=OFF -DWITH_DIRECTX=OFF -DWITH_WIN32UI=OFF -DWITH_EIGEN=OFF -DWITH_JPEG=OFF -DWITH_WEBP=OFF -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF -DWITH_OPENEXR=OFF -DWITH_PNG=OFF -DWITH_TIFF=OFF -DWITH_AVIF=OFF -DWITH_JPEGXL=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_DSHOW=OFF -DWITH_MSMF=OFF -DWITH_1394=OFF -DWITH_PROTOBUF=OFF -DWITH_ITT=OFF -DCV_TRACE=OFF -DOPENCV_DOWNLOAD_PATH=unused-offline-cache'
$common = "-G Ninja -DCMAKE_MAKE_PROGRAM=`"$ninja`""
$options += ' -DBUILD_WITH_STATIC_CRT=OFF -DWITH_VTK=OFF -DWITH_QT=OFF -DWITH_TBB=OFF -DWITH_OPENVINO=OFF -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DCMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY=OFF'
$pluginOptions = '-DCMAKE_BUILD_TYPE=Release -DBUILD_WITH_STATIC_CRT=OFF -DCMAKE_CXX_FLAGS_RELEASE="/MD /O2 /Ob2 /DNDEBUG" -DOPENCV_FFMPEG_USE_FIND_PACKAGE=FFMPEG -DOPENCV_FFMPEG_SKIP_DOWNLOAD=ON -DOPENCV_FFMPEG_ENABLE_LIBAVDEVICE=OFF -DOPENCV_PLUGIN_OUTPUT_NAME_FULL=opencv_videoio_ffmpeg4140_64'
$command = "call `"$dev`" -arch=x64 -host_arch=x64 && `"$cmake`" -S `"$Source`" -B `"$core`" $common $options && `"$cmake`" --build `"$core`" --target opencv_videoio --parallel 4 && `"$cmake`" -S `"$Source/modules/videoio/misc/plugin_ffmpeg`" -B `"$Build/plugin`" $common $pluginOptions -DOpenCV_DIR=`"$core`" -DCMAKE_MODULE_PATH=`"$modulePath`" -DIMULYZER_FFMPEG_PREFIX=`"$FFmpeg`" && `"$cmake`" --build `"$Build/plugin`" --parallel 4"
& $env:ComSpec /d /c $command
if ($LASTEXITCODE -ne 0) { throw "OpenCV relink probe build failed: $LASTEXITCODE" }
