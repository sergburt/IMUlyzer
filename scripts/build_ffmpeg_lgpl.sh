#!/usr/bin/env bash
# Run under Git Bash/MSYS with a pinned MinGW toolchain on PATH.
# Source must be an unmodified, verified FFmpeg source archive.
set -euo pipefail
source_dir="$1"
prefix="$2"
jobs="${3:-4}"
make_command="${MAKE:-make}"
mkdir -p "$prefix"
cd "$source_dir"
./configure \
  --prefix="$prefix" --target-os=mingw32 --arch=x86_64 \
  --cc=gcc --cxx=g++ --enable-shared --disable-static \
  --disable-autodetect --disable-gpl --disable-nonfree --disable-version3 \
  --disable-programs --disable-doc --disable-debug --disable-network \
  --disable-encoders --disable-muxers --disable-devices \
  --extra-ldflags=-static-libgcc
# Use MSYS GNU make, not mingw32-make: long codec object lists are otherwise
# truncated by Windows command-line handling at the DLL export/link step.
"$make_command" -j"$jobs"
"$make_command" install
# FFmpeg installs MSVC import libraries beside DLLs; PyAV expects them in lib/.
cp "$prefix"/bin/*.lib "$prefix/lib/"
