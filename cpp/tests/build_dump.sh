#!/usr/bin/env bash
# Builds a tree's core into <tree>/cpp/build-parity, then dfine_seg_dump against it.
#   cpp/tests/build_dump.sh [TREE] [BUILD_DIR]    (defaults: this checkout, TREE/cpp/build-parity)
# CUDA_ARCH=87 (say) sets the GPU arch, else the tree's CMake picks it (this branch: the build
# machine's GPU; main: 120). nvcc is taken from PATH, else /usr/local/cuda*/bin.
# A tree without dfine_seg.h is main's API from before the rename (dfine.h, libdfine): then
# dfine_seg_dump is built with -DDFINE_SEG_OLD_API.
set -euo pipefail
unset CDPATH  # else a relative cd prints its path into $here
here=$(cd "$(dirname "$0")" && pwd)
tree=$(cd "${1:-$here/../..}" && pwd)
build=${2:-$tree/cpp/build-parity}
if ! command -v nvcc >/dev/null; then
  nvcc=$(ls -d /usr/local/cuda*/bin/nvcc 2>/dev/null | sort -V | tail -1)
  [ -n "$nvcc" ] && export PATH=$(dirname "$nvcc"):$PATH
fi
if [ -f "$tree/cpp/include/dfine_seg.h" ]; then lib=dfine_seg api=(); video=DFINE_SEG_BUILD_VIDEO
else lib=dfine api=(-DDFINE_SEG_OLD_API); video=DFINE_BUILD_VIDEO; fi
arch=(); [ -n "${CUDA_ARCH:-}" ] && arch=(-DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
cmake -S "$tree/cpp" -B "$build" -DCMAKE_BUILD_TYPE=Release -D$video=OFF \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" "${arch[@]}" \
  >/dev/null
cmake --build "$build" -j --target $lib
# the CUDA toolkit the core was configured with
cuda=$(dirname "$(dirname "$(sed -n 's/^CMAKE_CUDA_COMPILER:[A-Z]*=//p' "$build/CMakeCache.txt")")")
g++ -std=c++17 -O2 -Wall -Wextra "${api[@]}" -I"$tree/cpp/include" -I"$cuda/include" \
  "$here/dfine_seg_dump.cpp" -o "$build/dfine_seg_dump" \
  -L"$build" -l$lib -L"$cuda/lib64" -lcudart -Wl,-rpath,"$build:$cuda/lib64"
echo "$build/dfine_seg_dump${api:+ (old API)}"
