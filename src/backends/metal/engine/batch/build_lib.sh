#!/bin/bash
# Build each registered kernel in its original translation unit and numerical mode.
set -euo pipefail
out=$1; shift
root=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
objects=()
for src in "$@"; do
 name=$(basename "$src" .metal)
 python3 "$root/generate.py" "$src" "$out/$name.metal"
 standard=metal3.1
    if [[ ${src##*/} == resident_surface.metal ]]; then standard=${UIPC_SURFACE_METAL_STD:-metal3.2}; fi
    xcrun -sdk macosx metal -std="$standard" -fno-fast-math -I "$(dirname "$src")" -c "$out/$name.metal" -o "$out/$name.air"
 objects+=("$out/$name.air")
done
for name in schedule product; do
 xcrun -sdk macosx metal -std=metal3.1 -fno-fast-math -c "$root/$name.metal" -o "$out/$name.air"
 objects+=("$out/$name.air")
done
xcrun -sdk macosx metallib "${objects[@]}" -o "$out/grid.metallib"

{
    echo "surface shader -std=${UIPC_SURFACE_METAL_STD:-metal3.2} -fno-fast-math"
    echo "other shaders -std=metal3.1 -fno-fast-math"
    shasum -a 256 "$out/grid.metallib"
} > "$out/grid-shader-flags.txt"
