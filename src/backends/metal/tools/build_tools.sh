#!/bin/bash
# Build the Metal shader libraries and the standalone replay tools from a source
# tree, with the same shader list and flags as CMake, without a full package build.
#   build_tools.sh <source-root> <out-dir>
# Produces <out-dir>/{uipc.metallib,grid.metallib,window,cap_probe,build.txt}.
set -euo pipefail
src=$(cd "$1" && pwd)
out=$(mkdir -p "$2" && cd "$2" && pwd)
stage=$src/src/backends/metal
shaders=()
while read -r s; do shaders+=("$stage/$s"); done < <(
    sed -n '/^set(METAL_SHADER_SOURCES/,/)/p' "$stage/CMakeLists.txt" | grep -oE '[a-z_]+/[a-z_]+\.metal')
std_surface=${UIPC_SURFACE_METAL_STD:-metal3.2}
objects=()
for s in "${shaders[@]}"; do
    std=metal3.1; [[ ${s##*/} == resident_surface.metal ]] && std=$std_surface
    o="$out/$(basename "$s" .metal).air"
    xcrun -sdk macosx metal "-std=$std" -fno-fast-math -c "$s" -o "$o"
    objects+=("$o")
done
xcrun -sdk macosx metallib "${objects[@]}" -o "$out/uipc.metallib"
rm -f "${objects[@]}"
UIPC_SURFACE_METAL_STD=$std_surface bash "$stage/engine/batch/build_lib.sh" "$out/batch" "${shaders[@]}" >/dev/null
mv "$out/batch/grid.metallib" "$out/grid.metallib"
rm -rf "$out/batch"
cxx=(xcrun -sdk macosx clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation)
"${cxx[@]}" "$stage/tools/window.mm" "$stage"/engine/{resident_encoder,resident_step}.mm "$stage/engine/batch/encoder.mm" -o "$out/window"
"${cxx[@]}" "$stage/tools/cap_probe.mm" "$stage"/engine/{resident_encoder,resident_step}.mm -o "$out/cap_probe"
{
    git -C "$src" rev-parse HEAD 2>/dev/null || echo "not a git checkout"
    git -C "$src" status --short -- src/backends/metal 2>/dev/null || true
    xcrun metal --version | head -1; xcrun clang++ --version | head -1
    echo "shaders: resident_surface -std=$std_surface, others -std=metal3.1, -fno-fast-math; ${#shaders[@]} sources"
    echo "tools: ${cxx[*]}"
    (cd "$out" && shasum -a 256 uipc.metallib grid.metallib window cap_probe)
} > "$out/build.txt"
cat "$out/build.txt"
