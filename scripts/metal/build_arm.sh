#!/bin/bash
# Build the replay tools for one build of the Metal backend's performance history.
#   scripts/metal/build_arm.sh <build> <out-dir>
# <build> is "6-galerkin-pipeline" (this tree's backend, no patch) or the name of a patch in
# scripts/metal/builds/ without ".patch". A patch turns this tree's src/backends/metal into
# that earlier build. The sources are staged in a temporary copy; this tree is not changed.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
build=$1; out=$(mkdir -p "$2" && cd "$2" && pwd)
t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
mkdir -p "$t/src/backends"
cp -R "$root/src/backends/metal" "$t/src/backends/"
patch=none
if [[ $build != 6-galerkin-pipeline ]]; then
    patch=$root/scripts/metal/builds/$build.patch
    [[ -f $patch ]] || { echo "build_arm: no $patch" >&2; exit 2; }
    (cd "$t" && patch -s -p1 --no-backup-if-mismatch < "$patch")
fi
bash "$t/src/backends/metal/tools/build_tools.sh" "$t" "$out" > /dev/null
commit=$(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)
dirty=$(git -C "$root" status --porcelain -- src/backends/metal scripts/metal/builds 2>/dev/null | wc -l | tr -d ' ')
{
    echo "build: $build"
    echo "source: commit $commit, src/backends/metal ($dirty uncommitted changes there)"
    [[ $patch == none ]] || echo "patch: scripts/metal/builds/$build.patch sha256 $(shasum -a 256 "$patch" | cut -d' ' -f1)"
    sed 1d "$out/build.txt" | grep -v '^not a git checkout$'
} > "$out/build.tmp" && mv "$out/build.tmp" "$out/build.txt"
cat "$out/build.txt"
