#!/bin/bash
# Fetch and verify the published inputs of the 150-step cloth window (steps 51-200).
#   scripts/metal/fetch_workload.sh <dest-dir>
# Downloads the release asset named in scripts/metal/workload.json, checks its SHA-256,
# unpacks it into <dest-dir>/frames and checks the frames tree hash that window_ab.sh records.
# A local copy of the archive can be given with WORKLOAD_ARCHIVE=<path>.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dest=$(mkdir -p "$1" && cd "$1" && pwd)
field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$here/workload.json" "$1"; }
archive=${WORKLOAD_ARCHIVE:-$dest/$(basename "$(field url)")}
if [[ ! -f $archive ]]; then
    curl -fL --retry 3 -o "$archive.part" "$(field url)" && mv "$archive.part" "$archive"
fi
got=$(shasum -a 256 "$archive" | cut -d' ' -f1)
[[ $got == "$(field sha256)" ]] || { echo "fetch_workload: archive sha256 $got, expected $(field sha256)" >&2; exit 1; }
rm -rf "$dest/frames" && mkdir -p "$dest/frames"
tar -xJf "$archive" -C "$dest/frames"
tree=$(cd "$dest/frames" && find . -type f | sort | xargs shasum -a 256 | shasum -a 256 | cut -d' ' -f1)
[[ $tree == "$(field tree_sha256)" ]] || { echo "fetch_workload: frames tree $tree, expected $(field tree_sha256)" >&2; exit 1; }
echo "frames verified: $dest/frames ($(find "$dest/frames" -name 'tick-*' -maxdepth 1 | wc -l | tr -d ' ') steps, tree $tree)"
