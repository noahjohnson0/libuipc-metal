#!/bin/bash
# Time the published 150-step cloth window on this Mac and write a record for docs/metal/records.
#   scripts/metal/time_window.sh <frames> <out> <lanes> <rounds> <build>...
# <frames> comes from fetch_workload.sh. Each <build> is a name accepted by build_arm.sh; the
# first is the score baseline. Builds are interleaved within rounds by window_ab.sh, which
# holds GPU_LOCK (default ~/.cache/gpu.lock) for the whole run and stops on any lane whose
# outputs differ from the recorded ones. The record keeps the per-step rows, run log, load
# samples, reduced machine manifests and score.json. The lock also covers the builds, so
# their CPU load does not overlap another job's timing.
set -euo pipefail
lock=${GPU_LOCK:-$HOME/.cache/gpu.lock}
if [[ ${1:-} != locked ]]; then mkdir -p "$(dirname "$lock")"; exec flock "$lock" bash "$0" locked "$@"; fi
shift
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd)
frames=$(cd "$1" && pwd); out=$2; lanes=$3; rounds=$4; shift 4
[[ ! -e $out ]] || { echo "time_window: $out exists" >&2; exit 2; }
arms=$(mktemp -d); trap 'rm -rf "$arms"' EXIT
for b in "$@"; do bash "$here/build_arm.sh" "$b" "$arms/$b" > /dev/null; done
args=(); for b in "$@"; do args+=("$arms/$b"); done
bash "$root/src/backends/metal/tools/window_ab.sh" locked "$out" "$lock" "$frames" "$lanes" "$rounds" "${args[@]}"
python3 "$here/reduce_record.py" "$out"
python3 "$root/src/backends/metal/tools/window_ab_score.py" "$out" "$out/score.json" "$1"
