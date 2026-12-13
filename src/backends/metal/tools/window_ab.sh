#!/bin/bash
# Interleaved window A/B on one machine under its GPU lock, with a host manifest.
#   window_ab.sh <out> <lock-file> <frames> <lanes> <rounds> <arm-build-dir>...
# Each arm dir comes from build_tools.sh (uipc.metallib, grid.metallib, window,
# build.txt). WINDOW_FIRST and WINDOW_COUNT select the frames (default 51 and 150).
# Every arm first replays the window on one lane (the single-scene encoder), then
# the timed rounds run each arm on <lanes> lanes, rotating the order by one arm
# per round. window verifies every lane's counts, pose,
# incidence and forces against the frames' expected outputs, and stops the
# script on any mismatch.
set -euo pipefail
if [[ ${1:-} != locked ]]; then exec flock "$2" bash "$0" locked "$@"; fi
shift
out=$1; lock=$2; frames=$3; lanes=$4; rounds=$5; shift 5
arms=("$@"); n=${#arms[@]}; first=${WINDOW_FIRST:-51}; count=${WINDOW_COUNT:-150}
mkdir "$out"
manifest() {
    date -u; sw_vers; uname -mrs; xcodebuild -version; xcrun metal --version | head -1
    sysctl hw.model hw.memsize machdep.cpu.brand_string vm.loadavg
    pmset -g therm; pmset -g; system_profiler SPDisplaysDataType SPPowerDataType 2>/dev/null | head -60
    ps -Ao pcpu,pmem,comm -r | head -15 || true
    env | grep -E '^UIPC_' || true
}
{
    manifest
    echo "lock=$lock frames=$frames lanes=$lanes rounds=$rounds first=$first count=$count"
    echo "frames tree sha256: $(cd "$frames" && find . -type f | sort | xargs shasum -a 256 | shasum -a 256)"
    shasum -a 256 "$0"
    for a in "${arms[@]}"; do echo "== $(basename "$a")"; cat "$a/build.txt"; done
} > "$out/host.txt"
log() { echo "$(date -u +%FT%TZ) $*" >> "$out/runs.log"; }
run() {  # arm lanes file
    { date -u; uptime; pmset -g therm | tail -n +2; } >> "$out/load.txt"
    log "$(basename "$1") lanes $2 start"
    "$1/window" "$frames" "$1/uipc.metallib" "$1/grid.metallib" "$2" "$first" "$count" > "$3"
    log "$(basename "$1") lanes $2 done"
}
for a in "${arms[@]}"; do run "$a" 1 "$out/gate1-$(basename "$a").jsonl"; done
for ((r = 0; r < rounds; r++)); do
    for ((k = 0; k < n; k++)); do
        a=${arms[$(((k + r) % n))]}
        run "$a" "$lanes" "$out/r$r-$(basename "$a").jsonl"
    done
done
manifest > "$out/host-end.txt"
log finished
