#!/bin/bash
# Byte-exact gate for the Metal backend on the synthetic cloth scene (scene.py).
#   scripts/metal/gate.sh <cmake-build-dir> <out-dir> [python]
# <cmake-build-dir> holds a configured and built `pyuipc` target (docs/metal/README.md).
# Set GPU_LOCK=<file> to hold that flock for the whole gate (one lock, never nested).
#
# 1. engine     Run scene.py through Engine("metal") with frame export.
# 2. expected   Every tick's public outputs and exported step outputs must hash to
#               scripts/metal/expected.json (RECORD=1 writes that file instead).
# 3. batch      Replay every frame on 1 lane and on 64 lanes of the batched encoder;
#               each lane must reproduce the engine's counts, pose, incidence and
#               forces byte for byte.
# 4. overflow   Rerun the engine from small candidate lists (128 entries) so lists
#               overflow, regrow and repeat their tick (at least one regrowth); every
#               tick's public outputs must equal the run of step 1. cap_probe must refuse
#               a truncated list at the busiest tick.
set -euo pipefail
if [[ -n ${GPU_LOCK:-} && ${GATE_LOCKED:-} != 1 ]]; then
    GATE_LOCKED=1 exec flock "$GPU_LOCK" bash "$0" "$@"
fi
build=$(cd "$1" && pwd); out=$2; py=${3:-python3}
root=$(cd "$(dirname "$0")/../.." && pwd)
here=$root/scripts/metal
[[ ! -e $out || -z $(ls -A "$out") ]] || { echo "gate: $out must be new or empty" >&2; exit 2; }
mkdir -p "$out"; out=$(cd "$out" && pwd)
export PYTHONPATH="$build/python/src${PYTHONPATH:+:$PYTHONPATH}"
log() { echo "[gate $(date -u +%H:%M:%S)] $*"; }

log "host: $(sw_vers -productVersion) $(sysctl -n machdep.cpu.brand_string), $(xcrun metal --version 2>&1 | head -1)"
log "source: $(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)"
"$py" -c 'import numpy, scipy, sys; print("[gate] python", sys.version.split()[0], "numpy", numpy.__version__, "scipy", scipy.__version__)'

log "1. engine run with frame export"
"$py" "$here/scene.py" "$out/engine" --export > "$out/engine.log"
ticks=$(wc -l < "$out/engine/ticks.jsonl" | tr -d ' ')

log "2. hashes against scripts/metal/expected.json"
"$py" "$here/hashes.py" "$out/engine" > "$out/hashes.json"
if [[ ${RECORD:-} == 1 ]]; then
    cp "$out/hashes.json" "$here/expected.json"
    log "recorded scripts/metal/expected.json"
else
    "$py" "$here/hashes.py" --compare "$here/expected.json" "$out/hashes.json"
fi

log "3. batch replay of $ticks frames on 1 and 64 lanes"
bash "$root/src/backends/metal/tools/build_tools.sh" "$root" "$out/tools" > "$out/tools.log" 2>&1
export WINDOW_WAVES=$("$py" "$here/hashes.py" --waves "$out/engine")
for lanes in 1 64; do
    "$out/tools/window" "$out/engine/frames" "$out/tools/uipc.metallib" "$out/tools/grid.metallib" \
        "$lanes" 1 "$ticks" > "$out/window-$lanes.jsonl"
    log "   $lanes lanes: $(grep -c '"warmup":false' "$out/window-$lanes.jsonl") passes, every lane verified"
done

log "4. overflow regrowth and refusal"
UIPC_METAL_ACTIVE_CAPACITY=128 UIPC_METAL_SWEPT_CAPACITY=128 \
    "$py" "$here/scene.py" "$out/regrow" > "$out/regrow.log"
"$py" "$here/hashes.py" --same-public "$out/engine" "$out/regrow"
busy=$("$py" "$here/hashes.py" --busiest "$out/engine")
for caps in "" "128 524288" "32768 128"; do
    "$out/tools/cap_probe" "$out/engine/frames/tick-$busy" "$out/tools/uipc.metallib" $caps >> "$out/overflow.jsonl"
done
"$py" "$here/hashes.py" --overflow "$out/overflow.jsonl"
log "PASS ($ticks ticks)"
