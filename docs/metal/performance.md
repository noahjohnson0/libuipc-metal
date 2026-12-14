# Performance

No throughput figures for the Metal backend and no comparison with another GPU are
published at this revision.

## Timing a scene

[`tools/window.mm`](../../src/backends/metal/tools/window.mm) replays exported steps on N
lanes. For each step it loads the step's start pose, predictions and drive targets, encodes
the resident step, waits once, then compares every lane's counts, pose, incidence and
forces with the exported outputs. Advance time runs from encode to completion and excludes
input copies and verification.
[`tools/window_ab.sh`](../../src/backends/metal/tools/window_ab.sh) interleaves two builds
under a GPU lock.

The replay tool times a scene from inputs exported by an engine run. To time the synthetic
scene, or any supported scene exported with `export_scene.install`:

```bash
.venv/bin/python scripts/metal/scene.py .scratch/run --export   # or any supported scene, with export_scene.install
bash src/backends/metal/tools/build_tools.sh . .scratch/tools
mkdir -p ~/.cache
export WINDOW_WAVES=$(.venv/bin/python scripts/metal/hashes.py --waves .scratch/run)
WINDOW_FIRST=1 WINDOW_COUNT=90 bash src/backends/metal/tools/window_ab.sh .scratch/ab \
  ~/.cache/gpu.lock .scratch/run/frames 64 2 .scratch/tools
```

`WINDOW_WAVES` sizes the replay's single submission per step to the scene's longest step.

[`records/synthetic`](records/synthetic) has the gate output of this tree on the synthetic
scene. [`records/README.md`](records/README.md) lists the other raw records in the tree.
