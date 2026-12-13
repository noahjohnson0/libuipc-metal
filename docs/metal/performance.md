# Performance records

## Workload and window

The workload is a cloth fold from the simulated
[b601-fold-cell](https://github.com/noahjohnson0/b601-fold-cell): a 3,721-vertex
strain-limiting cloth with discrete-shell bending, in frictional IPC contact with 13 boxes.
The boxes are a static bench, four gripper pads and eight arm links, and two simulated arms
drive the pads and links. It steps at 4 ms with Newton at 4–200 iterations, velocity
tolerance 0.01 m/s, PCG relative tolerance 10⁻³ and at most 8 line-search halvings. The
cloth mesh, parameters, box sizes and each box's pose after every step are in
[`records/fold-run/workload.json`](records/fold-run/workload.json) and
[`workload.npz`](records/fold-run/workload.npz).

The measurement window is steps 51–200, an early settling phase in which every step takes
5 Newton iterations. Its inputs are published as the release asset `workload-1` (52.9 MB,
6,030 files): for each step, the solver's start state, predictions and drive targets, and
the outputs the Metal backend produced for that step during the full run in
[`records/fold-run`](records/fold-run) (accepted pose, contact counts, incidence and
forces). [`scripts/metal/workload.json`](../../scripts/metal/workload.json) pins the
archive's SHA-256 and the tree hash that each record's `machine.txt` repeats, and
[`scripts/metal/fetch_workload.sh`](../../scripts/metal/fetch_workload.sh) downloads and
checks both. The replay checks that a build reproduces those outputs. It does not compare
with CUDA.

## How it is timed

[`tools/window.mm`](../../src/backends/metal/tools/window.mm) replays the window. For each
step it loads the step's inputs into N lanes, encodes the resident step, waits once, then
compares every lane's counts, pose, incidence and forces with the recorded outputs. It
stops at the first difference.

- **Advance time.** From encode to completion. It excludes input copies and verification.
- **Lane offsets.** At N > 1, lane k starts k·150/N steps later, so the lanes run
  different steps.
- **Builds.** [`scripts/metal/build_arm.sh`](../../scripts/metal/build_arm.sh) builds each
  build from this tree: build 6 is this tree's backend, and builds 1–5 apply a patch from
  [`scripts/metal/builds`](../../scripts/metal/builds) to it first.
- **Interleaving.** [`scripts/metal/time_window.sh`](../../scripts/metal/time_window.sh)
  takes a GPU lock, builds the requested builds and runs
  [`tools/window_ab.sh`](../../src/backends/metal/tools/window_ab.sh). Each build first
  replays the window on one lane. Then 5 rounds at N = 1, or 2 rounds at N = 64, each replay
  all 150 steps with every build, rotating the order by one build per round.
- **Rates.** Steps per second summed over lanes. A row gives the mean, with [min, max] over
  rounds.

## Results for this tree

Build 6, this tree's backend. Every lane of every pass reproduced the recorded outputs.

| Machine | N | Advance steps/s, mean [min, max] | Wall steps/s | PCG / step |
|---|---:|---|---:|---:|
| Mac Studio, M5 Max (40-core GPU), 128 GB, macOS 27.2 | 1 | **@S1_6@** | @S1_6W@ | @PCG@ |
| Mac Studio, M5 Max | 64 | **@S64_6@** | @S64_6W@ | @PCG@ |
| MacBook Pro 16-inch, M4 Pro (20-core GPU), 48 GB, macOS 26.7.3 | 1 | @P1_6@ | @P1_6W@ | @PCG@ |
| MacBook Pro 16-inch, M4 Pro | 64 | @P64_6@ | @P64_6W@ | @PCG@ |

Wall steps/s is the replay's wall time per step. It includes input copies and lane
verification. Neither column includes the Python host work that `world.advance()` adds:
reading the scene, the animator and `retrieve()`. This repository publishes no
`world.advance()` rate.

Both machines used Xcode 27.0 and Metal 32023.921. They build different shader bytes from
the same source, `uipc.metallib` @SHASH@ on the Mac Studio and @PHASH@ on the MacBook Pro
(each record's `machine.txt`), yet both reproduce the same recorded outputs on every lane.

No comparison with another GPU is published. A like-for-like comparison would time the same
steps on both backends, from inputs in this repository, inside the same boundary.

## Build history on the Mac Studio

The same rounds, with all six builds interleaved. Ratios are against the build before.

| Build | Change | N = 1 steps/s | | N = 64 steps/s | |
|---|---|---:|---:|---:|---:|
@HIST@

## Reproduce

On an otherwise idle Apple Silicon Mac with Xcode, after `mkdir -p ~/.cache`:

```bash
bash scripts/metal/fetch_workload.sh .scratch/workload
B="1-swept-trial-contacts 2-counting-sort-incidence 3-batched-restriction 4-galerkin-four-wide 5-hinge-16-lanes 6-galerkin-pipeline"
bash scripts/metal/time_window.sh .scratch/workload/frames .scratch/n1 1 5 $B
bash scripts/metal/time_window.sh .scratch/workload/frames .scratch/n64 64 2 $B
```

Each run writes the per-pass rows, `runs.log`, `load.txt`, reduced machine manifests and
`score.json`. Rescore a record with
`python3 src/backends/metal/tools/window_ab_score.py <dir> <out.json> <baseline-build>`.

## Records

| Directory | Contents |
|---|---|
| [`records/window/studio-m5-max`](records/window/studio-m5-max) | Builds 1–6 on a Mac Studio (M5 Max, 40-core GPU, 128 GB): `n1` (5 rounds) and `n64` (2 rounds). |
| [`records/window/macbook-pro-m4-pro`](records/window/macbook-pro-m4-pro) | Builds 5 and 6 on a MacBook Pro 16-inch (M4 Pro, 20-core GPU, 48 GB): `n1` and `n64`. |
| [`records/fold-run`](records/fold-run) | The workload's inputs and the full Metal and CUDA runs ([gates.md](gates.md#2-full-run-comparison-with-cuda-recorded)). |
| [`records/synthetic`](records/synthetic) | The gate on the synthetic scene. |

Each window record's `machine.txt` names the commit, the patch and its SHA-256, the shader
and tool hashes of every build, the frames tree hash, and the machine and toolchain.
