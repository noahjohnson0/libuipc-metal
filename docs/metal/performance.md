# Performance records

## Workload and window

Every figure here uses one private cloth workload: a 3,721-vertex strain-limiting cloth
with discrete-shell bending, in frictional IPC contact with 13 fixed or driven boxes. It
steps at 4 ms with Newton at 4–200 iterations, velocity tolerance 0.01, PCG relative
tolerance 10⁻³ and at most 8 line-search halvings, identical on both backends. The
measurement window is steps 51–200, an early settling phase. Every step in it takes 5
Newton iterations on both backends.

## How each side was timed

**Metal.** [`tools/window.mm`](../../src/backends/metal/tools/window.mm) replays the
window from inputs exported by a full Metal run of the workload. For each step it loads the
step's start pose, predictions and drive targets into N lanes. It encodes the resident
step, waits once, then compares every lane's counts, pose, incidence and forces with the
exported outputs.

- **Advance time.** From encode to completion. It excludes input copies and verification.
- **Lane offsets.** At N > 1, lane k starts k·150/N steps later, so the lanes run
  different steps.
- **Interleaving.** [`tools/window_ab.sh`](../../src/backends/metal/tools/window_ab.sh)
  interleaves two builds, the previous build and the new one, under a GPU lock. It runs
  5 rounds at N = 1 and 2 rounds at N = 64. Each round replays all 150 steps.
- **Rates.** A row gives the mean, with [min, max] over rounds.

**RTX 4090.** The stock PyPI `pyuipc` 0.0.30 wheel ran the same workload live on Ubuntu
24.04. That wheel is upstream tag `v0.0.30`, the commit this fork starts from. The card
had driver 595.91.07 and a 380 W power limit (peak draw in these runs was 211 W), on PCIe
4.0 x16, with a Ryzen 9 9950X host. [`records/rtx4090/host.txt`](records/rtx4090/host.txt)
has the host details.

- **Advance time.** Wall timestamps around every `world.advance()`.
- **N > 1.** Under MPS, N processes ran the workload concurrently. Throughput counts
  steps completed in the window where all processes were inside steps 51–200, divided by
  the time during which at least one process was inside `advance()` (the "advance union").
- **Whole-step rate.** It also includes each process's host-side per-step work and
  contact-force readback. The Metal replay does not run that host code.

## Results

Engine build for the Mac rows: this repository's backend sources, whose newest change
pipelines the masked Galerkin loads (arm `pipe`). Built from this repository, the shader
libraries match the timed arm byte for byte on each machine:

| Machine | `uipc.metallib` | `grid.metallib` | Record |
|---|---|---|---|
| Mac Studio, macOS 27.2 | `9347d070…` | `4e911484…` | [`synthetic/build.txt`](records/synthetic/build.txt) (fresh clone) |
| MacBook Pro M4 Pro, macOS 26.7.3 | `fc8344f1…` | `0b9e3d43…` | [`synthetic/build-m4-pro.txt`](records/synthetic/build-m4-pro.txt) |

Both used Xcode 27.0 and Metal 32023.921. The bytes differ between the two machines but
not between builds on one machine. Every run replayed the same recorded steps, with the
same tree hash in `machine.txt`, and every lane of every pass matched the recorded outputs
on both machines.

| Machine | N | Advance steps/s, mean [min, max] | Wall steps/s (see note) | PCG / step |
|---|---:|---|---:|---:|
| Mac Studio, M5 Max (40-core GPU), 128 GB, macOS 27.2 | 1 | **25.504** [25.490, 25.513] | 25.416 | 61.84 |
| Mac Studio, M5 Max | 64 | **79.704** [79.703, 79.705] | 79.091 | 61.84 |
| MacBook Pro 16-inch, M4 Pro (20-core GPU), 48 GB, macOS 26.7.3 | 1 | 16.981 [16.968, 16.989] | 16.922 | 61.84 |
| MacBook Pro 16-inch, M4 Pro | 64 | 33.876 [33.870, 33.882] | 33.741 | 61.84 |
| RTX 4090, 1 process, no MPS (3 runs) | 1 | **56.15** [56.10, 56.20] | 32.44 | 71.68 |
| RTX 4090, 8 processes, MPS (2 runs) | 8 | 147.9 [147.8, 148.0] | 117.8 | 71.62 |
| RTX 4090, 15 processes, MPS (3 runs) | 15 | **159.2** [159.0, 159.3] | 135.0 | 71.55 |

Wall steps/s measures different things on the two sides. For the Macs it is the replay's
wall time per step, including input copies and lane verification. For the 4090 it is the
whole step: `world.advance()` plus the host's per-step work and readback.

Ratios, Mac Studio over 4090:

- At one scene, advance-only: 25.504 / 56.15 = **0.45×**.
- Each at its largest batch, advance-only: Mac Studio N = 64 at 79.70 against the 4090's
  N = 15 at 159.2 = **0.50×**.
- The same Mac Studio rate against the 4090's whole-step rate at N = 15 (135.0): 0.59×.

Sixteen processes do not fit on the 24 GB card. Each process holds 1,562 MiB. In the
16-process probe, every process failed, 11 of them with a CUDA illegal-address error, at
a 24,026 MiB peak.

## What differs between the two sides

1. **State and work.** The 4090 advances its own CUDA trajectory. The Macs replay the
   Metal trajectory over the same steps. Newton iterations match (5 per step), but PCG
   does not: 71.7 against 61.8 iterations per step. In the private development records,
   at step 51, Metal's PCG took CUDA's 73 iterations on the recorded CUDA systems and 63
   on its own. The gap traces to the right-hand sides of late Newton solves.
2. **Batching.** The 4090 runs separate processes. libuipc's CUDA backend has no batched
   multi-scene API. The Macs run lanes of one batched grid.
3. **Host work.** Only the 4090's whole-step rate includes host-side per-step work and readback.
   Compare advance rates with advance rates.
4. **Precision.** CUDA uses FP64. Metal uses float-float and FP32. Their results are not
   bitwise equal (see the [status](README.md#status)).
5. **Energy.** Energy was not metered for the current build, so no energy figures are
   given here.

## Build history on the Mac Studio

Earlier Mac Studio A/Bs, interleaved in the same way, show how the single-scene rate
developed. Each row comes from the A/B that introduced that build. Each build left the
outputs byte-identical.

| Build | Change | N = 1 steps/s | N = 64 steps/s |
|---|---|---:|---:|
| `ef8e8028` | Baseline for this series | 6.857 | 63.243 |
| `f818d8cc` | Counting-sort incidence lists | 18.241 | 73.139 |
| `de04a411` | Batched restriction gathers | 22.622 | 74.190 |
| `c279b080`, `d4d04a5d` | Four-wide masked Galerkin loads | 23.111 | 74.545 |
| `ae6515fb` | 16 lanes per bending hinge | 23.945 | 79.729 |
| `f9563b29`, this tree | Pipelined masked Galerkin loads | **25.504** | **79.704** |

The hashes name commits in the private development history. The `machine.txt` files map
them to shader-library hashes.

## Records

| Directory | Contents |
|---|---|
| [`records/studio-m5-max/n1`, `n64`](records/studio-m5-max) | Current A/B, `coop` (previous build) against `pipe` (this tree). Raw per-pass rows (`*.jsonl`), `runs.log`, `machine.txt`, `score.json`. |
| [`records/studio-m5-max/coop-*`, `history-*`](records/studio-m5-max) | Earlier A/Bs for the build history: `d4` against `coop`, and four arms from `ef8e8028`. |
| [`records/macbook-pro-m4-pro/n1`, `n64`](records/macbook-pro-m4-pro) | The current A/B on the M4 Pro, `ae` (previous build, the same shader bytes as `coop-*`'s `coop`) against `pipe`. |
| [`records/macbook-pro-m4-pro/coop-*`](records/macbook-pro-m4-pro) | The earlier `d4`/`coop` A/B on the M4 Pro. |
| [`records/rtx4090`](records/rtx4090) | Host details (`host.txt`), per-process step and advance timestamps, solver counts, nvidia-smi samples at 100 ms, per-process GPU memory, the solver configuration, `analyze.py` and its `score.json`. |

Rescore the Mac rows with
`python3 src/backends/metal/tools/window_ab_score.py <dir> <out.json> <baseline-arm>`.
Rescore the 4090 rows with
`cd docs/metal/records/rtx4090 && python3 analyze.py score.json n1-nomps n1-nomps-r2 …`.
Both reproduce the tables above.

The window rows came from recorded inputs that are not public. To time your own scene:

```bash
.venv/bin/python scripts/metal/scene.py .scratch/run --export   # or any supported scene, with export_scene.install
bash src/backends/metal/tools/build_tools.sh . .scratch/tools
mkdir -p ~/.cache
export WINDOW_WAVES=$(.venv/bin/python scripts/metal/hashes.py --waves .scratch/run)
WINDOW_FIRST=1 WINDOW_COUNT=90 bash src/backends/metal/tools/window_ab.sh .scratch/ab \
  ~/.cache/gpu.lock .scratch/run/frames 64 2 .scratch/tools
```

`WINDOW_WAVES` sizes the replay's single submission per step to the scene's longest step.
The recorded workload fits the default of 384. The `window` tool here differs from the
timed one in its include paths and this override, so its binary hash differs.

[`records/synthetic`](records/synthetic) has the gate output of this tree on the
synthetic scene.
