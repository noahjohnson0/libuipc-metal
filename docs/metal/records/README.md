# Measurement records

The raw rows behind [performance.md](../performance.md), [gates.md](../gates.md) and the
status in [the backend README](../README.md#status). Machine manifests are reduced to
hardware, load and toolchain lines by
[`scripts/metal/reduce_record.py`](../../../scripts/metal/reduce_record.py). Every commit a
record names is in this repository's history.

| Directory | What it holds |
|---|---|
| `window/studio-m5-max/n1`, `n64` | Builds 1–6 interleaved on a Mac Studio (M5 Max, 40-core GPU, 128 GB) over the published 150-step window: 5 rounds at 1 lane, 2 rounds at 64 lanes. |
| `window/macbook-pro-m4-pro/n1`, `n64` | Builds 5 and 6 on a MacBook Pro 16-inch (M4 Pro, 20-core GPU, 48 GB), same rounds. |
| `fold-run` | The fold workload's inputs, and one full run on Metal and one on CUDA: per-step solver counts, matched cloth frames and pad forces, outcome metrics and `compare.py` ([its README](fold-run/README.md)). |
| `synthetic` | The gate on the public synthetic scene after building this tree: its log, the engine's per-step solver counts and hashes, the 1- and 64-lane replay rows, the overflow probe rows, the tool build hashes and the installed-package check. |

Each window directory holds one `*.jsonl` per pass (`gate1-<build>` is the 1-lane replay
that precedes the rounds, `r<k>-<build>` is round k), `runs.log`, `load.txt` (load and
thermal state before each pass), `machine.txt` and `machine-end.txt`, and `score.json` from
[`window_ab_score.py`](../../../src/backends/metal/tools/window_ab_score.py).

Row format of a Metal `*.jsonl`: one line per replayed step, covering all lanes. A warmup line comes first.

| Field | Meaning |
|---|---|
| `lanes`, `verified_lanes` | Lanes run, and lanes whose counts, pose, incidence and forces matched the expected bytes. They are always equal: a mismatch aborts the run. |
| `begin_ns`, `encode_ns`, `complete_ns`, `end_ns` | Wall-clock timestamps: before the input copies, at encode, at completion, and after verification. |
| `gpu_ms` | Command-buffer GPU time. |
| `newton`, `pcg`, `trials` | Summed over lanes. |
