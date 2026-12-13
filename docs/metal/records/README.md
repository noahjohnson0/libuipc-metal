# Measurement records

These are the raw rows behind [performance.md](../performance.md) and the gate runs of this
tree. Host manifests are reduced to hardware and toolchain lines. Commit hashes in
`machine.txt` name builds in the private development history. The shader-library SHA-256
beside each one identifies the binary that ran.

| Directory | What it holds |
|---|---|
| `studio-m5-max/n1`, `n64` | Interleaved A/B on a Mac Studio (M5 Max, 40-core GPU, 128 GB). Arm `pipe` is this tree's backend, and `coop` is the previous build. 5 rounds at 1 lane and 2 rounds at 64 lanes over the 150-step window. |
| `studio-m5-max/coop-n1`, `coop-n64` | The earlier A/B on the same Mac Studio: `d4` against `coop`. |
| `studio-m5-max/history-n1`, `history-n64` | An earlier four-arm A/B on the same Mac Studio, for the build history table. |
| `macbook-pro-m4-pro/n1`, `n64` | The `ae`/`pipe` A/B on a MacBook Pro 16-inch (M4 Pro, 20-core GPU, 48 GB). `ae` is the previous build. |
| `macbook-pro-m4-pro/coop-n1`, `coop-n64` | The earlier `d4`/`coop` A/B on the M4 Pro. |
| `rtx4090` | Stock CUDA `pyuipc` 0.0.30 on an RTX 4090. Per-process step and advance timestamps (`p*.ticks.json`), solver counts (`p*.json`), nvidia-smi samples (`power.csv`: time, board W, GPU util %, SM MHz, memory MHz, memory used MiB, temperature °C, throttle reasons), per-process GPU memory, the scene's solver configuration, `analyze.py` and `score.json`. `n16-mps-probe` is the run that did not fit. |
| `synthetic` | The gate run on the public synthetic scene from a fresh clone: its log, the engine's per-step solver counts and hashes, the 1- and 64-lane replay rows, and the overflow probe rows. |

Row format of a Metal `*.jsonl`: one line per replayed step, covering all lanes. A warmup line comes first.

| Field | Meaning |
|---|---|
| `lanes`, `verified_lanes` | Lanes run, and lanes whose counts, pose, incidence and forces matched the expected bytes. They are always equal: a mismatch aborts the run. |
| `begin_ns`, `encode_ns`, `complete_ns`, `end_ns` | Wall-clock timestamps: before the input copies, at encode, at completion, and after verification. |
| `gpu_ms` | Command-buffer GPU time. |
| `newton`, `pcg`, `trials` | Summed over lanes. |
