# Fold workload: inputs and the full Metal and CUDA runs

One run of the [b601-fold-cell](https://github.com/noahjohnson0/b601-fold-cell) cloth fold
(flat start, seed 2) on each backend. The cell's closed-loop arm controller drove the boxes,
so each run's box trajectories responded to its own cloth.

- **Metal:** an earlier build of this backend, on a MacBook Pro 16-inch (M4 Pro), 23,965
  steps of 4 ms.
- **CUDA:** stock `pyuipc` 0.0.30 from PyPI on an RTX 4090 (Ubuntu 24.04, driver
  595.99.02).

The controller, the cell's scorer and the Metal build that ran are not part of this
repository, so the runs cannot be repeated from it. The files below are their recorded
inputs and outputs.

| File | Contents |
|---|---|
| `workload.json` | Units, step size, gravity, cloth and contact parameters, solver tolerances, and the 13 boxes: names, roles and half-extents. |
| `workload.npz` | `cloth_triangles` (7,200 × 3), `cloth_rest_uv` (3,721 × 2, m), `cloth_start` (the cloth at t = 0, float32), `box_names`, `box_half_extents`, `bench_center`, and for the Metal run, after every step: `step_time_s` (23,965), `box_position` (23,965 × 12 × 3, m) and `box_quaternion_wxyz` (23,965 × 12 × 4) for the 12 moving boxes, in `box_names` order after the bench. |
| `metal-steps.jsonl.gz` | One line per Metal step: Newton, PCG and line-search counts, convergence, candidate-list sizes and regrowths, submissions, GPU time. |
| `matched-frames-and-forces.npz` | Both runs matched by time: per-frame cloth distances (`t`, `max_abs_m`, `rms_m`) for 2,994 frames at 30 Hz, both cloths at the first, peak, last common and final frames, and both runs' per-step pad forces (`pad_N`, `pad_Ft`, `pad_Ft_sum`, `pad_muN`, N) for 23,953 matched steps. |
| `outcome.json` | Both runs' outcome metrics as the cell's scorer recorded them, and the distances below. |
| `compare.py` | Recomputes every distance and step count in `outcome.json` from the arrays and exits 1 on any difference. |

`python3 docs/metal/records/fold-run/compare.py` (needs NumPy) prints 19 of 19 matching:

- cloth, per coordinate: at most 30.7 mm apart (at 33.3 s), 0.34 mm at the last common
  frame (95.8 s), 0.095 mm RMS there;
- pad normal force: at most 3.36 N apart, 0.32 N RMS; tangential: 0.92 N, 0.063 N RMS;
- Metal: 23,965 steps, none unconverged, 5.42 Newton iterations on average, 42 at most.

The fold-outcome metrics in `outcome.json` (fold-outline IoU, layer count and order, edge
and corner distances, height, physics-check sections) come from the cell's scorer and can be
read but not recomputed here. Both runs were judged successful folds, and both failed the
same physics check, `glitch.pop`.

The 150-step window used for timing (steps 51–200) was exported from this Metal run. Its
inputs are the release asset that [`scripts/metal/workload.json`](../../../../scripts/metal/workload.json) pins.
