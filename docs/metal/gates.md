# Testing gates

There are two kinds of check. Regression gates ask whether a change kept the backend's own
output bytes. They run from this repository on any supported Mac. The comparison with CUDA
asks how close the backend's results are to CUDA's. It is a recorded run whose arrays are
committed and can be rescored.

## 1. Byte-exact regression gates

[`scripts/metal/gate.sh`](../../scripts/metal/gate.sh) runs on the synthetic scene in
[`scripts/metal/scene.py`](../../scripts/metal/scene.py). In that scene a 41 × 41 cloth rests
on a fixed box. Two driven boxes press it down, slide it sideways and rise, for 90 steps
of 4 ms. The gate compares these outputs, byte for byte:

- the accepted pose (all body and cloth coordinates as float pairs);
- the normal and friction contact counts;
- the contact incidence records;
- the contact forces;
- the public outputs after `World.retrieve()`, hashed: cloth positions, body transforms
  and the eight per-type contact gradient exports;
- the Newton, PCG and line-search counts of every step.

| Step | Pass condition |
|---|---|
| Engine against `expected.json` | Every step's hashes and solver counts equal the recorded ones. The file was recorded on a Mac Studio (M5 Max) with the pinned NumPy and SciPy. The cross-machine byte equality shown for the recorded workload has not been repeated on this scene. Rerecord with `RECORD=1` only for an intended numerical change, and review that change separately. |
| Batch replay, 1 lane | The single-scene encoder, fed the exported inputs, reproduces every step's exported outputs. |
| Batch replay, 64 lanes | Each lane starts at a different step offset, so lanes diverge in phase and iteration count. Every lane must reproduce its step's outputs. |
| Overflow regrowth | Starting from 128-entry active and swept lists, lists overflow and regrow, and their steps repeat. At least one regrowth must occur. Each step's public outputs must equal the default run's. |
| Overflow refusal | At the busiest step, a replay with a too-small active or swept list must stop with that list's overflow flag set and no outputs. |

The same replay runs on the published 150-step window of the fold workload
([performance.md](performance.md#workload-and-window)). `window` compares every lane of every
step with the recorded outputs and stops at the first difference, so each timing record in
[records/window](records/window) is also a byte-exact check of the build it timed, at 1 and
at 64 lanes. Builds 1 to 6 of the performance history all pass it on a Mac Studio (M5 Max),
and builds 5 and 6 also on a MacBook Pro (M4 Pro).

## 2. Full-run comparison with CUDA (recorded)

[records/fold-run](records/fold-run) holds one full run of the fold workload on Metal and
one on CUDA (stock `pyuipc` 0.0.30 on an RTX 4090, Ubuntu 24.04). Both ran the same
workload from the same start and seed, for about 96 s of simulated time. The Metal run
took 23,965 steps of 4 ms, and every step converged (5.42 Newton iterations on average, 42 at
most).

The cell's closed-loop arm controller drove the boxes in both runs, so each run's box
trajectories responded to its own cloth. The controller and the Metal build that ran (an earlier
build of this backend) are not part of this repository, so the runs cannot be repeated from
it. What can be checked:

- **Cloth and pad-force distances.** `compare.py` recomputes them from the committed
  arrays. Per coordinate, the two cloths differ by at most 30.7 mm (at 33.3 s) and by
  0.34 mm at the last common frame (95.8 s), with 0.095 mm RMS there. Pad normal forces
  differ by at most 3.36 N (0.32 N RMS) over 23,953 matched steps.
- **Fold outcome.** `outcome.json` keeps both runs' outcome metrics as the cell's scorer
  recorded them: both folds were judged successful (fold-outline IoU 0.922 on Metal and
  0.920 on CUDA, layers exact on both), and both failed the same physics check
  (`glitch.pop`). The scorer is part of the cell, so these values can be read but not
  recomputed here.

This is one run on each backend. Trajectories of this workload diverge chaotically, so one
pair of runs does not establish equivalence, and the run predates the six builds timed in
[performance.md](performance.md). Metal is not bitwise equal to CUDA: it uses float-float
and FP32 arithmetic where CUDA uses FP64, and reduces in a different order.
