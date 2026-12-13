# Testing gates

There are two kinds of check. Regression gates ask whether a change kept the backend's own
output bytes. Equivalence checks ask how close the backend is to CUDA. Only the first kind
can run from this repository alone.

## 1. Byte-exact regression gate (public)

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

The private development workflow used the same checks on 150 recorded steps of the
private cloth workload, at 1 and 64 lanes, plus four forced-overflow capacity pairs. A
kernel change landed only if all of them passed. Those records are summarized in
[performance.md](performance.md).

## 2. Equivalence to CUDA (needs the private workload and a CUDA machine)

These checks were written before their measurements. They are reported here as method and
results. Their inputs are not in this repository.

**Recorded systems.** Newton systems (matrix, right-hand side, preconditioner inputs) and
line-search trials were captured from stock CUDA at two loaded steps. Metal had to
reproduce every Newton exit and every accept/reject decision. Result: all 20 systems and
48 decisions were reproduced.

**Per-step gate.** The engine starts from a recorded CUDA state. Its accepted cloth and
friction must equal CUDA's, or lie within CUDA's own restart repeat spread. That spread is
54.6 nm and 0.125% friction at the first step, and 213 nm and 0.181% at the second.
Result: not met. The default build differs by 1.75 µm and 4.4%, and by 0.50 µm and 0.40%.
The opt-in `UIPC_CONTACT_PRECISION=6` reduces this to 529 nm and 399 nm. Most of the
first-solve difference traces to FP32 rounding in the lagged friction frames and matrix
blocks of a few cloth vertices with many simultaneous contacts.

**Noise clouds (supplementary).** A Gaussian perturbation of σ = 10⁻¹⁵ m on the start pose
moves the first checkpoint by 23–1,021 nm. The upper end is far beyond the CUDA repeat
spread (54.6 nm), so
at that step a pose difference cannot separate an arithmetic error from chaotic growth.

**Outcome equivalence (chaotic regime).** The method runs eight full-length Metal runs,
each with a different σ = 10⁻¹⁵ m start perturbation. It compares them with every
available CUDA run of the same workload, using:

- Wilson intervals on rates of binary outcomes;
- bootstrap intervals with stated margins on continuous outcome metrics;
- final-pose distances, Metal to CUDA, judged against Metal to Metal.

Result for mode 6: 11 of 13 outcome metrics passed and two failed. The default mode has
not been through this test.
Equivalence over a full run is therefore not established.
