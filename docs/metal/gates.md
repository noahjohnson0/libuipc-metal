# Testing gates

The gate asks whether a change kept the backend's own output bytes. This repository has no
check of how close the backend is to CUDA.

## Byte-exact regression gate

[`scripts/metal/gate.sh`](../../scripts/metal/gate.sh) runs on the synthetic scene in
[`scripts/metal/scene.py`](../../scripts/metal/scene.py). In that scene a 41 × 41 cloth rests
on a fixed box. Two driven boxes press it down, slide it sideways and rise, for 90 steps of 4 ms<!--spec:scripts/metal/scene.py-->.
The gate compares these outputs, byte for byte:

- the accepted pose (all body and cloth coordinates as float pairs);
- the normal and friction contact counts;
- the contact incidence records;
- the contact forces;
- the public outputs after `World.retrieve()`, hashed: cloth positions, body transforms
  and the eight per-type contact gradient exports;
- the Newton, PCG and line-search counts of every step.

| Step | Pass condition |
|---|---|
| Engine against `expected.json` | Every step's hashes and solver counts equal the recorded ones. The file was recorded on a Mac Studio (M5 Max) with the pinned NumPy and SciPy. Byte equality across Macs has not been tested on this scene. Rerecord with `RECORD=1` only for an intended numerical change, and review that change separately. |
| Batch replay, 1 lane | The single-scene encoder, fed the exported inputs, reproduces every step's exported outputs. |
| Batch replay, 64 lanes | Each lane starts at a different step offset, so lanes diverge in phase and iteration count. Every lane must reproduce its step's outputs. |
| Overflow regrowth | Starting from 128-entry active and swept lists, lists overflow and regrow, and their steps repeat. At least one regrowth must occur. Each step's public outputs must equal the default run's. |
| Overflow refusal | At the busiest step, a replay with a too-small active or swept list must stop with that list's overflow flag set and no outputs. |
