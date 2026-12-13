# Metal backend design

## Where it attaches

The libuipc core loads a backend as a shared library named after the engine,
`libuipc_backend_<name>`, checks its module handshake and creates the engine through the
exported C entry points. The Metal backend is a sibling of `cuda` and `none` under
[`src/backends/metal`](../../src/backends/metal). `Engine("metal")` selects it. Scene
attributes, the animator and the Python API keep their host types, including FP64.

| Path | Role |
|---|---|
| `plugin/engine.cpp` | `SimEngine` subclass: init, advance, retrieve, the state-accessor and contact features. |
| `plugin/cloth_engine.py` | Engine host. Reads the scene once into packed arrays (surface, bending hinges, membrane rest frames, affine body inertia, sparse pattern, MAS layout). Each step it writes the prediction and drive targets into shared buffers and calls the resident step. |
| `plugin/step.h`, `plugin/dispatch.mm` | pybind bridge to the resident step and to single kernels (the host-Newton debug path, `metal_host_newton` in the engine config). |
| `engine/resident_*.{h,mm,metal}` | GPU-resident Newton step: contact search, assembly, preconditioners, PCG, CCD, line search, control. |
| `engine/batch/` | Batched encoder. Generates 2-D grid entry points from the same kernel bodies and runs N scenes as lanes. |
| `contact/`, `geometry/`, `linear_system/` | Contact energies and derivatives, CCD, cloth/affine element kernels, MAS setup, PCG. |
| `tools/` | Standalone replay (`window`), overflow probe (`cap_probe`), frame export, A/B timing scripts. |

The core changes are small. `std::less<Vector2i>` specializations are replaced with a
named comparator, because libc++ rejects them. An opt-in METIS random stream reproduces
the glibc sequence, so a Mac partitions a mesh into the same clusters as the Linux CUDA
build (`mesh_partition_linux_compatible`).

## One step on the GPU

Each scene owns its pose, Newton and PCG vectors, matrix, preconditioners, contact lists,
counts, flags and an indirect command table. A scheduler kernel reads the scene's phase
(`Begin`, `Iterate`, `Check`, `Trial`, `Accept`, `Done`, `Failed`) and writes the next
execution range of the command table. The host encodes a bounded number of scheduling
waves in one command buffer and waits once. If the budget runs out before `Done`, it
submits a continuation from the live state.

| Phase | Work |
|---|---|
| Begin | Contact search at the base pose (BVH refit, traversal, primitive-pair classification, active set), material and contact gradients and Hessians, PSD projection, sparse assembly into a fixed CSR pattern, MAS and affine-body preconditioner setup. |
| Iterate | MAS/ABD-preconditioned PCG on paired (float-float) vectors. The upstream relative stopping test is checked every iteration. |
| Check | Newton convergence tests (translation and affine increments against `velocity_tol` and `transrate_tol`), swept CCD of the full step, step cap. |
| Trial / Accept | Trial pose at alpha, contact query at the trial pose, energy as a two-float sum over a fixed reduction tree, accept or halve alpha. Accept commits the pose. |

The accepted trial's contact query is reused by the next Begin, after a bitwise check that
the two poses are equal. Candidate lists have fixed capacities. A list that overflows
stops the step with an overflow flag. It never commits a truncated list. The engine then
doubles the list and repeats the step from its saved start pose.

## Precision

- **State and energies.** Positions, energies and PCG vectors are stored as two FP32 words
  (float-float). Line-search decisions compare two-float sums.
- **Element derivatives.** Membrane, bending, affine and contact derivatives run in FP32,
  after subtracting a local origin in float-float. Contact distance and CCD arithmetic
  use float-float where an FP32 result could move a feasibility decision.
- **Opt-in mode.** `UIPC_CONTACT_PRECISION=6` stores lagged friction frames and normal
  contact Hessian blocks as float pairs. Its accuracy and cost are not measured in the
  published records, and the gate does not run it.
- **Compilation.** Shaders are compiled with `-fno-fast-math`. Reductions use fixed trees
  and fixed orders: contact lists are canonically ordered, and incidence lists are
  counting-sorted. The output is therefore reproducible bit for bit across runs and lane
  counts, and on the two Apple GPUs measured
  ([records/window](records/window)). It is not bitwise equal to CUDA's FP64 path.

## Performance work

The optimizations that landed are listed below. The last six are the six builds of the
performance history: builds 1 to 5 are patches in
[`scripts/metal/builds`](../../scripts/metal/builds), and build 6 is this tree. Each of them reproduces the accepted pose, contact counts, incidence and forces
of the published 150-step window byte for byte, on every lane
([records/window](records/window)). [performance.md](performance.md) has their throughput.

- Reuse of the accepted trial's contact query.
- Routed material terms read in place.
- Trial contact sets taken from the CCD's swept candidates.
- Counting-sort incidence lists.
- Batched restriction gathers.
- Four-wide masked Galerkin loads.
- A 16-lanes-per-hinge bending Hessian projection that keeps each element's operation order.
- Pipelined masked Galerkin loads. Entry metadata loads two vertices ahead and the first
  four terms one vertex ahead. The adds keep their operands and order.
