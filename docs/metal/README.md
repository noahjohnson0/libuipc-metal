# libuipc Metal backend for Apple Silicon

This fork of [libuipc](https://github.com/spiriMirror/libuipc) adds a native Metal
backend, selected with `Engine("metal")`. It runs the incremental potential contact
solver for cloth in contact with affine bodies on the GPU of an Apple Silicon Mac. It is
an unofficial, independent port. It is not affiliated with or endorsed by the libuipc
authors. It is based on upstream tag `v0.0.30`, commit
[`6c288d9a`](https://github.com/spiriMirror/libuipc/commit/6c288d9af54b496bc6232a0d77c3d04fe19c664a),
the release published on PyPI as `pyuipc` 0.0.30. A local build reports the version in
upstream's `pyproject.toml` at that commit, 0.9.0.

- [Scope](#scope)
- [Status](#status)
- [Performance](#performance)
- [Build and run on macOS](#build-and-run-on-macos)
- [Testing gates](#testing-gates)
- [Design](design.md) · [Gates in detail](gates.md) · [Performance records](performance.md)

## Scope

The backend covers one class of scene: a single cloth shell in contact with rigid boxes.
`World.init` raises an error for scenes with other constitutions, more than one cloth,
fixed cloth vertices or bodies that are not eight-vertex boxes. Other scene settings, such
as the integrator type, are not validated. Keep them at the values the synthetic scene uses.

| Supported | Details |
|---|---|
| Cloth | Exactly one `StrainLimitingBaraffWitkinShell` triangle mesh, with `DiscreteShellBending` and `FiniteElementExternalForce`. No fixed cloth vertices. |
| Rigid bodies | `AffineBodyConstitution` bodies, each an eight-vertex box. Fixed bodies, and bodies driven by `SoftTransformConstraint`. |
| Contact | IPC normal contact (squared-log barrier with thickness, point–triangle, edge–edge with mollification, point–edge, point–point), lagged friction, a contact tabular with per-pair enable, friction and resistance. |
| Solver | Implicit Euler, Newton with MAS-preconditioned PCG on the cloth and per-body inverses on the affine blocks, CCD-capped backtracking line search, the upstream convergence tests and tolerances. |
| Outputs | Cloth positions and velocities, body transforms and velocities, per-vertex contact gradients through `ContactSystemFeature.contact_gradient` (`PT/EE/PE/PP` with `+N` or `+F`). |

Not supported: other constitutions, joints, dynamic topology, the contact energy and
Hessian exports, dump and recover, and the C++-only frontend. The engine host is a Python
module (`cloth_engine.py`) loaded into the backend, so the Python bindings are required.

Inside the engine the GPU owns each step. One command submission usually runs the
prediction, contact search, assembly, preconditioner setup, PCG, CCD, line search and
convergence tests. A long step continues in further submissions from the GPU's own state. The host reads back only the accepted state. Positions, energies and PCG vectors are
carried as two-float (float-float) values. Element derivatives use FP32 in local
coordinates. A batched encoder runs N independent scenes as lanes of one grid. The design
notes cover each stage: [design.md](design.md).

## Status

**What runs.** An earlier build of the registered engine completed a 95.9 s cloth
simulation workload of 23,965 steps at 4 ms. The workload has a 3,721-vertex cloth and 13
fixed or driven boxes. In that single run, the workload's outcome metrics agreed with one
CUDA reference run. Those runs are private records. The synthetic scene in this
repository runs through the same engine and is the public test case.

**What is byte-exact.** Byte-exact here means identical bytes in the accepted positions,
the contact counts, the contact incidence and the contact forces.

- The batched encoder reproduces the single-scene engine on every lane, at 1 and 64 lanes.
- Each kernel optimization in the development history was accepted only if it left
  those bytes unchanged on 150 recorded steps of the workload, at 1 and at 64 lanes. The
  public records hold the A/B runs of the last six builds. Every lane of every pass in
  them matched.
- An M5 Max and an M4 Pro reproduced the same recorded outputs for those 150 steps
  (the `machine.txt` tree hashes match, and every lane verified).
- When a candidate list overflows, the engine regrows it and repeats the step. On the
  synthetic scene the public outputs then match a run without overflow byte for byte.

[`scripts/metal/gate.sh`](../../scripts/metal/gate.sh) checks these properties on the
public synthetic scene. It passed from a fresh clone of this repository on a Mac Studio
(M5 Max), and the installed package ran the example: [records/synthetic](records/synthetic/gate.log).

**What is not byte-exact, or not verified.** Metal is *not* bitwise equal to CUDA. Its
reductions run in a different order, and it uses float-float and FP32 arithmetic where
CUDA uses FP64.

- **Recorded CUDA systems.** On 20 Newton systems recorded from CUDA at two loaded steps,
  the Metal solver reproduced all 48 of CUDA's line-search accept/reject decisions.
- **Single steps.** Started from the CUDA state at those two steps, the engine's
  accepted cloth differs from CUDA's by at most 1.75 µm and 0.50 µm. Its per-vertex
  friction differs by 4.4% and 0.40% relative L2. A CUDA run restarted from the same
  state repeats itself to within 55 nm and 0.13%, and 213 nm and 0.18%. The single-step
  difference is therefore larger than CUDA's own repeat spread.
- **Full workload.** Equivalence to CUDA over the whole run is not established. The
  trajectories diverge chaotically, as two CUDA runs do. A written outcome-equivalence
  test compared eight perturbed Metal runs with three CUDA runs. It ran only for an opt-in
  higher-precision contact mode, `UIPC_CONTACT_PRECISION=6`, and that mode failed two of
  its thirteen metrics. The default mode has not been through that test.
- **Builds measured.** The full-length run and the single-step comparisons used earlier
  builds. Each later change was gated byte-exact on the 150-step window. None was
  re-checked over the full run.
- **Workload coverage.** Only the workload above and the synthetic scene have been run.
  Other scenes within the supported scope have not been tested.

The workload and its CUDA captures are private and are not in this repository. The
records here keep the measured rows, the derived numbers and the commands. The
[gates document](gates.md) gives the per-step and outcome methods.

## Performance

Throughput on that cloth workload over steps 51–200 (150 steps, 5 Newton iterations
per step). "Advance" counts only the time inside the solver step. Higher is better.

The Mac rates come from the replay tool (`src/backends/metal/tools/window`). It runs the
engine's GPU step on recorded inputs for each step, from encode to completion. It does not
include `world.advance()`'s Python host work: reading the scene, the animator and
`retrieve()`. The 4090 rates time `world.advance()` itself. This repository publishes no
`world.advance()` rate for Metal.

| Machine | Scenes in flight | Advance steps/s | Relative to RTX 4090 |
|---|---:|---:|---:|
| Mac Studio, M5 Max, 40-core GPU, 128 GB | 1 | **25.50** | 0.45× |
| Mac Studio, M5 Max, 40-core GPU, 128 GB | 64 (one batched grid) | **79.70** | 0.50× of the 4090 at 15 |
| MacBook Pro 16-inch, M4 Pro, 20-core GPU, 48 GB | 1 | 16.98 | 0.30× |
| MacBook Pro 16-inch, M4 Pro, 20-core GPU, 48 GB | 64 (one batched grid) | 33.88 | 0.21× of the 4090 at 15 |
| RTX 4090 (24 GB), Ryzen 9 9950X, stock CUDA `pyuipc` 0.0.30 | 1 | **56.15** | 1 |
| RTX 4090, same host | 15 processes under MPS (a 16-process probe failed) | 159.2 | 1 |

These are not identical work. The 4090 advanced its own CUDA trajectory and averaged 71.7
PCG iterations per step. The Macs replayed recorded inputs from the Metal trajectory over
the same steps and averaged 61.8. Each Mac row is the mean of interleaved repeats, and every
lane of every repeat matched the expected bytes. [Method, ranges and raw rows](performance.md)

## Build and run on macOS

Requirements:

- an Apple Silicon Mac running macOS 26 or later (build and gate tested on 27.2; the
  replay tools also ran on 26.7.3);
- Xcode, selected with `xcode-select`, its license accepted and first-launch setup done,
  with its Metal Toolchain component (`xcrun metal` must work);
- Homebrew `pkgconf` (vcpkg needs `pkg-config`) and `flock` (for the gate's GPU lock);
- Python 3.12 (Homebrew `python@3.12` provides `python3.12`);
- [vcpkg](https://github.com/microsoft/vcpkg).

CMake and Ninja come from the Python requirements. These steps were run from a fresh
clone with Xcode 27.0 on macOS 27.2, on a Mac whose Homebrew and vcpkg binary cache were
already set up.

```bash
sudo xcode-select -s /Applications/Xcode.app/Contents/Developer
sudo xcodebuild -license accept && xcodebuild -runFirstLaunch
xcodebuild -downloadComponent MetalToolchain   # if `xcrun metal --version` fails
brew install pkgconf flock python@3.12
git clone https://github.com/noahjohnson0/libuipc-metal.git
cd libuipc-metal
git clone https://github.com/microsoft/vcpkg.git ../vcpkg && ../vcpkg/bootstrap-vcpkg.sh -disableMetrics
python3.12 -m venv .venv && .venv/bin/pip install -r scripts/metal/requirements.txt
PATH="$PWD/.venv/bin:$PATH" cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$PWD/../vcpkg/scripts/buildsystems/vcpkg.cmake" \
  -DUIPC_BUILD_PYBIND=ON -DUIPC_BUILD_TESTS=OFF -DUIPC_BUILD_EXAMPLES=OFF \
  -DUIPC_BUILD_BENCHMARKS=OFF -DUIPC_PYTHON_EXECUTABLE_PATH="$PWD/.venv/bin/python" \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja"
.venv/bin/cmake --build build --target pyuipc
```

The first configure builds the vcpkg dependencies, which takes several minutes. The build
places the `metal` backend, `uipc.metallib` and `cloth_engine.py` next to the Python
extension in `build/python/src/uipc/_native`, and installs the package into `.venv`. Use it
from Python:

```python
import sys; sys.path.insert(0, "build/python/src")
from uipc import Engine, World
engine = Engine("metal")          # instead of Engine("cuda")
world = World(engine)
world.init(scene)                 # a scene within the scope above
world.advance(); world.retrieve()
```

[`scripts/metal/scene.py`](../../scripts/metal/scene.py) is a complete example. It builds
the synthetic scene, steps it and hashes the outputs:
`.venv/bin/python scripts/metal/scene.py .scratch/run`. The shaders are compiled with
`-fno-fast-math`, MSL 3.2 for the contact search and MSL 3.1 for the rest. Bitwise
reproducibility depends on those flags.

Environment switches, for testing: `UIPC_CONTACT_PRECISION=6` selects float-pair contact
frames and Hessian blocks, which is opt-in. `UIPC_METAL_ACTIVE_CAPACITY` and
`UIPC_METAL_SWEPT_CAPACITY` set the starting candidate-list sizes, as entry counts
divisible by 128.

## Testing gates

Run the byte-exact gate after building, on an otherwise idle GPU:

```bash
scripts/metal/gate.sh build .scratch/gate .venv/bin/python
```

To share the GPU with other jobs, set `GPU_LOCK` to a lock file (for example
`GPU_LOCK=$HOME/.cache/gpu.lock`, after `mkdir -p ~/.cache`). The script then holds that
`flock` for its whole run. It takes a few minutes and prints `PASS` or the first
differing check:

1. **Engine.** Runs the synthetic scene for 90 steps through `Engine("metal")` and exports
   every step's solver inputs and outputs.
2. **Expected hashes.** Every step's public outputs, exported outputs and solver counts
   must match [`scripts/metal/expected.json`](../../scripts/metal/expected.json). That
   file was recorded on a Mac Studio (M5 Max) with the pinned NumPy and SciPy. Other Macs
   have not run this scene yet. A mismatch on another Mac is a finding worth reporting.
3. **Batch.** Replays all exported steps on 1 lane and on 64 lanes of the batched encoder.
   Every lane must reproduce the engine's bytes.
4. **Overflow.** Reruns the scene with 128-entry candidate lists, so lists overflow,
   regrow and repeat their step (at least one regrowth is required). Each step's public
   outputs must match the first run's byte for byte. A direct replay must refuse a truncated
   list.

The CUDA comparisons and the full-workload tests need the private workload and a CUDA
machine. [gates.md](gates.md) describes them.
