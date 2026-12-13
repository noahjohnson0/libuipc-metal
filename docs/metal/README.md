# libuipc Metal backend for Apple Silicon

This fork of [libuipc](https://github.com/spiriMirror/libuipc) adds a native Metal
backend, selected with `Engine("metal")`. It runs the incremental potential contact
solver for cloth in contact with affine bodies on the GPU of an Apple Silicon Mac. It is
an unofficial, independent port. It is not affiliated with or endorsed by the libuipc
authors. It tracks upstream `main` by merging it, without rewriting the fork's own commits.
The last merge brought in upstream commit
[`7df8a383`](https://github.com/spiriMirror/libuipc/commit/7df8a3831fd2b0302ea3392a4f665dd44e43092c)
(2026-12-13).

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

Every statement here is backed by a committed record that a reader can rerun or rescore.

**What is byte-exact.** Byte-exact here means identical bytes in the accepted positions,
the contact counts, the contact incidence and the contact forces.

- **Synthetic scene.** [`scripts/metal/gate.sh`](../../scripts/metal/gate.sh) runs it
  through `Engine("metal")` and checks that the batched encoder reproduces the engine on
  every lane at 1 and 64 lanes, and that an overflowing candidate list regrows and repeats
  its step with unchanged public outputs. It passed after building this tree on a Mac Studio
  (M5 Max), and the installed package loaded the engine:
  [records/synthetic](records/synthetic/gate.log).
- **Fold workload window.** 150 recorded steps of a cloth fold, published with their
  inputs and expected outputs. Builds 1 to 6 of the performance history, this tree
  included, reproduce every step on every lane at 1 and 64 lanes on a Mac Studio (M5 Max),
  and builds 5 and 6 also on a MacBook Pro (M4 Pro), whose compiler emits different shader
  bytes: [records/window](records/window), [method](performance.md#how-it-is-timed).

**Full run, recorded.** An earlier build of this backend completed the whole fold workload,
23,965 steps of 4 ms, with every step converged. One CUDA run (stock `pyuipc` 0.0.30) is
recorded beside it. Their cloths end 0.34 mm apart at most, per coordinate, after peaking
at 30.7 mm mid-fold, and the cell's scorer judged both folds successful. The arm controller
and scorer that drove and judged these runs are not part of this repository, so the runs
can be rescored but not repeated: [gates.md](gates.md#2-full-run-comparison-with-cuda-recorded),
[records/fold-run](records/fold-run).

**What is not byte-exact, or not verified.**

- Metal is *not* bitwise equal to CUDA. Its reductions run in a different order, and it
  uses float-float and FP32 arithmetic where CUDA uses FP64. One pair of full runs does not
  establish equivalence, and none of the six timed builds has been run over the full
  workload.
- Only the fold workload and the synthetic scene have been run. Other scenes within the
  supported scope have not been tested.
- Only the two Macs above have run the window, and only the Mac Studio the gate.

## Performance

The window replay on this tree's build (build 6), in solver steps per second summed over
lanes, from encode to completion. It runs the engine's GPU step on the recorded inputs of
each step and does not include `world.advance()`'s Python host work. Higher is better.

| Machine | Scenes in flight | Advance steps/s |
|---|---:|---:|
| Mac Studio, M5 Max, 40-core GPU, 128 GB | 1 | **@S1_6S@** |
| Mac Studio, M5 Max, 40-core GPU, 128 GB | 64 (one batched grid) | **@S64_6S@** |
| MacBook Pro 16-inch, M4 Pro, 20-core GPU, 48 GB | 1 | @P1_6S@ |
| MacBook Pro 16-inch, M4 Pro, 20-core GPU, 48 GB | 64 (one batched grid) | @P64_6S@ |

[Method, ranges, build history and how to rerun](performance.md)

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

To check a build on the fold workload's window as well, fetch its inputs and replay it:
[performance.md](performance.md#reproduce).
