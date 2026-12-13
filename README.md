# libuipc-metal

An unofficial fork of [libuipc](https://github.com/spiriMirror/libuipc) that adds a native
Metal backend for Apple Silicon. It is not affiliated with or endorsed by the libuipc
authors. Everything else in this repository is upstream libuipc, merged from its `main`.

`Engine("metal")` runs libuipc's incremental potential contact solver on the GPU of an Apple
Silicon Mac, for one class of scene: a single strain-limiting cloth shell, with
discrete-shell bending, in frictional IPC contact with fixed or driven affine boxes. The
whole Newton step runs on the GPU, usually in one command submission: contact search,
assembly, MAS-preconditioned PCG, CCD and line search. A batched encoder runs many
independent scenes as lanes of one grid. The code is in
[`src/backends/metal`](src/backends/metal), and the
[backend README](docs/metal/README.md) covers scope and design.

## Status

Each item links the committed record behind it. [AGENTS.md](AGENTS.md) states the rules
those records follow.

- **Byte-exact on a public synthetic scene.** [`scripts/metal/gate.sh`](scripts/metal/gate.sh)
  checks that batched lanes reproduce the single-scene engine bit for bit, and that
  overflowing candidate lists regrow without changing the outputs. It passed after building
  this tree on a Mac Studio (M5 Max): [record](docs/metal/records/synthetic/gate.log).
- **Byte-exact on a recorded cloth-fold window.** 150 steps of the
  [b601-fold-cell](https://github.com/noahjohnson0/b601-fold-cell) cloth fold, published
  with their inputs and the outputs the Metal backend recorded for them. Six builds,
  this tree and five earlier ones published as patches, reproduce every step on every lane,
  at 1 and 64 lanes, on an M5 Max; the two newest also on an M4 Pro:
  [records](docs/metal/records/window).
- **One full run, recorded.** An earlier build completed the whole fold workload, 23,965
  steps of 4 ms, every step converged. Beside it is one CUDA run (stock `pyuipc` 0.0.30 on an
  RTX 4090). Their cloths end within 0.34 mm per coordinate, after peaking 30.7 mm apart
  mid-fold, and both folds were judged successful. The distances recompute from committed
  arrays. The arm controller and scorer of that run are not part of this repository, so it can be
  rescored but not repeated: [record](docs/metal/records/fold-run).
- **Not byte-exact against CUDA.** Metal uses float-float and FP32 where CUDA uses FP64,
  and reduces in a different order. One pair of runs does not establish equivalence.
- **Not tested** on scenes outside the supported scope, or on other Macs.

## Performance

The recorded window, replayed on this tree's build. Solver steps per second summed over
lanes, from encode to completion; the replay excludes `world.advance()`'s Python host work.

| Machine | 1 scene | 64 scenes in one grid |
|---|---:|---:|
| Mac Studio, M5 Max, 40-core GPU, 128 GB | **@S1_6S@** | **@S64_6S@** |
| MacBook Pro 16-inch, M4 Pro, 20-core GPU, 48 GB | @P1_6S@ | @P64_6S@ |

No comparison with another GPU is published. Ranges, the build history and the commands
that rerun every row are in [docs/metal/performance.md](docs/metal/performance.md).

## Build and run

You need an Apple Silicon Mac with Xcode and its Metal Toolchain, Homebrew, Python 3.12 and
vcpkg. The build uses the Python bindings (`-DUIPC_BUILD_PYBIND=ON`); the exact commands are
in [docs/metal/README.md](docs/metal/README.md#build-and-run-on-macos). Then:

```python
from uipc import Engine, World
world = World(Engine("metal"))    # instead of Engine("cuda")
world.init(scene)                 # a scene within the supported scope
world.advance(); world.retrieve()
```

[`scripts/metal/scene.py`](scripts/metal/scene.py) is a complete example. To check a build:

```bash
scripts/metal/gate.sh build .scratch/gate .venv/bin/python     # synthetic scene, byte-exact
bash scripts/metal/fetch_workload.sh .scratch/workload          # published window inputs
python3 docs/metal/records/fold-run/compare.py                  # rescore the full run
```

Before a push, `python3 scripts/metal/check_docs.py` checks that every record these docs
cite exists.

## Upstream

libuipc is developed at [spiriMirror/libuipc](https://github.com/spiriMirror/libuipc). For
everything outside the Metal backend (the CUDA backend, the scene API, installation,
examples and news) see the [upstream README](https://github.com/spiriMirror/libuipc#readme)
and the [libuipc documentation](https://spirimirror.github.io/libuipc-doc/).

libuipc is led by [Kemeng Huang](https://kemenghuang.github.io/) and Professor
[Taku Komura](https://www.cs.hku.hk/~taku) (The University of Hong Kong), in collaboration
with Professor [Minchen Li](https://www.cs.cmu.edu/~minchenl/) (Carnegie Mellon
University), with support from TransGP. It builds on the GPU IPC project by Kemeng Huang.
The Metal backend ports their solver and would not exist without it.

### Citation

If you use libuipc, including through this fork, please cite the upstream authors' works:

```bibtex
@article{stiffgipc2025,
      author = {Huang, Kemeng and Lu, Xinyu and Lin, Huancheng and Komura, Taku and Li, Minchen},
      title = {StiffGIPC: Advancing GPU IPC for Stiff Affine-Deformable Simulation},
      year = {2025},
      publisher = {Association for Computing Machinery},
      volume = {44},
      number = {3},
      issn = {0730-0301},
      doi = {10.1145/3735126},
      journal = {ACM Trans. Graph.},
      month = may,
      articleno = {31},
      numpages = {20}
}
```

```bibtex
@misc{diffgipc2026,
      title = {DiffGIPC: Differentiable Mixed-Coordinate Contact Mechanics on GPU},
      author = {Kemeng Huang and Bowen Ren and Xinyu Lu and Minchen Li and Taku Komura},
      year = {2026},
      eprint = {2610.19091},
      archivePrefix = {arXiv},
      primaryClass = {cs.GR},
      url = {https://arxiv.org/abs/2610.19091}
}
```

```bibtex
@article{gipc2024,
      author = {Huang, Kemeng and Chitalu, Floyd M. and Lin, Huancheng and Komura, Taku},
      title = {GIPC: Fast and Stable Gauss-Newton Optimization of IPC Barrier Energy},
      year = {2024},
      publisher = {Association for Computing Machinery},
      volume = {43},
      number = {2},
      issn = {0730-0301},
      doi = {10.1145/3643028},
      journal = {ACM Trans. Graph.},
      month = {mar},
      articleno = {23},
      numpages = {18}
}
```

### License

libuipc is released under the [Apache License 2.0](LICENSE), and so is this fork's Metal
backend. [NOTICE](NOTICE) keeps upstream's notices unchanged and adds one paragraph about
this fork. Upstream files that the fork modified start with the line "Modified for the
Metal backend, 2026."
