# Rules for contributors and coding agents (Metal backend)

These rules cover the fork's own work: `src/backends/metal`, `scripts/metal`, `docs/metal`
and README.md. Upstream libuipc's own contributor guides still apply to the rest of the
tree.

## Measurements: full control, full record, provable

Every number in README.md and docs/metal (throughput, iteration counts, byte-exact results,
distances, ratios) has to be reproducible by someone else from what is committed.

- **Control the environment.** Know the machine (model, chip, GPU cores, memory), macOS,
  Xcode and Metal compiler versions, and the repository commit of every run. Timing runs
  hold a GPU lock on an otherwise idle machine. Change one variable at a time. Interleave
  A/B builds within the same rounds (`src/backends/metal/tools/window_ab.sh`).
- **Record every variable with the result.** Raw records go under `docs/metal/records/` and
  are committed with the claim that uses them. A record names the commit it was built from
  (which must exist in this repository's history), any patch applied to it (committed under
  `scripts/metal/builds/`), the shader-library hashes, the machine, the inputs and their
  SHA-256, lanes, rounds and the timing boundary. Numbers that live only in a scratch
  directory, another repository or someone's notes do not count.
- **Inputs are published.** A benchmark's inputs are committed. Inputs too large for git are
  published as a release asset and pinned by SHA-256 in a committed manifest, with a script
  that fetches and verifies them (`scripts/metal/fetch_workload.sh`).
- **Measure the shipped path.** A published number comes from code a user can run, and the
  commands that produce it are documented next to it.
- **Same-machine, like-for-like comparisons.** A comparison with another backend or GPU uses
  the same inputs, solver settings and timing boundary, and its records are committed. A
  number from another machine or another input is labelled as such. If no committed
  comparison exists, none is published.
- **Exactness travels with speed.** A faster build counts only if every lane of every replayed
  step reproduces the recorded outputs byte for byte (`window`, `scripts/metal/gate.sh`). A
  change that alters numerics on purpose re-records the expected outputs in its own commit
  and says why.
- **Scientific method, no shortcuts.** State the hypothesis, keep negative results, and never
  report a number that was not measured.

`python3 scripts/metal/check_docs.py` must pass before a push. It rejects wording that points
at evidence outside the repository, links and record paths that do not exist, and commits that
are missing from the git history.

### What went wrong once (do not repeat)

In December 2026 this README published a 23,965-step outcome comparison with CUDA, per-step
CUDA distances, an RTX 4090 throughput comparison and a build history whose inputs, runs or
source commits were never committed here. The docs pointed readers to records they could
not see, so none of it could be checked. Those claims were removed. The window inputs, the builds as
patches and fresh records were published, and `check_docs.py` was added.

## Publishing

- Commits by the fork author use the GitHub noreply address.
- Before every push, scan files, records and commit messages for leaks: hostnames, home
  paths, IP addresses, usernames, rental or VPN identifiers, and agent notes.
- Upstream files the fork changes start with "Modified for the Metal backend, 2026." (Apache-2.0
  section 4(b)), and NOTICE describes the fork. Do not edit upstream's NOTICE text or LICENSE.
- The fork merges upstream `main`; published commits are never rebased.
