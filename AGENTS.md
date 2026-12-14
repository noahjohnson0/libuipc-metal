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
  the same inputs, solver settings, amount of work and timing boundary, and its records are
  committed. A number from another machine is labelled as such and must still match all of
  those. If no committed like-for-like comparison exists, none is published.
- **Exactness travels with speed.** A faster build counts only if every lane of every replayed
  step reproduces the recorded outputs byte for byte (`window`, `scripts/metal/gate.sh`). A
  change that alters numerics on purpose re-records the expected outputs in its own commit
  and says why.
- **Scientific method, no shortcuts.** State the hypothesis, keep negative results, and never
  report a number that was not measured.

## Before a claim goes public


- **An unequal comparison is not published, with or without a caveat.** A ratio, "x faster",
  or a table beside another GPU, backend or implementation needs both sides run by our own
  harness at the same timing boundary, on the same inputs and initial state, with the same
  settings and the same amount of work (or the work reported per unit, such as per solver
  iteration or per flow step). A caveat sentence does not repair an unequal comparison;
  leave the comparison out until it can be measured properly.
- **The author does not sign off alone.** Any change to a public claim (README, docs, a
  results table) gets an independent skeptical review before it reaches main: a fresh agent
  that did not do the work is given only the diff and the committed records, and is asked to
  find every claim an expert reader would reject (unequal comparisons, missing records,
  cherry-picked runs, numbers from a path users cannot run, wording stronger than the
  evidence). Its findings and how each was resolved are committed under
  `docs/reviews/<date>-<topic>.md`. No review file, no merge.
- **When in doubt, cut.** A missing number costs nothing; a wrong one costs the repository's
  credibility.

## Claims check

`scripts/check_claims.py` is a lint for the rules above on README.md (down to
`<!--claims:end-->`, where upstream's README starts) and docs/metal. It fails
when a measurement has no `<!--rec:...-->` reference to the record field it came from or
does not equal it at the printed precision; when a record is uncommitted, names a commit
outside this repository's history or a dirty tree; when the statistic or unit in the text
differs from the one computed; when numbers from different machines or implementations
share a section without a `<!--cmp:...-->` marker whose records agree on boundary, inputs
and work; when a caveat phrase sits next to a comparison; when wording points at evidence
outside the repository; and, with `--base`, when a change to the docs has no review table
under `docs/reviews/`. The script's docstring gives the marker syntax.

It cannot tell whether a record is honest, whether the rows chosen are the fair ones, or
whether a qualitative sentence is true, so an independent review is still required. GitHub Actions are not
enabled on this fork, so nothing runs it on the server side.
Install the pre-push hook once per clone with `bash scripts/install_hooks.sh`; it runs the
checker as committed in the pushed revision, and `git push --no-verify` skips it. Run
`python3 scripts/check_claims.py --base origin/main --rev HEAD` before opening a pull request.
