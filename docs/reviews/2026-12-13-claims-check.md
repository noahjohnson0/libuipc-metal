# Review: claims check and Metal docs (2026-12-13)

Change under review: `scripts/check_claims.py`, its tests, `scripts/install_hooks.sh`, and
the Metal docs (README.md down to `<!--claims:end-->`, docs/metal). GitHub Actions are not
enabled on this fork; the pre-push hook is the only automatic run.

After this change the docs publish no measured numbers, so the check reads 0 claims and
reports no problems. The remaining status text is qualitative and was reviewed by hand.

The synthetic-scene gate record (`docs/metal/records/synthetic`) names `93f3ee24`, an
ancestor of this branch, and nothing under `src/`, `scripts/metal/`, CMake or `python/` has
changed since, so the gate record applies to this tree.

## Claims cut or corrected

| id | where | change |
|---|---|---|
| X1 | README.md, docs/metal/README.md | Status rewritten: byte-exact on the synthetic scene; not byte-exact against CUDA; what is not verified. |
| X2 | docs/metal/README.md | Cut the 23,965-step run, 95.9 s, 3,721 vertices and 13 boxes (workload inputs not in this history). |
| X3 | docs/metal/README.md | Cut the 150-step window gating and the M5 Max / M4 Pro byte equality (engine commits do not resolve here). |
| X4 | docs/metal/README.md | Cut 20 systems / 48 decisions, 1.75 / 0.50 µm, 4.4% / 0.40%, 55 nm / 213 nm, 8 vs 3 runs and 2 of 13 metrics (CUDA equivalence without reproducible inputs). |
| X5 | docs/metal/README.md, performance.md | Cut the throughput table (25.50, 79.70, 16.98, 33.88) and the cross-GPU comparison; performance.md now explains how to time a scene. |
| X6 | docs/metal/README.md | "Fresh clone", "installed package ran the example", Xcode 27.0 and macOS 27.2 cut (not in the gate record); build.txt linked for the toolchain. |
| X7 | docs/metal/gates.md | Section 2 (CUDA equivalence) cut; cross-Mac sentence now says it has not been tested on this scene. |
| X8 | docs/metal/gates.md | "90 steps of 4 ms" restored with `<!--spec:scripts/metal/scene.py-->` (dt is a scene setting). |
| X9 | docs/metal/design.md | Cut "about 5% GPU time" and "the two Apple GPUs measured". |
| X10 | docs/metal/design.md | METIS sentence: no test compares partitions with the Linux build. |
| X11 | docs/metal/design.md | Bit-for-bit reproducibility scoped to the synthetic scene on the recording Mac. |
| X12 | docs/metal/design.md | Optimization list no longer claims each change kept outputs byte-identical; the gate checks only the current tree. |
| X13 | README.md | "Usually in one command submission" scoped to the synthetic scene. |
| X14 | docs/metal/records/README.md | Header states that the engine commits in machine.txt do not resolve here and that the workload inputs are not part of this history. |
| X15 | AGENTS.md | Incident sentence cut; claims-check section describes a lint, not a guarantee. |

## Reviewer findings

| id | where | finding | severity | resolution |
|---|---|---|---|---|
| D1 | design.md:63 | Per-optimization byte identity not shown by the gate | high | fixed, X12 |
| D2 | gates.md:23 | Asserted cross-machine equality on withdrawn evidence | medium | fixed, X7 |
| D3 | design.md:21 | METIS partition equality untested | medium | fixed, X10 |
| D4 | README.md, docs/metal/README.md | Fresh clone, example run and Xcode not recorded | medium | fixed, X6 |
| D5 | README.md:10 | One submission holds on the synthetic scene only | low | fixed, X13 |
| D6 | design.md:56 | Reproducibility shown on one scene and one Mac | low | fixed, X11 |
| D7 | docs/metal/README.md:76 | macOS 26 requirement; the replay-tool line for 26.7.3 cut | low | requirement kept; line stays cut |
| D8 | records | Shader hashes of the cut A/B rows match build.txt | low | cut kept (inputs not reproducible from this history) |
| D9 | gates.md | 4 ms step was a setting, not a measurement | low | fixed, X8 |
| D10 | AGENTS.md | Section overstated what the script enforces | medium | fixed, X15 |
| C1 | check | Constant expressions passed | high | fixed: an expression must read a field; literals only as powers of ten |
| C2 | check | Any ancestor commit passes; records are author-written | high | partly: uncommitted records fail; record age and producer are not checked |
| C3 | check | cmp not bound to the numbers; equal sides accepted; work counts not compared | high | partly: sides must supply the paragraph's numbers and differ; per-step newton/pcg are not cmp keys (they vary by row) |
| C4 | check | Unlisted units, glued units, e-notation, version-word skip | high | fixed |
| C5 | check | "twice as fast", "outperforms", "3.0X", machine-name tables | high | partly: words and sections fixed; a table with machine names as headers and integer cells is still not measured |
| C6 | check | Scope marker anywhere; comment opened in a code span; code blocks unchecked | high | fixed: marker only in README.md on its own line; comments read outside code spans; text code blocks checked |
| C7 | check | String dirty flags; "not yet committed" builds; multi-arm machine.txt | medium | partly: string flags count and the uncommitted-build pattern is removed; the first commit in a multi-arm machine.txt still applies to all arms |
| C8 | review gate, hook | Any review file passed; hook used the working tree's script | medium | fixed: review needs a findings table; the hook runs the pushed revision's script. `--no-verify` and the lack of CI remain |
| C9 | tests | Repo config untested; no bypass tests | low | bypass tests added; repo config is exercised by running the check |

Bypasses 1 to 13 from the review were rerun after the fixes; all but the machine-name
table (C5) and the qualitative "matches CUDA" sentence now fail the check.

## Not resolved

- The `metal-evidence` branch rewrites the same files (README.md, docs/metal/*,
  docs/metal/records/README.md, AGENTS.md); one of the two will need a rebase.
- Qualitative claims are outside the check and depend on review.
