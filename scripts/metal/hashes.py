"""Hash and compare the outputs of scene.py runs for gate.sh.

    hashes.py <run-dir>                       print per-tick hashes as JSON
    hashes.py --compare <expected> <actual>   fail on the first differing tick
    hashes.py --same-public <run-a> <run-b>   fail unless every tick's public outputs match
    hashes.py --busiest <run-dir>             print the exported tick with most contacts
    hashes.py --waves <run-dir>               print a replay scheduler budget for every tick
    hashes.py --overflow <cap_probe.jsonl>    check the forced-overflow rows
"""
import hashlib
import json
import sys
from pathlib import Path

STEP_OUTPUTS = ("expected_counts", "expected_pose", "expected_incidence", "expected_forces")


def ticks(run):
    return [json.loads(line) for line in (Path(run) / "ticks.jsonl").open()]


def collect(run):
    rows = []
    for t in ticks(run):
        frame = Path(run) / "frames" / f"tick-{t['tick']}"
        h = hashlib.sha256()
        for name in STEP_OUTPUTS:
            h.update((frame / name).read_bytes())
        s = t["stats"]
        rows.append(dict(tick=t["tick"], public=t["public_sha256"], step=h.hexdigest(),
                         newton=s["newton_iterations"], pcg=s["linear_solver_iterations"],
                         trials=s["line_search_trials"], contacts=t["contacts"]))
    return dict(ticks=rows)


def fail(message):
    print(f"[gate] FAIL: {message}", file=sys.stderr)
    sys.exit(1)


def compare(expected, actual):
    e, a = (json.loads(Path(p).read_text())["ticks"] for p in (expected, actual))
    if len(e) != len(a):
        fail(f"{len(a)} ticks, expected {len(e)}")
    for x, y in zip(e, a):
        for key in ("public", "step", "newton", "pcg", "trials", "contacts"):
            if x[key] != y[key]:
                fail(f"tick {x['tick']} {key}: {y[key]} != expected {x[key]}")
    print(f"[gate]    {len(a)} ticks match expected.json (public outputs, step outputs, solver counts)")


def same_public(a, b):
    ta, tb = ticks(a), ticks(b)
    if len(ta) != len(tb):
        fail("regrowth run has a different tick count")
    for x, y in zip(ta, tb):
        if x["public_sha256"] != y["public_sha256"]:
            fail(f"regrowth run differs at tick {x['tick']}")
    regrowths = tb[-1]["stats"].get("metal_list_regrowths", 0)
    if not regrowths:
        fail("small starting lists never overflowed")
    print(f"[gate]    {len(tb)} ticks byte-identical after {regrowths} list regrowths")


def busiest(run):
    best = max(ticks(run), key=lambda t: sum(t["contacts"].values()))
    print(best["tick"])


def waves(run):
    # Phase sequence length of a step: PCG iterations, Begin/Check/Accept per Newton solve,
    # line-search trials and Done. Doubled, so every replayed step finishes in one submission.
    need = max(s["linear_solver_iterations"] + 3 * s["newton_iterations"] + s["line_search_trials"] + 1
               for s in (t["stats"] for t in ticks(run)))
    print(max(384, 2 * need))


def overflow(path):
    rows = [json.loads(line) for line in Path(path).open()]
    if len(rows) != 3:
        fail(f"{len(rows)} cap_probe rows, expected 3")
    base, active, swept = rows
    if base["phase"] != 6 or not all(base["expected"].values()):
        fail("default-capacity replay did not reproduce the engine outputs")
    if base["active"][0] <= active["capacity"]["active"] or base["sweep"][0] <= swept["capacity"]["swept"]:
        fail("busiest tick does not overflow the reduced capacities")
    for row, key in ((active, "active"), (swept, "sweep")):
        if not (row["fatal"] and row[key][1] and row["phase"] != 6 and not any(row["expected"].values())):
            fail(f"reduced {key} capacity did not stop with an overflow flag")
    print(f"[gate]    tick replay matches; {base['active'][0]} active and {base['sweep'][0]} swept "
          "candidates overflow 128-entry lists and stop the step")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[0] == "--compare":
        compare(*args[1:])
    elif args[0] == "--same-public":
        same_public(*args[1:])
    elif args[0] == "--busiest":
        busiest(args[1])
    elif args[0] == "--waves":
        waves(args[1])
    elif args[0] == "--overflow":
        overflow(args[1])
    else:
        print(json.dumps(collect(args[0]), indent=1))
