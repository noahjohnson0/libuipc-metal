"""Score RTX 4090 run directories (per-process tick timestamps + nvidia-smi power).

    python3 analyze.py out.json runs/n1-nomps runs/n15-mps-r1 ...
"""
import datetime as dt
import json
import sys
from pathlib import Path

SKIP, COUNT = 50, 150


def power(run):
    rows = []
    for line in (run / "power.csv").read_text().splitlines():
        f = [x.strip() for x in line.split(",")]
        try:
            t = dt.datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc)
            rows.append((int(t.timestamp() * 1e9), float(f[1]), float(f[2]), float(f[3]), float(f[5])))
        except (ValueError, IndexError):
            pass
    return rows


def union(intervals, lo, hi):
    total, end = 0, lo
    for a, b in sorted(intervals):
        a, b = max(a, end), min(b, hi)
        if b > a:
            total += b - a
            end = b
    return total


def score(run):
    procs = []
    for f in sorted(run.glob("p*.ticks.json")):
        t = json.loads(f.read_text())
        rep = json.loads((run / f.name.replace(".ticks.json", ".json")).read_text())
        assert len(t["ticks"]) == SKIP + COUNT and rep["ticks"] == COUNT and rep["total_ticks"] == SKIP + COUNT, f
        adv = t["advances"]
        meas = t["ticks"][SKIP:]
        assert all(i1 - i0 == 1 for _, _, i0, i1 in t["ticks"]), "one advance per tick"
        procs.append(dict(ticks=[(a, b) for a, b, _, _ in meas],
                          adv=[tuple(adv[i]) for _, _, i0, i1 in meas for i in range(i0, i1)],
                          pcg=rep["pcg_mean"], newton=rep["newton_mean"],
                          advance_ms_report=rep["split_ms"]["advance"], cloth_ms=rep["cloth_ms"],
                          rss_kb=t["max_rss_kb"]))
    n = len(procs)
    lo = max(p["ticks"][0][0] for p in procs)
    hi = min(p["ticks"][-1][1] for p in procs)
    span = (min(p["ticks"][0][0] for p in procs), max(p["ticks"][-1][1] for p in procs))
    assert hi > lo, "no window where every scene is in its measured ticks"
    in_window = sum(max(0, min(b, hi) - max(a, lo)) / (b - a) for p in procs for a, b in p["ticks"])
    adv_union = union([x for p in procs for x in p["adv"]], lo, hi)
    adv_s = [sum(b - a for a, b in p["adv"]) / 1e9 for p in procs]
    P = power(run)
    launch = int((run / "launch_ns").read_text())
    idle = [w for t, w, *_ in P if t < launch - 1e9]
    win = [r for r in P if lo <= r[0] <= hi]
    W = sum(r[1] for r in win) / len(win) if win else None
    wall_rate = in_window / ((hi - lo) / 1e9)
    out = dict(
        run=run.name, scenes=n, window_s=(hi - lo) / 1e9, window_fraction_of_span=(hi - lo) / (span[1] - span[0]),
        scene_ticks_per_s_wall=wall_rate,
        scene_ticks_per_s_advance_union=in_window / (adv_union / 1e9),
        sum_of_scene_advance_rates=sum(COUNT / s for s in adv_s),
        scene_ticks_per_s_full_span=n * COUNT / ((span[1] - span[0]) / 1e9),
        per_scene_advance_ms=dict(mean=1000 * sum(adv_s) / n / COUNT, min=1000 * min(adv_s) / COUNT,
                                  max=1000 * max(adv_s) / COUNT),
        pcg_per_tick=dict(mean=sum(p["pcg"] for p in procs) / n, min=min(p["pcg"] for p in procs),
                          max=max(p["pcg"] for p in procs)),
        newton_per_tick=sorted({p["newton"] for p in procs}),
        max_rss_MiB=max(p["rss_kb"] for p in procs) / 1024,
        gpu_power_samples=len(win), gpu_W_window=W, gpu_W_idle=sum(idle) / len(idle) if idle else None,
        gpu_util_pct_window=sum(r[2] for r in win) / len(win) if win else None,
        sm_MHz_window=sum(r[3] for r in win) / len(win) if win else None,
        gpu_mem_MiB_peak=max(r[4] for r in P),
        gpu_J_per_tick=W / wall_rate if W else None)
    if n == 1:
        out["advance_ticks_per_s"] = COUNT / adv_s[0]
        out["advance_ms_measure_report"] = procs[0]["advance_ms_report"]
        out["gpu_J_per_tick_advance_rate"] = W / out["advance_ticks_per_s"] if W else None
    return out


if __name__ == "__main__":
    res = [score(Path(p)) for p in sys.argv[2:]]
    Path(sys.argv[1]).write_text(json.dumps(res, indent=1) + "\n")
    for r in res:
        print(r["run"], r["scenes"], *(f"{k}={r[k]:.2f}" for k in (
            "scene_ticks_per_s_wall", "scene_ticks_per_s_advance_union", "sum_of_scene_advance_rates",
            "window_s", "gpu_W_window", "gpu_J_per_tick") if r[k] is not None),
            f"pcg={r['pcg_per_tick']['mean']:.2f}", f"adv_ms={r['per_scene_advance_ms']['mean']:.2f}",
            f"adv1={r.get('advance_ticks_per_s', 0):.2f}")
