"""Score window_ab.sh output: scene-ticks/s per arm and round, and ratios between arms.

usage: window_ab_score.py <ab-dir> <out.json> [baseline-arm]
"""
import json
import re
import statistics
import sys
from pathlib import Path


def run(path):
    rows = [json.loads(l) for l in path.open() if l.strip()]
    timed = [r for r in rows if not r["warmup"]]
    lanes = timed[0]["lanes"]
    assert all(r["verified_lanes"] == r["lanes"] == lanes for r in rows)
    wall = sum(r["end_ns"] - r["begin_ns"] for r in timed) / 1e9
    advance = sum(r["complete_ns"] - r["encode_ns"] for r in timed) / 1e9
    gpu = sum(r["gpu_ms"] for r in timed) / 1e3
    ticks = lanes * len(timed)
    return dict(lanes=lanes, passes=len(timed), lane_ticks=ticks,
                wall_s=wall, advance_s=advance, gpu_s=gpu,
                ticks_per_s_wall=ticks / wall, ticks_per_s_advance=ticks / advance,
                ticks_per_s_gpu=ticks / gpu,
                newton=sum(r["newton"] for r in timed), pcg=sum(r["pcg"] for r in timed),
                trials=sum(r["trials"] for r in timed))


def main():
    ab, out = Path(sys.argv[1]), Path(sys.argv[2])
    runs = {}
    for p in sorted(ab.glob("*.jsonl")):
        m = re.fullmatch(r"(gate1|r(\d+))-(.+)\.jsonl", p.name)
        runs.setdefault(m.group(3), {})["gate1" if m.group(1) == "gate1" else int(m.group(2))] = run(p)
    arms = {}
    for arm, rs in runs.items():
        rounds = [rs[k] for k in sorted(k for k in rs if k != "gate1")]
        key = "ticks_per_s_advance"
        arms[arm] = dict(
            gate1=rs.get("gate1"), rounds=rounds,
            work=sorted({(r["newton"], r["pcg"], r["trials"]) for r in rounds}),
            **{f"{k}_{s}": f([r[k] for r in rounds]) for k in ("ticks_per_s_wall", "ticks_per_s_advance", "ticks_per_s_gpu")
               for s, f in (("mean", statistics.mean), ("min", min), ("max", max))})
    base = sys.argv[3] if len(sys.argv) > 3 else None
    ratios = {}
    if base:
        for arm in arms:
            ratios[arm] = {k: arms[arm][f"{k}_mean"] / arms[base][f"{k}_mean"]
                           for k in ("ticks_per_s_wall", "ticks_per_s_advance", "ticks_per_s_gpu")}
    out.write_text(json.dumps(dict(arms=arms, baseline=base, ratios=ratios), indent=1))
    for arm, a in arms.items():
        print(f"{arm:12s} advance {a['ticks_per_s_advance_mean']:.3f} [{a['ticks_per_s_advance_min']:.3f}, "
              f"{a['ticks_per_s_advance_max']:.3f}] wall {a['ticks_per_s_wall_mean']:.3f} gpu {a['ticks_per_s_gpu_mean']:.3f} "
              f"rounds {len(a['rounds'])} work {a['work']} "
              + (f"x{ratios[arm]['ticks_per_s_advance']:.4f}" if ratios else ""))


if __name__ == "__main__":
    main()
